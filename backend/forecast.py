# backend/forecast.py

import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime, timedelta

def load_model(model_path="models/demand_model.pkl"):
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model not found. Run train_model.py first.")
    bundle = joblib.load(model_path)
    return bundle["model"], bundle["label_encoder"], bundle["features"]

def build_row(zone, hour, dt, temp, precip, wind, is_holiday, is_event, le):
    try:
        zone_enc = le.transform([zone])[0]
    except:
        return None
    return {
        "zone_enc":      zone_enc,
        "hour":          hour,
        "day_of_week":   dt.weekday(),
        "month":         dt.month,
        "is_weekend":    int(dt.weekday() >= 5),
        "is_holiday":    is_holiday,
        "is_event":      is_event,
        "is_rush_hour":  int(hour in [7,8,9,17,18,19]),
        "temperature":   temp,
        "precipitation": precip,
        "wind_speed":    wind,
    }

def next_hour_forecast(temperature=65.0, precipitation=0.0, wind_speed=8.0,
                       is_holiday=0, is_event=0, model_path="models/demand_model.pkl"):
    model, le, features = load_model(model_path)
    now       = datetime.now()
    next_hour = (now + timedelta(hours=1)).hour
    zones     = list(le.classes_)

    rows = []
    for zone in zones:
        row = build_row(zone, next_hour, now, temperature, precipitation,
                        wind_speed, is_holiday, is_event, le)
        if row:
            rows.append(row)

    df    = pd.DataFrame(rows)[features]
    preds = model.predict(df)

    results = pd.DataFrame({
        "zone":             zones[:len(preds)],
        "hour":             next_hour,
        "predicted_demand": np.maximum(0, preds.round().astype(int))
    }).sort_values("predicted_demand", ascending=False)

    return results

def day_ahead_forecast(temperature=65.0, precipitation=0.0, wind_speed=8.0,
                       is_holiday=0, is_event=0, model_path="models/demand_model.pkl"):
    model, le, features = load_model(model_path)
    tomorrow = datetime.now() + timedelta(days=1)
    zones    = list(le.classes_)

    rows = []
    for zone in zones:
        for hour in range(24):
            row = build_row(zone, hour, tomorrow, temperature, precipitation,
                            wind_speed, is_holiday, is_event, le)
            if row:
                row["zone"] = zone
                row["hour_label"] = hour
                rows.append(row)

    df    = pd.DataFrame(rows)
    preds = model.predict(df[features])
    df["predicted_demand"] = np.maximum(0, preds.round().astype(int))

    return df[["zone","hour_label","predicted_demand"]].rename(columns={"hour_label":"hour"})

if __name__ == "__main__":
    print("\n⚡ NEXT-HOUR FORECAST (Top 20 Zones)")
    print("=" * 45)
    nh = next_hour_forecast(temperature=62.0, precipitation=0.5)
    print(nh.head(20).to_string(index=False))

    print("\n📅 DAY-AHEAD — Top Zones Tomorrow")
    print("=" * 45)
    da = day_ahead_forecast(temperature=65.0)
    top = da.groupby("zone")["predicted_demand"].sum().sort_values(ascending=False).head(20)
    for zone, demand in top.items():
        print(f"   {zone:<35} {demand:>5} rides")