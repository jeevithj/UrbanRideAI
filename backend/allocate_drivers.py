# backend/allocate_drivers.py

import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.forecast import next_hour_forecast, day_ahead_forecast

MIN_DRIVERS = 1
MAX_DRIVERS = 100


def compute_extra_drivers(df):
    """
    Extra drivers required = predicted_demand - allocated_drivers
    e.g. 324 rides, 20 drivers allocated → extra = 324 - 20 = 304
    Clipped to 0 (never negative).
    """
    df["drivers_needed"]         = df["predicted_demand"]
    df["extra_drivers_required"] = (
        df["predicted_demand"] - df["allocated_drivers"]
    ).clip(lower=0).astype(int)
    return df


def allocate_next_hour(total_drivers=300, temperature=65.0,
                       precipitation=0.0, wind_speed=8.0):
    df = next_hour_forecast(temperature=temperature,
                            precipitation=precipitation,
                            wind_speed=wind_speed)

    # Allocate proportionally to demand
    total_demand = df["predicted_demand"].sum()
    if total_demand > 0:
        df["allocated_drivers"] = (
            (df["predicted_demand"] / total_demand * total_drivers)
            .apply(lambda x: max(MIN_DRIVERS, int(round(x))))
        ).clip(upper=MAX_DRIVERS)
    else:
        df["allocated_drivers"] = MIN_DRIVERS

    max_d = df["predicted_demand"].max()
    def priority(d):
        if d >= max_d * 0.75: return "HIGH"
        if d >= max_d * 0.45: return "MEDIUM"
        return "LOW"

    df["priority"] = df["predicted_demand"].apply(priority)
    df = compute_extra_drivers(df)

    return df.sort_values("predicted_demand", ascending=False)


def allocate_day_ahead(total_drivers=500, temperature=65.0,
                       precipitation=0.0, wind_speed=8.0):
    df = day_ahead_forecast(temperature=temperature,
                            precipitation=precipitation,
                            wind_speed=wind_speed)

    results = []
    for hour in range(24):
        hour_df      = df[df["hour"] == hour].copy()
        total_demand = hour_df["predicted_demand"].sum()
        if total_demand > 0:
            hour_df["allocated_drivers"] = (
                (hour_df["predicted_demand"] / total_demand * total_drivers)
                .apply(lambda x: max(MIN_DRIVERS, int(round(x))))
            ).clip(upper=MAX_DRIVERS)
        else:
            hour_df["allocated_drivers"] = MIN_DRIVERS
        hour_df = compute_extra_drivers(hour_df)
        results.append(hour_df)

    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    print("\n🚗 NEXT-HOUR DRIVER ALLOCATION (300 drivers)")
    print("=" * 70)
    df = allocate_next_hour(total_drivers=300, temperature=62.0, precipitation=0.3)
    print(df[["zone","predicted_demand","allocated_drivers",
              "extra_drivers_required","priority"]].head(10).to_string(index=False))

    print("\n\n📅 DAY-AHEAD HOURLY SUMMARY")
    print("=" * 70)
    da = allocate_day_ahead(total_drivers=500)
    summary = da.groupby("hour").agg(
        total_demand=("predicted_demand","sum"),
        total_drivers=("allocated_drivers","sum"),
        extra_needed=("extra_drivers_required","sum")
    ).reset_index()
    print("\nHour | Total Demand | Allocated | Extra Needed")
    print("-" * 50)
    for _, row in summary.iterrows():
        print(f"  {int(row['hour']):02d}h | {int(row['total_demand']):>8} rides "
              f"| {int(row['total_drivers']):>5} | +{int(row['extra_needed'])}")