# backend/train_model.py

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

try:
    from xgboost import XGBRegressor
    USE_XGB = True
except ImportError:
    USE_XGB = False

def get_metrics(y_true, y_pred, name):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2   = r2_score(y_true, y_pred)
    # MAPE only on zones with demand > 5 to avoid division by near-zero
    mask = y_true > 5
    mape = (abs(y_true[mask] - y_pred[mask]) / y_true[mask]).mean() * 100
    return {"Model": name, "MAE": round(mae,2), "RMSE": round(rmse,2),
            "R2": round(r2,4), "MAPE": round(mape,1)}

def train(train_path="data/train_data.csv", test_path="data/test_data.csv",
          model_path="models/demand_model.pkl"):

    print("🚀 Loading train/test data...")
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)
    print(f"   Train: {len(train_df):,} records (Jan–Aug 2023)")
    print(f"   Test : {len(test_df):,} records (Sep–Dec 2023)")

    # Encode zones
    le = LabelEncoder()
    all_zones = pd.concat([train_df["Zone"], test_df["Zone"]])
    le.fit(all_zones)
    train_df["zone_enc"] = le.transform(train_df["Zone"])
    test_df["zone_enc"]  = le.transform(test_df["Zone"])

    features = [
        "zone_enc", "hour", "day_of_week", "month",
        "is_weekend", "is_holiday", "is_event", "is_rush_hour",
        "temperature", "precipitation", "wind_speed"
    ]

    X_train = train_df[features]
    y_train = train_df["demand"]
    X_test  = test_df[features]
    y_test  = test_df["demand"]

    results      = []
    trained_models = {}

    # ── 1. Linear Regression (Baseline) ──────────────────────
    print("\n📉 Training Linear Regression (baseline)...")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = np.maximum(0, lr.predict(X_test))
    results.append(get_metrics(y_test, lr_preds, "Linear Regression"))
    trained_models["Linear Regression"] = lr
    print(f"   R²: {r2_score(y_test, lr_preds):.4f}")

    # ── 2. Random Forest ──────────────────────────────────────
    print("\n🌲 Training Random Forest...")
    rf = RandomForestRegressor(n_estimators=100, max_depth=10,
                                random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    results.append(get_metrics(y_test, rf_preds, "Random Forest"))
    trained_models["Random Forest"] = rf
    print(f"   R²: {r2_score(y_test, rf_preds):.4f}")

    # ── 3. Gradient Boosting ──────────────────────────────────
    print("\n⚡ Training Gradient Boosting...")
    gb = GradientBoostingRegressor(n_estimators=200, max_depth=5,
                                    learning_rate=0.1, random_state=42)
    gb.fit(X_train, y_train)
    gb_preds = gb.predict(X_test)
    results.append(get_metrics(y_test, gb_preds, "Gradient Boosting"))
    trained_models["Gradient Boosting"] = gb
    print(f"   R²: {r2_score(y_test, gb_preds):.4f}")

    # ── 4. XGBoost ────────────────────────────────────────────
    if USE_XGB:
        print("\n🚀 Training XGBoost...")
        xgb = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.08,
                            subsample=0.85, colsample_bytree=0.85,
                            random_state=42, verbosity=0)
        xgb.fit(X_train, y_train)
        xgb_preds = xgb.predict(X_test)
        results.append(get_metrics(y_test, xgb_preds, "XGBoost"))
        trained_models["XGBoost"] = xgb
        print(f"   R²: {r2_score(y_test, xgb_preds):.4f}")

    # ── Results Table ─────────────────────────────────────────
    results_df = pd.DataFrame(results)
    best_row   = results_df.loc[results_df["R2"].idxmax()]
    best_name  = best_row["Model"]
    best_model = trained_models[best_name]

    print("\n" + "="*70)
    print("   📊 MODEL COMPARISON TABLE (Tested on Sep–Dec 2023 — Unseen Data)")
    print("="*70)
    print(f"\n   {'Model':<25} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'MAPE':>8}")
    print("   " + "-"*58)
    for _, row in results_df.iterrows():
        flag = "  ⬅ BEST" if row["Model"] == best_name else ""
        print(f"   {row['Model']:<25} {row['MAE']:>8} {row['RMSE']:>8} {row['R2']:>8} {row['MAPE']:>7}%{flag}")
    print("\n" + "="*70)

    # ── Feature Importance ────────────────────────────────────
    print(f"\n🔍 {best_name} Feature Importances:")
    importances = pd.Series(best_model.feature_importances_, index=features)
    for feat, score in importances.sort_values(ascending=False).items():
        bar = "█" * int(score * 60)
        print(f"   {feat:<20} {bar:<38} {score:.4f}")

    # ── Per-Month Accuracy (Test Period) ──────────────────────
    print(f"\n📅 ACCURACY BY MONTH (Test Period: Sep–Dec)")
    print("   " + "-"*45)
    if USE_XGB:
        test_preds = xgb_preds if best_name == "XGBoost" else gb_preds
    else:
        test_preds = gb_preds
    test_df["pred"] = test_preds
    for month in sorted(test_df["month"].unique()):
        m_df  = test_df[test_df["month"] == month]
        m_mae = mean_absolute_error(m_df["demand"], m_df["pred"])
        m_r2  = r2_score(m_df["demand"], m_df["pred"])
        month_name = {9:"September",10:"October",11:"November",12:"December"}[month]
        print(f"   {month_name:<12} MAE: {m_mae:>6.2f}  R²: {m_r2:.4f}")

    # ── Save ──────────────────────────────────────────────────
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({
        "model":         best_model,
        "label_encoder": le,
        "features":      features,
        "results_table": results_df,
        "best_model_name": best_name
    }, model_path)

    results_df.to_csv("data/model_comparison.csv", index=False)
    print(f"\n✅ Best model ({best_name}) saved to {model_path}")
    print(f"✅ Comparison table saved to data/model_comparison.csv")

    return best_model, le, results_df

if __name__ == "__main__":
    train()