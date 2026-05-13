# backend/driver_efficiency.py

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error

def calculate_efficiency():
    print("\n🚗 Driver Allocation Efficiency Analysis")
    print("="*60)

    # Load test data and model
    print("📦 Loading test data and model...")
    test_df = pd.read_csv("data/test_data.csv")
    bundle  = joblib.load("models/demand_model.pkl")
    model   = bundle["model"]
    le      = bundle["label_encoder"]
    features = bundle["features"]

    test_df["zone_enc"] = le.transform(test_df["Zone"])
    X_test  = test_df[features]
    y_test  = test_df["demand"].values
    preds   = np.maximum(0, model.predict(X_test))

    TOTAL_DRIVERS       = 500
    RIDES_PER_DRIVER    = 2.5
    HOURS               = test_df["hour"].nunique()

    # ── Strategy 1: Random Allocation ────────────────────────
    print("\n📊 Strategy 1: Random Allocation (Baseline)")
    np.random.seed(42)
    zones      = test_df["Zone"].unique()
    n_zones    = len(zones)
    rand_alloc = {}
    for zone in zones:
        rand_alloc[zone] = TOTAL_DRIVERS / n_zones

    test_df["random_drivers"] = test_df["Zone"].map(rand_alloc)
    test_df["random_capacity"] = test_df["random_drivers"] * RIDES_PER_DRIVER

    # ── Strategy 2: Our ML-Based Allocation ──────────────────
    print("📊 Strategy 2: ML-Based Allocation (Our System)")
    test_df["predicted_demand"] = preds
    total_pred = test_df.groupby(["date","hour"])["predicted_demand"].transform("sum")
    test_df["ml_drivers"] = (
        test_df["predicted_demand"] / total_pred * TOTAL_DRIVERS
    ).clip(1, 80)
    test_df["ml_capacity"] = test_df["ml_drivers"] * RIDES_PER_DRIVER

    # ── Strategy 3: Perfect Allocation (Upper Bound) ─────────
    print("📊 Strategy 3: Perfect Allocation (Upper Bound)")
    total_actual = test_df.groupby(["date","hour"])["demand"].transform("sum")
    test_df["perfect_drivers"] = (
        test_df["demand"] / total_actual * TOTAL_DRIVERS
    ).clip(1, 80)
    test_df["perfect_capacity"] = test_df["perfect_drivers"] * RIDES_PER_DRIVER

    # ── Metrics ───────────────────────────────────────────────
    def calc_metrics(df, capacity_col, strategy_name):
        # Rides served = min(actual demand, capacity)
        df["served"]   = df[["demand", capacity_col]].min(axis=1)
        df["unserved"] = (df["demand"] - df["served"]).clip(0)
        df["wasted"]   = (df[capacity_col] - df["served"]).clip(0)

        total_demand   = df["demand"].sum()
        total_served   = df["served"].sum()
        total_unserved = df["unserved"].sum()
        total_wasted   = df["wasted"].sum()

        service_rate   = total_served / total_demand * 100
        waste_rate     = total_wasted / (df[capacity_col].sum()) * 100
        efficiency     = total_served / (total_served + total_wasted) * 100

        return {
            "Strategy":      strategy_name,
            "Service Rate":  round(service_rate, 2),
            "Waste Rate":    round(waste_rate, 2),
            "Efficiency":    round(efficiency, 2),
            "Rides Served":  int(total_served),
            "Rides Missed":  int(total_unserved),
        }

    results = [
        calc_metrics(test_df.copy(), "random_capacity",  "Random Allocation"),
        calc_metrics(test_df.copy(), "ml_capacity",      "ML Allocation (Ours)"),
        calc_metrics(test_df.copy(), "perfect_capacity", "Perfect Allocation"),
    ]

    results_df = pd.DataFrame(results)

    # ── Print Results ─────────────────────────────────────────
    print("\n" + "="*70)
    print("   🏆 DRIVER ALLOCATION EFFICIENCY COMPARISON")
    print("="*70)
    print(f"\n   {'Strategy':<25} {'Service Rate':>13} {'Efficiency':>12} {'Rides Missed':>14}")
    print("   " + "-"*65)
    for _, row in results_df.iterrows():
        flag = "  ⬅ OURS" if row["Strategy"] == "ML Allocation (Ours)" else ""
        print(f"   {row['Strategy']:<25} {row['Service Rate']:>12}% {row['Efficiency']:>11}% {row['Rides Missed']:>14,}{flag}")
    print("="*70)

    # ── Improvement over Random ───────────────────────────────
    random_service = results_df[results_df["Strategy"]=="Random Allocation"]["Service Rate"].values[0]
    ml_service     = results_df[results_df["Strategy"]=="ML Allocation (Ours)"]["Service Rate"].values[0]
    improvement    = ml_service - random_service

    random_missed  = results_df[results_df["Strategy"]=="Random Allocation"]["Rides Missed"].values[0]
    ml_missed      = results_df[results_df["Strategy"]=="ML Allocation (Ours)"]["Rides Missed"].values[0]
    rides_saved    = random_missed - ml_missed

    print(f"\n📈 KEY FINDINGS FOR RESEARCH PAPER:")
    print(f"   ✅ Our ML allocation improves service rate by +{improvement:.2f}% over random")
    print(f"   ✅ Our system serves {rides_saved:,} more rides than random allocation")
    print(f"   ✅ Efficiency gap vs perfect allocation: {results_df[results_df['Strategy']=='Perfect Allocation']['Efficiency'].values[0] - results_df[results_df['Strategy']=='ML Allocation (Ours)']['Efficiency'].values[0]:.2f}%")

    # ── Per Borough Efficiency ────────────────────────────────
    print(f"\n🏙️  EFFICIENCY BY BOROUGH (ML Allocation)")
    print("   " + "-"*50)
    test_df["served_ml"]   = test_df[["demand","ml_capacity"]].min(axis=1)
    borough_eff = test_df.groupby("Borough").apply(
        lambda g: pd.Series({
            "service_rate": round(g["served_ml"].sum() / g["demand"].sum() * 100, 2),
            "total_demand": int(g["demand"].sum()),
        })
    ).sort_values("service_rate", ascending=False)

    for borough, row in borough_eff.iterrows():
        bar = "█" * int(row["service_rate"] / 5)
        print(f"   {borough:<20} {bar:<22} {row['service_rate']}%  ({row['total_demand']:,} rides)")

    # Save results
    results_df.to_csv("data/efficiency_results.csv", index=False)
    print(f"\n✅ Efficiency results saved to data/efficiency_results.csv")

    return results_df

if __name__ == "__main__":
    calculate_efficiency()