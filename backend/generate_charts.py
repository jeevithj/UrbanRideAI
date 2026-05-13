# backend/generate_charts.py

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
from sklearn.metrics import r2_score, mean_absolute_error

# Create output folder
os.makedirs("data/charts", exist_ok=True)
plt.style.use('seaborn-v0_8-darkgrid')
COLORS = ['#3b82f6','#22c55e','#f97316','#a855f7','#ef4444']

def fig_save(name):
    path = f"data/charts/{name}.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved: {path}")

# ── 1. Model Comparison Bar Chart ────────────────────────────
def chart_model_comparison():
    print("\n📊 Chart 1: Model Comparison")
    df = pd.read_csv("data/model_comparison.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Model Comparison — NYC Ride Demand Forecasting", fontsize=14, fontweight='bold')

    metrics = [("R2", "R² Score (higher=better)", True),
               ("MAE", "MAE — rides (lower=better)", False),
               ("RMSE", "RMSE — rides (lower=better)", False)]

    for ax, (metric, label, higher_better) in zip(axes, metrics):
        vals   = df[metric]
        colors = []
        best   = vals.max() if higher_better else vals.min()
        for v in vals:
            colors.append('#22c55e' if v == best else '#3b82f6')
        bars = ax.bar(df["Model"], vals, color=colors, edgecolor='white', linewidth=0.5)
        ax.set_title(label, fontsize=11)
        ax.set_xticklabels(df["Model"], rotation=15, ha='right', fontsize=9)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01*bar.get_height(),
                    f'{val}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    fig_save("1_model_comparison")

# ── 2. Hourly Demand Pattern ──────────────────────────────────
def chart_hourly_demand():
    print("\n📊 Chart 2: Hourly Demand Pattern")
    df = pd.read_csv("data/processed_rides.csv")
    hourly = df.groupby("hour")["demand"].mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ['#ef4444' if h in [7,8,9,17,18,19] else '#3b82f6' for h in range(24)]
    bars = ax.bar(range(24), hourly, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_title("Average Hourly Ride Demand — NYC 2023", fontsize=13, fontweight='bold')
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Rides per Zone")
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}h" for h in range(24)], rotation=45)

    rush  = mpatches.Patch(color='#ef4444', label='Rush Hours')
    other = mpatches.Patch(color='#3b82f6', label='Normal Hours')
    ax.legend(handles=[rush, other])

    plt.tight_layout()
    fig_save("2_hourly_demand")

# ── 3. Borough Demand Distribution ───────────────────────────
def chart_borough_demand():
    print("\n📊 Chart 3: Borough Demand")
    df = pd.read_csv("data/processed_rides.csv")
    borough = df.groupby("Borough")["demand"].sum().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['#3b82f6','#22c55e','#f97316','#a855f7','#ef4444']
    bars = ax.barh(borough.index, borough.values, color=colors[:len(borough)], edgecolor='white')
    ax.set_title("Total Ride Demand by Borough — NYC 2023", fontsize=13, fontweight='bold')
    ax.set_xlabel("Total Rides")
    for bar, val in zip(bars, borough.values):
        ax.text(bar.get_width()+50000, bar.get_y()+bar.get_height()/2,
                f'{val:,.0f}', va='center', fontsize=9)
    plt.tight_layout()
    fig_save("3_borough_demand")

# ── 4. Feature Importance ─────────────────────────────────────
def chart_feature_importance():
    print("\n📊 Chart 4: Feature Importance")
    bundle = joblib.load("models/demand_model.pkl")
    model  = bundle["model"]
    feats  = bundle["features"]

    importance = pd.Series(model.feature_importances_, index=feats).sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#22c55e' if v > 0.1 else '#3b82f6' for v in importance]
    importance.plot(kind='barh', ax=ax, color=colors, edgecolor='white')
    ax.set_title("Feature Importance — Gradient Boosting Model", fontsize=13, fontweight='bold')
    ax.set_xlabel("Importance Score")
    for i, (val, name) in enumerate(zip(importance, importance.index)):
        ax.text(val+0.002, i, f'{val:.4f}', va='center', fontsize=9)
    plt.tight_layout()
    fig_save("4_feature_importance")

# ── 5. Monthly Demand Trend ───────────────────────────────────
def chart_monthly_trend():
    print("\n📊 Chart 5: Monthly Demand Trend")
    df = pd.read_csv("data/processed_rides.csv")
    monthly = df.groupby("month")["demand"].sum()
    months  = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(range(1,13), monthly, marker='o', color='#3b82f6',
            linewidth=2.5, markersize=8, markerfacecolor='#ef4444')
    ax.fill_between(range(1,13), monthly, alpha=0.15, color='#3b82f6')

    # Shade test period
    ax.axvspan(8.5, 12.5, alpha=0.1, color='#f97316', label='Test Period (Sep–Dec)')
    ax.axvspan(0.5, 8.5, alpha=0.1, color='#22c55e', label='Train Period (Jan–Aug)')

    ax.set_title("Monthly Total Ride Demand — NYC 2023", fontsize=13, fontweight='bold')
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Rides")
    ax.set_xticks(range(1,13))
    ax.set_xticklabels(months)
    ax.legend()
    plt.tight_layout()
    fig_save("5_monthly_trend")

# ── 6. Actual vs Predicted ────────────────────────────────────
def chart_actual_vs_predicted():
    print("\n📊 Chart 6: Actual vs Predicted")
    test_df = pd.read_csv("data/test_data.csv")
    bundle  = joblib.load("models/demand_model.pkl")
    model   = bundle["model"]
    le      = bundle["label_encoder"]
    feats   = bundle["features"]

    test_df["zone_enc"] = le.transform(test_df["Zone"])
    sample  = test_df.sample(3000, random_state=42)
    preds   = model.predict(sample[feats])
    actual  = sample["demand"].values

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(actual, preds, alpha=0.3, color='#3b82f6', s=10, label='Predictions')
    max_val = max(actual.max(), preds.max())
    ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    r2  = r2_score(actual, preds)
    mae = mean_absolute_error(actual, preds)
    ax.set_title(f"Actual vs Predicted Demand\nR²={r2:.4f} | MAE={mae:.2f} rides",
                 fontsize=13, fontweight='bold')
    ax.set_xlabel("Actual Rides")
    ax.set_ylabel("Predicted Rides")
    ax.legend()
    plt.tight_layout()
    fig_save("6_actual_vs_predicted")

# ── 7. Weekday vs Weekend Demand ──────────────────────────────
def chart_weekday_weekend():
    print("\n📊 Chart 7: Weekday vs Weekend")
    df = pd.read_csv("data/processed_rides.csv")
    weekday = df[df["is_weekend"]==0].groupby("hour")["demand"].mean()
    weekend = df[df["is_weekend"]==1].groupby("hour")["demand"].mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(range(24), weekday, marker='o', color='#3b82f6',
            linewidth=2.5, label='Weekday', markersize=6)
    ax.plot(range(24), weekend, marker='s', color='#f97316',
            linewidth=2.5, label='Weekend', markersize=6)
    ax.set_title("Weekday vs Weekend Hourly Demand Pattern — NYC 2023",
                 fontsize=13, fontweight='bold')
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Rides per Zone")
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}h" for h in range(24)], rotation=45)
    ax.legend(fontsize=11)
    plt.tight_layout()
    fig_save("7_weekday_vs_weekend")

# ── 8. Top 10 Zones ───────────────────────────────────────────
def chart_top_zones():
    print("\n📊 Chart 8: Top 10 Zones")
    df   = pd.read_csv("data/processed_rides.csv")
    top  = df.groupby("Zone")["demand"].sum().sort_values(ascending=True).tail(10)

    fig, ax = plt.subplots(figsize=(11, 6))
    colors  = ['#3b82f6']*8 + ['#f97316','#ef4444']
    bars    = ax.barh(top.index, top.values, color=colors, edgecolor='white')
    ax.set_title("Top 10 Highest Demand Zones — NYC 2023", fontsize=13, fontweight='bold')
    ax.set_xlabel("Total Annual Rides")
    for bar, val in zip(bars, top.values):
        ax.text(bar.get_width()+5000, bar.get_y()+bar.get_height()/2,
                f'{val:,.0f}', va='center', fontsize=9)
    plt.tight_layout()
    fig_save("8_top_zones")

if __name__ == "__main__":
    print("\n🎨 Generating Research Charts...")
    print("="*45)
    chart_model_comparison()
    chart_hourly_demand()
    chart_borough_demand()
    chart_feature_importance()
    chart_monthly_trend()
    chart_actual_vs_predicted()
    chart_weekday_weekend()
    chart_top_zones()
    print("\n✅ All 8 charts saved to data/charts/")
    print("   Use these directly in your research paper!")