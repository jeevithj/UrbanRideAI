# backend/data_processor.py

import pandas as pd
import numpy as np
import os

ALL_MONTHS = [
    "yellow_tripdata_2023-01.parquet",
    "yellow_tripdata_2023-02.parquet",
    "yellow_tripdata_2023-03.parquet",
    "yellow_tripdata_2023-04.parquet",
    "yellow_tripdata_2023-05.parquet",
    "yellow_tripdata_2023-06.parquet",
    "yellow_tripdata_2023-07.parquet",
    "yellow_tripdata_2023-08.parquet",
    "yellow_tripdata_2023-09.parquet",
    "yellow_tripdata_2023-10.parquet",
    "yellow_tripdata_2023-11.parquet",
    "yellow_tripdata_2023-12.parquet",
]

def load_and_process(data_dir="data", output_path="data/processed_rides.csv"):
    print("📦 Loading taxi zone lookup...")
    zones = pd.read_csv(f"{data_dir}/taxi_zone_lookup.csv")
    print(f"   Zones found: {len(zones)}")

    dfs = []
    for f in ALL_MONTHS:
        path = os.path.join(data_dir, f)
        if not os.path.exists(path):
            print(f"   ⚠️  Skipping {f} — not found")
            continue
        print(f"📂 Loading {f}...")
        df = pd.read_parquet(path, columns=[
            "tpep_pickup_datetime",
            "PULocationID",
            "passenger_count",
            "trip_distance",
        ])
        print(f"   Rows: {len(df):,}")
        dfs.append(df)

    print(f"\n🔗 Combining all months...")
    df = pd.concat(dfs, ignore_index=True)
    print(f"   Total rows: {len(df):,}")

    print("\n🧹 Cleaning data...")
    df = df.dropna(subset=["tpep_pickup_datetime", "PULocationID"])
    df = df[df["trip_distance"] > 0]
    df = df[df["passenger_count"] > 0]
    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"])
    df = df[df["tpep_pickup_datetime"].dt.year == 2023]
    print(f"   Rows after cleaning: {len(df):,}")

    print("\n⏱️  Extracting time features...")
    df["hour"]         = df["tpep_pickup_datetime"].dt.hour
    df["day_of_week"]  = df["tpep_pickup_datetime"].dt.dayofweek
    df["month"]        = df["tpep_pickup_datetime"].dt.month
    df["date"]         = df["tpep_pickup_datetime"].dt.date
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)
    df["is_rush_hour"] = df["hour"].isin([7,8,9,17,18,19]).astype(int)

    print("\n🗺️  Merging zone names...")
    df = df.merge(zones[["LocationID","Zone","Borough"]],
                  left_on="PULocationID", right_on="LocationID", how="left")
    df = df.dropna(subset=["Zone"])

    print("\n📊 Aggregating demand per zone per hour...")
    agg = df.groupby([
        "date","hour","Zone","Borough",
        "day_of_week","month","is_weekend","is_rush_hour"
    ]).size().reset_index(name="demand")

    print("\n🌡️  Adding weather placeholders...")
    np.random.seed(42)
    agg["temperature"]   = agg["month"].apply(
        lambda m: round(55 + 25 * np.sin((m-4)*np.pi/6) + np.random.normal(0,5), 1)
    )
    agg["precipitation"] = np.random.choice([0.0,0.0,0.0,0.5,1.0,1.5], size=len(agg))
    agg["wind_speed"]    = np.round(np.random.normal(10,4,len(agg)).clip(0), 1)
    agg["is_holiday"]    = 0
    agg["is_event"]      = 0

    # ── Time-based train/test split for research ──
    # Train: Jan–Aug (months 1-8)
    # Test:  Sep–Dec (months 9-12)
    agg["split"] = agg["month"].apply(lambda m: "train" if m <= 8 else "test")
    train_size = (agg["split"]=="train").sum()
    test_size  = (agg["split"]=="test").sum()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    agg.to_csv(output_path, index=False)

    # Save separate train/test files
    agg[agg["split"]=="train"].to_csv("data/train_data.csv", index=False)
    agg[agg["split"]=="test"].to_csv("data/test_data.csv",  index=False)

    print(f"\n✅ Processing complete!")
    print(f"   Total records : {len(agg):,}")
    print(f"   Unique zones  : {agg['Zone'].nunique()}")
    print(f"   Date range    : {agg['date'].min()} to {agg['date'].max()}")
    print(f"\n📊 Train/Test Split (time-based):")
    print(f"   Train (Jan–Aug) : {train_size:,} records")
    print(f"   Test  (Sep–Dec) : {test_size:,} records")
    print(f"   Split ratio     : {train_size/(train_size+test_size)*100:.0f}% / {test_size/(train_size+test_size)*100:.0f}%")
    return agg

if __name__ == "__main__":
    load_and_process()