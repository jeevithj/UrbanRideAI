# backend/events_integration.py

import pandas as pd
import numpy as np
import requests
from datetime import datetime
import os

# Zone to Borough mapping for matching events to taxi zones
BOROUGH_MAP = {
    "Manhattan": "Manhattan",
    "Brooklyn": "Brooklyn",
    "Queens": "Queens",
    "Bronx": "Bronx",
    "Staten Island": "Staten Island"
}

# High impact event types that affect taxi demand
HIGH_IMPACT_TYPES = [
    "parade", "marathon", "concert", "festival", "fireworks",
    "demonstration", "race", "procession", "fair", "ceremony",
    "film", "street fair", "block party", "athletic"
]

def fetch_nyc_events(year=2023):
    """Fetch real NYC permitted events for any given year from NYC Open Data API"""
    print(f"\n📅 Fetching NYC Permitted Events for {year}...")

    start = f"{year}-01-01T00:00:00.000"
    end   = f"{year}-12-31T23:59:59.000"

    url = (
        f"https://data.cityofnewyork.us/resource/tvpp-9vvx.csv"
        f"?$where=start_date_time between '{start}' and '{end}'"
        f"&$limit=100000"
    )

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        from io import StringIO
        df = pd.read_csv(StringIO(response.text))
        print(f"   ✅ Fetched {len(df):,} events for {year}")
        return df
    except Exception as e:
        print(f"   ⚠️ API fetch failed: {e}")
        print(f"   Using fallback major events list...")
        return None

def process_events(df, year=2023):
    """Process raw events into date-level impact flags"""

    if df is None or len(df) == 0:
        print("   Using fallback major events...")
        return get_fallback_events(year)

    print(f"   Processing {len(df):,} events...")

    # Parse dates
    df["start_date_time"] = pd.to_datetime(df["start_date_time"], errors="coerce")
    df["end_date_time"]   = pd.to_datetime(df["end_date_time"],   errors="coerce")
    df = df.dropna(subset=["start_date_time"])

    df["date"]    = df["start_date_time"].dt.date
    df["hour"]    = df["start_date_time"].dt.hour
    df["borough"] = df["event_borough"].str.strip()

    # Classify impact level
    def get_impact(row):
        name = str(row.get("event_name","")).lower()
        etype = str(row.get("event_type","")).lower()
        text = name + " " + etype

        # High impact events
        high_keywords = ["marathon","parade","fireworks","concert","festival",
                        "pride","superbowl","new year","4th of july","thanksgiving",
                        "us open","half marathon","bike tour","street fair"]
        if any(k in text for k in high_keywords):
            return 2  # HIGH impact

        # Medium impact
        med_keywords = ["athletic","race","procession","demonstration","ceremony",
                       "film","fair","block party","special event"]
        if any(k in text for k in med_keywords):
            return 1  # MEDIUM impact

        return 0  # LOW/NO impact

    df["impact"] = df.apply(get_impact, axis=1)

    # Filter to medium/high impact only
    df_impact = df[df["impact"] > 0].copy()
    print(f"   High/Medium impact events: {len(df_impact):,}")

    # Create date-borough-hour level flags
    event_flags = df_impact.groupby(["date","borough"]).agg(
        event_count=("event_id","count"),
        max_impact=("impact","max")
    ).reset_index()

    print(f"   Event date-borough combinations: {len(event_flags):,}")
    return event_flags

def get_fallback_events(year):
    """Fallback: hardcoded major NYC events if API fails"""
    print(f"   Building fallback events for {year}...")

    # These are always in the same approximate time — adjust year
    events = [
        {"date": f"{year}-01-01", "borough": "Manhattan", "event_count": 5, "max_impact": 2},
        {"date": f"{year}-03-17", "borough": "Manhattan", "event_count": 3, "max_impact": 2},
        {"date": f"{year}-06-11", "borough": "Manhattan", "event_count": 4, "max_impact": 2},
        {"date": f"{year}-07-04", "borough": "Manhattan", "event_count": 5, "max_impact": 2},
        {"date": f"{year}-11-05", "borough": "Manhattan", "event_count": 8, "max_impact": 2},
        {"date": f"{year}-11-05", "borough": "Brooklyn",  "event_count": 6, "max_impact": 2},
        {"date": f"{year}-11-05", "borough": "Queens",    "event_count": 6, "max_impact": 2},
        {"date": f"{year}-11-23", "borough": "Manhattan", "event_count": 5, "max_impact": 2},
        {"date": f"{year}-12-31", "borough": "Manhattan", "event_count": 8, "max_impact": 2},
    ]
    df = pd.DataFrame(events)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df

def merge_events_with_rides(rides_path, events_df, output_path):
    """Merge event flags into the processed rides dataset"""
    print(f"\n🔗 Merging events with ride data...")

    rides = pd.read_csv(rides_path)
    rides["date"] = pd.to_datetime(rides["date"]).dt.date

    # Merge on date + borough
    rides_merged = rides.merge(
        events_df[["date","borough","max_impact"]],
        left_on=["date","Borough"],
        right_on=["date","borough"],
        how="left"
    )

    # Fill missing with 0
    rides_merged["is_event"] = rides_merged["max_impact"].fillna(0).astype(int)
    rides_merged = rides_merged.drop(columns=["borough","max_impact"], errors="ignore")

    event_days = (rides_merged["is_event"] > 0).sum()
    total      = len(rides_merged)
    print(f"   Total records     : {total:,}")
    print(f"   Records with event: {event_days:,} ({event_days/total*100:.1f}%)")
    print(f"   Non-event records : {total-event_days:,}")

    rides_merged.to_csv(output_path, index=False)

    # Also update train/test splits
    train = rides_merged[rides_merged["month"] <= 8]
    test  = rides_merged[rides_merged["month"] > 8]
    train.to_csv("data/train_data.csv", index=False)
    test.to_csv("data/test_data.csv",   index=False)

    print(f"   ✅ Saved to {output_path}")
    print(f"   ✅ Updated train/test splits")
    return rides_merged

def analyze_event_impact(rides_df):
    """Analyze how events affect taxi demand"""
    print(f"\n📊 EVENT IMPACT ANALYSIS")
    print("="*50)

    event    = rides_df[rides_df["is_event"] > 0]["demand"]
    no_event = rides_df[rides_df["is_event"] == 0]["demand"]

    print(f"   Avg demand on EVENT days    : {event.mean():.1f} rides/zone/hour")
    print(f"   Avg demand on NON-EVENT days: {no_event.mean():.1f} rides/zone/hour")
    lift = (event.mean() - no_event.mean()) / no_event.mean() * 100
    print(f"   Demand LIFT on event days   : +{lift:.1f}%")

    print(f"\n   Borough breakdown:")
    for borough in rides_df["Borough"].unique():
        b_df     = rides_df[rides_df["Borough"]==borough]
        b_event  = b_df[b_df["is_event"]>0]["demand"].mean()
        b_normal = b_df[b_df["is_event"]==0]["demand"].mean()
        if pd.notna(b_event) and pd.notna(b_normal) and b_normal > 0:
            b_lift = (b_event - b_normal) / b_normal * 100
            print(f"   {borough:<20} Event: {b_event:.1f}  Normal: {b_normal:.1f}  Lift: +{b_lift:.1f}%")

    print("="*50)

if __name__ == "__main__":
    print("\n🗽 NYC Events Integration")
    print("="*50)

    # Step 1: Fetch real events from NYC Open Data
    raw_events = fetch_nyc_events(year=2023)

    # Step 2: Process into impact flags
    event_flags = process_events(raw_events, year=2023)

    # Step 3: Save events file
    os.makedirs("data", exist_ok=True)
    event_flags.to_csv("data/nyc_events_2023.csv", index=False)
    print(f"\n✅ Events saved to data/nyc_events_2023.csv")

    # Step 4: Merge with ride data
    rides = merge_events_with_rides(
        rides_path="data/processed_rides.csv",
        events_df=event_flags,
        output_path="data/processed_rides.csv"
    )

    # Step 5: Analyze impact
    analyze_event_impact(rides)

    print("\n✅ Events integration complete!")
    print("   Now retrain the model with: python backend/train_model.py")