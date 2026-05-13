# backend/api.py

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, request
from flask_cors import CORS
from datetime import datetime, timedelta

try:
    import pytz
    NYC_TZ = pytz.timezone("America/New_York")
    def nyc_now():
        return datetime.now(NYC_TZ)
except ImportError:
    # Fallback: read UTC and subtract 5h (EST) — install pytz for DST accuracy
    def nyc_now():
        return datetime.utcnow() - timedelta(hours=5)

from backend.forecast import next_hour_forecast, day_ahead_forecast
from backend.allocate_drivers import allocate_next_hour, allocate_day_ahead
from backend.notify_drivers import notify_top_zones

app = Flask(__name__)
CORS(app)

def weather_params(request):
    return {
        "temperature":   float(request.args.get("temperature", 65.0)),
        "precipitation": float(request.args.get("precipitation", 0.0)),
        "wind_speed":    float(request.args.get("wind_speed", 8.0)),
    }

@app.route("/")
def index():
    return jsonify({
        "project":   "UrbanRideAI — NYC",
        "version":   "1.0",
        "endpoints": [
            "GET /forecast/next-hour",
            "GET /forecast/day-ahead",
            "GET /allocate/next-hour?drivers=300",
            "GET /allocate/day-ahead?drivers=500",
            "GET /notify?drivers=300&top_n=5",
            "GET /summary"
        ]
    })

@app.route("/forecast/next-hour")
def forecast_next_hour():
    w   = weather_params(request)
    df  = next_hour_forecast(**w)
    now = nyc_now()
    return jsonify({
        "forecast_hour": (now + timedelta(hours=1)).hour,
        "generated_at":  now.isoformat(),
        "conditions":    w,
        "total_zones":   min(len(df), 20),
        "results": df.head(20)[["zone","hour","predicted_demand"]].to_dict(orient="records")
    })

@app.route("/forecast/day-ahead")
def forecast_day_ahead():
    w      = weather_params(request)
    df     = day_ahead_forecast(**w)

    # Per-zone total demand across all 24 hours tomorrow
    zone_totals = (
        df.groupby("zone")["predicted_demand"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"predicted_demand": "total_demand"})
    )

    # Hourly citywide totals (for bar chart)
    hourly = df.groupby("hour")["predicted_demand"].sum().reset_index()

    return jsonify({
        "target_date":    str((nyc_now() + timedelta(days=1)).date()),
        "conditions":     w,
        # top_zones kept as dict for backwards compat with existing table
        "top_zones":      zone_totals.head(20).set_index("zone")["total_demand"].to_dict(),
        # zone_demand: full array with ALL zones for heatmap
        "zone_demand":    zone_totals.head(20).to_dict(orient="records"),
        "hourly_summary": hourly.to_dict(orient="records")
    })

@app.route("/allocate/next-hour")
def allocate_next():
    w             = weather_params(request)
    total_drivers = int(request.args.get("drivers", 300))
    df            = allocate_next_hour(total_drivers=total_drivers, **w)
    now           = nyc_now()
    return jsonify({
        "total_drivers":  total_drivers,
        "forecast_hour":  (now + timedelta(hours=1)).hour,
        "allocations":    df.head(20)[[
            "zone", "predicted_demand",
            "allocated_drivers", "drivers_needed",
            "extra_drivers_required", "priority"
        ]].to_dict(orient="records")
    })

@app.route("/allocate/day-ahead")
def allocate_day():
    w             = weather_params(request)
    total_drivers = int(request.args.get("drivers", 500))
    df            = allocate_day_ahead(total_drivers=total_drivers, **w)
    summary = df.groupby("hour").agg(
        total_demand=("predicted_demand","sum"),
        total_drivers=("allocated_drivers","sum"),
        total_extra=("extra_drivers_required","sum")
    ).reset_index()
    return jsonify({
        "total_drivers":  total_drivers,
        "target_date":    str((nyc_now() + timedelta(days=1)).date()),
        "hourly_summary": summary.to_dict(orient="records")
    })

@app.route("/notify")
def notify():
    w             = weather_params(request)
    total_drivers = int(request.args.get("drivers", 300))
    top_n         = int(request.args.get("top_n", 5))
    notifications, top_df = notify_top_zones(
        total_drivers=total_drivers, top_n=top_n, **w
    )
    return jsonify({
        "total_notified": len(notifications),
        "top_zones":      top_df[[
            "zone","predicted_demand","allocated_drivers","priority"
        ]].to_dict(orient="records"),
        "notifications":  notifications
    })

@app.route("/summary")
def summary():
    w    = weather_params(request)
    df   = next_hour_forecast(**w)
    top5 = df.head(5)[["zone","predicted_demand"]].to_dict(orient="records")
    now  = nyc_now()
    return jsonify({
        "generated_at":        now.isoformat(),
        "next_hour":           (now + timedelta(hours=1)).hour,
        "conditions":          w,
        "top_5_zones":         top5,
        "total_zones_tracked": len(df)
    })

@app.route("/heatmap")
def heatmap():
    from backend.zones_config import NYC_ZONES
    w    = weather_params(request)
    mode = request.args.get("mode", "next-hour")   # next-hour | day-ahead
    now  = nyc_now()

    if mode == "day-ahead":
        df = day_ahead_forecast(**w)
        # Sum demand across all 24 hours per zone
        zone_demand = df.groupby("zone")["predicted_demand"].sum().to_dict()
        label = "Day-Ahead Total Demand"
    else:
        df = next_hour_forecast(**w)
        zone_demand = df.set_index("zone")["predicted_demand"].to_dict()
        label = f"Next-Hour Demand (hour {(now + timedelta(hours=1)).hour:02d})"

    points = []
    for zone_name, cfg in NYC_ZONES.items():
        demand = zone_demand.get(zone_name, 0)
        points.append({
            "zone":     zone_name,
            "borough":  cfg["borough"],
            "lat":      cfg["lat"],
            "lon":      cfg["lon"],
            "demand":   int(demand),
            "landmark": cfg["landmarks"][0] if cfg["landmarks"] else "",
        })

    max_demand = max((p["demand"] for p in points), default=1)
    return jsonify({
        "mode":       mode,
        "label":      label,
        "max_demand": max_demand,
        "points":     sorted(points, key=lambda p: p["demand"], reverse=True),
    })

@app.route("/weather")
def get_weather():
    from backend.weather import get_nyc_weather
    return jsonify(get_nyc_weather())   # weather.py already handles all fields

if __name__ == "__main__":
    now = nyc_now()
    print("\n🌆 UrbanRideAI NYC — API Server")
    print("=" * 40)
    print(f"NYC time: {now.strftime('%Y-%m-%d %I:%M:%S %p')}")
    print("Running at: http://localhost:8000")
    app.run(debug=True, port=8000)