# backend/zones_config.py
# Zone names match exactly what the ML model was trained on (TLC zone names)

NYC_ZONES = {
    "JFK Airport":                  {"borough": "Queens",    "lat": 40.6413, "lon": -73.7781, "landmarks": ["JFK Terminal 4", "AirTrain Station"],        "base_demand": 85, "peak_hours": [15,16,19,22]},
    "Upper East Side South":        {"borough": "Manhattan", "lat": 40.7644, "lon": -73.9593, "landmarks": ["E 72nd St", "E 86th St Station"],             "base_demand": 90, "peak_hours": [14,15,17,18]},
    "Midtown Center":               {"borough": "Manhattan", "lat": 40.7549, "lon": -73.9840, "landmarks": ["Times Square", "7th Ave"],                    "base_demand": 95, "peak_hours": [16,17,18,19]},
    "Upper East Side North":        {"borough": "Manhattan", "lat": 40.7736, "lon": -73.9566, "landmarks": ["Metropolitan Museum", "96th St"],             "base_demand": 88, "peak_hours": [15,16,17,18]},
    "Midtown East":                 {"borough": "Manhattan", "lat": 40.7518, "lon": -73.9706, "landmarks": ["Grand Central Terminal", "E 42nd St"],        "base_demand": 85, "peak_hours": [17,18,19,20]},
    "LaGuardia Airport":            {"borough": "Queens",    "lat": 40.7769, "lon": -73.8740, "landmarks": ["LGA Terminal B", "LGA Terminal C"],           "base_demand": 80, "peak_hours": [14,15,16,20]},
    "Penn Station/Madison Sq West": {"borough": "Manhattan", "lat": 40.7484, "lon": -73.9967, "landmarks": ["Penn Station", "Madison Square Garden"],      "base_demand": 82, "peak_hours": [11,17,18,19]},
    "Lincoln Square East":          {"borough": "Manhattan", "lat": 40.7720, "lon": -73.9826, "landmarks": ["Lincoln Center", "W 65th St"],                "base_demand": 78, "peak_hours": [17,18,21,22]},
    "Times Sq/Theatre District":    {"borough": "Manhattan", "lat": 40.7580, "lon": -73.9855, "landmarks": ["Broadway & 45th", "TKTS Booth"],              "base_demand": 92, "peak_hours": [17,18,21,22]},
    "Midtown North":                {"borough": "Manhattan", "lat": 40.7614, "lon": -73.9776, "landmarks": ["Rockefeller Center", "5th Ave"],              "base_demand": 80, "peak_hours": [16,17,18,19]},
    "Murray Hill":                  {"borough": "Manhattan", "lat": 40.7473, "lon": -73.9773, "landmarks": ["E 34th St", "NYU Langone"],                   "base_demand": 72, "peak_hours": [16,17,18,19]},
    "Upper West Side South":        {"borough": "Manhattan", "lat": 40.7831, "lon": -73.9812, "landmarks": ["W 72nd St", "Riverside Park"],                "base_demand": 75, "peak_hours": [14,15,17,18]},
    "East Chelsea":                 {"borough": "Manhattan", "lat": 40.7465, "lon": -73.9956, "landmarks": ["Chelsea Market", "W 23rd St"],                "base_demand": 70, "peak_hours": [17,18,19,20]},
    "Union Sq":                     {"borough": "Manhattan", "lat": 40.7359, "lon": -73.9911, "landmarks": ["Union Square Park", "14th St Station"],       "base_demand": 74, "peak_hours": [17,18,19,20]},
    "Clinton East":                 {"borough": "Manhattan", "lat": 40.7626, "lon": -73.9912, "landmarks": ["W 42nd–50th St (East)", "8th Ave"],           "base_demand": 68, "peak_hours": [18,21,22,23]},
    "Midtown South":                {"borough": "Manhattan", "lat": 40.7484, "lon": -73.9890, "landmarks": ["Herald Square", "Macy's"],                    "base_demand": 76, "peak_hours": [17,18,19,20]},
    "Lenox Hill West":              {"borough": "Manhattan", "lat": 40.7702, "lon": -73.9643, "landmarks": ["Lenox Hill Hospital", "E 77th St"],           "base_demand": 65, "peak_hours": [15,17,18,19]},
    "West Village":                 {"borough": "Manhattan", "lat": 40.7344, "lon": -74.0054, "landmarks": ["Bleecker St", "Hudson St"],                   "base_demand": 62, "peak_hours": [0,21,22,23]},
    "East Village":                 {"borough": "Manhattan", "lat": 40.7264, "lon": -73.9815, "landmarks": ["St. Marks Place", "Tompkins Square Park"],    "base_demand": 60, "peak_hours": [0,1,22,23]},
    "Gramercy":                     {"borough": "Manhattan", "lat": 40.7382, "lon": -73.9832, "landmarks": ["Gramercy Park", "Irving Place"],              "base_demand": 58, "peak_hours": [18,19,20,21]},
}

ALL_ZONES = list(NYC_ZONES.keys())