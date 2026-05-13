# backend/notify_drivers.py

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
from datetime import datetime, timedelta
from backend.allocate_drivers import allocate_next_hour

# ── 50 diverse NYC driver profiles ────────────────────────────────
SAMPLE_DRIVERS = [
    # Indian / South Asian
    {"id": "DRV001", "name": "Priya Nair"},
    {"id": "DRV002", "name": "Rajesh Patel"},
    {"id": "DRV003", "name": "Anita Sharma"},
    {"id": "DRV004", "name": "Vikram Singh"},
    {"id": "DRV005", "name": "Deepa Menon"},
    {"id": "DRV006", "name": "Arjun Iyer"},
    {"id": "DRV007", "name": "Kavitha Reddy"},
    {"id": "DRV008", "name": "Suresh Kumar"},
    {"id": "DRV009", "name": "Meera Pillai"},
    {"id": "DRV010", "name": "Ravi Krishnan"},
    # Hispanic / Latino
    {"id": "DRV011", "name": "Carlos Mendez"},
    {"id": "DRV012", "name": "Maria Santos"},
    {"id": "DRV013", "name": "Jose Rivera"},
    {"id": "DRV014", "name": "Elena Torres"},
    {"id": "DRV015", "name": "Miguel Reyes"},
    {"id": "DRV016", "name": "Sofia Gutierrez"},
    {"id": "DRV017", "name": "Luis Morales"},
    {"id": "DRV018", "name": "Carmen Vasquez"},
    {"id": "DRV019", "name": "Diego Herrera"},
    {"id": "DRV020", "name": "Isabela Romero"},
    # Black / African American / African
    {"id": "DRV021", "name": "Marcus Johnson"},
    {"id": "DRV022", "name": "Aisha Thompson"},
    {"id": "DRV023", "name": "David Okafor"},
    {"id": "DRV024", "name": "Fatima Hassan"},
    {"id": "DRV025", "name": "Kwame Asante"},
    {"id": "DRV026", "name": "Zara Williams"},
    {"id": "DRV027", "name": "Kofi Mensah"},
    {"id": "DRV028", "name": "Amara Diallo"},
    {"id": "DRV029", "name": "Jabari Brown"},
    {"id": "DRV030", "name": "Nia Robinson"},
    # White / European
    {"id": "DRV031", "name": "James Rivera"},
    {"id": "DRV032", "name": "Robert Kim"},
    {"id": "DRV033", "name": "Dmitri Volkov"},
    {"id": "DRV034", "name": "Anna Kowalski"},
    {"id": "DRV035", "name": "Michael O'Brien"},
    {"id": "DRV036", "name": "Sarah Mitchell"},
    {"id": "DRV037", "name": "Peter Novak"},
    {"id": "DRV038", "name": "Laura Becker"},
    {"id": "DRV039", "name": "Sean Murphy"},
    {"id": "DRV040", "name": "Emma Larsson"},
    # East / Southeast Asian
    {"id": "DRV041", "name": "Wei Chen"},
    {"id": "DRV042", "name": "Lee Wong"},
    {"id": "DRV043", "name": "Yuki Tanaka"},
    {"id": "DRV044", "name": "Min-Jun Park"},
    {"id": "DRV045", "name": "Linh Nguyen"},
    # Middle Eastern
    {"id": "DRV046", "name": "Ahmed Al-Rashid"},
    {"id": "DRV047", "name": "Layla Khalil"},
    {"id": "DRV048", "name": "Omar Farouq"},
    {"id": "DRV049", "name": "Nadia Haddad"},
    {"id": "DRV050", "name": "Tariq Malik"},
]

# ── Real NYC landmarks + street intersections per zone ─────────────
LANDMARKS = {
    "Midtown":        ["7th Ave & W 42nd St (Times Square)", "Vanderbilt Ave & E 42nd St (Grand Central)", "5th Ave & 49th St (Rockefeller Center)", "W 34th St & 7th Ave (Macy's Herald Square)"],
    "JFK":            ["JFK Terminal 1 Arrivals", "JFK Terminal 4 — International Arrivals", "JFK Terminal 8 — American Airlines", "AirTrain JFK Jamaica Station"],
    "LaGuardia":      ["LGA Terminal B — United/Air Canada", "LGA Terminal C — Delta Main", "LGA Central Terminal pickup loop"],
    "Upper East":     ["5th Ave & E 82nd St (Met Museum)", "Lexington Ave & E 86th St", "E 72nd St & Park Ave", "3rd Ave & E 79th St"],
    "Upper West":     ["Broadway & W 72nd St", "Columbus Ave & W 66th St (Lincoln Center)", "W 86th St & Central Park West", "Amsterdam Ave & W 79th St"],
    "Downtown":       ["Broadway & Wall St", "Fulton St & Broadway (Fulton Center)", "West St & Liberty St (WTC)", "Nassau St & John St"],
    "Financial":      ["Broad St & Exchange Pl (NYSE)", "Water St & Wall St", "State St & Whitehall St (Battery Park)"],
    "Brooklyn":       ["Brooklyn Bridge entrance — Adams St", "Flatbush Ave & Atlantic Ave (Barclays)", "Bedford Ave & N 7th St"],
    "Williamsburg":   ["Bedford Ave & Metropolitan Ave", "Driggs Ave & N 9th St", "Williamsburg Bridge — Broadway exit"],
    "Harlem":         ["125th St & Malcolm X Blvd", "Adam Clayton Powell Jr Blvd & 125th St (Apollo)", "Lenox Ave & 116th St"],
    "Astoria":        ["31st Ave & Steinway St", "Astoria Park South & 19th St", "30th Ave & 31st St station"],
    "Flushing":       ["Main St & Roosevelt Ave (Flushing Main)", "Willets Point Blvd (Citi Field)", "College Point Blvd & Northern Blvd"],
    "Bronx":          ["E 161st St & River Ave (Yankee Stadium)", "149th St & 3rd Ave (hub)", "Fordham Rd & Grand Concourse"],
    "Union Sq":       ["Union Square West & E 14th St", "Park Ave S & E 17th St", "Broadway & E 14th St"],
    "Chelsea":        ["9th Ave & W 15th St (Chelsea Market)", "10th Ave & W 30th St (Hudson Yards)", "W 23rd St & 7th Ave"],
    "Penn":           ["W 34th St & 8th Ave (Penn Station)", "7th Ave & W 33rd St (MSG)", "W 31st St & 7th Ave"],
    "Lincoln":        ["Broadway & W 65th St (Lincoln Center)", "Columbus Circle & Central Park SW", "W 60th St & Columbus Ave"],
    "East Village":   ["Ave A & E 7th St", "St Marks Pl & 2nd Ave", "Tompkins Square Park — Ave B entrance"],
    "Greenwich":      ["Bleecker St & MacDougal St", "W 4th St & 6th Ave (West 4th Station)", "Christopher St & 7th Ave S"],
    "SoHo":           ["Prince St & Broadway", "Spring St & West Broadway", "Houston St & Wooster St"],
    "Battery":        ["Battery Park — State St entrance", "Peter Minuit Plaza (Staten Island Ferry)", "Whitehall St & South Ferry"],
    "Queensboro":     ["Queens Plaza N & 23rd St", "Queens Blvd & Northern Blvd", "Jackson Ave & 44th Dr (LIC)"],
    "Jamaica":        ["Jamaica Ave & 165th St", "Sutphin Blvd & Archer Ave (AirTrain)", "Jamaica Center — Parsons/Archer"],
    "Howard Beach":   ["Howard Beach — JFK station", "Cross Bay Blvd & 165th Ave"],
    "Soundview":      ["Soundview Ave & Story Ave", "Bruckner Blvd & Soundview Ave"],
    "Riverdale":      ["Riverdale Ave & W 254th St", "Henry Hudson Pkwy & W 246th St"],
    "Staten Island":  ["St George Ferry Terminal", "Richmond Terrace & Bay St", "Victory Blvd & Jewett Ave"],
}

# ── ETA lookup by zone type (minutes, miles) ──────────────────────
ETA_PROFILES = {
    "HIGH":   [(3, 0.8), (4, 1.1), (5, 1.4), (6, 1.6)],
    "MEDIUM": [(6, 1.5), (8, 2.1), (10, 2.6), (12, 3.0)],
    "LOW":    [(10, 2.5), (13, 3.2), (15, 3.8), (18, 4.5)],
}

def get_landmark(zone_name):
    for keyword, landmarks in LANDMARKS.items():
        if keyword.lower() in zone_name.lower():
            return random.choice(landmarks)
    return f"{zone_name} — nearest intersection"

def get_eta(priority):
    profile = ETA_PROFILES.get(priority, ETA_PROFILES["MEDIUM"])
    eta_min, dist_mi = random.choice(profile)
    # add small jitter to make it look real
    eta_min  = eta_min  + random.randint(-1, 2)
    dist_mi  = round(dist_mi + random.uniform(-0.1, 0.3), 1)
    eta_min  = max(1, eta_min)
    dist_mi  = max(0.3, dist_mi)
    return eta_min, dist_mi

def gen_driver_profile(driver):
    """Attach a realistic rating and trip count to a driver."""
    # Seed by driver ID so the same driver always has same stats
    seed = int(driver["id"].replace("DRV", ""))
    rng  = random.Random(seed)
    rating    = round(rng.uniform(4.2, 5.0), 1)
    trips     = rng.randint(312, 4850)
    return rating, trips

def notify_top_zones(total_drivers=300, top_n=5,
                     temperature=65.0, precipitation=0.0, wind_speed=8.0):
    allocation = allocate_next_hour(
        total_drivers=total_drivers,
        temperature=temperature,
        precipitation=precipitation,
        wind_speed=wind_speed
    )
    top_df    = allocation.head(top_n)
    next_hour = (datetime.now() + timedelta(hours=1)).hour

    notifications = []
    drivers = SAMPLE_DRIVERS.copy()
    random.shuffle(drivers)
    idx = 0

    for _, row in top_df.iterrows():
        landmark = get_landmark(row["zone"])
        for _ in range(min(3, row["allocated_drivers"])):
            if idx >= len(drivers):
                idx = 0  # cycle if more slots than sample drivers
            driver  = drivers[idx]
            eta_min, dist_mi = get_eta(row["priority"])
            rating, trips    = gen_driver_profile(driver)

            notifications.append({
                "driver_id":         driver["id"],
                "driver_name":       driver["name"],
                "driver_rating":     rating,
                "driver_trips":      trips,
                "target_zone":       row["zone"],
                "landmark":          landmark,
                "predicted_demand":  int(row["predicted_demand"]),
                "allocated_drivers": int(row["allocated_drivers"]),
                "priority":          row["priority"],
                "hour":              next_hour,
                "eta_minutes":       eta_min,
                "distance_miles":    dist_mi,
            })
            idx += 1

    return notifications, top_df


if __name__ == "__main__":
    print("\n🔔 DRIVER NOTIFICATIONS — TOP 5 ZONES")
    print("=" * 60)

    notifications, top_df = notify_top_zones(
        total_drivers=300, top_n=5,
        temperature=60.0, precipitation=0.8
    )

    print(f"\n📣 Top zones for next hour:")
    for _, row in top_df.iterrows():
        emoji = "🔴" if row["priority"]=="HIGH" else "🟡" if row["priority"]=="MEDIUM" else "🟢"
        print(f"   {emoji} {row['zone']:<35} {row['predicted_demand']:>4} rides → {row['allocated_drivers']} drivers")

    print(f"\n📱 Sample notifications ({len(notifications)} drivers):")
    print("-" * 60)
    for n in notifications[:6]:
        stars = "⭐" * int(n["driver_rating"]) + f" ({n['driver_rating']})"
        print(f"""
  👤 {n['driver_name']} ({n['driver_id']})  {stars}  |  {n['driver_trips']:,} trips
  📍 Zone   : {n['target_zone']}
  🏛️  Meet at : {n['landmark']}
  🚗 ETA    : {n['eta_minutes']} min  ({n['distance_miles']} mi away)
  📊 Demand : ~{n['predicted_demand']} rides  |  Priority: {n['priority']}
  ⏰ Hour   : {n['hour']:02d}:00
""")