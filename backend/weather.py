# backend/weather.py

import requests

NYC_LAT = 40.7128
NYC_LON = -74.0060

def get_nyc_weather():
    """Fetch real-time NYC weather from Open-Meteo (no API key needed)."""
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={NYC_LAT}&longitude={NYC_LON}"
        f"&current=temperature_2m,precipitation,windspeed_10m,weathercode,relativehumidity_2m"
        f"&temperature_unit=fahrenheit"
        f"&windspeed_unit=mph"
        f"&precipitation_unit=inch"
        f"&timezone=America/New_York"
    )

    # Try with increasing timeouts — gives a real chance before failing silently
    for timeout in [5, 10, 15]:
        try:
            res  = requests.get(url, timeout=timeout)
            res.raise_for_status()
            data = res.json()
            curr = data["current"]
            return {
                "temperature":   round(curr["temperature_2m"], 1),
                "precipitation": round(curr["precipitation"], 2),
                "wind_speed":    round(curr["windspeed_10m"], 1),
                "humidity":      curr["relativehumidity_2m"],
                "description":   weather_description(curr["weathercode"]),
                "success":       True
            }
        except requests.exceptions.ConnectTimeout:
            continue          # try next timeout silently
        except requests.exceptions.ConnectionError:
            break             # no point retrying if host is unreachable
        except Exception:
            break

    # Silent fallback — dashboard will use manual slider values
    return {
        "temperature":   65.0,
        "precipitation": 0.0,
        "wind_speed":    8.0,
        "humidity":      50,
        "description":   "Unavailable",
        "success":       False
    }

def weather_description(code):
    codes = {
        0:"Clear Sky", 1:"Mainly Clear", 2:"Partly Cloudy", 3:"Overcast",
        45:"Foggy", 48:"Icy Fog", 51:"Light Drizzle", 53:"Drizzle",
        55:"Heavy Drizzle", 61:"Light Rain", 63:"Rain", 65:"Heavy Rain",
        71:"Light Snow", 73:"Snow", 75:"Heavy Snow", 80:"Rain Showers",
        81:"Heavy Showers", 82:"Violent Showers", 95:"Thunderstorm",
    }
    return codes.get(code, f"Code {code}")

if __name__ == "__main__":
    w = get_nyc_weather()
    print("\n🌤️  Current NYC Weather (Real-Time):")
    print(f"   Temperature  : {w['temperature']}°F")
    print(f"   Description  : {w['description']}")
    print(f"   Wind Speed   : {w['wind_speed']} mph")
    print(f"   Precipitation: {w['precipitation']} in")
    print(f"   Humidity     : {w['humidity']}%")
    print(f"   Success      : {w['success']}")