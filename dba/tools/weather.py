"""
Weather Tool – uses Open-Meteo API (free, no key required).
"""

from __future__ import annotations

import httpx
from loguru import logger


async def get_weather(location: str) -> str:
    """
    Get current weather and basic forecast for a location.
    Geocodes the location via Open-Meteo's geocoding API, then fetches weather.
    """
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # Geocode
            geo_resp = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1, "language": "en", "format": "json"},
            )
            geo_resp.raise_for_status()
            geo_data = geo_resp.json()

            if not geo_data.get("results"):
                return f"Location '{location}' not found."

            result = geo_data["results"][0]
            lat = result["latitude"]
            lon = result["longitude"]
            name = result.get("name", location)
            country = result.get("country", "")

            # Fetch weather
            weather_resp = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
                    "hourly": "temperature_2m",
                    "forecast_days": 1,
                    "wind_speed_unit": "mph",
                    "temperature_unit": "celsius",
                },
            )
            weather_resp.raise_for_status()
            weather = weather_resp.json()

        current = weather.get("current", {})
        temp = current.get("temperature_2m", "N/A")
        humidity = current.get("relative_humidity_2m", "N/A")
        wind = current.get("wind_speed_10m", "N/A")
        code = current.get("weather_code", 0)

        condition = _weather_code_to_str(code)

        return (
            f"Weather in {name}, {country}:\n"
            f"  Condition: {condition}\n"
            f"  Temperature: {temp}°C\n"
            f"  Humidity: {humidity}%\n"
            f"  Wind: {wind} mph"
        )

    except httpx.HTTPError as exc:
        logger.warning(f"WeatherTool HTTP error: {exc}")
        return f"Weather fetch failed: {exc}"
    except Exception as exc:
        logger.warning(f"WeatherTool error: {exc}")
        return f"Weather fetch failed: {exc}"


def _weather_code_to_str(code: int) -> str:
    """WMO weather code to human-readable string."""
    table = {
        0: "Clear sky",
        1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Icy fog",
        51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
        61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
        71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
        80: "Slight showers", 81: "Moderate showers", 82: "Violent showers",
        95: "Thunderstorm", 96: "Thunderstorm with hail",
    }
    return table.get(code, f"Weather code {code}")
