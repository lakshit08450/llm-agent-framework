"""
tools/weather.py

Weather lookup tool using Open-Meteo (no API key required, good default
for a framework demo) with a geocoding step to resolve city names.

TODO: If you want to swap in a keyed provider (OpenWeatherMap, etc.),
replace _fetch_weather() and pull the key via your existing KeyStore, e.g.:

    from core.keystore import KeyStore
    api_key = KeyStore.get("OPENWEATHER_API_KEY")

I haven't seen core/keystore.py's interface yet, so this stays
key-independent for now.
"""

from __future__ import annotations

from typing import Any, Dict

import urllib.request
import urllib.parse
import json

from tools.base_tool import ToolDefinition

_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def _http_get_json(url: str, params: Dict[str, Any]) -> Dict[str, Any]:
    query = urllib.parse.urlencode(params)
    full_url = f"{url}?{query}"
    with urllib.request.urlopen(full_url, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_weather(city: str) -> Dict[str, Any]:
    try:
        geo = _http_get_json(_GEOCODE_URL, {"name": city, "count": 1})
        results = geo.get("results")
        if not results:
            return {"error": f"Could not find location: {city}"}

        lat = results[0]["latitude"]
        lon = results[0]["longitude"]
        resolved_name = results[0].get("name", city)

        weather = _http_get_json(
            _WEATHER_URL,
            {"latitude": lat, "longitude": lon, "current_weather": "true"},
        )
        current = weather.get("current_weather", {})
        return {
            "city": resolved_name,
            "temperature_celsius": current.get("temperature"),
            "windspeed_kmh": current.get("windspeed"),
            "weathercode": current.get("weathercode"),
        }
    except Exception as e:
        return {"error": f"Weather lookup failed: {e}"}


weather_tool = ToolDefinition(
    name="weather",
    description="Gets the current weather for a given city name.",
    parameters={
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "City name, e.g. 'Chennai' or 'London'.",
            }
        },
        "required": ["city"],
    },
    run=_get_weather,
)
