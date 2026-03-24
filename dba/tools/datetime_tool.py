"""
DateTime Tool – no API, uses Python datetime.
"""

from __future__ import annotations

from datetime import datetime, timezone


async def get_datetime(timezone_name: str = "UTC") -> str:
    """Return the current date, time, and weekday."""
    try:
        import zoneinfo

        tz = zoneinfo.ZoneInfo(timezone_name)
        now = datetime.now(tz)
    except Exception:
        now = datetime.now(timezone.utc)
        timezone_name = "UTC"

    return (
        f"Current date and time ({timezone_name}):\n"
        f"  Date: {now.strftime('%Y-%m-%d')}\n"
        f"  Time: {now.strftime('%H:%M:%S')}\n"
        f"  Weekday: {now.strftime('%A')}\n"
        f"  ISO 8601: {now.isoformat()}"
    )
