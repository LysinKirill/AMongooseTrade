"""Calendar of MOEX equity market trading sessions (main session).

The main trading session on MOEX runs 10:00-18:50 MSK on weekdays, except
holidays. All times in this project are naive UTC (the convention used by
TInvestDataProvider and the candles table), so every function here accepts
UTC datetimes and converts to MSK internally.
"""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import json
import os
from zoneinfo import ZoneInfo

MSK = ZoneInfo("Europe/Moscow")

# Main equity session in MSK: from the open auction at 10:00 until
# the closing auction ends at 18:50.
SESSION_START_MSK = time(hour=10, minute=0)
SESSION_END_MSK = time(hour=18, minute=50)

# UTC equivalents, kept for reference and for cheap checks:
# 10:00 MSK = 07:00 UTC, 18:50 MSK = 15:50 UTC.

# Static list of non-trading days (weekends are handled separately).
# Known MOEX equity market holidays for 2024-2025. The exchange publishes
# the next year's calendar in December; extend this list every year.
# TODO: add 2026-2027 holidays when MOEX publishes the calendars.
MOEX_HOLIDAYS: set[date] = {
    # 2024
    date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4),
    date(2024, 1, 5), date(2024, 1, 8),
    date(2024, 2, 23),
    date(2024, 3, 8),
    date(2024, 4, 29), date(2024, 4, 30),
    date(2024, 5, 1), date(2024, 5, 9), date(2024, 5, 10),
    date(2024, 6, 12),
    date(2024, 11, 4),
    date(2024, 12, 31),
    # 2025
    date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 4),
    date(2025, 1, 5), date(2025, 1, 8),
    date(2025, 3, 8),
    date(2025, 5, 1), date(2025, 5, 2), date(2025, 5, 8), date(2025, 5, 9),
    date(2025, 6, 12), date(2025, 6, 13),
    date(2025, 11, 3), date(2025, 11, 4),
    date(2025, 12, 31),
}


# Non-trading days derived from the stored candle data (see
# `python3 -m ml.data.quality --derive-holidays`). Weekdays where no
# instrument in the database has a single candle are almost certainly
# exchange holidays - much more reliable than maintaining a hand-written
# list for every future year. Static MOEX_HOLIDAYS stays for the periods
# not covered by data and for tests.
DERIVED_HOLIDAYS_PATH = 'ml/data/moex_holidays_derived.json'

_derived_holidays: set[date] | None = None


def load_derived_holidays(path: str) -> set[date]:
    with open(path) as f:
        payload = json.load(f)
    return {date.fromisoformat(d) for d in payload.get('holidays', [])}


def _get_derived_holidays() -> set[date]:
    global _derived_holidays
    if _derived_holidays is None:
        path = os.getenv('MOEX_DERIVED_HOLIDAYS', DERIVED_HOLIDAYS_PATH)
        try:
            _derived_holidays = load_derived_holidays(path)
        except OSError:
            _derived_holidays = set()
    return _derived_holidays


def is_trading_day(day: date) -> bool:
    """True if the MOEX equity market is open on this calendar day."""
    return (day.weekday() < 5
            and day not in MOEX_HOLIDAYS
            and day not in _get_derived_holidays())


def to_msk(dt_utc: datetime) -> datetime:
    """Convert a datetime to MSK. Naive input is assumed to be UTC."""
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    return dt_utc.astimezone(MSK)


def is_trading_time_utc(dt_utc: datetime) -> bool:
    """True if a moment falls inside a main MOEX session.

    Accepts naive (assumed UTC) or aware datetimes.
    """
    msk = to_msk(dt_utc)
    return is_trading_day(msk.date()) and SESSION_START_MSK <= msk.time() < SESSION_END_MSK


@dataclass(frozen=True)
class SessionInterval:
    """One trading session as a naive-UTC half-open interval [start, end)."""
    start: datetime
    end: datetime


def trading_sessions_between_utc(start_utc: datetime, end_utc: datetime) -> list[SessionInterval]:
    """List main sessions fully or partially inside [start_utc, end_utc).

    Intervals are returned in naive UTC, clipped to the requested range.
    """
    if end_utc <= start_utc:
        return []

    # Session spans 07:00-15:50 UTC; walk over UTC days and clip.
    day = (start_utc - timedelta(hours=4)).date()
    last_day = (end_utc - timedelta(hours=4)).date()
    sessions = []
    while day <= last_day:
        if is_trading_day(day):
            session_start = datetime(day.year, day.month, day.day, 7, 0, tzinfo=timezone.utc)
            session_end = session_start.replace(hour=15, minute=50)
            lo = max(session_start, start_utc.replace(tzinfo=timezone.utc) if start_utc.tzinfo is None else start_utc)
            hi = min(session_end, end_utc.replace(tzinfo=timezone.utc) if end_utc.tzinfo is None else end_utc)
            if lo < hi:
                sessions.append(SessionInterval(
                    start=lo.replace(tzinfo=None),
                    end=hi.replace(tzinfo=None),
                ))
        day += timedelta(days=1)
    return sessions


def expected_hourly_candle_starts(day: date) -> list[time]:
    """Hourly candle start times (UTC) the market data should contain for a day.

    An hourly candle exists for every full hour inside the session plus the
    final partial hour containing the session close.
    """
    if not is_trading_day(day):
        return []
    # 10:00-18:50 MSK -> hourly candles start at 07:00..14:00 UTC (full hours)
    # and the last candle at 15:00 UTC covers 15:00-15:50 (the session close).
    return [time(hour=h) for h in range(7, 16)]
