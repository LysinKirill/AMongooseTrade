"""Quality audit of candle series stored in the local database.

Detects duplicated timestamps, zero/negative volumes, candles with
high < low (or close outside [low, high]) and gaps against expected MOEX
session hours. Pure functions over lists of Candle - unit-testable without
a database; the CLI below reads candles via CandleRepository.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone

from app.configuration.EnvLoader import load_env

from dataAccess.models.candles.Candle import Candle
from dataAccess.models.candles.TimeFrame import TimeFrame
from ml.data.moex_calendar import expected_hourly_candle_starts, trading_sessions_between_utc

# CLI needs the same env vars as the server (PYTHON_DB_*)
load_env()

logger = logging.getLogger(__name__)

_TIMEFRAME_DELTA = {
    TimeFrame.ONE_MINUTE: timedelta(minutes=1),
    TimeFrame.FIVE_MINUTES: timedelta(minutes=5),
    TimeFrame.THIRTY_MINUTES: timedelta(minutes=30),
    TimeFrame.ONE_HOUR: timedelta(hours=1),
}


@dataclass
class CandleQualityReport:
    instrument_id: str
    timeframe: str
    checked_at: datetime
    total: int = 0
    first: datetime | None = None
    last: datetime | None = None
    duplicates: list[datetime] = field(default_factory=list)
    zero_volume: list[datetime] = field(default_factory=list)
    high_below_low: list[datetime] = field(default_factory=list)
    missing_hours: list[datetime] = field(default_factory=list)

    @property
    def has_defects(self) -> bool:
        return bool(self.duplicates or self.zero_volume
                    or self.high_below_low or self.missing_hours)

    def to_dict(self) -> dict:
        iso = lambda dts: [dt.isoformat() for dt in dts]
        return {
            "instrument_id": self.instrument_id,
            "timeframe": self.timeframe,
            "checked_at": self.checked_at.isoformat(),
            "total": self.total,
            "first": self.first.isoformat() if self.first else None,
            "last": self.last.isoformat() if self.last else None,
            "duplicates": iso(self.duplicates),
            "zero_volume": iso(self.zero_volume),
            "high_below_low": iso(self.high_below_low),
            "missing_hours": iso(self.missing_hours),
        }


def _expected_intraday_starts(timeframe: TimeFrame, first: datetime, last: datetime) -> list[datetime]:
    """Expected candle start timestamps between first and last, per MOEX sessions."""
    delta = _TIMEFRAME_DELTA[timeframe]
    expected: list[datetime] = []
    for session in trading_sessions_between_utc(first, last):
        day = (session.start + timedelta(hours=4)).date()
        if timeframe is TimeFrame.ONE_HOUR:
            starts = [datetime.combine(day, t) for t in expected_hourly_candle_starts(day)]
        else:
            starts = []
            current = session.start
            while current < session.end:
                starts.append(current)
                current += delta
        expected.extend(t for t in starts if first <= t <= last)
    return sorted(expected)


def audit_candles(
        instrument_id: str,
        timeframe: TimeFrame,
        candles: list[Candle],
        checked_at: datetime | None = None,
) -> CandleQualityReport:
    report = CandleQualityReport(
        instrument_id=instrument_id,
        timeframe=timeframe.value,
        checked_at=checked_at or datetime.utcnow(),
    )

    def _naive_utc(dt: datetime) -> datetime:
        # timestamptz columns come back tz-aware (UTC); the rest of the
        # codebase works with naive UTC
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt

    candles = [replace(c, timestamp=_naive_utc(c.timestamp)) for c in candles]
    if not candles:
        return report

    report.total = len(candles)
    report.first = candles[0].timestamp
    report.last = candles[-1].timestamp

    seen: set[datetime] = set()
    timestamps: list[datetime] = []
    for candle in candles:
        if candle.timestamp in seen:
            report.duplicates.append(candle.timestamp)
        else:
            seen.add(candle.timestamp)
            timestamps.append(candle.timestamp)

        if candle.volume <= 0:
            report.zero_volume.append(candle.timestamp)
        if candle.high < candle.low or not (candle.low <= candle.close <= candle.high):
            report.high_below_low.append(candle.timestamp)

    if timeframe is TimeFrame.ONE_DAY:
        # daily candles: one per trading day (timestamp = 00:00 of the day);
        # not validated against session hours here
        return report

    present = set(timestamps)
    report.missing_hours = [
        t for t in _expected_intraday_starts(timeframe, report.first, report.last)
        if t not in present
    ]
    return report


def derive_holidays(active_dates: set[date], first: date, last: date) -> list[date]:
    """Weekdays in [first, last] on which no instrument has any candle.

    With a broad instrument universe a weekday without a single candle is
    almost certainly an exchange holiday; individual instrument halts do
    not trigger this because other instruments keep trading.
    """
    holidays: list[date] = []
    day = first
    while day <= last:
        if day.weekday() < 5 and day not in active_dates:
            holidays.append(day)
        day += timedelta(days=1)
    return holidays


def log_report(report: CandleQualityReport) -> None:
    status = "DEFECTS" if report.has_defects else "OK"
    logger.info(
        f"Candle quality [{status}] {report.instrument_id} {report.timeframe}: "
        f"total={report.total}, range={report.first}..{report.last}, "
        f"duplicates={len(report.duplicates)}, zero_volume={len(report.zero_volume)}, "
        f"high_below_low={len(report.high_below_low)}, missing={len(report.missing_hours)}")
    for name in ("duplicates", "zero_volume", "high_below_low", "missing_hours"):
        items = getattr(report, name)
        if items:
            sample = ", ".join(dt.isoformat() for dt in items[:10])
            more = " ..." if len(items) > 10 else ""
            logger.info(f"  {name} ({len(items)}): {sample}{more}")


def _build_connection_provider():
    from dataAccess.PgConnectionProvider import PgConnectionProvider

    required = ['PYTHON_DB_USER', 'PYTHON_DB_PASSWORD', 'PYTHON_DB_HOST', 'PYTHON_DB_PORT', 'PYTHON_DB_NAME']
    missing = [v for v in required if not os.getenv(v)]
    if missing:
        raise ValueError(f"Missing environment variables: {missing}")
    return PgConnectionProvider(
        username=os.environ['PYTHON_DB_USER'],
        password=os.environ['PYTHON_DB_PASSWORD'],
        host=os.environ['PYTHON_DB_HOST'],
        port=int(os.environ['PYTHON_DB_PORT']),
        db=os.environ['PYTHON_DB_NAME'],
    )


async def run_derive_holidays(args) -> int:
    from dataAccess.repositories.CandleRepository import CandleRepository

    repo = CandleRepository(_build_connection_provider())
    active = await repo.get_dates_with_candles(TimeFrame(args.timeframe), args.from_, args.to)
    if not active:
        logger.error("No candles found in the requested range; nothing to derive")
        return 1

    holidays = derive_holidays(active, min(active), max(active))
    logger.info(
        f"Derived {len(holidays)} non-trading weekdays from "
        f"{min(active)} to {max(active)} "
        f"({len(active)} days with candles)")
    sample = ", ".join(str(d) for d in holidays[:15])
    if holidays:
        logger.info(f"  first: {sample}{' ...' if len(holidays) > 15 else ''}")

    payload = json.dumps({
        "derived_at": datetime.utcnow().isoformat(),
        "from": min(active).isoformat(),
        "to": max(active).isoformat(),
        "timeframe": args.timeframe,
        "holidays": [d.isoformat() for d in holidays],
    }, indent=2)
    with open(args.derive_holidays, 'w') as f:
        f.write(payload)
    logger.info(f"Written to {args.derive_holidays} "
                f"(picked up by moex_calendar automatically)")
    return 0


async def run_audit(args) -> int:
    from dataAccess.repositories.CandleRepository import CandleRepository

    timeframe = TimeFrame(args.timeframe)
    repo = CandleRepository(_build_connection_provider())
    candles = await repo.get_candles(args.instrument_id, timeframe, args.from_, args.to)
    report = audit_candles(args.instrument_id, timeframe, list(candles))
    log_report(report)

    payload = json.dumps(report.to_dict(), indent=2)
    if args.json:
        with open(args.json, 'w') as f:
            f.write(payload)
        logger.info(f"Report written to {args.json}")
    else:
        print(payload)

    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Audit stored candles for quality defects")
    parser.add_argument('--instrument-id', default=None, help="Instrument uid (or the string stored in candles.instrument_id)")
    parser.add_argument('--timeframe', default='1h', choices=[t.value for t in TimeFrame])
    parser.add_argument('--from', dest='from_', type=lambda s: datetime.fromisoformat(s),
                        default=datetime(2000, 1, 1))
    parser.add_argument('--to', type=lambda s: datetime.fromisoformat(s), default=datetime.utcnow())
    parser.add_argument('--json', default=None, help="Write report to this JSON file instead of stdout")
    parser.add_argument('--derive-holidays', dest='derive_holidays', default=None, metavar='PATH',
                        help="Derive actual non-trading weekdays from the DB and write them to PATH")
    args = parser.parse_args(argv)
    return args


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )
    args = parse_args()
    sys.exit(asyncio.run(run_derive_holidays(args) if args.derive_holidays else run_audit(args)))
