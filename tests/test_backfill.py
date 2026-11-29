"""Unit tests for the candle backfiller (fakes, no DB / no network)."""

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd
import pytest

from dataAccess.models.candles.Candle import Candle
from dataAccess.models.candles.MissingInterval import MissingInterval
from dataAccess.models.candles.TimeFrame import TimeFrame
from ml.data.backfill import CandleBackfiller


@dataclass
class FakeProvider:
    """Returns candles like the real API: only session hours of trading days
    whose start falls inside the requested range."""
    requests: list = field(default_factory=list)
    delay: float = 0.0

    async def get_historical_candles(self, instrument_id, from_time, to_time, interval, **kwargs):
        self.requests.append((instrument_id, from_time, to_time, interval))
        from ml.data.moex_calendar import expected_hourly_candle_starts, is_trading_day
        rows = []
        day = from_time.date()
        while day <= to_time.date():
            if is_trading_day(day):
                for start in expected_hourly_candle_starts(day):
                    ts = datetime.combine(day, start)
                    if from_time <= ts < to_time:
                        rows.append({
                            'time': ts,
                            'open': 100.0, 'high': 101.0, 'low': 99.0, 'close': 100.5,
                            'volume': 10, 'is_complete': True, 'source': 1,
                        })
            day += __import__('datetime').timedelta(days=1)
        return pd.DataFrame(rows)


@dataclass
class FakeRepository:
    missing: dict = field(default_factory=dict)  # (from, to) -> list[MissingInterval]
    persisted: list = field(default_factory=list)

    async def find_missing_candles(self, instrument_id, timeframe, from_, to):
        return self.missing.get((from_, to), [])

    async def persist_candles(self, instrument_id, timeframe, candles):
        self.persisted.append((instrument_id, timeframe, list(candles)))


def make_stats():
    from ml.data.backfill import BackfillStats
    return BackfillStats(instrument_id="x")


@pytest.mark.unit
class TestCandleBackfiller:
    @pytest.mark.asyncio
    async def test_fetches_missing_interval_in_one_request(self):
        # a full-day missing interval is fetched with a single API call;
        # the fake provider returns session candles only (07:00..15:00)
        provider = FakeProvider()
        repo = FakeRepository(missing={
            (datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 13, 0, 0)): [
                MissingInterval(datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 13, 0, 0)),
            ]
        })
        backfiller = CandleBackfiller(provider, repo)

        stats = await backfiller.backfill(
            "uid", TimeFrame.ONE_HOUR,
            datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 13, 0, 0))

        assert len(provider.requests) == 1
        _, fetch_start, fetch_end, _ = provider.requests[0]
        assert fetch_start == datetime(2024, 1, 12, 0, 0)
        assert fetch_end == datetime(2024, 1, 13, 0, 0)
        # hourly candles 07:00..15:00 -> 9 rows
        assert stats.candles_persisted == 9
        assert len(repo.persisted) == 1
        assert all(isinstance(c, Candle) for c in repo.persisted[0][2])

    @pytest.mark.asyncio
    async def test_weekend_missing_interval_persists_nothing(self):
        # API returns no candles for a weekend range; nothing is persisted
        provider = FakeProvider()
        repo = FakeRepository(missing={
            (datetime(2024, 1, 13, 0, 0), datetime(2024, 1, 15, 0, 0)): [
                MissingInterval(datetime(2024, 1, 13, 0, 0), datetime(2024, 1, 15, 0, 0)),
            ]
        })
        backfiller = CandleBackfiller(provider, repo)

        stats = await backfiller.backfill(
            "uid", TimeFrame.ONE_HOUR,
            datetime(2024, 1, 13, 0, 0), datetime(2024, 1, 15, 0, 0))

        assert len(provider.requests) == 1
        assert repo.persisted == []
        assert stats.candles_persisted == 0

    @pytest.mark.asyncio
    async def test_nothing_missing_skips_api(self):
        provider = FakeProvider()
        repo = FakeRepository()
        backfiller = CandleBackfiller(provider, repo)

        stats = await backfiller.backfill(
            "uid", TimeFrame.ONE_HOUR,
            datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 13, 0, 0))

        assert provider.requests == []
        assert stats.candles_persisted == 0

    @pytest.mark.asyncio
    async def test_multiple_missing_intervals_are_fetched_separately(self):
        provider = FakeProvider()
        repo = FakeRepository(missing={
            (datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 13, 0, 0)): [
                MissingInterval(datetime(2024, 1, 12, 7, 0), datetime(2024, 1, 12, 12, 0)),
                MissingInterval(datetime(2024, 1, 12, 14, 0), datetime(2024, 1, 12, 15, 50)),
            ]
        })
        backfiller = CandleBackfiller(provider, repo)

        stats = await backfiller.backfill(
            "uid", TimeFrame.ONE_HOUR,
            datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 13, 0, 0))

        assert len(provider.requests) == 2
        # hours 7..11 and 14..15 -> 5 + 2 candles
        assert stats.candles_persisted == 7

    @pytest.mark.asyncio
    async def test_daily_timeframe_not_clipped_to_sessions(self):
        provider = FakeProvider()
        repo = FakeRepository(missing={
            (datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 15, 0, 0)): [
                MissingInterval(datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 15, 0, 0)),
            ]
        })
        backfiller = CandleBackfiller(provider, repo)

        await backfiller.backfill(
            "uid", TimeFrame.ONE_DAY,
            datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 15, 0, 0))

        assert len(provider.requests) == 1
        _, fetch_start, fetch_end, _ = provider.requests[0]
        # daily candles cover whole days, not session windows
        assert fetch_start == datetime(2024, 1, 12, 0, 0)
        assert fetch_end == datetime(2024, 1, 15, 0, 0)

    @pytest.mark.asyncio
    async def test_resume_when_gap_closed(self):
        # First run leaves data; second run finds nothing missing -> no API calls.
        provider = FakeProvider()
        repo = FakeRepository(missing={
            (datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 13, 0, 0)): [
                MissingInterval(datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 13, 0, 0)),
            ]
        })
        backfiller = CandleBackfiller(provider, repo)
        await backfiller.backfill("uid", TimeFrame.ONE_HOUR,
                                  datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 13, 0, 0))

        repo.missing.clear()
        stats2 = await backfiller.backfill("uid", TimeFrame.ONE_HOUR,
                                           datetime(2024, 1, 12, 0, 0), datetime(2024, 1, 13, 0, 0))
        assert stats2.candles_persisted == 0
        assert len(provider.requests) == 1  # only the first run requested data
