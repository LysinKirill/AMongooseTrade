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
    """Returns one candle per requested hour of the fetch range."""
    requests: list = field(default_factory=list)
    delay: float = 0.0

    async def get_historical_candles(self, instrument_id, from_time, to_time, interval, **kwargs):
        self.requests.append((instrument_id, from_time, to_time, interval))
        # like Tinkoff: every hour whose start falls inside [from, to),
        # including the partial hour containing the session close
        import math
        hours = range(math.floor(from_time.timestamp() / 3600), math.ceil(to_time.timestamp() / 3600))
        return pd.DataFrame([
            {
                'time': datetime.utcfromtimestamp(h * 3600),
                'open': 100.0, 'high': 101.0, 'low': 99.0, 'close': 100.5,
                'volume': 10, 'is_complete': True, 'source': 1,
            }
            for h in hours
        ])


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
    async def test_fetches_missing_intervals_clipped_to_sessions(self):
        # Friday 2024-01-12: a full-day missing interval; the fetch must be
        # clipped to the trading session 07:00-15:50 UTC.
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
        assert (fetch_start.hour, fetch_start.minute) == (7, 0)
        assert (fetch_end.hour, fetch_end.minute) == (15, 50)
        # hourly candles 07:00..15:00 -> 9 rows
        assert stats.candles_persisted == 9
        assert len(repo.persisted) == 1
        assert all(isinstance(c, Candle) for c in repo.persisted[0][2])

    @pytest.mark.asyncio
    async def test_weekend_missing_interval_produces_no_requests(self):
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

        assert provider.requests == []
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
