"""Unit tests for CandleUpdateWorker (injected fakes, no DB / no network)."""

import pytest

from app.workers.CandleUpdateWorker import CandleUpdateWorker
from dataAccess.models.candles.TimeFrame import TimeFrame


class FakeBackfiller:
    def __init__(self):
        self.calls = []  # (uid, timeframe, from, to)

    async def backfill(self, uid, timeframe, from_utc, to_utc):
        self.calls.append((uid, timeframe, from_utc, to_utc))


@pytest.fixture
def worker():
    backfiller = FakeBackfiller()
    return CandleUpdateWorker(
        connection_provider=None,
        invest_token="token",
        backfiller=backfiller,
        ticker_to_uid={"SBER": "uid-1", "GAZP": "uid-2"},
    ), backfiller


@pytest.mark.unit
class TestCandleUpdateWorker:
    @pytest.mark.asyncio
    async def test_updates_all_universe_instruments(self, worker):
        w, backfiller = worker
        await w._run_iteration()
        # iterated in sorted-ticker order: GAZP -> SBER
        assert [c[0] for c in backfiller.calls] == ["uid-2", "uid-1"]
        assert all(c[1] is TimeFrame.ONE_HOUR for c in backfiller.calls)

    @pytest.mark.asyncio
    async def test_out_of_session_runs_at_most_once_per_hour(self, worker):
        w, backfiller = worker
        # datetime.utcnow() is night-time in MSK most of the day; force the
        # out-of-session path by checking the second call is throttled right
        # after the first regardless.
        await w._run_iteration()
        first_count = len(backfiller.calls)
        w._last_run = __import__('datetime').datetime.utcnow()
        await w._run_iteration()
        # If now is inside a session the run repeats; outside it is throttled.
        from ml.data.moex_calendar import is_trading_time_utc
        if is_trading_time_utc(__import__('datetime').datetime.utcnow()):
            assert len(backfiller.calls) == first_count * 2
        else:
            assert len(backfiller.calls) == first_count

    @pytest.mark.asyncio
    async def test_no_token_disables_updates(self):
        backfiller = FakeBackfiller()
        w = CandleUpdateWorker(
            connection_provider=None,
            invest_token=None,
            backfiller=backfiller,
            ticker_to_uid={"SBER": "uid-1"},
        )
        await w._run_iteration()
        await w._run_iteration()
        assert backfiller.calls == []

    @pytest.mark.asyncio
    async def test_universe_resolution_failure_is_retried(self, worker):
        w, backfiller = worker
        w._ticker_to_uid = None
        w._build_backfiller = lambda: backfiller

        attempts = []

        async def failing_resolve():
            attempts.append(1)
            raise RuntimeError("network down")

        w._resolve_universe = failing_resolve
        await w._run_iteration()
        assert backfiller.calls == []
        assert attempts == [1]

        async def ok_resolve():
            return {"SBER": "uid-1"}

        w._resolve_universe = ok_resolve
        w._last_run = None  # bypass out-of-session throttling
        await w._run_iteration()
        assert [c[0] for c in backfiller.calls] == ["uid-1"]
