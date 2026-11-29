import json
import logging
import os
from datetime import datetime, timedelta

from app.workers.BackgroundWorker import BackgroundWorker
from dataAccess.models.candles.TimeFrame import TimeFrame
from ml.data.moex_calendar import is_trading_time_utc

logger = logging.getLogger(__name__)

DEFAULT_UNIVERSE_PATH = 'ml/data/universe.json'
OUT_OF_SESSION_MIN_INTERVAL = timedelta(hours=1)


class CandleUpdateWorker(BackgroundWorker):
    """Periodically fetches recent missing candles for the configured universe.

    Runs every interval inside a MOEX session and at most once per hour
    outside sessions. Fetching goes through CandleBackfiller, which only
    requests ranges the database is actually missing.
    """

    def __init__(
            self,
            connection_provider,
            invest_token: str | None = None,
            universe_path: str = DEFAULT_UNIVERSE_PATH,
            interval_seconds: int = 300,
            lookback_hours: int = 48,
            timeframe: TimeFrame = TimeFrame.ONE_HOUR,
            # test hooks: pre-built backfiller / pre-resolved uids
            backfiller=None,
            ticker_to_uid: dict[str, str] | None = None,
    ):
        super().__init__(interval_seconds)
        self.connection_provider = connection_provider
        self.invest_token = (invest_token or '').strip() or None
        self.universe_path = universe_path
        self.lookback_hours = lookback_hours
        self.timeframe = timeframe

        self._backfiller = backfiller
        self._ticker_to_uid = dict(ticker_to_uid) if ticker_to_uid else None
        self._provider = None
        self._last_run: datetime | None = None
        self._warned_no_token = False

    async def _run_iteration(self):
        if self.invest_token is None:
            if not self._warned_no_token:
                logger.warning("INVEST_TOKEN is not set; candle updates are disabled")
                self._warned_no_token = True
            return

        now = datetime.utcnow()
        in_session = is_trading_time_utc(now)
        if not in_session and self._last_run is not None \
                and now - self._last_run < OUT_OF_SESSION_MIN_INTERVAL:
            return
        self._last_run = now

        if self._backfiller is None:
            self._backfiller = self._build_backfiller()

        if self._ticker_to_uid is None:
            try:
                self._ticker_to_uid = await self._resolve_universe()
            except Exception as e:
                logger.error(f"Failed to resolve universe tickers: {e}")
                return

        logger.debug(f"Updating candles for {len(self._ticker_to_uid)} instruments")
        for ticker, uid in sorted(self._ticker_to_uid.items()):
            try:
                await self._backfiller.backfill(
                    uid, self.timeframe,
                    now - timedelta(hours=self.lookback_hours), now)
            except Exception as e:
                logger.error(f"Candle update failed for {ticker} ({uid}): {e}")

    def _build_backfiller(self):
        from dataAccess.repositories.CandleRepository import CandleRepository
        from ml.data.backfill import CandleBackfiller
        from ml.TInvestDataProvider import TInvestDataProvider

        if self._provider is None:
            self._provider = TInvestDataProvider(api_key=self.invest_token)
        return CandleBackfiller(
            self._provider,
            CandleRepository(self.connection_provider),
        )

    async def _resolve_universe(self) -> dict[str, str]:
        with open(self.universe_path) as f:
            tickers = json.load(f)["tickers"]
        return await self._provider.get_moex_ticker_to_uid(tickers)

    async def _worker_shutdown(self) -> None:
        if self._provider is not None:
            await self._provider.close()
            self._provider = None
        self._backfiller = None
