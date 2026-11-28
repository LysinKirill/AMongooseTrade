"""Backfill of historical candles into the local `candles` table.

Fetches candles from the Tinkoff Invest API (via TInvestDataProvider) for a
configured universe of instruments and upserts them into the database with
CandleRepository (ON CONFLICT DO UPDATE, so reruns are idempotent and act as
a resume mechanism). Fetch ranges are clipped to MOEX trading sessions, so
nights/weekends/holidays are never requested.

Usage:
    python3 -m ml.data.backfill --universe ml/data/universe.json --years 3

Requires INVEST_TOKEN and PYTHON_DB_* environment variables.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta

from app.configuration.EnvLoader import load_env

from externalClients.TInvestApi.proto.marketdata_pb2 import CandleInterval
from dataAccess.models.candles.Candle import Candle
from dataAccess.models.candles.TimeFrame import TimeFrame
from dataAccess.repositories.CandleRepository import CandleRepository
from ml.data.moex_calendar import trading_sessions_between_utc
from ml.TInvestDataProvider import TInvestDataProvider

# CLI needs the same env vars as the server (INVEST_TOKEN, PYTHON_DB_*)
load_env()

logger = logging.getLogger(__name__)

_TIMEFRAME_TO_GRPC = {
    TimeFrame.ONE_MINUTE: CandleInterval.CANDLE_INTERVAL_1_MIN,
    TimeFrame.FIVE_MINUTES: CandleInterval.CANDLE_INTERVAL_5_MIN,
    TimeFrame.THIRTY_MINUTES: CandleInterval.CANDLE_INTERVAL_30_MIN,
    TimeFrame.ONE_HOUR: CandleInterval.CANDLE_INTERVAL_HOUR,
    TimeFrame.ONE_DAY: CandleInterval.CANDLE_INTERVAL_DAY,
}

# Max chunk duration per timeframe so that a single GetCandles request stays
# well under the ~1000 candle API limit even for a session-filling interval.
_TIMEFRAME_CHUNK = {
    TimeFrame.ONE_MINUTE: timedelta(days=1),
    TimeFrame.FIVE_MINUTES: timedelta(days=7),
    TimeFrame.THIRTY_MINUTES: timedelta(days=30),
    TimeFrame.ONE_HOUR: timedelta(days=60),
    TimeFrame.ONE_DAY: timedelta(days=3650),
}


@dataclass
class BackfillStats:
    instrument_id: str
    candles_persisted: int = 0
    requests_made: int = 0
    intervals_missing: int = 0

    def merge(self, other: "BackfillStats") -> None:
        self.candles_persisted += other.candles_persisted
        self.requests_made += other.requests_made
        self.intervals_missing += other.intervals_missing


class CandleBackfiller:
    def __init__(
            self,
            provider: TInvestDataProvider,
            candle_repository: CandleRepository,
            rate_limiter_delay_seconds: float = 0.25,
    ):
        self.provider = provider
        self.candle_repository = candle_repository
        self.rate_limiter_delay_seconds = rate_limiter_delay_seconds

    async def backfill(
            self,
            instrument_id: str,
            timeframe: TimeFrame,
            from_utc: datetime,
            to_utc: datetime,
    ) -> BackfillStats:
        stats = BackfillStats(instrument_id=instrument_id)
        chunk = _TIMEFRAME_CHUNK[timeframe]
        grpc_interval = _TIMEFRAME_TO_GRPC[timeframe]
        current_start = from_utc

        while current_start < to_utc:
            current_end = min(current_start + chunk, to_utc)
            chunk_stats = await self._backfill_chunk(
                instrument_id, timeframe, grpc_interval, current_start, current_end)
            stats.merge(chunk_stats)
            current_start = current_end

        logger.info(
            f"Backfill done for {instrument_id} {timeframe.value}: "
            f"persisted={stats.candles_persisted}, requests={stats.requests_made}, "
            f"missing intervals seen={stats.intervals_missing}")
        return stats

    async def _backfill_chunk(
            self,
            instrument_id: str,
            timeframe: TimeFrame,
            grpc_interval: CandleInterval,
            chunk_start: datetime,
            chunk_end: datetime,
    ) -> BackfillStats:
        stats = BackfillStats(instrument_id=instrument_id)

        missing = await self.candle_repository.find_missing_candles(
            instrument_id, timeframe, chunk_start, chunk_end)
        stats.intervals_missing = len(missing)
        if not missing:
            return stats

        for interval in missing:
            for session in trading_sessions_between_utc(interval.start, interval.end):
                # 1d candles exist per calendar day; sessions clipping
                # does not apply to them.
                if timeframe is not TimeFrame.ONE_DAY:
                    fetch_start, fetch_end = session.start, session.end
                else:
                    fetch_start, fetch_end = interval.start, interval.end

                df = await self.provider.get_historical_candles(
                    instrument_id=instrument_id,
                    from_time=fetch_start,
                    to_time=fetch_end,
                    interval=grpc_interval,
                )
                stats.requests_made += 1

                candles = [
                    Candle(
                        open=float(row.open),
                        high=float(row.high),
                        low=float(row.low),
                        close=float(row.close),
                        volume=int(row.volume),
                        timestamp=row.time,
                    )
                    for row in df.itertuples()
                ]
                if candles:
                    await self.candle_repository.persist_candles(instrument_id, timeframe, candles)
                    stats.candles_persisted += len(candles)

                await asyncio.sleep(self.rate_limiter_delay_seconds)

        return stats

    async def close(self) -> None:
        await self.provider.close()


def load_universe(path: str) -> list[str]:
    with open(path) as f:
        universe = json.load(f)
    tickers = universe.get("tickers")
    if not tickers or not isinstance(tickers, list):
        raise ValueError(f"Universe file {path} must contain a non-empty 'tickers' list")
    return tickers


async def resolve_tickers(provider: TInvestDataProvider, tickers: list[str]) -> dict[str, str]:
    ticker_to_uid = await provider.get_moex_ticker_to_uid(tickers)
    for ticker, uid in sorted(ticker_to_uid.items()):
        logger.info(f"Resolved {ticker} -> {uid}")
    return ticker_to_uid


def build_connection_provider():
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


async def run_backfill(args) -> int:
    api_key = (os.getenv('INVEST_TOKEN') or '').strip()
    if not api_key:
        raise ValueError("Environment variable INVEST_TOKEN is not set")
    if not api_key.isascii() or not api_key.isprintable():
        # invalid values would fail deep inside gRPC with an opaque
        # GRPC_CALL_ERROR_INVALID_METADATA
        raise ValueError(
            "INVEST_TOKEN contains non-ASCII or control characters "
            "(check the .env file for quotes, CRLF line endings or stray whitespace)")

    provider = TInvestDataProvider(api_key=api_key)
    try:
        tickers = load_universe(args.universe)
        if args.tickers:
            tickers = [t.strip().upper() for t in args.tickers.split(',') if t.strip()]

        ticker_to_uid = await resolve_tickers(provider, tickers)
        connection_provider = build_connection_provider()
        candle_repository = CandleRepository(connection_provider)
        backfiller = CandleBackfiller(
            provider,
            candle_repository,
            rate_limiter_delay_seconds=args.rate_delay,
        )

        now = datetime.utcnow()
        to_utc = args.to or now
        if args.update:
            from_utc = now - timedelta(hours=args.lookback_hours)
        else:
            from_utc = args.from_ or (to_utc - timedelta(days=args.years * 365))
        timeframe = TimeFrame(args.timeframe)

        failed = []
        for ticker, uid in sorted(ticker_to_uid.items()):
            try:
                await backfiller.backfill(uid, timeframe, from_utc, to_utc)
            except Exception as e:
                logger.error(f"Backfill failed for {ticker} ({uid}): {e}")
                failed.append(ticker)
    finally:
        await provider.close()

    if failed:
        logger.error(f"Failed instruments: {failed}")
        return 1
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Backfill historical candles from Tinkoff Invest API")
    parser.add_argument('--universe', default='ml/data/universe.json', help="Path to universe JSON config")
    parser.add_argument('--tickers', default=None, help="Comma-separated tickers overriding the universe file")
    parser.add_argument('--timeframe', default='1h', choices=[t.value for t in TimeFrame])
    parser.add_argument('--years', type=float, default=3.0, help="How far back to fetch (if --from not given)")
    parser.add_argument('--from', dest='from_', type=lambda s: datetime.fromisoformat(s), default=None)
    parser.add_argument('--to', type=lambda s: datetime.fromisoformat(s), default=None)
    parser.add_argument('--rate-delay', type=float, default=0.25, help="Seconds between API requests")
    parser.add_argument('--update', action='store_true',
                        help="Incremental mode: fetch only the last --lookback-hours")
    parser.add_argument('--lookback-hours', type=int, default=48,
                        help="Lookback window for --update mode")
    return parser.parse_args(argv)


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )
    sys.exit(asyncio.run(run_backfill(parse_args())))
