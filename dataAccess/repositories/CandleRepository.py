from datetime import date, datetime
from pydapper.commands import CommandsAsync
from dataAccess.interfaces.ICandleRepository import ICandleRepository
from dataAccess.interfaces.IPgConnectionProvider import IPgConnectionProvider
from dataAccess.models.candles.Candle import Candle
from dataAccess.models.candles.MissingInterval import MissingInterval
from dataAccess.models.candles.TimeFrame import TimeFrame


class CandleRepository(ICandleRepository):
    def __init__(self, connection_provider: IPgConnectionProvider):
        self.connection_provider = connection_provider

    _timeframe_db_map = {
        TimeFrame.ONE_MINUTE: '1m',
        TimeFrame.FIVE_MINUTES: '5m',
        TimeFrame.THIRTY_MINUTES: '30m',
        TimeFrame.ONE_HOUR: '1h',
        TimeFrame.ONE_DAY: '1d'
    }

    _interval_map = {
        TimeFrame.ONE_MINUTE: '1 minute',
        TimeFrame.FIVE_MINUTES: '5 minutes',
        TimeFrame.THIRTY_MINUTES: '30 minutes',
        TimeFrame.ONE_HOUR: '1 hour',
        TimeFrame.ONE_DAY: '1 day',
    }

    async def get_candles(
            self,
            instrument_id: str,
            timeframe: TimeFrame,
            from_: datetime,
            to: datetime
    ) -> list[Candle]:
        query = '''
                SELECT
                    open,
                    high,
                    low,
                    close,
                    volume,
                    timestamp 
                FROM candles  
                WHERE (
                    instrument_id = ?instrument_id? and
                    timeframe = ?timeframe? and
                    timestamp between ?start? and ?end?
                )
                ORDER BY timestamp;
                '''

        params = {
            'instrument_id': instrument_id,
            'start': from_,
            'end': to,
            'timeframe': CandleRepository._timeframe_db_map[timeframe]
        }

        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            candles = await commands.query_async(
                query,
                param=params
            )

        # query_async returns plain row dicts; map them to the model the
        # signature promises
        return [
            Candle(
                open=float(row['open']),
                high=float(row['high']),
                low=float(row['low']),
                close=float(row['close']),
                volume=int(row['volume']),
                timestamp=row['timestamp'],
            )
            for row in candles
        ]

    async def get_dates_with_candles(
            self,
            timeframe: TimeFrame,
            from_: datetime,
            to: datetime
    ) -> set[date]:
        # distinct calendar days having at least one candle of any instrument;
        # used to derive actual non-trading days from the data
        query = '''
                SELECT DISTINCT timestamp::date AS day
                FROM candles
                WHERE timeframe = ?timeframe? and timestamp between ?start? and ?end?
                '''

        params = {
            'start': from_,
            'end': to,
            'timeframe': CandleRepository._timeframe_db_map[timeframe]
        }

        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            rows = await commands.query_async(
                query,
                param=params
            )

        return {row['day'] for row in rows}

    async def find_missing_candles(
            self,
            instrument_id: str,
            timeframe: TimeFrame,
            from_: datetime,
            to: datetime
    ) -> list[MissingInterval]:
        query = """
            WITH params AS (
                SELECT 
                    ?from_? AS start_time,
                    ?to? AS end_time,
                    ?instrument_id? AS instrument_id,
                    ?timeframe? AS timeframe,
                    CASE ?timeframe?
                        WHEN '1m' THEN interval '1 minute'
                        WHEN '5m' THEN interval '5 minutes'
                        WHEN '1h' THEN interval '1 hour'
                        WHEN '1d' THEN interval '1 day'
                    END AS bucket_interval
            ),
            time_buckets AS (
                SELECT 
                    date_trunc('minute', bucket_start_exact) AS bucket_start
                FROM (
                    SELECT generate_series(
                        params.start_time,
                        params.end_time,
                        params.bucket_interval
                    ) AS bucket_start_exact
                    FROM params
                ) t
            ),
            existing_buckets AS (
                SELECT DISTINCT date_trunc('minute', c.timestamp) AS bucket_start
                FROM candles c, params
                WHERE c.instrument_id = params.instrument_id
                  AND c.timeframe = params.timeframe
                  AND c.timestamp BETWEEN params.start_time AND params.end_time
            ),
            missing_buckets AS (
                SELECT bucket_start
                FROM time_buckets
                WHERE bucket_start NOT IN (SELECT bucket_start FROM existing_buckets)
                ORDER BY bucket_start
            ),
            grouped_missing AS (
                SELECT 
                    bucket_start,
                    bucket_start - lag(bucket_start) OVER (ORDER BY bucket_start) AS gap
                FROM missing_buckets
            ),
            interval_groups AS (
                SELECT 
                    bucket_start,
                    sum(CASE WHEN gap IS NULL OR gap > (SELECT bucket_interval FROM params) THEN 1 ELSE 0 END) 
                        OVER (ORDER BY bucket_start) AS group_id
                FROM grouped_missing
            )
            SELECT 
                min(bucket_start) AS interval_start,
                max(bucket_start) + (SELECT bucket_interval FROM params) AS interval_end
            FROM interval_groups
            GROUP BY group_id
            ORDER BY interval_start
        """

        params = {
            'instrument_id': instrument_id,
            'from_': from_,
            'to': to,
            'interval': CandleRepository._interval_map[timeframe],
            'timeframe': CandleRepository._timeframe_db_map[timeframe],
            'timeframe_trunc': self._get_trunc_function(timeframe)
        }

        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            missing_candles_result = await commands.query_async(
                query,
                param=params
            )
            return [
                MissingInterval(start=row['interval_start'], end=row['interval_end'])
                for row in missing_candles_result
            ]

    async def persist_candles(
            self,
            instrument_id: str,
            timeframe: TimeFrame,
            candles: list[Candle]
    ):
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            timestamps = [candle.timestamp for candle in candles]
            opens = [float(candle.open) for candle in candles]
            highs = [float(candle.high) for candle in candles]
            lows = [float(candle.low) for candle in candles]
            closes = [float(candle.close) for candle in candles]
            volumes = [float(candle.volume) for candle in candles]

            await commands.execute_async(
                '''
                INSERT INTO candles (
                    instrument_id,
                    timeframe,
                    timestamp,
                    open,
                    high,
                    low,
                    close,
                    volume
                )
                SELECT
                    ?instrument_id?,
                    ?timeframe?,
                    unnest(?timestamps?::timestamptz[]),
                    unnest(?opens?::numeric[]),
                    unnest(?highs?::numeric[]),
                    unnest(?lows?::numeric[]),
                    unnest(?closes?::numeric[]),
                    unnest(?volumes?::numeric[])
                ON CONFLICT (instrument_id, timeframe, timestamp)
                DO UPDATE SET
                    open = EXCLUDED.open,
                    high = EXCLUDED.high,
                    low = EXCLUDED.low,
                    close = EXCLUDED.close,
                    volume = EXCLUDED.volume
                ''',
                param={
                    "instrument_id": instrument_id,
                    "timeframe": timeframe.value,
                    "timestamps": timestamps,
                    "opens": opens,
                    "highs": highs,
                    "lows": lows,
                    "closes": closes,
                    "volumes": volumes
                }
            )

    @staticmethod
    def _get_trunc_function(timeframe: TimeFrame) -> str:
        match timeframe:
            case TimeFrame.ONE_MINUTE | TimeFrame.FIVE_MINUTES | TimeFrame.THIRTY_MINUTES: return 'minute'
            case TimeFrame.ONE_HOUR: return 'hour'
            case TimeFrame.ONE_DAY: return 'day'
            case _: raise ValueError(f"Unsupported timeframe: {timeframe}")
