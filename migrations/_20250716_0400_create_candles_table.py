from pydapper.commands import CommandsAsync
from migrations.infrastructure.MigrationAttribute import *


@migration(version=7, description="Create candles table to store historical marketdata")
class _20250716_0400_create_candles_table(ForwardMigration):
    async def migrate_up(self, commands: CommandsAsync) -> None:
        await commands.execute_async(
            sql='''
            CREATE TABLE IF NOT EXISTS candles (
                id BIGSERIAL PRIMARY KEY,
                instrument_id TEXT NOT NULL,
                timeframe VARCHAR(10) NOT NULL,  -- '1m', '5m', '30m', '1h', '1d'
                timestamp TIMESTAMPTZ NOT NULL,
                open DECIMAL(18, 8) NOT NULL,
                high DECIMAL(18, 8) NOT NULL,
                low DECIMAL(18, 8) NOT NULL,
                close DECIMAL(18, 8) NOT NULL,
                volume DECIMAL(18, 8) NOT NULL,
                UNIQUE (instrument_id, timeframe, timestamp)
            );

            -- BRIN index for time-ordered data
            CREATE INDEX IF NOT EXISTS idx_candles_timestamp_brin 
            ON candles USING BRIN (timestamp);

            -- Composite index for the most common query pattern: (instrument + timeframe + time range)
            CREATE INDEX IF NOT EXISTS idx_candles_main_query 
            ON candles (instrument_id, timeframe, timestamp);

            -- Supporting index for timeframe-specific analytics
            CREATE INDEX IF NOT EXISTS idx_candles_timeframe 
            ON candles (timeframe);
            '''
        )