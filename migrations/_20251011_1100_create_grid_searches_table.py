from pydapper.commands import CommandsAsync
from migrations.infrastructure.MigrationAttribute import *


@migration(version=10, description="Create training sessions table")
class _20251011_1100_create_grid_searches_table(ForwardMigration):
    async def migrate_up(self, commands: CommandsAsync) -> None:
        await commands.execute_async(
            sql='''
            CREATE TABLE IF NOT EXISTS grid_searches (
                id SERIAL PRIMARY KEY,
                created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
                started_at TIMESTAMP WITH TIME ZONE,
                finished_at TIMESTAMP WITH TIME ZONE,
                search_period_start TIMESTAMP WITH TIME ZONE NOT NULL,
                search_period_end TIMESTAMP WITH TIME ZONE NOT NULL,
                status VARCHAR(20) NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled')),
                model_id INTEGER NOT NULL REFERENCES models(id),
                started_by_user_id INTEGER NOT NULL REFERENCES users(id),
                min_buy_threshold REAL NOT NULL,
                max_buy_threshold REAL NOT NULL,
                buy_sample_count INTEGER NOT NULL,
                min_sell_threshold REAL NOT NULL,
                max_sell_threshold REAL NOT NULL,
                sell_sample_count INTEGER NOT NULL,
                best_backtest_id INTEGER REFERENCES models(id),
                initial_balance NUMERIC(20, 2) NOT NULL
            );
            '''
        )