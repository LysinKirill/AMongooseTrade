from pydapper.commands import CommandsAsync
from migrations.infrastructure.MigrationAttribute import *


@migration(version=8, description="Create training sessions table")
class _20250809_2200_create_training_sessions_table(ForwardMigration):
    async def migrate_up(self, commands: CommandsAsync) -> None:
        await commands.execute_async(
            sql='''
            CREATE TABLE IF NOT EXISTS training_sessions (
                id SERIAL PRIMARY KEY,
                started_at TIMESTAMP WITH TIME ZONE,
                finished_at TIMESTAMP WITH TIME ZONE,
                train_period_start TIMESTAMP WITH TIME ZONE NOT NULL,
                train_period_end TIMESTAMP WITH TIME ZONE NOT NULL,
                status VARCHAR(20) NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled')),
                candle_interval varchar(10) NOT NULL CHECK (candle_interval IN ('1m', '5m', '30m', '1h', '1d')),
                created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
                model_name TEXT NOT NULL,
                model_type TEXT NOT NULL,
                config JSONB NOT NULL,
                trained_model_id INTEGER REFERENCES models(id),
                instrument_id TEXT NOT NULL,
                started_by_user_id INTEGER NOT NULL REFERENCES users(id),
                batch_size INTEGER NOT NULL,
                learning_rate REAL NOT NULL,
                epochs INTEGER NOT NULL
            );
            '''
        )