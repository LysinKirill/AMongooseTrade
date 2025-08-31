from pydapper.commands import CommandsAsync
from migrations.infrastructure.MigrationAttribute import *


    @migration(version=9, description="Add buy and sell thresholds to backtests table")
    class _20250831_1930_add_trading_thresholds_to_backtests_table(ForwardMigration):
        async def migrate_up(self, commands: CommandsAsync) -> None:
            await commands.execute_async(
                sql='''
                 ALTER TABLE backtests
                 ADD COLUMN IF NOT EXISTS sell_threshold REAL DEFAULT NULL,
                 ADD COLUMN IF NOT EXISTS buy_threshold REAL DEFAULT NULL;
                 '''
            )