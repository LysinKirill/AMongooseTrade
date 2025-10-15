from pydapper.commands import CommandsAsync

from migrations.infrastructure.ForwardMigration import ForwardMigration
from migrations.infrastructure.MigrationAttribute import migration


@migration(version=12, description="Add NOT NULL constraints to buy_threshold and sell_threshold")
class _20251013_2000_add_not_null_to_backtest_thresholds(ForwardMigration):
    async def migrate_up(self, commands: CommandsAsync) -> None:
        await commands.execute_async(
            sql='''
            UPDATE backtests 
            SET buy_threshold = 1 
            WHERE buy_threshold IS NULL;
            '''
        )

        await commands.execute_async(
            sql='''
            UPDATE backtests 
            SET sell_threshold = 1 
            WHERE sell_threshold IS NULL;
            '''
        )

        await commands.execute_async(
            sql='''
            ALTER TABLE backtests 
            ALTER COLUMN buy_threshold SET NOT NULL;
            '''
        )

        await commands.execute_async(
            sql='''
            ALTER TABLE backtests 
            ALTER COLUMN sell_threshold SET NOT NULL;
            '''
        )
