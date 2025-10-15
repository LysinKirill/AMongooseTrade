from pydapper.commands import CommandsAsync

from migrations.infrastructure.ForwardMigration import ForwardMigration
from migrations.infrastructure.MigrationAttribute import migration


@migration(version=11, description="Add grid_search_id foreign key to backtests table")
class _20251013_2000_add_grid_search_fk_to_backtests(ForwardMigration):
    async def migrate_up(self, commands: CommandsAsync) -> None:
        await commands.execute_async(
            sql='''
            ALTER TABLE backtests
            ADD COLUMN grid_search_id INTEGER NULL,
            ADD CONSTRAINT fk_backtests_grid_searches
                FOREIGN KEY (grid_search_id)
                REFERENCES grid_searches(id);
            '''
        )
