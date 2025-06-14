from pydapper.commands import CommandsAsync
from migrations.infrastructure.MigrationAttribute import *


@migration(version=6, description="Add password hash column to users")
class _20250614_2300_add_password_hash_column_to_users(ForwardMigration):
    async def migrate_up(self, commands: CommandsAsync) -> None:
        await commands.execute_async(
            sql='''
            ALTER TABLE IF EXISTS users
            ADD COLUMN password_hash VARCHAR(255) NOT NULL DEFAULT 'INVALID_PASSWORD';
            '''
        )