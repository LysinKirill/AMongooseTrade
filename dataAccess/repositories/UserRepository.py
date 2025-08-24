from pydapper.commands import CommandsAsync

from dataAccess.interfaces.IPgConnectionProvider import IPgConnectionProvider
from dataAccess.interfaces.IUserRepository import IUserRepository
from dataAccess.models.user.UserInfo import UserInfo


class UserRepository(IUserRepository):
    def __init__(self, connection_provider: IPgConnectionProvider):
        self.connection_provider = connection_provider

    USER_FIELDS_FOR_SELECT ='''
        u.id,
        u.email,
        u.invest_api_key,
        u.invest_account_id,
        u.password_hash
    '''

    async def add_user(
            self,
            email: str,
            password_hash: str,
            invest_api_key_prod: str | None,
            invest_account_id: str | None
    ) -> bool:
        async with (self.connection_provider.get_connection() as commands):
            commands: CommandsAsync
            affected_rows = await commands.execute_async(
                '''
                INSERT INTO "users" (email, password_hash, invest_api_key, invest_account_id)
                VALUES (?email?, ?password_hash?, ?invest_api_key?, ?invest_account_id?)
                ON CONFLICT (email) DO NOTHING;
                ''',
                param={
                    "password_hash": password_hash,
                    "invest_api_key": invest_api_key_prod,
                    "email": email,
                    "invest_account_id": invest_account_id
                })

            return affected_rows > 0


    async def add_invest_api_key(self, email: str, api_key: str, invest_account_id: str) -> bool:
        async with (self.connection_provider.get_connection() as commands):
            commands: CommandsAsync
            add_key_success = await commands.execute_async(
                '''
                INSERT INTO "users" (email, invest_api_key, invest_account_id)
                VALUES (?email?, ?invest_api_key?, ?invest_account_id?)
                ON CONFLICT (email) 
                DO UPDATE SET 
                    invest_api_key = ?invest_api_key?,
                    invest_account_id = ?invest_account_id?;
                ''',
                param={"invest_api_key": api_key, "email": email, "invest_account_id":invest_account_id})
            return add_key_success > 0

    async def get_user_by_email(self, email: str) -> UserInfo | None:
        async with (self.connection_provider.get_connection() as commands):
            commands: CommandsAsync
            record = await commands.query_first_or_default_async(
                f'''
                SELECT 
                {UserRepository.USER_FIELDS_FOR_SELECT}
                FROM users u
                WHERE u.email = ?email?
                ''',
                param={"email": email},
                default=None
            )

            if record is None:
                return None

            return UserInfo(
                id=record['id'],
                email=record['email'],
                invest_api_key=record['invest_api_key'],
                invest_account_id=record['invest_account_id'],
                hashed_password=record['password_hash']
            )

    async def get_user_by_id(self, user_id: int) -> UserInfo | None:
        async with (self.connection_provider.get_connection() as commands):
            commands: CommandsAsync
            record = await commands.query_first_or_default_async(
                f'''
                SELECT 
                {UserRepository.USER_FIELDS_FOR_SELECT}
                FROM users u
                WHERE u.id = ?user_id?
                ''',
                param={"user_id": user_id},
                default=None
            )

            if record is None:
                return None

            return UserInfo(
                id=record['id'],
                email=record['email'],
                invest_api_key=record['invest_api_key'],
                invest_account_id=record['invest_account_id'],
                hashed_password=record['password_hash']
            )