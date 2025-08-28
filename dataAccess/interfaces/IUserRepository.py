from abc import ABC, abstractmethod
from dataAccess.models.user.UserInfo import UserInfo


class IUserRepository(ABC):
    @abstractmethod
    async def add_invest_api_key(self, email: str, api_key: str, invest_account_id: str) -> bool:
        pass

    @abstractmethod
    async def get_user_by_email(self, email: str) -> UserInfo | None:
        pass

    @abstractmethod
    async def get_user_by_id(self, user_id: int) -> UserInfo | None:
        pass

    @abstractmethod
    async def add_user(
            self,
            email: str,
            password_hash: str,
            invest_api_key_prod: str | None,
            invest_account_id: str | None
    ) -> bool:
        pass
