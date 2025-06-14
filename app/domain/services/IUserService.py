from abc import ABC, abstractmethod

from app.domain.models.user.requests import (
    GetAccountsRequestModel,
    AddInvestApiKeyRequestModel, RegisterAccountRequestModel, LoginRequestModel,
)
from app.domain.models.user.responses import (
    GetAccountsResponseModel,
    GetPortfolioResponseModel, LoginResponseModel
)
from app.domain.models.user.responses.RegisterAccountResponseModel import RegisterAccountResponseModel


class IUserService(ABC):
    @abstractmethod
    async def register(self, request: RegisterAccountRequestModel.RegisterAccountRequestModel) -> RegisterAccountResponseModel:
        pass

    @abstractmethod
    async def login(self, request: LoginRequestModel.LoginRequestModel) -> LoginResponseModel.LoginResponseModel:
        pass

    @abstractmethod
    async def get_accounts(self, request: GetAccountsRequestModel.GetAccountsRequestModel) -> GetAccountsResponseModel.GetAccountsResponseModel:
        pass

    @abstractmethod
    async def add_invest_api_key(self, request: AddInvestApiKeyRequestModel.AddInvestApiKeyRequestModel) -> bool:
        pass

    @abstractmethod
    async def get_portfolio(self) -> GetPortfolioResponseModel:
        pass
