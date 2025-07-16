import datetime
import jwt
import re
import bcrypt

from app.domain.exceptions.authorization.UnauthorizedException import UnauthorizedException
from app.domain.exceptions.user.AccountAlreadyExistsException import AccountAlreadyExistsException
from app.domain.exceptions.user.MissingValueException import MissingValueException
from app.domain.exceptions.user.NoAccountsExistException import NoAccountsExistException
from app.domain.exceptions.validation.ValidationErrorCode import ValidationErrorCode
from app.domain.exceptions.validation.ValidationException import ValidationException
from app.domain.models.user.requests.RegisterAccountRequestModel import RegisterAccountRequestModel
from app.domain.models.user.responses import LoginResponseModel
from app.domain.models.user.responses.GetAccountsResponseModel import GetAccountsResponseModel
from app.domain.models.user.responses.GetPortfolioResponseModel import GetPortfolioResponseModel
from app.domain.models.user.responses.RegisterAccountResponseModel import RegisterAccountResponseModel
from app.domain.services.IUserService import IUserService
from dataAccess.interfaces.IUserRepository import IUserRepository
from externalClients.TInvestApi.handlers import OperationsClient
from externalClients.TInvestApi.handlers.UserClient import UserClient
from app.domain.models.user.requests import (
    AddInvestApiKeyRequestModel,
    GetAccountsRequestModel,
    LoginRequestModel
)
from app.domain.models.user import (
    AccountTypeModel,
    AccountInfoModel,
    AccountStatusModel,
    AccountAccessLevelModel
)


class UserService(IUserService):
    def __init__(
            self,
            user_client: UserClient,
            operations_client: OperationsClient,
            user_repository: IUserRepository,
            jwt_secret: str
    ):
        self.user_client = user_client
        self.operations_client = operations_client
        self.user_repository = user_repository
        self.jwt_secret = jwt_secret

    TOKEN_EXPIRATION_TIME = datetime.timedelta(hours=6)
    INVALID_PASSWORD_PLACEHOLDER = "INVALID_PASSWORD"

    async def register(self, request: RegisterAccountRequestModel) -> RegisterAccountResponseModel:
        UserService._validate_email(request.email)
        UserService._validate_password(request.password)

        password_hash = UserService.hash_password(request.password)

        add_user_success = await self.user_repository.add_user(
            email=request.email,
            password_hash=password_hash,
            invest_api_key_prod=request.invest_api_key_prod,
            invest_account_id=request.invest_account_id
        )

        if not add_user_success:
            raise AccountAlreadyExistsException(email=request.email)

        access_token = self._generate_token(request.email)
        return RegisterAccountResponseModel(access_token=access_token)

    async def login(self, request: LoginRequestModel.LoginRequestModel) -> LoginResponseModel.LoginResponseModel:
        user = await self.user_repository.get_user_by_email(email=request.email)
        if (
                (user is None) or
                (user.hashed_password == UserService.INVALID_PASSWORD_PLACEHOLDER) or
                (not UserService.verify_password(plain_password=request.password, hashed_password=user.hashed_password))
        ):
            raise UnauthorizedException("Authorization failed: incorrect email or password")

        access_token = self._generate_token(user.email)
        return LoginResponseModel.LoginResponseModel(access_token=access_token)

    async def get_accounts(self, request: GetAccountsRequestModel.GetAccountsRequestModel) -> GetAccountsResponseModel:
        client_response = await self.user_client.get_accounts(request.status)
        return GetAccountsResponseModel(
            accounts=list(map(UserService.__get_account, client_response.accounts))
        )

    async def add_invest_api_key(self, request: AddInvestApiKeyRequestModel.AddInvestApiKeyRequestModel) -> bool:
        api_response = await self.user_client.get_active_account_with_token(request.api_key)
        accounts = list(map(UserService.__get_account, api_response.accounts))

        if not accounts:
            raise NoAccountsExistException("No invest accounts for user found.")

        accounts = list(sorted(accounts, key=lambda account: account.opened_date))
        first_account = accounts[0]

        return await self.user_repository.add_invest_api_key(
            email=request.email,
            api_key=request.api_key,
            invest_account_id=first_account.id,
        )


    async def get_portfolio(self) -> GetPortfolioResponseModel:
        accounts = (await self.get_accounts(request=GetAccountsRequestModel.GetAccountsRequestModel(
            status=AccountStatusModel.AccountStatusModel.ACCOUNT_STATUS_OPEN
        ))).accounts

        if not accounts:
            raise NoAccountsExistException("No invest accounts for user found.")

        accounts = list(sorted(accounts, key=lambda account: account.opened_date))
        first_account = accounts[0]
        operations_client_response = await self.operations_client.get_portfolio(first_account.id)
        if not operations_client_response:
            raise MissingValueException("Client returned portfolio with some required fields missing.")

        return operations_client_response


    def _generate_token(self, email: str) -> str:
        return jwt.encode(
            payload={
                "email": email,
                "exp": datetime.datetime.now(datetime.UTC) + UserService.TOKEN_EXPIRATION_TIME,
                "iat": datetime.datetime.now(datetime.UTC),
            },
            key=self.jwt_secret,
            algorithm="HS256"
        )

    MIN_PASSWORD_LENGTH = 8
    PASSWORD_VALIDATION_PATTERN = r'^[A-Za-z0-9!@#$%^&*]+$'
    @staticmethod
    def _validate_password(password: str) -> None:
        if len(password) < UserService.MIN_PASSWORD_LENGTH:
            raise ValidationException(ValidationErrorCode.MinimumLengthNotReached, "Password must be at least 8 characters long.")

        if not re.fullmatch(UserService.PASSWORD_VALIDATION_PATTERN, password):
            raise ValidationException(
                ValidationErrorCode.InvalidSymbolEncountered,
                "Password must contain only latin letters, numbers and special characters."
            )
        return None

    EMAIL_MAX_LENGTH = 254
    EMAIL_VALIDATION_PATTERN = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'

    @staticmethod
    def _validate_email(email: str):
        if not email:
            raise ValidationException(
                ValidationErrorCode.EmailCannotBeEmpty,
                "Email cannot be empty"
            )

        if len(email) > UserService.EMAIL_MAX_LENGTH:
            return ValidationException(
                ValidationErrorCode.EmailMaxLengthExceeded,
                f"Email must be less than {UserService.EMAIL_MAX_LENGTH} characters"
            )

        if not re.fullmatch(UserService.EMAIL_VALIDATION_PATTERN, email):
            return ValidationException(
                ValidationErrorCode.InvalidEmailFormat,
                "Please enter a valid email address (e.g., user@example.com)"
            )

        if email.startswith('.') or email.endswith('.'):
            return ValidationException(
                ValidationErrorCode.InvalidEmailFormat,
                "Email cannot start or end with a dot"
            )

        if '..' in email:
            return ValidationException(
                ValidationErrorCode.InvalidEmailFormat,
                "Email cannot contain consecutive dots"
            )
        return None

    @staticmethod
    def hash_password(password: str) -> str:
        """Hash a password for storing."""
        salt = bcrypt.gensalt()
        return bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')

    @staticmethod
    def verify_password(plain_password: str, hashed_password: str) -> bool:
        """Verify a stored password against one provided by user"""
        return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))

    @staticmethod
    def __get_account(client_account) -> AccountInfoModel.AccountInfoModel:
        return AccountInfoModel.AccountInfoModel(
            id=client_account.id,
            type=UserService.__get_account_type(client_account.type),
            name=client_account.name,
            status=UserService.__get_account_status(client_account.status),
            opened_date=client_account.opened_date.ToDatetime(),
            closed_date=client_account.closed_date.ToDatetime(),
            access_level=UserService.__get_account_access_level(client_account.access_level)
        )

    @staticmethod
    def __get_account_type(client_account_type) -> AccountTypeModel.AccountTypeModel:
        return AccountTypeModel.AccountTypeModel(client_account_type)

    @staticmethod
    def __get_account_status(client_account_status) -> AccountStatusModel.AccountStatusModel:
        return AccountStatusModel.AccountStatusModel(client_account_status)

    @staticmethod
    def __get_account_access_level(client_account_access_level) -> AccountAccessLevelModel.AccountAccessLevelModel:
        return AccountAccessLevelModel.AccountAccessLevelModel(client_account_access_level)
