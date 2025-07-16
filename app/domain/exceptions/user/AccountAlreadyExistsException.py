from app.domain.BusinessErrorCode import BusinessErrorCode
from app.domain.BusinessException import BusinessException


class AccountAlreadyExistsException(BusinessException):
    def __init__(
            self,
            email: str
    ):
        message = f"Account with specified email ({email}) already exists."
        super().__init__(BusinessErrorCode.AccountAlreadyExists, message)
