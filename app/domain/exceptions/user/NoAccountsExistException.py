from app.domain.BusinessErrorCode import BusinessErrorCode
from app.domain.BusinessException import BusinessException


class NoAccountsExistException(BusinessException):
    def __init__(self):
        message = f'No invest accounts for user found.'
        super().__init__(BusinessErrorCode.InvestAccountNotFound, message)
