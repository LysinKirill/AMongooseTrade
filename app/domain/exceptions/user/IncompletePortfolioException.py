from app.domain.BusinessErrorCode import BusinessErrorCode
from app.domain.BusinessException import BusinessException


class IncompletePortfolioException(BusinessException):
    def __init__(self,):
        message = f'Client returned portfolio with some required fields missing.'
        super().__init__(BusinessErrorCode.IncompletePortfolio, message)
