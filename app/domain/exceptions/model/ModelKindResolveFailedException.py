from app.domain.BusinessErrorCode import BusinessErrorCode
from app.domain.BusinessException import BusinessException


class ModelKindResolveFailedException(BusinessException):
    def __init__(
            self,
            resolve_failure_reason: str | None = None
    ):
        message = f'Model kind could not be resolved.'
        if resolve_failure_reason is not None:
            message += f' Resolve failure reason: {resolve_failure_reason}'
        super().__init__(BusinessErrorCode.ModelKindResolveFailed, message)
