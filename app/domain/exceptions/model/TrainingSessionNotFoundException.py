from app.domain.BusinessErrorCode import BusinessErrorCode
from app.domain.BusinessException import BusinessException


class TrainingSessionNotFoundException(BusinessException):
    def __init__(
            self,
            training_session_id: int,
            training_session_source: str | None = None
    ):
        message = f'Training session {training_session_id} not found' if not training_session_source else f'Training session {training_session_id} not found in source {training_session_source}'
        super().__init__(BusinessErrorCode.TrainingSessionNotFound, message)
