from app.domain.BusinessErrorCode import BusinessErrorCode
from app.domain.BusinessException import BusinessException


class AmbiguousInstrumentException(BusinessException):
    def __init__(
            self,
            instrument_id: str,
            instrument_source: str | None = None,
            ambiguity_reason: str | None = None
    ):
        message = f'Ambiguous instrument resolved for id: {instrument_id}'
        if instrument_source is not None:
            message += f' in source: {instrument_source}'
        if ambiguity_reason is not None:
            message += f'\nAmbiguity reason: {ambiguity_reason}'

        super().__init__(BusinessErrorCode.AmbiguousInstrument, message)