from dataclasses import dataclass
from app.domain.models.invest.MissingIntervalModel import MissingIntervalModel


@dataclass(frozen=True)
class GetMissingPersistedCandlesResponseModel:
    missing_intervals: list[MissingIntervalModel]
