from dataclasses import dataclass


@dataclass(frozen=True)
class PersistCandlesResponseModel:
    external_calls_count: int
