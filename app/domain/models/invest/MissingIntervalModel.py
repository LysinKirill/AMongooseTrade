from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class MissingIntervalModel:
    start: datetime
    end: datetime
