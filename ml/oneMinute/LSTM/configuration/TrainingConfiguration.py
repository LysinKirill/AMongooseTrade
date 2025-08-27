from dataclasses import dataclass
from datetime import datetime

@dataclass(frozen=True)
class TrainingConfiguration:
    instrument_id: str
    train_period_start_utc: datetime
    train_period_end_utc: datetime
    batch_size: int
    epochs: int
    learning_rate: float
