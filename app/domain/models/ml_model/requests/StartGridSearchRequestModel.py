from dataclasses import dataclass
from datetime import datetime

import numpy.typing as npt


@dataclass(frozen=True)
class StartGridSearchRequestModel:
    model_id: int
    from_: datetime
    to: datetime
    buy_thresholds: npt.NDArray[float]
    sell_thresholds: npt.NDArray[float]
    initial_balance: float
