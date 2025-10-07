from abc import ABC
from dataclasses import dataclass

from app.domain.models.ml_model.CandleIntervalModel import CandleIntervalModel


@dataclass
class BasePostTrainConfig(ABC):
    candle_interval: CandleIntervalModel
