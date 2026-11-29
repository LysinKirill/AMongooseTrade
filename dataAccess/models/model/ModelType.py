from enum import Enum


class ModelType(str, Enum):
    LSTM = "LSTM"
    GBDT = "GBDT"