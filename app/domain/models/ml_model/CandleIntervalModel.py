from enum import Enum


class CandleIntervalModel(str, Enum):
    ONE_MINUTE = '1m'
    FIVE_MINUTES = '5m'
    THIRTY_MINUTES = '30m'
    ONE_HOUR = '1h'
    ONE_DAY = '1d'
