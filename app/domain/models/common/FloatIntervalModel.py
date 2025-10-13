from dataclasses import dataclass


@dataclass(frozen=True)
class FloatIntervalModel:
    start: float
    stop: float
    number_of_points: int
