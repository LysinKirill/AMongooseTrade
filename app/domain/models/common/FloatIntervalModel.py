from dataclasses import dataclass


@dataclass(frozen=True)
class FloatIntervalModel:
    start: float
    end: float
    number_of_points: int
