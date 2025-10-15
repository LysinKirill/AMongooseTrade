from dataclasses import dataclass


@dataclass(frozen=True)
class GridSearchResultModel:
    best_buy_threshold: float
    best_sell_threshold: float
    profit: float
