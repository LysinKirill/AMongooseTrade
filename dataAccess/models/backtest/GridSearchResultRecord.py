from dataclasses import dataclass


@dataclass(frozen=True)
class GridSearchResultRecord:
    best_buy_threshold: float
    best_sell_threshold: float
    final_portfolio_value: float
