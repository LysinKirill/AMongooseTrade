from app.domain.BusinessErrorCode import BusinessErrorCode
from app.domain.BusinessException import BusinessException


class GridSearchNotFoundException(BusinessException):
    def __init__(
            self,
            grid_search_id: int,
            grid_search_source: str | None = None
    ):
        message = f'Grid search {grid_search_id} not found' if not grid_search_source else f'Backtest {grid_search_id} not found in source {grid_search_source}'
        super().__init__(BusinessErrorCode.BacktestNotFound, message)
