from app.domain.models.backtest.BacktestModel import BacktestModel
from app.domain.models.backtest.BacktestStatusModel import BacktestStatusModel
from app.domain.models.backtest.GridSearchModel import GridSearchModel
from app.domain.models.backtest.GridSearchResultModel import GridSearchResultModel
from app.domain.models.backtest.GridSearchStatusModel import GridSearchStatusModel
from app.domain.models.common.FloatIntervalModel import FloatIntervalModel
from app.domain.models.invest.TimeFrameModel import TimeFrameModel
from app.mappers.domain_dal.CommonMapper import CommonMapper
from dataAccess.models.backtest.BacktestRecord import BacktestRecord
from dataAccess.models.backtest.BacktestStatus import BacktestStatus
from dataAccess.models.backtest.GridSearchRecord import GridSearchRecord
from dataAccess.models.backtest.GridSearchResultRecord import GridSearchResultRecord
from dataAccess.models.backtest.GridSerachStatus import GridSearchStatus
from dataAccess.models.model.CandleInterval import CandleInterval


class BacktestMapper:
    @staticmethod
    def get_domain_grid_search(db_grid_search: GridSearchRecord) -> GridSearchModel:
        return GridSearchModel(
            grid_search_id=db_grid_search.id,
            model_id=db_grid_search.model_id,
            status=BacktestMapper.get_domain_grid_search_status(db_grid_search.status),
            created_at=db_grid_search.created_at,
            period_from=db_grid_search.search_period_start,
            period_to=db_grid_search.search_period_end,
            result=BacktestMapper.get_domain_grid_search_result(db_grid_search.result),
            started_at=db_grid_search.started_at,
            finished_at=db_grid_search.finished_at,
            started_by_user_id=db_grid_search.started_by_user_id,
            buy_thresholds=FloatIntervalModel(
                start=db_grid_search.min_buy_threshold,
                stop=db_grid_search.max_buy_threshold,
                number_of_points=db_grid_search.buy_sample_count
            ),
            sell_thresholds=FloatIntervalModel(
                start=db_grid_search.min_sell_threshold,
                stop=db_grid_search.max_sell_threshold,
                number_of_points=db_grid_search.sell_sample_count
            ),
            initial_balance=db_grid_search.initial_balance,
        )


    @staticmethod
    def get_domain_grid_search_result(db_grid_search_result: GridSearchResultRecord) -> GridSearchResultModel:
        return GridSearchResultModel(
            best_buy_threshold=db_grid_search_result.best_buy_threshold,
            best_sell_threshold=db_grid_search_result.best_sell_threshold,
            final_portfolio_value=db_grid_search_result.final_portfolio_value
        )


    @staticmethod
    def get_domain_grid_search_status(db_grid_search_status: GridSearchStatus) -> GridSearchStatusModel:
        match db_grid_search_status.value:
            case GridSearchStatus.PENDING:      return GridSearchStatusModel.PENDING
            case GridSearchStatus.RUNNING:      return GridSearchStatusModel.RUNNING
            case GridSearchStatus.COMPLETED:    return GridSearchStatusModel.COMPLETED
            case GridSearchStatus.FAILED:       return GridSearchStatusModel.FAILED
            case GridSearchStatus.CANCELLED:    return GridSearchStatusModel.CANCELLED
        return GridSearchStatusModel.UNKNOWN


    @staticmethod
    def get_domain_backtest(db_backtest: BacktestRecord) -> BacktestModel:
        return BacktestModel(
            id=db_backtest.id,
            user_info=CommonMapper.get_domain_user(db_backtest.user_info),
            model_info=CommonMapper.get_domain_model(db_backtest.model_info),
            started_at=db_backtest.started_at,
            finished_at=db_backtest.finished_at,
            test_period_start=db_backtest.test_period_start,
            test_period_end=db_backtest.test_period_end,
            status=BacktestMapper.get_domain_backtest_status(db_backtest.status),
            profit=db_backtest.profit,
            trades_count=db_backtest.trades_count,
            initial_balance=db_backtest.initial_balance,
            final_balance=db_backtest.final_balance,
            created_at=db_backtest.created_at,
            buy_threshold=db_backtest.buy_threshold,
            sell_threshold=db_backtest.sell_threshold,
        )


    @staticmethod
    def get_domain_backtest_status(db_backtest_status: BacktestStatus) -> BacktestStatusModel:
        match db_backtest_status:
            case BacktestStatus.PENDING:    return BacktestStatusModel.PENDING
            case BacktestStatus.FAILED:     return BacktestStatusModel.FAILED
            case BacktestStatus.RUNNING:    return BacktestStatusModel.RUNNING
            case BacktestStatus.COMPLETED:  return BacktestStatusModel.COMPLETED
            case BacktestStatus.CANCELLED:  return BacktestStatusModel.CANCELLED
        return BacktestStatusModel.UNKNOWN


    @staticmethod
    def get_db_backtest_status(domain_backtest_status: BacktestStatusModel) -> BacktestStatus:
        match domain_backtest_status:
            case BacktestStatusModel.PENDING:   return BacktestStatus.PENDING
            case BacktestStatusModel.FAILED:    return BacktestStatus.FAILED
            case BacktestStatusModel.RUNNING:   return BacktestStatus.RUNNING
            case BacktestStatusModel.COMPLETED: return BacktestStatus.COMPLETED
            case BacktestStatusModel.CANCELLED: return BacktestStatus.CANCELLED
        raise ValueError(f"Unknown backtest status for db: {domain_backtest_status}")


    @staticmethod
    def candle_interval_to_timeframe(candle_interval: CandleInterval) -> TimeFrameModel:
        match candle_interval:
            case CandleInterval.ONE_MINUTE:     return TimeFrameModel.OneMinute
            case CandleInterval.FIVE_MINUTES:   return TimeFrameModel.FiveMinutes
            case CandleInterval.THIRTY_MINUTES: return TimeFrameModel.ThirtyMinutes
            case CandleInterval.ONE_HOUR:       return TimeFrameModel.OneHour
            case CandleInterval.ONE_DAY:        return TimeFrameModel.OneDay
        raise ValueError(f"Unknown candle interval: {candle_interval}")

    @staticmethod
    def get_db_grid_search_status(domain_status: GridSearchStatusModel) -> GridSearchStatus:
        match domain_status:
            case GridSearchStatusModel.PENDING: return GridSearchStatus.PENDING
            case GridSearchStatusModel.RUNNING: return GridSearchStatus.RUNNING
            case GridSearchStatusModel.COMPLETED: return GridSearchStatus.COMPLETED
            case GridSearchStatusModel.FAILED: return GridSearchStatus.FAILED
            case GridSearchStatusModel.CANCELLED: return GridSearchStatus.CANCELLED
        raise ValueError(f"Unknown grid search status for db: {domain_status}")
