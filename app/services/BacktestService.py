from datetime import time, timezone, datetime

import numpy as np

from app.domain.exceptions.backtest.AmbiguousInstrumentException import AmbiguousInstrumentException
from app.domain.exceptions.backtest.BacktestAlreadyQueuedException import BacktestAlreadyQueuedException
from app.domain.exceptions.backtest.BacktestNotFoundException import BacktestNotFoundException
from app.domain.exceptions.backtest.BacktestResult import BacktestResult
from app.domain.exceptions.backtest.GridSearchNotFoundException import GridSearchNotFoundException
from app.domain.exceptions.backtest.InvalidBacktestStateTransitionException import InvalidBacktestStateTransitionException
from app.domain.exceptions.backtest.InvalidGridSearchStateTransitionException import \
    InvalidGridSearchStateTransitionException
from app.domain.exceptions.model.ModelNotFoundException import ModelNotFoundException
from app.domain.exceptions.user.UserNotFoundException import UserNotFoundException
from app.domain.models.backtest import GridSearchId
from app.domain.models.backtest.BacktestModel import BacktestModel
from app.domain.models.backtest.BacktestStatusModel import BacktestStatusModel
from app.domain.models.backtest.GridSearchModel import GridSearchModel
from app.domain.models.backtest.GridSearchStatusModel import GridSearchStatusModel
from app.domain.models.backtest.requests.EnqueueBacktestRequestModel import EnqueueBacktestRequestModel
from app.domain.models.backtest.requests.EnqueueGridSearchRequestModel import EnqueueGridSearchRequestModel
from app.domain.models.backtest.responses.EnqueueBacktestResponseModel import EnqueueBacktestResponseModel
from app.domain.models.backtest.responses.EnqueueGridSearchResponseModel import EnqueueGridSearchResponseModel
from app.domain.models.backtest.responses.GetBacktestForUserResponseModel import GetBacktestForUserResponseModel
from app.domain.services.IBacktestService import IBacktestService
from app.domain.services.IClaimValuesService import IClaimValuesService
from app.mappers.domain_dal.BacktestMapper import BacktestMapper
from app.services.ModelExecutionService import ModelExecutionService
from dataAccess.interfaces.IBacktestRepository import IBacktestRepository
from dataAccess.interfaces.IGridSearchRepository import IGridSearchRepository
from dataAccess.interfaces.IModelRepository import IModelRepository
from dataAccess.interfaces.IUserRepository import IUserRepository
from dataAccess.models.backtest.AddBacktestRequest import AddBacktestRequest
from dataAccess.models.backtest.BacktestStatus import BacktestStatus
from dataAccess.models.backtest.GridSerachStatus import GridSearchStatus
from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.model.config.post_train.LstmPostTrainConfigRecord import LstmPostTrainConfigRecord
from externalClients.TInvestApi.handlers.InstrumentsClient import InstrumentsClient
from ml.data.HistoryCandleGenerator import HistoryCandleGenerator
from ml.data.PresetTradingWindowManager import PresetTradingWindowManager
from ml.data.TestBroker import TestBroker
from ml.dataAugmentation.Normalizer import Normalizer
from ml.runner.BatchBacktestRunner import BatchBacktestRunner
from ml.runner.StockTrader import StockTrader
from ml.runner.configuration.TradingConfiguration import TradingConfiguration


class BacktestService(IBacktestService):
    def __init__(
            self,
            backtest_repository: IBacktestRepository,
            user_repository: IUserRepository,
            model_repository: IModelRepository,
            grid_search_repository: IGridSearchRepository,
            instruments_client: InstrumentsClient,
            claim_values_service: IClaimValuesService,
    ):
        self.backtest_repository = backtest_repository
        self.user_repository = user_repository
        self.model_repository = model_repository
        self.instruments_client = instruments_client
        self.claim_values_service = claim_values_service
        self.grid_search_repository = grid_search_repository


    async def enqueue_backtest(self, request: EnqueueBacktestRequestModel) -> EnqueueBacktestResponseModel:
        user = await self.user_repository.get_user_by_email(request.user_email)
        if user is None:
            raise UserNotFoundException(user_email=request.user_email, source="PostgreSQL user table")

        model = await self.model_repository.get_short_model_info(request.model_id)
        if model is None:
            raise ModelNotFoundException(request.model_id, model_source="PostgreSQL model table")

        user_backtests = await self.backtest_repository.get_user_backtests(user_id=user.id)
        already_queued_backtest_ids = list(
            map(
                lambda backtest: backtest.id,
                filter(
                    lambda backtest: backtest.status == BacktestStatus.PENDING or
                                     backtest.status == BacktestStatus.RUNNING,
                    user_backtests
                )
            )
        )

        if already_queued_backtest_ids:
            raise BacktestAlreadyQueuedException(user_id=user.id, backtest_ids=already_queued_backtest_ids)

        backtest_id = await self.backtest_repository.create_backtest(
            user_id=user.id,
            model_id=model.id,
            allocated_amount=request.initial_balance,
            from_=request.from_,
            to=request.to,
            buy_threshold=request.buy_threshold,
            sell_threshold=request.sell_threshold,
        )

        return EnqueueBacktestResponseModel(backtest_id=backtest_id)

    async def get_backtest(self, backtest_id: int) -> BacktestModel:
        db_backtest = await self.backtest_repository.get_backtest(backtest_id)
        if db_backtest is None:
            raise BacktestNotFoundException(backtest_id=backtest_id, backtest_source="PostgreSQL backtest table")

        return BacktestMapper.get_domain_backtest(db_backtest)

    async def get_backtest_status(self, backtest_id: int) -> BacktestStatusModel:
        return (await self.get_backtest(backtest_id)).status

    async def get_first_backtest_by_status(self, status: BacktestStatusModel) -> BacktestModel | None:
        return await self.backtest_repository.get_first_backtest_by_status(
            BacktestMapper.get_db_backtest_status(status))

    async def run_backtest(self, backtest_id: int) -> None:
        # TODO: add support for specifying commission
        default_commission = 0.0005

        db_backtest = await self.backtest_repository.get_backtest(backtest_id)
        if db_backtest is None:
            raise BacktestNotFoundException(backtest_id, "PostgreSQL backtest table")

        backtest = BacktestMapper.get_domain_backtest(db_backtest)
        user_info = backtest.user_info

        model = await self.model_repository.get_model(backtest.model_info.id)

        if model is None:
            raise ModelNotFoundException(backtest.model_info.id, "PostgreSQL models table")

        invest_api_key = user_info.invest_api_key
        sell_signal = backtest.sell_threshold if backtest.sell_threshold is not None else ModelExecutionService.DEFAULT_SELL_SIGNAL
        buy_signal = backtest.buy_threshold if backtest.buy_threshold is not None else ModelExecutionService.DEFAULT_BUY_SIGNAL
        initial_balance = backtest.initial_balance

        client_response_instruments = await self.instruments_client.get_instruments(
            instrument_ids=[model.instrument_id],
            api_key=invest_api_key,
        )

        if (
                client_response_instruments is None or
                len(client_response_instruments) != 1
        ):
            raise AmbiguousInstrumentException(
                instrument_id=model.instrument_id,
                instrument_source="T-invest instruments client",
                ambiguity_reason="Expected exactly 1 instrument",
            )

        lot_size = client_response_instruments[0].lot

        test_candle_source = HistoryCandleGenerator(
            invest_api_key=invest_api_key,
            start_timestamp=backtest.test_period_start,
            end_timestamp=backtest.test_period_end,
            instrument_id=model.instrument_id
        )

        #TODO: this may be significantly affecting the results of ALL backtests
        test_trading_window_manager = PresetTradingWindowManager(
            trading_windows=[(time(hour=7, minute=0, second=0, microsecond=0),
                              time(hour=16, minute=50, second=0, microsecond=0))],
        )

        test_broker = TestBroker(
            start_balance=backtest.initial_balance,
            lot_size=lot_size,
            commission=default_commission,
        )

        test_trading_config = TradingConfiguration(
            sell_signal=sell_signal,
            buy_signal=buy_signal,
        )

        if model.model_type != ModelType.LSTM or not isinstance(model.config, LstmPostTrainConfigRecord):
            raise NotImplementedError(f"Running backtests on models of type {model.model_type} is not yet implemented")
        lstm_config : LstmPostTrainConfigRecord = model.config

        normalizer = Normalizer(
            mins=np.array(lstm_config.normalizer_mins, dtype=np.float32),
            maxs=np.array(lstm_config.normalizer_maxs, dtype=np.float32),
        )

        test_trader = StockTrader(
            model=model.model,
            trading_configuration=test_trading_config,
            invest_api_key=invest_api_key,
            instrument_id=model.instrument_id,
            candle_source=test_candle_source,
            broker=test_broker,
            trading_window_manager=test_trading_window_manager,
            account_id=user_info.invest_account_id,
            scaler=normalizer,
            candle_interval=BacktestMapper.candle_interval_to_timeframe(lstm_config.candle_interval),
        )


        start_timestamp = datetime.now(timezone.utc)
        await self.backtest_repository.update_backtest_status(
            backtest_id=backtest_id,
            status=BacktestStatus.RUNNING,
            started_at=start_timestamp,
        )
        await test_trader.start_trading()
        end_timestamp = datetime.now(timezone.utc)
        final_portfolio_value = test_broker.portfolio_value

        backtest_result = BacktestResult(
            backtest_id=backtest_id,
            profit=final_portfolio_value - initial_balance,
            trades_count=test_broker.total_trades,
            final_balance=test_broker.balance,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )

        await self.backtest_repository.set_backtest_result(backtest_result)

    async def update_backtest_status(self, backtest_id: int, status: BacktestStatusModel) -> None:
        db_backtest = await self.backtest_repository.get_backtest(backtest_id)
        if db_backtest is None:
            raise BacktestNotFoundException(backtest_id, backtest_source="PostgreSQL backtest table")

        source_status = BacktestMapper.get_domain_backtest_status(db_backtest.status)
        is_source_final = BacktestService._is_final_backtest_status(source_status)

        if is_source_final and source_status != status:
            raise InvalidBacktestStateTransitionException(source_status, status)

        started_at = datetime.now(timezone.utc) if (
                db_backtest.status == BacktestStatus.PENDING and
                status == BacktestStatusModel.RUNNING
        ) else None

        finished_at = datetime.now(timezone.utc) if (
                db_backtest.status == BacktestStatus.RUNNING and
                status == BacktestStatusModel.COMPLETED
        ) else None

        await self.backtest_repository.update_backtest_status(
            backtest_id=backtest_id,
            status=BacktestMapper.get_db_backtest_status(status),
            started_at=started_at,
            finished_at=finished_at
        )

    async def cancel_backtest(self, backtest_id: int) -> None:
        await self.update_backtest_status(backtest_id=backtest_id, status=BacktestStatusModel.CANCELLED)

    async def get_backtests_for_user(self) -> GetBacktestForUserResponseModel:
        user_email = await self.claim_values_service.get_email()
        user = await self.user_repository.get_user_by_email(user_email)
        if user is None:
            raise UserNotFoundException(user_email=user_email, source="PostgreSQL user table")

        backtests = await self.backtest_repository.get_user_backtests(user.id)
        return GetBacktestForUserResponseModel(
            backtests=list(map(BacktestMapper.get_domain_backtest, backtests))
        )

    async def enqueue_grid_search(self, request: EnqueueGridSearchRequestModel) -> EnqueueGridSearchResponseModel:
        user_email = await self.claim_values_service.get_email()
        user = await self.user_repository.get_user_by_email(user_email)
        if user is None:
            raise UserNotFoundException(user_email=user_email, source="PostgreSQL user table")

        model = await self.model_repository.get_short_model_info(request.model_id)
        if model is None:
            raise ModelNotFoundException(request.model_id, model_source="PostgreSQL model table")

        #TODO: add grid search rate limit for a single user

        started_grid_search_id = await self.grid_search_repository.create_grid_search(
            search_period_start=request.from_,
            search_period_end=request.to,
            model_id=model.id,
            started_by_user_id=user.id,
            min_buy_threshold=request.buy_thresholds.start,
            max_buy_threshold=request.buy_thresholds.stop,
            buy_sample_count=request.buy_thresholds.number_of_points,
            min_sell_threshold=request.sell_thresholds.start,
            max_sell_threshold=request.sell_thresholds.stop,
            sell_sample_count=request.sell_thresholds.number_of_points,
            initial_balance=request.initial_balance,
        )

        return EnqueueGridSearchResponseModel(grid_search_id=started_grid_search_id)

    async def get_grid_search(self, grid_search_id: GridSearchId) -> GridSearchModel:
        db_grid_search = await self.grid_search_repository.get_grid_search(grid_search_id)
        if db_grid_search is None:
            raise GridSearchNotFoundException(grid_search_id=grid_search_id, grid_search_source="PostgreSQL grid_searches table")

        return BacktestMapper.get_domain_grid_search(db_grid_search)

    async def get_first_grid_search_by_status(self, status: GridSearchStatusModel) -> GridSearchModel | None:
        db_grid_search = await self.grid_search_repository.get_first_grid_search_by_status(BacktestMapper.get_db_grid_search_status(status))
        if db_grid_search is None:
            return None

        return BacktestMapper.get_domain_grid_search(db_grid_search)

    async def run_grid_search(self, grid_search_id: GridSearchId) -> None:
        # TODO: add support for specifying commission
        db_grid_search = await self.grid_search_repository.get_grid_search(grid_search_id)
        if db_grid_search is None:
            raise GridSearchNotFoundException(grid_search_id, "PostgreSQL backtest table")

        grid_search = BacktestMapper.get_domain_grid_search(db_grid_search)
        user_info = await self.user_repository.get_user_by_id(grid_search.started_by_user_id)
        if user_info is None:
            raise UserNotFoundException(user_id=grid_search_id, source="PostgreSQL user table")

        model = await self.model_repository.get_model(grid_search.model_id)
        if model is None:
            raise ModelNotFoundException(grid_search.model_id, "PostgreSQL models table")

        invest_api_key = user_info.invest_api_key

        client_response_instruments = await self.instruments_client.get_instruments(
            instrument_ids=[model.instrument_id],
            api_key=invest_api_key,
        )

        if (
                client_response_instruments is None or
                len(client_response_instruments) != 1
        ):
            raise AmbiguousInstrumentException(
                instrument_id=model.instrument_id,
                instrument_source="T-invest instruments client",
                ambiguity_reason="Expected exactly 1 instrument",
            )

        lot_size = client_response_instruments[0].lot

        test_candle_source = HistoryCandleGenerator(
            invest_api_key=invest_api_key,
            start_timestamp=grid_search.period_from,
            end_timestamp=grid_search.period_to,
            instrument_id=model.instrument_id
        )

        # TODO: this may be significantly affecting the results of ALL backtests
        test_trading_window_manager = PresetTradingWindowManager(
            trading_windows=[(time(hour=7, minute=0, second=0, microsecond=0),
                              time(hour=16, minute=50, second=0, microsecond=0))],
        )

        batch_backtest_runner = BatchBacktestRunner(
            model_info=model,
            invest_api_key=invest_api_key,
            account_id=user_info.invest_account_id,
            lot_size=lot_size,
            trading_window_manager=test_trading_window_manager,
            candle_source=test_candle_source,
            buy_thresholds=grid_search.buy_thresholds,
            sell_thresholds=grid_search.sell_thresholds,
            initial_balance=grid_search.initial_balance,
            # commission=, TODO: add support for commission
        )

        start_timestamp = datetime.now(timezone.utc)
        await self.grid_search_repository.update_grid_search(
            grid_search_id=grid_search_id,
            status=GridSearchStatus.RUNNING,
            started_at=start_timestamp,
        )
        batch_backtest_result = await batch_backtest_runner.perform_grid_search_backtesting()
        await self.backtest_repository.add_backtests(
            backtests=[AddBacktestRequest(
                user_id=user_info.id,
                model_id=grid_search.model_id,
                status=BacktestStatus.COMPLETED,
                profit=result.profit,
                trades_count=result.total_trades,
                initial_balance=grid_search.initial_balance,
                created_at=grid_search.created_at,
                buy_threshold=trading_params.buy_threshold,
                sell_threshold=trading_params.sell_threshold,
                started_at=result.started_at,
                finished_at=result.finished_at,
                test_period_start=grid_search.period_from,
                test_period_end=grid_search.period_to,
                final_balance=grid_search.initial_balance + result.profit, #TODO: either this is wrong or final_balance column should be removed
                grid_search_id=grid_search_id,
            ) for trading_params, result in batch_backtest_result.results_map.items()
            ]
        )

        end_timestamp = datetime.now(timezone.utc)
        #TODO: backtests update and grid search update are not transactional
        await self.grid_search_repository.update_grid_search(
            grid_search_id=grid_search_id,
            status=GridSearchStatus.COMPLETED,
            started_at=start_timestamp,
            finished_at=end_timestamp
        )

    async def update_grid_search_status(self, grid_search_id: GridSearchId, status: GridSearchStatusModel) -> None:
        db_grid_search = await self.grid_search_repository.get_grid_search(grid_search_id)
        if db_grid_search is None:
            raise GridSearchNotFoundException(grid_search_id, grid_search_source="PostgreSQL grid_searches table")

        source_status = BacktestMapper.get_domain_grid_search_status(db_grid_search.status)
        is_source_final = BacktestService._is_final_grid_search_status(source_status)

        if is_source_final and source_status != status:
            raise InvalidGridSearchStateTransitionException(source_status, status)

        started_at = datetime.now(timezone.utc) if (
                db_grid_search.status == GridSearchStatus.PENDING and
                status == GridSearchStatusModel.RUNNING
        ) else None

        finished_at = datetime.now(timezone.utc) if (
                db_grid_search.status == GridSearchStatus.RUNNING and
                status == GridSearchStatusModel.COMPLETED
        ) else None

        await self.grid_search_repository.update_grid_search(
            grid_search_id=grid_search_id,
            status=BacktestMapper.get_db_grid_search_status(status),
            started_at=started_at,
            finished_at=finished_at
        )

    @staticmethod
    def _is_final_backtest_status(status: BacktestStatusModel) -> bool:
        return (status == BacktestStatus.COMPLETED or
                status == BacktestStatus.FAILED or
                status == BacktestStatus.CANCELLED)

    @staticmethod
    def _is_final_grid_search_status(status: GridSearchStatusModel) -> bool:
        return (status == GridSearchStatusModel.COMPLETED or
                status == GridSearchStatusModel.FAILED or
                status == GridSearchStatusModel.CANCELLED)
