import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
import numpy as np
import torch
from app.domain.models.common.FloatIntervalModel import FloatIntervalModel
from app.domain.models.invest.CandleModel import CandleModel
from app.domain.models.invest.TimeFrameModel import TimeFrameModel
from dataAccess.models.model.CandleInterval import CandleInterval
from dataAccess.models.model.GetModelResponse import GetModelResponse
from dataAccess.models.model.config.post_train.LstmPostTrainConfigRecord import LstmPostTrainConfigRecord
from ml.data.interface.ICandleGenerator import ICandleGenerator
from ml.data.interface.ITradingWindowManager import ITradingWindowManager
from ml.dataAugmentation.Normalizer import Normalizer


@dataclass(frozen=True)
class TradingParametersConfig:
    sell_threshold: float
    buy_threshold: float


@dataclass(frozen=True)
class RunResult:
    total_trades: int
    profit: float
    started_at: datetime
    finished_at: datetime

@dataclass(frozen=True)
class BatchRunResult:
    results_map: dict[TradingParametersConfig, RunResult]

# TODO: verify this against single backtest
class BatchBacktestRunner:
    def __init__(
            self,
            model_info: GetModelResponse,
            invest_api_key: str,
            account_id: str,
            lot_size: int,
            trading_window_manager: ITradingWindowManager,
            candle_source: ICandleGenerator,
            buy_thresholds: FloatIntervalModel,
            sell_thresholds: FloatIntervalModel,
            initial_balance: float,
            commission: float = 0.0005,
    ):
        #TODO: user TestBroker instead of manually tracking trading state
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.ERROR)
        self.logger = logger
        self.trading_window_manager = trading_window_manager
        self.candle_source = candle_source
        if not isinstance(model_info.config, LstmPostTrainConfigRecord):
            raise NotImplementedError("Currently grid search is only supported for Lstm models")

        self.model_config: LstmPostTrainConfigRecord = model_info.config
        self.candle_interval = BatchBacktestRunner._candle_interval_to_timeframe(self.model_config.candle_interval)
        self.lookback = self.model_config.sequence_length

        self.lot_size = lot_size
        self.invest_api_key = invest_api_key
        self.account_id = account_id
        self.model = model_info.model
        self.instrument_id = model_info.instrument_id
        self.commission = commission
        self.initial_balance = initial_balance
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model.eval().to(self.device)
        self.candles: list[CandleModel] | None = None
        self.predictions: np.ndarray | None = None
        self.scaler = Normalizer(
            mins=np.array(self.model_config.normalizer_mins, dtype=np.float32),
            maxs=np.array(self.model_config.normalizer_maxs, dtype=np.float32),
        )

        self.trading_parameters = [
            TradingParametersConfig(
                sell_threshold=sell_threshold,
                buy_threshold=buy_threshold
            )
            for sell_threshold in
            np.linspace(sell_thresholds.start, sell_thresholds.stop, sell_thresholds.number_of_points)
            for buy_threshold in np.linspace(buy_thresholds.start, buy_thresholds.stop, buy_thresholds.number_of_points)
        ]
        self.results_map: dict[TradingParametersConfig, RunResult] = {}

    time_diff_tolerance = timedelta(seconds=10)

    async def _load_all_candles(self):
        candle_gen = self.candle_source.generate_candles(
            self.instrument_id,
            self.candle_interval,
            self.lookback,
            self.invest_api_key
        )
        self.candles = [item async for item in candle_gen]

    async def _set_all_predictions(self):
        """Perform batch inference for all possible sequences"""
        if self.candles is None:
            await self._load_all_candles()

        sequences = []
        for i in range(len(self.candles) - self.lookback):
            features = np.array([
                [candle.close]
                for candle in self.candles[i:i + self.lookback]
            ])
            sequences.append(features)

        if not sequences:
            self.predictions = np.array([])
            return

        normalized_sequences = [self.scaler.transform(seq) for seq in sequences]
        batch_tensor = torch.FloatTensor(np.array(normalized_sequences)).to(self.device)

        with torch.no_grad():
            predictions = self.model(batch_tensor).cpu().numpy()

        self.predictions = np.array([
            # The normalizer is fitted on a single feature (close price),
            # so each raw prediction is a scalar in normalized space.
            self.scaler.inverse_transform(np.array([[pred]]))[0][0]
            for pred in predictions
        ])

    async def _simulate_trading_for_parameters(
            self,
            trading_config: TradingParametersConfig
    ) -> RunResult:
        """Simulate trading with given parameters using precomputed predictions"""
        #TODO: stop loss / take profit
        # Reset state for this parameter combination
        current_balance = self.initial_balance
        current_shares = 0
        total_trades = 0
        candle_history: list[CandleModel] = []

        started_at = datetime.now()

        for i in range(self.lookback, len(self.candles)):
            if i % 1000 == 0:
                #yields control every 1000 iterations so that CPU-bound task does not overwhelm execution
                #i've performed a couple of tests: the effect of this yielding on a backtest execution time is negligible
                #TODO: come up with a better approach for parallelization in background workers
                await asyncio.sleep(0)
            current_candle = self.candles[i]

            if len(candle_history) != 0:
                last_candle = candle_history[-1]
                time_diff = current_candle.timestamp - last_candle.timestamp
                min_timedelta = BatchBacktestRunner._timeframe_to_timedelta(self.candle_interval)

                if time_diff < (min_timedelta - BatchBacktestRunner.time_diff_tolerance):
                    self.logger.debug("Skipping trading cycle due to time difference being too short\n"
                                      "Last candle timestamp: {}, current candle timestamp: {}, model candle interval: {}\n",
                                      time_diff,
                                      current_candle,
                                      self.candle_interval
                                      )
                    continue

            prediction_idx = i - self.lookback

            candle_history.append(current_candle)
            if len(candle_history) > self.lookback:
                candle_history = candle_history[-self.lookback:]

            current_price = current_candle.close
            pred_price = self.predictions[prediction_idx]
            expected_return = (pred_price - current_price) / current_price

            trade_available = await self.trading_window_manager.check_trade_available(
                instrument_id=self.instrument_id,
                timestamp=current_candle.timestamp,
            )

            if not trade_available:
                continue

            if expected_return > trading_config.buy_threshold and current_shares == 0:
                max_affordable_share_lots = int(current_balance / (current_price * self.lot_size * (1 + self.commission)))
                if max_affordable_share_lots > 0:
                    cost = max_affordable_share_lots * current_price * self.lot_size * (1 + self.commission)
                    current_balance -= cost
                    current_shares += max_affordable_share_lots * self.lot_size
                    total_trades += 1

            elif expected_return < -trading_config.sell_threshold and current_shares > 0:
                revenue = current_shares * current_price * (1 - self.commission)
                current_balance += revenue
                current_shares = 0
                total_trades += 1

        final_portfolio_value = current_balance + (current_shares * self.candles[-1].close if current_shares > 0 else 0)

        return RunResult(
            total_trades=total_trades,
            profit=final_portfolio_value - self.initial_balance,
            started_at=started_at,
            finished_at=datetime.now()
        )

    async def perform_grid_search_backtesting(self) -> BatchRunResult:
        """Start the grid search backtesting"""
        if self.candles is None:
            await self._load_all_candles()

        if self.predictions is None:
            await self._set_all_predictions()

        for trading_params in self.trading_parameters:
            self.logger.debug(
                f"Testing parameters: "
                f"buy_threshold={trading_params.buy_threshold:.3f}, "
                f"sell_threshold={trading_params.sell_threshold:.3f}"
            )

            result = await self._simulate_trading_for_parameters(trading_params)
            self.results_map[trading_params] = result

            self.logger.debug(f"Result: {result.total_trades} trades, profit: {result.profit:.2f}")

        return BatchRunResult(results_map=self.results_map)

    @staticmethod
    def _timeframe_to_timedelta(timeframe: TimeFrameModel):
        match timeframe:
            case TimeFrameModel.Unknown:        raise ValueError(f"Unknown timeframe: {timeframe}")
            case TimeFrameModel.OneMinute:      return timedelta(minutes=1)
            case TimeFrameModel.FiveMinutes:    return timedelta(minutes=5)
            case TimeFrameModel.ThirtyMinutes:  return timedelta(minutes=30)
            case TimeFrameModel.OneHour:        return timedelta(hours=1)
            case TimeFrameModel.OneDay:         return timedelta(days=1)
        raise ValueError(f"Unknown timeframe: {timeframe}")

    @staticmethod
    def _candle_interval_to_timeframe(candle_interval: CandleInterval) -> TimeFrameModel:
        match candle_interval:
            case CandleInterval.ONE_MINUTE:     return TimeFrameModel.OneMinute
            case CandleInterval.FIVE_MINUTES:   return TimeFrameModel.FiveMinutes
            case CandleInterval.THIRTY_MINUTES: return TimeFrameModel.ThirtyMinutes
            case CandleInterval.ONE_HOUR:       return TimeFrameModel.OneHour
            case CandleInterval.ONE_DAY:        return TimeFrameModel.OneDay
        raise ValueError(f"Unknown candle_interval: {candle_interval}")
