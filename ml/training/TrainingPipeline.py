import json
import logging
import os
import sys
import torch
import asyncio

from dataclasses import asdict
from typing import Callable
from app.configuration.EnvLoader import load_env
from torch.utils.data import DataLoader
from pandas import DataFrame

from app.domain.models.invest.TimeFrameModel import TimeFrameModel
from app.domain.models.ml_model.CandleIntervalModel import CandleIntervalModel
from app.domain.models.ml_model.TrainingResultModel import TrainingResultModel
from app.domain.models.ml_model.configuration.post_train import PostTrainConfigModel
from app.domain.models.ml_model.configuration.post_train.LstmPostTrainConfigModel import LstmPostTrainConfigModel
from app.domain.models.ml_model.configuration.pre_train import ModelKindModel
from app.domain.models.ml_model.configuration.pre_train.LstmModelKindModel import LstmModelKindModel
from app.infrastructure.encoders.DateTimeEncoder import DateTimeEncoder
from dataAccess.models.model.ModelType import ModelType
from dataAccess.repositories.ModelRepository import ModelRepository
from dataAccess.PgConnectionProvider import PgConnectionProvider
from ml.SequenceDataset import SequenceDataset
from ml.TInvestDataProvider import TInvestDataProvider
from ml.dataAugmentation.Normalizer import Normalizer
from ml.validation.splits import chronological_window_slices
from ml.module import StockModel
from ml.module.StockPriceLstm import StockPriceLstm
from ml.oneMinute.LSTM.configuration.TrainingConfiguration import TrainingConfiguration

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)


class TrainingPipeline:
    def __init__(
            self,
            training_configuration: TrainingConfiguration,
            model_kind: ModelKindModel,
            training_func: Callable,
            invest_api_key: str,
            model_name: str
    ):
        self.model_name = model_name
        self.logger = logging.getLogger("[ONE_MINUTE_PIPELINE]")
        self.scaler = Normalizer()

        self.training_func = training_func
        self.model_cls = TrainingPipeline._get_model_class(model_kind)

        self.invest_api_key = invest_api_key
        self.pipeline = [
            self._log_configuration,
            self._fetch_training_data,
            self._preprocess_training_data,
            self._setup_dataset,
            self._setup_model,
            self._train_model,
            self._persist_model
        ]

        self.training_config = training_configuration
        self.pretrain_config = model_kind
        self.post_training_config: PostTrainConfigModel = TrainingPipeline._init_post_train_config(model_kind)

        load_env()
        pg_connection_provider = PgConnectionProvider(
            username=os.getenv('PYTHON_DB_USER'),
            password=os.getenv('PYTHON_DB_PASSWORD'),
            host=os.getenv('PYTHON_DB_HOST'),
            port=int(os.getenv('PYTHON_DB_PORT')),
            db=os.getenv('PYTHON_DB_NAME')
        )
        self.model_repository = ModelRepository(
            connection_provider=pg_connection_provider
        )

        self.train_loader: DataLoader | None = None
        self.test_loader: DataLoader | None = None
        self.training_df: DataFrame | None = None
        self.device: str | None = None
        self.model: torch.nn.Module | None = None
        self.created_model_id: int | None = None

    async def run_pipeline(self) -> TrainingResultModel:
        for pipeline_step in self.pipeline:
            try:
                self.logger.debug(f"Running {pipeline_step.__name__}")
                if asyncio.iscoroutinefunction(pipeline_step):
                    await pipeline_step()
                else:
                    pipeline_step: Callable[[], None] | None
                    pipeline_step()
            except Exception as e:
                self.logger.error(e)
                self.logger.error(f"Failed to run pipeline step {pipeline_step.__name__}!\n"
                                  f"Resetting pipeline state...")
                self.reset()
                raise

        if self.created_model_id is None:
            raise Exception("Expected created_model_id to not be None! Check training pipline implementation.")
        return TrainingResultModel(created_model_id = self.created_model_id)

    def reset(self):
        self.model = None
        self.training_df = None
        self.train_loader = None
        self.test_loader = None
        self.created_model_id = None

    def _log_configuration(self) -> None:
        logger = self.logger
        cuda_available = torch.cuda.is_available()
        logger.info(
            f"Pytorch configuration: \n"
            f"PyTorch version: {torch.__version__}\n"
            f"CUDA available: {torch.cuda.is_available()}\n"
        )
        if cuda_available:
            logger.info(
                f"CUDA device count: {torch.cuda.device_count()}\n"
                f"Current CUDA device: {torch.cuda.current_device()}\n"
                f"CUDA device name: {torch.cuda.get_device_name(0)}\n"
                f"_________________________________________________"
            )
        logger.info(
            f"Training configuration: \n"
            f"{self.training_config}"
            f"_________________________________________________"
        )
        logger.info(
            f"Model configuration: \n"
            f"{self.pretrain_config}"
            f"_________________________________________________"
        )

    async def _fetch_training_data(self) -> None:
        provider = TInvestDataProvider(api_key=self.invest_api_key)
        try:
            config = self.training_config
            self.training_df = await provider.load_candle_data_for_period(
                period_start_utc=config.train_period_start_utc,
                period_end_utc=config.train_period_end_utc,
                instrument_id=config.instrument_id,
                candle_interval=TrainingPipeline._candle_interval_to_timeframe(self.pretrain_config.candle_interval)
            )
        finally:
            await provider.close()

    def _preprocess_training_data(self) -> None:
        df = self.training_df.copy()

        df['prev_open'] = df['open'].shift(1)
        df['prev_close'] = df['close'].shift(1)
        df = df.dropna()

        features = df[['close']].values
        pretrain_config = self.pretrain_config

        match pretrain_config:
            case LstmModelKindModel():
                normalized_features = self.scaler.fit_transform(features)
                self.post_training_config.normalizer_maxs = list(self.scaler.maxs)
                self.post_training_config.normalizer_mins = list(self.scaler.mins)
                self.post_training_config.num_layers = pretrain_config.num_layers
                self.post_training_config.sequence_length = pretrain_config.sequence_length
                self.post_training_config.hidden_size = pretrain_config.hidden_size

                self.training_df = df.assign(
                    normalized_features=list(normalized_features)
                )
            case _:
                self.training_df = df[['close']] # Not sure that this works



    def _setup_dataset(self) -> None:
        if not hasattr(self.pretrain_config, "sequence_length"):
            raise NotImplementedError("Currently training pipeline requires sequence length to be set")

        seq_length = self.pretrain_config.sequence_length
        # Chronological split: random_split must never be used on time series —
        # overlapping windows would leak between train and test.
        slices = chronological_window_slices(len(self.training_df), seq_length)
        df = self.training_df

        train_dataset = SequenceDataset(df.iloc[slices.train[0]:slices.train[1]], seq_length=seq_length)
        val_dataset = SequenceDataset(df.iloc[slices.val[0]:slices.val[1]], seq_length=seq_length)
        test_dataset = SequenceDataset(df.iloc[slices.test[0]:slices.test[1]], seq_length=seq_length)

        self.train_loader = DataLoader(train_dataset, batch_size=self.training_config.batch_size, shuffle=True)
        # val is used for per-epoch evaluation / early stopping;
        # test stays untouched until the final evaluation.
        self.val_loader = DataLoader(val_dataset, batch_size=self.training_config.batch_size, shuffle=False)
        self.test_loader = DataLoader(test_dataset, batch_size=self.training_config.batch_size, shuffle=False)

    def _setup_model(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model_cls(self.pretrain_config).to(self.device)

    def _train_model(self) -> None:
        logger = logging.getLogger("[ONE_MINUTE_TRAIN]")
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.training_config.learning_rate)
        self.training_func(
            model=self.model,
            training_configuration=self.training_config,
            train_loader=self.train_loader,
            # per-epoch evaluation runs on val; test_loader is reserved for the
            # final evaluation and must not influence training decisions
            test_loader=self.val_loader,
            scaler=self.scaler,
            device=self.device,
            logger=logger,
            optimizer=optimizer,
        )

    async def _persist_model(self) -> None:
        config_dict = asdict(self.post_training_config)

        self.created_model_id = await self.model_repository.add_model(
            instrument_id=self.training_config.instrument_id,
            name=self.model_name,
            model_type=TrainingPipeline._get_db_model_type(self.pretrain_config),
            model=self.model,
            configuration=json.dumps(config_dict, indent=4, cls=DateTimeEncoder)
        )

    @staticmethod
    def _get_model_class(model_kind: ModelKindModel) -> type[StockModel]:
        match model_kind:
            case LstmModelKindModel(): return StockPriceLstm

        raise ValueError(f"{model_kind} is not supported")

    @staticmethod
    def _init_post_train_config(model_kind: ModelKindModel) -> PostTrainConfigModel:
        match model_kind:
            case LstmModelKindModel():
                return LstmPostTrainConfigModel(
                    hidden_size=model_kind.hidden_size,
                    num_layers=model_kind.num_layers,
                    sequence_length=model_kind.sequence_length,
                    normalizer_mins=[],
                    normalizer_maxs=[],
                    candle_interval=model_kind.candle_interval,
                )
        raise ValueError(f"{model_kind} is not supported")

    @staticmethod
    def _get_db_model_type(model_kind: ModelKindModel) -> ModelType:
        match model_kind:
            case LstmModelKindModel(): return ModelType.LSTM
        raise ValueError(f"{model_kind} is not supported")

    #TODO: duplicated mapping, extract common logic
    @staticmethod
    def _candle_interval_to_timeframe(candle_interval: CandleIntervalModel) -> TimeFrameModel:
        match candle_interval:
            case CandleIntervalModel.ONE_MINUTE: return TimeFrameModel.OneMinute
            case CandleIntervalModel.FIVE_MINUTES: return TimeFrameModel.FiveMinutes
            case CandleIntervalModel.THIRTY_MINUTES: return TimeFrameModel.ThirtyMinutes
            case CandleIntervalModel.ONE_HOUR: return TimeFrameModel.OneHour
            case CandleIntervalModel.ONE_DAY: return TimeFrameModel.OneDay
        raise ValueError(f"Unknown candle interval: {candle_interval}")