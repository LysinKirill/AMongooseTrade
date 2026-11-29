"""Training pipeline v2: DB candles -> features -> triple-barrier labels ->
walk-forward -> CatBoost -> isotonic calibration -> persist (doc 03/05/06).

Differs from the legacy TrainingPipeline in everything that matters:
- candles come from the DB (never the API), so training is reproducible;
- the target is the triple-barrier class, not a normalized future price;
- evaluation is walk-forward: per-window metrics (median and spread), never
  a single fixed test period;
- probabilities are calibrated on val only; test is touched exactly once.

The heavy core (train()) is synchronous and DB-free: it consumes a candles
DataFrame, so unit tests run it on synthetic candles from fixtures.
"""

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app.domain.models.ml_model.CandleIntervalModel import CandleIntervalModel
from app.domain.models.ml_model.TrainingResultModel import TrainingResultModel
from app.domain.models.ml_model.configuration.pre_train.GbdtModelKindModel import GbdtModelKindModel
from dataAccess.models.model.CandleInterval import CandleInterval
from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.model.config.post_train.GbdtPostTrainConfigRecord import GbdtPostTrainConfigRecord
from dataAccess.repositories.CandleRepository import CandleRepository
from dataAccess.repositories.ModelRepository import ModelRepository
from ml.features import FEATURE_LIST, FEATURE_LIST_VERSION, build_features
from ml.labels import LABEL_UPPER, label_triple_barrier
from ml.module.GbdtStockModel import CLASS_LABELS, GbdtStockModel
from ml.validation.calibration import IsotonicCalibration
from ml.validation.metrics import brier, hit_rate, ic, logloss, rank_ic
from ml.validation.splits import Split, walk_forward_windows

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)

UPPER_COLUMN = CLASS_LABELS.index(LABEL_UPPER)


@dataclass(frozen=True)
class V2TrainingConfig:
    instrument_id: str
    model_name: str
    train_period_start_utc: datetime
    train_period_end_utc: datetime
    # label geometry: barrier >= 2 * round-trip cost makes 'upper' a movement
    # that pays for itself (ml/docs/01)
    horizon_hours: int = 24
    commission_pct: float = 0.005
    barrier_pct: float | None = None  # None -> 2 * commission_pct
    # walk-forward geometry (doc 05); defaults ~6 months train / 1 month steps
    train_window_days: int = 180
    val_window_days: int = 30
    test_window_days: int = 30
    step_days: int = 30
    warmup: int = 72  # rows dropped for unfilled rolling windows


@dataclass(frozen=True)
class WindowMetrics:
    test_start: datetime
    test_end: datetime
    n_train: int
    n_val: int
    n_test: int
    hit_rate: float | None
    brier: float | None
    logloss: float | None
    ic: float | None
    rank_ic: float | None


class TrainingPipelineV2:
    def __init__(
            self,
            config: V2TrainingConfig,
            model_kind: GbdtModelKindModel,
            connection_provider=None,
    ):
        if connection_provider is None:
            from app.configuration.EnvLoader import load_env
            from dataAccess.PgConnectionProvider import PgConnectionProvider
            load_env()
            connection_provider = PgConnectionProvider(
                username=os.getenv('PYTHON_DB_USER'),
                password=os.getenv('PYTHON_DB_PASSWORD'),
                host=os.getenv('PYTHON_DB_HOST'),
                port=int(os.getenv('PYTHON_DB_PORT')),
                db=os.getenv('PYTHON_DB_NAME'),
            )
        self.config = config
        self.model_kind = model_kind
        self.candle_repository = CandleRepository(connection_provider)
        self.model_repository = ModelRepository(connection_provider)
        self.logger = logging.getLogger('[TRAINING_PIPELINE_V2]')

    async def run_pipeline(self) -> TrainingResultModel:
        candles = await self._fetch_candles()
        model, calibration, window_metrics = self.train(candles)
        created_model_id = await self._persist(model, calibration, window_metrics)
        return TrainingResultModel(created_model_id=created_model_id)

    async def _fetch_candles(self) -> pd.DataFrame:
        from dataAccess.models.candles.TimeFrame import TimeFrame
        timeframe = TimeFrame(self.model_kind.candle_interval.value)
        candles = await self.candle_repository.get_candles(
            instrument_id=self.config.instrument_id,
            timeframe=timeframe,
            from_=self.config.train_period_start_utc,
            to=self.config.train_period_end_utc,
        )
        # timestamptz comes back tz-aware; ML code works with naive UTC
        candles = [
            replace(c, timestamp=c.timestamp.astimezone(timezone.utc).replace(tzinfo=None)
                    if c.timestamp.tzinfo is not None else c.timestamp)
            for c in candles
        ]
        df = pd.DataFrame([asdict(c) for c in candles])
        if df.empty:
            raise ValueError(
                f"no candles in DB for {self.config.instrument_id} "
                f"{self.config.train_period_start_utc}..{self.config.train_period_end_utc}")
        return df

    def train(self, candles: pd.DataFrame) -> tuple[GbdtStockModel, IsotonicCalibration, list[WindowMetrics]]:
        """DB-free core: synthetic candle frames from fixtures go straight in.
        Returns the final model (last window's train fit), its val-fitted
        calibration and per-window test metrics."""
        cfg = self.config
        features = build_features(candles)
        labels = label_triple_barrier(
            candles,
            horizon_hours=cfg.horizon_hours,
            barrier_pct=cfg.barrier_pct,
            commission_pct=cfg.commission_pct,
        )
        df = features.merge(labels, on='timestamp', how='inner')
        df = df.dropna().reset_index(drop=True)
        if df.empty:
            raise ValueError("no labeled rows after warm-up - not enough candles")

        forward_returns = self._forward_returns(candles, cfg.horizon_hours)
        windows = walk_forward_windows(
            df,
            train_window_days=cfg.train_window_days,
            val_window_days=cfg.val_window_days,
            test_window_days=cfg.test_window_days,
            step_days=cfg.step_days,
            label_horizon_hours=cfg.horizon_hours,
        )
        if not windows:
            raise ValueError(
                f"not enough labeled history for walk-forward windows "
                f"{cfg.train_window_days}/{cfg.val_window_days}/{cfg.test_window_days} days")

        window_metrics: list[WindowMetrics] = []
        final_model = None
        final_calibration = None
        for i, w in enumerate(windows):
            metrics, model, calibration = self._train_window(df, forward_returns, w)
            window_metrics.append(metrics)
            final_model, final_calibration = model, calibration
            self.logger.info(f"window {i + 1}/{len(windows)}: {metrics}")

        return final_model, final_calibration, window_metrics

    def _train_window(
            self,
            df: pd.DataFrame,
            forward_returns: dict[datetime, float],
            w: Split,
    ) -> tuple[WindowMetrics, GbdtStockModel, IsotonicCalibration]:
        cfg = self.config
        train, val, test = df.iloc[w.train], df.iloc[w.val], df.iloc[w.test]

        model = GbdtStockModel(self.model_kind)
        model.fit(train[FEATURE_LIST], train['label'])

        # calibration fits on val only, over the probability trading consumes
        val_proba = model.predict_proba(val[FEATURE_LIST])[:, UPPER_COLUMN]
        calibration = IsotonicCalibration.fit(
            val_proba, (val['label'] == LABEL_UPPER).astype(int))

        test_proba = model.predict_proba(test[FEATURE_LIST])[:, UPPER_COLUMN]
        test_p = calibration.transform(test_proba)
        test_y = (test['label'] == LABEL_UPPER).astype(int).to_numpy()

        preds = model.predict_proba(test[FEATURE_LIST]).argmax(axis=1)
        pred_labels = np.array([CLASS_LABELS[i] for i in preds])
        fwd = test['timestamp'].map(forward_returns)

        metrics = WindowMetrics(
            test_start=test['timestamp'].iloc[0],
            test_end=test['timestamp'].iloc[-1],
            n_train=len(train), n_val=len(val), n_test=len(test),
            hit_rate=_safe(hit_rate, pred_labels, test['label'].to_numpy()),
            brier=_safe(brier, test_p, test_y),
            logloss=_safe(logloss, test_p, test_y),
            ic=_safe(ic, test_p, fwd.to_numpy()),
            rank_ic=_safe(rank_ic, test_p, fwd.to_numpy()),
        )
        return metrics, model, calibration

    @staticmethod
    def _forward_returns(candles: pd.DataFrame, horizon_hours: int) -> dict[datetime, float]:
        """close(t + horizon) / close(t) - 1, for IC-style diagnostics."""
        close = candles.sort_values('timestamp')['close'].reset_index(drop=True)
        ts = candles.sort_values('timestamp')['timestamp'].reset_index(drop=True)
        fwd = close.shift(-horizon_hours) / close - 1
        return dict(zip(ts, fwd))

    async def _persist(
            self,
            model: GbdtStockModel,
            calibration: IsotonicCalibration,
            window_metrics: list[WindowMetrics],
    ) -> int:
        cfg = self.config
        cal_x, cal_y = calibration.to_arrays()
        post_train_config = GbdtPostTrainConfigRecord(
            candle_interval=CandleInterval(self.model_kind.candle_interval.value),
            feature_list_version=FEATURE_LIST_VERSION,
            feature_names=list(FEATURE_LIST),
            class_labels=list(CLASS_LABELS),
            calibration_x=cal_x,
            calibration_y=cal_y,
            window_metrics=[asdict(m) for m in window_metrics],
        )
        model_id = await self.model_repository.add_model(
            instrument_id=cfg.instrument_id,
            name=cfg.model_name,
            model_type=ModelType.GBDT,
            model=model,
            configuration=json.dumps(asdict(post_train_config), indent=4, default=str),
        )
        self.logger.info(f"persisted model id={model_id}")
        return model_id


def _safe(fn, *args):
    """None instead of NaN/error: metrics on tiny or degenerate windows
    must not kill the whole pipeline report."""
    try:
        value = fn(*args)
        if isinstance(value, float) and np.isnan(value):
            return None
        return value
    except ValueError:
        return None
