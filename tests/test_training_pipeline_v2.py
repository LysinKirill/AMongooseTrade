"""Unit tests for pipeline v2 core (features -> labels -> walk-forward ->
CatBoost -> calibration) and the isotonic calibrator.

The DB-facing integration test is at the bottom, marked 'integration'.
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from app.domain.models.ml_model.CandleIntervalModel import CandleIntervalModel
from app.domain.models.ml_model.configuration.pre_train.GbdtModelKindModel import GbdtModelKindModel
from ml.labels import LABEL_UPPER
from ml.module.GbdtStockModel import CLASS_LABELS
from ml.training.TrainingPipelineV2 import (
    UPPER_COLUMN,
    TrainingPipelineV2,
    V2TrainingConfig,
)
from ml.validation.calibration import IsotonicCalibration
from tests.fixtures.candle_factory import make_candles


def default_model_kind() -> GbdtModelKindModel:
    return GbdtModelKindModel(
        candle_interval=CandleIntervalModel.ONE_HOUR,
        depth=4, learning_rate=0.05, iterations=100,
    )


def default_config(candles: pd.DataFrame, instrument: str = 'TEST') -> V2TrainingConfig:
    return V2TrainingConfig(
        instrument_id=instrument,
        model_name='pipe-v2-test',
        train_period_start_utc=candles['timestamp'].iloc[0],
        train_period_end_utc=candles['timestamp'].iloc[-1],
        horizon_hours=24,
        train_window_days=60, val_window_days=15,
        test_window_days=15, step_days=15,
    )


@pytest.mark.unit
class TestIsotonicCalibration:
    def test_fit_produces_monotone_mapping(self):
        rng = np.random.default_rng(0)
        p_raw = rng.uniform(0.2, 0.8, 500)
        # outcome more likely when p_raw is high (with noise)
        y = (rng.uniform(size=500) < p_raw).astype(int)
        cal = IsotonicCalibration.fit(p_raw, y)
        assert (np.diff(cal.x) > 0).all()
        assert ((cal.y >= 0) & (cal.y <= 1)).all()

    def test_transform_is_monotone_and_bounded(self):
        cal = IsotonicCalibration.fit([0.1, 0.5, 0.9], [0.05, 0.4, 0.95])
        p = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
        out = cal.transform(p)
        assert (np.diff(out) >= 0).all()
        assert ((out >= 0) & (out <= 1)).all()
        # out-of-bounds inputs are clipped to the fitted range
        assert out[0] == cal.y[0]
        assert out[-1] == cal.y[-1]

    def test_to_arrays_round_trip(self):
        cal = IsotonicCalibration.fit([0.2, 0.6, 0.8], [0.1, 0.5, 0.9])
        x, y = cal.to_arrays()
        restored = IsotonicCalibration(x, y)
        assert np.allclose(cal.transform([0.5]), restored.transform([0.5]))

    def test_mismatched_inputs_raise(self):
        with pytest.raises(ValueError):
            IsotonicCalibration.fit([0.5, 0.6], [1])


@pytest.mark.unit
class TestTrainingPipelineV2Core:
    def test_train_returns_model_calibration_and_metrics(self):
        candles = make_candles(n=3500, drift=0.0005, vol=0.004, seed=7)
        pipeline = TrainingPipelineV2(default_config(candles), default_model_kind(),
                                      connection_provider=object())
        model, calibration, window_metrics = pipeline.train(candles)

        assert len(window_metrics) >= 2
        for m in window_metrics:
            assert m.n_train > 0 and m.n_val > 0 and m.n_test > 0
            assert 0.0 <= m.hit_rate <= 1.0
            assert 0.0 <= m.brier <= 1.0
            # test segments advance by step between windows
        step = (window_metrics[1].test_start - window_metrics[0].test_start)
        assert step == timedelta(days=15)

        # calibration maps into [0, 1] with a non-trivial set of thresholds
        assert len(calibration.x) > 1
        probe = calibration.transform(np.linspace(0, 1, 11))
        assert ((probe >= 0) & (probe <= 1)).all()

    def test_model_predicts_via_full_class_grid(self):
        candles = make_candles(n=3500, drift=0.0005, vol=0.004, seed=7)
        pipeline = TrainingPipelineV2(default_config(candles), default_model_kind(),
                                      connection_provider=object())
        model, _, _ = pipeline.train(candles)

        from ml.features import FEATURE_LIST, build_features
        feats = build_features(candles.iloc[-200:]).dropna()
        proba = model.predict_proba(feats[FEATURE_LIST])
        assert proba.shape == (len(feats), 3)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_too_few_candles_raise(self):
        candles = make_candles(n=400, seed=7)  # warm-up eats most of it
        pipeline = TrainingPipelineV2(default_config(candles), default_model_kind(),
                                      connection_provider=object())
        with pytest.raises(ValueError, match='walk-forward'):
            pipeline.train(candles)


# --- integration (needs the docker DB): docker-compose up -d db, then
#     pytest -m integration tests/test_training_pipeline_v2.py --confcutdir=tests

def _test_db_connection_provider():
    import os
    from dataAccess.PgConnectionProvider import PgConnectionProvider
    return PgConnectionProvider(
        username=os.environ.get('PYTHON_DB_USER', 'postgres'),
        password=os.environ.get('PYTHON_DB_PASSWORD', 'postgres'),
        host=os.environ.get('PYTHON_DB_HOST', 'localhost'),
        port=int(os.environ.get('PYTHON_DB_PORT', '5433')),
        db=os.environ.get('PYTHON_DB_NAME', 'python-db'),
    )


@pytest.mark.integration
class TestTrainingPipelineV2Db:
    async def test_synthetic_candles_end_to_end(self):
        from dataclasses import asdict
        from datetime import datetime

        from dataAccess.models.model.CandleInterval import CandleInterval
        from dataAccess.models.model.ModelType import ModelType
        from ml.features import FEATURE_LIST, FEATURE_LIST_VERSION

        provider = _test_db_connection_provider()
        try:
            async with provider.get_connection() as commands:
                await commands.query_async('SELECT 1')
        except Exception as e:
            pytest.skip(f'docker DB not available (docker-compose up -d db): {e}')

        candles = make_candles(
            n=4000, drift=0.0005, vol=0.004, seed=7,
            start=datetime(2024, 1, 2),
        )
        rows = []
        for _, c in candles.iterrows():
            rows.append({
                'timestamp': c['timestamp'].tz_localize(None).isoformat(),
                'open': c['open'], 'high': c['high'],
                'low': c['low'], 'close': c['close'], 'volume': c['volume'],
            })

        instrument = 'IT-V2FIXTURE'
        async with provider.get_connection() as commands:
            await commands.execute_async(
                "DELETE FROM candles WHERE instrument_id = ?id?",
                param={'id': instrument},
            )
            await commands.execute_async(
                """
                INSERT INTO candles (instrument_id, timeframe, timestamp,
                                     open, high, low, close, volume)
                SELECT ?id?, '1h',
                       unnest(?timestamps?::timestamptz[]),
                       unnest(?opens?::numeric[]),
                       unnest(?highs?::numeric[]),
                       unnest(?lows?::numeric[]),
                       unnest(?closes?::numeric[]),
                       unnest(?volumes?::bigint[])
                """,
                param={
                    'id': instrument,
                    'timestamps': [r['timestamp'] for r in rows],
                    'opens': [r['open'] for r in rows],
                    'highs': [r['high'] for r in rows],
                    'lows': [r['low'] for r in rows],
                    'closes': [r['close'] for r in rows],
                    'volumes': [r['volume'] for r in rows],
                },
            )

        cfg = default_config(candles, instrument=instrument)
        pipeline = TrainingPipelineV2(cfg, default_model_kind(), connection_provider=provider)
        result = await pipeline.run_pipeline()
        assert result.created_model_id is not None

        from dataAccess.repositories.ModelRepository import ModelRepository
        repo = ModelRepository(provider)
        loaded = await repo.get_model(result.created_model_id)
        assert loaded.model_type == ModelType.GBDT
        assert loaded.config.feature_list_version == FEATURE_LIST_VERSION
        assert loaded.config.feature_names == list(FEATURE_LIST)
        assert loaded.config.class_labels == list(CLASS_LABELS)
        assert loaded.config.window_metrics and len(loaded.config.window_metrics) >= 2
        assert loaded.config.calibration_x

        # the model read back from the DB produces valid predictions
        from ml.features import build_features
        feats = build_features(candles.iloc[-300:]).dropna()
        proba = loaded.model.predict_proba(feats[FEATURE_LIST])
        assert proba.shape == (len(feats), 3)
        assert np.allclose(proba.sum(axis=1), 1.0)

        # cleanup
        async with provider.get_connection() as commands:
            await commands.execute_async("DELETE FROM candles WHERE instrument_id = ?id?",
                                         param={'id': instrument})
            await commands.execute_async("DELETE FROM models WHERE id = ?id?",
                                         param={'id': result.created_model_id})
