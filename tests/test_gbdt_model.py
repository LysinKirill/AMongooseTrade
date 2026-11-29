"""Unit tests for the CatBoost GBDT wrapper (fit / predict_proba / save-load).

Integration test for DB persistence lives at the bottom, marked 'integration'
(run manually with the docker DB up: docker-compose up -d db, then
pytest -m integration tests/test_gbdt_model.py --confcutdir=tests).
"""

import json
import os
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from app.domain.models.ml_model.CandleIntervalModel import CandleIntervalModel
from app.domain.models.ml_model.configuration.pre_train.GbdtModelKindModel import GbdtModelKindModel
from ml.labels import LABEL_LOWER, LABEL_TIME, LABEL_UPPER
from ml.module.GbdtStockModel import CLASS_LABELS, GbdtStockModel


def default_config() -> GbdtModelKindModel:
    return GbdtModelKindModel(
        candle_interval=CandleIntervalModel.ONE_HOUR,
        depth=3, learning_rate=0.1, iterations=30,
    )


def synthetic_training_table(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Two well-separated blobs -> three learnable classes via thresholds."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    features = pd.DataFrame({'f1': x1, 'f2': x2})
    labels = np.where(x1 > 1.0, LABEL_UPPER,
                      np.where(x1 < -1.0, LABEL_LOWER, LABEL_TIME))
    return features, labels


@pytest.mark.unit
class TestGbdtStockModel:
    def test_fit_predict_proba_contract(self):
        features, labels = synthetic_training_table()
        model = GbdtStockModel(default_config())
        model.fit(features, labels)

        proba = model.predict_proba(features)
        assert proba.shape == (len(features), 3)
        # rows are probability distributions
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert (proba >= 0).all()

    def test_separable_classes_are_ranked_correctly(self):
        features, labels = synthetic_training_table()
        model = GbdtStockModel(default_config())
        model.fit(features, labels)

        proba = model.predict_proba(features)
        upper_col = CLASS_LABELS.index(LABEL_UPPER)
        lower_col = CLASS_LABELS.index(LABEL_LOWER)
        # blob above +1 must be more 'upper' than 'lower', and vice versa
        assert (proba[labels == LABEL_UPPER, upper_col]
                > proba[labels == LABEL_UPPER, lower_col]).all()
        assert (proba[labels == LABEL_LOWER, lower_col]
                > proba[labels == LABEL_LOWER, upper_col]).all()

    def test_timestamp_column_is_ignored(self):
        features, labels = synthetic_training_table()
        with_ts = features.copy()
        with_ts['timestamp'] = pd.date_range('2024-01-01', periods=len(features), freq='h')
        model = GbdtStockModel(default_config())
        model.fit(with_ts, labels)
        assert model.predict_proba(with_ts).shape == (len(features), 3)

    def test_unknown_label_raises(self):
        features, _ = synthetic_training_table(50)
        model = GbdtStockModel(default_config())
        with pytest.raises(ValueError, match='unknown labels'):
            model.fit(features, np.array(['upper'] * 25 + ['sideways'] * 25))

    def test_save_load_round_trip(self):
        features, labels = synthetic_training_table()
        model = GbdtStockModel(default_config())
        model.fit(features, labels)

        restored = GbdtStockModel.load(model.save())
        assert CLASS_LABELS == (LABEL_LOWER, LABEL_TIME, LABEL_UPPER)
        assert np.allclose(model.predict_proba(features), restored.predict_proba(features))

    def test_integer_labels_map_through_class_order(self):
        features, labels = synthetic_training_table()
        int_labels = np.array([CLASS_LABELS.index(v) for v in labels])
        model = GbdtStockModel(default_config())
        model.fit(features, int_labels)
        restored = GbdtStockModel.load(model.save())
        assert np.allclose(model.predict_proba(features), restored.predict_proba(features))


# --- integration (needs the docker DB): docker-compose up -d db, then
#     pytest -m integration tests/test_gbdt_model.py --confcutdir=tests

def _test_db_connection_provider():
    from dataAccess.PgConnectionProvider import PgConnectionProvider
    return PgConnectionProvider(
        username=os.environ.get('PYTHON_DB_USER', 'postgres'),
        password=os.environ.get('PYTHON_DB_PASSWORD', 'postgres'),
        host=os.environ.get('PYTHON_DB_HOST', 'localhost'),
        port=int(os.environ.get('PYTHON_DB_PORT', '5433')),
        db=os.environ.get('PYTHON_DB_NAME', 'python-db'),
    )


@pytest.mark.integration
class TestGbdtModelDbRoundTrip:
    async def test_gbdt_model_survives_db_write_and_read(self):
        from dataAccess.models.model.CandleInterval import CandleInterval
        from dataAccess.models.model.ModelType import ModelType
        from dataAccess.models.model.config.post_train.GbdtPostTrainConfigRecord import GbdtPostTrainConfigRecord
        from dataAccess.repositories.ModelRepository import ModelRepository
        from ml.features import FEATURE_LIST, FEATURE_LIST_VERSION

        repository = _test_db_connection_provider()
        try:
            async with repository.get_connection() as commands:
                await commands.query_async('SELECT 1')
        except Exception as e:
            pytest.skip(f'docker DB not available (docker-compose up -d db): {e}')
        repo = ModelRepository(repository)

        features, labels = synthetic_training_table()
        model = GbdtStockModel(default_config())
        model.fit(features, labels)

        config = GbdtPostTrainConfigRecord(
            candle_interval=CandleInterval.ONE_HOUR,
            feature_list_version=FEATURE_LIST_VERSION,
            feature_names=list(FEATURE_LIST),
            class_labels=list(CLASS_LABELS),
        )
        model_id = await repo.add_model(
            instrument_id='TEST', name='gbdt-it', model_type=ModelType.GBDT,
            model=model, configuration=json.dumps(asdict(config)),
        )

        loaded = await repo.get_model(model_id)
        assert loaded is not None
        assert loaded.model_type == ModelType.GBDT
        assert loaded.config.feature_list_version == FEATURE_LIST_VERSION
        assert loaded.config.feature_names == list(FEATURE_LIST)
        assert loaded.config.class_labels == list(CLASS_LABELS)
        assert np.allclose(
            model.predict_proba(features),
            loaded.model.predict_proba(features),
        )

        # cleanup the test row
        async with repository.get_connection() as commands:
            await commands.execute_async('DELETE FROM models WHERE id = ?id?',
                                         param={'id': model_id})
