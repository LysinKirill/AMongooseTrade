"""Smoke tests: core modules import cleanly.

Note: app.server is intentionally NOT imported here — its module level calls
load_dotenv() and evaluates DI providers from environment variables, which
makes it an integration-level concern rather than a unit-level one.
"""


def test_ml_core_imports():
    from ml.SequenceDataset import SequenceDataset
    from ml.dataAugmentation.Normalizer import Normalizer
    from ml.module.StockPriceLstm import StockPriceLstm

    assert Normalizer is not None
    assert StockPriceLstm is not None
    assert SequenceDataset is not None


def test_ml_training_pipeline_imports():
    from ml.training.TrainingPipeline import TrainingPipeline

    assert TrainingPipeline is not None


def test_domain_models_import():
    from app.domain.models.invest.TimeFrameModel import TimeFrameModel

    assert list(TimeFrameModel) is not None
