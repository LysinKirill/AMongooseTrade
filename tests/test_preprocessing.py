import numpy as np
import pytest

from ml.dataAugmentation.Normalizer import Normalizer as LegacyNormalizer
from ml.preprocessing import Normalizer, PriceSequenceEncoder


@pytest.fixture
def fitted_normalizer():
    n = Normalizer()
    n.fit_transform(np.array([[100.0], [150.0], [200.0]]))
    return n


@pytest.mark.unit
class TestNormalizer:
    def test_fit_transform_maps_to_unit_range(self, fitted_normalizer):
        normalized = fitted_normalizer.transform(np.array([[100.0], [200.0]]))
        assert np.allclose(normalized, [[-1.0], [1.0]])

    def test_inverse_round_trip(self, fitted_normalizer):
        x = np.array([[112.5], [187.5]])
        assert np.allclose(fitted_normalizer.inverse_transform(fitted_normalizer.transform(x)), x)

    def test_transform_before_fit_raises(self):
        with pytest.raises(ValueError):
            Normalizer().transform(np.array([[1.0]]))

    def test_inverse_before_fit_raises(self):
        with pytest.raises(ValueError):
            Normalizer().inverse_transform(np.array([[0.0]]))

    def test_accepts_lists_from_model_config(self):
        # ModelExecutionService restores mins/maxs from JSON config lists.
        n = Normalizer(mins=[90.0], maxs=[210.0])
        assert np.allclose(n.transform(np.array([[90.0]])), [[-1.0]])
        assert np.allclose(n.transform(np.array([[210.0]])), [[1.0]])

    def test_legacy_import_path_still_works(self):
        assert LegacyNormalizer is Normalizer


@pytest.mark.unit
class TestPriceSequenceEncoder:
    def test_encode_shape(self, fitted_normalizer):
        encoder = PriceSequenceEncoder(fitted_normalizer)
        out = encoder.encode([100.0, 150.0, 200.0])
        assert out.shape == (1, 3, 1)

    def test_encode_known_values(self):
        n = Normalizer(mins=[100.0], maxs=[200.0])
        encoder = PriceSequenceEncoder(n)
        out = encoder.encode([100.0, 200.0])
        assert np.allclose(out, [[[-1.0], [1.0]]])

    def test_decode_known_values(self):
        n = Normalizer(mins=[100.0], maxs=[200.0])
        encoder = PriceSequenceEncoder(n)
        assert encoder.decode(-1.0) == pytest.approx(100.0)
        assert encoder.decode(1.0) == pytest.approx(200.0)
        assert encoder.decode(0.0) == pytest.approx(150.0)

    def test_encode_decode_round_trip(self, fitted_normalizer):
        encoder = PriceSequenceEncoder(fitted_normalizer)
        closes = [120.0, 135.0, 190.0]
        for close in closes:
            # encode() returns (1, L, 1); decode of the raw value at each
            # position must return the original price.
            seq = encoder.encode(closes)[0]
            raw = float(seq[closes.index(close)][0])
            assert encoder.decode(raw) == pytest.approx(close)
