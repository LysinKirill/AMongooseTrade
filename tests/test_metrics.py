"""Unit tests for evaluation metrics (doc 05)."""

import math

import numpy as np
import pytest

from ml.validation.metrics import (
    brier,
    hit_rate,
    ic,
    logloss,
    max_drawdown,
    rank_ic,
    sharpe,
    turnover,
)


@pytest.mark.unit
class TestInformationCoefficient:
    def test_perfect_linear_correlation(self):
        x = np.arange(100, dtype=float)
        assert np.isclose(ic(x, 3.0 * x + 7.0), 1.0)
        assert np.isclose(ic(x, -x), -1.0)

    def test_rank_ic_survives_monotonic_transform(self):
        # actual is a nonlinear but monotone transform of pred: rank_ic = 1
        # while plain ic is pulled away from 1 by the curvature
        rng = np.random.default_rng(1)
        pred = rng.normal(size=500)
        actual = np.exp(pred)  # strictly monotone
        assert np.isclose(rank_ic(pred, actual), 1.0)
        assert ic(pred, actual) < 0.9

    def test_rank_ic_sign_flip(self):
        rng = np.random.default_rng(2)
        pred = rng.normal(size=300)
        assert np.isclose(rank_ic(pred, -pred), -1.0)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match='mismatch'):
            ic(np.arange(5), np.arange(6))

    def test_too_short_raises(self):
        with pytest.raises(ValueError):
            ic([1.0], [2.0])


@pytest.mark.unit
class TestHitRate:
    def test_barrier_precision(self):
        # predicted 'upper' on rows 0,1,3; actual 'upper' only on rows 0,3
        pred = np.array(['upper', 'upper', 'time', 'upper'])
        actual = np.array(['upper', 'time', 'upper', 'upper'])
        assert np.isclose(hit_rate(pred, actual), 2 / 3)

    def test_other_positive_class(self):
        pred = np.array(['lower', 'lower', 'time'])
        actual = np.array(['lower', 'time', 'lower'])
        assert np.isclose(hit_rate(pred, actual, positive='lower'), 0.5)

    def test_no_positive_predictions_is_nan(self):
        # "model never trades" must be visible, not scored as a success
        pred = np.array(['time', 'time'])
        actual = np.array(['upper', 'time'])
        assert math.isnan(hit_rate(pred, actual))


@pytest.mark.unit
class TestProbabilisticScores:
    def test_brier_perfect_and_uniform(self):
        assert np.isclose(brier([1.0, 0.0], [1, 0]), 0.0)
        assert np.isclose(brier([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]), 0.25)

    def test_brier_known_value(self):
        assert np.isclose(brier([0.8], [0]), 0.64)

    def test_logloss_perfect_and_uniform(self):
        assert np.isclose(logloss([1.0, 0.0], [1, 0]), 0.0, atol=1e-6)
        assert np.isclose(logloss([0.5, 0.5], [1, 0]), math.log(2))

    def test_out_of_range_inputs_raise(self):
        with pytest.raises(ValueError, match=r'[0, 1]'):
            brier([1.5], [1])
        with pytest.raises(ValueError, match='0/1'):
            brier([0.5], [2])
        with pytest.raises(ValueError, match=r'[0, 1]'):
            logloss([-0.1], [0])

    def test_logloss_never_diverges_on_confident_wrong(self):
        # p=1 with y=0 would be -inf without the epsilon clip
        assert math.isfinite(logloss([1.0], [0]))


@pytest.mark.unit
class TestSharpe:
    def test_known_value(self):
        # mean 0.001, std 0.01, annualized over 252 days
        returns = np.full(1000, 0.001)
        # std of a constant series is 0 -> use a series with known std
        rng = np.random.default_rng(3)
        returns = rng.normal(loc=0.001, scale=0.01, size=100000)
        expected = returns.mean() / returns.std(ddof=0) * math.sqrt(252)
        assert np.isclose(sharpe(returns, 252), expected)

    def test_annualization_by_actual_periods(self):
        # same returns, more periods per year -> proportionally larger |sharpe|
        rng = np.random.default_rng(4)
        returns = rng.normal(loc=0.0005, scale=0.005, size=5000)
        hourly = sharpe(returns, 252 * 10.5)
        daily = sharpe(returns, 252)
        assert np.isclose(hourly / daily, math.sqrt(252 * 10.5 / 252))

    def test_zero_variance_series(self):
        assert sharpe(np.zeros(10), 252) == 0.0
        assert sharpe(np.full(10, 0.001), 252) == float('inf')
        assert sharpe(np.full(10, -0.001), 252) == float('-inf')

    def test_negative_mean_negative_sharpe(self):
        rng = np.random.default_rng(5)
        returns = rng.normal(loc=-0.001, scale=0.01, size=10000)
        assert sharpe(returns, 252) < 0


@pytest.mark.unit
class TestDrawdownAndTurnover:
    def test_max_drawdown_known_series(self):
        # equity: 1.1 -> 0.55 -> 0.66; peak 1.1, trough 0.55 -> 50%
        returns = np.array([0.1, -0.5, 0.2])
        assert np.isclose(max_drawdown(returns), 0.5)

    def test_max_drawdown_monotonic_growth_is_zero(self):
        assert max_drawdown(np.array([0.01, 0.02, 0.03])) == 0.0

    def test_max_drawdown_ignores_later_peak_recovery(self):
        # deepest trough is after the FIRST peak: 1.2 -> 0.6 = 50%
        returns = np.array([0.2, -0.5, 1.0])
        assert np.isclose(max_drawdown(returns), 0.5)

    def test_turnover_known_values(self):
        # diffs: +1, 0, -2 -> mean abs 1.0; holding forever -> 0
        assert np.isclose(turnover([0.0, 1.0, 1.0, -1.0]), 1.0)
        assert turnover([0.5, 0.5, 0.5]) == 0.0
        assert turnover([0.7]) == 0.0

    def test_empty_inputs_raise(self):
        with pytest.raises(ValueError):
            max_drawdown([])
        with pytest.raises(ValueError):
            turnover([])
        with pytest.raises(ValueError):
            sharpe([0.01], 252)
