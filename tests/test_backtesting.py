import numpy as np
import pandas as pd
import pytest

from src.backtesting import (
    kupiec_pof_test,
    christoffersen_independence_test,
    christoffersen_cc_test,
    walk_forward_backtest,
)
from src.data import compute_log_returns


def test_kupiec_exact_target_rate():
    # 50 violations out of 1000 at 95% VaR -> exact 5% rate -> LR = 0, p = 1
    lr, p_val = kupiec_pof_test(violations=50, observations=1000, alpha=0.95)
    assert lr == pytest.approx(0.0, abs=1e-12)
    assert p_val == pytest.approx(1.0, abs=1e-12)


def test_kupiec_zero_violations_no_crash():
    # Edge case: p_hat == 0 must not raise log(0) warning/error
    lr, p_val = kupiec_pof_test(violations=0, observations=250, alpha=0.95)
    assert np.isfinite(lr) and lr > 0
    assert 0.0 <= p_val <= 1.0


def test_christoffersen_detects_clustering():
    # 10 consecutive violations in the middle of 110 days -> strong clustering
    violations = np.array([0] * 50 + [1] * 10 + [0] * 50, dtype=int)
    lr, p_val, pi0, pi1 = christoffersen_independence_test(violations)
    assert pi1 > pi0
    assert p_val < 0.01


def test_christoffersen_zero_violations_returns_nan():
    violations = np.zeros(100, dtype=int)
    lr, p_val, pi0, pi1 = christoffersen_independence_test(violations)
    assert np.isnan(lr) and np.isnan(p_val)


def test_christoffersen_cc_adds_stats():
    cc_lr, cc_p = christoffersen_cc_test(kupiec_lr=2.5, ind_lr=1.5)
    assert cc_lr == pytest.approx(4.0)
    assert 0.0 < cc_p < 1.0


@pytest.mark.parametrize("model", ["constant_normal", "ewma_normal", "fhs_ewma"])
def test_walk_forward_zero_lookahead(model):
    # Mutating prices after day 160 must NOT change any VaR forecast made before day 160
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=220, freq="B")
    log_rets = rng.normal(0.0, 0.015, size=219)
    prices = pd.Series(100.0 * np.exp(np.insert(np.cumsum(log_rets), 0, 0.0)), index=dates)

    prices_mutated = prices.copy()
    prices_mutated.iloc[160:] *= 5.0  # massive future shock

    res_orig = walk_forward_backtest(
        compute_log_returns(prices), prices, alpha=0.95, burn_in=100, model=model
    )
    res_mut = walk_forward_backtest(
        compute_log_returns(prices_mutated), prices_mutated, alpha=0.95, burn_in=100, model=model
    )

    # Forecast index 0 uses prices up to index 101; index 57 uses prices up to index 158 (< 160)
    np.testing.assert_allclose(res_orig["var_series"][:57], res_mut["var_series"][:57], rtol=0, atol=1e-12)