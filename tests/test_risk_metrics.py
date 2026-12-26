import numpy as np
import pytest
from scipy import stats

from src.risk_metrics import var_es, var_es_parametric, var_es_fhs
from src.simulation import simulate_gbm


def test_es_exceeds_var_all_methods():
    P0 = 100.0
    var_p, es_p = var_es_parametric(P0, mu=0.05, sigma=0.20, T=1.0, N=252, time_horizon=1, alpha=0.95)
    assert es_p > var_p > 0

    rng = np.random.default_rng(0)
    z = rng.standard_normal(2000)
    var_f, es_f = var_es_fhs(P0, sigma_daily_forecast=0.20 / np.sqrt(252), std_residuals=z, alpha=0.95)
    assert es_f > var_f > 0


def test_fhs_captures_fat_tails_over_normal():
    # Student-t(df=3) scaled to unit variance has much heavier 99% tails than N(0,1)
    rng = np.random.default_rng(123)
    raw_t = stats.t.rvs(df=3, size=10_000, random_state=rng)
    z_fat = raw_t / raw_t.std()

    P0 = 100.0
    sigma_annual = 0.25
    sigma_daily = sigma_annual / np.sqrt(252)

    var_norm, _ = var_es_parametric(P0, mu=0.0, sigma=sigma_annual, T=1.0, N=252, time_horizon=1, alpha=0.99)
    var_fhs, _ = var_es_fhs(P0, sigma_daily_forecast=sigma_daily, std_residuals=z_fat, alpha=0.99)

    assert var_fhs > var_norm


def test_mc_converges_to_parametric():
    # With 50k paths, 1-day MC VaR should be close to 1-day parametric VaR
    np.random.seed(7)
    paths = simulate_gbm(S0=100.0, mu_annual=0.05, sigma_annual=0.20, T=1.0, N=252, n_paths=50_000)
    var_mc, _ = var_es(paths, time_horizon=1, alpha=0.95)
    var_p, _ = var_es_parametric(100.0, mu=0.05, sigma=0.20, T=1.0, N=252, time_horizon=1, alpha=0.95)
    assert var_mc == pytest.approx(var_p, rel=0.05)