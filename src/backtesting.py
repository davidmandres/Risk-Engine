import numpy as np
import pandas as pd
import numpy.typing as npt
from scipy import stats

from src.config import DAILY, LAMBDA_
from src.risk_metrics import var_es_parametric, var_es_fhs
from src.volatility import ewma_volatility_forecast, standardized_residuals

def kupiec_pof_test(
        violations: int,
        observations: int,
        alpha: float
    ) -> tuple[float, float]:
        if observations <= 0:
            raise ValueError("Number of observations must be positive")
        if not (0 < alpha < 1):
            raise ValueError("Alpha must be between 0 and 1")

        non_violations = observations - violations  # n - n_1, i.e. n_0
        p_hat = violations / observations

        if p_hat == 0 or p_hat == 1:
            # log(0) is undefined; by convention, treat the null-model likelihood
            # ratio as the limiting case since n_1*ln(p_hat) -> 0 as p_hat -> 0.
            likelihood_ratio = -2 * (
                violations * np.log(1 - alpha) + non_violations * np.log(alpha)
            )
        else:
            likelihood_ratio = -2 * (
                violations * np.log(1 - alpha) + non_violations * np.log(alpha)
                - violations * np.log(p_hat) - non_violations * np.log(1 - p_hat)
            )

        # P-value based on Chi-square distribution with 1 degree of freedom
        p_value = 1 - stats.chi2.cdf(likelihood_ratio, df=1)
        return float(likelihood_ratio), float(p_value)

def christoffersen_independence_test(
        violations: npt.NDArray[np.int64]
    ) -> tuple[float, float, float, float]:
        if len(violations) < 2:
            raise ValueError("At least two observations are required for the Christoffersen test.")

        # n_ij denotes the number of days where I_{t-1}=i and I_t=j (I_t is the
        # violation indicator, 1=violation, 0=no violation), for i,j in {0,1}.
        n00 = np.sum((violations[:-1] == 0) & (violations[1:] == 0))
        n01 = np.sum((violations[:-1] == 0) & (violations[1:] == 1))
        n10 = np.sum((violations[:-1] == 1) & (violations[1:] == 0))
        n11 = np.sum((violations[:-1] == 1) & (violations[1:] == 1))

        n0 = n00 + n01
        n1 = n10 + n11

        if n0 == 0 or n1 == 0:
            # No transitions observed out of one of the states -- test undefined.
            return float("nan"), float("nan"), float("nan"), float("nan")

        pi0_hat = n01 / n0
        pi1_hat = n11 / n1
        pi_hat = (n01 + n11) / (n0 + n1)

        def safe_term(count, prob):
            return count * np.log(prob) if count > 0 else 0.0

        likelihood_ratio = -2 * (
            safe_term(n00 + n10, 1 - pi_hat) + safe_term(n01 + n11, pi_hat)
            - safe_term(n00, 1 - pi0_hat) - safe_term(n01, pi0_hat)
            - safe_term(n10, 1 - pi1_hat) - safe_term(n11, pi1_hat)
        )

        p_value = 1 - stats.chi2.cdf(likelihood_ratio, df=1)
        return float(likelihood_ratio), float(p_value), float(pi0_hat), float(pi1_hat)

def christoffersen_cc_test(
        kupiec_lr: float,
        ind_lr: float,
    ) -> tuple[float, float]:
        # LR_cc = LR_independence + LR_pof ~ chi-squared with 2 degrees of freedom
        cc_lr = kupiec_lr + ind_lr
        p_value = 1 - stats.chi2.cdf(cc_lr, df=2)
        return float(cc_lr), float(p_value)

def _forecast_constant_normal(history: pd.Series, P0: float, alpha: float, lambda_: float) -> float:
    mu_annual = history.mean() * DAILY
    sigma_annual = history.std() * np.sqrt(DAILY)
    var, _ = var_es_parametric(P0, mu_annual, sigma_annual, T=1.0, N=DAILY, time_horizon=1, alpha=alpha)
    return var


def _forecast_ewma_normal(history: pd.Series, P0: float, alpha: float, lambda_: float) -> float:
    mu_annual = history.mean() * DAILY
    sigma_annual = ewma_volatility_forecast(history, lambda_=lambda_)
    var, _ = var_es_parametric(P0, mu_annual, sigma_annual, T=1.0, N=DAILY, time_horizon=1, alpha=alpha)
    return var


def _forecast_fhs_ewma(history: pd.Series, P0: float, alpha: float, lambda_: float) -> float:
    sigma_daily = ewma_volatility_forecast(history, lambda_=lambda_) / np.sqrt(DAILY)
    z = standardized_residuals(history, lambda_=lambda_)
    var, _ = var_es_fhs(P0, sigma_daily, z, alpha)
    return var

    # --- The actual backtest: walk-forward over real historical data, no lookahead ---
def walk_forward_backtest(
        log_returns: pd.Series,
        P0_series: pd.Series,
        alpha: float,
        burn_in: int = 100,
        lambda_: float = LAMBDA_,
        model: str = "ewma_normal"
    ) -> dict[str, npt.NDArray]:
        model_fns = {
            "ewma_normal": _forecast_ewma_normal,
            "constant_normal": _forecast_constant_normal,
            "fhs_ewma": _forecast_fhs_ewma 
        }
        var_fn = model_fns.get(model)

        if var_fn is None:
            raise ValueError(f"Unsupported model: {model}. Supported models: ['ewma_normal', 'constant_normal', 'fhs_ewma']")
        """
        Walk-forward backtesting of 1-day parametric VaR forecasts using EWMA volatility.
        At each day t, only data up to and including t is used to forecast day t+1 --
        no lookahead. Returns violations (0/1 series), var_series, and dates.
        """
        n = len(log_returns)
        realized_losses = []
        violations = []
        var_series = []

        for t in range(burn_in, n - 1):
            history = log_returns.iloc[:t + 1]
            P0 = P0_series.iloc[t + 1]
            var = var_fn(history, P0, alpha, lambda_)

            P1 = P0_series.iloc[t + 2]
            realized_loss = P0 - P1

            realized_losses.append(realized_loss)
            violations.append(int(realized_loss > var))
            var_series.append(var)

        return {
            "realized_losses": np.array(realized_losses),
            "violations": np.array(violations, dtype=int),
            "var_series": np.array(var_series),
            "dates": log_returns.index[burn_in + 1:n]
        }