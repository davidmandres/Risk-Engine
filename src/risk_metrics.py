import numpy as np
import numpy.typing as npt
from scipy import stats

def var_es(
        paths: npt.NDArray[np.float64],
        time_horizon: int,
        alpha: float
    ) -> tuple[float, float]:
        if time_horizon < 1 or time_horizon >= paths.shape[1]:
            raise ValueError("time_horizon must be between 1 and number of simulated steps")

        P0 = paths[0, 0]
        losses = P0 - paths[:, time_horizon]

        var = np.percentile(losses, alpha * 100)
        es = losses[losses > var].mean()

        return float(var), float(es)

def var_es_parametric(
        P0: float,
        mu: float,
        sigma: float,
        T: float,
        N: int,
        time_horizon: int,
        alpha: float
    ) -> tuple[float, float]:
        delta_t = (T / N) * time_horizon
        z_alpha = stats.norm.ppf(alpha)
        adjusted_mu = delta_t * (mu - 0.5 * sigma ** 2)
        adjusted_sigma = sigma * np.sqrt(delta_t)
        z_star_alpha = stats.norm.pdf(z_alpha) / (1 - alpha)

        var = -P0 * (adjusted_mu - adjusted_sigma * z_alpha)
        es = -P0 * (adjusted_mu - adjusted_sigma * z_star_alpha)

        return float(var), float(es)

def var_es_fhs(P0: float, sigma_daily_forecast: float, standardized_residuals: npt.NDArray[np.float64], alpha: float) -> tuple[float, float]:
    """
    Compute 1-day VaR and ES using filtered historical simulation (FHS).
    """
    if len(standardized_residuals) == 0:
        raise ValueError("standardized_residuals array cannot be empty")

    # Scale standardized residuals by the forecasted volatility
    scaled_losses = P0 * sigma_daily_forecast * standardized_residuals

    var = np.percentile(scaled_losses, alpha * 100)
    es = scaled_losses[scaled_losses > var].mean()

    return float(var), float(es)