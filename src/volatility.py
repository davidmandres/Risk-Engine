import numpy as np
import pandas as pd

from src.config import DAILY, LAMBDA_

def ewma_daily_volatility_series(log_returns: pd.Series, lambda_: float = LAMBDA_) -> pd.Series:
    if (not 0 < lambda_ <= 1):
        raise ValueError("Lambda must be between 0 and 1")

    squared_returns = (log_returns ** 2).shift(1).fillna(value=log_returns.var())
    ewma_var_series = squared_returns.ewm(alpha=1 - lambda_, adjust=False).mean()

    return pd.Series(np.sqrt(ewma_var_series), index=log_returns.index)

def ewma_volatility_series(log_returns: pd.Series, lambda_: float = LAMBDA_) -> pd.Series:
    daily_vol = ewma_daily_volatility_series(log_returns, lambda_)
    return daily_vol * np.sqrt(DAILY)

def ewma_volatility_forecast(log_returns: pd.Series, lambda_: float = LAMBDA_) -> float:
        if (not 0 < lambda_ <= 1):
            raise ValueError("Lambda must be between 0 and 1")

        squared_returns = log_returns ** 2
        last_return = squared_returns.iloc[-1]
        squared_returns = squared_returns.shift(1)
        squared_returns = squared_returns.fillna(value=log_returns.var())  # fill the first value with the variance of the log returns
        
        ewma_var = squared_returns.ewm(alpha=1 - lambda_, adjust=False).mean().iloc[-1] 

        forecast = (last_return * (1 - lambda_) + ewma_var  * lambda_) ** 0.5 * np.sqrt(DAILY)
        
        return forecast

def standardized_residuals(log_returns: pd.Series, lambda_: float = LAMBDA_) -> pd.Series:
    daily_vol = ewma_daily_volatility_series(log_returns, lambda_)
    return log_returns / daily_vol