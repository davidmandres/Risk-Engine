

from pathlib import Path

import pandas as pd
import numpy as np
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data_cache"

def get_stock_data(ticker: str, start_date: str, end_date: str, period: str = "1d"):
    stock = yf.Ticker(ticker)
    data = stock.history(start=start_date, end=end_date, interval=period)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{ticker}_{start_date}_{end_date}_{period}.parquet"
    data.to_parquet(cache_path)

    return data

def get_stock_data_from_cache(ticker: str, start_date: str, end_date: str, period: str = "1d"):
    try:
        cache_path = CACHE_DIR / f"{ticker}_{start_date}_{end_date}_{period}.parquet"
        data = pd.read_parquet(cache_path)
        return data
    except FileNotFoundError:
        return get_stock_data(ticker, start_date, end_date, period)

def get_multiple_stocks_data(tickers: list, start_date: str, end_date: str, period: str = "1d"):
    data = {}
    for ticker in tickers:
        data[ticker] = get_stock_data_from_cache(ticker, start_date, end_date, period)

    return data

def compute_log_returns(prices: pd.Series) -> pd.Series:
    return pd.Series(
        np.diff(np.log(prices.values)),
        index=prices.index[1:]
    )