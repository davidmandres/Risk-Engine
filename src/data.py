

from pathlib import Path

import pandas as pd
import numpy as np
import yfinance as yf

def get_stock_data(ticker: str, start_date: str, end_date: str, period: str = "1d"):
    stock = yf.Ticker(ticker)
    data = stock.history(start=start_date, end=end_date, interval=period)

    Path("data_cache").mkdir(parents=True, exist_ok=True)
    data.to_parquet(f"data_cache/{ticker}_{start_date}_{end_date}_{period}.parquet")
    
    return data

def get_stock_data_from_cache(ticker: str, start_date: str, end_date: str, period: str = "1d"):
    try:
        data = pd.read_parquet(f"data_cache/{ticker}_{start_date}_{end_date}_{period}.parquet")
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