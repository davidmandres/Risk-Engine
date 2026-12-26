LAMBDA_ = 0.94  # decay factor for EWMA volatility
DAILY = 252  # number of trading days in a year
TICKERS =  ["SPY", "GLD", "NVDA", "GOOGL", "BTC-USD"]
ALPHAS = [0.95, 0.99]  # confidence levels for VaR and ES calculations