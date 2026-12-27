# Quantitative Market Risk Engine (VaR & Expected Shortfall)

A modular Python risk engine implementing **Constant-Volatility Normal**, **EWMA-Normal**, and **Filtered Historical Simulation (FHS-EWMA)** models for 1-day Value-at-Risk (VaR) and Expected Shortfall (ES), validated via strict zero-lookahead walk-forward backtesting across 10 years of equity, commodity, and crypto data (2016–2026).

---

## Key Finding

Under a standard Gaussian assumption, **EWMA-Normal fails Kupiec's Proportion of Failures (POF) test on 5 out of 5 tested assets at the 99% confidence level** (breach rates of 1.58%–2.41% vs. 1.00% target) due to heavy tails.

Dropping Gaussianity via **Filtered Historical Simulation (FHS-EWMA)**, i.e. rescaling empirical standardized residuals `z_s = r_s / σ_s` by tomorrow's conditional volatility forecast `σ_{t+1}` fixes tail calibration across the board, passing Christoffersen's Conditional Coverage test on **4 out of 5 assets** at 99% VaR and reducing SPY breaches from **58 (2.41%) to 19 (0.79%)**.

![Observed Breach Rates vs Target at 99% VaR](figures/model_comparison_99.png)

---

## 99% 1-Day VaR Walk-Forward Backtest Results (2016–2026)

All forecasts use strictly historical data available up to day $t$ (`burn_in = 100`, $\lambda = 0.94$) to predict day $t+1$ dollar loss $L_{t+1} = P_t - P_{t+1}$. Statistical tests are evaluated at the 5% significance level ($\alpha_{\text{test}} = 0.05$).

| Ticker      | Model             |  Obs  | Breaches | Breach Rate | Target | Kupiec $p$ |  Ind $p$   |   CC $p$   | $\hat{\pi}_0$ | $\hat{\pi}_1$ |
| :---------- | :---------------- | :---: | :------: | :---------: | :----: | :--------: | :--------: | :--------: | :-----------: | :-----------: |
| **SPY**     | `constant_normal` | 2,411 |    69    |    2.86%    | 1.00%  |   0.0000   |   0.0000   |   0.0000   |    0.0252     |    0.1449     |
| **SPY**     | `ewma_normal`     | 2,411 |    58    |    2.41%    | 1.00%  |   0.0000   |   0.0629   |   0.0000   |    0.0230     |    0.0690     |
| **SPY**     | **`fhs_ewma`**    | 2,411 |  **19**  |  **0.79%**  | 1.00%  | **0.2774** |   0.0080   |   0.0164   |    0.0071     |    0.1053     |
| **GLD**     | `constant_normal` | 2,411 |    62    |    2.57%    | 1.00%  |   0.0000   |   0.0010   |   0.0000   |    0.0234     |    0.1129     |
| **GLD**     | `ewma_normal`     | 2,411 |    46    |    1.91%    | 1.00%  |   0.0001   |   0.8966   |   0.0004   |    0.0190     |    0.0217     |
| **GLD**     | **`fhs_ewma`**    | 2,411 |  **25**  |  **1.04%**  | 1.00%  | **0.8563** | **0.4691** | **0.7570** |    0.0105     |    0.0000     |
| **NVDA**    | `constant_normal` | 2,411 |    44    |    1.82%    | 1.00%  |   0.0003   |   0.2501   |   0.0007   |    0.0178     |    0.0455     |
| **NVDA**    | `ewma_normal`     | 2,411 |    38    |    1.58%    | 1.00%  |   0.0087   |   0.2698   |   0.0175   |    0.0160     |    0.0000     |
| **NVDA**    | **`fhs_ewma`**    | 2,411 |  **15**  |  **0.62%**  | 1.00%  |  0.0450\*  | **0.6647** | **0.1221** |    0.0063     |    0.0000     |
| **GOOGL**   | `constant_normal` | 2,411 |    71    |    2.94%    | 1.00%  |   0.0000   |   0.2241   |   0.0000   |    0.0286     |    0.0563     |
| **GOOGL**   | `ewma_normal`     | 2,411 |    53    |    2.20%    | 1.00%  |   0.0000   |   0.8724   |   0.0000   |    0.0221     |    0.0189     |
| **GOOGL**   | **`fhs_ewma`**    | 2,411 |  **21**  |  **0.87%**  | 1.00%  | **0.5151** | **0.1764** | **0.3244** |    0.0084     |    0.0476     |
| **BTC-USD** | `constant_normal` | 3,550 |    46    |    1.30%    | 1.00%  |   0.0903   |   0.0233   |   0.0182   |    0.0123     |    0.0652     |
| **BTC-USD** | `ewma_normal`     | 3,550 |    75    |    2.11%    | 1.00%  |   0.0000   |   0.0980   |   0.0000   |    0.0204     |    0.0533     |
| **BTC-USD** | **`fhs_ewma`**    | 3,550 |  **29**  |  **0.82%**  | 1.00%  | **0.2575** | **0.2376** | **0.2623** |    0.0080     |    0.0345     |

_\*NVDA's marginal Kupiec rejection under `fhs_ewma` (0.62% vs. 1.00%) is conservative (fewer breaches than expected) and passes Conditional Coverage._

### SPY 99% VaR: EWMA-Normal vs. FHS-EWMA

During abrupt volatility regimes (e.g., March 2020 COVID selloff, April 2025 shock), FHS-EWMA scales empirical tail shocks with conditional volatility, absorbing extreme single-day losses that repeatedly breach Normal-EWMA.

![SPY 99% VaR Violations — FHS-EWMA](figures/spy_99_fhs_ewma_violations.png)

---

## Architecture

```text
Risk-Engine/
├── src/
│   ├── config.py          # Global constants (DAILY = 252, LAMBDA_ = 0.94)
│   ├── data.py            # yfinance ingestion, root-anchored parquet caching, log-return alignment
│   ├── volatility.py      # Lagged EWMA daily/annual volatility & standardized residuals
│   ├── simulation.py      # Geometric Brownian Motion (GBM) Monte Carlo engine
│   ├── risk_metrics.py    # Parametric Normal, Monte Carlo, and FHS-EWMA VaR & ES
│   ├── backtesting.py     # Zero-lookahead walk-forward engine, Kupiec POF, Christoffersen Ind & CC
│   └── plotting.py        # Publication-ready violation & model comparison plots
├── tests/
│   ├── test_backtesting.py   # Zero-lookahead invariance, Kupiec/Christoffersen edge cases
│   └── test_risk_metrics.py  # ES >= VaR monotonicity, fat-tail sensitivity, MC-to-parametric convergence
├── notebooks/
│   ├── 01_stylized_facts.ipynb   # Normality tests (Jarque-Bera), skewness, excess kurtosis, Ljung-Box
│   ├── 02_monte_carlo.ipynb      # GBM Monte Carlo baseline
│   ├── 03_ewma_var.ipynb         # EWMA volatility + parametric VaR/ES
│   ├── 04_backtesting.ipynb      # Kupiec & Christoffersen derivations + initial EWMA backtest
│   └── 05_fhs_ewma.ipynb         # FHS-EWMA derivation + full 3-model benchmark
└── figures/               # High-DPI backtest plots
```

_Note: Notebooks `01`–`04` preserve the exploratory research progression; the finalized, unit-tested implementation lives in `src/` and is benchmarked end-to-end in `notebooks/05_fhs_ewma.ipynb`.
It is important to note that the earlier notebooks still contain full derivations for the models used and intuitions behind them, so they are still valuable to look at!_

---

## Quickstart & Testing

```bash
git clone https://github.com/davidmandres/Risk-Engine.git
cd Risk-Engine
pip install -r requirements.txt

# Run the unit test suite (verifies zero-lookahead, statistical test edge cases, and tail properties)
python -m pytest -v
```

---

## Known Limitations & Future Extensions

- **Asymmetric Volatility (Leverage Effect):** Symmetric EWMA ($\lambda = 0.94$) reacts identically to positive and negative shocks, leaving residual clustering on SPY at 99% (`Ind p = 0.0080`). A natural upgrade is **GJR-GARCH(1,1)** or **EGARCH**.
- **Expected Shortfall Backtesting:** Kupiec and Christoffersen validate VaR breach _frequency_ and _independence_, not tail loss _severity_. Formal ES backtesting (e.g., Acerbi-Szekely) is out of scope for V1.
- **Single-Asset Scope:** Current forecasts evaluate each asset independently. Extending to multi-asset **Portfolio VaR** via EWMA covariance matrices ($\Sigma_t = \lambda \Sigma_{t-1} + (1 - \lambda) r_{t-1} r_{t-1}^\top$) is the next logical step.
