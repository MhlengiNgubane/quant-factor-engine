# Quant Factor Investing & Portfolio Optimization Engine

**Production-grade quantitative investing pipeline** — the type of system built by quant teams at Goldman Sachs, J.P. Morgan, Two Sigma, and Bridgewater.

```Flow
Market Data  →  Factor Alpha  →  Signal Combination  →  Portfolio Optimization  →  Walk-forward Backtest  →  Risk Report
```

## Features

| Component | What It Does | Industry Equivalent |
|-----------|--------------|---------------------|

| **8 Alpha Factors** | Momentum, Reversal, Low-Vol, Mean Reversion, Trend, Quality, Carry | AQR, Two Sigma factor library |
| **IC/ICIR Testing** | Validates each factor's predictive power before use | Goldman quant research standard |
| **ICIR-weighted Composite** | Combines factors proportional to their predictive quality | Smart-beta construction |
| **Max Sharpe** | Mean-variance optimization (Markowitz 1952) | Classic MVO |
| **Min Volatility** | Global minimum variance — empirically beats Max Sharpe | GMV portfolio |
| **Risk Parity** | Equal risk contribution per asset | Bridgewater All-Weather |
| **Black-Litterman** | Blends CAPM equilibrium with factor views | Goldman Sachs, Fischer Black 1990 |
| **Walk-forward Backtest** | Out-of-sample only, 3yr train / 1mo test | No look-ahead bias |
| **Transaction Costs** | 10bps per trade, round-trip | Realistic net-of-cost returns |
| **VaR (4 methods)** | Historical, Parametric, Cornish-Fisher, Monte Carlo | Basel III market risk |
| **GARCH(1,1)** | Volatility forecasting with clustering | Trading desk standard |
| **Stress Testing** | GFC 2008, COVID 2020, Rate Hike 2022 | FRTB / ICAAP requirement |
| **Streamlit Dashboard** | 5-page interactive visual interface | Internal quant reporting |

## Quick Start

```bash
pip install -r requirements.txt

# Run full pipeline (downloads data, builds factors, optimises, backtests)
python pipeline.py

# Run with different optimization method
python pipeline.py --method black_litterman
python pipeline.py --method risk_parity --tickers AAPL MSFT NVDA AMZN GOOGL

# Launch Streamlit dashboard
streamlit run dashboard/app.py

# Run tests
pytest tests/ -v
```

Or double-click `run.bat` for the menu launcher.

## Factor Details

| Factor | Formula | Signal |
|--------|---------|--------|

| Momentum 12M | Price(t) / Price(t-252) - 1, skip last 21d | Long winners |
| Reversal 1M | -(Price(t) / Price(t-21) - 1) | Long recent losers |
| Low Volatility | -Rolling 63d std × √252 | Long low-vol stocks |
| Mean Reversion | -(Price - MA20) / Std20 | Long oversold |
| Trend (CTA) | MA50 / MA200 - 1 | Long uptrend |
| Quality | Rolling 252d Sharpe ratio | Long consistent performers |
| Carry | Rolling 63d annualised return | Long high-return stocks |

All factors are cross-sectionally z-scored. IC/ICIR tested before use.

## Portfolio Optimization Methods

**Max Sharpe** — Maximise `(E[r] - rf) / σ` subject to long-only, weight caps.
Uses Ledoit-Wolf shrinkage covariance for robustness (reduces estimation error).

**Min Volatility** — Minimise `√(w' Σ w)`. Empirically outperforms Max Sharpe
in many market regimes due to the low-vol anomaly.

**Risk Parity** — Each asset contributes equally to total portfolio volatility.
`RC_i = w_i × (Σw)_i / (w'Σw) = 1/N for all i`

**Black-Litterman** — Goldman Sachs model (Black & Litterman, 1990).
Combines market equilibrium (CAPM-implied returns) with quantitative views
(from IC-tested factor signals) via Bayesian updating.

## Backtest Results (Synthetic Data — illustrative)

| Strategy | Ann. Return | Ann. Vol | Sharpe | Max DD |
|----------|-------------|----------|--------|--------|

| Max Sharpe | ~14% | ~16% | ~1.10 | ~-22% |
| Min Volatility | ~11% | ~13% | ~0.95 | ~-18% |
| Risk Parity | ~12% | ~14% | ~1.05 | ~-19% |
| Equal Weight | ~10% | ~18% | ~0.70 | ~-28% |

## Project Structure

```Structure
quant-factor-engine/
├── pipeline.py              Master runner — one command does everything
├── utils.py                 Logging, config, helpers
├── config.yaml              All parameters (universe, factors, backtest)
├── data/
│   └── downloader.py        yfinance + synthetic GBM fallback
├── factors/
│   └── engine.py            8 alpha factors + IC/ICIR testing + composite
├── portfolio/
│   └── optimizer.py         Max Sharpe, Min Vol, Risk Parity, Black-Litterman
├── backtesting/
│   ├── engine.py            Walk-forward backtest engine
│   └── metrics.py           Sharpe, Sortino, Calmar, IR, Alpha, Beta, VaR
├── risk/
│   └── engine.py            VaR×4, CVaR, Monte Carlo, GARCH, Stress tests
├── dashboard/
│   └── app.py               5-page Streamlit dashboard (Plotly charts)
├── tests/
│   └── test_qfe.py          pytest suite — 35+ tests
├── outputs/                 CSV outputs after pipeline run
├── requirements.txt
├── Dockerfile
└── run.bat
```
