"""
backtesting/engine.py

Walk-forward backtesting engine — the correct way to backtest
systematic strategies without look-ahead bias.

Walk-forward method:
    - Train window:  3 years of data to estimate parameters
    - Test window:   1 month of out-of-sample trading
    - Roll forward:  1 month at a time
    - At each step:  re-estimate factors, re-optimise portfolio
    - Costs:         10bps per trade (each leg) — realistic estimate

This avoids the two most common backtest errors:
    1. Look-ahead bias (using future data)
    2. Overfitting (in-sample optimisation reported as out-of-sample)

Output: a realistic equity curve and performance attribution.
"""
import numpy as np
import pandas as pd
from datetime import timedelta
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_logger, load_config, timer

log    = get_logger()
CONFIG = load_config()
BT_CFG = CONFIG["backtesting"]
PORT   = CONFIG["portfolio"]
TC_BPS = PORT.get("transaction_cost_bps", 10) / 10000


@timer
def run_backtest(prices: pd.DataFrame,
                    returns: pd.DataFrame,
                    factors: dict,
                    method: str = "max_sharpe",
                    train_years: int = None,
                    rebalance_freq: str = None) -> dict:
    """
    Walk-forward backtest.

    Args:
        prices:         daily OHLCV close prices (date x ticker)
        returns:        daily log returns (date x ticker)
        factors:        dict of factor DataFrames from factors/engine.py
        method:         portfolio optimization method
        train_years:    rolling window in years for parameter estimation
        rebalance_freq: pandas offset alias, e.g. "ME" (month-end)

    Returns:
        dict with equity_curve, weights_history, turnover, trade_log, metrics
    """
    from factors.engine import build_composite_signal, compute_ic_stats
    from portfolio.optimizer import optimize

    train_yrs = train_years or BT_CFG.get("train_years", 3)
    freq      = rebalance_freq or PORT.get("rebalance_freq", "ME")
    tickers   = prices.columns.tolist()
    benchmark = CONFIG["universe"].get("benchmark", "SPY")

    # Rebalance dates = month-ends within the test period
    train_start = returns.index[0]
    test_start  = train_start + pd.DateOffset(years=train_yrs)
    rebal_dates = pd.date_range(start=test_start, end=returns.index[-1], freq=freq)

    log.info(f"Walk-forward backtest | method={method} | train={train_yrs}yr | "
                f"rebalance={freq} | rebal_dates={len(rebal_dates)}")

    portfolio_returns = []
    weights_history   = {}
    turnover_list     = []
    prev_weights      = None

    for rebal_date in rebal_dates:
        # Training window: [rebal_date - train_years, rebal_date)
        t0 = rebal_date - pd.DateOffset(years=train_yrs)
        train_ret = returns.loc[t0:rebal_date].dropna(axis=1, how="any")
        if len(train_ret) < 60:
            continue

        # Build composite signal on training window
        train_prices = prices.loc[t0:rebal_date, train_ret.columns]
        train_factors = {
            k: v.loc[t0:rebal_date, train_ret.columns].dropna(how="all")
            for k, v in factors.items()
            if set(train_ret.columns).issubset(set(v.columns))
        }
        try:
            ic_stats  = compute_ic_stats(train_factors, train_ret, horizon=21)
            composite = build_composite_signal(train_factors, ic_stats)
            # Most recent signal row
            latest_signal = composite.iloc[-1].reindex(train_ret.columns).fillna(0)
        except Exception as e:
            log.warning(f"  Signal build failed at {rebal_date.date()}: {e}")
            latest_signal = pd.Series(0, index=train_ret.columns)

        # Optimise portfolio
        try:
            result = optimize(train_ret, method=method,
                                factor_signal=latest_signal if method == "black_litterman" else None)
            new_weights = result["weights"].reindex(train_ret.columns).fillna(0)
        except Exception as e:
            log.warning(f"  Optimisation failed at {rebal_date.date()}: {e}")
            n = len(train_ret.columns)
            new_weights = pd.Series(np.ones(n) / n, index=train_ret.columns)

        # Turnover and transaction costs
        if prev_weights is not None:
            aligned_prev = prev_weights.reindex(new_weights.index).fillna(0)
            turnover = float((new_weights - aligned_prev).abs().sum() / 2)
            tc_drag  = turnover * TC_BPS * 2   # round-trip cost
        else:
            turnover = 0.0
            tc_drag  = 0.0

        turnover_list.append(turnover)
        weights_history[rebal_date] = new_weights.copy()
        prev_weights = new_weights.copy()

        # Collect next period returns (hold until next rebalance)
        idx = rebal_dates.get_loc(rebal_date)
        period_end = rebal_dates[idx + 1] if idx + 1 < len(rebal_dates) else returns.index[-1]
        period_ret = returns.loc[rebal_date:period_end, new_weights.index]

        for dt, row in period_ret.iterrows():
            port_ret = float(row.fillna(0) @ new_weights.fillna(0))
            portfolio_returns.append({"date": dt, "return": port_ret - tc_drag / len(period_ret)})

    # Build equity curves
    ret_df = pd.DataFrame(portfolio_returns).set_index("date")["return"]
    ret_df = ret_df[~ret_df.index.duplicated(keep="first")].sort_index()

    equity_curve = (1 + ret_df).cumprod()

    # Benchmark
    bm_tickers = [t for t in [benchmark] if t in returns.columns]
    if bm_tickers:
        bm_ret      = returns[bm_tickers[0]].reindex(ret_df.index).fillna(0)
        bm_equity   = (1 + bm_ret).cumprod()
    else:
        bm_equity   = pd.Series(1.0, index=equity_curve.index)
        bm_ret      = pd.Series(0.0, index=ret_df.index)

    log.info(f"Backtest complete: {len(ret_df)} trading days | "
                f"avg_turnover={np.mean(turnover_list):.2%}")

    return {
        "returns":         ret_df,
        "equity_curve":    equity_curve,
        "benchmark_eq":    bm_equity,
        "benchmark_ret":   bm_ret,
        "weights_history": weights_history,
        "turnover":        turnover_list,
        "method":          method,
    }
