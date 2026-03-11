"""
pipeline.py — Master pipeline.
Runs the full quant workflow end-to-end and saves all outputs.

Usage:
    python pipeline.py
    python pipeline.py --method black_litterman
    python pipeline.py --method risk_parity --tickers AAPL MSFT NVDA
"""
import sys, argparse
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from utils import get_logger, load_config, ensure_dirs
from data.downloader import download_prices, compute_returns
from factors.engine import (build_all_factors, compute_ic_stats,
                            build_composite_signal)
from portfolio.optimizer import optimize, optimize_all
from backtesting.engine import run_backtest
from backtesting.metrics import compute_metrics, compare_strategies, drawdown_series
from risk.engine import full_risk_report

log    = get_logger()
CONFIG = load_config()
OUT    = ROOT / "outputs"


def run(method: str = "max_sharpe", tickers: list = None, save: bool = True):
    ensure_dirs(OUT, OUT / "cache")

    # ── 1. Data ───────────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 1: DATA PIPELINE")
    log.info("=" * 60)
    tickers  = tickers or CONFIG["universe"]["tickers"]
    prices   = download_prices(tickers)
    # Keep only tickers we actually got
    tickers  = [t for t in tickers if t in prices.columns]
    prices   = prices[tickers].dropna(how="all")
    returns  = compute_returns(prices, method="log")
    log.info(f"Universe: {tickers}")
    log.info(f"Data:     {prices.shape[0]} days  ({prices.index[0].date()} to {prices.index[-1].date()})")

    # ── 2. Factor signals ─────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 2: FACTOR CONSTRUCTION & IC TESTING")
    log.info("=" * 60)
    factors   = build_all_factors(prices, returns)
    ic_stats  = compute_ic_stats(factors, returns, horizon=21)
    composite = build_composite_signal(factors, ic_stats)
    log.info(f"\nFactor IC Statistics (1-month forward):")
    log.info(ic_stats.to_string(index=False))
    if save:
        ic_stats.to_csv(OUT / "ic_stats.csv", index=False)

    # ── 3. Portfolio optimization ─────────────────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 3: PORTFOLIO OPTIMIZATION")
    log.info("=" * 60)
    # Use last 3 years for current portfolio
    recent_ret = returns.tail(252 * 3)
    latest_signal = composite.iloc[-1].reindex(tickers).fillna(0)
    comparison = optimize_all(recent_ret, factor_signal=latest_signal)
    log.info("\nOptimization Comparison:")
    log.info(comparison[["Method","Ann.Return","Ann.Vol","Sharpe"]].to_string(index=False))
    if save:
        comparison.to_csv(OUT / "optimization_comparison.csv", index=False)

    # Weights for chosen method
    chosen  = optimize(recent_ret, method=method,
                        factor_signal=latest_signal if method == "black_litterman" else None)
    weights = chosen["weights"]

    # ── 4. Backtesting ────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 4: WALK-FORWARD BACKTESTING")
    log.info("=" * 60)

    # Run all four strategies for comparison
    all_results = {}
    for m in ["max_sharpe", "min_vol", "risk_parity", "equal_weight"]:
        log.info(f"\n--- {m.upper()} ---")
        try:
            res = run_backtest(prices, returns, factors, method=m)
            all_results[m] = res
        except Exception as e:
            log.warning(f"Backtest failed for {m}: {e}")

    # Primary strategy metrics
    if not all_results:
        raise RuntimeError(
            "All backtests failed. Check your pandas version and config.yaml. "
            "Try changing rebalance_freq from 'ME' to 'M' in config.yaml."
        )
    if method in all_results:
        primary = all_results[method]
    else:
        primary_method = list(all_results.keys())[0]
        primary = all_results[primary_method]
        method = primary_method

    perf = compute_metrics(primary["returns"], primary.get("benchmark_ret"))

    log.info("\nPERFORMANCE SUMMARY:")
    log.info(f"  Ann.Return:  {perf['Ann_Return']:.2%}")
    log.info(f"  Ann.Vol:     {perf['Ann_Vol']:.2%}")
    log.info(f"  Sharpe:      {perf['Sharpe']:.3f}")
    log.info(f"  Sortino:     {perf['Sortino']:.3f}")
    log.info(f"  Calmar:      {perf['Calmar']:.3f}")
    log.info(f"  Max Drawdown:{perf['Max_Drawdown']:.2%}")
    if perf.get("Info_Ratio"):
        log.info(f"  Info Ratio:  {perf['Info_Ratio']:.3f}")
        log.info(f"  Alpha:       {perf['Alpha']:.2%}")

    if len(all_results) > 1:
        comp_table = compare_strategies(all_results)
        log.info("\nSTRATEGY COMPARISON:")
        log.info(comp_table.to_string())
        if save:
            comp_table.to_csv(OUT / "strategy_comparison.csv")

    # ── 5. Risk report ────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 5: RISK ANALYSIS")
    log.info("=" * 60)
    risk = full_risk_report(
        portfolio_returns=primary["returns"],
        asset_returns=returns[tickers],
        weights=weights.reindex(tickers).fillna(1/len(tickers)),
        benchmark=primary.get("benchmark_ret"),
    )

    # ── 6. Save outputs ───────────────────────────────────────────────────────
    if save:
        primary["equity_curve"].to_csv(OUT / "equity_curve.csv", header=["portfolio"])
        primary["benchmark_eq"].to_csv(OUT / "benchmark.csv",    header=["benchmark"])
        weights.to_csv(OUT / "weights.csv", header=["weight"])
        pd.DataFrame(perf, index=[0]).to_csv(OUT / "performance.csv", index=False)
        drawdown_series(primary["returns"]).to_csv(OUT / "drawdown.csv", header=["drawdown"])
        log.info(f"\nAll outputs saved to: {OUT}/")

    return {
        "prices":    prices,
        "returns":   returns,
        "factors":   factors,
        "ic_stats":  ic_stats,
        "composite": composite,
        "weights":   weights,
        "backtest":  primary,
        "all_results": all_results,
        "performance": perf,
        "risk":      risk,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quant Factor Engine")
    parser.add_argument("--method", default="max_sharpe",
        choices=["max_sharpe","min_vol","risk_parity","black_litterman","equal_weight"])
    parser.add_argument("--tickers", nargs="+", default=None)
    args = parser.parse_args()
    run(method=args.method, tickers=args.tickers)
