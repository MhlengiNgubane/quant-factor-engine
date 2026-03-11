"""
backtesting/metrics.py
Professional performance attribution and reporting metrics.

Every metric here is used by institutional portfolio managers,
risk teams, and allocators when evaluating strategy quality.
"""
import numpy as np
import pandas as pd
from data.downloader import CONFIG
from utils import get_logger
log = get_logger()


def compute_metrics(returns: pd.Series, benchmark: pd.Series = None,
                    rf_annual: float = 0.05, periods: int = 252) -> dict:
    """
    Comprehensive performance metrics.

    Sharpe, Sortino, Calmar, Information Ratio, Beta, Alpha,
    Max Drawdown, VaR, CVaR, Win Rate, Profit Factor.
    """
    r   = returns.dropna()
    rf  = rf_annual / periods

    ann_ret  = float(r.mean() * periods)
    ann_vol  = float(r.std()  * np.sqrt(periods))
    sharpe   = (ann_ret - rf_annual) / ann_vol if ann_vol > 0 else 0

    # Sortino — only penalise downside deviation
    downside = r[r < rf]
    down_vol = float(downside.std() * np.sqrt(periods)) if len(downside) > 1 else 1e-8
    sortino  = (ann_ret - rf_annual) / down_vol

    # Calmar — return / max drawdown (hedge fund favourite)
    eq     = (1 + r).cumprod()
    peak   = eq.cummax()
    dd     = (eq - peak) / peak
    max_dd = float(dd.min())
    calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0

    # VaR / CVaR (95%)
    var_95  = float(np.percentile(r, 5))
    cvar_95 = float(r[r <= var_95].mean())

    # Skewness & Kurtosis (distribution shape)
    skew = float(r.skew())
    kurt = float(r.kurt())  # excess kurtosis

    # Win statistics
    win_rate = float((r > 0).mean())
    wins     = r[r > 0]
    losses   = r[r < 0]
    profit_factor = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 else np.inf

    # Benchmark-relative stats
    ir   = beta = alpha = te = None
    if benchmark is not None:
        bm = benchmark.reindex(r.index).fillna(0)
        excess = r - bm
        ir   = float(excess.mean() / excess.std() * np.sqrt(periods)) if excess.std() > 0 else 0
        beta = float(np.cov(r, bm)[0, 1] / np.var(bm)) if np.var(bm) > 0 else 1
        alpha = float(ann_ret - rf_annual - beta * (bm.mean() * periods - rf_annual))
        te   = float(excess.std() * np.sqrt(periods))

    # Recovery analysis
    is_dd   = dd < 0
    dd_starts = (~is_dd).shift(1).fillna(False) & is_dd
    n_drawdowns = int(dd_starts.sum())

    result = {
        "Ann_Return":      round(ann_ret,   4),
        "Ann_Vol":         round(ann_vol,   4),
        "Sharpe":          round(sharpe,    4),
        "Sortino":         round(sortino,   4),
        "Calmar":          round(calmar,    4),
        "Max_Drawdown":    round(max_dd,    4),
        "VaR_95":          round(var_95,    4),
        "CVaR_95":         round(cvar_95,   4),
        "Win_Rate":        round(win_rate,  4),
        "Profit_Factor":   round(profit_factor, 4),
        "Skewness":        round(skew,      4),
        "Excess_Kurtosis": round(kurt,      4),
        "N_Drawdowns":     n_drawdowns,
        # Benchmark-relative
        "Info_Ratio":      round(ir,    4) if ir    is not None else None,
        "Beta":            round(beta,  4) if beta  is not None else None,
        "Alpha":           round(alpha, 4) if alpha is not None else None,
        "Tracking_Error":  round(te,    4) if te    is not None else None,
    }

    log.info("Performance Metrics:")
    log.info(f"  Ann.Return={result['Ann_Return']:.2%}  Vol={result['Ann_Vol']:.2%}  "
                f"Sharpe={result['Sharpe']:.3f}  Sortino={result['Sortino']:.3f}")
    log.info(f"  MaxDD={result['Max_Drawdown']:.2%}  Calmar={result['Calmar']:.3f}  "
                f"VaR95={result['VaR_95']:.3%}  CVaR95={result['CVaR_95']:.3%}")
    if ir is not None:
        log.info(f"  Alpha={result['Alpha']:.2%}  Beta={result['Beta']:.3f}  IR={result['Info_Ratio']:.3f}")
    return result


def drawdown_series(returns: pd.Series) -> pd.Series:
    eq   = (1 + returns).cumprod()
    peak = eq.cummax()
    return (eq - peak) / peak


def rolling_metrics(returns: pd.Series, window: int = 252) -> pd.DataFrame:
    """Rolling 1-year Sharpe, vol, and return for regime analysis."""
    rf = CONFIG["portfolio"]["risk_free_rate"] / 252 if "CONFIG" in dir() else 0.05 / 252
    rol_ret = returns.rolling(window).mean() * window
    rol_vol = returns.rolling(window).std()  * np.sqrt(window)
    rol_shr = (rol_ret - rf * window) / rol_vol
    return pd.DataFrame({"rolling_return": rol_ret, "rolling_vol": rol_vol,
                            "rolling_sharpe": rol_shr})


def compare_strategies(results: dict) -> pd.DataFrame:
    """
    Create a comparison table across multiple strategy variants.
    results = {strategy_name: backtest_result_dict}
    """
    rows = []
    for name, res in results.items():
        m = compute_metrics(res["returns"], res.get("benchmark_ret"))
        m["Strategy"] = name
        rows.append(m)
    df = pd.DataFrame(rows).set_index("Strategy")
    return df[["Ann_Return","Ann_Vol","Sharpe","Sortino","Calmar",
                "Max_Drawdown","Info_Ratio","Alpha","Beta"]].round(4)
