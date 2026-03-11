"""
factors/engine.py
Classic quant alpha factors used by systematic hedge funds.

Each factor produces a cross-sectional signal (z-score) for each asset
at each point in time. Positive z-score = long signal, negative = short.

Factors implemented:
    MOMENTUM_12M   12-month price momentum (Jegadeesh & Titman 1993)
    MOMENTUM_3M    3-month momentum
    MOMENTUM_1M    Short-term reversal (1-month, usually negative signal)
    VOLATILITY     Low-vol anomaly: lower vol = better risk-adjusted returns
    MEAN_REVERSION Short-term mean reversion z-score
    VALUE          Price vs 200-day MA (trend following proxy)
    QUALITY        Sharpe ratio quality factor (high consistency = buy)
    SIZE           Log market cap proxy (anti-size effect)

Information Coefficient (IC):
    IC = rank correlation between factor and forward 1-month return
    Good factor: |IC| > 0.05, ICIR > 0.5
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_logger, load_config

log    = get_logger()
CONFIG = load_config()


def _zscore_cross_section(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score: subtract mean, divide by std, row by row."""
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)


def factor_momentum(prices: pd.DataFrame, window: int = 252,
                    skip_last: int = 21) -> pd.DataFrame:
    """
    12-month momentum skipping the last month (standard implementation).
    skip_last avoids the short-term reversal effect contaminating the signal.
    """
    ret = prices.shift(skip_last) / prices.shift(window) - 1
    return _zscore_cross_section(ret).dropna(how="all")


def factor_short_term_reversal(prices: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """1-month reversal: recent losers tend to outperform (DeBondt & Thaler)."""
    ret = prices / prices.shift(window) - 1
    return _zscore_cross_section(-ret).dropna(how="all")  # note: negated


def factor_volatility(returns: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """
    Low-volatility anomaly (Baker et al.): lower vol stocks outperform
    on a risk-adjusted basis. Signal = negative of rolling volatility.
    """
    vol = returns.rolling(window).std() * np.sqrt(252)
    return _zscore_cross_section(-vol).dropna(how="all")  # negated: low vol = positive signal


def factor_mean_reversion(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Short-term mean reversion: z-score of price relative to its
    rolling mean and standard deviation (pairs-trading style).
    """
    ma  = prices.rolling(window).mean()
    std = prices.rolling(window).std()
    z   = (prices - ma) / std.replace(0, np.nan)
    return _zscore_cross_section(-z).dropna(how="all")  # negated: oversold = buy


def factor_trend(prices: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.DataFrame:
    """
    Trend-following: price relative to moving average crossover signal.
    MA crossover used by systematic CTAs globally.
    """
    signal = prices.rolling(fast).mean() / prices.rolling(slow).mean() - 1
    return _zscore_cross_section(signal).dropna(how="all")


def factor_quality(returns: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """
    Quality factor: rolling Sharpe ratio.
    High Sharpe = consistently good risk-adjusted returns = quality signal.
    """
    mu    = returns.rolling(window).mean() * 252
    sigma = returns.rolling(window).std()  * np.sqrt(252)
    sharpe = mu / sigma.replace(0, np.nan)
    return _zscore_cross_section(sharpe).dropna(how="all")


def factor_carry(returns: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """
    Carry / income proxy: rolling annualised return as a yield estimate.
    Adapted from FX carry concept for equities.
    """
    carry = returns.rolling(window).mean() * 252
    return _zscore_cross_section(carry).dropna(how="all")


def build_all_factors(prices: pd.DataFrame,
                        returns: pd.DataFrame) -> dict:
    """Compute all factors and return as a dict of DataFrames."""
    log.info("Building factor signals...")
    factors = {
        "momentum_12m":     factor_momentum(prices, 252, 21),
        "momentum_3m":      factor_momentum(prices, 63,  5),
        "reversal_1m":      factor_short_term_reversal(prices, 21),
        "volatility":       factor_volatility(returns, 63),
        "mean_reversion":   factor_mean_reversion(prices, 20),
        "trend":            factor_trend(prices, 50, 200),
        "quality":          factor_quality(returns, 252),
        "carry":            factor_carry(returns, 63),
    }
    for name, df in factors.items():
        log.info(f"  {name:<20} shape={df.shape}  non-null={df.notna().sum().sum()}")
    return factors


def compute_ic(factor: pd.DataFrame, forward_returns: pd.DataFrame,
                horizon: int = 21) -> pd.Series:
    """
    Information Coefficient: Spearman rank correlation between
    factor signal today and forward returns over the next `horizon` days.

    This is how quant shops validate whether a factor actually has
    predictive power — IC > 0.05 is considered meaningful.
    """
    fwd  = forward_returns.rolling(horizon).sum().shift(-horizon)
    ics  = []
    dates = factor.index.intersection(fwd.index)
    for dt in dates:
        f_row = factor.loc[dt].dropna()
        r_row = fwd.loc[dt].dropna()
        common = f_row.index.intersection(r_row.index)
        if len(common) < 4:
            continue
        ic, _ = spearmanr(f_row[common], r_row[common])
        ics.append((dt, ic))
    if not ics:
        return pd.Series(dtype=float)
    idx, vals = zip(*ics)
    return pd.Series(vals, index=idx, name=factor.columns.name or "IC")


def compute_ic_stats(factors: dict, returns: pd.DataFrame,
                    horizon: int = 21) -> pd.DataFrame:
    """
    Compute IC and ICIR (IC / std(IC)) for all factors.
    ICIR > 0.5 = signal worth trading.
    """
    rows = []
    for name, fac in factors.items():
        ic_series = compute_ic(fac, returns, horizon)
        if len(ic_series) < 10:
            continue
        ic_mean = ic_series.mean()
        ic_std  = ic_series.std()
        icir    = ic_mean / ic_std if ic_std > 0 else 0
        ic_pos  = (ic_series > 0).mean()
        rows.append({
            "Factor":   name,
            "IC_Mean":  round(ic_mean, 4),
            "IC_Std":   round(ic_std,  4),
            "ICIR":     round(icir,    4),
            "IC_Pos%":  round(ic_pos * 100, 1),
            "N":        len(ic_series),
            "Signal":   "STRONG" if abs(icir) > 0.5 else
                        "MEDIUM" if abs(icir) > 0.3 else "WEAK",
        })
        log.info(f"  {name:<20} IC={ic_mean:+.4f}  ICIR={icir:+.4f}  [{rows[-1]['Signal']}]")
    return pd.DataFrame(rows).sort_values("ICIR", key=abs, ascending=False)


def build_composite_signal(factors: dict, ic_stats: pd.DataFrame,
                            min_icir: float = 0.0) -> pd.DataFrame:
    """
    Combine factors into a single composite signal using ICIR-weighting.
    Better factors (higher |ICIR|) receive higher weight.
    This is the alpha combination step used by quant research desks.
    """
    icir_map = ic_stats.set_index("Factor")["ICIR"].to_dict()
    selected = {k: v for k, v in factors.items()
                if abs(icir_map.get(k, 0)) >= min_icir}

    if not selected:
        selected = factors  # fallback: equal weight all

    # ICIR-weighted combination
    weights = {k: abs(icir_map.get(k, 0.1)) for k in selected}
    total   = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}

    log.info(f"Composite signal: {len(selected)} factors, weights:")
    for k, w in sorted(weights.items(), key=lambda x: -x[1]):
        log.info(f"  {k:<22} {w:.3f}")

    # Align all factor DataFrames to common index/columns
    all_idx  = sorted(set.intersection(*[set(f.index) for f in selected.values()]))
    all_cols = sorted(set.intersection(*[set(f.columns) for f in selected.values()]))

    composite = sum(
        selected[k].loc[all_idx, all_cols].fillna(0) * w
        for k, w in weights.items()
    )
    return _zscore_cross_section(pd.DataFrame(composite,
                                                index=all_idx, columns=all_cols))
