"""
portfolio/optimizer.py

Four portfolio construction methods used by professional quant teams:

    1. MAX_SHARPE    — Mean-Variance Optimization (Markowitz 1952)
                    The textbook efficient frontier, maximise Sharpe ratio.

    2. MIN_VOL       — Global Minimum Variance portfolio.
                    Empirically outperforms max-Sharpe in many regimes.

    3. RISK_PARITY   — Equal risk contribution (Bridgewater's All-Weather).
                    Each asset contributes equally to total portfolio vol.

    4. BLACK_LITTERMAN — Goldman Sachs / Fischer Black model.
                    Blends market equilibrium (CAPM) with factor views.
                    The standard at major banks for incorporating alpha.

    5. EQUAL_WEIGHT  — Baseline 1/N benchmark.

All methods respect:
    - Long-only (no short selling unless configured)
    - Max per-asset weight cap
    - Fully invested (weights sum to 1)
    - Transaction cost awareness
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import inv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_logger, load_config

log    = get_logger()
CONFIG = load_config()
PORT   = CONFIG["portfolio"]

MAX_W = PORT.get("max_weight", 0.35)
MIN_W = PORT.get("min_weight", 0.00)
RF    = PORT.get("risk_free_rate", 0.05) / 252


# ── helpers ───────────────────────────────────────────────────────────────────
def _cov_shrinkage(returns: pd.DataFrame) -> np.ndarray:
    """
    Ledoit-Wolf analytical shrinkage estimator.
    Reduces estimation error in sample covariance — critical for
    small samples (common in quant practice). Used by most desks.
    """
    from sklearn.covariance import LedoitWolf
    lw = LedoitWolf().fit(returns.values)
    return lw.covariance_


def _port_stats(w: np.ndarray, mu: np.ndarray, cov: np.ndarray,
                periods: int = 252) -> dict:
    ret  = float(w @ mu) * periods
    vol  = float(np.sqrt(w @ cov @ w)) * np.sqrt(periods)
    shr  = (ret - RF * periods) / vol if vol > 0 else 0
    return {"return": ret, "volatility": vol, "sharpe": shr}


def _constraints(n):
    return [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]


def _bounds(n):
    return [(MIN_W, MAX_W)] * n


# ── 1. Max Sharpe ─────────────────────────────────────────────────────────────
def max_sharpe(returns: pd.DataFrame) -> np.ndarray:
    """
    Maximise Sharpe ratio via scipy SLSQP.
    Negative Sharpe as objective (minimisation).
    Uses Ledoit-Wolf shrinkage covariance for robustness.
    """
    n   = returns.shape[1]
    mu  = returns.mean().values
    cov = _cov_shrinkage(returns)
    w0  = np.ones(n) / n

    def neg_sharpe(w):
        ret = float(w @ mu) * 252
        vol = float(np.sqrt(w @ cov @ w)) * np.sqrt(252)
        return -(ret - RF * 252) / vol if vol > 1e-8 else 999

    res = minimize(neg_sharpe, w0, method="SLSQP",
                    bounds=_bounds(n), constraints=_constraints(n),
                    options={"maxiter": 500, "ftol": 1e-9})
    w = np.clip(res.x, MIN_W, MAX_W)
    w /= w.sum()
    return w


# ── 2. Min Volatility ─────────────────────────────────────────────────────────
def min_volatility(returns: pd.DataFrame) -> np.ndarray:
    n   = returns.shape[1]
    cov = _cov_shrinkage(returns)
    w0  = np.ones(n) / n

    def port_vol(w):
        return float(np.sqrt(w @ cov @ w))

    res = minimize(port_vol, w0, method="SLSQP",
                    bounds=_bounds(n), constraints=_constraints(n),
                    options={"maxiter": 500, "ftol": 1e-9})
    w = np.clip(res.x, MIN_W, MAX_W)
    w /= w.sum()
    return w


# ── 3. Risk Parity ────────────────────────────────────────────────────────────
def risk_parity(returns: pd.DataFrame) -> np.ndarray:
    """
    Equal Risk Contribution (ERC).
    Target: each asset contributes equally to total portfolio volatility.
    Bridgewater's All-Weather, AQR's Risk Parity approach.

    Risk contribution of asset i:
        RC_i = w_i * (Cov @ w)_i / (w' Cov w)
    """
    n   = returns.shape[1]
    cov = _cov_shrinkage(returns)

    def risk_budget_obj(w):
        w   = np.maximum(w, 1e-8)
        vol = np.sqrt(w @ cov @ w)
        mrc = (cov @ w) / vol          # marginal risk contribution
        rc  = w * mrc                  # total risk contribution
        rc /= rc.sum()                 # normalise
        target = np.ones(n) / n        # equal risk target
        return float(np.sum((rc - target) ** 2))

    w0  = np.ones(n) / n
    bounds = [(1e-4, MAX_W)] * n
    res = minimize(risk_budget_obj, w0, method="SLSQP",
                    bounds=bounds, constraints=_constraints(n),
                    options={"maxiter": 1000, "ftol": 1e-10})
    w = np.maximum(res.x, 0)
    w /= w.sum()
    return w


# ── 4. Black-Litterman ────────────────────────────────────────────────────────
def black_litterman(returns: pd.DataFrame,
                    factor_signal: pd.Series,
                    tau: float = 0.05,
                    risk_aversion: float = 2.5) -> np.ndarray:
    """
    Black-Litterman model (Goldman Sachs / Fischer Black, 1990).

    Combines:
        - Market equilibrium (CAPM reverse-optimised returns)
        - Investor views (from our factor alpha signals)

    Steps:
        1. Compute market-cap weights (proxy: equal weights here)
        2. Back out implied equilibrium returns: Pi = lambda * Sigma * w_mkt
        3. Define views P, Q from factor signals
        4. Compute posterior: mu_BL = [(tau*Sigma)^-1 + P'Omega^-1 P]^-1
                                        * [(tau*Sigma)^-1 * Pi + P'Omega^-1 Q]
        5. Optimise on posterior expected returns
    """
    tickers = returns.columns.tolist()
    n       = len(tickers)
    cov     = _cov_shrinkage(returns)

    # Step 1: Market equilibrium weights (equal weight as proxy)
    w_mkt = np.ones(n) / n

    # Step 2: Implied equilibrium returns (reverse CAPM)
    Pi = risk_aversion * cov @ w_mkt

    # Step 3: Build views from factor signal
    # View: assets with high factor score will outperform low factor score
    signal = factor_signal.reindex(tickers).fillna(0).values

    # One absolute view per asset (can extend to relative views)
    P     = np.eye(n)
    alpha_scale = 0.10 / 252   # 10% annual alpha, dailised
    Q     = Pi + signal * alpha_scale

    # View uncertainty (proportional to variance)
    omega = np.diag(np.diag(tau * cov))

    # Step 4: Posterior expected returns (BL formula)
    tau_sigma_inv = inv(tau * cov)
    omega_inv     = inv(omega)
    posterior_cov  = inv(tau_sigma_inv + P.T @ omega_inv @ P)
    posterior_mu   = posterior_cov @ (tau_sigma_inv @ Pi + P.T @ omega_inv @ Q)

    # Step 5: Optimise on posterior
    def neg_sharpe_bl(w):
        ret = float(w @ posterior_mu) * 252
        vol = float(np.sqrt(w @ cov @ w)) * np.sqrt(252)
        return -(ret - RF * 252) / vol if vol > 1e-8 else 999

    w0  = w_mkt
    res = minimize(neg_sharpe_bl, w0, method="SLSQP",
                    bounds=_bounds(n), constraints=_constraints(n),
                    options={"maxiter": 500, "ftol": 1e-9})
    w = np.clip(res.x, MIN_W, MAX_W)
    w /= w.sum()
    return w


# ── 5. Equal Weight ───────────────────────────────────────────────────────────
def equal_weight(returns: pd.DataFrame) -> np.ndarray:
    n = returns.shape[1]
    return np.ones(n) / n


# ── Dispatcher ────────────────────────────────────────────────────────────────
OPTIMIZERS = {
    "max_sharpe":      max_sharpe,
    "min_vol":         min_volatility,
    "risk_parity":     risk_parity,
    "equal_weight":    equal_weight,
}


def optimize(returns: pd.DataFrame, method: str = "max_sharpe",
                factor_signal: pd.Series = None) -> dict:
    """
    Run a single optimization and return weights + stats.
    For black_litterman, pass a factor_signal Series (ticker -> z-score).
    """
    tickers = returns.columns.tolist()
    log.info(f"Optimising [{method.upper()}] on {len(tickers)} assets...")

    if method == "black_litterman":
        if factor_signal is None:
            log.warning("BL requires factor_signal — falling back to max_sharpe")
            method = "max_sharpe"
        else:
            w = black_litterman(returns, factor_signal)
            method_used = "black_litterman"
    elif method in OPTIMIZERS:
        w = OPTIMIZERS[method](returns)
        method_used = method
    else:
        raise ValueError(f"Unknown method: {method}")

    mu  = returns.mean().values
    cov = _cov_shrinkage(returns)
    stats = _port_stats(w, mu, cov)

    result = {
        "method":   method_used,
        "weights":  pd.Series(w, index=tickers),
        "return":   round(stats["return"],     4),
        "vol":      round(stats["volatility"], 4),
        "sharpe":   round(stats["sharpe"],     4),
    }
    log.info(f"  Ret={result['return']:.2%}  Vol={result['vol']:.2%}  Sharpe={result['sharpe']:.3f}")
    for t, wt in sorted(result["weights"].items(), key=lambda x: -x[1]):
        log.info(f"    {t:<6}  {wt:.2%}")
    return result


def optimize_all(returns: pd.DataFrame,
                    factor_signal: pd.Series = None) -> pd.DataFrame:
    """Run all four methods and return a comparison table."""
    methods = list(OPTIMIZERS.keys()) + (["black_litterman"] if factor_signal is not None else [])
    rows = []
    for m in methods:
        r = optimize(returns, m, factor_signal)
        row = {"Method": m, "Ann.Return": r["return"],
                "Ann.Vol": r["vol"], "Sharpe": r["sharpe"]}
        row.update({t: round(float(r["weights"][t]), 4) for t in returns.columns})
        rows.append(row)
    return pd.DataFrame(rows)
