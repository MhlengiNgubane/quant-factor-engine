"""
data/downloader.py
Downloads OHLCV price data via yfinance, caches to parquet.
Generates synthetic data if yfinance fails (for offline use).
"""
import numpy as np, pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import get_logger, load_config, timer, ensure_dirs

log    = get_logger()
CONFIG = load_config()
CACHE  = Path(__file__).parent.parent / "outputs" / "cache"

@timer
def download_prices(tickers=None, start=None, end=None, use_cache=True) -> pd.DataFrame:
    """
    Returns daily adjusted close prices as a DataFrame (date x ticker).
    Falls back to synthetic data if yfinance is unavailable or offline.
    """
    cfg     = CONFIG["universe"]
    tickers = tickers or cfg["tickers"]
    start   = start   or cfg["start_date"]
    end     = end     or cfg["end_date"]

    ensure_dirs(CACHE)
    cache_file = CACHE / f"prices_{'_'.join(sorted(tickers)[:3])}_{start[:4]}_{end[:4]}.parquet"

    if use_cache and cache_file.exists():
        log.info(f"Loading cached prices: {cache_file.name}")
        return pd.read_parquet(cache_file)

    try:
        import yfinance as yf
        log.info(f"Downloading {len(tickers)} tickers from Yahoo Finance...")
        frames = {}
        failed = []
        for t in tickers:
            try:
                df = yf.download(t, start=start, end=end,
                                auto_adjust=True, progress=False)
                if df is not None and not df.empty:
                    # Works for both old and new yfinance
                    if isinstance(df.columns, pd.MultiIndex):
                        close = df["Close"].iloc[:, 0]
                    else:
                        close = df["Close"]
                    frames[t] = close
                else:
                    failed.append(t)
            except Exception:
                failed.append(t)

        if failed:
            log.warning(f"Failed to download: {failed}")
        if not frames:
            raise ValueError("All tickers failed")

        prices = pd.DataFrame(frames)
        prices.index = pd.to_datetime(prices.index).tz_localize(None)
        prices = prices.dropna(how="all")
        prices.to_parquet(cache_file)
        log.info(f"Downloaded: {prices.shape}  cached to {cache_file.name}")
        return prices

    except Exception as e:
        log.warning(f"yfinance failed ({e}) — generating synthetic prices.")
        return _synthetic_prices(tickers, start, end)


def _synthetic_prices(tickers, start, end, seed=42):
    """
    Generates correlated geometric Brownian Motion price paths.
    Calibrated to realistic equity parameters.
    """
    rng   = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n     = len(dates)
    k     = len(tickers)

    # Realistic annualised parameters
    mu    = rng.uniform(0.06, 0.22, k)        # drift 6-22%
    sigma = rng.uniform(0.18, 0.45, k)        # vol  18-45%

    # Correlation structure (equities are correlated ~0.4-0.7)
    A = rng.standard_normal((k, k))
    corr = (A @ A.T)
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    corr = 0.5 * corr + 0.5 * np.eye(k)    # blend toward identity

    L       = np.linalg.cholesky(corr)
    dt      = 1 / 252
    z       = rng.standard_normal((n, k))
    shocks  = z @ L.T
    log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    prices  = 100 * np.exp(np.cumsum(log_ret, axis=0))

    df = pd.DataFrame(prices, index=dates, columns=tickers)
    log.info(f"Synthetic prices: {df.shape}  tickers={tickers}")
    return df


def compute_returns(prices: pd.DataFrame, method="log") -> pd.DataFrame:
    """Log or simple returns, drops the first NaN row."""
    if method == "log":
        return np.log(prices / prices.shift(1)).dropna()
    return prices.pct_change().dropna()
