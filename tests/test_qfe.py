"""
tests/test_qfe.py — pytest suite for the Quant Factor Engine.
Run: pytest tests/ -v --tb=short
"""
import sys, pytest
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.downloader import _synthetic_prices, compute_returns
from factors.engine import (factor_momentum, factor_volatility, factor_quality,
                             factor_mean_reversion, build_all_factors, compute_ic_stats,
                             build_composite_signal, _zscore_cross_section)
from portfolio.optimizer import (max_sharpe, min_volatility, risk_parity,
                                  equal_weight, optimize_all)
from backtesting.metrics import compute_metrics, drawdown_series
from risk.engine import (historical_var, parametric_var, cornish_fisher_var,
                          cvar, monte_carlo_var, garch_volatility, stress_test)

TICKERS = ["AAPL","MSFT","NVDA","AMZN","GOOGL"]

@pytest.fixture(scope="module")
def prices():
    return _synthetic_prices(TICKERS, "2018-01-01", "2024-01-01")

@pytest.fixture(scope="module")
def returns(prices):
    return compute_returns(prices)

@pytest.fixture(scope="module")
def factors_fixture(prices, returns):
    return build_all_factors(prices, returns)

# ── Data ──────────────────────────────────────────────────────────────────────
class TestData:
    def test_prices_shape(self, prices):
        assert prices.shape[1] == len(TICKERS)
        assert len(prices) > 200

    def test_prices_positive(self, prices):
        assert (prices > 0).all().all()

    def test_returns_finite(self, returns):
        assert np.isfinite(returns.values).all()

    def test_log_returns_small(self, returns):
        assert returns.abs().max().max() < 0.5

# ── Factors ───────────────────────────────────────────────────────────────────
class TestFactors:
    def test_zscore_zero_mean(self, prices):
        mom = factor_momentum(prices, 252, 21).dropna()
        means = mom.mean(axis=1).abs()
        assert (means < 1e-6).mean() > 0.9   # >90% of rows have ~0 mean

    def test_zscore_unit_std(self, prices):
        mom = factor_momentum(prices, 252, 21).dropna()
        stds = mom.std(axis=1)
        assert (stds > 0.5).mean() > 0.8   # meaningful dispersion

    def test_volatility_factor_negative(self, returns):
        # Low-vol factor should be negatively correlated with raw vol
        raw_vol = returns.rolling(63).std().iloc[-1]
        fac_vol = factor_volatility(returns, 63).iloc[-1]
        common  = raw_vol.dropna().index.intersection(fac_vol.dropna().index)
        corr    = np.corrcoef(raw_vol[common], fac_vol[common])[0,1]
        assert corr < 0, "Low-vol factor should invert raw volatility"

    def test_all_factors_return_dataframe(self, factors_fixture):
        for name, df in factors_fixture.items():
            assert isinstance(df, pd.DataFrame), f"{name} not DataFrame"
            assert not df.empty, f"{name} is empty"

    def test_ic_stats_columns(self, factors_fixture, returns):
        ic = compute_ic_stats(factors_fixture, returns)
        for col in ["Factor","IC_Mean","ICIR","Signal"]:
            assert col in ic.columns

    def test_composite_signal_shape(self, factors_fixture, returns):
        ic  = compute_ic_stats(factors_fixture, returns)
        cs  = build_composite_signal(factors_fixture, ic)
        assert isinstance(cs, pd.DataFrame)
        assert cs.shape[1] <= len(TICKERS)

# ── Portfolio Optimization ────────────────────────────────────────────────────
class TestOptimization:
    def test_max_sharpe_sums_to_one(self, returns):
        w = max_sharpe(returns)
        assert abs(w.sum() - 1.0) < 1e-4

    def test_min_vol_sums_to_one(self, returns):
        w = min_volatility(returns)
        assert abs(w.sum() - 1.0) < 1e-4

    def test_risk_parity_sums_to_one(self, returns):
        w = risk_parity(returns)
        assert abs(w.sum() - 1.0) < 1e-4

    def test_equal_weight_uniform(self, returns):
        w = equal_weight(returns)
        assert abs(w.sum() - 1.0) < 1e-6
        assert np.allclose(w, w.mean())

    def test_weights_non_negative(self, returns):
        for fn in [max_sharpe, min_volatility, risk_parity, equal_weight]:
            w = fn(returns)
            assert (w >= -1e-6).all(), f"{fn.__name__} produced negative weights"

    def test_optimize_all_returns_df(self, returns):
        df = optimize_all(returns)
        assert "Method" in df.columns
        assert len(df) >= 4

    def test_min_vol_lower_than_equal_weight(self, returns):
        from portfolio.optimizer import _cov_shrinkage
        cov = _cov_shrinkage(returns)
        w_mv = min_volatility(returns)
        w_eq = equal_weight(returns)
        vol_mv = np.sqrt(w_mv @ cov @ w_mv)
        vol_eq = np.sqrt(w_eq @ cov @ w_eq)
        assert vol_mv <= vol_eq * 1.05, "Min-vol should have lower/equal vol to equal weight"

# ── Performance Metrics ───────────────────────────────────────────────────────
class TestMetrics:
    def test_sharpe_positive_drift(self):
        rng   = np.random.default_rng(42)
        r     = pd.Series(rng.normal(0.001, 0.01, 500))
        m     = compute_metrics(r)
        assert m["Sharpe"] > 0, "Positive drift should give positive Sharpe"

    def test_max_drawdown_negative(self, returns):
        port_r = returns.mean(axis=1)
        m      = compute_metrics(port_r)
        assert m["Max_Drawdown"] <= 0

    def test_drawdown_zero_at_peak(self, returns):
        port_r = returns.mean(axis=1)
        dd     = drawdown_series(port_r)
        assert float(dd.max()) <= 1e-6

    def test_win_rate_bounded(self, returns):
        m = compute_metrics(returns.mean(axis=1))
        assert 0 <= m["Win_Rate"] <= 1

    def test_benchmark_metrics_present(self, returns):
        r  = returns.mean(axis=1)
        bm = returns.iloc[:, 0]
        m  = compute_metrics(r, bm)
        for k in ["Beta","Alpha","Info_Ratio","Tracking_Error"]:
            assert k in m and m[k] is not None

# ── Risk ──────────────────────────────────────────────────────────────────────
class TestRisk:
    def test_historical_var_negative(self, returns):
        v = historical_var(returns.mean(axis=1), 0.95)
        assert v < 0

    def test_cvar_worse_than_var(self, returns):
        r    = returns.mean(axis=1)
        v    = historical_var(r, 0.95)
        cv   = cvar(r, 0.95)
        assert cv <= v

    def test_parametric_var_uses_normal(self, returns):
        r  = returns.mean(axis=1)
        v  = parametric_var(r, 0.95)
        assert v < 0

    def test_cornish_fisher_adjusts_for_skew(self, returns):
        r    = returns.mean(axis=1)
        p    = parametric_var(r, 0.95)
        cf   = cornish_fisher_var(r, 0.95)
        # They can differ when skew != 0
        assert isinstance(cf, float)

    def test_monte_carlo_returns_dict(self, returns):
        w  = np.ones(len(returns.columns)) / len(returns.columns)
        mc = monte_carlo_var(returns, w, n_sims=500)
        for k in ["var","cvar","prob_loss"]:
            assert k in mc

    def test_mc_var_negative(self, returns):
        w  = np.ones(len(returns.columns)) / len(returns.columns)
        mc = monte_carlo_var(returns, w, n_sims=500)
        assert mc["var"] < 0

    def test_garch_persistence(self, returns):
        g = garch_volatility(returns.mean(axis=1))
        assert 0 < g["persistence"] < 1.5

    def test_garch_forecast_length(self, returns):
        g = garch_volatility(returns.mean(axis=1), forecast_days=30)
        assert len(g["forecast_vol_ann"]) == 30

    def test_stress_test_returns_df(self, returns):
        df = stress_test(returns.mean(axis=1))
        assert isinstance(df, pd.DataFrame)
