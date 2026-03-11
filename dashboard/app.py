"""
dashboard/app.py — Streamlit dashboard for the Quant Factor Engine.

Run:  streamlit run dashboard/app.py

Pages:
    1. Portfolio Overview    — weights, equity curve, live metrics
    2. Factor Analysis       — IC heatmap, factor returns, exposures
    3. Backtesting           — all strategies side-by-side, drawdowns
    4. Risk Dashboard        — VaR, CVaR, GARCH vol term structure
    5. Stress Testing        — crisis period P&L
    6. Optimization Explorer — interactive weight sliders
"""
import sys, os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="Quant Factor Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark theme helpers ────────────────────────────────────────────────────────
NAVY, BLUE, GREEN, RED = "#1B2A4A", "#2563EB", "#10B981", "#EF4444"

def card(title, value, delta=None, color=None):
    delta_html = f"<span style='color:{'#10B981' if delta and delta[0]!= '-' else '#EF4444'};font-size:13px'>{delta}</span>" if delta else ""
    c = color or BLUE
    st.markdown(f"""
    <div style='background:#1e2533;padding:16px 20px;border-radius:10px;
                border-left:4px solid {c};margin-bottom:8px'>
        <div style='color:#9ca3af;font-size:12px;font-weight:600;
                    text-transform:uppercase;letter-spacing:1px'>{title}</div>
        <div style='color:#f1f5f9;font-size:26px;font-weight:700;margin-top:4px'>{value}</div>
        {delta_html}
    </div>""", unsafe_allow_html=True)

def section(title):
    st.markdown(f"""
    <div style='margin:24px 0 12px 0;padding-bottom:8px;
                border-bottom:2px solid {BLUE}'>
        <span style='color:#f1f5f9;font-size:18px;font-weight:700;
                    letter-spacing:0.5px'>{title}</span>
    </div>""", unsafe_allow_html=True)

# ── Load / run pipeline ───────────────────────────────────────────────────────
@st.cache_data(show_spinner="Running quant pipeline...")
def load_results(method, tickers_str):
    from pipeline import run
    tickers = tickers_str.split(",")
    return run(method=method, tickers=tickers, save=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"<h2 style='color:{BLUE}'>⚡ Quant Factor Engine</h2>", unsafe_allow_html=True)
    st.caption("Portfolio construction · Factor alpha · Risk")
    st.divider()

    method = st.selectbox("Optimization Method", [
        "max_sharpe", "min_vol", "risk_parity",
        "black_litterman", "equal_weight"
    ], index=0)

    default_tickers = ",".join(["AAPL","MSFT","NVDA","AMZN","GOOGL","JPM","GS","BAC","SPY","QQQ","XOM","JNJ"])
    tickers_input = st.text_input("Tickers (comma-separated)", value=default_tickers)

    run_btn = st.button("▶  Run Analysis", type="primary", use_container_width=True)
    st.divider()
    page = st.radio("Navigate", [
        "📊 Portfolio Overview",
        "🔬 Factor Analysis",
        "🔁 Backtesting",
        "🛡️ Risk Dashboard",
        "💥 Stress Testing",
    ])

st.markdown(f"<h1 style='color:{BLUE};margin-bottom:0'>Quant Factor Investing Engine</h1>",
            unsafe_allow_html=True)
st.caption("Factor alpha · Modern Portfolio Theory · Black-Litterman · Walk-forward backtesting")

try:
    results = load_results(method, tickers_input.replace(" ", ""))
except Exception as e:
    st.error(f"Pipeline error: {e}")
    st.info("Make sure dependencies are installed: `pip install -r requirements.txt`")
    st.stop()

prices   = results["prices"]
returns  = results["returns"]
factors  = results["factors"]
ic_stats = results["ic_stats"]
weights  = results["weights"]
bt       = results["backtest"]
all_bt   = results["all_results"]
perf     = results["performance"]
risk     = results["risk"]

tickers = prices.columns.tolist()

# ══════════════════════════════════════════════════════════════════════════════
if "Portfolio Overview" in page:
    section("Current Portfolio Weights")
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = go.Figure(go.Bar(
            x=weights.index, y=weights.values * 100,
            marker_color=[BLUE if w > 0.15 else GREEN for w in weights.values],
            text=[f"{w:.1%}" for w in weights.values], textposition="outside"
        ))
        fig.update_layout(title=f"Weights — {method.replace('_',' ').title()}",
                            yaxis_title="Weight (%)", template="plotly_dark",
                            plot_bgcolor="#0f172a", paper_bgcolor="#0f172a", height=350)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = go.Figure(go.Pie(labels=weights.index, values=weights.values,
                                hole=0.45, marker_colors=px.colors.qualitative.Set2))
        fig.update_layout(title="Allocation Pie", template="plotly_dark",
                            paper_bgcolor="#0f172a", height=350)
        st.plotly_chart(fig, use_container_width=True)

    section("Performance Metrics")
    cols = st.columns(6)
    metrics_display = [
        ("Ann. Return", f"{perf['Ann_Return']:.1%}", None, GREEN if perf['Ann_Return']>0 else RED),
        ("Ann. Vol",    f"{perf['Ann_Vol']:.1%}",    None, BLUE),
        ("Sharpe",      f"{perf['Sharpe']:.3f}",      None, GREEN if perf['Sharpe']>1 else BLUE),
        ("Sortino",     f"{perf['Sortino']:.3f}",     None, BLUE),
        ("Max Drawdown",f"{perf['Max_Drawdown']:.1%}",None, RED),
        ("Calmar",      f"{perf['Calmar']:.3f}",      None, BLUE),
    ]
    for col, (title, val, delta, clr) in zip(cols, metrics_display):
        with col: card(title, val, delta, clr)

    section("Equity Curve")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bt["equity_curve"].index, y=bt["equity_curve"].values,
                                name=method.replace("_"," ").title(), line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=bt["benchmark_eq"].index, y=bt["benchmark_eq"].values,
                                name="SPY Benchmark", line=dict(color="#9ca3af", width=1.5, dash="dash")))
    fig.update_layout(title="Portfolio vs Benchmark (Walk-forward, net of costs)",
                        yaxis_title="Growth of $1", template="plotly_dark",
                        plot_bgcolor="#0f172a", paper_bgcolor="#0f172a", height=420)
    st.plotly_chart(fig, use_container_width=True)

    section("Drawdown")
    from backtesting.metrics import drawdown_series
    dd = drawdown_series(bt["returns"])
    fig = go.Figure(go.Scatter(x=dd.index, y=dd.values * 100,
                                fill="tozeroy", fillcolor="rgba(239,68,68,0.15)",
                                line=dict(color=RED, width=1.5), name="Drawdown"))
    fig.update_layout(title="Portfolio Drawdown (%)", yaxis_title="Drawdown (%)",
                        template="plotly_dark", plot_bgcolor="#0f172a",
                        paper_bgcolor="#0f172a", height=300)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
elif "Factor Analysis" in page:
    section("Factor Information Coefficient (IC)")
    if not ic_stats.empty:
        cols = st.columns(len(ic_stats))
        for i, (_, row) in enumerate(ic_stats.iterrows()):
            clr = GREEN if abs(row["ICIR"]) > 0.5 else (BLUE if abs(row["ICIR"]) > 0.3 else "#6b7280")
            with cols[min(i, len(cols)-1)]:
                card(row["Factor"][:12], f"{row['ICIR']:.3f}", f"IC={row['IC_Mean']:.4f}", clr)

        st.dataframe(ic_stats.style.background_gradient(subset=["ICIR"], cmap="RdYlGn"),
                        use_container_width=True)

    section("Factor Signal Heatmap (Latest)")
    factor_df = pd.DataFrame({k: v.iloc[-1] for k, v in factors.items()}).T
    factor_df = factor_df[tickers[:min(len(tickers), 10)]]
    fig = px.imshow(factor_df, color_continuous_scale="RdBu", text_auto=".2f",
                    title="Current Factor Z-Scores by Asset")
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0f172a", height=400)
    st.plotly_chart(fig, use_container_width=True)

    section("Individual Factor Returns")
    sel_factor = st.selectbox("Select factor", list(factors.keys()))
    fac_df = factors[sel_factor]
    top_n  = st.slider("Show top N assets", 3, min(10, len(tickers)), 5)
    fac_ret = fac_df.iloc[-252:][tickers[:top_n]]
    fig = px.line(fac_ret, title=f"{sel_factor} z-score — last 252 days",
                    color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0f172a",
                    plot_bgcolor="#0f172a", height=380)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
elif "Backtesting" in page:
    section("Strategy Comparison")
    if len(all_bt) > 1:
        from backtesting.metrics import compare_strategies
        comp = compare_strategies(all_bt)
        st.dataframe(comp.style.background_gradient(subset=["Sharpe","Ann_Return"], cmap="RdYlGn"),
                        use_container_width=True)

    section("Equity Curves — All Strategies")
    fig = go.Figure()
    colors_map = {"max_sharpe": BLUE, "min_vol": GREEN,
                    "risk_parity": "#F59E0B", "equal_weight": "#9ca3af",
                    "black_litterman": "#8B5CF6"}
    for name, res in all_bt.items():
        fig.add_trace(go.Scatter(x=res["equity_curve"].index,
                                    y=res["equity_curve"].values,
                                    name=name.replace("_"," ").title(),
                                    line=dict(color=colors_map.get(name, BLUE), width=1.8)))
    if "benchmark_eq" in bt:
        fig.add_trace(go.Scatter(x=bt["benchmark_eq"].index,
                                    y=bt["benchmark_eq"].values, name="Benchmark",
                                    line=dict(color="#4b5563", width=1.5, dash="dot")))
    fig.update_layout(title="Walk-forward equity curves (net of 10bps transaction costs)",
                        template="plotly_dark", plot_bgcolor="#0f172a",
                        paper_bgcolor="#0f172a", height=450)
    st.plotly_chart(fig, use_container_width=True)

    section("Portfolio Turnover")
    if bt.get("turnover"):
        fig = go.Figure(go.Bar(y=[t*100 for t in bt["turnover"]],
                                marker_color=BLUE, name="Turnover %"))
        fig.update_layout(title="Monthly Portfolio Turnover (%)", yaxis_title="%",
                            template="plotly_dark", plot_bgcolor="#0f172a",
                            paper_bgcolor="#0f172a", height=280)
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
elif "Risk Dashboard" in page:
    section("Value at Risk — All Methods (95%)")
    var_data = risk["VaR"]
    cols = st.columns(4)
    for col, (method_name, v) in zip(cols, var_data.items()):
        with col: card(f"VaR {method_name.replace('_',' ').title()}", f"{v:.2%}", color=RED)

    c1, c2 = st.columns(2)
    with c1:
        section("CVaR (Expected Shortfall)")
        for m, v in risk["CVaR"].items():
            card(f"CVaR {m.title()}", f"{v:.2%}", color=RED)
    with c2:
        section("Monte Carlo Stats")
        mc = risk["Monte_Carlo"]
        card("Prob(Loss)", f"{mc['prob_loss']:.1%}", color=RED)
        card("MC Mean Return", f"{mc['dist_mean']:.3%}", color=BLUE)
        card("MC Std", f"{mc['dist_std']:.3%}", color=BLUE)

    section("GARCH Volatility Forecast (30-day)")
    garch = risk["GARCH"]
    days  = list(range(1, len(garch["30d_forecast"]) + 1))
    fig   = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=[v * 100 for v in garch["30d_forecast"]],
                            mode="lines+markers", line=dict(color=BLUE),
                            name="Forecast Vol (%)"))
    fig.add_hline(y=garch["long_run_vol_ann"] * 100, line_dash="dash",
                    line_color="#9ca3af", annotation_text="Long-run Vol")
    fig.add_hline(y=garch["current_vol_ann"] * 100, line_dash="dot",
                    line_color=GREEN, annotation_text="Current Vol")
    fig.update_layout(title=f"GARCH(1,1) Vol Forecast — persistence={garch['persistence']:.3f}",
                            yaxis_title="Annualised Vol (%)", template="plotly_dark",
                        plot_bgcolor="#0f172a", paper_bgcolor="#0f172a", height=350)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1: card("Current Vol", f"{garch['current_vol_ann']:.1%}", color=RED)
    with col2: card("Long-run Vol", f"{garch['long_run_vol_ann']:.1%}", color=BLUE)
    with col3: card("Persistence α+β", f"{garch['persistence']:.4f}", color=BLUE)

# ══════════════════════════════════════════════════════════════════════════════
elif "Stress Testing" in page:
    section("Historical Stress Tests")
    if risk.get("Stress_Tests"):
        df = pd.DataFrame(risk["Stress_Tests"])
        if not df.empty:
            cols_show = [c for c in ["Scenario","Period","Return","MaxDD","BM_Return","Excess","Days"]
                        if c in df.columns]
            def color_return(val):
                if isinstance(val, float):
                    c = "#10B981" if val > 0 else "#EF4444"
                    return f"color: {c}"
                return ""
            st.dataframe(df[cols_show].style.applymap(color_return,
                            subset=[c for c in ["Return","MaxDD","Excess"] if c in cols_show]),
                            use_container_width=True)

    section("Crisis Period Equity Curves")
    crises = {
        "GFC 2008":       ("2008-06-01", "2009-06-01"),
        "COVID 2020":     ("2020-01-01", "2020-06-01"),
        "Rate Hike 2022": ("2022-01-01", "2022-12-31"),
    }
    sel = st.selectbox("Select crisis", list(crises.keys()))
    s, e = crises[sel]
    period_ret = bt["returns"].loc[s:e]
    if len(period_ret) > 5:
        eq_crisis = (1 + period_ret).cumprod()
        bm_crisis = (1 + bt["benchmark_ret"].loc[s:e]).cumprod()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eq_crisis.index, y=eq_crisis.values,
                                    name="Portfolio", line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=bm_crisis.index, y=bm_crisis.values,
                                    name="Benchmark", line=dict(color="#9ca3af", dash="dash")))
        fig.update_layout(title=f"Portfolio vs Benchmark — {sel}",
                            yaxis_title="Growth of $1", template="plotly_dark",
                            plot_bgcolor="#0f172a", paper_bgcolor="#0f172a", height=380)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"Insufficient data for {sel} — try different date range in config.yaml")

st.divider()
st.caption("Built with Python · scikit-learn · scipy · Streamlit · Plotly  |  "
            "Factors: Momentum · Reversal · Vol · Mean-Reversion · Trend · Quality · Carry  |  "
            "Optimizers: Max-Sharpe · Min-Vol · Risk Parity · Black-Litterman")
