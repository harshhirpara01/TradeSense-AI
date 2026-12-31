"""TradeSense AI - Professional Dark-Themed Streamlit Trading Dashboard.

Launch with:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable when launched via `streamlit run frontend/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from config.instruments import DEFAULT_TIMEFRAME, SUPPORTED_TIMEFRAMES, list_instruments
from config.settings import get_settings
from frontend.api_client import BackendAPIClient
from frontend.charts import (
    build_confusion_matrix_figure,
    build_equity_curve_figure,
    build_feature_importance_figure,
    build_probability_bar_figure,
    build_trading_chart,
)

settings = get_settings()

st.set_page_config(
    page_title="TradeSense AI • Multi-Pair Forex Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global dark background & crisp readable text */
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #0B1120;
        color: #F1F5F9;
    }
    header[data-testid="stHeader"] {
        background-color: #0B1120;
        color: #F1F5F9;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] * {
        color: #F1F5F9;
    }
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] small,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #CBD5E1 !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #334155 !important;
    }

    /* Headings, paragraphs, captions */
    h1, h2, h3, h4, h5, h6, p, label, span {
        color: #F1F5F9;
    }
    [data-testid="stCaptionContainer"] p {
        color: #CBD5E1 !important;
    }

    /* Inputs, selectboxes, buttons */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    .stTextInput input {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border-color: #334155 !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] svg {
        color: #F8FAFC !important;
        fill: #F8FAFC !important;
    }
    ul[role="listbox"] {
        background-color: #1E293B !important;
    }
    ul[role="listbox"] li {
        color: #F8FAFC !important;
    }
    .stButton > button {
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
        border: 1px solid #3B82F6 !important;
        font-weight: 600;
    }
    .stButton > button:hover {
        background-color: #2563EB !important;
    }

    /* Tabs */
    button[data-baseweb="tab"] p {
        color: #CBD5E1 !important;
        font-weight: 500;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #FFFFFF !important;
        font-weight: 700;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #3B82F6 !important;
    }

    /* KPI Metrics */
    [data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 12px 14px;
    }
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.85rem !important;
    }
    [data-testid="stMetricValue"] div,
    [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-size: 1.5rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricDelta"] {
        font-weight: 600 !important;
    }

    /* Alerts (warning/info/error) */
    [data-testid="stAlert"] {
        background-color: #1E293B !important;
        border: 1px solid #475569 !important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] div {
        color: #FDE68A !important;
    }

    /* Custom cards & badges */
    .ts-card {
        background: linear-gradient(145deg, #111827, #0F172A);
        border: 1px solid #1F2937;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .ts-badge-live {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.18);
        color: #34D399 !important;
        border: 1px solid rgba(16, 185, 129, 0.5);
        font-weight: 600;
        font-size: 0.78rem;
    }
    .ts-badge-stale {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background: rgba(245, 158, 11, 0.18);
        color: #FBBF24 !important;
        border: 1px solid rgba(245, 158, 11, 0.5);
        font-weight: 600;
        font-size: 0.78rem;
    }
    .ts-badge-error {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background: rgba(239, 68, 68, 0.18);
        color: #F87171 !important;
        border: 1px solid rgba(239, 68, 68, 0.5);
        font-weight: 600;
        font-size: 0.78rem;
    }
    .ts-signal-buy { color: #10B981 !important; font-size: 2rem; font-weight: 800; }
    .ts-signal-sell { color: #EF4444 !important; font-size: 2rem; font-weight: 800; }
    .ts-signal-wait { color: #F59E0B !important; font-size: 2rem; font-weight: 800; }
    .ts-subtle { color: #CBD5E1 !important; font-size: 0.82rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _status_badge_html(data_status: str, is_live: bool) -> str:
    if is_live and data_status == "LIVE":
        return '<span class="ts-badge-live">● LIVE FEED</span>'
    if data_status in {"QUOTA_EXHAUSTED", "PROVIDER_ERROR", "NO_DATA"}:
        return f'<span class="ts-badge-error">▲ {data_status.replace("_", " ")} (NOT LIVE)</span>'
    return f'<span class="ts-badge-stale">● {data_status.replace("_", " ")} (NOT LIVE)</span>'


def _signal_css(label: str) -> str:
    upper = (label or "WAIT").upper()
    if upper == "BUY":
        return "ts-signal-buy"
    if upper == "SELL":
        return "ts-signal-sell"
    return "ts-signal-wait"


def _fmt_price(value, decimals: int = 5) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{decimals}f}"


def main() -> None:
    instruments = list_instruments()
    symbol_options = [inst.symbol for inst in instruments]
    symbol_map = {inst.symbol: inst for inst in instruments}
    tf_options = list(SUPPORTED_TIMEFRAMES.keys())

    # ---- Sidebar Controls ----
    with st.sidebar:
        st.markdown("## TradeSense AI")
        st.caption("Multi-Pair Forex & Gold Prediction System")
        st.divider()

        selected_symbol = st.selectbox(
            "Currency Pair / Instrument",
            options=symbol_options,
            format_func=lambda s: f"{s}  —  {symbol_map[s].display_name}",
        )
        selected_tf = st.selectbox(
            "Timeframe",
            options=tf_options,
            index=tf_options.index(DEFAULT_TIMEFRAME),
            format_func=lambda t: SUPPORTED_TIMEFRAMES[t].label,
        )
        candle_count = st.slider("Candles Displayed", min_value=60, max_value=500, value=250, step=10)

        st.markdown("#### Chart Overlays")
        show_emas = st.checkbox("EMA 20 / 50 / 200", value=True)
        show_bb = st.checkbox("Bollinger Bands (20, 2)", value=True)
        show_sma = st.checkbox("SMA 20", value=False)

        st.divider()
        predict_clicked = st.button(
            "🚀 Predict (Auto-Train if Missing)",
            type="primary",
            use_container_width=True,
        )
        with st.expander("Training Options", expanded=False):
            force_retrain = st.checkbox("Force Retrain Models", value=False)
            run_bt_opt = st.checkbox("Also Run Backtest (3-fold)", value=False)
            lstm_epochs_opt = st.slider("LSTM Epochs", min_value=10, max_value=60, value=25, step=5)
            train_candles_opt = st.slider("Training Candles", min_value=400, max_value=2000, value=1000, step=100)

        backend_url = st.text_input("FastAPI Backend URL", value=settings.backend_url)
        force_refresh = st.button("↻ Refresh Market Data", use_container_width=True)
        st.caption(f"Auto-refresh interval configured: `{settings.dashboard_refresh_seconds}s`")

    client = BackendAPIClient(base_url=backend_url)
    inst = symbol_map[selected_symbol]
    pred_cache_key = f"{selected_symbol}:{selected_tf}"
    if "saved_predictions" not in st.session_state:
        st.session_state["saved_predictions"] = {}

    if predict_clicked:
        with st.spinner(
            f"Preparing {selected_symbol} ({selected_tf}): fetching data, auto-training missing models & predicting..."
        ):
            run_res = client.run_prediction(
                symbol=selected_symbol,
                timeframe=selected_tf,
                outputsize=train_candles_opt,
                lstm_epochs=lstm_epochs_opt,
                force_retrain=force_retrain,
                force_refresh_data=force_refresh,
                run_backtest=run_bt_opt,
            )
        if run_res.ok and run_res.data:
            st.session_state["saved_predictions"][pred_cache_key] = run_res.data
            if run_res.data.get("auto_trained"):
                st.success(
                    f"Trained & predicted {selected_symbol} ({selected_tf}) in "
                    f"{run_res.data.get('training_duration_seconds', 0):.1f}s!"
                )
            else:
                st.success(
                    f"Prediction ready for {selected_symbol} ({selected_tf}) using trained models "
                    f"({run_res.data.get('training_duration_seconds', 0):.1f}s)."
                )
        else:
            st.error(f"Auto-train & predict failed: {run_res.error}")

    # Header
    st.markdown(f"# {inst.symbol} · {inst.display_name}")
    health_res = client.get_health()
    if not health_res.ok:
        st.error(
            f"Cannot connect to FastAPI backend at `{backend_url}`: {health_res.error}\n\n"
            "Start it with: `uvicorn backend.main:app --host 127.0.0.1 --port 8000`"
        )
        return

    health = health_res.data or {}
    h_cols = st.columns(4)
    h_cols[0].caption(f"Provider: **{health.get('market_data_provider', 'unknown')}**")
    h_cols[1].caption(
        f"PostgreSQL: **{'Connected' if health.get('database_connected') else 'Offline (local mode)'}**"
    )
    h_cols[2].caption(f"API Min Remaining: **{health.get('rate_limit_remaining_minute', '—')}**")
    h_cols[3].caption(f"API Day Remaining: **{health.get('rate_limit_remaining_day', '—')}**")

    if not health.get("has_twelve_data_key"):
        st.warning(
            "TWELVE_DATA_API_KEY is not configured in `.env`. Live fetching is disabled until you add a key."
        )

    tab_overview, tab_predictions, tab_metrics, tab_history, tab_backtest = st.tabs(
        [
            "Market Overview & Chart",
            "AI Prediction Panel",
            "Model Performance",
            "Prediction History",
            "Backtesting",
        ]
    )

    # ---- Tab A/C: Market Overview & Interactive Chart ----
    with tab_overview:
        quote_res = client.get_quote(selected_symbol, force_refresh=force_refresh)
        candles_res = client.get_candles(
            selected_symbol,
            timeframe=selected_tf,
            outputsize=candle_count,
            include_indicators=True,
            force_refresh=force_refresh,
        )

        q_data = quote_res.data or {}
        quote = q_data.get("quote") or {}
        c_data = candles_res.data or {}

        status_str = q_data.get("data_status") or c_data.get("data_status") or "NO_DATA"
        is_live = bool(q_data.get("is_live")) if quote else bool(c_data.get("is_live"))
        st.markdown(_status_badge_html(status_str, is_live), unsafe_allow_html=True)

        if q_data.get("warning"):
            st.warning(q_data["warning"])
        elif c_data.get("warning"):
            st.warning(c_data["warning"])

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Latest Price", _fmt_price(quote.get("price"), inst.price_decimals))
        k2.metric("Daily High", _fmt_price(quote.get("high"), inst.price_decimals))
        k3.metric("Daily Low", _fmt_price(quote.get("low"), inst.price_decimals))
        pct_change = quote.get("percent_change")
        change = quote.get("change")
        delta_txt = f"{float(pct_change):+.2f}%" if pct_change is not None else None
        k4.metric(
            "Movement",
            f"{float(change):+.{inst.price_decimals}f}" if change is not None else "—",
            delta=delta_txt,
        )
        raw_ts = str(quote.get("timestamp") or c_data.get("last_candle_timestamp") or "")
        short_ts = raw_ts[5:16].replace("T", " ") + " UTC" if len(raw_ts) >= 16 else (raw_ts or "—")
        k5.metric("Last Updated", short_ts, help=raw_ts or None)

        candles = c_data.get("candles") or []
        if candles:
            df = pd.DataFrame(candles)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            fig = build_trading_chart(
                df,
                symbol=selected_symbol,
                timeframe=selected_tf,
                show_emas=show_emas,
                show_bollinger=show_bb,
                show_sma=show_sma,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(
                f"No OHLCV candles available yet for **{selected_symbol} ({selected_tf})**. "
                "Add your `TWELVE_DATA_API_KEY` and run `python -m services.collect_historical_data`."
            )

    # ---- Tab D: AI Prediction Panel ----
    with tab_predictions:
        cached_pred = st.session_state["saved_predictions"].get(pred_cache_key)
        if cached_pred is not None and not force_refresh:
            pred_res_ok = True
            p = cached_pred
            pred_res_error = None
        else:
            pred_res = client.get_prediction(selected_symbol, timeframe=selected_tf, force_refresh=force_refresh)
            pred_res_ok = pred_res.ok and pred_res.data is not None
            p = pred_res.data
            pred_res_error = pred_res.error
            if pred_res_ok:
                st.session_state["saved_predictions"][pred_cache_key] = p

        if not pred_res_ok or not p:
            st.error(f"Prediction unavailable: {pred_res_error}")
        else:
            # Show summary steps from last auto-train run if available
            if p.get("training_steps"):
                with st.expander(
                    f"Last Run Details ({p.get('training_duration_seconds', 0):.1f}s)",
                    expanded=bool(p.get("auto_trained")),
                ):
                    for step in p["training_steps"]:
                        st.write(f"✓ {step}")

            # Offer one-click training right inside the panel if any model is missing
            if p.get("agreement_status") == "MODELS_NOT_TRAINED" or any(
                p.get(k) is None for k in ("random_forest", "xgboost", "lstm")
            ):
                st.info(
                    f"One or more models are not yet trained for **{selected_symbol} ({selected_tf})**. "
                    "Click below to automatically collect data, train RF + XGBoost + LSTM, and show the BUY/SELL/WAIT prediction."
                )
                if st.button(
                    f"⚡ Train & Predict {selected_symbol} ({selected_tf}) Now",
                    type="primary",
                    key=f"panel_train_{pred_cache_key}",
                ):
                    with st.spinner(
                        f"Training RF, XGBoost & LSTM for {selected_symbol} ({selected_tf}) — this usually takes ~20–60s..."
                    ):
                        panel_run = client.run_prediction(
                            symbol=selected_symbol,
                            timeframe=selected_tf,
                            outputsize=train_candles_opt,
                            lstm_epochs=lstm_epochs_opt,
                            force_retrain=False,
                            force_refresh_data=False,
                            run_backtest=run_bt_opt,
                        )
                    if panel_run.ok and panel_run.data:
                        st.session_state["saved_predictions"][pred_cache_key] = panel_run.data
                        st.rerun()
                    else:
                        st.error(f"Auto-train & predict failed: {panel_run.error}")

            st.markdown(
                _status_badge_html(p.get("data_status", "NO_DATA"), bool(p.get("is_live_data"))),
                unsafe_allow_html=True,
            )
            for w in p.get("warnings") or []:
                st.warning(w)

            signal_label = p.get("final_signal_label", "WAIT")
            top_cols = st.columns([1.4, 1, 1, 1])
            with top_cols[0]:
                st.markdown(
                    f"""
                    <div class="ts-card">
                        <div class="ts-subtle">COMBINED AI SIGNAL</div>
                        <div class="{_signal_css(signal_label)}">{signal_label}</div>
                        <div class="ts-subtle">Agreement: <strong>{p.get("agreement_status")}</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            top_cols[1].metric("Current Price", _fmt_price(p.get("current_price"), inst.price_decimals))
            conf = p.get("combined_confidence")
            top_cols[2].metric("Model Confidence*", f"{conf * 100:.1f}%" if conf is not None else "—")
            lstm_info = p.get("lstm")
            top_cols[3].metric(
                "LSTM Next Close",
                _fmt_price(lstm_info.get("predicted_close"), inst.price_decimals) if lstm_info else "—",
                delta=(
                    f"{lstm_info.get('price_diff_pips'):+.1f} pips ({lstm_info.get('price_diff_pct'):+.3f}%)"
                    if lstm_info
                    else None
                ),
            )

            m_cols = st.columns(3)
            with m_cols[0]:
                rf = p.get("random_forest")
                st.markdown("#### Random Forest")
                if rf:
                    st.write(f"Signal: **{rf['signal_label']}** • Confidence: **{rf['confidence'] * 100:.1f}%**")
                    st.plotly_chart(
                        build_probability_bar_figure(rf["probabilities"], "RF Class Probabilities"),
                        use_container_width=True,
                    )
                else:
                    st.info("Random Forest model not trained for this pair/timeframe.")

            with m_cols[1]:
                xgb = p.get("xgboost")
                st.markdown("#### XGBoost")
                if xgb:
                    st.write(f"Signal: **{xgb['signal_label']}** • Confidence: **{xgb['confidence'] * 100:.1f}%**")
                    st.plotly_chart(
                        build_probability_bar_figure(xgb["probabilities"], "XGBoost Class Probabilities"),
                        use_container_width=True,
                    )
                else:
                    st.info("XGBoost model not trained for this pair/timeframe.")

            with m_cols[2]:
                st.markdown("#### LSTM Forecast")
                if lstm_info:
                    st.write(f"Implied Direction: **{lstm_info['implied_signal_label']}**")
                    st.write(f"Predicted Close: **{_fmt_price(lstm_info['predicted_close'], inst.price_decimals)}**")
                    st.write(f"Price Difference: **{lstm_info['price_diff']:+.{inst.price_decimals}f}** ({lstm_info['price_diff_pips']:+.1f} pips)")
                    st.write(f"Lookback Window: **{lstm_info['sequence_length']} candles**")
                else:
                    st.info("LSTM model not trained for this pair/timeframe.")

            st.caption(f"Prediction timestamp: `{p.get('prediction_timestamp')}` • *{p.get('disclaimer')}*")

    # ---- Tab E: Model Performance ----
    with tab_metrics:
        met_res = client.get_model_metrics(selected_symbol, timeframe=selected_tf)
        if not met_res.ok or not met_res.data:
            st.error(f"Metrics unavailable: {met_res.error}")
        else:
            m_data = met_res.data
            if m_data.get("warning"):
                st.info(m_data["warning"])

            cls_data = m_data.get("classifiers") or {}
            for key, label in (("random_forest", "Random Forest"), ("xgboost", "XGBoost")):
                entry = cls_data.get(key)
                if not entry:
                    continue
                metrics = entry.get("metrics") or entry
                st.markdown(f"### {label}")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{float(metrics.get('accuracy', 0)) * 100:.2f}%")
                c2.metric("Precision (macro)", f"{float(metrics.get('precision_macro', 0)) * 100:.2f}%")
                c3.metric("Recall (macro)", f"{float(metrics.get('recall_macro', 0)) * 100:.2f}%")
                c4.metric("F1 Score (macro)", f"{float(metrics.get('f1_macro', 0)) * 100:.2f}%")

                g1, g2 = st.columns(2)
                if metrics.get("confusion_matrix"):
                    cm_labels = metrics.get("confusion_matrix_labels") or ["SELL", "WAIT", "BUY"]
                    g1.plotly_chart(
                        build_confusion_matrix_figure(
                            metrics["confusion_matrix"], cm_labels, f"{label} Confusion Matrix"
                        ),
                        use_container_width=True,
                    )
                if entry.get("feature_importance"):
                    g2.plotly_chart(
                        build_feature_importance_figure(
                            entry["feature_importance"], f"{label} Feature Importance"
                        ),
                        use_container_width=True,
                    )

            lstm_data = m_data.get("lstm") or {}
            if lstm_data.get("metrics"):
                lm = lstm_data["metrics"]
                nb = lstm_data.get("naive_baseline_metrics") or {}
                st.markdown("### LSTM Price Forecaster")
                l1, l2, l3 = st.columns(3)
                l1.metric("MAE", f"{lm.get('mae', 0):.6f}", delta=f"Baseline: {nb.get('mae', 0):.6f}" if nb else None)
                l2.metric("MSE", f"{lm.get('mse', 0):.8f}")
                l3.metric("RMSE", f"{lm.get('rmse', 0):.6f}", delta=f"Baseline: {nb.get('rmse', 0):.6f}" if nb else None)

    # ---- Tab F: Prediction History ----
    with tab_history:
        hist_res = client.get_prediction_history(selected_symbol, timeframe=selected_tf, limit=100)
        if not hist_res.ok or not hist_res.data:
            st.error(f"Prediction history unavailable: {hist_res.error}")
        else:
            h = hist_res.data
            if h.get("warning"):
                st.info(h["warning"])
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Total Predictions", h.get("total_records", 0))
            s2.metric("Evaluated", h.get("evaluated_records", 0))
            s3.metric("Correct", h.get("correct_predictions", 0))
            acc = h.get("accuracy_rate")
            s4.metric("Realized Accuracy", f"{acc * 100:.2f}%" if acc is not None else "—")
            if h.get("records"):
                st.dataframe(pd.DataFrame(h["records"]), use_container_width=True)
            else:
                st.caption("No historical prediction records stored yet.")

    # ---- Tab G: Backtesting ----
    with tab_backtest:
        bt_res = client.get_backtest_results(selected_symbol, timeframe=selected_tf)
        if not bt_res.ok or not bt_res.data:
            st.error(f"Backtest results unavailable: {bt_res.error}")
        else:
            bt = bt_res.data
            if bt.get("warning"):
                st.info(bt["warning"])
            strategies = bt.get("results") or []
            if strategies:
                summary_rows = [
                    {
                        "Strategy": s.get("strategy_name"),
                        "Total Trades": s.get("total_trades"),
                        "Win Rate (%)": s.get("win_rate"),
                        "Net PnL": s.get("total_pnl"),
                        "Return (%)": s.get("return_pct"),
                        "Max Drawdown (%)": s.get("max_drawdown_pct"),
                        "Profit Factor": s.get("profit_factor"),
                        "Spread (pips)": s.get("spread_pips"),
                    }
                    for s in strategies
                ]
                st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
                st.plotly_chart(build_equity_curve_figure(strategies), use_container_width=True)
                st.caption("Backtest results are historical walk-forward simulations and do not guarantee future returns.")


if __name__ == "__main__":
    main()
