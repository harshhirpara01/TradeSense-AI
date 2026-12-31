"""Dark-themed interactive Plotly chart builders for TradeSense AI."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

BG_COLOR = "#0B1120"
PANEL_COLOR = "#111827"
GRID_COLOR = "#1F2937"
TEXT_COLOR = "#E5E7EB"
BULL_COLOR = "#10B981"
BEAR_COLOR = "#EF4444"
ACCENT_BLUE = "#3B82F6"
ACCENT_AMBER = "#F59E0B"
ACCENT_PURPLE = "#A855F7"
ACCENT_CYAN = "#06B6D4"


def _apply_dark_layout(fig, title: str, height: int = 420) -> None:
    fig.update_layout(
        title=dict(text=title, x=0.01, y=0.98, font=dict(size=15, color=TEXT_COLOR)),
        template="plotly_dark",
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=PANEL_COLOR,
        font=dict(color=TEXT_COLOR, family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=48, r=24, t=72, b=64),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.08,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=TEXT_COLOR),
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)


def build_trading_chart(
    df,
    symbol: str,
    timeframe: str,
    show_emas: bool = True,
    show_bollinger: bool = True,
    show_sma: bool = False,
):
    """Build synchronized 3-panel Plotly chart: Candles + Overlays, RSI (14), MACD."""
    import plotly.graph_objects as go  # noqa: PLC0415
    from plotly.subplots import make_subplots  # noqa: PLC0415

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.58, 0.21, 0.21],
        subplot_titles=(f"{symbol} ({timeframe})", "RSI (14)", "MACD (12, 26, 9)"),
    )

    x_vals = df["timestamp"]
    fig.add_trace(
        go.Candlestick(
            x=x_vals,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=symbol,
            increasing_line_color=BULL_COLOR,
            decreasing_line_color=BEAR_COLOR,
        ),
        row=1,
        col=1,
    )

    if show_emas:
        for col, name, color in (
            ("ema_20", "EMA 20", ACCENT_CYAN),
            ("ema_50", "EMA 50", ACCENT_AMBER),
            ("ema_200", "EMA 200", ACCENT_PURPLE),
        ):
            if col in df.columns and df[col].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=df[col],
                        mode="lines",
                        name=name,
                        line=dict(color=color, width=1.4),
                    ),
                    row=1,
                    col=1,
                )

    if show_sma and "sma_20" in df.columns and df["sma_20"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df["sma_20"],
                mode="lines",
                name="SMA 20",
                line=dict(color="#94A3B8", width=1.2, dash="dash"),
            ),
            row=1,
            col=1,
        )

    if (
        show_bollinger
        and all(c in df.columns for c in ("bb_upper", "bb_lower"))
        and df["bb_upper"].notna().any()
    ):
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df["bb_upper"],
                mode="lines",
                name="BB Upper",
                line=dict(color="rgba(59,130,246,0.55)", width=1),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df["bb_lower"],
                mode="lines",
                name="BB Lower",
                line=dict(color="rgba(59,130,246,0.55)", width=1),
                fill="tonexty",
                fillcolor="rgba(59,130,246,0.08)",
            ),
            row=1,
            col=1,
        )

    # RSI Panel
    if "rsi_14" in df.columns and df["rsi_14"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=df["rsi_14"],
                mode="lines",
                name="RSI 14",
                line=dict(color=ACCENT_CYAN, width=1.5),
            ),
            row=2,
            col=1,
        )
        fig.add_hline(y=70, line_dash="dash", line_color=BEAR_COLOR, opacity=0.6, row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color=BULL_COLOR, opacity=0.6, row=2, col=1)
        fig.update_yaxes(range=[0, 100], row=2, col=1)

    # MACD Panel
    if all(c in df.columns for c in ("macd", "macd_signal", "macd_hist")):
        if df["macd_hist"].notna().any():
            hist_colors = [
                BULL_COLOR if (v is not None and v >= 0) else BEAR_COLOR
                for v in df["macd_hist"].fillna(0)
            ]
            fig.add_trace(
                go.Bar(
                    x=x_vals,
                    y=df["macd_hist"],
                    name="Histogram",
                    marker_color=hist_colors,
                    opacity=0.65,
                ),
                row=3,
                col=1,
            )
        if df["macd"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=df["macd"],
                    mode="lines",
                    name="MACD",
                    line=dict(color=ACCENT_BLUE, width=1.4),
                ),
                row=3,
                col=1,
            )
        if df["macd_signal"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=df["macd_signal"],
                    mode="lines",
                    name="Signal",
                    line=dict(color=ACCENT_AMBER, width=1.3),
                ),
                row=3,
                col=1,
            )

    _apply_dark_layout(fig, title=f"{symbol} • {timeframe} Technical Chart", height=740)
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def build_probability_bar_figure(probabilities: Dict[str, float], title: str):
    """Build horizontal probability bar chart for SELL / WAIT / BUY."""
    import plotly.graph_objects as go  # noqa: PLC0415

    labels = ["SELL", "WAIT", "BUY"]
    values = [round(float(probabilities.get(lbl, 0.0)) * 100.0, 2) for lbl in labels]
    colors = [BEAR_COLOR, ACCENT_AMBER, BULL_COLOR]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="auto",
        )
    )
    _apply_dark_layout(fig, title=title, height=220)
    fig.update_xaxes(range=[0, 100], title="Probability (%)")
    return fig


def build_confusion_matrix_figure(
    matrix: Sequence[Sequence[int]],
    labels: Sequence[str],
    title: str,
):
    """Build Plotly heatmap for classifier confusion matrix."""
    import plotly.graph_objects as go  # noqa: PLC0415

    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=list(labels),
            y=list(labels),
            colorscale="Blues",
            text=matrix,
            texttemplate="%{text}",
            showscale=True,
        )
    )
    _apply_dark_layout(fig, title=title, height=340)
    fig.update_xaxes(title="Predicted Label")
    fig.update_yaxes(title="Actual Label", autorange="reversed")
    return fig


def build_feature_importance_figure(items: List[Dict[str, Any]], title: str, top_n: int = 12):
    """Build horizontal bar chart of top ranked model feature importances."""
    import plotly.graph_objects as go  # noqa: PLC0415

    subset = list(reversed(items[:top_n]))
    fig = go.Figure(
        go.Bar(
            x=[float(i["importance"]) for i in subset],
            y=[str(i["feature"]) for i in subset],
            orientation="h",
            marker_color=ACCENT_BLUE,
        )
    )
    _apply_dark_layout(fig, title=title, height=340)
    fig.update_xaxes(title="Importance")
    return fig


def build_equity_curve_figure(strategies: List[Dict[str, Any]], title: str = "Equity Curve Comparison"):
    """Plot equity curves across backtested strategies."""
    import plotly.graph_objects as go  # noqa: PLC0415

    fig = go.Figure()
    palette = [ACCENT_CYAN, ACCENT_AMBER, BULL_COLOR, ACCENT_PURPLE]
    for idx, strat in enumerate(strategies):
        curve = strat.get("equity_curve") or []
        if not curve:
            continue
        fig.add_trace(
            go.Scatter(
                x=[pt["timestamp"] for pt in curve],
                y=[pt["equity"] for pt in curve],
                mode="lines",
                name=str(strat.get("strategy_name", f"Strategy {idx + 1}")),
                line=dict(color=palette[idx % len(palette)], width=2),
            )
        )
    _apply_dark_layout(fig, title=title, height=380)
    fig.update_yaxes(title="Account Equity")
    return fig
