import json
from pathlib import Path

import numpy as np
from dash import html, dcc, Input, Output
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[3]
THRESHOLD_CURVES_PATH = ROOT / "models" / "saved" / "threshold_curves.json"

SIGNAL = "#C0392B"
NOBLE = "#1A6B5C"
ACCENT = "#D4A843"
TEXT = "#2C3E50"
MUTED = "#7F8C8D"
BG = "#F5F0E8"

THRESHOLDS = np.round(np.arange(0.50, 0.96, 0.01), 2)


def _load_threshold_curves() -> dict | None:
    if not THRESHOLD_CURVES_PATH.exists():
        return None
    with open(THRESHOLD_CURVES_PATH) as f:
        return json.load(f)


def _example_curves(thresholds: np.ndarray) -> dict:
    """Synthetic illustrative curves (used until real predictions are saved)."""
    t = thresholds
    precision = 1 - 0.35 * np.exp(-8 * (t - 0.5))
    recall = np.exp(-3.5 * (t - 0.5) ** 1.5)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    rejection = 1 - np.exp(-6 * (t - 0.5) ** 1.2)
    return {
        "precision": np.clip(precision, 0, 1),
        "recall": np.clip(recall, 0, 1),
        "f1": np.clip(f1, 0, 1),
        "rejection": np.clip(rejection, 0, 1),
    }


def _get_curves(mode: str) -> tuple[np.ndarray, dict, bool]:
    """Returns (thresholds, curves_dict, is_real)."""
    saved = _load_threshold_curves()
    if saved and mode in saved:
        t = np.array(saved["thresholds"])
        c = {k: np.array(v) for k, v in saved[mode].items()}
        return t, c, True
    return THRESHOLDS, _example_curves(THRESHOLDS), False


def _make_charts(threshold_val: float, mode: str = "catch_signal") -> go.Figure:
    thresholds, curves, _ = _get_curves(mode)
    idx = int(np.argmin(np.abs(thresholds - threshold_val)))

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["Precision", "Recall", "F1 Score", "Rejection Rate"],
        vertical_spacing=0.18,
        horizontal_spacing=0.1,
    )

    specs = [
        ("precision", 1, 1, NOBLE),
        ("recall",    1, 2, SIGNAL),
        ("f1",        2, 1, ACCENT),
        ("rejection", 2, 2, MUTED),
    ]

    for key, row, col, color in specs:
        y = curves[key]
        fig.add_trace(
            go.Scatter(
                x=thresholds.tolist(),
                y=y.tolist(),
                line={"color": color, "width": 2.5},
                showlegend=False,
            ),
            row=row, col=col,
        )
        fig.add_shape(
            type="line",
            x0=threshold_val, x1=threshold_val,
            y0=0, y1=1,
            line={"color": "#2C3E50", "width": 1.5, "dash": "dot"},
            row=row, col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=[threshold_val],
                y=[float(y[idx])],
                mode="markers",
                marker={"color": color, "size": 10, "symbol": "circle"},
                showlegend=False,
            ),
            row=row, col=col,
        )

    fig.update_layout(
        height=420,
        paper_bgcolor="white",
        plot_bgcolor=BG,
        margin={"t": 48, "b": 16, "l": 40, "r": 20},
        font={"color": TEXT, "size": 11},
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E8E0D0", range=[0.49, 0.96])
    fig.update_yaxes(showgrid=True, gridcolor="#E8E0D0", range=[-0.02, 1.05])
    return fig


def _summary_row(threshold_val: float, mode: str = "catch_signal") -> list:
    thresholds, curves, _ = _get_curves(mode)
    idx = int(np.argmin(np.abs(thresholds - threshold_val)))

    def stat(value: float, label: str) -> html.Div:
        return html.Div(
            className="threshold-stat",
            children=[
                html.Div(f"{value:.1%}", className="threshold-stat-value"),
                html.Div(label, className="threshold-stat-label"),
            ],
        )

    return [
        stat(float(curves["precision"][idx]), "Precision"),
        stat(float(curves["recall"][idx]),    "Recall"),
        stat(float(curves["f1"][idx]),        "F1"),
        stat(float(curves["rejection"][idx]), "Rejected"),
    ]


def layout():
    default_threshold = 0.75

    return html.Div(
        id="threshold",
        className="section-pad section-dark fade-in-section",
        children=[
            dbc.Container([
                html.H2("Confidence Threshold Tuning", className="section-title text-center"),
                html.P(
                    "Drag the slider to explore the precision–recall trade-off at different confidence thresholds.",
                    className="section-subtitle text-center",
                ),
                html.Div(
                    id="threshold-note",
                    style={"textAlign": "center", "fontSize": "0.78rem", "color": MUTED,
                           "fontStyle": "italic", "marginBottom": "12px"},
                ),

                # Mode selector
                dbc.Row([
                    dbc.Col([
                        dbc.RadioItems(
                            id="threshold-mode",
                            options=[
                                {"label": "Mode A — Catch Signal (remove invasive)", "value": "catch_signal"},
                                {"label": "Mode B — Pass Noble (protect native)",    "value": "pass_noble"},
                            ],
                            value="catch_signal",
                            inline=True,
                            style={"fontSize": "0.88rem"},
                            className="mb-3",
                        ),
                    ], md={"size": 10, "offset": 1}),
                ]),

                dbc.Row([
                    dbc.Col([
                        html.Label(
                            "Confidence Threshold",
                            style={"fontWeight": 600, "color": TEXT, "marginBottom": "8px"},
                        ),
                        dcc.Slider(
                            id="threshold-slider",
                            min=0.50,
                            max=0.95,
                            step=0.01,
                            value=default_threshold,
                            marks={v: f"{v:.2f}" for v in [0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95]},
                            tooltip={"placement": "bottom", "always_visible": True},
                        ),
                    ], md={"size": 8, "offset": 2}),
                ], className="mb-4"),

                dcc.Graph(
                    id="threshold-charts",
                    figure=_make_charts(default_threshold),
                    config={"displayModeBar": False},
                ),

                html.Div(id="threshold-summary", className="threshold-summary mt-3"),
            ]),
        ],
    )


def register_callbacks(app):
    @app.callback(
        Output("threshold-charts", "figure"),
        Output("threshold-summary", "children"),
        Output("threshold-note", "children"),
        Input("threshold-slider", "value"),
        Input("threshold-mode", "value"),
    )
    def update_threshold(threshold_val, mode):
        _, _, is_real = _get_curves(mode)
        note = "Real data from test set" if is_real else "Illustrative curves — train the model to see real data"
        return _make_charts(threshold_val, mode), _summary_row(threshold_val, mode), note
