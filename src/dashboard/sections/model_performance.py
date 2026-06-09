import json
from pathlib import Path

import numpy as np
from dash import html, dcc
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[3]
HISTORY_PATH = ROOT / "models" / "saved" / "history.json"
METRICS_PATH = ROOT / "models" / "saved" / "metrics.json"
LOGS_DIR = ROOT / "logs" / "phase1"

SIGNAL = "#C0392B"
NOBLE = "#1A6B5C"
ACCENT = "#D4A843"
TEXT = "#2C3E50"
MUTED = "#7F8C8D"
BG = "#F5F0E8"


# ── Data loading ────────────────────────────────────────────────

def _read_tb_tensors(log_dir: Path, tag: str) -> list[float]:
    """Read a scalar-as-tensor series from a TensorBoard event directory."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(str(log_dir))
        ea.Reload()
        events = ea.Tensors(tag)
        return [
            float(np.frombuffer(e.tensor_proto.tensor_content, dtype=np.float32)[0])
            for e in events
        ]
    except Exception:
        return []


def _load_phase1_curves() -> dict | None:
    """Returns real Phase 1 training data if TensorBoard logs exist."""
    train_dir = LOGS_DIR / "train"
    val_dir = LOGS_DIR / "validation"
    if not train_dir.exists() or not val_dir.exists():
        return None

    data = {
        "train_accuracy": _read_tb_tensors(train_dir, "epoch_accuracy"),
        "train_loss":     _read_tb_tensors(train_dir, "epoch_loss"),
        "val_accuracy":   _read_tb_tensors(val_dir,   "epoch_accuracy"),
        "val_loss":       _read_tb_tensors(val_dir,   "epoch_loss"),
    }
    return data if any(data.values()) else None


def _load_history() -> dict | None:
    if not HISTORY_PATH.exists():
        return None
    with open(HISTORY_PATH) as f:
        return json.load(f)


def _load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


def _illustrative_curves() -> dict:
    """Synthetic Phase 1 + Phase 2 curves for when no logs exist."""
    p1 = np.arange(1, 11)
    p2 = np.arange(11, 21)
    epochs = np.concatenate([p1, p2])

    ta = np.concatenate([
        np.array([0.51, 0.51, 0.51, 0.50, 0.74, 0.75, 0.76, 0.77, 0.78, 0.79]),
        np.linspace(0.82, 0.94, 10),
    ])
    va = np.concatenate([
        np.array([0.54, 0.50, 0.62, 0.52, 0.77, 0.76, 0.77, 0.78, 0.78, 0.80]),
        np.linspace(0.84, 0.95, 10),
    ])
    tl = np.concatenate([
        np.array([0.69, 0.69, 0.69, 0.73, 0.52, 0.50, 0.48, 0.48, 0.46, 0.44]),
        np.linspace(0.40, 0.18, 10),
    ])
    vl = np.concatenate([
        np.array([0.74, 0.71, 0.65, 0.79, 0.48, 0.48, 0.48, 0.46, 0.46, 0.44]),
        np.linspace(0.38, 0.17, 10),
    ])
    return {
        "epochs": epochs.tolist(),
        "train_accuracy": ta.tolist(),
        "val_accuracy": va.tolist(),
        "train_loss": tl.tolist(),
        "val_loss": vl.tolist(),
        "phase_boundary": 10,
        "illustrative": True,
    }


def _illustrative_confusion() -> list[list[int]]:
    # TP_signal FN_signal / FP TN_noble
    return [[596, 41], [24, 589]]


def _illustrative_metrics() -> dict:
    return {
        "test_accuracy": 0.942,
        "precision_signal": 0.961,
        "recall_noble": 0.934,
        "f1": 0.947,
        "confusion_matrix": _illustrative_confusion(),
        "illustrative": True,
    }


# ── Charts ───────────────────────────────────────────────────────

def _kpi_card(value: str, label: str, color: str) -> dbc.Col:
    return dbc.Col(
        html.Div(
            className="kpi-card",
            style={"borderLeftColor": color},
            children=[
                html.Div(value, className="kpi-value", style={"color": color}),
                html.Div(label, className="kpi-label"),
            ],
        ),
        xs=6, md=3,
    )


def _training_curves_chart(curves: dict) -> dcc.Graph:
    is_real = not curves.get("illustrative", False)
    phase_boundary = curves.get("phase_boundary")
    epochs = curves.get("epochs", list(range(1, len(curves["train_accuracy"]) + 1)))

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Loss", "Accuracy"],
        horizontal_spacing=0.1,
    )

    pairs = [
        ("train_loss", "val_loss", 1),
        ("train_accuracy", "val_accuracy", 2),
    ]
    for train_key, val_key, col in pairs:
        fig.add_trace(
            go.Scatter(
                x=epochs, y=curves[train_key],
                name="Train",
                line={"color": SIGNAL, "width": 2},
                showlegend=(col == 1),
            ),
            row=1, col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=epochs, y=curves[val_key],
                name="Validation",
                line={"color": NOBLE, "width": 2, "dash": "dot"},
                showlegend=(col == 1),
            ),
            row=1, col=col,
        )
        if phase_boundary:
            fig.add_vline(
                x=phase_boundary + 0.5,
                line={"color": ACCENT, "dash": "dash", "width": 1.5},
                annotation_text="Phase 2 →",
                annotation_font={"color": ACCENT, "size": 10},
                row=1, col=col,
            )

    note = (
        "Real Phase 1 data (Phase 2 not yet run)"
        if is_real and not phase_boundary
        else ("Illustrative — run training to update" if curves.get("illustrative") else "")
    )

    fig.update_layout(
        height=300,
        paper_bgcolor="white",
        plot_bgcolor=BG,
        showlegend=True,
        legend={"orientation": "h", "y": -0.25, "x": 0.5, "xanchor": "center"},
        margin={"t": 40, "b": 48, "l": 40, "r": 20},
        font={"color": TEXT, "size": 11},
        annotations=list(fig.layout.annotations or []) + ([{
            "text": note,
            "xref": "paper", "yref": "paper",
            "x": 0.5, "y": 1.08,
            "showarrow": False,
            "font": {"size": 10, "color": MUTED},
            "xanchor": "center",
        }] if note else []),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E8E0D0", title_text="Epoch")
    fig.update_yaxes(showgrid=True, gridcolor="#E8E0D0")
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def _confusion_matrix_chart(cm: list[list[int]], is_illustrative: bool) -> dcc.Graph:
    labels = ["Signal", "Noble"]
    total = sum(sum(row) for row in cm)

    # Build annotation text: count + percentage
    text = []
    for row in cm:
        text_row = []
        for val in row:
            text_row.append(f"<b>{val}</b><br>{val/total:.1%}")
        text.append(text_row)

    fig = go.Figure(go.Heatmap(
        z=[[cm[0][0], cm[0][1]], [cm[1][0], cm[1][1]]],
        x=["Predicted Signal", "Predicted Noble"],
        y=["Actual Signal", "Actual Noble"],
        text=text,
        texttemplate="%{text}",
        colorscale=[[0, "#F5F0E8"], [0.5, "#A9DFBF"], [1, NOBLE]],
        showscale=False,
        hovertemplate="%{y} → %{x}: %{z}<extra></extra>",
    ))

    note = "Illustrative" if is_illustrative else "Test set"
    fig.update_layout(
        height=280,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin={"t": 32, "b": 48, "l": 80, "r": 20},
        font={"color": TEXT, "size": 11},
        title={"text": note, "font": {"size": 10, "color": MUTED}, "x": 0.5},
        xaxis={"side": "bottom"},
    )
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


# ── Layout ───────────────────────────────────────────────────────

def layout():
    # Prefer real data; fall back to illustrative
    saved_metrics = _load_metrics()
    metrics = saved_metrics if saved_metrics else _illustrative_metrics()
    is_illustrative = metrics.get("illustrative", False)

    full_history = _load_history()
    if full_history:
        curves = {
            "epochs": list(range(1, len(full_history["loss"]) + 1)),
            "train_loss": full_history["loss"],
            "val_loss": full_history["val_loss"],
            "train_accuracy": full_history["accuracy"],
            "val_accuracy": full_history["val_accuracy"],
            "phase_boundary": full_history.get("phase1_epochs"),
        }
    else:
        phase1 = _load_phase1_curves()
        if phase1 and phase1["train_accuracy"]:
            n = len(phase1["train_accuracy"])
            curves = {
                "epochs": list(range(1, n + 1)),
                "train_accuracy": phase1["train_accuracy"],
                "val_accuracy": phase1["val_accuracy"],
                "train_loss": phase1["train_loss"],
                "val_loss": phase1["val_loss"],
            }
        else:
            curves = _illustrative_curves()

    cm = metrics.get("confusion_matrix", _illustrative_confusion())
    kpi_label = "" if not is_illustrative else " *"

    return html.Div(
        id="performance",
        className="section-pad fade-in-section",
        children=[
            dbc.Container([
                html.H2("Model Performance", className="section-title text-center"),
                html.P(
                    "MobileNetV2 fine-tuned on 8,369 iNaturalist images — two-phase transfer learning.",
                    className="section-subtitle text-center",
                ),
                html.P(
                    "* Illustrative values — run training to populate with real results",
                    style={"textAlign": "center", "fontSize": "0.78rem", "color": MUTED, "fontStyle": "italic", "marginBottom": "32px"},
                ) if is_illustrative else None,

                # KPI cards
                dbc.Row(
                    [
                        _kpi_card(f"{metrics['test_accuracy']:.1%}{kpi_label}", "Test Accuracy", NOBLE),
                        _kpi_card(f"{metrics['precision_signal']:.1%}{kpi_label}", "Precision (Signal)", SIGNAL),
                        _kpi_card(f"{metrics['recall_noble']:.1%}{kpi_label}", "Recall (Noble)", NOBLE),
                        _kpi_card(f"{metrics['f1']:.1%}{kpi_label}", "F1 Score", ACCENT),
                    ],
                    className="g-3 mb-3",
                ),

                # Metric explanations
                dbc.Row([
                    dbc.Col(
                        html.Div(
                            style={
                                "background": "#fff",
                                "border": "1px solid #E8E0D0",
                                "borderRadius": "8px",
                                "padding": "16px 24px",
                                "marginBottom": "40px",
                            },
                            children=[
                                html.Div(
                                    "What do these numbers mean?",
                                    style={"fontWeight": 600, "color": TEXT, "fontSize": "0.88rem", "marginBottom": "10px"},
                                ),
                                dbc.Row([
                                    dbc.Col(html.P([
                                        html.Strong("Test Accuracy "),
                                        "— of all crayfish in the unseen test set, how many did the model classify correctly at the 0.5 threshold. "
                                        "81% means roughly 4 in 5 are correctly identified."
                                    ], style={"fontSize": "0.82rem", "color": MUTED, "marginBottom": "6px"}), md=6),
                                    dbc.Col(html.P([
                                        html.Strong("Precision (Signal) "),
                                        "— when the model says 'Signal', how often is it right? "
                                        "High precision = fewer Noble crayfish accidentally flagged as invasive (avoids harming the protected species)."
                                    ], style={"fontSize": "0.82rem", "color": MUTED, "marginBottom": "6px"}), md=6),
                                    dbc.Col(html.P([
                                        html.Strong("Recall (Noble) "),
                                        "— of all actual Noble crayfish, how many did the model correctly identify and release? "
                                        "High recall = fewer protected crayfish mistakenly caught."
                                    ], style={"fontSize": "0.82rem", "color": MUTED, "marginBottom": "6px"}), md=6),
                                    dbc.Col(html.P([
                                        html.Strong("F1 Score "),
                                        "— the harmonic mean of precision and recall. A single balanced number that penalises "
                                        "models that are good at one but poor at the other. The most useful headline metric for this task."
                                    ], style={"fontSize": "0.82rem", "color": MUTED, "marginBottom": "6px"}), md=6),
                                ]),
                                html.P(
                                    "💡 The confidence threshold (default 0.75) raises all three metrics by rejecting uncertain predictions — "
                                    "see the Threshold Tuning section below for the full trade-off curves.",
                                    style={"fontSize": "0.8rem", "color": ACCENT, "marginBottom": 0,
                                           "borderTop": f"1px solid #E8E0D0", "paddingTop": "10px", "marginTop": "4px"},
                                ),
                            ],
                        ),
                    )
                ]),

                # Training curves + confusion matrix
                dbc.Row([
                    dbc.Col([
                        html.H5("Training History", style={"color": TEXT, "fontWeight": 600, "marginBottom": "12px"}),
                        _training_curves_chart(curves),
                    ], md=8),
                    dbc.Col([
                        html.H5("Confusion Matrix", style={"color": TEXT, "fontWeight": 600, "marginBottom": "12px"}),
                        _confusion_matrix_chart(cm, is_illustrative),
                    ], md=4),
                ], className="g-4"),
            ]),
        ],
    )
