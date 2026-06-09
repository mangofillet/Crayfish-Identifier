import base64
import random
from pathlib import Path

from dash import html, dcc
import dash_bootstrap_components as dbc
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[3]
DATA_RAW = ROOT / "data" / "raw"

SIGNAL = "#C0392B"
NOBLE = "#1A6B5C"
ACCENT = "#D4A843"
TEXT = "#2C3E50"
MUTED = "#7F8C8D"
BG = "#F5F0E8"


def _count_images(species: str) -> int:
    d = DATA_RAW / species
    if not d.exists():
        return 0
    return len(list(d.glob("*.jpg")))


def _sample_images(species: str, n: int = 6) -> list[str]:
    """Returns list of base64 data URIs for n random images."""
    d = DATA_RAW / species
    if not d.exists():
        return []
    files = list(d.glob("*.jpg"))
    sample = random.sample(files, min(n, len(files)))
    result = []
    for p in sample:
        b64 = base64.b64encode(p.read_bytes()).decode()
        result.append(f"data:image/jpeg;base64,{b64}")
    return result


def _donut_chart(n_signal: int, n_noble: int) -> dcc.Graph:
    fig = go.Figure(go.Pie(
        labels=["Signal crayfish", "Noble crayfish"],
        values=[n_signal, n_noble],
        hole=0.6,
        marker={"colors": [SIGNAL, NOBLE]},
        textinfo="percent",
        hovertemplate="%{label}: %{value} images<extra></extra>",
    ))
    fig.update_layout(
        height=280,
        showlegend=True,
        legend={"orientation": "h", "y": -0.1},
        paper_bgcolor="white",
        margin={"t": 20, "b": 40, "l": 20, "r": 20},
        annotations=[{
            "text": f"{n_signal + n_noble:,}",
            "x": 0.5, "y": 0.52,
            "font": {"size": 22, "color": TEXT, "family": "Segoe UI"},
            "showarrow": False,
        }, {
            "text": "images",
            "x": 0.5, "y": 0.4,
            "font": {"size": 11, "color": MUTED},
            "showarrow": False,
        }],
        font={"color": TEXT},
    )
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def _split_bar() -> dcc.Graph:
    fig = go.Figure()
    splits = [("Train", 70, NOBLE), ("Validation", 15, ACCENT), ("Test", 15, SIGNAL)]
    for label, pct, color in splits:
        fig.add_trace(go.Bar(
            x=[pct],
            y=["Dataset"],
            orientation="h",
            name=label,
            marker={"color": color},
            text=f"{label} {pct}%",
            textposition="inside",
            hovertemplate=f"{label}: {pct}%<extra></extra>",
        ))
    fig.update_layout(
        barmode="stack",
        height=80,
        showlegend=False,
        margin={"t": 4, "b": 4, "l": 0, "r": 0},
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis={"showticklabels": False, "showgrid": False, "range": [0, 100]},
        yaxis={"showticklabels": False},
    )
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def _image_grid(images: list[str], label: str, color: str) -> html.Div:
    return html.Div([
        html.Div(label, style={"fontWeight": 600, "color": color, "marginBottom": "8px", "fontSize": "0.85rem"}),
        html.Div(
            [html.Img(src=src) for src in images],
            className="sample-grid",
        ),
    ])


def layout():
    n_signal = _count_images("signal")
    n_noble = _count_images("noble")

    signal_samples = _sample_images("signal", 6)
    noble_samples = _sample_images("noble", 6)

    return html.Div(
        id="dataset",
        className="section-pad fade-in-section",
        children=[
            dbc.Container([
                html.H2("The Dataset", className="section-title text-center"),
                html.P(
                    "Training data sourced from iNaturalist — research-grade observations, verified by experts.",
                    className="section-subtitle text-center",
                ),

                dbc.Row([
                    # Donut + split
                    dbc.Col([
                        html.Div(
                            className="p-3",
                            style={"background": "#fff", "borderRadius": "10px", "boxShadow": "0 2px 8px rgba(0,0,0,0.06)"},
                            children=[
                                html.H6("Class Distribution", style={"color": TEXT, "fontWeight": 600}),
                                _donut_chart(n_signal, n_noble),
                                html.H6("Train / Val / Test Split", style={"color": TEXT, "fontWeight": 600, "marginTop": "16px"}),
                                _split_bar(),
                                html.P(
                                    "iNaturalist research-grade observations · Creative Commons",
                                    style={"fontSize": "0.75rem", "color": MUTED, "marginTop": "16px"},
                                ),
                            ],
                        ),
                    ], md=4),

                    # Image samples
                    dbc.Col([
                        html.Div(
                            className="p-3",
                            style={"background": "#fff", "borderRadius": "10px", "boxShadow": "0 2px 8px rgba(0,0,0,0.06)"},
                            children=[
                                html.H6("Sample Images", style={"color": TEXT, "fontWeight": 600, "marginBottom": "16px"}),
                                _image_grid(signal_samples, f"Signal crayfish  ({n_signal:,} images)", SIGNAL),
                                html.Div(style={"height": "20px"}),
                                _image_grid(noble_samples, f"Noble crayfish  ({n_noble:,} images)", NOBLE),
                            ],
                        ),
                    ], md=8),
                ], className="g-4"),
            ]),
        ],
    )
