"""
CrayAlert Dashboard
Run from project root: uv run python src/dashboard/app.py
"""

import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import dash
import dash_bootstrap_components as dbc
from dash import html
from flask import send_from_directory

from src.dashboard.sections import (
    hero,
    stats_strip,
    species_intro,
    opportunity,
    solution,
    live_demo,
    model_performance,
    threshold_tuning,
    dataset,
    future_upgrades,
    sources,
)

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    assets_folder=str(ROOT / "assets"),
    title="CrayAlert — Smart Crayfish Trapping",
    suppress_callback_exceptions=True,
)

# ── Serve Dashboard_images/ at /dashboard-images/ ────────────────
DASH_IMAGES_DIR = str(ROOT / "Dashboard_images")

@app.server.route("/dashboard-images/<path:filename>")
def serve_dashboard_images(filename):
    return send_from_directory(DASH_IMAGES_DIR, unquote(filename))


# ── Sections ─────────────────────────────────────────────────────
SECTIONS = [
    hero,
    stats_strip,
    species_intro,
    opportunity,
    solution,
    live_demo,
    model_performance,
    threshold_tuning,
    dataset,
    future_upgrades,
    sources,
]

NAV_LINKS = [
    ("Problem", "#home"),
    ("Species", "#species"),
    ("Opportunity", "#opportunity"),
    ("Solution", "#solution"),
    ("Demo", "#demo"),
    ("Performance", "#performance"),
    ("Upgrades", "#upgrades"),
]


def navbar() -> dbc.Navbar:
    return dbc.Navbar(
        dbc.Container([
            html.A(
                html.Span([
                    html.Span("Cray", style={"color": "#2C3E50"}),
                    html.Span("Alert", style={"color": "#1A6B5C"}),
                ], className="navbar-brand-text"),
                href="#home",
                style={"textDecoration": "none"},
            ),
            dbc.Nav(
                [dbc.NavLink(label, href=href, external_link=True) for label, href in NAV_LINKS],
                className="ms-auto",
                navbar=True,
            ),
        ]),
        className="navbar-custom",
        expand="md",
    )


def footer() -> html.Footer:
    return html.Footer(
        className="footer",
        children=[
            dbc.Container([
                html.P([
                    "CrayAlert  ·  Built by ",
                    html.A("mangofillet", href="https://github.com/mangofillet", target="_blank"),
                    "  ·  ",
                    html.A("View on GitHub",
                           href="https://github.com/mangofillet/crayfish-classifier",
                           target="_blank"),
                    "  ·  Training images © iNaturalist contributors (CC BY-NC)",
                ]),
                html.P(
                    "MobileNetV2 · TensorFlow · Dash · Plotly",
                    style={"fontSize": "0.78rem", "marginTop": "8px", "opacity": "0.5"},
                ),
            ])
        ],
    )


app.layout = html.Div(
    style={"backgroundColor": "#F5F0E8"},
    children=[
        navbar(),
        *[s.layout() for s in SECTIONS],
        footer(),
    ],
)

for s in SECTIONS:
    if hasattr(s, "register_callbacks"):
        s.register_callbacks(app)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8059)
