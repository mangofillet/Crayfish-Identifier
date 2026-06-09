from pathlib import Path
from urllib.parse import quote

from dash import html
import dash_bootstrap_components as dbc

ROOT = Path(__file__).resolve().parents[3]
DASH_IMAGES = ROOT / "Dashboard_images"
ASSETS_IMAGES = ROOT / "assets" / "images"

IMAGE_EXTS = {".jpg", ".jpeg", ".webp", ".png"}


def _cooked_image_src() -> str | None:
    for folder, url_prefix in [(DASH_IMAGES, "/dashboard-images"), (ASSETS_IMAGES, "/assets/images")]:
        for p in folder.iterdir():
            if p.suffix.lower() in IMAGE_EXTS and "cook" in p.name.lower():
                return f"{url_prefix}/{quote(p.name)}"
    return None


def _opp_card(icon: str, title: str, stat: str, stat_label: str, body: str) -> dbc.Col:
    return dbc.Col(
        html.Div(
            className="opportunity-card",
            children=[
                html.Div(icon, className="opp-icon"),
                html.Div(title, className="opp-title"),
                html.Div(stat, className="opp-stat"),
                html.Div(stat_label, className="opp-stat-label mb-3"),
                html.P(body, style={"fontSize": "0.9rem", "color": "#7F8C8D"}),
            ],
        ),
        md=4,
    )


def layout():
    cooked_src = _cooked_image_src()

    commercial_card_content = html.Div(
        className="opportunity-card",
        children=[
            html.Div("💰", className="opp-icon"),
            html.Div("Commercial Value", className="opp-title"),
            html.Div("£8–15", className="opp-stat"),
            html.Div("per kg at market — UK Crayfish Association, 2023", className="opp-stat-label mb-3"),
            # Cooked crayfish image if available
            html.Img(
                src=cooked_src,
                style={
                    "width": "100%",
                    "height": "140px",
                    "objectFit": "cover",
                    "borderRadius": "8px",
                    "marginBottom": "12px",
                },
            ) if cooked_src else None,
            html.P(
                "Signal crayfish are sold to restaurants and seafood markets across the UK and Europe. "
                "Targeted removal generates direct income for trapping operations.",
                style={"fontSize": "0.9rem", "color": "#7F8C8D"},
            ),
        ],
    )

    return html.Div(
        id="opportunity",
        className="section-pad section-dark fade-in-section",
        children=[
            dbc.Container([
                html.H2("Pest to Profit", className="section-title text-center"),
                html.P(
                    "Signal crayfish are not just a threat — they're an opportunity.",
                    className="section-subtitle text-center",
                ),
                dbc.Row(
                    [
                        dbc.Col(commercial_card_content, md=4),
                        _opp_card(
                            "🌿",
                            "Biodiversity Gain",
                            "100%",
                            "mortality rate from crayfish plague in Noble populations — Alderman, 1996",
                            "Every Signal crayfish caught reduces plague pressure on Noble populations. "
                            "Selective removal is one of the few proven interventions that actually works.",
                        ),
                        _opp_card(
                            "📈",
                            "Growing Market",
                            "25+",
                            "European countries now colonised — GBIF, 2022",
                            "As Signal crayfish spread, so does the market for sustainable removal. "
                            "Trapping operations that can prove selective catch command premium prices.",
                        ),
                    ],
                    className="g-4 mt-2",
                ),
                dbc.Row([
                    dbc.Col(
                        html.P(
                            "The challenge is selectivity. Conventional traps catch indiscriminately — "
                            "they cannot tell Signal from Noble. Without the ability to distinguish species "
                            "in real time, every trap risks harming the very animals it's designed to protect. "
                            "Smart selective trapping changes that.",
                            style={"fontSize": "1rem", "color": "#2C3E50", "maxWidth": "700px", "margin": "0 auto"},
                            className="text-center mt-4",
                        ),
                        md={"size": 10, "offset": 1},
                    )
                ]),
            ]),
        ],
    )
