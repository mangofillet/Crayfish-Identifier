from pathlib import Path
from urllib.parse import quote

from dash import html
import dash_bootstrap_components as dbc

ROOT = Path(__file__).resolve().parents[3]
DASH_IMAGES = ROOT / "Dashboard_images"

IMAGE_EXTS = {".jpg", ".jpeg", ".webp", ".png"}

SIGNAL_FEATURES = [
    ("✓", "Claw blotch"),
    ("🟢", "Greenish claws"),
    ("📐", "Wide & rounded"),
    ("🟫", "Olive-brown body"),
    ("🟠", "Orange underside"),
    ("⬆", "Broader rostrum"),
]
NOBLE_FEATURES = [
    ("✗", "No claw blotch"),
    ("🔵", "Dark blue-black claws"),
    ("📏", "Narrow & elongated"),
    ("⬛", "Slate/dark body"),
    ("🟡", "Yellow-green underside"),
    ("⬆", "Narrower rostrum"),
]


def _get_carousel_items(species: str) -> list[dict]:
    items = []
    name_map = {"signal": "Signal Crayfish", "noble": "Noble Crayfish"}
    latin_map = {"signal": "Pacifastacus leniusculus", "noble": "Astacus astacus"}
    for p in sorted(DASH_IMAGES.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        if species.lower() not in p.name.lower():
            continue
        items.append({
            "key": p.name,
            "src": f"/dashboard-images/{quote(p.name)}",
        })
    return items


def _feature_chips(features: list[tuple[str, str]], cls: str) -> html.Div:
    return html.Div(
        [html.Span([html.Span(icon, style={"marginRight": "3px"}), label],
                   className=f"feature-chip {cls}")
         for icon, label in features],
        className="feature-chips",
    )


def _species_card(species: str) -> html.Div:
    is_signal = species == "signal"
    return html.Div(
        className=f"species-card {'signal' if is_signal else 'noble'}",
        children=[
            html.Span(
                "INVASIVE" if is_signal else "PROTECTED",
                className=f"species-badge {'badge-invasive' if is_signal else 'badge-protected'}",
            ),
            html.Div(
                "Signal Crayfish" if is_signal else "Noble Crayfish",
                className="species-name",
            ),
            html.Div(
                "Pacifastacus leniusculus" if is_signal else "Astacus astacus",
                className="species-latin",
            ),
            html.Div(
                "Identifying features:",
                style={"fontSize": "0.8rem", "color": "#7F8C8D", "marginBottom": "4px"},
            ),
            _feature_chips(
                SIGNAL_FEATURES if is_signal else NOBLE_FEATURES,
                "signal" if is_signal else "noble",
            ),
            html.P(
                "Carries crayfish plague — 100% lethal to Noble populations — Alderman, 1996"
                if is_signal
                else "Listed Vulnerable on IUCN Red List — IUCN, 2010",
                className="species-stat",
            ),
        ],
    )


def _carousel(species: str, interval: int) -> dbc.Carousel | html.Div:
    items = _get_carousel_items(species)
    if items:
        return dbc.Carousel(
            items=items,
            controls=True,
            indicators=True,
            interval=interval,
            slide=True,
            className="carousel-outer",
        )
    return html.Div(
        f"Add {species} images to Dashboard_images/",
        className="carousel-outer d-flex align-items-center justify-content-center",
        style={"height": "340px", "background": "#f0f0f0", "color": "#999"},
    )




def layout():
    return html.Div(
        id="species",
        className="section-pad fade-in-section",
        children=[
            dbc.Container([
                html.H2("Meet the Species", className="section-title text-center"),
                html.P(
                    "Two crayfish. Nearly identical to the untrained eye. Worlds apart in their impact.",
                    className="section-subtitle text-center",
                ),

                # Carousels
                dbc.Row([
                    dbc.Col([
                        html.Div([
                            html.H4("The Invader", style={"color": "#C0392B", "fontWeight": 700, "display": "inline"}),
                            html.Span(" — Signal Crayfish",
                                      style={"color": "#C0392B", "fontWeight": 500, "fontSize": "1rem"}),
                            html.Div("Pacifastacus leniusculus",
                                     style={"fontSize": "0.82rem", "color": "#7F8C8D",
                                            "fontStyle": "italic", "marginBottom": "10px"}),
                        ]),
                        _carousel("signal", 3500),
                        _species_card("signal"),
                    ], md=6),
                    dbc.Col([
                        html.Div([
                            html.H4("The Native", style={"color": "#1A6B5C", "fontWeight": 700, "display": "inline"}),
                            html.Span(" — Noble Crayfish",
                                      style={"color": "#1A6B5C", "fontWeight": 500, "fontSize": "1rem"}),
                            html.Div("Astacus astacus",
                                     style={"fontSize": "0.82rem", "color": "#7F8C8D",
                                            "fontStyle": "italic", "marginBottom": "10px"}),
                        ]),
                        _carousel("noble", 4000),
                        _species_card("noble"),
                    ], md=6),
                ], className="g-4"),

                # Model insight callout
                dbc.Row([
                    dbc.Col(
                        html.Div(
                            style={
                                "background": "#fff",
                                "border": "1px solid #E8E0D0",
                                "borderLeft": "4px solid #D4A843",
                                "borderRadius": "8px",
                                "padding": "20px 24px",
                                "marginTop": "32px",
                            },
                            children=[
                                html.Span("🧠 ", style={"fontSize": "1.1rem"}),
                                html.Strong(
                                    "The white blotch is the most obvious sign — but the model sees everything. "
                                ),
                                "Deep convolutional networks learn colour gradients, shape ratios, and texture "
                                "patterns across the entire image simultaneously. A photo showing only the body, "
                                "rostrum, or underside is still classifiable. The feature chips above are the same "
                                "cues MobileNetV2 learns to weight — verify this in the live demo using the "
                                "Model Attention overlay.",
                            ],
                        ),
                        md={"size": 10, "offset": 1},
                    )
                ]),
            ]),
        ],
    )
