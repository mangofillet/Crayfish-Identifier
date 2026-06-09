from dash import html
import dash_bootstrap_components as dbc

# (display, count-up target, suffix)
SECONDARY_STATS = [
    {
        "number": "1963",
        "target": "1963",
        "suffix": "",
        "label": "year Signal crayfish were first introduced to Europe (Sweden)",
        "citation": "Westman et al., 1978",
    },
    {
        "number": "~10km",
        "target": None,   # non-numeric, just fade in
        "suffix": "",
        "label": "upstream per year — how fast a Signal population spreads",
        "citation": "Bubb et al., 2004",
    },
    {
        "number": "4,000+",
        "target": "4000",
        "suffix": "+",
        "label": "eggs per female Signal crayfish per season",
        "citation": "Holdich, 2003",
    },
    {
        "number": "8,369",
        "target": "8369",
        "suffix": "",
        "label": "training images sourced from iNaturalist",
        "citation": "iNaturalist, 2024",
    },
]


def _secondary_block(s: dict, delay_ms: int) -> html.Div:
    number_attrs = (
        {"data-count-up": "", "data-target": s["target"], "data-suffix": s["suffix"]}
        if s["target"]
        else {}
    )
    display_val = "0" + s["suffix"] if s["target"] else s["number"]

    return html.Div(
        className="stat-block fade-in-section",
        style={"transitionDelay": f"{delay_ms}ms"},
        children=[
            html.Div(display_val, className="stat-number", **number_attrs),
            html.Div(s["label"], className="stat-label"),
            html.Div(s["citation"], className="stat-citation"),
        ],
    )


def layout():
    secondary_blocks = [
        _secondary_block(s, i * 120)
        for i, s in enumerate(SECONDARY_STATS)
    ]

    return html.Div(
        className="stats-strip",
        children=[
            dbc.Container([

                # ── Hero stat: 95% ────────────────────────────────
                html.Div(
                    className="fade-in-section text-center",
                    style={"padding": "60px 0 40px"},
                    children=[
                        html.Div(
                            "0%",
                            className="hero-stat",
                            style={"color": "#D4A843", "fontSize": "clamp(5rem, 14vw, 8rem)"},
                            **{"data-count-up": "", "data-target": "95", "data-suffix": "%"},
                        ),
                        html.P(
                            "decline in Noble crayfish populations across Scandinavia since 1960",
                            style={
                                "fontSize": "clamp(1rem, 2.2vw, 1.35rem)",
                                "color": "rgba(255,255,255,0.88)",
                                "maxWidth": "520px",
                                "margin": "12px auto 6px",
                                "lineHeight": "1.5",
                            },
                        ),
                        html.P(
                            "— IUCN Red List, 2010",
                            style={"fontSize": "0.82rem", "color": "rgba(255,255,255,0.4)",
                                   "fontStyle": "italic", "marginBottom": "20px"},
                        ),
                        html.Hr(style={
                            "borderColor": "rgba(255,255,255,0.15)",
                            "width": "60px", "margin": "0 auto 20px",
                        }),
                        html.P(
                            "Driven by a single invasive species carrying a 100% lethal plague — and it's spreading fast.",
                            style={
                                "fontSize": "clamp(0.95rem, 1.8vw, 1.1rem)",
                                "color": "rgba(255,255,255,0.65)",
                                "maxWidth": "480px",
                                "margin": "0 auto",
                                "lineHeight": "1.7",
                            },
                        ),
                    ],
                ),

                # ── Divider ───────────────────────────────────────
                html.Hr(style={
                    "borderColor": "rgba(255,255,255,0.1)",
                    "margin": "0 0 8px",
                }),

                # ── Secondary stats row — staggered fade-in ───────
                dbc.Row(
                    [dbc.Col(b, xs=6, md=3) for b in secondary_blocks],
                    className="g-0 align-items-start",
                    style={"padding": "24px 0 40px"},
                ),

            ]),
        ],
    )
