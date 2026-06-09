from dash import html
import dash_bootstrap_components as dbc

UPGRADES = [
    {
        "icon": "📸",
        "title": "More & Better Training Data",
        "items": [
            "Expand to 10,000+ images per class (currently ~4,200 Signal / ~4,150 Noble)",
            "Curate for diverse lighting, angles, and water clarity",
            "Add juvenile specimens — currently underrepresented in iNaturalist data",
            "Filter blurry, partial, or watermarked images more aggressively",
            "Source trap-camera footage for in-situ training samples",
        ],
    },
    {
        "icon": "⚖️",
        "title": "Smarter Training",
        "items": [
            "Tune class weights based on false-negative analysis per deployment mode",
            "Add contrast/brightness augmentation for murky or low-light conditions",
            "Unfreeze fewer base layers (15 vs 30) to reduce overfitting risk",
            "Run more epochs with cosine learning rate decay and early stopping",
            "Experiment with mixup augmentation to improve decision boundary robustness",
        ],
    },
    {
        "icon": "🔬",
        "title": "Model Experiments",
        "items": [
            "Compare EfficientNetV2-S and ConvNeXt-Tiny as alternative backbones",
            "Ensemble two models (Signal-optimised + Noble-optimised) for higher confidence",
            "Platt scaling for better-calibrated probability outputs",
            "Multi-class extension: add Spiny crayfish and White-clawed crayfish classes",
        ],
    },
    {
        "icon": "🚀",
        "title": "Deployment",
        "items": [
            "Quantize to INT8 TFLite for Coral TPU / Raspberry Pi edge deployment",
            "Real-time video stream inference — classify every Nth frame, not single shots",
            "Hardware-in-the-loop testing at live weir trap sites",
            "REST API wrapper for integration with third-party trap control systems",
        ],
    },
]


def layout():
    cards = dbc.Row(
        [
            dbc.Col(
                html.Div(
                    style={
                        "background": "#fff",
                        "borderRadius": "10px",
                        "padding": "24px",
                        "border": "1px solid #E8E0D0",
                        "height": "100%",
                        "boxShadow": "0 2px 8px rgba(0,0,0,0.05)",
                    },
                    children=[
                        html.Div(
                            [html.Span(u["icon"], style={"fontSize": "1.4rem", "marginRight": "10px"}),
                             html.Strong(u["title"])],
                            style={"color": "#2C3E50", "fontSize": "1rem", "marginBottom": "14px"},
                        ),
                        html.Ul(
                            [html.Li(item, style={"fontSize": "0.85rem", "color": "#7F8C8D",
                                                  "marginBottom": "6px", "lineHeight": "1.5"})
                             for item in u["items"]],
                            style={"paddingLeft": "18px", "margin": 0},
                        ),
                    ],
                ),
                md=6, lg=3,
                className="mb-3",
            )
            for u in UPGRADES
        ],
        className="g-3 mt-3",
    )

    return html.Div(
        id="upgrades",
        className="section-pad section-dark fade-in-section",
        children=[
            dbc.Container([
                html.H2("Roadmap & Future Upgrades", className="section-title text-center"),
                html.P(
                    "This is version 1. Here's what a production-ready system would look like.",
                    className="section-subtitle text-center",
                ),
                cards,
                html.P(
                    "Built as a proof-of-concept demonstrating the viability of AI-assisted selective trapping. "
                    "All code is open-source and modular — each upgrade above is an independent workstream.",
                    className="text-center mt-4",
                    style={"fontSize": "0.88rem", "color": "#7F8C8D", "maxWidth": "680px", "margin": "24px auto 0"},
                ),
            ]),
        ],
    )
