from pathlib import Path
from urllib.parse import quote

from dash import html

ROOT = Path(__file__).resolve().parents[3]
DASH_IMAGES = ROOT / "Dashboard_images"


def _video_srcs() -> list[str]:
    return [
        f"/dashboard-images/{quote(p.name)}"
        for p in sorted(DASH_IMAGES.glob("*.mp4"))
    ]


def layout():
    srcs = _video_srcs()
    has_video = bool(srcs)

    video_layers = [
        html.Video(
            src=src,
            autoPlay=True,
            loop=True,
            muted=True,
            playsInline=True,
            preload="auto",
            className="hero-video-layer",
        )
        for src in srcs
    ]

    return html.Div(
        id="home",
        style={
            "minHeight": "100vh",
            "position": "relative",
            "display": "flex",
            "alignItems": "center",
            "justifyContent": "center",
            "textAlign": "center",
            "overflow": "hidden",
            "backgroundColor": "#0F2B1A",
        },
        children=[
            # All video layers stacked — JS crossfades between them
            *video_layers,

            # Dark tint for readability
            html.Div(style={
                "position": "absolute", "inset": "0", "zIndex": 1,
                "background": "rgba(8, 22, 14, 0.55)",
            }),

            # Stop / play button
            html.Button("⏸", id="video-toggle-btn",
                        style={"zIndex": 10}) if has_video else None,

            # Frosted glass text box
            html.Div(
                style={"position": "relative", "zIndex": 2, "width": "100%"},
                className="container",
                children=[
                    html.Div(
                        className="hero-text-box",
                        children=[
                            html.Div(
                                [html.Span("Cray"), html.Span("Alert", style={"color": "#D4A843"})],
                                className="hero-project-title",
                            ),
                            html.Div(
                                "Smart Selective Crayfish Trapping · Powered by AI",
                                className="hero-tagline",
                            ),
                        ],
                    ),
                ],
            ),
            html.A("↓", href="#species", className="scroll-arrow",
                   style={"zIndex": 2}),
        ],
    )


def register_callbacks(app):
    from dash import Input, Output, clientside_callback

    if not _video_srcs():
        return

    clientside_callback(
        """
        function(n) {
            var vids = document.querySelectorAll('.hero-video-layer');
            if (!vids.length) return window.dash_clientside.no_update;
            var allPaused = Array.from(vids).every(function(v) { return v.paused; });
            vids.forEach(function(v) { allPaused ? v.play() : v.pause(); });
            return allPaused ? '⏸' : '⏹';
        }
        """,
        Output("video-toggle-btn", "children"),
        Input("video-toggle-btn", "n_clicks"),
        prevent_initial_call=True,
    )
