from dash import html
import dash_bootstrap_components as dbc


def _flow_step(icon: str, label: str, extra_cls: str = "") -> html.Div:
    return html.Div(
        className=f"flow-step {extra_cls}",
        children=[
            html.Div(icon, className="flow-step-icon"),
            html.Div(label, className="flow-step-label"),
        ],
    )


def _mode_card(
    cls: str,
    title: str,
    action: str,
    action_cls: str,
    body: str,
    use_case: str,
) -> dbc.Col:
    return dbc.Col(
        html.Div(
            className=f"mode-card {cls}",
            children=[
                html.Div(title, className="mode-title"),
                html.Span(action, className=f"action-badge {action_cls} mb-3 d-inline-block"),
                html.P(body, style={"fontSize": "0.9rem", "color": "#2C3E50"}),
                html.P(
                    f"Best for: {use_case}",
                    style={"fontSize": "0.8rem", "color": "#7F8C8D", "fontStyle": "italic"},
                ),
            ],
        ),
        md=6,
    )


def layout():
    return html.Div(
        id="solution",
        className="section-pad fade-in-section",
        children=[
            dbc.Container([
                html.H2("Smart Selective Trapping", className="section-title text-center"),
                html.P(
                    "The challenge: they look nearly identical. Our model solves it in real time.",
                    className="section-subtitle text-center",
                ),

                # Flow diagram
                html.Div(
                    className="flow-diagram",
                    children=[
                        _flow_step("📷", "Camera"),
                        html.Div("→", className="flow-arrow"),
                        _flow_step("🤖", "Classifier"),
                        html.Div("→", className="flow-arrow"),
                        _flow_step("🎯", "Decision"),
                        html.Div("→", className="flow-arrow"),
                        _flow_step("🪤", "CATCH", "flow-catch"),
                        html.Div("/", className="flow-arrow", style={"color": "#ccc"}),
                        _flow_step("✅", "PASS", "flow-pass"),
                    ],
                ),

                html.P(
                    "A camera captures each crayfish entering the trap. The MobileNetV2 classifier "
                    "analyses the image in under 100ms and sends a signal to a gate actuator. "
                    "Signal crayfish are retained; Noble crayfish are released unharmed.",
                    style={
                        "textAlign": "center",
                        "maxWidth": "640px",
                        "margin": "0 auto 40px",
                        "color": "#2C3E50",
                        "fontSize": "0.95rem",
                    },
                ),

                dbc.Row(
                    [
                        _mode_card(
                            "signal-mode",
                            "catch_signal mode",
                            "CATCH",
                            "badge-catch",
                            "Actuates the gate to retain a crayfish when it is confidently identified "
                            "as Signal. Noble and uncertain cases are passed through.",
                            "invasive species removal, commercial harvesting",
                        ),
                        _mode_card(
                            "noble-mode",
                            "pass_noble mode",
                            "PASS",
                            "badge-pass",
                            "Actuates the gate to release a crayfish when it is confidently identified "
                            "as Noble. Signal and uncertain cases are rejected from the release channel.",
                            "conservation operations where protecting natives is the priority",
                        ),
                    ],
                    className="g-4",
                ),

                html.P(
                    "Both modes include a configurable confidence threshold. Predictions below the "
                    "threshold are rejected — covering juveniles, poor angles, and edge cases.",
                    className="text-center mt-4",
                    style={"fontSize": "0.85rem", "color": "#7F8C8D"},
                ),
            ]),
        ],
    )
