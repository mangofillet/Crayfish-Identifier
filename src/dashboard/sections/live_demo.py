import base64
import io
from pathlib import Path

import numpy as np
from dash import html, dcc, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "models" / "saved" / "crayfish_classifier.keras"
MODEL_AVAILABLE = MODEL_PATH.exists()

IMG_SIZE = (224, 224)

_model = None


def _load_model():
    global _model
    if _model is None and MODEL_AVAILABLE:
        import tensorflow as tf
        _model = tf.keras.models.load_model(str(MODEL_PATH))
    return _model


def _predict_from_b64(b64_string: str) -> tuple[str, float, str, float, np.ndarray | None]:
    """Returns (action, confidence, species, raw_prob, preprocessed_array)."""
    model = _load_model()
    if model is None:
        return "REJECT", 0.5, "uncertain", 0.5, None

    content_type, data = b64_string.split(",", 1)
    img_bytes = base64.b64decode(data)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    x = np.expand_dims(arr, axis=0)

    p = float(model.predict(x, verbose=0)[0][0])
    confidence = max(p, 1.0 - p)
    species = "signal" if p >= 0.5 else "noble"
    threshold = 0.75

    if confidence < threshold:
        return "REJECT", confidence, "uncertain", p, x
    if species == "signal":
        return "CATCH", confidence, species, p, x
    return "PASS", confidence, species, p, x


# ── Grad-CAM ─────────────────────────────────────────────────────

def _grad_cam_heatmap(x: np.ndarray, is_signal: bool) -> np.ndarray | None:
    """
    Compute a Grad-CAM heatmap using the MobileNetV2 last conv layer ('out_relu').
    Returns a (h, w) float32 array in [0, 1], or None if not possible.
    """
    import tensorflow as tf

    model = _load_model()
    if model is None:
        return None

    # Find the MobileNetV2 base layer
    base = next((l for l in model.layers if "mobilenetv2" in l.name.lower()), None)
    if base is None:
        return None

    # Try the standard last conv activation layer name in MobileNetV2
    last_conv_output = None
    for layer_name in ("out_relu", "block_16_project_BN", "Conv_1_bn"):
        try:
            last_conv_output = base.get_layer(layer_name).output
            break
        except ValueError:
            continue

    if last_conv_output is None:
        # Fall back: find last 4D output layer in base
        for layer in reversed(base.layers):
            try:
                shape = layer.output.shape
                if len(shape) == 4:
                    last_conv_output = layer.output
                    break
            except AttributeError:
                continue

    if last_conv_output is None:
        return None

    try:
        grad_model = tf.keras.Model(model.inputs, [last_conv_output, model.output])
        x_tensor = tf.cast(x, tf.float32)
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(x_tensor)
            loss = preds[:, 0]  # sigmoid output

        grads = tape.gradient(loss, conv_out)[0]        # (h, w, C)
        weights = tf.reduce_mean(grads, axis=(0, 1))    # (C,)
        cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)  # (h, w)
        cam = tf.nn.relu(cam)
        cam_max = tf.reduce_max(cam)
        if cam_max < 1e-8:
            return None
        cam = (cam / cam_max).numpy()                   # (h, w) in [0, 1]
        return cam
    except Exception:
        return None


def _apply_heatmap_overlay(original_b64: str, cam: np.ndarray, is_signal: bool) -> str:
    """
    Blend a coloured attention heatmap onto the original image.
    Signal prediction → red glow; Noble prediction → teal glow.
    """
    content_type, data = original_b64.split(",", 1)
    img_bytes = base64.b64decode(data)
    orig = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize(IMG_SIZE, Image.LANCZOS)

    # Resize CAM to image size
    cam_pil = Image.fromarray((cam * 255).astype(np.uint8)).resize(IMG_SIZE, Image.BILINEAR)
    cam_arr = np.array(cam_pil, dtype=np.float32) / 255.0  # (224, 224)

    # Colour: Signal = red (#C0392B = 192, 57, 43), Noble = teal (#1A6B5C = 26, 107, 92)
    color = (192, 57, 43) if is_signal else (26, 107, 92)
    r = np.full(cam_arr.shape, color[0], dtype=np.uint8)
    g = np.full(cam_arr.shape, color[1], dtype=np.uint8)
    b = np.full(cam_arr.shape, color[2], dtype=np.uint8)
    alpha = np.clip(cam_arr * 210, 0, 255).astype(np.uint8)

    heatmap = Image.fromarray(np.stack([r, g, b, alpha], axis=-1), mode="RGBA")
    blended = Image.alpha_composite(orig.convert("RGBA"), heatmap).convert("RGB")

    buf = io.BytesIO()
    blended.save(buf, format="JPEG", quality=88)
    b64_out = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64_out}"


# ── Gauge ─────────────────────────────────────────────────────────

def _make_gauge(p: float) -> go.Figure:
    species_color = "#C0392B" if p >= 0.5 else "#1A6B5C"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p,
        number={"valueformat": ".2f", "font": {"size": 28, "color": species_color}},
        gauge={
            "axis": {
                "range": [0, 1],
                "tickvals": [0, 0.25, 0.5, 0.75, 1],
                "ticktext": ["Noble", "", "0.5", "", "Signal"],
                "tickfont": {"size": 11},
            },
            "bar": {"color": species_color, "thickness": 0.25},
            "bgcolor": "#F5F0E8",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 0.5], "color": "#D5F5E3"},
                {"range": [0.5, 1], "color": "#FADBD8"},
            ],
            "threshold": {
                "line": {"color": "#7F8C8D", "width": 2},
                "thickness": 0.75,
                "value": 0.5,
            },
        },
    ))
    fig.update_layout(
        height=200,
        margin={"t": 24, "b": 0, "l": 20, "r": 20},
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig


def _empty_gauge() -> go.Figure:
    return _make_gauge(0.5)


# ── Layout ────────────────────────────────────────────────────────

def layout():
    not_trained_banner = (
        dbc.Alert(
            [html.Strong("Model not yet trained. "), "Run the training notebook to enable live predictions."],
            color="warning",
            className="mb-3",
        )
        if not MODEL_AVAILABLE
        else None
    )

    return html.Div(
        id="demo",
        className="section-pad section-dark fade-in-section",
        children=[
            dbc.Container([
                html.H2("Try it Yourself", className="section-title text-center"),
                html.P(
                    "Can you tell them apart? Upload a crayfish photo and see what our model says.",
                    className="section-subtitle text-center",
                ),
                not_trained_banner,
                dbc.Row([
                    # Upload + preview
                    dbc.Col([
                        dcc.Upload(
                            id="upload-image",
                            children=html.Div([
                                html.Div("📷", style={"fontSize": "2.5rem", "marginBottom": "8px"}),
                                html.Div(
                                    "Drag & drop a crayfish photo, or click to browse",
                                    style={"fontSize": "0.95rem", "color": "#7F8C8D"},
                                ),
                            ]),
                            className="upload-zone",
                            multiple=False,
                            disabled=not MODEL_AVAILABLE,
                        ),
                        # Image toggle (hidden until upload)
                        dbc.RadioItems(
                            id="image-toggle",
                            options=[
                                {"label": "Original", "value": "original"},
                                {"label": "Model Attention ✨", "value": "heatmap"},
                            ],
                            value="original",
                            inline=True,
                            className="image-toggle mt-3",
                            style={"display": "none"},
                        ),
                        html.Div(id="upload-preview", className="mt-2 text-center"),
                        dcc.Store(id="heatmap-store"),
                    ], md=5),

                    # Gauge + result
                    dbc.Col([
                        dcc.Graph(
                            id="confidence-gauge",
                            figure=_empty_gauge(),
                            config={"displayModeBar": False},
                        ),
                        html.Div(id="prediction-result", className="result-card mt-2"),
                    ], md=7),
                ], className="g-4 align-items-center"),
            ]),
        ],
    )


# ── Callbacks ─────────────────────────────────────────────────────

def register_callbacks(app):
    @app.callback(
        Output("confidence-gauge", "figure"),
        Output("prediction-result", "children"),
        Output("heatmap-store", "data"),
        Output("image-toggle", "style"),
        Input("upload-image", "contents"),
        State("upload-image", "filename"),
        prevent_initial_call=True,
    )
    def on_upload(contents, filename):
        if contents is None:
            return _empty_gauge(), html.P("Upload an image to see the prediction."), None, {"display": "none"}

        action, confidence, species, raw_p, x = _predict_from_b64(contents)
        fig = _make_gauge(raw_p)

        badge_map = {
            "CATCH": "badge-catch",
            "PASS": "badge-pass",
            "REJECT": "badge-reject",
        }
        species_cls_map = {
            "signal": "species-signal",
            "noble": "species-noble",
            "uncertain": "species-uncertain",
        }

        result = html.Div([
            html.Div(action, className=f"action-badge {badge_map[action]}"),
            html.Div(species.capitalize(), className=f"species-result {species_cls_map[species]} mt-2"),
            html.P(
                f"Confidence: {confidence:.1%}  |  Raw sigmoid: {raw_p:.3f}",
                style={"fontSize": "0.8rem", "color": "#7F8C8D", "marginBottom": 0},
            ),
        ])

        # Compute Grad-CAM heatmap
        heatmap_b64 = None
        if x is not None:
            cam = _grad_cam_heatmap(x, is_signal=(species == "signal"))
            if cam is not None:
                heatmap_b64 = _apply_heatmap_overlay(contents, cam, is_signal=(species == "signal"))

        store = {"original": contents, "heatmap": heatmap_b64}
        toggle_style = {"display": "block"} if heatmap_b64 else {"display": "none"}

        return fig, result, store, toggle_style

    @app.callback(
        Output("upload-preview", "children"),
        Input("image-toggle", "value"),
        Input("heatmap-store", "data"),
        prevent_initial_call=True,
    )
    def update_preview(toggle_value, store_data):
        if not store_data:
            return None
        src = store_data.get("heatmap") if toggle_value == "heatmap" else store_data.get("original")
        if not src:
            src = store_data.get("original")
        return html.Img(
            src=src,
            style={"maxWidth": "100%", "maxHeight": "280px", "borderRadius": "8px", "objectFit": "cover"},
        )
