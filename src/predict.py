"""
Deployment wrapper for the crayfish classifier.

Deployment modes
----------------
catch_signal : actuate when a Signal crayfish is detected (remove invasive)
pass_noble   : actuate when a Noble crayfish is detected (let native through)

In both modes, any prediction below the confidence threshold is REJECTED —
this covers juveniles, other species (fish, eels), bad angles, and empty frames.

Usage
-----
    from src.predict import CrayfishClassifier

    clf = CrayfishClassifier("models/saved/crayfish_classifier.keras",
                             mode="catch_signal", threshold=0.75)
    action, confidence, species = clf.predict("path/to/image.jpg")
    # action  : "CATCH" | "PASS" | "REJECT"
    # confidence : float 0.5–1.0 (how certain the model is)
    # species : "signal" | "noble" | "uncertain"
"""

import numpy as np
from PIL import Image
import tensorflow as tf

IMG_SIZE = (224, 224)

VALID_MODES = ("catch_signal", "pass_noble")


class CrayfishClassifier:
    def __init__(self, model_path: str, mode: str = "catch_signal", threshold: float = 0.75):
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got '{mode}'")
        if not (0.5 <= threshold <= 1.0):
            raise ValueError(f"threshold must be between 0.5 and 1.0, got {threshold}")

        self.model = tf.keras.models.load_model(model_path)
        self.mode = mode
        self.threshold = threshold

    def _preprocess(self, img_path: str) -> np.ndarray:
        img = Image.open(img_path).convert("RGB").resize(IMG_SIZE, Image.LANCZOS)
        arr = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)

    def predict(self, img_path: str) -> tuple[str, float, str]:
        """
        Returns
        -------
        action     : "CATCH" | "PASS" | "REJECT"
        confidence : float in [0.5, 1.0]
        species    : "signal" | "noble" | "uncertain"
        """
        x = self._preprocess(img_path)
        p = float(self.model.predict(x, verbose=0)[0][0])

        # confidence = distance from the decision boundary (0.5), scaled to [0.5, 1.0]
        confidence = max(p, 1.0 - p)
        species = "signal" if p >= 0.5 else "noble"

        if confidence < self.threshold:
            return "REJECT", confidence, "uncertain"

        if self.mode == "catch_signal" and species == "signal":
            return "CATCH", confidence, species
        if self.mode == "pass_noble" and species == "noble":
            return "PASS", confidence, species

        return "REJECT", confidence, species


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python predict.py <model_path> <image_path> [mode] [threshold]")
        print("  mode      : catch_signal | pass_noble  (default: catch_signal)")
        print("  threshold : 0.5–1.0                    (default: 0.75)")
        sys.exit(1)

    model_path = sys.argv[1]
    image_path = sys.argv[2]
    mode       = sys.argv[3] if len(sys.argv) > 3 else "catch_signal"
    threshold  = float(sys.argv[4]) if len(sys.argv) > 4 else 0.75

    clf = CrayfishClassifier(model_path, mode=mode, threshold=threshold)
    action, conf, species = clf.predict(image_path)

    print(f"Image    : {image_path}")
    print(f"Species  : {species}")
    print(f"Confidence: {conf:.1%}")
    print(f"Action   : {action}  (mode={mode}, threshold={threshold})")
