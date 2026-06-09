"""
Improved training script for the crayfish classifier.

Improvements over original notebook:
- Dropout 0.5 (was 0.3)
- L2 regularisation on Dense head
- Extra augmentation: RandomZoom + RandomTranslation
- Phase 2 unfreezes 15 layers (was 30) — fewer free params, less overfitting
- Phase 1: 20 epochs max, EarlyStopping patience 5
- Phase 2: 30 epochs max, EarlyStopping patience 5, ModelCheckpoint saves best
- Saves history.json and metrics.json automatically for the dashboard
"""

import json, os, sys
import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from tensorflow.keras import regularizers

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


class EpochProgress(tf.keras.callbacks.Callback):
    """Clean per-epoch progress bar with key metrics."""

    def __init__(self, phase: str, max_epochs: int):
        super().__init__()
        self.phase = phase
        self.max_epochs = max_epochs

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_acc  = logs.get("val_accuracy", 0)
        val_loss = logs.get("val_loss", 0)
        filled   = int(val_acc * 30)
        bar      = "█" * filled + "░" * (30 - filled)
        print(
            f"  {self.phase}  Epoch {epoch+1:2d}/{self.max_epochs}"
            f"  │{bar}│"
            f"  val_acc={val_acc:.1%}  val_loss={val_loss:.4f}",
            flush=True,
        )


DATA_RAW   = "data/raw"
MODEL_OUT  = "models/saved/crayfish_classifier.keras"
HISTORY_OUT = "models/saved/history.json"
METRICS_OUT = "models/saved/metrics.json"
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
SEED        = 42

os.makedirs("models/saved", exist_ok=True)
os.makedirs("logs/phase1", exist_ok=True)
os.makedirs("logs/phase2", exist_ok=True)

print("=" * 60)
print("CrayAlert — improved training run")
print("=" * 60)

# ── 1. Load & preprocess ──────────────────────────────────────────
print("\n[1/6] Loading data...")
data = tf.keras.utils.image_dataset_from_directory(
    DATA_RAW, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    seed=SEED, shuffle=True,
)
class_names = data.class_names
print(f"      Classes: {class_names}")

preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
scaled = data.map(lambda x, y: (preprocess(x), y))

# ── 2. Class weights ──────────────────────────────────────────────
counts = {label: len(os.listdir(os.path.join(DATA_RAW, label)))
          for label in ["noble", "signal"]}
total  = sum(counts.values())
class_weight = {i: total / (2 * cnt) for i, cnt in enumerate(counts.values())}
print(f"      Counts: {counts}")
print(f"      Class weights: {class_weight}")

# ── 3. Split ──────────────────────────────────────────────────────
n = len(scaled)
train_size = int(n * 0.70)
val_size   = int(n * 0.15)

train = scaled.take(train_size).cache()
val   = scaled.skip(train_size).take(val_size).cache().prefetch(tf.data.AUTOTUNE)
test  = scaled.skip(train_size + val_size).cache().prefetch(tf.data.AUTOTUNE)
print(f"      Split  train:{len(train)}  val:{len(val)}  test:{len(test)} batches")

# ── 4. Augmentation ───────────────────────────────────────────────
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomTranslation(0.05, 0.05),
], name="augmentation")
train_aug = train.map(
    lambda x, y: (augmentation(x, training=True), y)
).prefetch(tf.data.AUTOTUNE)

# ── 5. Build model ────────────────────────────────────────────────
print("\n[2/6] Building model...")
base = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet",
)
base.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = base(inputs, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(
    128, activation="relu",
    kernel_regularizer=regularizers.l2(1e-4),   # L2 regularisation
)(x)
x = tf.keras.layers.Dropout(0.5)(x)             # was 0.3
outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
model = tf.keras.Model(inputs, outputs, name="crayfish_classifier")

# ── 6a. Phase 1 — train head only ────────────────────────────────
print("\n[3/6] Phase 1 — training head (base frozen)...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss=tf.losses.BinaryCrossentropy(label_smoothing=0.05),
    metrics=["accuracy"],
)

cb1 = [
    EpochProgress("Phase 1", 20),
    tf.keras.callbacks.TensorBoard(log_dir="logs/phase1"),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True, verbose=1,
    ),
]
h1 = model.fit(
    train_aug, epochs=20, validation_data=val,
    class_weight=class_weight, callbacks=cb1, verbose=0,
)
phase1_epochs = len(h1.history["loss"])
print(f"      Phase 1 stopped at epoch {phase1_epochs}")

# ── 6b. Phase 2 — fine-tune top 15 layers ────────────────────────
print("\n[4/6] Phase 2 — fine-tuning top 15 MobileNetV2 layers...")
base.trainable = True
for layer in base.layers[:-15]:          # was 30
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss=tf.losses.BinaryCrossentropy(label_smoothing=0.05),
    metrics=["accuracy"],
)

cb2 = [
    EpochProgress("Phase 2", 30),
    tf.keras.callbacks.TensorBoard(log_dir="logs/phase2"),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True, verbose=1,
    ),
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_OUT, monitor="val_loss", save_best_only=True, verbose=1,
    ),
]
h2 = model.fit(
    train_aug, epochs=30, validation_data=val,
    class_weight=class_weight, callbacks=cb2, verbose=0,
)
phase2_epochs = len(h2.history["loss"])
print(f"      Phase 2 stopped at epoch {phase2_epochs}")

# ── 7. Save history ───────────────────────────────────────────────
print("\n[5/6] Saving history & evaluating...")
combined = {
    "loss":          h1.history["loss"]         + h2.history["loss"],
    "val_loss":      h1.history["val_loss"]      + h2.history["val_loss"],
    "accuracy":      h1.history["accuracy"]      + h2.history["accuracy"],
    "val_accuracy":  h1.history["val_accuracy"]  + h2.history["val_accuracy"],
    "phase1_epochs": phase1_epochs,
    "class_names":   class_names,
}
with open(HISTORY_OUT, "w") as f:
    json.dump(combined, f, indent=2)
print(f"      Saved → {HISTORY_OUT}")

# ── 8. Evaluate on test set ───────────────────────────────────────
from tensorflow.keras.metrics import Precision, Recall, BinaryAccuracy
prec_m = Precision(); rec_m = Recall(); acc_m = BinaryAccuracy()
y_true, y_prob = [], []

for X, yb in test.as_numpy_iterator():
    preds = model.predict(X, verbose=0).flatten()
    prec_m.update_state(yb, preds)
    rec_m.update_state(yb, preds)
    acc_m.update_state(yb, preds)
    y_true.extend(yb.tolist())
    y_prob.extend(preds.tolist())

y_pred = [1 if p >= 0.5 else 0 for p in y_prob]
cm = confusion_matrix(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

metrics_out = {
    "test_accuracy":    float(acc_m.result()),
    "precision_signal": float(precision_score(y_true, y_pred)),
    "recall_noble":     float(recall_score(y_true, y_pred, pos_label=0)),
    "f1":               f1,
    "confusion_matrix": cm.tolist(),
}
with open(METRICS_OUT, "w") as f:
    json.dump(metrics_out, f, indent=2)

# ── 9. Summary ────────────────────────────────────────────────────
print("\n[6/6] Done.")
print("=" * 60)
print(f"  Test accuracy : {metrics_out['test_accuracy']:.4f}  ({metrics_out['test_accuracy']:.1%})")
print(f"  Precision     : {metrics_out['precision_signal']:.4f}")
print(f"  Recall (Noble): {metrics_out['recall_noble']:.4f}")
print(f"  F1 score      : {metrics_out['f1']:.4f}")
print(f"  Confusion matrix:\n    {cm}")
print("=" * 60)
print(f"  Model   → {MODEL_OUT}")
print(f"  History → {HISTORY_OUT}")
print(f"  Metrics → {METRICS_OUT}")
