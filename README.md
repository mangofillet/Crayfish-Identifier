# Cray**Alert**
### AI-Powered Selective Crayfish Trap Controller

<p align="center">
  <img src="docs/demo.gif"
       alt="CrayAlert distinguishes native noble crayfish (release) from invasive signal crayfish (trap)"
       width="720"/>
</p>
<p align="center">
  <em>CrayAlert tells <strong>native</strong> noble crayfish (release) from <strong>invasive</strong> signal crayfish (trap) — the core of selective trapping.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-blue?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.21-orange?logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Model-MobileNetV2-blueviolet" alt="MobileNetV2"/>
  <img src="https://img.shields.io/badge/Accuracy-81.3%25-brightgreen" alt="Accuracy"/>
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" alt="License"/>
</p>

> **What it demonstrates:** deep learning · computer vision · transfer learning (MobileNetV2 / TensorFlow) · image classification & model evaluation · real-time / edge inference · Python.

---

## The Problem

The **Signal crayfish** (*Pacifastacus leniusculus*) is a North American invasive species introduced to Europe in 1963. It carries **crayfish plague** (*Aphanomyces astaci*) — a water mould that is **100% lethal** to native European crayfish and has no cure.

The **Noble crayfish** (*Astacus astacus*), Europe's native freshwater crayfish, has declined by **95% across Scandinavia** since the 1960s. In most EU countries it is now legally protected.

The central challenge is **selectivity**: conventional traps catch both species indiscriminately. Without real-time identification, every trap risks harming the very animals it is meant to protect.

| | Signal crayfish | Noble crayfish |
|---|---|---|
| **Origin** | North America (invasive since 1963) | Native European species |
| **Key visual marker** | White/turquoise blotch at claw hinge | No blotch; narrower, darker claws |
| **Carries plague** | Yes — asymptomatic carrier | Susceptible — always fatal |
| **EU legal status** | Invasive — legally required to remove | Protected in many countries |
| **Commercial value** | £8–15 / kg at UK/EU seafood markets | Protected; no commercial harvest |

---

## The Solution

CrayAlert is a **computer vision system** that sits inside a trap. A camera captures each entering crayfish. The MobileNetV2 classifier identifies the species in **under 100 ms** and sends a signal to a gate actuator.

```
Camera  →  Classifier  →  Decision  →  CATCH (Signal)  /  PASS (Noble)
```

Two operating modes cover different deployment priorities:

| Mode | Logic | Best for |
|---|---|---|
| **Mode A — Catch Signal** | Retain when confidently Signal; pass all others | Invasive removal, commercial harvesting |
| **Mode B — Pass Noble** | Release when confidently Noble; reject all others | Conservation — protecting native populations |

Both modes include a **configurable confidence threshold** (default 0.75). Predictions below the threshold are **rejected** — covering juveniles, bad angles, and edge cases — rather than forcing a wrong decision.

---

## Main Functions

### 1. `CrayfishClassifier` — inference engine (`src/predict.py`)

The core deployable class. Load a trained model, pick a mode, and call `.predict()` on any image path.

```python
from src.predict import CrayfishClassifier

clf = CrayfishClassifier(
    "models/saved/crayfish_classifier.keras",
    mode="catch_signal",   # or "pass_noble"
    threshold=0.75         # confidence cutoff; predictions below → REJECT
)

action, confidence, species = clf.predict("path/to/image.jpg")
# action     → "CATCH" | "PASS" | "REJECT"
# confidence → float 0.5–1.0  (distance from decision boundary)
# species    → "signal" | "noble" | "uncertain"
```

**Command-line usage:**

```bash
uv run python src/predict.py models/saved/crayfish_classifier.keras trap_photo.jpg catch_signal 0.75
```

Output:
```
Image     : trap_photo.jpg
Species   : signal
Confidence: 87.4%
Action    : CATCH  (mode=catch_signal, threshold=0.75)
```

---

### 2. Training pipeline (`crayfish_classifier.ipynb`)

The notebook runs the full pipeline end-to-end:

| Step | What it does |
|---|---|
| **Data cleaning** | Removes non-images and discards images < 128 px |
| **Split** | 70 / 15 / 15 % train / val / test |
| **Augmentation** | Flip, rotate, zoom, translate (no colour augmentation — preserves the claw-blotch signal) |
| **Phase 1 training** | Frozen base, trains head only — 20 epochs |
| **Phase 2 fine-tuning** | Unfreezes top 15 MobileNetV2 layers — up to 30 epochs |
| **Evaluation** | Confusion matrix, precision, recall, F1 on held-out test set |
| **Export** | Saves `.keras` model + `metrics.json` + `history.json` + `threshold_curves.json` |

Standalone training script:
```bash
uv run python src/train.py
```

---

### 3. Interactive dashboard (`src/dashboard/app.py`)

A multi-section Dash web app that presents the full project story:

| Section | Content |
|---|---|
| **Hero** | Project overview and live-demo entry point |
| **Species intro** | Visual comparison of Signal vs Noble |
| **Stats strip** | Dataset and model headline numbers |
| **Opportunity** | Commercial and ecological context |
| **Solution** | System architecture and trap-gate workflow |
| **Model performance** | Training curves, confusion matrix, per-class metrics |
| **Threshold tuning** | Interactive precision–recall–rejection trade-off slider |
| **Live demo** | Upload an image; get a real-time prediction |
| **Future upgrades** | Roadmap for v2 (video, edge deployment, more species) |

```bash
uv run python src/dashboard/app.py
# → open http://localhost:8050
```

---

## Methods

### Model Architecture

**MobileNetV2** pretrained on ImageNet, fine-tuned in two phases.

MobileNetV2 was chosen over a scratch CNN for three reasons:
- ImageNet pre-training already encodes textures, edges, and colour gradients
- For datasets of this size (~8,000 images), transfer learning gives ~15–25% better accuracy than training from scratch
- The key diagnostic feature — the claw hinge blotch — is a subtle colour signal that requires strong feature extraction to detect reliably

**Custom head:**
```
GlobalAveragePooling2D
→ Dense(128, relu, L2=1e-4)
→ Dropout(0.5)
→ Dense(1, sigmoid)
```

### Two-Phase Training

**Phase 1 — Head only (20 epochs)**

| Setting | Value |
|---|---|
| Base model | Frozen |
| Optimiser | Adam, lr = 1e-4 |
| Loss | BinaryCrossentropy, label smoothing = 0.05 |
| Early stopping | patience = 5, restore best weights |

**Phase 2 — Fine-tuning (up to 30 epochs)**

| Setting | Value |
|---|---|
| Unfrozen layers | Top 15 of MobileNetV2 base |
| Optimiser | Adam, lr = 1e-5 (10× lower — avoids destroying pretrained weights) |
| Checkpoint | Saves the best val-loss epoch |
| Early stopping | patience = 5, restore best weights |

### Preprocessing & Augmentation

All images resized to **224 × 224** and normalised via `mobilenet_v2.preprocess_input`, scaling pixels from `[0, 255]` to `[-1, 1]` to match MobileNetV2's expected input distribution.

Augmentation is applied **only during training**. Brightness and contrast transforms are **deliberately excluded** — the claw hinge blotch is a colour signal and distorting it would destroy the key diagnostic feature.

| Transform | Parameter | Reason |
|---|---|---|
| `RandomFlip` | horizontal + vertical | Field photos come from any orientation |
| `RandomRotation` | ± 20 % | Crayfish enter traps at arbitrary angles |
| `RandomZoom` | ± 10 % | Handles varying camera distance |
| `RandomTranslation` | ± 5 % | Compensates for off-centre framing |

### Class Weights

Signal crayfish photos outnumber Noble on iNaturalist. Class weights balance training and prevent the model from simply predicting the majority class:

```
weight[i] = total_images / (n_classes × count[i])
```

### Confidence Threshold

The model outputs a sigmoid probability `p` ∈ [0, 1]:

- Near **1.0** → confident Signal
- Near **0.0** → confident Noble
- Near **0.5** → uncertain (juvenile, bad angle, non-crayfish)

`confidence = max(p, 1 − p)`, scaled to [0.5, 1.0]. Predictions below the threshold return `REJECT` — no gate action is taken.

---

## Dataset

**8,369 images** from [iNaturalist](https://www.inaturalist.org) — research-grade observations verified by community experts. Licensed Creative Commons.

| Class | Count |
|---|---|
| Signal crayfish (*Pacifastacus leniusculus*) | ~4,200 |
| Noble crayfish (*Astacus astacus*) | ~4,150 |

**Split: 70 % train / 15 % validation / 15 % test**

A 70/15/15 split prioritises training data because the task is visually challenging and the dataset is modest in size. EarlyStopping on validation loss provides the regularisation that a larger validation set would otherwise offer.

Pre-training cleaning:
- Non-image files removed
- Images smaller than 128 px on either side discarded (too small for reliable feature extraction)

---

## Performance

Evaluated on the held-out **test set** (15 % of data, never seen during training).

| Metric | Value |
|---|---|
| **Test Accuracy** | **81.3 %** |
| **Precision (Signal)** | 82.3 % |
| **Recall (Noble)** | 82.2 % |
| **F1 Score** | 81.3 % |
| **Inference time** | < 100 ms per image |

**Confusion matrix (raw test-set counts):**

|  | Predicted Signal | Predicted Noble |
|---|---|---|
| **Actual Signal** | 512 ✓ | 111 ✗ |
| **Actual Noble** | 126 ✗ | 516 ✓ |

At the default threshold of **0.75**, uncertain predictions are rejected rather than forced to a binary decision — precision and recall both increase as ambiguous edge cases (juveniles, oblique angles) are filtered out. The dashboard Threshold Tuning section shows the full precision–recall–rejection trade-off interactively.

---

## Potential Applications

| Application | Mode | Description |
|---|---|---|
| **Commercial Signal crayfish harvesting** | Mode A | Automate trap culling operations — only retain Signal crayfish for sale (£8–15/kg). No manual sorting required |
| **Protected-species conservation** | Mode B | Ensure Noble crayfish are always released from mixed-population rivers, reducing by-catch risk |
| **River management / monitoring** | Either | Log species counts per trap per day to map Signal crayfish spread and track conservation progress |
| **Citizen science / field surveys** | Standalone inference | Identify crayfish from field photographs without expert knowledge |
| **Research datasets** | Either | Automatically label large batches of iNaturalist or trap-camera images |

---

## Project Structure

```
crayfish-classifier/
├── crayfish_classifier.ipynb        # Full pipeline: cleaning → training → evaluation
├── src/
│   ├── train.py                     # Standalone training script
│   ├── predict.py                   # Single-image inference (CrayfishClassifier class)
│   └── dashboard/
│       ├── app.py                   # Dash entry point
│       ├── theme.py                 # Colour palette and typography
│       └── sections/                # One module per dashboard section
│           ├── hero.py
│           ├── species_intro.py
│           ├── stats_strip.py
│           ├── opportunity.py
│           ├── solution.py
│           ├── model_performance.py
│           ├── threshold_tuning.py
│           ├── dataset.py
│           ├── live_demo.py
│           ├── future_upgrades.py
│           └── sources.py
├── models/saved/
│   ├── crayfish_classifier.keras    # Trained model weights
│   ├── history.json                 # Training curves
│   ├── metrics.json                 # Test-set metrics
│   └── threshold_curves.json        # Threshold tuning data
├── data/raw/
│   ├── signal/                      # Pacifastacus leniusculus images
│   └── noble/                       # Astacus astacus images
├── assets/
│   └── custom.css
└── pyproject.toml
```

---

## Setup & Usage

**Install dependencies (requires [uv](https://github.com/astral-sh/uv)):**

```bash
uv sync
```

**Run the interactive dashboard:**

```bash
uv run python src/dashboard/app.py
# → http://localhost:8050
```

The dashboard reads from `models/saved/` — if training outputs are present all charts populate automatically; otherwise it falls back to illustrative placeholder values.

**Train the model:**

Place images in `data/raw/signal/` and `data/raw/noble/`, then run `crayfish_classifier.ipynb` top to bottom. The notebook writes all outputs to `models/saved/`.

**Run inference on a single image:**

```python
from src.predict import CrayfishClassifier

clf = CrayfishClassifier("models/saved/crayfish_classifier.keras", mode="catch_signal")
action, confidence, species = clf.predict("image.jpg")
print(action, f"{confidence:.1%}", species)
```

Or from the command line:

```bash
uv run python src/predict.py models/saved/crayfish_classifier.keras image.jpg
```

---

## Roadmap

| Area | Planned |
|---|---|
| **Data** | 10,000+ images per class; in-situ trap-camera footage; more juvenile specimens |
| **Training** | Cosine LR decay; mixup augmentation; per-mode class weight tuning |
| **Model** | EfficientNetV2-S / ConvNeXt-Tiny backbone comparison; model ensemble |
| **Deployment** | INT8 TFLite for Coral TPU / Raspberry Pi; real-time video inference; REST API |
| **Classes** | Extend to Spiny crayfish (*Orconectes limosus*) and White-clawed crayfish (*Austropotamobius pallipes*) |

---

## References

- Alderman, D.J. (1996). Crayfish plague in Britain. *Journal of Fish Diseases*, 19(2), 149–158.
- Bubb, D.H. et al. (2004). The extent and dispersal of signal crayfish in a river in northeast England. *Bulletin Français de la Pêche et de la Pisciculture*, 372–373, 357–368.
- GBIF (2022). *Pacifastacus leniusculus* occurrence data. Global Biodiversity Information Facility.
- Holdich, D.M. (2003). A review of astaciculture. *Bulletin Français de la Pêche et de la Pisciculture*, 370–371, 243–265.
- IUCN Red List (2010). *Astacus astacus*. International Union for Conservation of Nature.
- UK Crayfish Association (2023). Market price guidance for Signal crayfish.
- Westman, K. et al. (1978). The crayfish *Pacifastacus leniusculus* Dana in Finland. *Finnish Fisheries Research*, 2, 1–9.

---

*Built as a proof-of-concept demonstrating the viability of AI-assisted selective crayfish trapping. All code is open-source and modular.*

*Assisted by [Claude Code](https://claude.ai/code)*
