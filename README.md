# 🪐 AI-Enabled Exoplanet Detection from Noisy Light Curves

A complete, end-to-end machine learning pipeline that detects transiting
exoplanets from stellar brightness time series ("light curves") — built for
ISRO's **Bharatiya Antariksh Hackathon 2026 (Problem Statement #7)**.

The project includes a physically-motivated **synthetic data generator**,
**classical ML** and **deep learning baselines**, a **Hybrid CNN** that
combines raw-signal learning with domain-engineered features, and an
**interactive Gradio demo**.

---

## Results

Trained and evaluated on 4,000 synthetic light curves (600 held-out test samples):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest (engineered features) | 81.3% | 84.1% | 77.3% | 80.6% | 0.908 |
| CNN-only (raw flux) | 89.5% | 94.7% | 83.7% | 88.8% | 0.952 |
| **Hybrid CNN (raw flux + features)** | **92.0%** | **95.0%** | **88.7%** | **91.7%** | **0.964** |

**Key finding:** combining a 1D CNN over raw flux with domain-engineered
periodicity/statistical features (an ablation study comparing all three)
outperforms either approach alone — the CNN learns shape patterns the
hand-crafted features miss, while the features give the model an explicit
"periodicity prior" that's hard to learn from ~4K examples alone.

![ROC comparison](outputs/model_comparison_roc.png)
![Phase folding](outputs/phase_folded_example.png)

---

## How It Works

### 1. Synthetic Data Generator (`data_generator.py`)
Simulates realistic 500-point light curves (about 250 days at 12hr cadence) with:
- Stellar variability (starspot/pulsation sinusoids)
- White (photon) noise + cosmic-ray-like outliers
- **Planet transits** — periodic, box-shaped dips (label = 1)
- **Hard negatives** — eclipsing binaries (deep V-shaped periodic dips) and
  single non-periodic glitch dips (label = 0), so the model can't cheat by
  flagging "any dip" as a planet.

### 2. Feature Engineering (`feature_extraction.py`)
13 features per light curve: statistical shape descriptors (mean, std,
skewness, kurtosis, dip depth in sigma) plus **Lomb-Scargle periodogram +
phase-folding** features — the same core principle behind the Box Least
Squares (BLS) algorithm real astronomers use to find periodic transits.

### 3. Models (`train_evaluate.py`, `cnn_model.py`)
- Random Forest on engineered features (interpretable baseline)
- MLP / CNN on raw normalized flux
- **Hybrid CNN**: a 1D-CNN branch over raw flux + an MLP branch over
  engineered features, concatenated before the classification head

### 4. Interactive Demo (`app.py`)
A Gradio app with three modes:
- Generate a random light curve (planet / quiet star / eclipsing binary / glitch) and see the live prediction
- Tune your own transit (period, depth, noise) and watch the model respond
- Upload a real light curve CSV (`time, flux` columns) for prediction

---

## Project Structure

```
.
├── data_generator.py       # synthetic light curve simulator
├── feature_extraction.py   # statistical + Lomb-Scargle periodicity features
├── train_evaluate.py        # Random Forest + MLP baselines
├── cnn_model.py             # Hybrid CNN + CNN-only ablation + comparison plots
├── inference.py             # load trained model, run predictions on new data
├── app.py                   # Gradio interactive demo
├── fetch_real_data.py       # (run locally) pull real Kepler data via lightkurve
├── requirements.txt
├── PROPOSAL.md              # original hackathon idea-submission writeup
└── outputs/                 # plots, metrics (results.json, results_v2.json), model weights
```

---

## Setup & Usage

```bash
pip install -r requirements.txt

# Train baselines (Random Forest + MLP) on synthetic data
python3 train_evaluate.py

# Train the Hybrid CNN + ablation + comparison plots
python3 cnn_model.py

# Launch the interactive demo
python3 app.py
```

### Using real data instead of synthetic data
```bash
python3 fetch_real_data.py   # downloads real Kepler light curves (needs internet)
```
Then point `cnn_model.py` / `train_evaluate.py` at `data/X_real.npy` and
`data/y_real.npy` instead of `generate_dataset()`'s output — the rest of the
pipeline (feature extraction, models, demo) works unchanged.

---

## Background: The Transit Method

When a planet passes in front of its star from our viewpoint, it blocks a
tiny fraction of the star's light, causing a small, **periodic, box-shaped
dip** in brightness. This is how Kepler/TESS discovered thousands of real
exoplanets. The challenge is that real light curves are noisy — stellar
variability, instrument noise, and astrophysical look-alikes (eclipsing
binaries) can all mimic or obscure this signal.

---

## Future Work
- Train on real Kepler/TESS data (script provided in `fetch_real_data.py`)
- "Global + local view" CNN architecture (a la NASA's AstroNet) — a zoomed-in
  view centered on the detected transit, in addition to the full light curve
- Address real-world class imbalance (~1% planets) with class weighting / SMOTE
- Deploy the Gradio demo (Hugging Face Spaces / Render)

---

## License
MIT
