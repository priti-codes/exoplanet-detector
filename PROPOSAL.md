# AI-Enabled Detection of Exoplanets from Noisy Astronomical Light Curves
### Bharatiya Antariksh Hackathon 2026 — Idea / Concept Proposal
### Problem Statement 07

---

## 1. Problem Statement

Detect the presence of a transiting exoplanet from a star's **light curve** — a time
series of its brightness (flux) recorded over weeks or months. When a planet passes
in front of its star (a "transit"), it causes a small, periodic dip in brightness.
Real light curves from missions like Kepler, TESS, and India's planned exoplanet
photometry payloads are **noisy**: instrument noise, stellar variability (starspots,
pulsations), cosmic-ray hits, and astrophysical false positives such as eclipsing
binaries can all mimic or hide a true transit signal.

**Goal:** Build a model that classifies a light curve as *"planet"* or *"no planet"*,
robust to these confounders.

---

## 2. Our Approach (Prototype Built Today)

Since real Kepler/TESS data requires a download step, we built and validated the
**entire pipeline end-to-end on a physically-realistic synthetic dataset** that we
generate ourselves. This lets us:

- Prove the pipeline works, with **ground-truth labels we control**
- Stress-test the model against **known confounders** (eclipsing binaries, glitches)
- Swap in real Kepler/TESS light curves (via the `lightkurve` Python package) in
  the next phase **without changing the pipeline architecture**

### 2.1 Synthetic Data Generator (`data_generator.py`)

For each simulated star we generate a 500-point flux time series (≈250 days at a
12-hour cadence) composed of:

| Component | Description |
|---|---|
| Stellar variability | Sum of low-frequency sinusoids (starspots / pulsations) |
| White noise | Gaussian photon noise, variable per star |
| Outliers | Random sharp spikes (cosmic-ray hits) |
| **Planet signal** (label = 1) | Periodic *box-shaped* dip — period 3–40 days, depth 0.15–2% |
| **Eclipsing binary** (label = 0, hard negative) | Deeper, *V-shaped* periodic dip — classic false positive |
| **Single glitch dip** (label = 0, hard negative) | One-off non-periodic dip |
| Quiet star (label = 0) | Variability + noise only |

This produces a dataset where ~50% of stars host a planet, and the remaining
"no planet" stars include realistic look-alikes — so the model can't just learn
"any dip = planet."

### 2.2 Feature Extraction (`feature_extraction.py`)

Two families of features are computed per light curve:

1. **Statistical / shape features:** mean, std, MAD, skewness, kurtosis, minimum
   flux, dip depth in units of σ, fraction of points 2σ/3σ below the mean.
2. **Periodicity features (Lomb–Scargle periodogram):** the same core principle
   used by real pipelines (Box Least Squares search) — search a grid of candidate
   periods (0.5–45 days), find the period with peak periodogram power, then
   **phase-fold** the light curve at that period to measure the folded transit
   depth and scatter.

### 2.3 Models Trained (`train_evaluate.py`)

| Model | Input | Purpose |
|---|---|---|
| **Random Forest** | 13 engineered features | Interpretable baseline; tells us *which* signal characteristics matter |
| **MLP (neural net)** | Normalized raw flux (500 values) | Stand-in for a future CNN/LSTM on raw light curves |

---

## 3. Results (on synthetic data, 1,125 train / 375 held-out test light curves)

| Metric | Random Forest (features) | MLP (raw flux) |
|---|---|---|
| Accuracy | **80.5%** | 59.5% |
| Precision (planet) | 81.0% | 58.8% |
| Recall (planet) | 79.7% | 62.6% |
| F1 (planet) | 80.3% | 60.6% |
| ROC-AUC | **0.896** | 0.629 |

**Key finding:** the feature-engineered Random Forest substantially outperforms a
plain neural net on raw flux with this amount of data — confirming that
**domain-informed features (periodicity, phase-folded depth, dip statistics) are
high-value signal**, and motivating a hybrid approach (CNN/LSTM *augmented* with
these features) for the finale.

**Feature importance** (see `feature_importance.png`) shows the model relies most
on: mean flux level, minimum flux (deepest dip), dip depth in σ-units, and the
fraction of low-outlier points — all astrophysically meaningful.

See the included plots:
- `example_light_curves.png` — planet vs. quiet star vs. eclipsing binary vs. glitch
- `phase_folded_example.png` — periodogram correctly recovers an orbital period
  (27.51 d true vs. 27.14 d detected) and the folded curve clearly shows the transit
- `confusion_matrices.png`, `roc_curves.png` — model comparison
- `feature_importance.png` — interpretability

---

## 4. Why This Approach / Novelty

- **Confounder-aware by design** — most beginner pipelines treat "no planet" as
  "flat line." We explicitly model eclipsing binaries and instrumental glitches as
  hard negatives, which is closer to the real challenge ISRO is posing
  ("**noisy** light curves").
- **Interpretable-first** — the Random Forest + feature importance gives ISRO
  reviewers a clear story of *why* the model flags a candidate, which matters for
  scientific follow-up (every flagged candidate needs human/telescope
  confirmation).
- **Architecture is data-source agnostic** — swapping the synthetic generator for
  real Kepler/TESS data (via `lightkurve`) or future Indian photometric mission
  data requires no change to feature extraction or modeling code.

---

## 5. Plan for the 30-Hour Grand Finale

| Phase | Hours | Activity |
|---|---|---|
| 1 | 0–4 | Pull real labeled light curves (Kepler/TESS via `lightkurve` + NASA Exoplanet Archive dispositions) |
| 2 | 4–10 | Re-run feature extraction + Random Forest baseline on real data; calibrate against synthetic results |
| 3 | 10–20 | Build CNN/LSTM on raw flux (global + local "zoom-in" views around candidate transits, as in NASA's AstroNet) + combine with engineered features |
| 4 | 20–26 | Hyperparameter tuning, address class imbalance (real data is ~1% positive) via SMOTE/class-weighting, robustness testing on injected confounders |
| 5 | 26–30 | Build a simple web dashboard (upload light curve → get prediction + phase-folded plot + explanation), finalize presentation |

---

## 6. Team & Resources Needed

- Team of 3–4 (data engineering, ML modeling, astrophysics domain knowledge,
  front-end/demo)
- Compute: standard laptop/Colab GPU sufficient for CNN training on light curve
  data (small 1D inputs)
- Mentorship ask: guidance on (a) which real ISRO/Indian mission datasets are
  preferred, and (b) what false-positive types are highest priority to handle

---

## 7. Repository Contents

```
exoplanet_hackathon/
├── data_generator.py      # synthetic light curve generator (no download needed)
├── feature_extraction.py  # statistical + Lomb-Scargle periodicity features
├── train_evaluate.py       # trains RF + MLP, generates all plots & metrics
├── outputs/
│   ├── example_light_curves.png
│   ├── phase_folded_example.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── feature_importance.png
│   └── results.json
└── PROPOSAL.md             # this document
```

To reproduce: `python3 train_evaluate.py` (regenerates data, trains both models,
saves all plots and `results.json`).
