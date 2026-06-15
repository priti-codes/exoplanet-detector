"""
Train & Evaluate Exoplanet Detection Models
=============================================
Two baseline models are trained and compared:

  1. Random Forest on hand-crafted features (stats + Lomb-Scargle periodicity)
     -> interpretable, fast, gives feature-importance insight.

  2. MLP (small neural net) directly on the normalized raw flux curve
     -> a lightweight stand-in for the "deep learning on raw light curves"
        approach (CNN/LSTM) that a real submission would scale up using
        actual Kepler/TESS data via the `lightkurve` package.

Outputs (saved to outputs/):
  - example_light_curves.png   : sample planet / non-planet / confounder curves
  - phase_folded_example.png   : phase-folding demo for a planet light curve
  - confusion_matrices.png
  - roc_curves.png
  - feature_importance.png
  - results.json                : summary metrics
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, roc_auc_score,
    ConfusionMatrixDisplay
)

from data_generator import generate_dataset, TIME
from feature_extraction import extract_features, FEATURE_NAMES, _periodicity_features


OUT = "outputs"


def plot_example_light_curves(X, y, meta):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    titles_seen = set()
    plotted = 0
    for i in range(len(X)):
        kind = meta[i].get("kind")
        label = "Planet (periodic transit)" if y[i] == 1 else {
            "quiet": "No planet (quiet star)",
            "eclipsing_binary": "False positive: Eclipsing binary",
            "single_glitch": "False positive: Single glitch dip",
        }.get(kind, "No planet")

        if label in titles_seen:
            continue
        ax = axes.flat[plotted]
        ax.plot(TIME, X[i], lw=0.6, color="#2c7fb8")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Normalized flux")
        titles_seen.add(label)
        plotted += 1
        if plotted == 4:
            break

    fig.suptitle("Synthetic Light Curve Examples", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/example_light_curves.png", dpi=140)
    plt.close(fig)


def plot_phase_folded_example(X, y, meta):
    # pick a planet light curve where the periodicity search recovered the
    # true orbital period reasonably well, for a clean illustrative plot
    best_idx = None
    for i in range(len(y)):
        if y[i] != 1:
            continue
        feats = _periodicity_features(X[i])
        true_period = meta[i]["period"]
        ratio = feats["best_period"] / true_period
        # accept if detected period is close to the true period or a small
        # integer multiple/fraction of it (common in periodogram searches)
        if any(abs(ratio - k) < 0.08 or abs(ratio - 1 / k) < 0.08 for k in (1, 2, 3)):
            best_idx = i
            break
    if best_idx is None:
        best_idx = next(i for i in range(len(y)) if y[i] == 1)

    idx = best_idx
    flux = X[idx]
    feats = _periodicity_features(flux)
    detected_period = feats["best_period"]
    true_period = meta[idx]["period"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(TIME, flux, lw=0.6, color="#2c7fb8")
    axes[0].set_title(f"Raw light curve\n(true period = {true_period:.2f} d)")
    axes[0].set_xlabel("Time (days)")
    axes[0].set_ylabel("Normalized flux")

    phase_true = (TIME % true_period) / true_period
    order = np.argsort(phase_true)
    axes[1].scatter(phase_true[order], flux[order], s=6, color="#2c7fb8", alpha=0.6)
    axes[1].set_title(f"Folded at TRUE period\n({true_period:.2f} d) -- transit aligns")
    axes[1].set_xlabel("Phase")
    axes[1].set_ylabel("Normalized flux")

    phase_det = (TIME % detected_period) / detected_period
    order = np.argsort(phase_det)
    axes[2].scatter(phase_det[order], flux[order], s=6, color="#d95f0e", alpha=0.6)
    axes[2].set_title(f"Folded at DETECTED period\n({detected_period:.2f} d, periodogram)")
    axes[2].set_xlabel("Phase")
    axes[2].set_ylabel("Normalized flux")

    fig.suptitle("Periodicity Detection via Phase Folding", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/phase_folded_example.png", dpi=140)
    plt.close(fig)


def main():
    print("1) Generating synthetic dataset...")
    X, y, meta = generate_dataset(n_samples=1500, planet_fraction=0.5,
                                   confounder_fraction=0.5, seed=42)

    print("2) Extracting features...")
    feats = extract_features(X)

    print("3) Train/test split...")
    X_train, X_test, F_train, F_test, y_train, y_test = train_test_split(
        X, feats, y, test_size=0.25, random_state=42, stratify=y
    )

    # ---- Model 1: Random Forest on engineered features ----
    print("4) Training Random Forest on engineered features...")
    rf = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
    rf.fit(F_train, y_train)
    rf_proba = rf.predict_proba(F_test)[:, 1]
    rf_pred = rf.predict(F_test)

    # ---- Model 2: MLP on normalized raw flux ----
    print("5) Training MLP on raw normalized flux...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    mlp = MLPClassifier(hidden_layer_sizes=(128, 32), activation="relu",
                         max_iter=300, random_state=42, early_stopping=True)
    mlp.fit(X_train_s, y_train)
    mlp_proba = mlp.predict_proba(X_test_s)[:, 1]
    mlp_pred = mlp.predict(X_test_s)

    # ---- Evaluation ----
    results = {}
    for name, pred, proba in [("RandomForest_Features", rf_pred, rf_proba),
                               ("MLP_RawFlux", mlp_pred, mlp_proba)]:
        report = classification_report(y_test, pred, output_dict=True)
        auc = roc_auc_score(y_test, proba)
        results[name] = {
            "accuracy": report["accuracy"],
            "precision_planet": report["1"]["precision"],
            "recall_planet": report["1"]["recall"],
            "f1_planet": report["1"]["f1-score"],
            "roc_auc": auc,
        }
        print(f"\n--- {name} ---")
        print(f"Accuracy: {report['accuracy']:.3f} | "
              f"Precision(planet): {report['1']['precision']:.3f} | "
              f"Recall(planet): {report['1']['recall']:.3f} | "
              f"F1(planet): {report['1']['f1-score']:.3f} | "
              f"ROC-AUC: {auc:.3f}")

    with open(f"{OUT}/results.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- Plots ----
    print("\n6) Generating plots...")

    # Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        y_test, rf_pred, display_labels=["No Planet", "Planet"],
        ax=axes[0], colorbar=False, cmap="Blues")
    axes[0].set_title("Random Forest (features)")
    ConfusionMatrixDisplay.from_predictions(
        y_test, mlp_pred, display_labels=["No Planet", "Planet"],
        ax=axes[1], colorbar=False, cmap="Blues")
    axes[1].set_title("MLP (raw flux)")
    fig.suptitle("Confusion Matrices on Held-out Test Set", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/confusion_matrices.png", dpi=140)
    plt.close(fig)

    # ROC curves
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, proba in [("Random Forest (features)", rf_proba),
                         ("MLP (raw flux)", mlp_proba)]:
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/roc_curves.png", dpi=140)
    plt.close(fig)

    # Feature importance
    fig, ax = plt.subplots(figsize=(7, 5))
    importances = rf.feature_importances_
    order = np.argsort(importances)
    ax.barh(np.array(FEATURE_NAMES)[order], importances[order], color="#2c7fb8")
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(f"{OUT}/feature_importance.png", dpi=140)
    plt.close(fig)

    # Example light curves + phase folding
    plot_example_light_curves(X, y, meta)
    plot_phase_folded_example(X, y, meta)

    print("\nAll done. Plots + results.json saved to outputs/")


if __name__ == "__main__":
    main()
