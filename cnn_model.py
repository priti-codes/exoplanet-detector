"""
Hybrid CNN for Exoplanet Light Curve Classification
=====================================================
Builds on the Random Forest / MLP baselines with a proper deep learning model:

  - CNN branch: 1D convolutions over the raw (normalized) flux time series,
    learning local "dip shape" patterns directly.
  - Feature branch: a small MLP over the 13 engineered features from
    feature_extraction.py (periodicity, depth, etc.)
  - These two branches are concatenated and fed through final dense layers
    -> "Hybrid CNN".

We also train a CNN-only variant (no engineered features) as an ablation,
so we can directly answer: "does combining domain features with a CNN help?"

Outputs (outputs/):
  - training_curves.png
  - model_comparison_confusion.png
  - model_comparison_roc.png
  - results_v2.json
  - hybrid_cnn.pt   (trained model weights)
"""

import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, roc_auc_score,
    ConfusionMatrixDisplay
)

from data_generator import generate_dataset
from feature_extraction import extract_features, FEATURE_NAMES

OUT = "outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def normalize_flux_per_sample(X):
    """Per-light-curve standardization: (flux - median) / std.
    Common in astro ML so the model focuses on *shape*, not absolute brightness."""
    med = np.median(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)
    return (X - med) / std


class LightCurveDataset(Dataset):
    def __init__(self, flux, feats, labels):
        self.flux = torch.tensor(flux, dtype=torch.float32).unsqueeze(1)  # (N,1,L)
        self.feats = torch.tensor(feats, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.flux[idx], self.feats[idx], self.labels[idx]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class CNNBranch(nn.Module):
    """1D CNN that turns a raw flux curve into a 32-dim embedding."""

    def __init__(self, embed_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64, embed_dim), nn.ReLU())

    def forward(self, x):
        x = self.net(x)
        return self.fc(x)


class FeatureBranch(nn.Module):
    """Small MLP that turns the 13 engineered features into a 16-dim embedding."""

    def __init__(self, in_dim=13, embed_dim=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 16), nn.ReLU(),
            nn.Linear(16, embed_dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.fc(x)


class HybridCNN(nn.Module):
    """CNN(raw flux) + MLP(engineered features) -> classifier head."""

    def __init__(self, n_features=13, use_features=True):
        super().__init__()
        self.use_features = use_features
        self.cnn = CNNBranch(embed_dim=32)
        in_dim = 32
        if use_features:
            self.feat_branch = FeatureBranch(n_features, embed_dim=16)
            in_dim += 16
        self.head = nn.Sequential(
            nn.Linear(in_dim, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, flux, feats):
        emb = self.cnn(flux)
        if self.use_features:
            f_emb = self.feat_branch(feats)
            emb = torch.cat([emb, f_emb], dim=1)
        return self.head(emb)


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------

def train_model(model, train_loader, val_loader, epochs=40, lr=1e-3, name="model"):
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss, n = 0.0, 0
        for flux, feats, labels in train_loader:
            flux, feats, labels = flux.to(DEVICE), feats.to(DEVICE), labels.to(DEVICE)
            opt.zero_grad()
            logits = model(flux, feats)
            loss = loss_fn(logits, labels)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(labels)
            n += len(labels)
        train_loss = total_loss / n

        model.eval()
        v_loss, v_correct, v_n = 0.0, 0, 0
        with torch.no_grad():
            for flux, feats, labels in val_loader:
                flux, feats, labels = flux.to(DEVICE), feats.to(DEVICE), labels.to(DEVICE)
                logits = model(flux, feats)
                loss = loss_fn(logits, labels)
                v_loss += loss.item() * len(labels)
                preds = (torch.sigmoid(logits) > 0.5).float()
                v_correct += (preds == labels).sum().item()
                v_n += len(labels)
        val_loss = v_loss / v_n
        val_acc = v_correct / v_n

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"[{name}] epoch {epoch+1:2d}/{epochs} "
                  f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

    model.load_state_dict(best_state)
    return model, history


def evaluate(model, loader):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for flux, feats, labels in loader:
            flux, feats = flux.to(DEVICE), feats.to(DEVICE)
            logits = model(flux, feats)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            all_probs.append(probs)
            all_labels.append(labels.numpy().ravel())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def metrics_from_probs(y_true, y_prob, threshold=0.5):
    y_true = y_true.astype(int)
    y_pred = (y_prob > threshold).astype(int)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    return {
        "accuracy": report["accuracy"],
        "precision_planet": report["1"]["precision"],
        "recall_planet": report["1"]["recall"],
        "f1_planet": report["1"]["f1-score"],
        "roc_auc": auc,
    }, y_pred


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("1) Generating larger synthetic dataset (4000 light curves)...")
    X, y, meta = generate_dataset(n_samples=4000, planet_fraction=0.5,
                                   confounder_fraction=0.5, seed=123)

    print("2) Extracting engineered features (this takes ~1 min)...")
    feats = extract_features(X)

    # Per-sample flux normalization for the CNN
    X_norm = normalize_flux_per_sample(X)

    # Train / val / test split: 70 / 15 / 15
    X_train, X_temp, F_train, F_temp, y_train, y_temp = train_test_split(
        X_norm, feats, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, F_val, F_test, y_val, y_test = train_test_split(
        X_temp, F_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    # Scale engineered features (fit on train only)
    scaler = StandardScaler()
    F_train_s = scaler.fit_transform(F_train)
    F_val_s = scaler.transform(F_val)
    F_test_s = scaler.transform(F_test)

    train_ds = LightCurveDataset(X_train, F_train_s, y_train)
    val_ds = LightCurveDataset(X_val, F_val_s, y_val)
    test_ds = LightCurveDataset(X_test, F_test_s, y_test)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128)
    test_loader = DataLoader(test_ds, batch_size=128)

    results = {}
    histories = {}

    # ---- Hybrid CNN (raw flux + engineered features) ----
    print("\n3) Training Hybrid CNN (flux + features)...")
    hybrid = HybridCNN(n_features=feats.shape[1], use_features=True)
    hybrid, hist = train_model(hybrid, train_loader, val_loader, epochs=40, name="HybridCNN")
    histories["HybridCNN"] = hist
    y_true, y_prob = evaluate(hybrid, test_loader)
    results["HybridCNN"], _ = metrics_from_probs(y_true, y_prob)
    torch.save(hybrid.state_dict(), f"{OUT}/hybrid_cnn.pt")

    import joblib
    joblib.dump(scaler, f"{OUT}/feature_scaler.joblib")

    # ---- CNN-only (ablation: raw flux, no engineered features) ----
    print("\n4) Training CNN-only (ablation, no engineered features)...")
    cnn_only = HybridCNN(n_features=feats.shape[1], use_features=False)
    cnn_only, hist2 = train_model(cnn_only, train_loader, val_loader, epochs=40, name="CNN_only")
    histories["CNN_only"] = hist2
    y_true2, y_prob2 = evaluate(cnn_only, test_loader)
    results["CNN_only"], _ = metrics_from_probs(y_true2, y_prob2)

    # ---- Random Forest baseline (engineered features only) on same split ----
    print("\n5) Training Random Forest baseline on same split...")
    rf = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
    rf.fit(F_train_s, y_train)
    rf_prob = rf.predict_proba(F_test_s)[:, 1]
    results["RandomForest"], _ = metrics_from_probs(y_test, rf_prob)

    print("\n=== Final comparison on held-out test set (600 samples) ===")
    for name, m in results.items():
        print(f"{name:14s} | acc={m['accuracy']:.3f} | "
              f"prec={m['precision_planet']:.3f} | rec={m['recall_planet']:.3f} | "
              f"f1={m['f1_planet']:.3f} | auc={m['roc_auc']:.3f}")

    with open(f"{OUT}/results_v2.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- Plots ----
    print("\n6) Generating plots...")

    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, hist in histories.items():
        axes[0].plot(hist["train_loss"], label=f"{name} train")
        axes[0].plot(hist["val_loss"], "--", label=f"{name} val")
        axes[1].plot(hist["val_acc"], label=name)
    axes[0].set_title("Loss curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Validation accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(fontsize=8)
    fig.suptitle("CNN Training Curves", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/training_curves.png", dpi=140)
    plt.close(fig)

    # ROC comparison
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, prob in [("Hybrid CNN (flux+features)", y_prob),
                        ("CNN-only (raw flux)", y_prob2),
                        ("Random Forest (features)", rf_prob)]:
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Model Comparison: ROC Curves")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/model_comparison_roc.png", dpi=140)
    plt.close(fig)

    # Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (name, prob) in zip(axes, [("Hybrid CNN", y_prob),
                                        ("CNN-only", y_prob2),
                                        ("Random Forest", rf_prob)]):
        pred = (prob > 0.5).astype(int)
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=["No Planet", "Planet"],
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    fig.suptitle("Confusion Matrices on Held-out Test Set (n=600)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/model_comparison_confusion.png", dpi=140)
    plt.close(fig)

    print("\nDone. See outputs/training_curves.png, model_comparison_roc.png, "
          "model_comparison_confusion.png, results_v2.json")


if __name__ == "__main__":
    main()
