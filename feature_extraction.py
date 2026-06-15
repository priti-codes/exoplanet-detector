"""
Feature Extraction for Light Curve Classification
===================================================
Turns a raw flux time series into a compact feature vector that a classical
ML model (Random Forest) can use to separate "planet" from "no planet".

Two families of features:
  1. Statistical / shape features (mean, std, skew, kurtosis, depth of
     deepest dip, fraction of low-outlier points, etc.)
  2. Periodicity features via the Lomb-Scargle periodogram + phase folding,
     which is the same core idea used by real pipelines (e.g. Box Least
     Squares search) to detect repeating transit signals.
"""

import numpy as np
from scipy import stats
from scipy.signal import lombscargle

from data_generator import TIME, N_POINTS, CADENCE

# Candidate periods (days) to search -- covers the range used when injecting
# both planet transits (3-40d) and eclipsing binaries (1-15d).
PERIOD_GRID = np.linspace(0.5, 45, 300)
ANGULAR_FREQS = 2 * np.pi / PERIOD_GRID


def _basic_stats(flux):
    mean = np.mean(flux)
    std = np.std(flux)
    median = np.median(flux)
    mad = np.median(np.abs(flux - median))
    skew = stats.skew(flux)
    kurt = stats.kurtosis(flux)
    fmin = np.min(flux)
    depth_sigma = (mean - fmin) / std if std > 0 else 0.0
    frac_below_2sig = np.mean(flux < (mean - 2 * std))
    frac_below_3sig = np.mean(flux < (mean - 3 * std))
    return {
        "mean": mean,
        "std": std,
        "mad": mad,
        "skew": skew,
        "kurtosis": kurt,
        "min": fmin,
        "depth_sigma": depth_sigma,
        "frac_below_2sig": frac_below_2sig,
        "frac_below_3sig": frac_below_3sig,
    }


def _periodicity_features(flux, n_bins=20):
    centered = flux - np.mean(flux)
    power = lombscargle(TIME, centered, ANGULAR_FREQS, normalize=True)

    best_idx = np.argmax(power)
    best_period = PERIOD_GRID[best_idx]
    best_power = power[best_idx]

    # Phase-fold at the best period
    phase = (TIME % best_period) / best_period
    bin_idx = np.minimum((phase * n_bins).astype(int), n_bins - 1)

    binned_means = np.zeros(n_bins)
    for b in range(n_bins):
        sel = flux[bin_idx == b]
        binned_means[b] = sel.mean() if len(sel) > 0 else np.mean(flux)

    folded_depth = np.mean(flux) - np.min(binned_means)
    folded_std = np.std(binned_means)

    return {
        "best_period": best_period,
        "best_power": best_power,
        "folded_depth": folded_depth,
        "folded_std": folded_std,
    }


FEATURE_NAMES = [
    "mean", "std", "mad", "skew", "kurtosis", "min", "depth_sigma",
    "frac_below_2sig", "frac_below_3sig",
    "best_period", "best_power", "folded_depth", "folded_std",
]


def extract_features(X):
    """X: (n_samples, N_POINTS) -> feature matrix (n_samples, len(FEATURE_NAMES))"""
    n = X.shape[0]
    feats = np.zeros((n, len(FEATURE_NAMES)))
    for i in range(n):
        flux = X[i]
        row = {}
        row.update(_basic_stats(flux))
        row.update(_periodicity_features(flux))
        feats[i] = [row[name] for name in FEATURE_NAMES]
    return feats


if __name__ == "__main__":
    X = np.load("data/X.npy")
    y = np.load("data/y.npy")
    feats = extract_features(X)
    np.save("data/features.npy", feats)
    print(f"Extracted {feats.shape[1]} features for {feats.shape[0]} light curves.")
    print("Feature names:", FEATURE_NAMES)
