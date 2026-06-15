"""
Inference helper for the trained Hybrid CNN exoplanet detector.

Usage:
    from inference import ExoplanetDetector
    detector = ExoplanetDetector()
    result = detector.predict(flux_array)   # flux_array: 1D numpy array, length 500
    print(result["probability"], result["label"])
"""

import numpy as np
import torch
import joblib

from cnn_model import HybridCNN, normalize_flux_per_sample, DEVICE
from feature_extraction import extract_features, _periodicity_features, FEATURE_NAMES
from data_generator import TIME, N_POINTS


class ExoplanetDetector:
    def __init__(self, model_path="outputs/hybrid_cnn.pt",
                 scaler_path="outputs/feature_scaler.joblib"):
        self.scaler = joblib.load(scaler_path)
        self.model = HybridCNN(n_features=len(FEATURE_NAMES), use_features=True)
        self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        self.model.to(DEVICE)
        self.model.eval()

    def predict(self, flux):
        """
        flux : 1D numpy array of length N_POINTS (500), normalized brightness
               (mean ~ 1.0, as produced by data_generator or a real light curve
               resampled to 500 points).

        Returns a dict with the predicted probability/label, the engineered
        features, and phase-folding info useful for plotting.
        """
        flux = np.asarray(flux, dtype=float)
        assert flux.shape[0] == N_POINTS, f"Expected {N_POINTS} points, got {flux.shape[0]}"

        # Engineered features
        feats = extract_features(flux.reshape(1, -1))
        feats_scaled = self.scaler.transform(feats)

        # CNN input (per-sample normalized)
        flux_norm = normalize_flux_per_sample(flux.reshape(1, -1))

        flux_t = torch.tensor(flux_norm, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        feats_t = torch.tensor(feats_scaled, dtype=torch.float32).to(DEVICE)

        with torch.no_grad():
            logit = self.model(flux_t, feats_t)
            prob = torch.sigmoid(logit).item()

        # Periodicity info for plotting (phase fold at detected period)
        period_info = _periodicity_features(flux)

        return {
            "probability": prob,
            "label": "Planet candidate" if prob > 0.5 else "No planet detected",
            "features": dict(zip(FEATURE_NAMES, feats[0].tolist())),
            "detected_period_days": period_info["best_period"],
            "folded_depth": period_info["folded_depth"],
            "time": TIME,
            "flux": flux,
        }


if __name__ == "__main__":
    # Quick smoke test using a freshly generated synthetic light curve
    from data_generator import generate_dataset

    X, y, meta = generate_dataset(n_samples=5, seed=999)
    detector = ExoplanetDetector()
    for i in range(5):
        result = detector.predict(X[i])
        print(f"True label: {y[i]} ({meta[i].get('kind')}) -> "
              f"Predicted: {result['label']} (p={result['probability']:.3f}), "
              f"detected period={result['detected_period_days']:.2f} d")
