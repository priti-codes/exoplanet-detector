"""
Interactive Demo: AI Exoplanet Detector
=========================================
A Gradio web app that lets you:
  - Generate a random synthetic light curve (planet / quiet star / eclipsing
    binary / glitch) and see the model's prediction
  - Tune transit parameters (period, depth, noise) yourself and watch the
    prediction change live
  - Upload your own light curve as a CSV with columns: time, flux

Run with:
    python3 app.py
Then open the printed local URL in your browser.
"""

import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_generator import (
    generate_dataset, TIME, N_POINTS,
    _add_stellar_variability, _add_white_noise, _add_outliers,
    _add_periodic_box_transit, _add_eclipsing_binary, _add_single_glitch_dip,
)
from inference import ExoplanetDetector

detector = ExoplanetDetector()


def make_plot(result, title_extra=""):
    flux = result["flux"]
    period = result["detected_period_days"]
    phase = (TIME % period) / period
    order = np.argsort(phase)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(TIME, flux, lw=0.7, color="#2c7fb8")
    axes[0].set_title("Light curve")
    axes[0].set_xlabel("Time (days)")
    axes[0].set_ylabel("Normalized flux")

    axes[1].scatter(phase[order], flux[order], s=6, color="#d95f0e", alpha=0.6)
    axes[1].set_title(f"Folded @ detected period = {period:.2f} d")
    axes[1].set_xlabel("Phase")
    axes[1].set_ylabel("Normalized flux")

    prob = result["probability"]
    fig.suptitle(
        f"{title_extra}Prediction: {result['label']}  (P(planet) = {prob:.3f})",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    return fig


def predict_random(category):
    """Generate one fresh light curve of the chosen category and run the model."""
    rng = np.random.default_rng()
    flux = np.ones(N_POINTS)
    flux = _add_stellar_variability(flux, rng)
    flux, _ = _add_white_noise(flux, rng)
    flux = _add_outliers(flux, rng)

    if category == "Planet":
        flux, _ = _add_periodic_box_transit(flux, rng)
    elif category == "Eclipsing binary (false positive)":
        flux, _ = _add_eclipsing_binary(flux, rng)
    elif category == "Single glitch (false positive)":
        flux, _ = _add_single_glitch_dip(flux, rng)
    # else "Quiet star": no extra signal injected

    result = detector.predict(flux)
    return make_plot(result, title_extra=f"[Generated: {category}]  ")


def predict_custom(period, depth_pct, noise_ppm):
    """Build a light curve with user-chosen transit parameters and run the model."""
    rng = np.random.default_rng()
    flux = np.ones(N_POINTS)
    flux = _add_stellar_variability(flux, rng, max_amp=0.005)  # mild variability
    flux += rng.normal(0, noise_ppm / 1e6, size=flux.shape)

    depth = depth_pct / 100.0
    duration = 0.04 * period
    t0 = rng.uniform(0, period)
    phase = (TIME - t0) % period
    in_transit = phase < duration
    in_transit |= (period - phase) < duration
    flux[in_transit] -= depth

    result = detector.predict(flux)
    return make_plot(result, title_extra=f"[Custom: P={period:.1f}d, depth={depth_pct:.2f}%]  ")


def predict_csv(file_obj):
    """Load a user-uploaded CSV with columns time,flux and run the model.
    Flux is resampled/interpolated onto the 500-point grid the model expects."""
    import pandas as pd
    df = pd.read_csv(file_obj.name)
    t = df.iloc[:, 0].values.astype(float)
    f = df.iloc[:, 1].values.astype(float)

    # Normalize uploaded flux to mean ~1 if it isn't already
    if abs(np.median(f) - 1.0) > 0.5:
        f = f / np.median(f)

    # Resample onto the model's 500-point time grid (0-249.5 days)
    t_rel = t - t.min()
    t_rel = t_rel / t_rel.max() * TIME.max()
    flux_resampled = np.interp(TIME, t_rel, f)

    result = detector.predict(flux_resampled)
    return make_plot(result, title_extra="[Uploaded light curve]  ")


with gr.Blocks(title="AI Exoplanet Detector") as demo:
    gr.Markdown(
        "# 🪐 AI-Enabled Exoplanet Detector\n"
        "Prototype for BAH 2026 Problem Statement #7 — "
        "*AI-enabled Detection of Exoplanets from Noisy Astronomical Light Curves*.\n\n"
        "Model: Hybrid CNN (raw flux + engineered periodicity/statistical features), "
        "trained on synthetic light curves. 92% accuracy / 0.964 ROC-AUC on held-out test data."
    )

    with gr.Tab("Random Example"):
        gr.Markdown("Generate a fresh light curve from one of four categories and see the prediction.")
        category = gr.Radio(
            ["Planet", "Quiet star", "Eclipsing binary (false positive)", "Single glitch (false positive)"],
            value="Planet", label="Light curve category",
        )
        btn1 = gr.Button("Generate & Predict")
        plot1 = gr.Plot()
        btn1.click(predict_random, inputs=category, outputs=plot1)

    with gr.Tab("Custom Transit"):
        gr.Markdown("Design your own transit signal and see if the model catches it.")
        period = gr.Slider(2, 45, value=10, step=0.5, label="Orbital period (days)")
        depth = gr.Slider(0.05, 3.0, value=0.5, step=0.05, label="Transit depth (%)")
        noise = gr.Slider(100, 3000, value=800, step=50, label="Noise level (ppm)")
        btn2 = gr.Button("Generate & Predict")
        plot2 = gr.Plot()
        btn2.click(predict_custom, inputs=[period, depth, noise], outputs=plot2)

    with gr.Tab("Upload Your Own"):
        gr.Markdown(
            "Upload a CSV with two columns: `time` (days) and `flux` (normalized brightness). "
            "It will be resampled to fit the model's expected input length."
        )
        file_in = gr.File(label="Light curve CSV", file_types=[".csv"])
        btn3 = gr.Button("Predict")
        plot3 = gr.Plot()
        btn3.click(predict_csv, inputs=file_in, outputs=plot3)


if __name__ == "__main__":
    demo.launch()
