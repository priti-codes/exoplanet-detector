"""
Synthetic Light Curve Generator
================================
Generates realistic, noisy stellar brightness (flux) time series that mimic
data from missions like Kepler / TESS, for the BAH 2026 challenge:
"AI-enabled Detection of Exoplanets from Noisy Astronomical Light Curves".

No external data download is required -- everything is simulated using
well-established astrophysical models of:
  - White (photon) noise
  - Red noise / stellar variability (starspots, pulsations) via sums of sinusoids
  - Occasional outliers (cosmic-ray hits, instrumental glitches)
  - Periodic box-shaped transit dips (planet signal)
  - "Confounder" classes that mimic planets but aren't:
        * Eclipsing binaries (deeper, V-shaped periodic dips)
        * Single non-periodic dips (flares / one-off glitches)

Each light curve is a normalized flux array (mean ~ 1.0).
Labels:
    0 = no planet
    1 = planet (periodic transit present)
"""

import numpy as np


N_POINTS = 500          # number of cadence points per light curve (e.g. ~250 days at 12hr cadence)
CADENCE = 0.5            # days between observations
TIME = np.arange(N_POINTS) * CADENCE  # time axis in days


def _add_stellar_variability(flux, rng, n_modes=3, max_amp=0.01, period_range=(5, 120)):
    """Add low-frequency 'red noise' from starspots / pulsations."""
    for _ in range(n_modes):
        amp = rng.uniform(0, max_amp)
        period = rng.uniform(*period_range)
        phase = rng.uniform(0, 2 * np.pi)
        flux += amp * np.sin(2 * np.pi * TIME / period + phase)
    return flux


def _add_white_noise(flux, rng, sigma_range=(0.0005, 0.0025)):
    sigma = rng.uniform(*sigma_range)
    flux += rng.normal(0, sigma, size=flux.shape)
    return flux, sigma


def _add_outliers(flux, rng, prob=0.01, max_amp=0.02):
    mask = rng.random(flux.shape) < prob
    spikes = rng.choice([-1, 1], size=flux.shape) * rng.uniform(0.005, max_amp, size=flux.shape)
    flux[mask] += spikes[mask]
    return flux


def _add_periodic_box_transit(flux, rng, period_range=(3, 40), depth_range=(0.0015, 0.02),
                               duration_frac_range=(0.02, 0.06)):
    """Inject a periodic box-shaped dip (planet transit)."""
    period = rng.uniform(*period_range)
    depth = rng.uniform(*depth_range)
    duration = rng.uniform(*duration_frac_range) * period
    t0 = rng.uniform(0, period)  # phase offset of first transit

    phase = (TIME - t0) % period
    in_transit = phase < duration
    # also catch the wrap-around case near phase==period
    in_transit |= (period - phase) < duration

    flux[in_transit] -= depth
    return flux, dict(period=period, depth=depth, duration=duration, kind="planet")


def _add_eclipsing_binary(flux, rng, period_range=(1, 15), depth_range=(0.03, 0.15),
                           duration_frac_range=(0.03, 0.08)):
    """Inject a deeper, V-shaped periodic dip -- a classic false-positive source."""
    period = rng.uniform(*period_range)
    depth = rng.uniform(*depth_range)
    duration = rng.uniform(*duration_frac_range) * period
    t0 = rng.uniform(0, period)

    phase = (TIME - t0) % period
    dist = np.minimum(phase, period - phase)
    # V-shaped (linear) ingress/egress instead of flat box
    shape = np.clip(1 - dist / (duration / 2), 0, 1)
    flux -= depth * shape
    return flux, dict(period=period, depth=depth, duration=duration, kind="eclipsing_binary")


def _add_single_glitch_dip(flux, rng, depth_range=(0.005, 0.03), width_range=(2, 15)):
    """A single non-periodic dip -- e.g. a flare dip or instrumental glitch."""
    depth = rng.uniform(*depth_range)
    width = int(rng.uniform(*width_range))
    start = rng.integers(0, N_POINTS - width)
    flux[start:start + width] -= depth
    return flux, dict(depth=depth, width=width, kind="single_glitch")


def generate_dataset(n_samples=1500, planet_fraction=0.5, confounder_fraction=0.5, seed=42):
    """
    Generate a synthetic light curve dataset.

    Parameters
    ----------
    n_samples : total number of light curves
    planet_fraction : fraction of samples that contain a real periodic planet transit (label=1)
    confounder_fraction : of the *non-planet* samples, the fraction that contain a
                           tricky confounder (eclipsing binary or glitch dip) instead
                           of plain noise. This makes the classification problem
                           realistically hard (not just "flat line vs dip").
    seed : RNG seed for reproducibility

    Returns
    -------
    X : ndarray (n_samples, N_POINTS) -- flux time series
    y : ndarray (n_samples,) -- 1 = planet, 0 = no planet
    meta : list of dicts with ground-truth parameters for each sample
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, N_POINTS))
    y = np.zeros(n_samples, dtype=int)
    meta = []

    n_planet = int(n_samples * planet_fraction)

    for i in range(n_samples):
        flux = np.ones(N_POINTS)
        flux = _add_stellar_variability(flux, rng)
        flux, sigma = _add_white_noise(flux, rng)
        flux = _add_outliers(flux, rng)

        info = {"sigma": sigma}

        if i < n_planet:
            flux, transit_info = _add_periodic_box_transit(flux, rng)
            info.update(transit_info)
            y[i] = 1
        else:
            # decide whether this negative sample gets a confounder
            if rng.random() < confounder_fraction:
                if rng.random() < 0.5:
                    flux, c_info = _add_eclipsing_binary(flux, rng)
                else:
                    flux, c_info = _add_single_glitch_dip(flux, rng)
                info.update(c_info)
            else:
                info["kind"] = "quiet"
            y[i] = 0

        X[i] = flux
        meta.append(info)

    # shuffle so planet/non-planet samples are interleaved
    order = rng.permutation(n_samples)
    X, y = X[order], y[order]
    meta = [meta[j] for j in order]

    return X, y, meta


if __name__ == "__main__":
    X, y, meta = generate_dataset(n_samples=1500)
    np.save("data/X.npy", X)
    np.save("data/y.npy", y)
    print(f"Generated {X.shape[0]} light curves, each with {X.shape[1]} points.")
    print(f"Planet fraction: {y.mean():.2%}")
    kinds = {}
    for m in meta:
        kinds[m.get("kind", "?")] = kinds.get(m.get("kind", "?"), 0) + 1
    print("Sample composition:", kinds)
