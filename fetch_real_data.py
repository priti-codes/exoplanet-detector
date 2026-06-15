"""
Fetch REAL Kepler Light Curves + Labels
==========================================
This script is meant to be run on YOUR machine (Colab, laptop, etc.) since
this sandbox doesn't have internet access to NASA's archives. It downloads
real labeled light curves and saves them in the exact same X.npy / y.npy
format produced by data_generator.py -- so feature_extraction.py,
train_evaluate.py, and cnn_model.py work UNCHANGED on real data.

SETUP (run these once):
    pip install lightkurve pandas

WHAT IT DOES:
  1. Queries NASA's Exoplanet Archive (Kepler "cumulative" KOI table) for a
     list of stars with a known disposition: CONFIRMED (label=1) or
     FALSE POSITIVE (label=0).
  2. For a sample of N_PER_CLASS stars from each, downloads the Kepler light
     curve via `lightkurve`, removes long-term trends (`.flatten()`), and
     normalizes it.
  3. Resamples every light curve onto the SAME 500-point / 250-day grid used
     by the synthetic data, so it's a drop-in replacement.
  4. Saves data/X_real.npy and data/y_real.npy.

NOTES:
  - This will take a while (each star download is a few MB, and some stars
    will fail / have no data -- the script skips those and keeps going).
  - Start with a small N_PER_CLASS (e.g. 20) to test the pipeline, then
    scale up to 100-300 per class for a real training run.
  - Real Kepler data is much "messier" than our synthetic data -- expect
    model accuracy to drop initially. That's normal and is itself a good
    finding to report ("synthetic-to-real gap").
"""

import time
import numpy as np
import pandas as pd

N_PER_CLASS = 30          # stars to download per class (start small!)
N_POINTS = 500             # must match data_generator.N_POINTS
WINDOW_DAYS = 250.0        # must match data_generator.TIME.max() + cadence


def fetch_koi_table():
    """Query the NASA Exoplanet Archive TAP service for KOI dispositions."""
    url = (
        "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
        "select+kepid,koi_disposition+from+cumulative"
        "&format=csv"
    )
    print("Querying NASA Exoplanet Archive KOI table...")
    df = pd.read_csv(url)
    return df


def select_targets(koi_df, n_per_class=N_PER_CLASS, seed=42):
    confirmed = koi_df[koi_df.koi_disposition == "CONFIRMED"]["kepid"].unique()
    false_pos = koi_df[koi_df.koi_disposition == "FALSE POSITIVE"]["kepid"].unique()

    rng = np.random.default_rng(seed)
    pick_conf = rng.choice(confirmed, size=min(n_per_class * 3, len(confirmed)), replace=False)
    pick_fp = rng.choice(false_pos, size=min(n_per_class * 3, len(false_pos)), replace=False)

    # over-sample by 3x because some downloads will fail / have no data
    targets = [(int(k), 1) for k in pick_conf] + [(int(k), 0) for k in pick_fp]
    return targets


def download_and_process(kepid):
    """Download, flatten, normalize, and resample one star's light curve."""
    import lightkurve as lk

    search = lk.search_lightcurve(f"KIC {kepid}", mission="Kepler", author="Kepler")
    if len(search) == 0:
        return None

    # Download a few quarters and stitch them together
    lcs = search[:3].download_all()
    if lcs is None or len(lcs) == 0:
        return None
    lc = lcs.stitch().remove_nans()

    # Remove long-term stellar trends, keep transit-scale dips
    lc = lc.flatten(window_length=401)

    time_days = lc.time.value
    flux = lc.flux.value

    if len(time_days) < 50:
        return None

    # Normalize to mean ~ 1.0
    flux = flux / np.nanmedian(flux)

    # Take the first WINDOW_DAYS of data and resample onto N_POINTS
    t0 = time_days.min()
    t_rel = time_days - t0
    mask = t_rel <= WINDOW_DAYS
    if mask.sum() < 50:
        return None

    target_grid = np.linspace(0, WINDOW_DAYS, N_POINTS, endpoint=False)
    flux_resampled = np.interp(target_grid, t_rel[mask], flux[mask])

    return flux_resampled


def main():
    koi_df = fetch_koi_table()
    targets = select_targets(koi_df)
    print(f"Selected {len(targets)} candidate targets "
          f"(over-sampled; will stop once N_PER_CLASS per class succeed)")

    X, y = [], []
    counts = {0: 0, 1: 0}

    for kepid, label in targets:
        if counts[label] >= N_PER_CLASS:
            continue
        try:
            flux = download_and_process(kepid)
        except Exception as e:
            print(f"  KIC {kepid}: failed ({e})")
            continue

        if flux is None:
            print(f"  KIC {kepid}: no usable data, skipping")
            continue

        X.append(flux)
        y.append(label)
        counts[label] += 1
        print(f"  KIC {kepid} (label={label}): OK  "
              f"[{counts[0]} no-planet / {counts[1]} planet collected]")

        if counts[0] >= N_PER_CLASS and counts[1] >= N_PER_CLASS:
            break

        time.sleep(0.5)  # be polite to the archive

    X = np.array(X)
    y = np.array(y)
    np.save("data/X_real.npy", X)
    np.save("data/y_real.npy", y)
    print(f"\nSaved {X.shape[0]} real light curves to data/X_real.npy / data/y_real.npy")
    print(f"Class balance: {counts}")
    print("\nNext step: point feature_extraction.py / cnn_model.py at these files "
          "(replace generate_dataset() output with np.load('data/X_real.npy'), "
          "np.load('data/y_real.npy')).")


if __name__ == "__main__":
    main()
