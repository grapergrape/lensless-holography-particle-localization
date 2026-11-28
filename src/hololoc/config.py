"""Frozen constants of the experiment.

Every number that defines the dataset, the windows, the camera and the
training protocol lives here.  The seed namespaces and run identifiers are
part of the published results: changing any of them changes the data, the
initial weights or the checkpoint paths.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

# ---------------------------------------------------------------------------
# Detector.  Even-grid convention: x_i = (i - (N - 1) / 2) * pitch.
# ---------------------------------------------------------------------------
PIXEL_PITCH_M = 2.5e-6
DETECTOR_N = 400

# ---------------------------------------------------------------------------
# Simulated scene: one sphere in water, plane-wave illumination, x-polarized.
# Positions are the particle centre relative to the detector centre.
# ---------------------------------------------------------------------------
PARTICLE = {
    "diameter_min_m": 0.25e-6,
    "diameter_max_m": 25.0e-6,
    "n_sphere_min": 1.35,
    "n_sphere_max": 1.60,
    "n_medium": 1.33,
    "wavelength_m": 550e-9,
}
POSITION = {
    "x_min_m": -100e-6,
    "x_max_m": 100e-6,
    "y_min_m": -30e-6,
    "y_max_m": 30e-6,
    "z_min_m": 1.0e-3,
    "z_max_m": 3.0e-3,
}
POLARIZATION = (1.0, 0.0)

# ---------------------------------------------------------------------------
# Dataset: 100 000 holograms, fixed train / validation / test split.
# ---------------------------------------------------------------------------
MASTER_SEED = 20260720
SAMPLE_SEED_NAMESPACE = "lensless-v2"  # frozen: part of every per-sample seed
N_SAMPLES = 100_000
SPLIT = {"train_count": 85_000, "val_count": 10_000, "test_count": 5_000, "seed": 20260720}

# ---------------------------------------------------------------------------
# Models and input windows.
# ---------------------------------------------------------------------------
ARCHITECTURES: tuple[str, ...] = ("raw_tiny", "raw_small", "raw_coord", "raw_hf_lite")
TRAINING_SEEDS: tuple[int, ...] = (42, 314, 2718, 101, 202)
INIT_SEED_NAMESPACE = "lensless-v5-init"  # frozen: part of every model-initialisation seed

# Cosine contrast window centred on the particle:
#   rho = hypot(x_i - x_p, y_j - y_p);  w = cos(pi/2 * rho / r) for rho < r else 0
#   I_windowed = background + (I - background) * w
# Value: window radius in metres (None = no window).
WINDOW_RADIUS_M: dict[str, float | None] = {
    "none": None,
    "particle_wide": 450e-6,
    "particle_narrow": 250e-6,
}
WINDOW_BACKGROUND = 1.0
# Folder name of each window condition in the run tree (as in the published checkpoints).
RUN_ID_BY_WINDOW: dict[str, str] = {
    "none": "V3-400-RAW",
    "particle_wide": "V5-400-PC-WIDE",
    "particle_narrow": "V5-400-PC-NARROW",
}

# ---------------------------------------------------------------------------
# Training protocol (identical for every architecture, window and noise level).
# ---------------------------------------------------------------------------
TRAINING = {
    "max_updates": 50_000,
    "val_interval_updates": 500,
    "physical_microbatch": 32,
    "accumulation_steps": 4,  # effective batch 128
    "learning_rate": 1e-3,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 1e-5,
    "dropout": 0.15,
    "grad_clip_norm": 1.0,
    "groupnorm_groups": 8,
}

# ---------------------------------------------------------------------------
# Camera (Sony IMX392 class sensor) and noise levels.
# The exposure is fixed: the brightest training pixel of the dataset
# (REFERENCE_MAX_INTENSITY, in units of the background intensity) is placed at
# 80 % of the ADC range.
# ---------------------------------------------------------------------------
CAMERA_SENSOR = {
    "bits": 12,
    "well_e": 10500,
    "readout_e": 2.25,
    "exposure_fill": 0.8,
    "reference_max_intensity": 1.8102744817733765,
}
# Models were trained on "clean" and on "max8bit"; "g0db" and "g24db" are evaluation-only levels.
NOISE_LEVELS: dict[str, dict[str, Any] | None] = {
    "clean": None,  # noise-free float32 intensity
    "max8bit": {"bits": 8, "conversion_gain_adu_per_e": 1.0},  # 8-bit output, 1 electron per count
    "g0db": {"gain_db": 0.0},  # 12-bit, full well fills the ADC
    "g24db": {"gain_db": 24.0},  # 12-bit, 24 dB gain
}
TRAINED_NOISE_LEVELS: tuple[str, ...] = ("clean", "max8bit")


def camera_config(level: str) -> dict[str, Any] | None:
    """Camera parameters of one noise level (None for the noise-free level)."""

    if level not in NOISE_LEVELS:
        raise ValueError(f"Unknown noise level {level!r}; choose one of {list(NOISE_LEVELS)}")
    overrides = NOISE_LEVELS[level]
    if overrides is None:
        return None
    return {**CAMERA_SENSOR, **deepcopy(overrides)}
