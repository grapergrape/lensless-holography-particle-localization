"""Evaluate trained checkpoints on data recorded at one or more noise levels.

    python -m hololoc.evaluate --runs-root runs/clean --dataset data/master \
        --output analysis/clean_models --eval-levels clean max8bit g24db g0db

Every ``model_best.pt`` found under ``--runs-root`` is evaluated unchanged,
with its own input standardisation, on the selected split as the camera of
each evaluation level records it (particle-centred window first, then the
camera: the trainer's data path).  Inference is float32 with autocast off,
models in eval mode, not compiled.  The locked test split is only read with
``--split test --allow-test``.

Writes ``<output>/noise_eval.json`` and ``<output>/noise_eval.csv``.  The
``chance_train_mean`` rows are the error of always predicting the
training-partition mean.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import config
from .data import HologramTorchDataset, ScalarNormalizer, TargetNormalizer, create_loader
from .dataset import PARAMETER_FIELDS, HologramDataset, load_split
from .models import create_model
from .train import resolve_camera, run_output_dir
from .windows import resolve_window

DIAMETER_BINS_UM = ((0.25, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 25.0))
AXES = ("x", "y", "z")


def load_checkpoint(path: Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuild the model of a ``model_best.pt`` and load its weights."""

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    normalisation = checkpoint.get("normalisation") or {}
    if normalisation.get("kind") != "groupnorm":
        raise ValueError(f"{path}: not a GroupNorm checkpoint")
    model = create_model(checkpoint["architecture"], output_dim=3,
                         dropout_rate=checkpoint["model_spec"]["dropout_rate"],
                         norm_groups=int(normalisation["groups"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint


def errors_um(predictions_mm: np.ndarray, targets_mm: np.ndarray, diameters_um: np.ndarray) -> dict[str, Any]:
    absolute = np.abs(predictions_mm - targets_mm) * 1e3
    result: dict[str, Any] = {
        "mae_um": {axis: float(absolute[:, i].mean()) for i, axis in enumerate(AXES)},
        "median_ae_um": {axis: float(np.median(absolute[:, i])) for i, axis in enumerate(AXES)},
        "z_mae_by_diameter_um": {},
    }
    for low, high in DIAMETER_BINS_UM:
        mask = (diameters_um >= low) & (diameters_um < high)
        result["z_mae_by_diameter_um"][f"{low:g}-{high:g}"] = float(absolute[mask, 2].mean()) if mask.any() else None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, required=True,
                        help="Run tree of one training level: <architecture>/<RUN_ID>/seed_<seed>/model_best.pt")
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset directory (unwindowed, noise-free)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-levels", nargs="+", default=["clean", "max8bit", "g24db", "g0db"],
                        choices=tuple(config.NOISE_LEVELS))
    parser.add_argument("--windows", nargs="+", default=list(config.WINDOW_RADIUS_M), choices=tuple(config.WINDOW_RADIUS_M))
    parser.add_argument("--architectures", nargs="+", default=list(config.ARCHITECTURES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(config.TRAINING_SEEDS))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true", help="Required to read the locked test split")
    parser.add_argument("--rows", type=int, default=None, help="First N rows of the split (default: all)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        parser.error("--split test reads the locked test set; pass --allow-test only for final reporting")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    raw = HologramDataset(args.dataset)
    train_indices, val_indices, test_indices, _ = load_split(args.dataset)
    rows = np.asarray(val_indices if args.split == "val" else test_indices, dtype=np.int64)
    if args.rows is not None:
        rows = rows[: args.rows]
    diameters_um = np.asarray(raw.parameters[rows, PARAMETER_FIELDS.index("diameter_m")], dtype=np.float64) * 1e6
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    results: list[dict[str, Any]] = []

    for window in args.windows:
        condition = resolve_window(window, raw.spec.height, raw.spec.width)
        window_fn = None if condition.window is None else condition.window.window
        loaded = []
        for architecture in args.architectures:
            for seed in args.seeds:
                path = run_output_dir(args.runs_root, architecture, condition.run_id, seed) / "model_best.pt"
                if path.exists():
                    model, checkpoint = load_checkpoint(path)
                    loaded.append((architecture, seed, model.to(device).float().eval(), checkpoint))
        if not loaded:
            print(f"[{condition.run_id}] no finished runs under {args.runs_root}", flush=True)
            continue
        input_normalizer = ScalarNormalizer(**loaded[0][3]["input_normalizer"])
        target_normalizer = TargetNormalizer(**{k: tuple(v) for k, v in loaded[0][3]["target_normalizer"].items()})
        for _, _, _, checkpoint in loaded:
            if checkpoint["input_normalizer"] != loaded[0][3]["input_normalizer"]:
                raise SystemExit(f"{condition.run_id}: runs disagree on the input standardisation")
        target_columns = [PARAMETER_FIELDS.index(field) for field in target_normalizer.fields]
        targets_mm = np.asarray(raw.parameters[rows][:, target_columns], dtype=np.float64) * 1e3
        train_mean_mm = np.asarray(raw.parameters[train_indices][:, target_columns], dtype=np.float64).mean(axis=0) * 1e3
        chance = errors_um(np.broadcast_to(train_mean_mm, targets_mm.shape), targets_mm, diameters_um)

        for level in args.eval_levels:
            camera = resolve_camera(level)
            dataset = HologramTorchDataset(raw, rows, input_normalizer=input_normalizer, target_normalizer=target_normalizer,
                                           cache_mode="mmap", window_fn=window_fn,
                                           window_background=config.WINDOW_BACKGROUND, camera_fn=camera)
            loader = create_loader(dataset, batch_size=args.batch_size, workers=args.workers, shuffle=False, seed=0)
            outputs: dict[tuple[str, int], list[np.ndarray]] = {(a, s): [] for a, s, _, _ in loaded}
            order: list[np.ndarray] = []
            t0 = time.time()
            with torch.no_grad():
                for images, _, _, indices in loader:
                    images = images.to(device).contiguous(memory_format=torch.channels_last)
                    for architecture, seed, model, _ in loaded:
                        outputs[(architecture, seed)].append(target_normalizer.denormalize(model(images).float().cpu()).numpy())
                    order.append(np.asarray(indices))
            if not np.array_equal(np.concatenate(order), rows):
                raise RuntimeError("loader order differs from the requested rows")
            for architecture, seed, _, checkpoint in loaded:
                predictions_mm = np.concatenate(outputs[(architecture, seed)]).astype(np.float64)
                entry = {
                    "trained_level": checkpoint.get("noise_level"),
                    "eval_level": level,
                    "condition": condition.run_id,
                    "window": window,
                    "architecture": architecture,
                    "seed": seed,
                    "best_update": checkpoint.get("best_update"),
                    **errors_um(predictions_mm, targets_mm, diameters_um),
                }
                results.append(entry)
                print(f"[{condition.run_id}] {level:7s} {architecture:12s} s{seed:<5d} MAE x/y/z um "
                      f"{entry['mae_um']['x']:7.2f} {entry['mae_um']['y']:6.2f} {entry['mae_um']['z']:8.2f}", flush=True)
            print(f"[{condition.run_id}] {level} done in {time.time() - t0:.0f} s; chance z MAE {chance['mae_um']['z']:.1f} um", flush=True)
        results.append({"eval_level": "chance_train_mean", "condition": condition.run_id, "window": window, **chance})

    cameras = {level: resolve_camera(level) for level in args.eval_levels}
    summary = {
        "runs_root": str(args.runs_root),
        "split": args.split,
        "rows": int(len(rows)),
        "eval_levels": args.eval_levels,
        "cameras": {level: (None if camera is None else camera.config.describe()) for level, camera in cameras.items()},
        "inference": "float32, autocast off, eval mode, eager; each checkpoint's own input standardisation",
        "data_path": "dataset row -> particle-centred window -> camera of the eval level -> standardisation",
        "chance_reference": "constant prediction = training-partition mean of each target",
        "elapsed_seconds": time.time() - started,
        "results": results,
    }
    (args.output / "noise_eval.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    with (args.output / "noise_eval.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        bins = [f"{low:g}-{high:g}" for low, high in DIAMETER_BINS_UM]
        writer.writerow(["condition", "eval_level", "architecture", "seed", "mae_x_um", "mae_y_um", "mae_z_um", "median_z_um",
                         *[f"z_mae_d{b}_um" for b in bins]])
        for r in results:
            writer.writerow([r["condition"], r["eval_level"], r.get("architecture", ""), r.get("seed", ""),
                             *[f"{r['mae_um'][a]:.4f}" for a in AXES], f"{r['median_ae_um']['z']:.4f}",
                             *["" if r["z_mae_by_diameter_um"][b] is None else f"{r['z_mae_by_diameter_um'][b]:.4f}" for b in bins]])
    print(f"wrote {args.output} in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
