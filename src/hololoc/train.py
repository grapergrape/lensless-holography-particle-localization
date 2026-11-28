"""Train all architectures on one (window, noise level, seed) condition.

    python -m hololoc.train --dataset data/master --output-root runs/clean \
        --window particle_narrow --noise-level clean --seed 42 --evaluate-test

One process loads each micro-batch once and feeds it to every architecture in
turn.  Every architecture keeps its own initialisation, AdamW optimizer,
update-based cosine schedule, GradScaler, validation history and
validation-best checkpoint; budget, data order and learning-rate schedule are
identical across architectures and conditions.

Protocol: a fixed budget of optimizer updates with no early stopping;
mixed-precision training with gradient-norm clipping; validation every N
updates in full float32; the checkpoint with the best validation score is
kept and, with ``--evaluate-test``, evaluated once on the locked test split in
full float32.  The input standardisation is fit on the unwindowed training
rows (as recorded by the camera for noisy levels) and shared by all windows.

Outputs, per architecture::

    <output-root>/<architecture>/<RUN_ID>/seed_<seed>/{model_best.pt, metrics.json, test_predictions.npz}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from . import config
from .camera import DetectorCamera, build_camera
from .data import (
    TARGET_FIELDS,
    HologramTorchDataset,
    TargetNormalizer,
    coordinate_ranges_um,
    create_loader,
    fit_input_normalizer,
    fit_input_normalizer_camera,
    resolve_cache_mode,
)
from .dataset import PARAMETER_FIELDS, HologramDataset, atomic_json, load_split
from .models import ARCHITECTURE_NAMES, create_model
from .provenance import runtime_provenance
from .windows import resolve_window


def model_init_seed(seed: int, architecture: str) -> int:
    """Deterministic 63-bit torch seed for one architecture's initialisation."""

    digest = hashlib.blake2b(f"{config.INIT_SEED_NAMESPACE}:{int(seed)}:{architecture}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def set_reproducible_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_camera(noise_level: str) -> DetectorCamera | None:
    """The camera of a noise level (None for ``clean``)."""

    camera = config.camera_config(noise_level)
    return None if camera is None else build_camera(**camera)


def run_output_dir(output_root: Path, architecture: str, run_id: str, seed: int) -> Path:
    return Path(output_root) / architecture / run_id / f"seed_{seed}"


def make_scheduler(optimizer: torch.optim.Optimizer, *, schedule: str, max_updates: int):
    if schedule == "constant":
        return None
    if schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_updates)
    raise ValueError(f"Unknown lr schedule: {schedule!r}")


def boundary_distance_m(parameters: np.ndarray, *, half_extent_x: float, half_extent_y: float) -> np.ndarray:
    """Lateral distance from particle centre to the nearest detector edge."""

    x = np.abs(parameters[:, PARAMETER_FIELDS.index("x_m")])
    y = np.abs(parameters[:, PARAMETER_FIELDS.index("y_m")])
    return np.minimum(half_extent_x - x, half_extent_y - y)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@dataclass
class EpochMetrics:
    loss: float
    mae_um: dict[str, float]
    rmse_um: dict[str, float]
    r2: dict[str, float]
    selection_score: float
    indices: np.ndarray | None = None
    predictions_mm: np.ndarray | None = None
    targets_mm: np.ndarray | None = None


def metrics_dict(metrics: EpochMetrics) -> dict[str, Any]:
    return {
        "loss": metrics.loss,
        "mae_um": metrics.mae_um,
        "rmse_um": metrics.rmse_um,
        "r2": metrics.r2,
        "selection_score": metrics.selection_score,
    }


def normalized_mae_score(mae_um: dict[str, float], ranges_um: dict[str, float]) -> float:
    """Checkpoint-selection score: mean over x, y, z of MAE divided by that axis' target range."""

    keys = ("x", "y", "z")
    if any(ranges_um[key] <= 0 for key in keys):
        raise ValueError("Coordinate ranges must be positive")
    return float(np.mean([mae_um[key] / ranges_um[key] for key in keys]))


def _metrics_from_arrays(
    *,
    loss_sum: float,
    n_samples: int,
    predicted_mm: np.ndarray,
    target_values_mm: np.ndarray,
    ranges_um: dict[str, float],
    indices: np.ndarray | None,
    collect_predictions: bool,
) -> EpochMetrics:
    residual_mm = predicted_mm - target_values_mm
    mae_um: dict[str, float] = {}
    rmse_um: dict[str, float] = {}
    r2: dict[str, float] = {}
    for column, key in enumerate(("x", "y", "z")):
        residual = residual_mm[:, column]
        target = target_values_mm[:, column]
        mae_um[key] = float(np.mean(np.abs(residual)) * 1e3)
        rmse_um[key] = float(np.sqrt(np.mean(np.square(residual))) * 1e3)
        denominator = float(np.sum(np.square(target - target.mean())))
        r2[key] = 1.0 - float(np.sum(np.square(residual))) / denominator if denominator > 0 else 0.0
    return EpochMetrics(
        loss=loss_sum / n_samples,
        mae_um=mae_um,
        rmse_um=rmse_um,
        r2=r2,
        selection_score=normalized_mae_score(mae_um, ranges_um),
        indices=indices,
        predictions_mm=predicted_mm if collect_predictions else None,
        targets_mm=target_values_mm if collect_predictions else None,
    )


# ---------------------------------------------------------------------------
# Multi-model training
# ---------------------------------------------------------------------------
@dataclass
class ModelSlot:
    name: str
    model: nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: Any
    scaler: torch.amp.GradScaler | None
    best_score: float = float("inf")
    best_update: int = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_validation: EpochMetrics | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    # pre-clip global gradient norms since the last validation
    grad_norms: list[float] = field(default_factory=list)
    clipped_updates: int = 0
    nonfinite_updates: int = 0
    # torch.compile'd forward of ``model`` (None = eager); state dicts always come from ``model``
    forward: Callable[[torch.Tensor], torch.Tensor] | None = None

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        return (self.forward or self.model)(images)


def summarise_gradients(slot: ModelSlot, clip_norm: float) -> dict[str, Any]:
    """Gradient-norm statistics since the last validation; resets the per-interval buffer."""

    norms = np.asarray(slot.grad_norms, dtype=np.float64)
    finite = norms[np.isfinite(norms)]
    summary = {
        "updates": int(len(norms)),
        "clipped": int(np.sum(finite > clip_norm)),
        "nonfinite": int(len(norms) - len(finite)),
        "norm_p50": float(np.median(finite)) if len(finite) else None,
        "norm_max": float(finite.max()) if len(finite) else None,
    }
    slot.clipped_updates += summary["clipped"]
    slot.nonfinite_updates += summary["nonfinite"]
    slot.grad_norms = []
    return summary


def evaluate_multi(
    slots: list[ModelSlot],
    loader,
    device: torch.device,
    target_normalizer: TargetNormalizer,
    ranges_um: dict[str, float],
    *,
    collect_predictions: bool = False,
    memory_format: torch.memory_format | None = None,
) -> dict[str, EpochMetrics]:
    """One full-float32 pass over ``loader``; every model sees each batch once."""

    criterion = nn.MSELoss()
    loss_sums = {slot.name: 0.0 for slot in slots}
    predictions: dict[str, list[np.ndarray]] = {slot.name: [] for slot in slots}
    targets: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    for slot in slots:
        slot.model.eval()
    with torch.no_grad():
        for images, target_normalized, target_mm, sample_indices in loader:
            images = images.to(device, non_blocking=True)
            if memory_format is not None:
                images = images.contiguous(memory_format=memory_format)
            target_normalized = target_normalized.to(device, non_blocking=True)
            for slot in slots:
                with torch.autocast(device_type=device.type, enabled=False):
                    output = slot(images)
                    loss = criterion(output, target_normalized)
                loss_sums[slot.name] += float(loss.item()) * len(images)
                output_cpu = output.detach().float().cpu()
                predictions[slot.name].append(target_normalizer.denormalize(output_cpu).numpy())
            targets.append(target_mm.numpy())
            if collect_predictions:
                indices.append(np.asarray(sample_indices))
    target_values_mm = np.concatenate(targets)
    index_array = np.concatenate(indices) if indices else None
    return {
        slot.name: _metrics_from_arrays(
            loss_sum=loss_sums[slot.name],
            n_samples=len(loader.dataset),
            predicted_mm=np.concatenate(predictions[slot.name]),
            target_values_mm=target_values_mm,
            ranges_um=ranges_um,
            indices=index_array,
            collect_predictions=collect_predictions,
        )
        for slot in slots
    }


def train_update_budget(
    *,
    slots: list[ModelSlot],
    train_loader,
    val_loader,
    device: torch.device,
    target_normalizer: TargetNormalizer,
    ranges_um: dict[str, float],
    amp: bool,
    max_updates: int,
    val_interval: int,
    accumulation_steps: int,
    grad_clip_norm: float,
    memory_format: torch.memory_format | None = None,
) -> None:
    """Fixed update budget with per-architecture validation-best selection.

    One update = ``accumulation_steps`` micro-batches.  Before each optimizer
    step the global gradient norm of every model is clipped to
    ``grad_clip_norm`` (after ``GradScaler.unscale_``).  No early stopping: the
    whole budget is consumed so every architecture and condition is comparable.
    Results are stored on the slots.
    """

    if grad_clip_norm <= 0:
        raise ValueError("grad_clip_norm must be positive")
    criterion = nn.MSELoss()
    updates = 0
    micro_step = 0
    for slot in slots:
        slot.optimizer.zero_grad(set_to_none=True)
        slot.model.train()

    def validate_and_track(current_update: int) -> None:
        results = evaluate_multi(slots, val_loader, device, target_normalizer, ranges_um, memory_format=memory_format)
        for slot in slots:
            validation = results[slot.name]
            slot.model.train()
            row = {
                "update": current_update,
                "validation": metrics_dict(validation),
                "learning_rate": slot.optimizer.param_groups[0]["lr"],
                "gradient": summarise_gradients(slot, grad_clip_norm),
            }
            slot.history.append(row)
            print(json.dumps({"architecture": slot.name, **row}, sort_keys=True), flush=True)
            if validation.selection_score < slot.best_score:
                slot.best_score = validation.selection_score
                slot.best_update = current_update
                slot.best_validation = validation
                slot.best_state = {k: v.detach().cpu().clone() for k, v in slot.model.state_dict().items()}

    while updates < max_updates:
        for images, targets, _, _ in train_loader:
            images = images.to(device, non_blocking=True)
            if memory_format is not None:
                images = images.contiguous(memory_format=memory_format)
            targets = targets.to(device, non_blocking=True)
            for slot in slots:
                with torch.autocast(device_type=device.type, enabled=amp):
                    output = slot(images)
                    loss = criterion(output, targets)
                scaled = loss / accumulation_steps
                if slot.scaler is not None:
                    slot.scaler.scale(scaled).backward()
                else:
                    scaled.backward()
            micro_step += 1
            if micro_step % accumulation_steps == 0:
                for slot in slots:
                    if slot.scaler is not None:
                        slot.scaler.unscale_(slot.optimizer)
                    total_norm = torch.nn.utils.clip_grad_norm_(slot.model.parameters(), grad_clip_norm)
                    slot.grad_norms.append(float(total_norm))
                    if slot.scaler is not None:
                        slot.scaler.step(slot.optimizer)
                        slot.scaler.update()
                    else:
                        slot.optimizer.step()
                    slot.optimizer.zero_grad(set_to_none=True)
                    if slot.scheduler is not None:
                        slot.scheduler.step()
                updates += 1
                if updates % val_interval == 0 or updates >= max_updates:
                    validate_and_track(updates)
                if updates >= max_updates:
                    break
    for slot in slots:
        if slot.best_state is None or slot.best_validation is None:
            raise RuntimeError(f"{slot.name}: training produced no validation checkpoint; check the update budget")


def configure_compile() -> dict[str, Any]:
    """Room for every (architecture, train/eval, precision, batch shape) graph; never fall back to eager silently."""

    import torch._dynamo as dynamo

    settings: dict[str, Any] = {}
    for name, value in (("recompile_limit", 64), ("cache_size_limit", 64), ("accumulated_recompile_limit", 1024),
                        ("accumulated_cache_size_limit", 1024), ("fail_on_recompile_limit_hit", True)):
        if hasattr(dynamo.config, name):
            setattr(dynamo.config, name, value)
            settings[name] = value
    return settings


def compile_parity(slots: list[ModelSlot], loader, device: torch.device, memory_format: torch.memory_format | None) -> dict[str, float]:
    """Max |compiled - eager| of the normalised fp32 eval-mode outputs on the first batch of ``loader``."""

    images = next(iter(loader))[0].to(device)
    if memory_format is not None:
        images = images.contiguous(memory_format=memory_format)
    parity: dict[str, float] = {}
    with torch.no_grad():
        for slot in slots:
            slot.model.eval()
            parity[slot.name] = float((slot(images).float() - slot.model(images).float()).abs().max())
    return parity


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _validate_architectures(names: list[str]) -> tuple[str, ...]:
    if not names:
        raise ValueError("at least one architecture is required")
    if len(set(names)) != len(names):
        raise ValueError("architectures must be unique")
    unknown = [name for name in names if name not in ARCHITECTURE_NAMES]
    if unknown:
        raise ValueError(f"unknown architectures {unknown}; choose from {list(ARCHITECTURE_NAMES)}")
    return tuple(names)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset_directory = args.dataset.resolve()
    output_root = args.output_root.resolve()
    raw = HologramDataset(dataset_directory)
    train_indices, val_indices, test_indices, split_metadata = load_split(dataset_directory)
    architectures = _validate_architectures(list(args.architectures))
    condition = resolve_window(args.window, raw.spec.height, raw.spec.width)
    window_fn = None if condition.window is None else condition.window.window
    camera = resolve_camera(args.noise_level)
    camera_spec = None if camera is None else camera.config.describe()
    normalisation = {"kind": "groupnorm", "groups": int(args.norm_groups)}

    # Build every model from its own deterministic initialisation seed, THEN seed the run.
    models: dict[str, nn.Module] = {}
    init_seeds: dict[str, int] = {}
    for name in architectures:
        init_seeds[name] = model_init_seed(args.seed, name)
        torch.manual_seed(init_seeds[name])
        models[name] = create_model(name, output_dim=3, dropout_rate=args.dropout, norm_groups=args.norm_groups)

    run_config = {
        "window": args.window,
        "run_id": condition.run_id,
        "window_radius_m": condition.radius_m,
        "noise_level": args.noise_level,
        "camera": camera_spec,
        "dataset": str(dataset_directory),
        "dataset_spec": asdict(raw.spec),
        "seed": args.seed,
        "architectures": list(architectures),
        "train_samples": len(train_indices),
        "validation_samples": len(val_indices),
        "test_samples": len(test_indices),
        "max_updates": args.max_updates,
        "val_interval_updates": args.val_interval,
        "physical_microbatch": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "effective_batch": args.batch_size * args.accumulation_steps,
        "lr_schedule": args.lr_schedule,
        "grad_clip_norm": float(args.grad_clip_norm),
        "normalisation": normalisation,
        "torch_compile": bool(args.compile),
        "memory_format": args.memory_format,
        "cache_dtype": args.cache_dtype,
        "deterministic_algorithms": not args.allow_nondeterministic,
    }
    print(json.dumps(run_config, indent=2))

    set_reproducible_seed(args.seed, deterministic=not args.allow_nondeterministic)
    # Standardisation constants come from the UNWINDOWED training rows (as the camera records them for noisy levels).
    if camera is None:
        input_normalizer = fit_input_normalizer(raw, train_indices)
    else:
        input_normalizer = fit_input_normalizer_camera(raw, train_indices, camera, workers=args.workers)
    target_normalizer = TargetNormalizer.fit(raw, train_indices)
    ranges_um = coordinate_ranges_um(raw, train_indices)

    cache_dtype = np.dtype(args.cache_dtype)
    train_cache_mode = resolve_cache_mode(
        args.cache,
        selected_samples=len(train_indices) + len(val_indices),
        height=raw.spec.height,
        width=raw.spec.width,
        cache_dtype=cache_dtype,
    )
    val_cache_mode = train_cache_mode if args.val_cache == "auto" else args.val_cache

    def make_dataset(indices: np.ndarray, *, mode: str) -> HologramTorchDataset:
        return HologramTorchDataset(
            raw,
            indices,
            input_normalizer=input_normalizer,
            target_normalizer=target_normalizer,
            cache_mode=mode,
            cache_dtype=cache_dtype.name,
            window_fn=window_fn,
            window_background=config.WINDOW_BACKGROUND,
            camera_fn=camera,
        )

    train_dataset = make_dataset(train_indices, mode=train_cache_mode)
    val_dataset = make_dataset(val_indices, mode=val_cache_mode)
    train_loader = create_loader(
        train_dataset, batch_size=args.batch_size, workers=args.workers, shuffle=True, seed=args.seed
    )
    val_loader = create_loader(
        val_dataset, batch_size=args.batch_size, workers=args.workers, shuffle=False, seed=args.seed
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = bool(args.amp and device.type == "cuda")
    memory_format = torch.channels_last if args.memory_format == "channels_last" else None
    compile_settings = configure_compile() if args.compile else None
    slots: list[ModelSlot] = []
    for name in architectures:
        model = models[name].to(device)
        if memory_format is not None:
            model = model.to(memory_format=memory_format)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
            weight_decay=args.weight_decay,
        )
        scheduler = make_scheduler(optimizer, schedule=args.lr_schedule, max_updates=args.max_updates)
        scaler = torch.amp.GradScaler("cuda", enabled=amp) if amp else None
        forward = torch.compile(model, dynamic=False) if args.compile else None
        slots.append(ModelSlot(name=name, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, forward=forward))
    run_config.update({
        "cache_mode": train_cache_mode, "val_cache_mode": val_cache_mode, "device": device.type, "amp": amp,
        "torch_compile_settings": compile_settings,
    })

    start_time = time.time()
    train_update_budget(
        slots=slots,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        target_normalizer=target_normalizer,
        ranges_um=ranges_um,
        amp=amp,
        max_updates=args.max_updates,
        val_interval=args.val_interval,
        accumulation_steps=args.accumulation_steps,
        grad_clip_norm=float(args.grad_clip_norm),
        memory_format=memory_format,
    )
    training_seconds = time.time() - start_time
    for slot in slots:
        slot.model.load_state_dict(slot.best_state)
    parity = compile_parity(slots, val_loader, device, memory_format) if args.compile else None

    # Full-float32 inference on the locked test set with the validation-best weights.
    test_results: dict[str, EpochMetrics] | None = None
    if args.evaluate_test:
        test_dataset = make_dataset(test_indices, mode="mmap")
        test_loader = create_loader(
            test_dataset, batch_size=args.batch_size, workers=args.workers, shuffle=False, seed=args.seed
        )
        for slot in slots:
            slot.model = slot.model.float()
        test_results = evaluate_multi(
            slots, test_loader, device, target_normalizer, ranges_um,
            collect_predictions=True, memory_format=memory_format,
        )
    elapsed = time.time() - start_time

    provenance = runtime_provenance()
    half_x = config.PIXEL_PITCH_M * (raw.spec.width - 1) / 2.0
    half_y = config.PIXEL_PITCH_M * (raw.spec.height - 1) / 2.0
    results: dict[str, dict[str, Any]] = {}
    for slot in slots:
        output_directory = run_output_dir(output_root, slot.name, condition.run_id, args.seed)
        output_directory.mkdir(parents=True, exist_ok=True)
        test_metrics = None
        if test_results is not None:
            test_result = test_results[slot.name]
            test_metrics = metrics_dict(test_result)
            indices = np.asarray(test_result.indices, dtype=np.int64)
            params = np.asarray(raw.parameters[indices], dtype=np.float64)
            np.savez_compressed(
                output_directory / "test_predictions.npz",
                sample_indices=indices,
                sample_ids=np.asarray(raw.seeds[indices], dtype=np.uint64),
                predictions_mm=np.asarray(test_result.predictions_mm, dtype=np.float32),
                targets_mm=np.asarray(test_result.targets_mm, dtype=np.float32),
                diameter_m=params[:, PARAMETER_FIELDS.index("diameter_m")],
                n_sphere=params[:, PARAMETER_FIELDS.index("n_sphere")],
                depth_m=params[:, PARAMETER_FIELDS.index("z_m")],
                boundary_distance_m=boundary_distance_m(params, half_extent_x=half_x, half_extent_y=half_y),
            )
        result = {
            "config": {
                **run_config,
                "architecture": slot.name,
                "model_spec": slot.model.model_spec,
                "parameters": slot.model.count_parameters(),
                "init_seed": init_seeds[slot.name],
            },
            "optimizer": {
                "name": "AdamW",
                "learning_rate": args.learning_rate,
                "betas": [args.beta1, args.beta2],
                "eps": args.eps,
                "weight_decay": args.weight_decay,
            },
            "input_normalizer": asdict(input_normalizer),
            "target_normalizer": asdict(target_normalizer),
            "coordinate_ranges_um": ranges_um,
            "split_manifest": split_metadata,
            "best_update": slot.best_update,
            "best_validation": metrics_dict(slot.best_validation),
            "test_metrics": test_metrics,
            "history": slot.history,
            "gradient_clipping": {
                "max_norm": float(args.grad_clip_norm),
                "clipped_updates": slot.clipped_updates,
                "nonfinite_updates": slot.nonfinite_updates,
                "total_updates": args.max_updates,
            },
            "compile_parity_max_abs_diff": None if parity is None else parity[slot.name],
            "elapsed_seconds": elapsed,
            "training_seconds": training_seconds,
            "runtime_provenance": provenance,
        }
        checkpoint = {
            "model_state_dict": slot.best_state,
            "architecture": slot.name,
            "model_spec": slot.model.model_spec,
            "normalisation": normalisation,
            "window": args.window,
            "condition": condition.run_id,
            "fixed_radius_m": condition.radius_m,
            "noise_level": args.noise_level,
            "camera": camera_spec,
            "target_fields": list(TARGET_FIELDS),
            "input_normalizer": asdict(input_normalizer),
            "target_normalizer": asdict(target_normalizer),
            "dataset_spec": asdict(raw.spec),
            "split_manifest": split_metadata,
            "seed": args.seed,
            "best_update": slot.best_update,
        }
        temporary_checkpoint = output_directory / "model_best.pt.tmp"
        torch.save(checkpoint, temporary_checkpoint)
        temporary_checkpoint.replace(output_directory / "model_best.pt")
        atomic_json(output_directory / "metrics.json", json.loads(json.dumps(result, default=_json_default)))
        results[slot.name] = result
    return results


def build_parser() -> argparse.ArgumentParser:
    training = config.TRAINING
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset directory (unwindowed, noise-free)")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="Root receiving <architecture>/<RUN_ID>/seed_<seed>/")
    parser.add_argument("--window", choices=tuple(config.WINDOW_RADIUS_M), required=True)
    parser.add_argument("--noise-level", choices=tuple(config.NOISE_LEVELS), required=True,
                        help="Camera applied after the window; 'clean' = noise-free intensity")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--architectures", nargs="+", default=list(config.ARCHITECTURES),
                        help="Architectures trained together on every batch (default: all four)")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Evaluate the validation-best checkpoints on the locked test split")
    parser.add_argument("--max-updates", type=int, default=training["max_updates"])
    parser.add_argument("--val-interval", type=int, default=training["val_interval_updates"])
    parser.add_argument("--batch-size", type=int, default=training["physical_microbatch"], help="Physical micro-batch")
    parser.add_argument("--accumulation-steps", type=int, default=training["accumulation_steps"])
    parser.add_argument("--learning-rate", type=float, default=training["learning_rate"])
    parser.add_argument("--beta1", type=float, default=training["betas"][0])
    parser.add_argument("--beta2", type=float, default=training["betas"][1])
    parser.add_argument("--eps", type=float, default=training["eps"])
    parser.add_argument("--weight-decay", type=float, default=training["weight_decay"])
    parser.add_argument("--dropout", type=float, default=training["dropout"])
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--grad-clip-norm", type=float, default=training["grad_clip_norm"])
    parser.add_argument("--norm-groups", type=int, default=training["groupnorm_groups"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", choices=("auto", "ram", "mmap"), default="auto",
                        help="Training-partition cache (auto: RAM only if it fits comfortably)")
    parser.add_argument("--val-cache", choices=("auto", "ram", "mmap"), default="ram")
    parser.add_argument("--cache-dtype", choices=("float16", "float32"), default="float32")
    parser.add_argument("--memory-format", choices=("contiguous", "channels_last"), default="channels_last")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="Mixed-precision training compute (validation and test are always float32)")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                        help="torch.compile every forward pass (GroupNorm is about 2x slower without it)")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--allow-nondeterministic", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
