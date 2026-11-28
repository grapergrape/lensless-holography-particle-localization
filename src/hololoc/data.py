"""Training data path: dataset row -> window -> camera -> standardisation -> tensor."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .dataset import PARAMETER_FIELDS, HologramDataset

TARGET_FIELDS = ("x_m", "y_m", "z_m")


@dataclass(frozen=True)
class ScalarNormalizer:
    mean: float
    std: float

    def validate(self) -> None:
        if not math.isfinite(self.mean) or not math.isfinite(self.std) or self.std <= 0:
            raise ValueError("Normalizer mean/std must be finite and std must be positive")


@dataclass(frozen=True)
class TargetNormalizer:
    """Per-axis z-score of the targets in millimetres."""

    fields: tuple[str, ...]
    mean_mm: tuple[float, ...]
    std_mm: tuple[float, ...]

    @classmethod
    def fit(
        cls,
        raw: HologramDataset,
        indices: np.ndarray,
        fields: Sequence[str] = TARGET_FIELDS,
    ) -> "TargetNormalizer":
        columns = [PARAMETER_FIELDS.index(field) for field in fields]
        values_mm = np.asarray(raw.parameters[indices][:, columns], dtype=np.float64) * 1e3
        mean = values_mm.mean(axis=0)
        std = values_mm.std(axis=0)
        if np.any(std <= 0):
            raise ValueError("Target standard deviation must be positive")
        return cls(tuple(fields), tuple(mean.tolist()), tuple(std.tolist()))

    def normalize(self, values_mm: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean_mm, dtype=values_mm.dtype, device=values_mm.device)
        std = torch.as_tensor(self.std_mm, dtype=values_mm.dtype, device=values_mm.device)
        return (values_mm - mean) / std

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean_mm, dtype=values.dtype, device=values.device)
        std = torch.as_tensor(self.std_mm, dtype=values.dtype, device=values.device)
        return values * std + mean


def fit_input_normalizer(
    raw: HologramDataset,
    indices: np.ndarray,
    *,
    chunk_size: int = 2048,
) -> ScalarNormalizer:
    """One global mean/std over every pixel of the given (unwindowed) rows, in float64."""

    total = 0.0
    total_squared = 0.0
    count = 0
    for start in range(0, len(indices), chunk_size):
        rows = np.asarray(raw.holograms[indices[start : start + chunk_size]], dtype=np.float64)
        total += float(rows.sum(dtype=np.float64))
        total_squared += float(np.square(rows).sum(dtype=np.float64))
        count += rows.size
    if count == 0:
        raise ValueError("Cannot fit input normalization on an empty split")
    mean = total / count
    variance = max(total_squared / count - mean * mean, 0.0)
    std = math.sqrt(variance)
    normalizer = ScalarNormalizer(mean=mean, std=std)
    normalizer.validate()
    return normalizer


class _CameraMomentChunks(Dataset):
    """Float64 (sum, sum of squares, count) of camera-recorded rows, one fixed chunk per item."""

    def __init__(self, raw: HologramDataset, indices: np.ndarray, camera_fn: Callable[[np.ndarray], np.ndarray], chunk_size: int) -> None:
        self.raw = raw
        self.indices = np.asarray(indices, dtype=np.int64)
        self.camera_fn = camera_fn
        self.chunk_size = chunk_size

    def __len__(self) -> int:
        return (len(self.indices) + self.chunk_size - 1) // self.chunk_size

    def __getitem__(self, item: int) -> torch.Tensor:
        total = total_squared = 0.0
        count = 0
        for global_index in self.indices[item * self.chunk_size : (item + 1) * self.chunk_size]:
            image = np.asarray(self.raw.holograms[int(global_index)], dtype=np.float32)
            recorded = np.asarray(self.camera_fn(image), dtype=np.float64)
            total += float(recorded.sum(dtype=np.float64))
            total_squared += float(np.square(recorded).sum(dtype=np.float64))
            count += recorded.size
        return torch.tensor([total, total_squared, float(count)], dtype=torch.float64)


def fit_input_normalizer_camera(
    raw: HologramDataset,
    indices: np.ndarray,
    camera_fn: Callable[[np.ndarray], np.ndarray],
    *,
    workers: int = 8,
    chunk_size: int = 256,
) -> ScalarNormalizer:
    """Global mean/std of the unwindowed rows as the camera records them.

    Same estimator as ``fit_input_normalizer``; the camera is deterministic per
    image, so the result does not depend on ``workers``.  Chunks are reduced in order.
    """

    loader = DataLoader(_CameraMomentChunks(raw, indices, camera_fn, chunk_size), batch_size=None,
                        shuffle=False, num_workers=workers)
    total = total_squared = 0.0
    count = 0
    for moments in loader:
        total += float(moments[0])
        total_squared += float(moments[1])
        count += int(moments[2])
    if count == 0:
        raise ValueError("Cannot fit input normalization on an empty split")
    mean = total / count
    variance = max(total_squared / count - mean * mean, 0.0)
    normalizer = ScalarNormalizer(mean=mean, std=math.sqrt(variance))
    normalizer.validate()
    return normalizer


def coordinate_ranges_um(raw: HologramDataset, indices: np.ndarray) -> dict[str, float]:
    ranges = {}
    for field in TARGET_FIELDS:
        values = np.asarray(raw.parameter_column(field)[indices], dtype=np.float64)
        ranges[field.removesuffix("_m")] = float(np.ptp(values) * 1e6)
    if any(value <= 0 for value in ranges.values()):
        raise ValueError("Every coordinate must have a positive range")
    return ranges


def available_ram_bytes() -> int:
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except (ValueError, OSError, AttributeError):
        return 0


def resolve_cache_mode(
    requested: str,
    *,
    selected_samples: int,
    height: int,
    width: int,
    cache_dtype: np.dtype,
) -> str:
    """``auto`` caches in RAM only if the selected rows fit in 45 % of the available memory."""

    if requested != "auto":
        return requested
    needed = selected_samples * height * width * cache_dtype.itemsize
    available = available_ram_bytes()
    return "ram" if available > 0 and needed <= int(available * 0.45) else "mmap"


class HologramTorchDataset(Dataset):
    """PyTorch view of selected dataset rows.

    Each (H, W) float32 image goes through, in this order:

    1. the particle-centred window ``window_fn(x_m, y_m) -> (H, W)`` (optional),
       evaluated from the lateral particle centre of that row;
    2. the camera ``camera_fn(image) -> image`` (optional), which records the
       windowed light and sees the image only;
    3. standardisation with the global ``input_normalizer``.

    ``cache_mode="ram"`` precomputes all three steps once; ``"mmap"`` computes
    them per item from the memory-mapped file.  Both give the same values.
    """

    def __init__(
        self,
        raw: HologramDataset,
        indices: np.ndarray,
        *,
        input_normalizer: ScalarNormalizer,
        target_normalizer: TargetNormalizer,
        cache_mode: str = "mmap",
        cache_dtype: str = "float32",
        cache_chunk_size: int = 2048,
        window_fn: Callable[[float, float], np.ndarray] | None = None,
        window_background: float = 1.0,
        camera_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.raw = raw
        self.indices = np.asarray(indices, dtype=np.int64)
        self.input_normalizer = input_normalizer
        self.target_normalizer = target_normalizer
        self.target_columns = [PARAMETER_FIELDS.index(field) for field in target_normalizer.fields]
        self.cache_mode = cache_mode
        self.cached_holograms: np.ndarray | None = None
        self.cached_targets_mm: np.ndarray | None = None
        self._window_fn = window_fn
        self._window_background = np.float32(window_background)
        self._camera_fn = camera_fn
        self._centre_columns = (PARAMETER_FIELDS.index("x_m"), PARAMETER_FIELDS.index("y_m"))
        if cache_mode not in {"mmap", "ram"}:
            raise ValueError("cache_mode must be mmap or ram")
        if cache_mode == "ram":
            dtype = np.dtype(cache_dtype)
            if dtype not in {np.dtype("float16"), np.dtype("float32")}:
                raise ValueError("RAM cache dtype must be float16 or float32")
            if cache_chunk_size <= 0:
                raise ValueError("cache_chunk_size must be positive")
            self.cached_holograms = np.empty(
                (len(self.indices), raw.spec.height, raw.spec.width),
                dtype=dtype,
            )
            for start in range(0, len(self.indices), cache_chunk_size):
                stop = min(start + cache_chunk_size, len(self.indices))
                images = np.asarray(
                    raw.holograms[self.indices[start:stop]],
                    dtype=np.float32,
                )
                images = self._apply_window(images, self.indices[start:stop])
                images = self._apply_camera(images)
                images -= np.float32(self.input_normalizer.mean)
                images /= np.float32(self.input_normalizer.std)
                self.cached_holograms[start:stop] = images.astype(dtype, copy=False)
            self.cached_targets_mm = (
                np.asarray(raw.parameters[self.indices][:, self.target_columns], dtype=np.float32)
                * np.float32(1e3)
            )

    def _particle_centre_m(self, global_index: int) -> tuple[float, float]:
        """Lateral particle centre (x_m, y_m) of one row: the only label the window reads."""

        row = self.raw.parameters[int(global_index)]
        return float(row[self._centre_columns[0]]), float(row[self._centre_columns[1]])

    def _apply_window(self, images: np.ndarray, global_indices: np.ndarray | int) -> np.ndarray:
        """Blend intensity contrast toward the background; accepts one image or a (chunk, H, W) batch."""

        if self._window_fn is None:
            return images
        background = self._window_background
        images = np.asarray(images, dtype=np.float32)
        if images.ndim == 2:
            x_m, y_m = self._particle_centre_m(int(np.asarray(global_indices).reshape(-1)[0]))
            return background + (images - background) * self._window_fn(x_m, y_m)
        rows = np.asarray(global_indices, dtype=np.int64).reshape(-1)
        if rows.shape[0] != images.shape[0]:
            raise ValueError("one row index is required per image in the chunk")
        windowed = np.empty_like(images)
        for position, global_index in enumerate(rows):
            x_m, y_m = self._particle_centre_m(int(global_index))
            windowed[position] = background + (images[position] - background) * self._window_fn(x_m, y_m)
        return windowed

    def _apply_camera(self, images: np.ndarray) -> np.ndarray:
        """Record one image or every image of a (chunk, H, W) batch."""

        if self._camera_fn is None:
            return images
        if images.ndim == 2:
            return self._camera_fn(images)
        recorded = np.empty(images.shape, dtype=np.float32)
        for position in range(images.shape[0]):
            recorded[position] = self._camera_fn(images[position])
        return recorded

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        global_index = int(self.indices[item])
        if self.cached_holograms is None:
            image = self._apply_window(
                np.asarray(self.raw.holograms[global_index], dtype=np.float32), global_index
            )
            image = self._apply_camera(image)
            target_mm = (
                np.asarray(self.raw.parameters[global_index, self.target_columns], dtype=np.float32)
                * np.float32(1e3)
            )
        else:
            image = np.asarray(self.cached_holograms[item], dtype=np.float32)
            target_mm = self.cached_targets_mm[item]
        image_tensor = torch.from_numpy(image.copy()).unsqueeze(0)
        if self.cached_holograms is None:
            image_tensor.sub_(self.input_normalizer.mean).div_(self.input_normalizer.std)
        target_mm_tensor = torch.from_numpy(np.asarray(target_mm, dtype=np.float32).copy())
        target_tensor = self.target_normalizer.normalize(target_mm_tensor)
        return image_tensor, target_tensor, target_mm_tensor, global_index


def create_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    workers: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "generator": generator,
        "persistent_workers": workers > 0,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = 4
    return DataLoader(**kwargs)
