"""On-disk format of the hologram dataset.

A dataset directory holds memory-mappable NumPy files::

    holograms.npy            (n, H, W) float32 detector intensity, background = 1
    sample_parameters.npy    (n, len(PARAMETER_FIELDS)) float64 simulator parameters
    sample_seeds.npy         (n,) uint64 per-sample seeds
    dataset_metadata.json    shape, dtype and provenance
    splits.npz, splits.json  fixed train / validation / test indices with checksums
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SCHEMA_VERSION = 2
HOLOGRAMS_FILENAME = "holograms.npy"
PARAMETERS_FILENAME = "sample_parameters.npy"
SEEDS_FILENAME = "sample_seeds.npy"
METADATA_FILENAME = "dataset_metadata.json"
STATE_FILENAME = ".generation_state.json"
COMPLETE_FILENAME = ".complete"
SPLITS_FILENAME = "splits.npz"
SPLIT_METADATA_FILENAME = "splits.json"

# Column order of sample_parameters.npy.  The last two columns are always 0.0
# in this experiment; they are part of the stored format.
PARAMETER_FIELDS = (
    "x_m",
    "y_m",
    "z_m",
    "diameter_m",
    "n_sphere",
    "n_medium",
    "wavelength_m",
    "aperture_na",
    "window_radius_m",
)


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256_array(values: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(values)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


@dataclass(frozen=True)
class DatasetSpec:
    """Shape and provenance that define one dataset."""

    n_samples: int
    height: int
    width: int
    dtype: str = "float32"
    representation: str = "numerical_detector_intensity"
    simulator_method: str = "mie_direct_near_field"
    intervention: str = "none"
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> None:
        if self.n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if self.height <= 0 or self.width <= 0:
            raise ValueError("height and width must be positive")
        if np.dtype(self.dtype).kind != "f":
            raise ValueError("Hologram arrays must use a floating-point dtype")
        if self.representation != "numerical_detector_intensity":
            raise ValueError(f"Unsupported representation: {self.representation!r}")


class DatasetWriter:
    """Sequential, resumable writer."""

    def __init__(
        self,
        directory: str | Path,
        spec: DatasetSpec,
        *,
        provenance: Mapping[str, Any] | None = None,
        overwrite: bool = False,
        resume: bool = False,
    ) -> None:
        spec.validate()
        if overwrite and resume:
            raise ValueError("overwrite and resume are mutually exclusive")

        self.directory = Path(directory)
        self.spec = spec
        self.provenance = dict(provenance or {})
        self.directory.mkdir(parents=True, exist_ok=True)
        self._state_path = self.directory / STATE_FILENAME
        self._complete_path = self.directory / COMPLETE_FILENAME

        required = [
            self.directory / HOLOGRAMS_FILENAME,
            self.directory / PARAMETERS_FILENAME,
            self.directory / SEEDS_FILENAME,
        ]
        existing = [path for path in required if path.exists()]

        if overwrite:
            for path in required + [
                self._state_path,
                self._complete_path,
                self.directory / METADATA_FILENAME,
                self.directory / SPLITS_FILENAME,
                self.directory / SPLIT_METADATA_FILENAME,
            ]:
                path.unlink(missing_ok=True)
            existing = []

        if resume:
            if len(existing) != len(required) or not self._state_path.exists():
                raise FileNotFoundError("Cannot resume: dataset arrays or state file are missing")
            state = json.loads(self._state_path.read_text(encoding="utf-8"))
            if state.get("spec") != asdict(spec):
                raise ValueError("Resume spec does not match the existing dataset")
            self.next_index = int(state["next_index"])
            self.holograms = np.load(required[0], mmap_mode="r+")
            self.parameters = np.load(required[1], mmap_mode="r+")
            self.seeds = np.load(required[2], mmap_mode="r+")
        else:
            if existing or self._state_path.exists() or self._complete_path.exists():
                raise FileExistsError(
                    f"Dataset already exists in {self.directory}; use resume=True or overwrite=True"
                )
            self.next_index = 0
            self.holograms = np.lib.format.open_memmap(
                required[0],
                mode="w+",
                dtype=np.dtype(spec.dtype),
                shape=(spec.n_samples, spec.height, spec.width),
            )
            self.parameters = np.lib.format.open_memmap(
                required[1],
                mode="w+",
                dtype=np.float64,
                shape=(spec.n_samples, len(PARAMETER_FIELDS)),
            )
            self.seeds = np.lib.format.open_memmap(
                required[2],
                mode="w+",
                dtype=np.uint64,
                shape=(spec.n_samples,),
            )
            self._write_state()

        if self.holograms.shape != (spec.n_samples, spec.height, spec.width):
            raise ValueError(f"Unexpected hologram shape: {self.holograms.shape}")
        if self.parameters.shape != (spec.n_samples, len(PARAMETER_FIELDS)):
            raise ValueError(f"Unexpected parameter shape: {self.parameters.shape}")
        if self.seeds.shape != (spec.n_samples,):
            raise ValueError(f"Unexpected seed shape: {self.seeds.shape}")

    def _write_state(self) -> None:
        atomic_json(
            self._state_path,
            {"schema_version": SCHEMA_VERSION, "spec": asdict(self.spec), "next_index": self.next_index},
        )

    def append(self, hologram: np.ndarray, parameters: Mapping[str, float], *, sample_seed: int) -> int:
        """Append one sample and return its index."""

        if self.next_index >= self.spec.n_samples:
            raise IndexError("Dataset is already full")
        image = np.asarray(hologram)
        expected_shape = (self.spec.height, self.spec.width)
        if image.shape != expected_shape:
            raise ValueError(f"Expected hologram shape {expected_shape}, got {image.shape}")
        if not np.all(np.isfinite(image)):
            raise ValueError("Hologram contains non-finite values")

        missing = [field for field in PARAMETER_FIELDS if field not in parameters]
        if missing:
            raise KeyError(f"Missing sample parameters: {', '.join(missing)}")
        values = np.asarray([parameters[field] for field in PARAMETER_FIELDS], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("Sample parameters contain non-finite values")

        index = self.next_index
        self.holograms[index] = image
        self.parameters[index] = values
        self.seeds[index] = np.uint64(sample_seed)
        self.next_index += 1
        return index

    def flush(self) -> None:
        self.holograms.flush()
        self.parameters.flush()
        self.seeds.flush()
        self._write_state()

    def finalize(self) -> dict[str, Any]:
        if self.next_index != self.spec.n_samples:
            raise RuntimeError(
                f"Cannot finalize an incomplete dataset: {self.next_index}/{self.spec.n_samples}"
            )
        self.flush()
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "spec": asdict(self.spec),
            "files": {
                "holograms": HOLOGRAMS_FILENAME,
                "parameters": PARAMETERS_FILENAME,
                "sample_seeds": SEEDS_FILENAME,
            },
            "parameter_fields": list(PARAMETER_FIELDS),
            "provenance": self.provenance,
        }
        atomic_json(self.directory / METADATA_FILENAME, metadata)
        self._complete_path.write_text("complete\n", encoding="utf-8")
        self._state_path.unlink(missing_ok=True)
        return metadata


class HologramDataset:
    """Validated read-only view of a complete dataset."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        metadata_path = self.directory / METADATA_FILENAME
        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)
        if not (self.directory / COMPLETE_FILENAME).exists():
            raise RuntimeError(f"Dataset is not finalized: {self.directory}")

        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if int(self.metadata.get("schema_version", -1)) != SCHEMA_VERSION:
            raise ValueError("Unsupported dataset schema version")
        self.spec = DatasetSpec(**self.metadata["spec"])
        self.spec.validate()
        if tuple(self.metadata.get("parameter_fields", ())) != PARAMETER_FIELDS:
            raise ValueError("Parameter field order does not match this reader")

        self.holograms = np.load(self.directory / HOLOGRAMS_FILENAME, mmap_mode="r")
        self.parameters = np.load(self.directory / PARAMETERS_FILENAME, mmap_mode="r")
        self.seeds = np.load(self.directory / SEEDS_FILENAME, mmap_mode="r")
        if self.holograms.shape != (self.spec.n_samples, self.spec.height, self.spec.width):
            raise ValueError("Hologram array shape disagrees with metadata")
        if self.parameters.shape != (self.spec.n_samples, len(PARAMETER_FIELDS)):
            raise ValueError("Parameter array shape disagrees with metadata")

    def __len__(self) -> int:
        return self.spec.n_samples

    def parameter_column(self, field: str) -> np.ndarray:
        try:
            column = PARAMETER_FIELDS.index(field)
        except ValueError as error:
            raise KeyError(field) from error
        return self.parameters[:, column]


def create_split(
    directory: str | Path,
    *,
    n_samples: int,
    train_count: int,
    val_count: int,
    test_count: int,
    seed: int,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write one fixed, disjoint train / validation / test split with checksums."""

    if train_count <= 0 or val_count <= 0 or test_count <= 0:
        raise ValueError("train/val/test counts must all be positive")
    if train_count + val_count + test_count != n_samples:
        raise ValueError("train_count + val_count + test_count must equal n_samples")

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays_path = directory / SPLITS_FILENAME
    metadata_path = directory / SPLIT_METADATA_FILENAME
    if not overwrite and (arrays_path.exists() or metadata_path.exists()):
        raise FileExistsError("Split manifest already exists")

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_samples).astype(np.int64)
    test_indices = np.sort(permutation[:test_count])
    val_indices = np.sort(permutation[test_count : test_count + val_count])
    train_indices = np.sort(permutation[test_count + val_count :])

    temporary = arrays_path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
        )
    temporary.replace(arrays_path)

    metadata = {
        "schema_version": 1,
        "kind": "fixed_train_val_test",
        "n_samples": n_samples,
        "seed": seed,
        "train_count": int(train_indices.size),
        "val_count": int(val_indices.size),
        "test_count": int(test_indices.size),
        "arrays_sha256": {
            "train_indices": _sha256_array(train_indices),
            "val_indices": _sha256_array(val_indices),
            "test_indices": _sha256_array(test_indices),
        },
        "policy": {
            "selection": "train_val_only",
            "test_access": "final_model_only",
        },
    }
    atomic_json(metadata_path, metadata)
    validate_split(directory, expected_n_samples=n_samples)
    return metadata


def validate_split(directory: str | Path, *, expected_n_samples: int | None = None) -> dict[str, Any]:
    directory = Path(directory)
    metadata = json.loads((directory / SPLIT_METADATA_FILENAME).read_text(encoding="utf-8"))
    if metadata.get("kind") != "fixed_train_val_test":
        raise ValueError("Not a fixed train/val/test split manifest")
    with np.load(directory / SPLITS_FILENAME) as arrays:
        train = arrays["train_indices"]
        val = arrays["val_indices"]
        test = arrays["test_indices"]

    n_samples = int(metadata["n_samples"])
    if expected_n_samples is not None and n_samples != expected_n_samples:
        raise ValueError("Split sample count does not match the dataset")
    for name, first, second in (
        ("train/val", train, val),
        ("train/test", train, test),
        ("val/test", val, test),
    ):
        if np.intersect1d(first, second).size:
            raise ValueError(f"{name} splits overlap")
    combined = np.sort(np.concatenate([train, val, test]))
    if not np.array_equal(combined, np.arange(n_samples, dtype=np.int64)):
        raise ValueError("Split indices do not cover the dataset exactly once")
    for key, values in (
        ("train_indices", train),
        ("val_indices", val),
        ("test_indices", test),
    ):
        if _sha256_array(values) != metadata["arrays_sha256"][key]:
            raise ValueError(f"Split checksum mismatch for {key}")
    return metadata


def load_split(directory: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Return (train_indices, val_indices, test_indices, metadata)."""

    directory = Path(directory)
    metadata = validate_split(directory)
    with np.load(directory / SPLITS_FILENAME) as arrays:
        train = arrays["train_indices"].astype(np.int64)
        val = arrays["val_indices"].astype(np.int64)
        test = arrays["test_indices"].astype(np.int64)
    return train, val, test, metadata
