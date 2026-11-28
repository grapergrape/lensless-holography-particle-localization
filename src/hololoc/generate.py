"""Generate the hologram dataset and its fixed train / validation / test split.

    python -m hololoc.generate --output data/master

Needs an OpenCL device.  Generation is resumable (``--resume``).  Every sample
has its own seed, so ``--n-samples N`` reproduces the first N rows of the full
dataset; a smaller dataset needs matching ``--split-counts``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from . import config
from .dataset import (
    COMPLETE_FILENAME,
    SPLIT_METADATA_FILENAME,
    SPLITS_FILENAME,
    DatasetSpec,
    DatasetWriter,
    HologramDataset,
    create_split,
    validate_split,
)
from .provenance import runtime_provenance
from .simulation import HologramSimulator, sample_parameters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-samples", type=int, default=config.N_SAMPLES)
    parser.add_argument("--split-counts", type=int, nargs=3, metavar=("TRAIN", "VAL", "TEST"),
                        default=[config.SPLIT["train_count"], config.SPLIT["val_count"], config.SPLIT["test_count"]])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--flush-every", type=int, default=1000)
    args = parser.parse_args()
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    if sum(args.split_counts) != args.n_samples:
        parser.error("--split-counts must sum to --n-samples")
    n_samples = args.n_samples
    train_count, val_count, test_count = args.split_counts

    def write_split(overwrite: bool = False) -> None:
        create_split(args.output, n_samples=n_samples, train_count=train_count, val_count=val_count,
                     test_count=test_count, seed=config.SPLIT["seed"], overwrite=overwrite)

    if (args.output / COMPLETE_FILENAME).exists() and not args.overwrite:
        if len(HologramDataset(args.output)) != n_samples:
            raise ValueError(f"Existing dataset in {args.output} does not have {n_samples} samples")
        if (args.output / SPLITS_FILENAME).exists() and (args.output / SPLIT_METADATA_FILENAME).exists():
            validate_split(args.output, expected_n_samples=n_samples)
        else:
            write_split()
        print(f"Dataset already complete and validated: {args.output}")
        return

    spec = DatasetSpec(n_samples=n_samples, height=config.DETECTOR_N, width=config.DETECTOR_N)
    provenance = {
        "runtime": runtime_provenance(),
        "master_seed": config.MASTER_SEED,
        "particle": config.PARTICLE,
        "position": config.POSITION,
        "pixel_pitch_m": config.PIXEL_PITCH_M,
        "polarization": list(config.POLARIZATION),
    }
    writer = DatasetWriter(args.output, spec, provenance=provenance, overwrite=args.overwrite, resume=args.resume)
    simulator = HologramSimulator()
    for index in tqdm(range(writer.next_index, n_samples), desc="holograms"):
        parameters, seed = sample_parameters(index)
        intensity = simulator.simulate(
            x_m=parameters["x_m"], y_m=parameters["y_m"], z_m=parameters["z_m"],
            diameter_m=parameters["diameter_m"], n_sphere=parameters["n_sphere"],
        )
        writer.append(intensity, parameters, sample_seed=seed)
        if writer.next_index % args.flush_every == 0:
            writer.flush()

    writer.finalize()
    write_split(overwrite=args.overwrite)
    print(f"Finalized dataset: {args.output}")


if __name__ == "__main__":
    main()
