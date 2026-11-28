import numpy as np
import pytest

from hololoc.dataset import DatasetSpec, DatasetWriter, create_split
from hololoc.simulation import sample_parameters


@pytest.fixture
def small_dataset(tmp_path):
    """48 synthetic 32x32 'holograms' (smooth pattern around the particle, not Mie) with a 32/8/8 split."""

    n, size = 48, 32
    directory = tmp_path / "dataset"
    writer = DatasetWriter(directory, DatasetSpec(n_samples=n, height=size, width=size))
    grid = (np.arange(size) - (size - 1) / 2.0) * 2.5e-6
    for index in range(n):
        parameters, seed = sample_parameters(index, width=size, height=size)
        parameters["x_m"] *= 0.3
        rho = np.hypot(grid[None, :] - parameters["x_m"], grid[:, None] - parameters["y_m"])
        image = 1.0 + 0.2 * np.cos(rho / (parameters["z_m"] * 5e-3))
        writer.append(image, parameters, sample_seed=seed)
    writer.finalize()
    create_split(directory, n_samples=n, train_count=32, val_count=8, test_count=8, seed=1)
    return directory
