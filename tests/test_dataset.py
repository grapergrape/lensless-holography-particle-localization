import numpy as np
import pytest
import torch

from hololoc import config
from hololoc.data import HologramTorchDataset, TargetNormalizer, fit_input_normalizer, fit_input_normalizer_camera
from hololoc.dataset import PARAMETER_FIELDS, HologramDataset, create_split, load_split
from hololoc.simulation import sample_parameters
from hololoc.train import resolve_camera
from hololoc.windows import resolve_window

REFERENCE_SEED = 14009547928497133237
REFERENCE_ROW = [2.5889814077705307e-06, -2.5604808853617284e-05, 0.0015616489083031624, 1.696792519568917e-05, 1.4381845946043068, 1.33, 5.5e-07, 0.0, 0.0]


def test_sample_parameters_are_frozen():
    # First row of the published dataset.
    parameters, seed = sample_parameters(0)
    assert seed == REFERENCE_SEED
    assert [parameters[field] for field in PARAMETER_FIELDS] == REFERENCE_ROW
    assert sample_parameters(0) == (parameters, seed)
    assert sample_parameters(1)[0] != parameters


def test_parameter_ranges():
    for index in range(200):
        p, _ = sample_parameters(index)
        assert 0.25e-6 <= p["diameter_m"] <= 25e-6 and 1.35 <= p["n_sphere"] <= 1.60
        assert abs(p["x_m"]) <= 100e-6 and abs(p["y_m"]) <= 30e-6 and 1e-3 <= p["z_m"] <= 3e-3


def test_split_is_reproducible_and_disjoint(tmp_path):
    counts = dict(n_samples=1000, train_count=850, val_count=100, test_count=50, seed=config.SPLIT["seed"])
    create_split(tmp_path / "a", **counts)
    create_split(tmp_path / "b", **counts)
    a, b = load_split(tmp_path / "a"), load_split(tmp_path / "b")
    assert all(np.array_equal(x, y) for x, y in zip(a[:3], b[:3]))
    assert len(np.unique(np.concatenate(a[:3]))) == 1000
    with pytest.raises(FileExistsError):
        create_split(tmp_path / "a", **counts)


def test_round_trip(small_dataset):
    raw = HologramDataset(small_dataset)
    assert len(raw) == 48 and raw.holograms.dtype == np.float32 and raw.holograms.shape == (48, 32, 32)
    parameters, seed = sample_parameters(5, width=32, height=32)
    assert raw.parameters[5, PARAMETER_FIELDS.index("z_m")] == parameters["z_m"] and int(raw.seeds[5]) == seed


@pytest.mark.parametrize("window", ["none", "particle_narrow"])
@pytest.mark.parametrize("level", ["clean", "max8bit"])
def test_ram_cache_equals_mmap_path(small_dataset, window, level):
    raw = HologramDataset(small_dataset)
    train, val, _, _ = load_split(small_dataset)
    camera = resolve_camera(level)
    if camera is None:
        input_normalizer = fit_input_normalizer(raw, train)
    else:
        input_normalizer = fit_input_normalizer_camera(raw, train, camera, workers=0)
    condition = resolve_window(window, 32, 32)
    kwargs = dict(input_normalizer=input_normalizer, target_normalizer=TargetNormalizer.fit(raw, train),
                  window_fn=None if condition.window is None else condition.window.window, camera_fn=camera)
    mmap = HologramTorchDataset(raw, val, cache_mode="mmap", **kwargs)
    ram = HologramTorchDataset(raw, val, cache_mode="ram", **kwargs)
    for item in range(len(val)):
        for a, b in zip(mmap[item], ram[item]):
            assert torch.equal(torch.as_tensor(a), torch.as_tensor(b))
    image, target, target_mm, index = mmap[0]
    assert image.shape == (1, 32, 32) and image.dtype == torch.float32 and index == int(val[0])
    torch.testing.assert_close(mmap.target_normalizer.denormalize(target), target_mm)
