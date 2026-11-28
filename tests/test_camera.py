import numpy as np
import pytest

from hololoc import config
from hololoc.camera import CameraConfig, build_camera
from hololoc.train import resolve_camera


def test_noise_level_numbers():
    assert resolve_camera("clean") is None
    m8 = resolve_camera("max8bit").config
    assert (m8.bits, m8.adc_max, m8.gain_adu_per_e, m8.gain_db) == (8, 255, 1.0, None)
    assert m8.adu_per_i0 == pytest.approx(0.8 * 255 / 1.8102744817733765)
    assert m8.background_electrons() == pytest.approx(112.69, abs=0.01)
    assert m8.relative_noise_at() == pytest.approx(0.0963, abs=2e-4)
    g0, g24 = resolve_camera("g0db").config, resolve_camera("g24db").config
    assert g0.gain_adu_per_e == pytest.approx(4096 / 10500)
    assert g24.gain_adu_per_e / g0.gain_adu_per_e == pytest.approx(10 ** (24 / 20))
    assert g0.relative_noise_at() == pytest.approx(0.01468, abs=2e-4)
    assert g24.relative_noise_at() == pytest.approx(0.05895, abs=3e-4)


def test_gain_must_be_given_exactly_once():
    with pytest.raises(ValueError):
        CameraConfig(gain_db=0.0, conversion_gain_adu_per_e=1.0).validate()
    with pytest.raises(ValueError):
        CameraConfig().validate()


def test_one_fixed_realization_per_image_content():
    camera = resolve_camera("max8bit")
    image = (1.0 + 0.02 * np.random.default_rng(3).standard_normal((32, 32))).astype(np.float32)
    first = camera(image)
    assert first.dtype == np.float32
    np.testing.assert_array_equal(first, camera(image.copy()))
    other = image.copy()
    other[5, 5] += np.float32(1e-3)
    assert not np.array_equal(first, camera(other))
    assert not np.array_equal(first, resolve_camera("g24db")(image))


def test_seed_prefixes_are_frozen():
    assert resolve_camera("max8bit")._seed_prefix == b"lensless-v6-camera|K=1.000000|bits=8|"
    assert resolve_camera("g24db")._seed_prefix == b"lensless-v6-camera|gain_db=24.000000|"


@pytest.mark.parametrize("level", ["max8bit", "g0db", "g24db"])
def test_flat_field_statistics(level):
    camera = build_camera(**config.camera_config(level))
    rng = np.random.default_rng(0)
    # distinct images (tiny perturbation) so each gets its own realization
    recorded = np.stack([camera((1.0 + 1e-6 * rng.standard_normal((64, 64))).astype(np.float32)) for _ in range(40)])
    assert recorded.mean() == pytest.approx(1.0, abs=3e-3)
    assert recorded.std() == pytest.approx(camera.config.relative_noise_at(), rel=0.03)
    counts = recorded * camera.config.adu_per_i0
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-3)
