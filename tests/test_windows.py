import numpy as np
import pytest

from hololoc import config
from hololoc.windows import resolve_window


def test_conditions():
    assert resolve_window("none", 400, 400).window is None
    assert resolve_window("particle_wide", 400, 400).radius_m == 450e-6
    assert resolve_window("particle_narrow", 400, 400).radius_m == 250e-6
    with pytest.raises(ValueError):
        resolve_window("fixed_wide", 400, 400)


def test_window_follows_the_particle():
    window = resolve_window("particle_narrow", 400, 400).window
    pitch = config.PIXEL_PITCH_M
    # particle on the pixel centre (row 210, column 180)
    x_m, y_m = (180 - 199.5) * pitch, (210 - 199.5) * pitch
    w = window.window(x_m, y_m)
    assert w.dtype == np.float32 and w.shape == (400, 400)
    assert np.unravel_index(np.argmax(w), w.shape) == (210, 180)
    assert w[210, 180] == 1.0
    assert w[210, 180 + 50] == pytest.approx(np.cos(0.5 * np.pi * 50 * pitch / 250e-6), abs=1e-6)
    assert w[210, 180 + 100] == 0.0  # 250 um = 100 pixels
    assert w.min() == 0.0
