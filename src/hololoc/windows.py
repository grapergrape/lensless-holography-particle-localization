"""Particle-centred cosine contrast window.

The window models the limited spatial coherence between the illumination and
the light scattered by the particle: fringe contrast decays with lateral
distance from the particle.  It blends the intensity towards the background::

    rho(i, j) = hypot(x_i - x_p, y_j - y_p)
    w(rho)    = cos(pi/2 * rho / r)  for rho < r, else 0
    I_w       = background + (I - background) * w

The centre is the lateral particle position of each sample; the radius ``r`` is
one constant per condition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config


def detector_grid_coordinates_m(height: int, width: int, *, dx_m: float, dy_m: float) -> tuple[np.ndarray, np.ndarray]:
    """1-D detector coordinates (float64, metres): x_i = (i - (W - 1) / 2) * dx, same for y."""

    if min(height, width) <= 0:
        raise ValueError("height and width must be positive")
    if min(dx_m, dy_m) <= 0:
        raise ValueError("pixel pitch must be positive")
    x = (np.arange(width) - (width - 1) / 2.0) * dx_m
    y = (np.arange(height) - (height - 1) / 2.0) * dy_m
    return x, y


class ParticleCentredWindow:
    """``window(x_m, y_m)`` returns the float32 (H, W) window for a particle at ``(x_m, y_m)``."""

    def __init__(self, *, height: int, width: int, dx_m: float, dy_m: float, radius_m: float) -> None:
        if radius_m <= 0:
            raise ValueError("radius_m must be positive")
        self._x_grid_m, self._y_grid_m = detector_grid_coordinates_m(height, width, dx_m=dx_m, dy_m=dy_m)
        self.radius_m = float(radius_m)

    def window(self, x_m: float, y_m: float) -> np.ndarray:
        rho = np.hypot(self._x_grid_m[None, :] - float(x_m), self._y_grid_m[:, None] - float(y_m))
        window = np.where(rho >= self.radius_m, 0.0, np.cos(0.5 * np.pi * rho / self.radius_m))
        return window.astype(np.float32)


@dataclass(frozen=True)
class WindowCondition:
    kind: str
    run_id: str
    radius_m: float | None
    window: ParticleCentredWindow | None


def resolve_window(kind: str, height: int, width: int) -> WindowCondition:
    """Window condition by name (``none``, ``particle_wide``, ``particle_narrow``)."""

    if kind not in config.WINDOW_RADIUS_M:
        raise ValueError(f"Unknown window {kind!r}; choose one of {list(config.WINDOW_RADIUS_M)}")
    radius_m = config.WINDOW_RADIUS_M[kind]
    run_id = config.RUN_ID_BY_WINDOW[kind]
    if radius_m is None:
        return WindowCondition(kind, run_id, None, None)
    window = ParticleCentredWindow(
        height=height, width=width, dx_m=config.PIXEL_PITCH_M, dy_m=config.PIXEL_PITCH_M, radius_m=radius_m
    )
    return WindowCondition(kind, run_id, float(radius_m), window)
