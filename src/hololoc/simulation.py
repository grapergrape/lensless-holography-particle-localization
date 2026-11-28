"""Hologram simulation: Lorenz-Mie near field of one sphere on the detector plane.

The detector records the z component of the Poynting vector of the total
(incident + scattered) field, in units of the incident intensity, so the
background is 1.  The field is evaluated directly on the detector grid by
PyXHolo (OpenCL, double precision); there is no separate propagation step.
"""

from __future__ import annotations

import hashlib

import numpy as np

from . import config


def sample_seed(index: int, master_seed: int = config.MASTER_SEED) -> int:
    payload = f"{config.SAMPLE_SEED_NAMESPACE}:{master_seed}:{index}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def sample_parameters(
    index: int,
    *,
    master_seed: int = config.MASTER_SEED,
    width: int = config.DETECTOR_N,
    height: int = config.DETECTOR_N,
) -> tuple[dict[str, float], int]:
    """Parameters of sample ``index``; each sample has its own seed, so any subset reproduces."""

    seed = sample_seed(index, master_seed)
    rng = np.random.default_rng(seed)
    particle = config.PARTICLE
    position = config.POSITION

    diameter = float(rng.uniform(particle["diameter_min_m"], particle["diameter_max_m"]))
    n_sphere = float(rng.uniform(particle["n_sphere_min"], particle["n_sphere_max"]))
    z_m = float(rng.uniform(position["z_min_m"], position["z_max_m"]))

    # The whole sphere stays inside the detector footprint.
    radius = diameter / 2.0
    detector_half_x = config.PIXEL_PITCH_M * (width - 1) / 2.0
    detector_half_y = config.PIXEL_PITCH_M * (height - 1) / 2.0
    x_min = max(float(position["x_min_m"]), -detector_half_x + radius)
    x_max = min(float(position["x_max_m"]), detector_half_x - radius)
    y_min = max(float(position["y_min_m"]), -detector_half_y + radius)
    y_max = min(float(position["y_max_m"]), detector_half_y - radius)
    if x_min > x_max or y_min > y_max:
        raise ValueError(f"Particle diameter leaves no valid detector position at sample {index}")

    x_m = float(rng.uniform(x_min, x_max)) if x_min < x_max else x_min
    y_m = float(rng.uniform(y_min, y_max)) if y_min < y_max else y_min

    return {
        "x_m": x_m,
        "y_m": y_m,
        "z_m": z_m,
        "diameter_m": diameter,
        "n_sphere": n_sphere,
        "n_medium": float(particle["n_medium"]),
        "wavelength_m": float(particle["wavelength_m"]),
        "aperture_na": 0.0,
        "window_radius_m": 0.0,
    }, seed


class HologramSimulator:
    """Near-field Mie hologram of a single sphere on a ``height`` x ``width`` detector."""

    def __init__(
        self,
        *,
        width: int = config.DETECTOR_N,
        height: int = config.DETECTOR_N,
        pixel_pitch_m: float = config.PIXEL_PITCH_M,
        n_medium: float = config.PARTICLE["n_medium"],
        wavelength_m: float = config.PARTICLE["wavelength_m"],
    ) -> None:
        import pyopencl as cl
        from xholo.mie.clsphere import ClTypesDouble

        self.width = width
        self.height = height
        self.dx = self.dy = self.dz = pixel_pitch_m
        self.n_medium = n_medium
        self.wavelength = wavelength_m
        self.context = cl.create_some_context(False)
        self.cl_types = ClTypesDouble
        self.half_width_extent = self.dx * (self.width - 1) * 0.5
        self.half_height_extent = self.dy * (self.height - 1) * 0.5

    def simulate(self, *, x_m: float, y_m: float, z_m: float, diameter_m: float, n_sphere: float) -> np.ndarray:
        """Return the (H, W) float64 detector intensity for a sphere centred at (x_m, y_m), z_m above the detector."""

        from xholo.mie.clsphere import Sphere

        sphere = Sphere(self.context, cl_types=self.cl_types, cl_build_options=[], apodization=None, verbose=False)
        sphere.initialize(
            n_sphere=n_sphere,
            n_medium=self.n_medium,
            wavelength=self.wavelength,
            diameter=diameter_m,
        )
        # The grid is expressed in the frame of the sphere.
        grid_origin = (-x_m - self.half_width_extent, -y_m - self.half_height_extent, z_m)
        _, _, poynting = sphere.near_field_grid(
            origin=grid_origin,
            step=(self.dx, self.dy, self.dz),
            size=(self.width, self.height, 1),
            total=True,
            polarization=config.POLARIZATION,
        )
        intensity = poynting[..., 2].real
        intensity = np.squeeze(intensity).reshape((self.height, self.width))
        return np.asarray(intensity, dtype=np.float64)
