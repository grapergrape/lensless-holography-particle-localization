"""Camera noise model (Sony IMX392 class sensor).

``CameraNoise`` is the sensor model: shot noise as Poisson electrons, readout
noise as Gaussian electrons, rounding and clipping to the ADC range.  Dark
current is not modelled.

``DetectorCamera`` wraps it for the data path::

    I [I0 units, float32]  -> ADU = I * adu_per_i0          (fixed exposure)
                           -> electrons = ADU / gain         (gain in ADU per e-)
                           -> Poisson(electrons) + N(0, readout_e)
                           -> * gain, clip to [0, 2**bits - 1], round
                           -> / adu_per_i0                   (back to I0 units)

The exposure is fixed once for the whole experiment: the brightest pixel of
the training partition is placed at 80 % of the ADC range.  The gain is either
set in dB relative to the conversion gain ``2**bits / well`` (0 dB = the full
well fills the ADC), or given directly as a conversion gain in output counts
per electron (``max8bit``: 8-bit output, 1 count = 1 electron).

Each image gets ONE fixed noise realization: the generator is seeded from a
hash of the camera's input image itself (plus the gain), so the realization is
a pure function of the light reaching the sensor.  It does not depend on the
row index, the labels, the training seed, the architecture, the data-loader
worker or the cache mode.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass

import numpy as np

CAMERA_SEED_NAMESPACE = "lensless-v6-camera"  # frozen: part of every noise seed


class CameraNoise:
    def __init__(self, bits: int = 12, well: int = 10500, readout: float = 2.25, gain: float | None = None):
        '''
        Parameters
        ----------
        bits: int
            Bit depth of the ADC.
        well: int
            Electron well capacity in e- (electrons).
        readout: float
            Readout noise in e- (electrons)
        gain: float | None
            Gain that converts electrons to ADC count. If None, the gain
            is computed as 2**bits/well.
        '''
        bits = int(bits)
        well = int(well)
        gain = float(gain) if gain is not None else None

        assert bits > 0, 'Bits argument must be a positive integer!'
        assert well > 0, 'Well capacity must be a positive integer!'
        if gain is not None:
            assert gain > 0.0, 'Gain must be positive nonzero float!'

        self._readout = readout
        self._bits = bits
        self._well = well
        self._gain = gain if gain is not None else 2**bits/well

    def shot_readout_noise(self, ideal: np.ndarray, clip: bool = True, rng: np.random.Generator | None = None) -> np.ndarray:
        '''
        Adds shot and readout noise to the ideal image and returns a noisy image.

        Note
        ----
        The intensities of the ideal image should be prescaled to the desired range within
        the intensity range of the camera ADC!

        Paramaters
        ----------
        ideal: np.ndarray
            Ideal image with intensity values in the range [0, 2**bits - 1].
        clip: bool
            If True, the intensity values are rounded and clamped to the valid intenisty range.
        rng: np.random.Generator | None
            Source of the random draws.
        '''
        rng = np.random.default_rng() if rng is None else rng
        imax = 2**self._bits - 1
        assert ideal.min() >= 0 and ideal.max() <= imax, f'Ideal image intensity not in valid range [0, {imax}]'
        el = ideal/self._gain
        el_with_shot_noise = rng.poisson(el)
        el_with_shot_and_readout_noise = rng.normal(el_with_shot_noise, self._readout)

        noisy = el_with_shot_and_readout_noise*self._gain

        return np.round(np.clip(noisy, 0, imax)) if clip else noisy


@dataclass(frozen=True)
class CameraConfig:
    gain_db: float | None = None
    bits: int = 12
    well_e: int = 10500
    readout_e: float = 2.25
    exposure_fill: float = 0.8
    reference_max_intensity: float = 1.8102744817733765
    # Fixed conversion gain in output counts (ADU) per electron; replaces gain_db when set.
    conversion_gain_adu_per_e: float | None = None

    def validate(self) -> None:
        if (self.gain_db is None) == (self.conversion_gain_adu_per_e is None):
            raise ValueError("set exactly one of gain_db and conversion_gain_adu_per_e")
        if self.gain_db is not None and not math.isfinite(self.gain_db):
            raise ValueError("gain_db must be finite")
        if self.conversion_gain_adu_per_e is not None and not (math.isfinite(self.conversion_gain_adu_per_e) and self.conversion_gain_adu_per_e > 0):
            raise ValueError("conversion_gain_adu_per_e must be positive and finite")
        if self.bits <= 0 or self.well_e <= 0 or self.readout_e < 0:
            raise ValueError("bits and well_e must be positive, readout_e non-negative")
        if not 0.0 < self.exposure_fill <= 1.0:
            raise ValueError("exposure_fill must be in (0, 1]")
        if not self.reference_max_intensity > 0:
            raise ValueError("reference_max_intensity must be positive")

    @property
    def adc_max(self) -> int:
        return 2**self.bits - 1

    @property
    def gain_adu_per_e(self) -> float:
        """Conversion gain K in ADU per electron: (2**bits / well) * 10**(gain_db / 20), or the fixed value."""

        if self.conversion_gain_adu_per_e is not None:
            return float(self.conversion_gain_adu_per_e)
        return (2**self.bits / self.well_e) * 10.0 ** (self.gain_db / 20.0)

    @property
    def adu_per_i0(self) -> float:
        """Fixed exposure: ADU per unit of the reference background intensity I0."""

        return self.exposure_fill * self.adc_max / self.reference_max_intensity

    def background_electrons(self, background: float = 1.0) -> float:
        return background * self.adu_per_i0 / self.gain_adu_per_e

    def relative_noise_at(self, background: float = 1.0) -> float:
        """Expected noise std / signal at a flat intensity (shot + readout + rounding), in I0 units."""

        electrons = self.background_electrons(background)
        k = self.gain_adu_per_e
        variance_adu = electrons * k * k + (self.readout_e * k) ** 2 + 1.0 / 12.0
        return math.sqrt(variance_adu) / (background * self.adu_per_i0)

    def describe(self) -> dict[str, float | int | str]:
        return {
            **asdict(self),
            "adc_max_adu": self.adc_max,
            "gain_adu_per_e": self.gain_adu_per_e,
            "adu_per_i0": self.adu_per_i0,
            "background_electrons": self.background_electrons(),
            "relative_noise_at_background": self.relative_noise_at(),
            "quantization_step_relative_to_background": 1.0 / self.adu_per_i0,
            "seed_namespace": CAMERA_SEED_NAMESPACE,
            "seed_rule": ("blake2b-128(namespace | gain_db | float32 input image bytes) -> numpy default_rng" if self.gain_db is not None
                          else "blake2b-128(namespace | K | bits | float32 input image bytes) -> numpy default_rng"),
        }


class DetectorCamera:
    """Callable ``image -> recorded image`` (both float32, I0 units); deterministic per image content."""

    def __init__(self, config: CameraConfig) -> None:
        config.validate()
        self.config = config
        self._noise = CameraNoise(bits=config.bits, well=config.well_e, readout=config.readout_e, gain=config.gain_adu_per_e)
        if config.gain_db is not None:
            prefix = f"{CAMERA_SEED_NAMESPACE}|gain_db={config.gain_db:.6f}|"
        else:
            prefix = f"{CAMERA_SEED_NAMESPACE}|K={config.conversion_gain_adu_per_e:.6f}|bits={config.bits}|"
        self._seed_prefix = prefix.encode("utf-8")

    def seed_for(self, image: np.ndarray) -> int:
        image = np.ascontiguousarray(image, dtype=np.float32)
        digest = hashlib.blake2b(self._seed_prefix + image.tobytes(), digest_size=16).digest()
        return int.from_bytes(digest, "big")

    def __call__(self, image: np.ndarray) -> np.ndarray:
        image = np.ascontiguousarray(image, dtype=np.float32)
        if image.ndim != 2:
            raise ValueError(f"DetectorCamera expects one (H, W) image, got shape {image.shape}")
        rng = np.random.default_rng(self.seed_for(image))
        scale = self.config.adu_per_i0
        recorded_adu = self._noise.shot_readout_noise(image.astype(np.float64) * scale, clip=True, rng=rng)
        return (recorded_adu / scale).astype(np.float32)


def build_camera(gain_db: float | None = None, **overrides: float | int) -> DetectorCamera | None:
    """None (noise-free float intensity) or a DetectorCamera at ``gain_db`` / a fixed conversion gain."""

    if gain_db is None and overrides.get("conversion_gain_adu_per_e") is None:
        return None
    return DetectorCamera(CameraConfig(gain_db=None if gain_db is None else float(gain_db), **overrides))
