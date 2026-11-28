# Lensless holography particle localization

Code for the experiments of my master's thesis: convolutional networks that
estimate the 3D position (x, y, z) of a single spherical particle from one
simulated in-line lensless hologram.

The repository contains the complete pipeline:

1. **Dataset generation** – Lorenz-Mie near-field holograms of a sphere in water.
2. **Models** – four compact CNN regressors with GroupNorm.
3. **Training** – all four models trained together on identical batches.
4. **Evaluation** – locked-test evaluation and cross-evaluation under camera noise.

Datasets, checkpoints and figures are not stored here.

## Layout

```
src/hololoc/
  config.py       all constants of the experiment (geometry, seeds, windows, camera, training)
  simulation.py   per-sample parameters and the Mie hologram simulator
  generate.py     CLI: write the dataset and its train/val/test split
  dataset.py      on-disk dataset format (memory-mapped NumPy) and split manifest
  windows.py      particle-centred cosine window
  camera.py       camera noise model (shot + readout noise, ADC quantization)
  models.py       the four architectures
  data.py         window -> camera -> standardisation data path, loaders
  train.py        CLI: training and locked-test evaluation
  evaluate.py     CLI: checkpoints evaluated at other noise levels
scripts/run_experiment.sh   the full run matrix
third_party/pyxholo/        Mie field solver (GPLv3, see its README)
tests/
```

## Setup

The runs used Python 3.10, PyTorch 2.9.1 (CUDA 12.8 wheels) and one RTX 2080 Ti
(11 GB). The Docker image reproduces that environment and needs the NVIDIA
Container Toolkit:

```bash
docker build -t hololoc .
docker run --rm --gpus all --shm-size 16g --user "$(id -u):$(id -g)" \
    -v /path/to/storage:/storage hololoc <command>
```

Without Docker: `pip install -r requirements.txt` and set
`PYTHONPATH=src:third_party/pyxholo`. Dataset generation needs an OpenCL
device; training with the default settings needs a CUDA GPU and a C compiler
(`torch.compile`). For bitwise-reproducible GPU runs set
`CUBLAS_WORKSPACE_CONFIG=:4096:8` (the image does).

## Experiment

**Dataset.** 100 000 holograms of 400 x 400 pixels (2.5 µm pitch), stored as
float32 intensity relative to the illumination (background = 1), about 64 GB.
One homogeneous sphere in water (n = 1.33) is illuminated by an
x-polarized plane wave at 550 nm. Uniformly sampled per hologram: diameter
0.25–25 µm, refractive index 1.35–1.60, x within ±100 µm, y within ±30 µm
and distance to the detector z of 1–3 mm. The split is fixed: 85 000 training,
10 000 validation and 5 000 test holograms.

```bash
python3 -m hololoc.generate --output /storage/master
```

**Input conditions.** Each hologram is used unwindowed (`none`) or multiplied
by a cosine contrast window centred on the particle with a radius of 450 µm
(`particle_wide`) or 250 µm (`particle_narrow`). The window is applied first;
the camera then records the result.

**Noise levels.** `clean` is the noise-free intensity. `max8bit` is an 8-bit
camera at one electron per count (about 113 electrons of background, 9.6 %
noise). Models are trained on these two. `g0db` and `g24db` (12-bit, 0 dB and
24 dB gain) are used for evaluation only. Every image has one fixed noise
realization.

**Models.** `raw_tiny` (90 067 parameters), `raw_small` (213 675), `raw_coord`
(656 475, with coordinate channels) and `raw_hf_lite` (705 291, with dilated
convolutions).

**Training.** 50 000 AdamW updates (learning rate 1e-3 with cosine decay,
weight decay 1e-5, effective batch 128 as 4 x 32, gradient-norm clipping at 1),
MSE loss on z-scored targets, mixed-precision training, float32 validation
every 500 updates. The checkpoint with the best validation score is evaluated
once on the test split. One run trains all four models on one condition:

```bash
python3 -m hololoc.train --dataset /storage/master --output-root /storage/runs/clean \
    --window particle_narrow --noise-level clean --seed 42 --evaluate-test
```

Each model gets `model_best.pt`, `metrics.json` (validation history and test
metrics) and `test_predictions.npz` in
`<output-root>/<architecture>/<RUN_ID>/seed_<seed>/`.

The full matrix is 2 noise levels x 3 windows x 5 seeds (42, 314, 2718, 101,
202), i.e. 30 runs and 120 trained models. One run took about 20 hours on the
RTX 2080 Ti.

```bash
scripts/run_experiment.sh /storage/master /storage/experiment
```

**Cross-noise evaluation.** Checkpoints of one training level are evaluated
on the validation split recorded at several noise levels:

```bash
python3 -m hololoc.evaluate --runs-root /storage/runs/clean --dataset /storage/master \
    --output /storage/analysis/noise_eval_clean
```

## Tests

```bash
python3 -m pytest
```

The tests run on the CPU in a few seconds and do not need a dataset.

## License

The code in `src/`, `scripts/` and `tests/` is released under the MIT License
(`LICENSE`). `third_party/pyxholo` is a subset of PyXHolo (University of
Ljubljana, Faculty of Electrical Engineering, Laboratory of Imaging
Technologies) under the GNU GPL v3 or later.
