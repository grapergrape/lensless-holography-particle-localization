import json
import subprocess
import sys

import numpy as np
import torch

from hololoc.evaluate import load_checkpoint
from hololoc.train import build_parser, run


def train(dataset, output, *extra):
    args = build_parser().parse_args([
        "--dataset", str(dataset), "--output-root", str(output), "--window", "particle_narrow", "--noise-level", "max8bit",
        "--architectures", "raw_tiny", "raw_coord", "--max-updates", "4", "--val-interval", "2", "--batch-size", "8",
        "--accumulation-steps", "2", "--workers", "0", "--cpu", "--no-compile", "--evaluate-test", *extra,
    ])
    return run(args)


def test_short_run_is_reproducible_and_checkpoint_reloads(small_dataset, tmp_path):
    first = train(small_dataset, tmp_path / "a")
    second = train(small_dataset, tmp_path / "b")
    for name in ("raw_tiny", "raw_coord"):
        directory = tmp_path / "a" / name / "V5-400-PC-NARROW" / "seed_42"
        metrics = json.loads((directory / "metrics.json").read_text())
        assert [row["update"] for row in metrics["history"]] == [2, 4]
        assert metrics["config"]["noise_level"] == "max8bit" and metrics["config"]["effective_batch"] == 16
        assert metrics["test_metrics"] == second[name]["test_metrics"] == first[name]["test_metrics"]
        predictions = np.load(directory / "test_predictions.npz")
        assert predictions["predictions_mm"].shape == (8, 3) and np.isfinite(predictions["predictions_mm"]).all()
        model, checkpoint = load_checkpoint(directory / "model_best.pt")
        other = torch.load(tmp_path / "b" / name / "V5-400-PC-NARROW" / "seed_42" / "model_best.pt", weights_only=False)
        assert all(torch.equal(v, other["model_state_dict"][k]) for k, v in checkpoint["model_state_dict"].items())
        assert checkpoint["normalisation"] == {"kind": "groupnorm", "groups": 8} and checkpoint["noise_level"] == "max8bit"
        assert model(torch.zeros(1, 1, 32, 32)).shape == (1, 3)


def test_evaluate_cli(small_dataset, tmp_path):
    train(small_dataset, tmp_path / "runs")
    subprocess.run([
        sys.executable, "-m", "hololoc.evaluate", "--runs-root", str(tmp_path / "runs"), "--dataset", str(small_dataset),
        "--output", str(tmp_path / "eval"), "--windows", "particle_narrow", "--seeds", "42", "--eval-levels", "clean", "max8bit",
        "--workers", "0", "--cpu",
    ], check=True)
    summary = json.loads((tmp_path / "eval" / "noise_eval.json").read_text())
    rows = [r for r in summary["results"] if r["eval_level"] != "chance_train_mean"]
    assert {(r["architecture"], r["eval_level"]) for r in rows} == {(a, l) for a in ("raw_tiny", "raw_coord") for l in ("clean", "max8bit")}
    assert all(r["trained_level"] == "max8bit" and np.isfinite(r["mae_um"]["z"]) for r in rows)
