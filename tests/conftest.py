"""Shared fixtures: a tiny synthetic dataset and a quickly-trained checkpoint."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory) -> Path:
    import make_demo_dataset

    out = tmp_path_factory.mktemp("data") / "tiny"
    make_demo_dataset.main(["--out", str(out), "--size", "64",
                            "--n-train", "24", "--n-val", "8", "--n-test", "8"])
    return out


@pytest.fixture(scope="session")
def tiny_checkpoint(tiny_dataset, tmp_path_factory) -> Path:
    from deepfake_detector import train

    runs = tmp_path_factory.mktemp("runs")
    export = runs / "model.pt"
    train.main(["--data-dir", str(tiny_dataset), "--model", "simple_cnn", "--img-size", "64",
                "--epochs", "1", "--batch-size", "8", "--num-workers", "0",
                "--runs-dir", str(runs), "--run-name", "t", "--export", str(export)])
    assert export.exists()
    return export
