import numpy as np
import pytest
import torch

from deepfake_detector.data import list_images, make_dataset, find_split_dir
from deepfake_detector.metrics import best_threshold, compute_metrics
from deepfake_detector.models import MODEL_NAMES, build_model, log_spectrum


def test_dataset_layout(tiny_dataset):
    samples = list_images(find_split_dir(tiny_dataset, "train"))
    labels = [lbl for _, lbl in samples]
    assert labels.count(0) == 24 and labels.count(1) == 24


def test_dataset_item_shape(tiny_dataset):
    ds = make_dataset(tiny_dataset, "val", img_size=64)
    x, y = ds[0]
    assert x.shape == (3, 64, 64)
    assert y in (0.0, 1.0)


def test_limit_is_balanced(tiny_dataset):
    ds = make_dataset(tiny_dataset, "train", img_size=64, limit=10)
    assert len(ds) == 10 and ds.labels.count(1) == 5


def test_missing_split_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train"):
        find_split_dir(tmp_path, "train")


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_output_one_logit(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2,)
    assert hasattr(model, "gradcam_layer")


def test_log_spectrum_is_standardised():
    spec = log_spectrum(torch.randn(2, 3, 32, 32))
    assert spec.shape == (2, 1, 32, 32)
    assert abs(spec.mean().item()) < 1e-3


def test_metrics():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert m["accuracy"] == 1.0 and m["auc"] == 1.0 and m["tp"] == 2
    t = best_threshold([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert 0.4 < t <= 0.6
    assert np.isnan(compute_metrics([1, 1], [0.6, 0.7])["auc"])
