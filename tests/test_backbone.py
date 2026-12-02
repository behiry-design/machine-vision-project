"""Tests for src/backbone.py (Method 2). Random weights, so no download is needed."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import backbone as bb  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return bb.load_model("cpu", pretrained=False)


def test_preprocess_shape_and_normalisation():
    img = np.full((300, 450, 3), [124, 116, 104], dtype=np.uint8)   # ~ImageNet mean colour
    x = bb.preprocess(img)
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    assert torch.allclose(x, torch.zeros_like(x), atol=0.01)         # mean colour -> ~0


def test_preprocess_channel_order():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    img[..., 0] = 255                                                # pure red
    x = bb.preprocess(img)
    expected = (np.array([1.0, 0.0, 0.0]) - bb.IMAGENET_MEAN) / bb.IMAGENET_STD
    assert np.allclose(x[:, 112, 112].numpy(), expected, atol=1e-5)


def test_model_is_frozen_and_headless(model):
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())
    assert model.num_classes == 0


def test_embedding_shape_and_determinism(model):
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 256, (200, 260, 3), dtype=np.uint8) for _ in range(3)]
    x = torch.stack([bb.preprocess(im) for im in imgs])
    a = bb.embed(model, x)
    b = bb.embed(model, x)
    assert a.shape == (3, 384) and a.dtype == np.float32
    assert np.isfinite(a).all()
    assert np.allclose(a, b)                                         # eval mode: no dropout noise
    single = bb.embed(model, x[:1])                                  # batch size does not matter
    assert np.allclose(single[0], a[0], atol=1e-4)


def test_feature_names_unique():
    names = bb.feature_names(384)
    assert len(set(names)) == 384 and names[0] == "vit_dim000"


def test_normalisation_matches_the_weights_config(model):
    # Guards against a mean/std mismatch (e.g. augreg weights trained with 0.5/0.5).
    assert np.allclose(model.pretrained_cfg["mean"], bb.IMAGENET_MEAN)
    assert np.allclose(model.pretrained_cfg["std"], bb.IMAGENET_STD)
    assert model.pretrained_cfg["interpolation"] == "bicubic"


def test_no_gradients_are_tracked(model):
    x = torch.zeros(1, 3, 224, 224)
    with torch.inference_mode():
        out = model(x)
    assert not out.requires_grad
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 0


def test_preprocess_matches_timm_eval_transform_without_crop():
    # Our direct 224x224 resize = timm's own eval transform with the centre crop removed.
    from PIL import Image
    from timm.data import create_transform
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (180, 300, 3), dtype=np.uint8)     # non-square on purpose
    tf = create_transform((3, 224, 224), interpolation="bicubic", crop_pct=1.0,
                          crop_mode="squash", mean=tuple(bb.IMAGENET_MEAN), std=tuple(bb.IMAGENET_STD))
    ref = tf(Image.fromarray(img))
    assert torch.allclose(bb.preprocess(img), ref, atol=1e-4)


def test_feature_dictionary_schema():
    d = bb.feature_dictionary(384)
    entries = d["features"]
    assert d["n_features"] == len(entries) == 384
    assert [e["index"] for e in entries] == list(range(384))
    assert len({e["name"] for e in entries}) == 384
    keys = {"index", "name", "method", "family", "computation", "preprocessing", "resolution"}
    assert all(set(e) == keys for e in entries)                  # same keys as Method 1
    assert d["families"] == {"backbone": [0, 384]}
