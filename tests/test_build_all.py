"""Tests for src/build_all.py (section 5) on tiny fake feature folders."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from build_all import build_all, METHODS, SPLITS  # noqa: E402

WIDTHS = {"handcrafted": 3, "backbone": 2, "bovw": 4}


def make_method(root, m, y, ids=None):
    d = root / m
    d.mkdir()
    w = WIDTHS[m]
    for s in SPLITS:
        np.save(d / f"X_{s}.npy", np.full((len(y), w), METHODS.index(m), np.float32))
        np.save(d / f"y_{s}.npy", y)
        if ids is not None:
            np.save(d / f"ids_{s}.npy", ids)
    (d / "families.json").write_text(json.dumps({m: [0, w]}))
    feats = [{"index": i, "name": f"{m}_{i}", "method": m} for i in range(w)]
    (d / "feature_dictionary.json").write_text(json.dumps({"n_features": w, "features": feats}))


def test_concatenates_in_order_and_shifts_columns(tmp_path):
    y, ids = np.array([0, 1, 2]), np.array(["a", "b", "c"])
    make_method(tmp_path, "handcrafted", y)
    make_method(tmp_path, "backbone", y, ids)
    make_method(tmp_path, "bovw", y, ids)
    build_all(str(tmp_path))
    out = tmp_path / "all"
    X = np.load(out / "X_train.npy")
    assert X.shape == (3, 9)
    assert (X[:, :3] == 0).all() and (X[:, 3:5] == 1).all() and (X[:, 5:] == 2).all()
    assert np.array_equal(np.load(out / "ids_val.npy"), ids)
    fam = json.loads((out / "families.json").read_text())
    assert fam == {"handcrafted": [0, 3], "backbone": [3, 5], "bovw": [5, 9]}
    fd = json.loads((out / "feature_dictionary.json").read_text())
    assert [e["index"] for e in fd["features"]] == list(range(9))
    assert fd["features"][3]["name"] == "backbone_0"


def test_stops_when_labels_differ(tmp_path):
    make_method(tmp_path, "handcrafted", np.array([0, 1, 2]))
    make_method(tmp_path, "backbone", np.array([0, 2, 1]))
    make_method(tmp_path, "bovw", np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="labels"):
        build_all(str(tmp_path))
