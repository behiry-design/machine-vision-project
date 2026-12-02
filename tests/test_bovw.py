"""Tests for src/bovw.py (Method 3)."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("cv2")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import bovw as bw  # noqa: E402


def textured_image(seed=0, size=(240, 320)):
    rng = np.random.default_rng(seed)
    import cv2
    g = cv2.GaussianBlur(rng.integers(0, 256, size).astype(np.uint8), (0, 0), 2)
    return np.repeat(g[..., None], 3, axis=2)


def test_to_gray224_shape():
    g = bw.to_gray224(textured_image())
    assert g.shape == (224, 224) and g.dtype == np.uint8


def test_sift_descriptors_are_uint8_lossless():
    import cv2
    gray = bw.to_gray224(textured_image())
    kps, d = bw.sift_descriptors(gray)
    _, raw = cv2.SIFT_create().detectAndCompute(gray, None)
    assert len(kps) > 0 and d.shape == (len(kps), 128) and d.dtype == np.uint8
    assert np.array_equal(d.astype(np.float32), raw)         # caching as uint8 loses nothing


def test_blank_image_has_no_keypoints_and_zero_histogram():
    kps, d = bw.sift_descriptors(np.full((224, 224), 128, np.uint8))
    assert len(kps) == 0 and d.shape == (0, 128)
    h = bw.bovw_histogram(d, np.random.default_rng(0).random((10, 128)).astype(np.float32))
    assert h.shape == (10,) and not h.any() and np.isfinite(h).all()


def test_sample_caps_descriptors_per_image():
    rng = np.random.default_rng(0)
    descs = [np.zeros((n, 128), np.uint8) for n in (0, 50, 200, 1000)]
    s = bw.sample_for_vocab(descs, rng)
    assert len(s) == 0 + 50 + 200 + 200 and s.dtype == np.float32


def test_assign_matches_brute_force():
    rng = np.random.default_rng(0)
    desc = rng.integers(0, 256, (500, 128)).astype(np.uint8)
    cent = rng.random((37, 128)).astype(np.float32) * 255
    brute = np.argmin(((desc[:, None, :].astype(np.float64) - cent[None]) ** 2).sum(-1), axis=1)
    assert np.array_equal(bw.assign(desc, cent, chunk=64), brute)


def test_histogram_is_l1_normalised():
    rng = np.random.default_rng(1)
    desc = rng.integers(0, 256, (123, 128)).astype(np.uint8)
    cent = rng.random((20, 128)).astype(np.float32) * 255
    h = bw.bovw_histogram(desc, cent)
    assert h.shape == (20,) and np.isclose(h.sum(), 1.0) and (h >= 0).all()
    # counts recovered: every bin is a multiple of 1/123
    assert np.allclose(h * 123, np.round(h * 123), atol=1e-4)


def test_fit_vocabulary_is_bit_reproducible():
    # Big enough to need many iterations, where multithreaded k-means would drift.
    rng = np.random.default_rng(2)
    sample = (rng.random((20000, 128)) * 255).astype(np.float32)
    a, info = bw.fit_vocabulary(sample, 50, seed=42, return_info=True)
    b = bw.fit_vocabulary(sample, 50, seed=42)
    assert a.shape == (50, 128)
    assert np.array_equal(a, b)                               # single thread -> identical
    assert info["n_iter"] >= 1 and "converged" in info


def test_batched_histograms_equal_per_image_histograms():
    rng = np.random.default_rng(3)
    descs = [rng.integers(0, 256, (n, 128)).astype(np.uint8) for n in (40, 0, 7, 300, 0, 1)]
    cent = (rng.random((25, 128)) * 255).astype(np.float32)
    H = bw.histograms(descs, cent)
    assert H.shape == (6, 25) and np.isfinite(H).all()
    for i, d in enumerate(descs):
        assert np.array_equal(H[i], bw.bovw_histogram(d, cent))
    assert not H[1].any() and not H[4].any()                 # no keypoints -> all zeros
    assert np.allclose(H[[0, 2, 3, 5]].sum(axis=1), 1.0)


def test_feature_names_unique():
    names = bw.feature_names(500)
    assert len(set(names)) == 500 and names[0] == "bovw_word000"
