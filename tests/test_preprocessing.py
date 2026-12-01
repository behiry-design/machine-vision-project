"""Unit tests for src/preprocessing.py   —   run with:  python -m pytest tests -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import preprocessing as pp   # noqa: E402

rng = np.random.default_rng(0)


def rand_img(h=32, w=32):
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


# ---------- filters ----------
def test_kernels_sum_to_one():
    assert np.isclose(pp.mean_kernel(5).sum(), 1.0)
    g = pp.gaussian_kernel(1.0)
    assert g.shape == (7, 7) and np.isclose(g.sum(), 1.0)
    assert g[3, 3] == g.max()                      # peak in the centre


def test_filters_keep_constant_image():
    img = np.full((20, 20, 3), 77, dtype=np.uint8)
    for out in (pp.mean_filter(img, 3), pp.gaussian_filter(img, 1.0), pp.median_filter(img, 3)):
        assert out.shape == img.shape and out.dtype == np.uint8
        assert np.all(out == 77)


def test_mean_filter_matches_manual_average():
    img = rand_img(10, 10)
    out = pp.mean_filter(img, 3)
    manual = img[3:6, 4:7, 1].astype(float).mean()      # interior pixel (4, 5), channel G
    assert abs(int(out[4, 5, 1]) - manual) <= 0.5


def test_median_removes_salt_noise():
    img = np.full((15, 15, 3), 100, dtype=np.uint8)
    img[7, 7] = 255                                      # one noisy pixel
    out = pp.median_filter(img, 3)
    assert np.all(out == 100)


def test_gaussian_reduces_noise():
    img = rand_img(64, 64)
    assert pp.gaussian_filter(img, 1.0).astype(float).std() < img.astype(float).std()


# ---------- contrast ----------
def test_histogram_counts():
    ch = np.array([[0, 0, 5], [255, 5, 5]], dtype=np.uint8)
    h = pp.histogram(ch)
    assert h.shape == (256,) and h[0] == 2 and h[5] == 3 and h[255] == 1 and h.sum() == 6


def test_equalize_spreads_low_contrast_channel():
    ch = rng.integers(100, 120, size=(50, 50)).astype(np.uint8)
    eq = pp.equalize_channel(ch)
    assert eq.min() == 0 and eq.max() == 255
    # equalised CDF is roughly a straight line
    cdf = np.cumsum(pp.histogram(eq)) / eq.size
    assert np.abs(cdf - np.linspace(0, 1, 256)).max() < 0.1


def test_hist_equalize_rgb_shape():
    out = pp.hist_equalize(rand_img())
    assert out.shape == (32, 32, 3) and out.dtype == np.uint8


def test_contrast_stretch_full_range():
    img = rng.integers(80, 160, size=(40, 40, 3)).astype(np.uint8)
    out = pp.contrast_stretch(img, 0, 100)
    assert out.min() == 0 and out.max() == 255


def test_contrast_stretch_constant_image_unchanged():
    img = np.full((10, 10, 3), 50, dtype=np.uint8)
    assert np.array_equal(pp.contrast_stretch(img), img)


# ---------- normalisation ----------
def test_zscore_same_output_for_brightness_change():
    img = rng.integers(50, 150, size=(30, 30, 3)).astype(np.uint8)
    brighter = (img.astype(int) + 60).astype(np.uint8)    # same image, shifted intensity
    a = pp.intensity_normalize(img).astype(int)
    b = pp.intensity_normalize(brighter).astype(int)
    assert np.abs(a - b).max() <= 1


def test_zscore_channel_balances_channels():
    img = rand_img()
    img[..., 0] = img[..., 0] // 4                        # make red channel dark
    out = pp.intensity_normalize(img, per_channel=True).astype(float)
    means = out.mean(axis=(0, 1))
    assert means.max() - means.min() < 5


# ---------- pipeline ----------
def test_resize_sizes():
    img = rand_img(300, 200)
    for s in (128, 96, 64):
        assert pp.resize(img, s).shape == (s, s, 3)


def test_full_pipeline_runs_for_every_option():
    img = rand_img(150, 120)
    for f in ("none", "mean", "gaussian", "median"):
        for c in ("none", "histeq", "stretch"):
            for n in ("none", "zscore", "zscore_channel"):
                cfg = pp.make_config(size=64, filter=f, contrast=c, normalize=n)
                out = pp.preprocess(img, cfg)
                assert out.shape == (64, 64, 3) and out.dtype == np.uint8
