"""Unit tests for src/handcrafted.py   —   run with:  python -m pytest tests -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import handcrafted as hc   # noqa: E402

rng = np.random.default_rng(0)


def rand_img(s=64):
    return rng.integers(0, 256, size=(s, s, 3), dtype=np.uint8)


# ---------- lengths and names ----------
def test_lengths_match_names():
    img = rand_img()
    for fam, fn in hc.FAMILIES.items():
        v = fn(img)
        assert v.ndim == 1 and np.isfinite(v).all()
        assert len(v) == len(hc.family_names(fam, 64)), fam
    assert len(hc.hog_features(img)) == 7 * 7 * 4 * 9          # 64x64: 7x7 blocks of 2x2 cells


def test_every_feature_has_a_description():
    for fam in hc.FAMILIES:
        for n in hc.family_names(fam, 64):
            assert hc.describe(n), n


# ---------- colour ----------
def test_color_constant_image():
    img = np.zeros((32, 32, 3), np.uint8); img[..., 0] = 255          # pure red
    f = hc.color_features(img)
    assert np.isclose(f[0], 1.0) and f[1] == 0 and f[2] == 0          # R mean 1, std 0, skew 0
    r_hist = f[24:24 + hc.COLOR_HIST_BINS]
    assert r_hist[-1] == 1.0                                          # all red in last bin
    assert hc.color_features(img)[-hc.HUE_BINS:][0] == 1.0            # hue 0 deg


def test_color_histograms_sum_to_one():
    f = hc.color_features(rand_img())
    for c in range(3):
        assert np.isclose(f[24 + c * 16: 24 + (c + 1) * 16].sum(), 1.0)
    assert np.isclose(f[-hc.HUE_BINS:].sum(), 1.0)


def test_skewness_sign():
    x = np.concatenate([np.zeros(90), np.ones(10)])                  # long right tail
    assert hc._moments(x)[2] > 0


# ---------- LBP ----------
def test_uniform_lut():
    lut = hc._uniform_lut(8)
    assert lut[0] == 0 and lut[255] == 8                             # all 0 / all 1
    assert lut[0b00001111] == 4                                      # uniform, 4 ones
    assert lut[0b01010101] == 9                                      # non-uniform
    assert set(lut) == set(range(10))


def test_lbp_flat_image_all_ones_label():
    gray = np.full((20, 20), 100.0)
    assert np.all(hc.lbp_image(gray) == 8)                           # neighbours >= centre


def test_lbp_histograms_sum_to_one():
    f = hc.lbp_features(rand_img())
    blocks = f.reshape(1 + hc.LBP_GRID ** 2, hc.LBP_BINS)
    assert np.allclose(blocks.sum(axis=1), 1.0)


def test_lbp_bright_spot_is_zero_label():
    gray = np.zeros((9, 9)); gray[4, 4] = 255                        # centre brighter than all
    assert hc.lbp_image(gray)[4, 4] == 0


# ---------- GLCM ----------
def test_glcm_small_example():
    q = np.array([[0, 0, 1], [1, 2, 2]])
    P = hc.glcm(q, 1, 0, levels=3)
    # horizontal pairs: (0,0) (0,1) (1,2) (2,2) -> symmetric counts / 8
    expected = np.array([[2, 1, 0], [1, 0, 1], [0, 1, 2]]) / 8
    assert np.allclose(P, expected)


def test_glcm_constant_image_props():
    q = np.full((10, 10), 3)
    p = hc.glcm_props(hc.glcm(q, 1, 0))
    assert p["contrast"] == 0 and np.isclose(p["energy"], 1) and np.isclose(p["homogeneity"], 1)
    assert p["entropy"] == 0


def test_glcm_symmetric_normalised():
    q = hc.quantize(hc.to_gray(rand_img()))
    for d in hc.GLCM_DISTANCES:
        for a in hc.GLCM_ANGLES:
            P = hc.glcm(q, d, a)
            assert np.allclose(P, P.T) and np.isclose(P.sum(), 1)


def test_glcm_contrast_higher_for_noise():
    smooth = np.tile(np.arange(64, dtype=np.uint8)[None, :, None] * 4, (64, 1, 3))
    noisy = rand_img()
    c = lambda im: hc.glcm_props(hc.glcm(hc.quantize(hc.to_gray(im)), 1, 0))["contrast"]
    assert c(noisy) > c(smooth)


# ---------- HOG ----------
def test_hog_vertical_edge_votes_zero_degrees():
    img = np.zeros((64, 64, 3), np.uint8); img[:, 32:] = 255         # vertical edge
    ch = hc.cell_histograms(hc.to_gray(img))
    edge_cell = ch[3, 4]                                            # cell containing the edge
    assert edge_cell.sum() > 0
    assert np.isclose(edge_cell[0] + edge_cell[8], edge_cell.sum())  # 0 deg sits between bins 0 and 8
    assert ch[3, 0].sum() == 0                                       # flat cells: no votes


def test_hog_horizontal_edge_votes_90_degrees():
    img = np.zeros((64, 64, 3), np.uint8); img[32:, :] = 255
    ch = hc.cell_histograms(hc.to_gray(img))
    cell = ch[4, 3]
    assert np.argmax(cell) == 4                                      # bin centre 90 deg


def test_hog_blocks_l2hys_bounded():
    blk = hc.hog_blocks(rand_img())
    norms = np.linalg.norm(blk, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-3)
    assert blk.max() <= 0.2 / 0.2 + 1e-6                             # after clip + renorm


def test_pooled_hog_length():
    assert len(hc.pooled_hog_features(rand_img())) == hc.HOG_POOL_GRID ** 2 * hc.HOG_BINS
