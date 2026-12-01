"""
probe.py  —  fixed descriptor + 1-NN used ONLY to compare preprocessing settings.

The project says: "Change one step at a time, keep the descriptor and classifier
fixed". This file is that fixed descriptor and classifier.

Probe descriptor (simple, from scratch, sensitive to the preprocessing steps):
  * RGB histogram, 8 bins per channel                       -> 24 features
  * Hue histogram, 16 bins                                  -> 16 features
  * Gradient-orientation histograms on 16x16-pixel cells,
    9 unsigned bins, L2-normalised per cell                 -> (size/16)^2 * 9
      size 128 -> 576,  size 96 -> 324,  size 64 -> 144

Once the team's real handcrafted descriptors (colour, LBP, GLCM, HOG) are ready,
they can replace `probe_features` and the experiment can be re-run unchanged.

1-NN: Euclidean distance, features standardised with TRAIN statistics, NumPy only.
"""
import numpy as np
from matplotlib.colors import rgb_to_hsv

CELL = 16
ORI_BINS = 9


def probe_features(img):
    """img: RGB uint8 (H, W, 3) -> 1-D float32 feature vector."""
    H, W, _ = img.shape
    n = H * W

    # colour: RGB histograms (8 bins / channel)
    rgb_hist = [np.bincount((img[..., c] >> 5).ravel(), minlength=8) / n for c in range(3)]

    # colour: hue histogram (16 bins)
    hue = rgb_to_hsv(img.astype(np.float32) / 255.0)[..., 0]
    hue_bin = np.minimum((hue * 16).astype(np.int64), 15)
    hue_hist = np.bincount(hue_bin.ravel(), minlength=16) / n

    # gradients: orientation histograms per cell (central differences)
    g = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)                       # unsigned, 0..pi
    ori = np.minimum((ang / np.pi * ORI_BINS).astype(np.int64), ORI_BINS - 1)

    ncy, ncx = H // CELL, W // CELL
    gy_idx = np.minimum(np.arange(H) // CELL, ncy - 1)
    gx_idx = np.minimum(np.arange(W) // CELL, ncx - 1)
    cell = gy_idx[:, None] * ncx + gx_idx[None, :]
    idx = cell * ORI_BINS + ori
    grad = np.bincount(idx.ravel(), weights=mag.ravel(), minlength=ncy * ncx * ORI_BINS)
    grad = grad.reshape(ncy * ncx, ORI_BINS)
    grad = grad / (np.linalg.norm(grad, axis=1, keepdims=True) + 1e-6)

    return np.concatenate(rgb_hist + [hue_hist, grad.ravel()]).astype(np.float32)


def standardize(train, *others):
    """Standardise with TRAIN mean/std only (no leakage)."""
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd[sd < 1e-8] = 1.0
    out = [(train - mu) / sd] + [(o - mu) / sd for o in others]
    return out


def one_nn_predict(X_train, y_train, X_query, batch=512):
    """1-NN, Euclidean, vectorised: ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b"""
    tr_sq = (X_train ** 2).sum(axis=1)
    preds = np.empty(len(X_query), dtype=y_train.dtype)
    for s in range(0, len(X_query), batch):
        q = X_query[s:s + batch]
        d2 = (q ** 2).sum(axis=1)[:, None] + tr_sq[None, :] - 2.0 * q @ X_train.T
        preds[s:s + batch] = y_train[np.argmin(d2, axis=1)]
    return preds
