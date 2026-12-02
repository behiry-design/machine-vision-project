"""
features_io.py  —  load cached feature matrices (for the K-NN, mRMR and report code).

Example:
    from features_io import load_features
    Xtr, ytr = load_features("handcrafted", "train")                 # all handcrafted
    Xtr, ytr = load_features("handcrafted", "train", ["lbp", "glcm"]) # some families only
"""
import json
import os

import numpy as np

FEATURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "features")


def load_features(method, split, families=None, features_dir=FEATURES_DIR):
    d = os.path.join(features_dir, method)
    X = np.load(os.path.join(d, f"X_{split}.npy"))
    y = np.load(os.path.join(d, f"y_{split}.npy"))
    if families is None:
        return X, y
    with open(os.path.join(d, "families.json")) as f:
        fam = json.load(f)
    cols = np.concatenate([np.arange(fam[k][0], fam[k][1]) for k in families])
    return X[:, cols], y


def family_columns(method, features_dir=FEATURES_DIR):
    """{family: [start, end)} column ranges inside the method's matrix."""
    with open(os.path.join(features_dir, method, "families.json")) as f:
        return json.load(f)


def cpu_name():
    """CPU model for the hardware column of the timing tables (Linux: /proc/cpuinfo)."""
    import platform
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()
