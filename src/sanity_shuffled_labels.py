"""
sanity_shuffled_labels.py  —  label-permutation control for every cached feature set.

For each feature set, 1-NN VAL accuracy (Euclidean, TRAIN-standardised) is computed with
the true TRAIN labels and with randomly shuffled TRAIN labels (5 permutations, seeds 0..4).
With shuffled labels the accuracy should fall to chance (1/37 = 2.7%). If it does not, the
features or the split leak label information. Uses TRAIN and VAL only; TEST is never read.

Writes results/sanity/shuffled_labels.csv.

Usage (repo root):
    python src/sanity_shuffled_labels.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_io import load_features, family_columns     # noqa: E402
from probe import standardize, one_nn_predict             # noqa: E402

N_PERM = 5


def feature_sets():
    """{name: (method, families or None)} for every method whose features are cached."""
    sets = {}
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "features")
    if os.path.exists(os.path.join(root, "handcrafted", "X_train.npy")):
        for fam in family_columns("handcrafted"):
            sets[fam] = ("handcrafted", [fam])
        sets["all_handcrafted"] = ("handcrafted", None)
    for m in ("backbone", "bovw", "all"):
        if os.path.exists(os.path.join(root, m, "X_train.npy")):
            sets[m] = (m, None)
    return sets


def main():
    rows = []
    for name, (method, fams) in feature_sets().items():
        Xtr, ytr = load_features(method, "train", fams)
        Xva, yva = load_features(method, "val", fams)
        a, b = standardize(Xtr, Xva)
        true_acc = float((one_nn_predict(a, ytr, b) == yva).mean())
        shuf = [float((one_nn_predict(a, np.random.default_rng(s).permutation(ytr), b) == yva).mean())
                for s in range(N_PERM)]
        rows.append({"feature_set": name, "n_features": Xtr.shape[1],
                     "val_acc_true_labels": round(true_acc, 4),
                     "val_acc_shuffled_mean": round(float(np.mean(shuf)), 4),
                     "val_acc_shuffled_max": round(float(np.max(shuf)), 4),
                     "chance": round(1 / 37, 4), "n_permutations": N_PERM})
        print(f"  {name:16s} true {true_acc:.4f}   shuffled mean {np.mean(shuf):.4f} (max {np.max(shuf):.4f})")
    out = "results/sanity/shuffled_labels.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
