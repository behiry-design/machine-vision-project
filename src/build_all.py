"""
build_all.py  —  CSE480 Milestone 1, section 5: the ALL feature set

Concatenates the three methods column by column, in the order handcrafted | backbone | bovw
(2228 + 384 + 100 = 2712 columns), after checking that every split has the same labels
(and image IDs, where saved) in all three methods. Saves
    features/all/X_{split}.npy, y_{split}.npy, ids_{split}.npy,
                 families.json          (every family, column ranges shifted by the method's offset)
                 feature_dictionary.json (all entries merged, re-indexed 0..2711)
The method folders themselves are not changed.

Usage (repo root):
    python src/build_all.py
"""
import json
import os

import numpy as np

METHODS = ["handcrafted", "backbone", "bovw"]       # column order of ALL
SPLITS = ["train", "val", "test"]


def build_all(features_dir="features", out_name="all"):
    out_dir = os.path.join(features_dir, out_name)
    os.makedirs(out_dir, exist_ok=True)

    # ---- matrices: check alignment, then concatenate
    for s in SPLITS:
        Xs, y, ids = [], None, None
        for m in METHODS:
            d = os.path.join(features_dir, m)
            Xs.append(np.load(os.path.join(d, f"X_{s}.npy")))
            y_m = np.load(os.path.join(d, f"y_{s}.npy"))
            if y is None:
                y = y_m
            elif not np.array_equal(y, y_m):
                raise ValueError(f"{s}: labels of {m} differ from {METHODS[0]}")
            id_path = os.path.join(d, f"ids_{s}.npy")
            if os.path.exists(id_path):
                ids_m = np.load(id_path)
                if ids is None:
                    ids = ids_m
                elif not np.array_equal(ids, ids_m):
                    raise ValueError(f"{s}: image IDs of {m} differ")
        X = np.concatenate(Xs, axis=1).astype(np.float32)
        np.save(os.path.join(out_dir, f"X_{s}.npy"), X)
        np.save(os.path.join(out_dir, f"y_{s}.npy"), y)
        if ids is not None:
            np.save(os.path.join(out_dir, f"ids_{s}.npy"), ids)
        print(f"  {s}: {X.shape}")

    # ---- families and feature dictionary, shifted by each method's column offset
    families, entries, offset = {}, [], 0
    for m in METHODS:
        with open(os.path.join(features_dir, m, "families.json")) as f:
            for fam, (a, b) in json.load(f).items():
                families[fam] = [a + offset, b + offset]
        with open(os.path.join(features_dir, m, "feature_dictionary.json")) as f:
            fd = json.load(f)
        for e in fd["features"]:
            entries.append({**e, "index": len(entries)})
        offset += fd["n_features"]
    assert offset == X.shape[1] == len(entries), "dictionary and matrix widths differ"
    assert len({e["name"] for e in entries}) == len(entries), "duplicate feature names"

    with open(os.path.join(out_dir, "families.json"), "w") as f:
        json.dump(families, f, indent=2)
    with open(os.path.join(out_dir, "feature_dictionary.json"), "w") as f:
        json.dump({"method": "all", "n_features": len(entries), "order": METHODS,
                   "families": families, "features": entries}, f, indent=1)
    print(f"  {len(entries)} features, families: {list(families)}")


if __name__ == "__main__":
    build_all()
