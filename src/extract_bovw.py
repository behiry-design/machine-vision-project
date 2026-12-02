"""
extract_bovw.py  —  CSE480 Milestone 1, Method 3 (Bag of Visual Words on SIFT, see src/bovw.py)

1. SIFT descriptors for every TRAIN, VAL and TEST image (224 x 224 greyscale), in the row
   order of data/splits/*.csv, cached once in cache/bovw/ (git-ignored).
2. For each vocabulary size k in {100, 200, 500}: k-means on <= 200 random descriptors per
   TRAIN image, then 1-NN VAL accuracy (Euclidean, TRAIN-standardised, as in the rest of M1).
   The best k on VAL is kept (ties keep the smaller k). TEST is not used for the choice.
3. TEST histograms are built only with the chosen vocabulary.

Saves  features/bovw/X_{split}.npy, y_{split}.npy, ids_{split}.npy, vocabulary.npy,
                    families.json, feature_dictionary.json
       results/bovw/vocab_selection.csv, extraction_time.csv, keypoint_stats.csv, fig_keypoints.png

Usage (repo root):
    python src/extract_bovw.py [--limit 200]
"""
import argparse
import json
import os
import platform
import sys
import time

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bovw as bw                                  # noqa: E402
from preprocessing import load_rgb                 # noqa: E402
from probe import standardize, one_nn_predict      # noqa: E402

SPLITS = ("train", "val", "test")
SEED = 42


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def load_descriptors(df, data_dir, cache_path):
    """One (n_i, 128) uint8 array per image + ms per image for resize and for SIFT.
    Cached in one .npz with the image names; a cache that does not match the CSV is rebuilt."""
    names = df["image"].to_numpy().astype(str)
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        if np.array_equal(d["images"], names):
            return np.split(d["desc"], np.cumsum(d["counts"])[:-1]), float(d["resize_ms"]), float(d["sift_ms"])
    descs, t_resize, t_sift = [], 0.0, 0.0
    for p in df["image_path"]:
        img = load_rgb(os.path.join(data_dir, p))          # JPEG decode: not timed
        t0 = time.perf_counter()
        gray = bw.to_gray224(img)
        t1 = time.perf_counter()
        descs.append(bw.sift_descriptors(gray)[1])
        t_resize += t1 - t0
        t_sift += time.perf_counter() - t1
    resize_ms, sift_ms = 1000 * t_resize / len(df), 1000 * t_sift / len(df)
    np.savez(cache_path, desc=np.concatenate(descs), counts=[len(d) for d in descs],
             images=names, resize_ms=resize_ms, sift_ms=sift_ms)
    return descs, resize_ms, sift_ms


def val_accuracy(Htr, ytr, Hva, yva):
    a, b = standardize(Htr, Hva)
    return float((one_nn_predict(a, ytr, b) == yva).mean())


def fig_keypoints(rows, data_dir, centroids, path):
    fig, ax = plt.subplots(len(rows), 3, figsize=(13, 3.4 * len(rows)))
    for r, (_, row) in enumerate(rows.iterrows()):
        img = load_rgb(os.path.join(data_dir, row["image_path"]))
        gray = bw.to_gray224(img)
        kps, d = bw.sift_descriptors(gray)
        vis = cv2.drawKeypoints(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), kps, None, color=(255, 0, 0),
                                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        ax[r, 0].imshow(cv2.resize(img, (bw.INPUT_SIZE, bw.INPUT_SIZE), interpolation=cv2.INTER_CUBIC))
        ax[r, 0].set_title(row["breed"].replace("_", " ").title(), fontsize=9)
        ax[r, 1].imshow(vis)
        ax[r, 1].set_title(f"SIFT keypoints: {len(kps)} (circle = scale, line = orientation)", fontsize=9)
        ax[r, 0].axis("off"); ax[r, 1].axis("off")
        ax[r, 2].bar(range(len(centroids)), bw.bovw_histogram(d, centroids), width=1.0)
        ax[r, 2].set_title(f"BoVW histogram ({len(centroids)} words, L1-normalised)", fontsize=9)
        ax[r, 2].set_xlabel("visual word", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/oxford-iiit-pet")
    ap.add_argument("--splits_dir", default="data/splits")
    ap.add_argument("--features_dir", default="features/bovw")
    ap.add_argument("--results_dir", default="results/bovw")
    ap.add_argument("--cache_dir", default="cache/bovw")
    ap.add_argument("--limit", type=int, default=None, help="quick test, ~limit images per split")
    args = ap.parse_args()
    if args.limit:      # quick tests go to cache/ (git-ignored), never to features/ or results/
        args.features_dir = args.results_dir = args.cache_dir = f"cache/bovw_limit{args.limit}"
    for d in (args.features_dir, args.results_dir, args.cache_dir):
        os.makedirs(d, exist_ok=True)

    # ---- 1. SIFT descriptors
    dfs, descs, y, t_resize, t_sift = {}, {}, {}, {}, {}
    for s in SPLITS:
        print(f"SIFT on {s.upper()} ...")
        df = pd.read_csv(os.path.join(args.splits_dir, f"{s}.csv"))
        if args.limit:
            df = df.groupby("label", group_keys=False).head(max(1, args.limit // 37))
        dfs[s], y[s] = df, df["label"].to_numpy()
        descs[s], t_resize[s], t_sift[s] = load_descriptors(df, args.data_dir,
                                                             os.path.join(args.cache_dir, f"{s}_sift.npz"))
        hc = f"features/handcrafted/y_{s}.npy"
        if not args.limit and os.path.exists(hc):
            assert np.array_equal(np.load(hc), y[s]), f"{s}: rows do not line up with Method 1"
    counts = {s: np.array([len(d) for d in descs[s]]) for s in SPLITS}
    kp = pd.DataFrame([{"split": s, "images": len(c), "mean_keypoints": round(c.mean(), 1),
                        "min_keypoints": int(c.min()), "max_keypoints": int(c.max()),
                        "images_without_keypoints": int((c == 0).sum())} for s, c in counts.items()])
    kp.to_csv(os.path.join(args.results_dir, "keypoint_stats.csv"), index=False)
    print(kp.to_string(index=False))

    # ---- 2. choose the vocabulary size on VAL (vocabulary fitted on TRAIN descriptors only)
    sample = bw.sample_for_vocab(descs["train"], np.random.default_rng(SEED))
    print(f"Vocabulary sample: {len(sample):,} TRAIN descriptors")
    rows, vocab, H = [], {}, {}
    for k in bw.VOCAB_SIZES:
        t0 = time.perf_counter()
        vocab[k], info = bw.fit_vocabulary(sample, k, SEED, return_info=True)
        fit_s = time.perf_counter() - t0
        H[k] = {s: bw.histograms(descs[s], vocab[k]) for s in ("train", "val")}
        acc = val_accuracy(H[k]["train"], y["train"], H[k]["val"], y["val"])
        rows.append({"vocab_size": k, "val_acc_1nn": round(acc, 4), "val_correct": round(acc * len(y["val"])),
                     "kmeans_fit_s": round(fit_s, 1), "kmeans_iterations": info["n_iter"],
                     "kmeans_converged": info["converged"],
                     "train_hist_zero_fraction": round(float((H[k]["train"] == 0).mean()), 3)})
        print(f"  k = {k}: VAL 1-NN acc = {acc:.4f}  (k-means {fit_s:.0f} s, {info['n_iter']} iterations)")
    sel = pd.DataFrame(rows)
    best_k = int(sel.loc[sel["val_acc_1nn"].idxmax(), "vocab_size"])   # first maximum = smaller k
    sel["chosen"] = sel["vocab_size"] == best_k
    sel.to_csv(os.path.join(args.results_dir, "vocab_selection.csv"), index=False)
    print(f"  -> chosen vocabulary size: {best_k}")

    # ---- 3. final matrices; TEST is built only now
    C = vocab[best_k]
    X = dict(H[best_k])
    t0 = time.perf_counter()
    X["test"] = bw.histograms(descs["test"], C)
    assign_ms = 1000 * (time.perf_counter() - t0) / len(descs["test"])
    for s in SPLITS:
        np.save(os.path.join(args.features_dir, f"X_{s}.npy"), X[s])
        np.save(os.path.join(args.features_dir, f"y_{s}.npy"), y[s])
        np.save(os.path.join(args.features_dir, f"ids_{s}.npy"), dfs[s]["image"].to_numpy().astype(str))
    np.save(os.path.join(args.features_dir, "vocabulary.npy"), C)
    families = {"bovw": [0, best_k]}
    with open(os.path.join(args.features_dir, "families.json"), "w") as f:
        json.dump(families, f, indent=2)
    entries = [{"index": i, "name": n, "method": "bovw", "family": "bovw", "computation": bw.describe(i, best_k),
                "preprocessing": "rgb|resize224_bicubic|gray", "resolution": f"{bw.INPUT_SIZE}x{bw.INPUT_SIZE}"}
               for i, n in enumerate(bw.feature_names(best_k))]
    with open(os.path.join(args.features_dir, "feature_dictionary.json"), "w") as f:
        json.dump({"method": "bovw", "n_features": best_k,
                   "sift": f"cv2.SIFT_create() defaults, opencv {cv2.__version__}",
                   "vocabulary": f"k-means (scikit-learn, k-means++, seed {SEED}, 1 thread) on {len(sample)} "
                                 f"TRAIN descriptors; k={best_k} chosen on VAL from {list(bw.VOCAB_SIZES)}",
                   "families": families, "features": entries}, f, indent=1)

    # ---- cost per image (CPU)
    n = sum(len(descs[s]) for s in SPLITS)
    resize_ms = sum(t_resize[s] * len(descs[s]) for s in SPLITS) / n
    sift_ms = sum(t_sift[s] * len(descs[s]) for s in SPLITS) / n
    tdf = pd.DataFrame([("resize 224 + greyscale", resize_ms), ("SIFT detect + describe", sift_ms),
                        (f"assign to {best_k} words + histogram", assign_ms),
                        ("TOTAL per image", resize_ms + sift_ms + assign_ms)],
                       columns=["step", "ms_per_image"]).round(3)
    tdf["kmeans_fit_s_one_off"] = sel.loc[sel.chosen, "kmeans_fit_s"].iloc[0]
    tdf["memory_MB_all_splits"] = round(best_k * 4 * n / 2 ** 20, 2)
    tdf["memory_MB_train"] = round(best_k * 4 * len(descs["train"]) / 2 ** 20, 2)
    tdf["hardware"] = f"CPU {cpu_name()} | {platform.system()} | Python {platform.python_version()} | opencv {cv2.__version__}"
    tdf.to_csv(os.path.join(args.results_dir, "extraction_time.csv"), index=False)
    print(tdf.drop(columns="hardware").to_string(index=False))

    tr = dfs["train"]
    ex = pd.concat([tr[tr.species == "cat"].drop_duplicates("breed").head(2),
                    tr[tr.species == "dog"].drop_duplicates("breed").head(2)])
    fig_keypoints(ex, args.data_dir, C, os.path.join(args.results_dir, "fig_keypoints.png"))


if __name__ == "__main__":
    main()
