"""
extract_bovw.py  —  CSE480 Milestone 1, Method 3 (Bag of Visual Words on SIFT)

1. SIFT descriptors for every TRAIN, VAL and TEST image (224 x 224 greyscale), in the
   row order of data/splits/*.csv. Cached once in cache/bovw/ (uint8, lossless), together
   with the image names, which are checked against the CSV on every load.
2. For each vocabulary size k in {100, 200, 500}:
      fit k-means on <= 200 random descriptors per TRAIN image (seed 42, single-threaded
      so the vocabulary is bit-reproducible), build TRAIN and VAL histograms, and score
      1-NN on VAL (Euclidean, features standardised with TRAIN statistics, as everywhere
      in Milestone 1). This criterion is fixed in advance.
   The k with the best VAL accuracy is kept (ties keep the smaller k). TEST is not used.
   Other distances are also scored on VAL as a sensitivity check; they do not affect the choice.
3. TEST histograms are built only with the chosen vocabulary.
4. Saves  features/bovw/X_{train,val,test}.npy, y_{...}.npy, ids_{...}.npy, vocabulary.npy,
          families.json, feature_dictionary.json (same schema as Method 1)
          results/bovw/vocab_selection.csv   (VAL accuracy per k, k-means convergence, fit time,
                                              sensitivity check with other distances)
          results/bovw/extraction_time.csv   (ms per image, memory, hardware, threads)
          results/bovw/keypoint_stats.csv    (keypoints per image, images with none)
          results/bovw/fig_keypoints.png     (keypoints + word histogram, 4 breeds)
          results/bovw/fig_vocab_selection.png

Usage (repo root):
    python src/extract_bovw.py
    python src/extract_bovw.py --reuse_vocab    # rebuild the matrices from the saved vocabulary
    python src/extract_bovw.py --limit 200      # quick test on a few images (writes to cache/)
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
import bovw as bw                                      # noqa: E402
from preprocessing import load_rgb                     # noqa: E402
from probe import standardize, one_nn_predict          # noqa: E402

SPLITS = ("train", "val", "test")
SEED = 42
N_CLASSES = 37


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def split_df(splits_dir, s, limit):
    df = pd.read_csv(os.path.join(splits_dir, f"{s}.csv"))
    if limit:
        df = df.groupby("label", group_keys=False).head(max(1, limit // N_CLASSES))
    return df


def load_descriptors(df, data_dir, cache_path):
    """List of (n_i, 128) uint8 arrays, one per image, plus ms/image for decode, resize, SIFT.
    Cached in one .npz: all descriptors stacked, the count per image and the image names.
    A cache whose names do not match the CSV (or that has no names) is rebuilt."""
    names = df["image"].to_numpy().astype(str)
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        if "images" in d and np.array_equal(d["images"], names):
            descs = np.split(d["desc"], np.cumsum(d["counts"])[:-1])
            return descs, float(d["decode_ms"]), float(d["resize_ms"]), float(d["sift_ms"])
        print(f"    cache {cache_path} does not match the CSV -> rebuilding")
    descs, t_dec, t_resize, t_sift = [], 0.0, 0.0, 0.0
    for k, p in enumerate(df["image_path"]):
        t0 = time.perf_counter()
        img = load_rgb(os.path.join(data_dir, p))
        t1 = time.perf_counter()
        gray = bw.to_gray224(img)
        t2 = time.perf_counter()
        _, d = bw.sift_descriptors(gray)
        t3 = time.perf_counter()
        t_dec += t1 - t0
        t_resize += t2 - t1
        t_sift += t3 - t2
        descs.append(d)
        if (k + 1) % 1000 == 0:
            print(f"    {k + 1}/{len(df)}")
    n = len(df)
    ms = (1000 * t_dec / n, 1000 * t_resize / n, 1000 * t_sift / n)
    np.savez(cache_path, desc=np.concatenate(descs), counts=np.array([len(d) for d in descs]),
             images=names, decode_ms=ms[0], resize_ms=ms[1], sift_ms=ms[2])
    return (descs,) + ms


def timed_histograms(descs, centroids):
    """bw.histograms + assignment time per image in ms (batched over the whole split)."""
    t0 = time.perf_counter()
    H = bw.histograms(descs, centroids)
    return H, 1000 * (time.perf_counter() - t0) / len(descs)


def one_nn_acc(Xtr, ytr, Xva, yva, metric):
    """VAL accuracy of 1-NN. 'protocol' is the criterion used to choose k; the others are
    only a sensitivity check (raw histograms, no standardisation)."""
    if metric == "protocol":                       # Euclidean on TRAIN-standardised features
        a, b = standardize(Xtr, Xva)
    elif metric == "euclidean_raw":
        a, b = Xtr, Xva
    elif metric == "hellinger_raw":                # Euclidean on square-rooted histograms
        a, b = np.sqrt(Xtr), np.sqrt(Xva)
    elif metric == "cosine_raw":
        a = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-12)
        b = Xva / (np.linalg.norm(Xva, axis=1, keepdims=True) + 1e-12)
        return float((ytr[np.argmax(b @ a.T, axis=1)] == yva).mean())
    else:
        raise ValueError(metric)
    return float((one_nn_predict(a, ytr, b) == yva).mean())


def fig_vocab_selection(sdf, n_val, path):
    acc = sdf["val_acc_1nn"].to_numpy()
    se = np.sqrt(acc * (1 - acc) / n_val)                    # binomial standard error
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.errorbar(sdf["vocab_size"], acc * 100, yerr=se * 100, marker="o", capsize=4,
                label="1-NN VAL accuracy (± 1 SE)")
    ax.axhline(100 / N_CLASSES, color="grey", ls="--", lw=1, label=f"chance ({100 / N_CLASSES:.1f}%)")
    ax.set_xticks(list(sdf["vocab_size"])); ax.set_ylim(0, max(acc * 100 + se * 100) * 1.3)
    ax.set_xlabel("vocabulary size k"); ax.set_ylabel("1-NN VAL accuracy (%)")
    ax.set_title("BoVW: choice of vocabulary size (VAL)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_keypoints(rows, data_dir, centroids, path):
    fig, ax = plt.subplots(len(rows), 3, figsize=(13, 3.4 * len(rows)))
    for r, (_, row) in enumerate(rows.iterrows()):
        img = load_rgb(os.path.join(data_dir, row["image_path"]))
        gray = bw.to_gray224(img)
        kps, d = bw.sift_descriptors(gray)
        vis = cv2.drawKeypoints(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), kps, None,
                                color=(255, 0, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        breed = row["breed"].replace("_", " ").title()
        ax[r, 0].imshow(cv2.resize(img, (bw.INPUT_SIZE, bw.INPUT_SIZE), interpolation=cv2.INTER_CUBIC))
        ax[r, 0].set_title(f"{breed} ({row['image']})", fontsize=9); ax[r, 0].axis("off")
        ax[r, 1].imshow(vis); ax[r, 1].axis("off")
        ax[r, 1].set_title(f"SIFT keypoints: {len(kps)} (circle = scale, line = orientation)", fontsize=9)
        ax[r, 2].bar(range(len(centroids)), bw.bovw_histogram(d, centroids), width=1.0, color="tab:blue")
        ax[r, 2].set_title(f"BoVW histogram ({len(centroids)} words, L1-normalised)", fontsize=9)
        ax[r, 2].set_xlabel("visual word", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def check_alignment(labels, ids, method_dirs, limit):
    """Labels must equal every other method's labels (and image IDs, where saved)."""
    if limit:
        return
    for s in SPLITS:
        for d in method_dirs:
            y_path, id_path = os.path.join(d, f"y_{s}.npy"), os.path.join(d, f"ids_{s}.npy")
            if not os.path.exists(y_path):
                print(f"  WARNING: {y_path} not found, cannot check alignment with {d}")
                continue
            assert np.array_equal(np.load(y_path), labels[s]), f"{s}: labels differ from {d}"
            if os.path.exists(id_path):
                assert np.array_equal(np.load(id_path, allow_pickle=True).astype(str), ids[s]), \
                    f"{s}: image IDs differ from {d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/oxford-iiit-pet")
    ap.add_argument("--splits_dir", default="data/splits")
    ap.add_argument("--features_dir", default="features/bovw")
    ap.add_argument("--results_dir", default="results/bovw")
    ap.add_argument("--cache_dir", default="cache/bovw")
    ap.add_argument("--other_methods", nargs="*", default=["features/handcrafted", "features/backbone"],
                    help="feature folders whose labels / IDs must line up with ours")
    ap.add_argument("--reuse_vocab", action="store_true",
                    help="skip k-means and k selection; rebuild matrices from features/bovw/vocabulary.npy")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.limit:      # quick tests go to cache/ (git-ignored), never to features/ or results/
        base = f"cache/bovw_limit{args.limit}"
        args.features_dir, args.results_dir, args.cache_dir = f"{base}/features", f"{base}/results", base
    for d in (args.features_dir, args.results_dir, args.cache_dir):
        os.makedirs(d, exist_ok=True)

    # ---- 1. SIFT descriptors (cached)
    dfs, descs, labels, ids, t_dec, t_resize, t_sift = {}, {}, {}, {}, {}, {}, {}
    for s in SPLITS:
        print(f"SIFT on {s.upper()} ...")
        dfs[s] = split_df(args.splits_dir, s, args.limit)
        descs[s], t_dec[s], t_resize[s], t_sift[s] = load_descriptors(
            dfs[s], args.data_dir, os.path.join(args.cache_dir, f"{s}_sift.npz"))
        labels[s] = dfs[s]["label"].to_numpy()
        ids[s] = dfs[s]["image"].to_numpy().astype(str)
    check_alignment(labels, ids, args.other_methods, args.limit)

    kp_rows = []
    for s in SPLITS:
        c = np.array([len(d) for d in descs[s]])
        kp_rows.append({"split": s, "n_images": len(c), "total_descriptors": int(c.sum()),
                        "mean_per_image": round(c.mean(), 1), "median_per_image": int(np.median(c)),
                        "min_per_image": int(c.min()), "max_per_image": int(c.max()),
                        "images_with_no_keypoints": int((c == 0).sum()),
                        "images_with_fewer_than_10": int((c < 10).sum())})
    kp = pd.DataFrame(kp_rows)
    kp.to_csv(os.path.join(args.results_dir, "keypoint_stats.csv"), index=False)
    print("\n" + kp.to_string(index=False))

    rng = np.random.default_rng(SEED)
    sample = bw.sample_for_vocab(descs["train"], rng)        # TRAIN only, <= 200 per image
    print(f"\nVocabulary sample: {len(sample):,} TRAIN descriptors "
          f"(<= {bw.MAX_PER_IMAGE} from each of {len(descs['train'])} images)")

    sel_path = os.path.join(args.results_dir, "vocab_selection.csv")
    if args.reuse_vocab:
        # ---- 2'. reuse the committed vocabulary: no k-means, no selection
        C = np.load(os.path.join(args.features_dir, "vocabulary.npy"))
        best_k = len(C)
        sdf = pd.read_csv(sel_path)
        X = {"train": bw.histograms(descs["train"], C), "val": bw.histograms(descs["val"], C)}
        print(f"Reusing saved vocabulary (k = {best_k}); selection table left as it is.")
    else:
        # ---- 2. choose the vocabulary size on VAL
        sel, vocabs, train_H, val_H = [], {}, {}, {}
        n_tr, n_va = len(descs["train"]), len(descs["val"])
        for k in bw.VOCAB_SIZES:
            t0 = time.perf_counter()
            vocabs[k], info = bw.fit_vocabulary(sample, k, SEED, return_info=True)
            fit_s = time.perf_counter() - t0
            train_H[k], ms_tr = timed_histograms(descs["train"], vocabs[k])
            val_H[k], ms_va = timed_histograms(descs["val"], vocabs[k])
            acc = {m: one_nn_acc(train_H[k], labels["train"], val_H[k], labels["val"], m)
                   for m in ("protocol", "euclidean_raw", "cosine_raw", "hellinger_raw")}
            sel.append({
                "vocab_size": k, "val_acc_1nn": round(acc["protocol"], 4),
                "val_correct": int(round(acc["protocol"] * n_va)), "n_val": n_va,
                "val_acc_se": round(float(np.sqrt(acc["protocol"] * (1 - acc["protocol"]) / n_va)), 4),
                "kmeans_fit_s_1thread": round(fit_s, 2), "kmeans_n_iter": info["n_iter"],
                "kmeans_converged": info["converged"], "kmeans_inertia": round(info["inertia"], 1),
                "assign_ms_per_image_batched": round((ms_tr * n_tr + ms_va * n_va) / (n_tr + n_va), 3),
                "n_vocab_descriptors": len(sample),
                "train_hist_zero_fraction": round(float((train_H[k] == 0).mean()), 3),
                "diag_val_acc_euclidean_raw": round(acc["euclidean_raw"], 4),
                "diag_val_acc_cosine_raw": round(acc["cosine_raw"], 4),
                "diag_val_acc_hellinger_raw": round(acc["hellinger_raw"], 4),
            })
            print(f"  k = {k:3d}: VAL 1-NN acc = {acc['protocol']:.4f}   k-means {fit_s:.1f} s, "
                  f"{info['n_iter']} iterations (converged: {info['converged']})")
        sdf = pd.DataFrame(sel)
        best_k = int(sdf.loc[sdf["val_acc_1nn"].idxmax(), "vocab_size"])   # first max = smaller k
        sdf["chosen"] = sdf["vocab_size"] == best_k
        sdf.to_csv(sel_path, index=False)
        print(f"  -> chosen vocabulary size: {best_k} (VAL only; TEST not used)")
        print("     columns diag_* are a sensitivity check only and were not used for the choice")
        C = vocabs[best_k]
        X = {"train": train_H[best_k], "val": val_H[best_k]}

    # ---- 3. TEST is built only now, with the chosen vocabulary
    X["test"], ms_te = timed_histograms(descs["test"], C)
    for s in SPLITS:
        assert np.isfinite(X[s]).all()
        dups = len(X[s]) - len(np.unique(X[s], axis=0))
        if dups:
            print(f"  WARNING: {dups} duplicate rows in {s}")
        np.save(os.path.join(args.features_dir, f"X_{s}.npy"), X[s])
        np.save(os.path.join(args.features_dir, f"y_{s}.npy"), labels[s])
        np.save(os.path.join(args.features_dir, f"ids_{s}.npy"), ids[s])
        print(f"  saved X_{s}.npy  {X[s].shape}")
    np.save(os.path.join(args.features_dir, "vocabulary.npy"), C)
    families = {"bovw": [0, best_k]}
    with open(os.path.join(args.features_dir, "families.json"), "w") as f:
        json.dump(families, f, indent=2)

    entries = [{"index": i, "name": n, "method": "bovw", "family": "bovw",
                "computation": bw.describe(i, best_k), "preprocessing": "rgb|resize224_bicubic|gray",
                "resolution": f"{bw.INPUT_SIZE}x{bw.INPUT_SIZE}"}
               for i, n in enumerate(bw.feature_names(best_k))]
    with open(os.path.join(args.features_dir, "feature_dictionary.json"), "w") as f:
        json.dump({"method": "bovw", "n_features": best_k,
                   "preprocessing": {"size": bw.INPUT_SIZE, "interpolation": "bicubic",
                                     "aspect_ratio_kept": False, "color": "greyscale (cv2 RGB2GRAY)",
                                     "source_images": "original (not the Method 1 64x64 preprocessing)"},
                   "sift": "cv2.SIFT_create() defaults, opencv " + cv2.__version__,
                   "vocabulary": {"k": best_k, "chosen_on": "1-NN VAL accuracy (Euclidean, TRAIN-standardised) "
                                                            "from {100, 200, 500}",
                                  "kmeans": f"scikit-learn KMeans, k-means++, n_init={bw.KMEANS_N_INIT}, "
                                            f"max_iter={bw.KMEANS_MAX_ITER}, seed {SEED}, single thread",
                                  "fit_on": f"{len(sample)} TRAIN descriptors, <= {bw.MAX_PER_IMAGE} per image"},
                   "families": families, "features": entries}, f, indent=1)
    print(f"  saved feature_dictionary.json ({best_k} features)")

    # ---- timing / memory
    n_all = sum(len(descs[s]) for s in SPLITS)
    w = {s: len(descs[s]) / n_all for s in SPLITS}
    dec_ms = sum(t_dec[s] * w[s] for s in SPLITS)
    resize_ms = sum(t_resize[s] * w[s] for s in SPLITS)
    sift_ms = sum(t_sift[s] * w[s] for s in SPLITS)
    chosen = sdf[sdf["vocab_size"] == best_k].iloc[0]
    assign_ms = float(chosen["assign_ms_per_image_batched"])
    import sklearn
    from threadpoolctl import threadpool_info
    blas_threads = max((p.get("num_threads", 1) for p in threadpool_info()), default=1)
    hardware = (f"CPU {cpu_name()} ({os.cpu_count()} logical cores; OpenCV threads {cv2.getNumThreads()}, "
                f"BLAS/OpenMP threads {blas_threads}, k-means 1 thread) | {platform.system()} | Python "
                f"{platform.python_version()} | opencv {cv2.__version__} | sklearn {sklearn.__version__}")
    cache_mb = sum(os.path.getsize(os.path.join(args.cache_dir, f"{s}_sift.npz")) for s in SPLITS) / 2 ** 20
    tdf = pd.DataFrame([
        {"step": "decode (JPEG read, not counted in TOTAL)", "ms_per_image": dec_ms},
        {"step": "resize 224 + greyscale", "ms_per_image": resize_ms},
        {"step": "SIFT detect + describe", "ms_per_image": sift_ms},
        {"step": f"assign to {best_k} words + histogram (batched per split)", "ms_per_image": assign_ms},
        {"step": "TOTAL per image = resize + SIFT + assign", "ms_per_image": resize_ms + sift_ms + assign_ms},
        {"step": f"k-means fit, k={best_k} (one-off, seconds, 1 thread)", "ms_per_image": None,
         "one_off_s": float(chosen["kmeans_fit_s_1thread"])},
    ])
    tdf["ms_per_image"] = tdf["ms_per_image"].round(3)
    tdf["n_features"] = best_k
    tdf["memory_MB_all_splits"] = round(best_k * 4 * n_all / 2 ** 20, 2)
    tdf["memory_MB_train"] = round(best_k * 4 * len(descs["train"]) / 2 ** 20, 2)
    tdf["vocabulary_KB"] = round(C.nbytes / 2 ** 10, 1)
    tdf["sift_cache_MB_on_disk"] = round(cache_mb, 1)
    tdf["device"] = "cpu"
    tdf["hardware"] = hardware
    tdf.to_csv(os.path.join(args.results_dir, "extraction_time.csv"), index=False)
    print("\n" + tdf.drop(columns="hardware").to_string(index=False))

    acc = one_nn_acc(X["train"], labels["train"], X["val"], labels["val"], "protocol")
    pd.DataFrame([{"feature_set": "bovw", "n_features": best_k, "val_acc_1nn": round(acc, 4)}]).to_csv(
        os.path.join(args.results_dir, "quick_1nn_val.csv"), index=False)
    print(f"\nQuick 1-NN VAL check (sanity only): bovw {best_k} words, VAL acc = {acc:.4f}")

    # ---- figures
    fig_vocab_selection(sdf, len(descs["val"]), os.path.join(args.results_dir, "fig_vocab_selection.png"))
    tr = dfs["train"]
    ex = pd.concat([tr[tr.species == "cat"].drop_duplicates("breed").head(2),
                    tr[tr.species == "dog"].drop_duplicates("breed").head(2)])
    fig_keypoints(ex, args.data_dir, C, os.path.join(args.results_dir, "fig_keypoints.png"))
    print(f"\nDone. Features in {args.features_dir}/, tables and figures in {args.results_dir}/")


if __name__ == "__main__":
    main()
