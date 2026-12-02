"""
run_preprocessing.py  —  CSE480 Milestone 1, Table 1.1 + preprocessing figures.

Protocol (one change at a time, descriptor and classifier fixed):
  Stage 0  baseline : size 128, no filter, no contrast, no normalisation
  Stage 1  resize   : 128 vs 96 vs 64                       -> keep the best
  Stage 2  filter   : none / mean 3,5 / Gaussian s=1 / median 3,5   -> keep best
  Stage 3  contrast : none / histogram equalisation / contrast stretching
  Stage 4  normalise: none / z-score (whole image) / z-score (per channel)
Each stage changes ONE step and keeps the best setting from the stages before.
Every setting is scored by 1-NN accuracy on VAL (fit on TRAIN). TEST is never used.

Usage (from the repo root):
    python src/run_preprocessing.py
    python src/run_preprocessing.py --limit 200      # quick test on a few images

Outputs (results/preprocessing/):
    table_1_1_preprocessing.csv     all settings tried, VAL accuracy, features, time
    final_preprocessing_config.json the chosen configuration (used by everyone)
    fig_val_accuracy.png            1-NN VAL accuracy for each preprocessing change
    fig_examples_<step>.png         example images + histograms before/after
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocessing as pp
from features_io import cpu_name                     # noqa: E402
from probe import probe_features                       # noqa: E402
from knn import standardize, knn_predict               # noqa: E402

SIZES = [128, 96, 64]
FILTERS = [
    {"filter": "none"},
    {"filter": "mean", "filter_k": 3},
    {"filter": "mean", "filter_k": 5},
    {"filter": "gaussian", "sigma": 1.0},
    {"filter": "median", "filter_k": 3},
    {"filter": "median", "filter_k": 5},
]
CONTRASTS = [{"contrast": "none"}, {"contrast": "histeq"}, {"contrast": "stretch"}]
NORMALIZES = [{"normalize": "none"}, {"normalize": "zscore"}, {"normalize": "zscore_channel"}]


# --------------------------------------------------------------------------
# Data loading with a cache of resized images (resize is the first step)
# --------------------------------------------------------------------------
def load_resized(split_csv, data_dir, size, cache_dir, limit=None):
    name = os.path.splitext(os.path.basename(split_csv))[0]
    tag = f"_limit{limit}" if limit else ""
    cache = os.path.join(cache_dir, f"{name}_{size}{tag}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["y"], float(d["resize_ms"])

    df = pd.read_csv(split_csv)
    if limit:
        df = df.groupby("label", group_keys=False).head(max(1, limit // 37))
    X = np.empty((len(df), size, size, 3), dtype=np.uint8)
    t_resize = 0.0
    for i, p in enumerate(df["image_path"]):
        img = pp.load_rgb(os.path.join(data_dir, p))
        t0 = time.perf_counter()
        X[i] = pp.resize(img, size)
        t_resize += time.perf_counter() - t0
        if (i + 1) % 500 == 0:
            print(f"    loaded {i + 1}/{len(df)} {name} images at {size}x{size}")
    y = df["label"].to_numpy()
    resize_ms = 1000 * t_resize / len(df)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cache, X=X, y=y, resize_ms=resize_ms)
    return X, y, resize_ms


def extract(X, cfg):
    """Preprocess (after resize) + probe features. Returns features and timings."""
    feats = []
    t_pre = t_feat = 0.0
    for img in X:
        t0 = time.perf_counter()
        im = pp.preprocess(img, cfg, already_resized=True)
        t1 = time.perf_counter()
        feats.append(probe_features(im))
        t2 = time.perf_counter()
        t_pre += t1 - t0
        t_feat += t2 - t1
    n = len(X)
    return np.stack(feats), 1000 * t_pre / n, 1000 * t_feat / n


# --------------------------------------------------------------------------
# Evaluation of one configuration
# --------------------------------------------------------------------------
def evaluate(cfg, data, results, stage, seen):
    name = pp.config_name(cfg)
    if name in seen:                                   # already measured
        row = dict(seen[name]); row["stage"] = stage
        results.append(row)
        return row["val_acc"]

    Xtr, ytr, Xva, yva, resize_ms = data[cfg["size"]]
    Ftr, pre_tr, feat_tr = extract(Xtr, cfg)
    Fva, pre_va, feat_va = extract(Xva, cfg)
    Ftr_s, Fva_s = standardize(Ftr, Fva)
    pred = knn_predict(Ftr_s, ytr, Fva_s, k=1, metric="euclidean")
    acc = float((pred == yva).mean())

    n_all = len(Xtr) + len(Xva)
    row = {
        "stage": stage,
        "config": name,
        "size": cfg["size"], "filter": cfg["filter"],
        "filter_param": cfg["sigma"] if cfg["filter"] == "gaussian" else
                        (cfg["filter_k"] if cfg["filter"] != "none" else ""),
        "contrast": cfg["contrast"], "normalize": cfg["normalize"],
        "n_features": Ftr.shape[1],
        "val_acc": round(acc, 4),
        "resize_ms": round(resize_ms, 3),
        "preprocess_ms": round((pre_tr * len(Xtr) + pre_va * len(Xva)) / n_all, 3),
        "features_ms": round((feat_tr * len(Xtr) + feat_va * len(Xva)) / n_all, 3),
    }
    row["total_ms_per_image"] = round(row["resize_ms"] + row["preprocess_ms"] + row["features_ms"], 3)
    seen[name] = row
    results.append(row)
    print(f"  [{stage:9s}] {name:40s} VAL acc = {acc:.4f}   "
          f"features = {Ftr.shape[1]}   {row['total_ms_per_image']:.2f} ms/img")
    return acc


def run_stage(stage, base_cfg, options, data, results, seen):
    """Try each option on top of base_cfg, keep the best (ties keep the current)."""
    best_cfg = base_cfg
    best_acc = evaluate(base_cfg, data, results, stage, seen)
    for opt in options:
        cfg = pp.make_config(**{**base_cfg, **opt})
        acc = evaluate(cfg, data, results, stage, seen)
        if acc > best_acc:
            best_cfg, best_acc = cfg, acc
    print(f"  -> {stage}: keep {pp.config_name(best_cfg)}  (VAL acc {best_acc:.4f})\n")
    return best_cfg, best_acc


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_rgb_hist(ax, img, title):
    for c, col in enumerate(["r", "g", "b"]):
        ax.plot(pp.histogram(img[..., c]), color=col, lw=1)
    ax.set_xlim(0, 255); ax.set_title(title, fontsize=9); ax.tick_params(labelsize=7)


def fig_before_after(examples, cfg_after, label, path):
    """Rows = example images; columns = before, after, hist before, hist after."""
    fig, axes = plt.subplots(len(examples), 4, figsize=(13, 3.2 * len(examples)))
    axes = np.atleast_2d(axes)
    for r, img in enumerate(examples):
        out = pp.preprocess(img, cfg_after, already_resized=True)
        axes[r, 0].imshow(img); axes[r, 0].set_title("before (resized only)", fontsize=9)
        axes[r, 1].imshow(out); axes[r, 1].set_title(f"after: {label}", fontsize=9)
        for a in axes[r, :2]:
            a.axis("off")
        plot_rgb_hist(axes[r, 2], img, "histogram before")
        plot_rgb_hist(axes[r, 3], out, "histogram after")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_resize(example_paths, data_dir, path):
    fig, axes = plt.subplots(len(example_paths), 4, figsize=(13, 3.2 * len(example_paths)))
    axes = np.atleast_2d(axes)
    for r, p in enumerate(example_paths):
        orig = pp.load_rgb(os.path.join(data_dir, p))
        axes[r, 0].imshow(orig); axes[r, 0].set_title(f"original {orig.shape[1]}x{orig.shape[0]}", fontsize=9)
        for c, s in enumerate(SIZES, start=1):
            axes[r, c].imshow(pp.resize(orig, s), interpolation="nearest")
            axes[r, c].set_title(f"{s} x {s}", fontsize=9)
        for a in axes[r]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_accuracy(df, baseline_acc, path):
    colors = {"baseline": "grey", "resize": "tab:blue", "filter": "tab:orange",
              "contrast": "tab:green", "normalize": "tab:purple"}
    d = df.drop_duplicates(subset=["stage", "config"]).reset_index(drop=True)
    labels = [f"{s}: {c}" for s, c in zip(d["stage"], d["config"])]
    fig, ax = plt.subplots(figsize=(10, 0.38 * len(d) + 1.5))
    ax.barh(range(len(d)), d["val_acc"] * 100, color=[colors.get(s, "k") for s in d["stage"]])
    ax.axvline(baseline_acc * 100, color="k", ls="--", lw=1, label="baseline")
    ax.set_yticks(range(len(d))); ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("1-NN VAL accuracy (%)")
    ax.set_title("Effect of each preprocessing change (probe descriptor, 1-NN)")
    for i, v in enumerate(d["val_acc"] * 100):
        ax.text(v + 0.1, i, f"{v:.1f}", va="center", fontsize=7)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/oxford-iiit-pet")
    ap.add_argument("--splits_dir", default="data/splits")
    ap.add_argument("--out_dir", default="results/preprocessing")
    ap.add_argument("--cache_dir", default="cache/preprocessing")
    ap.add_argument("--limit", type=int, default=None,
                    help="use only ~limit images per split (quick test)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(42)

    print("Loading and resizing TRAIN and VAL (cached after the first run)...")
    data = {}
    for s in SIZES:
        Xtr, ytr, r1 = load_resized(os.path.join(args.splits_dir, "train.csv"),
                                    args.data_dir, s, args.cache_dir, args.limit)
        Xva, yva, r2 = load_resized(os.path.join(args.splits_dir, "val.csv"),
                                    args.data_dir, s, args.cache_dir, args.limit)
        data[s] = (Xtr, ytr, Xva, yva, (r1 * len(Xtr) + r2 * len(Xva)) / (len(Xtr) + len(Xva)))
    print(f"TRAIN = {len(data[128][0])} images, VAL = {len(data[128][2])} images\n")

    results, seen = [], {}
    cfg = pp.make_config()
    base_acc = evaluate(cfg, data, results, "baseline", seen)
    print()
    cfg, _ = run_stage("resize", cfg, [{"size": s} for s in SIZES], data, results, seen)
    cfg, _ = run_stage("filter", cfg, FILTERS, data, results, seen)
    cfg, _ = run_stage("contrast", cfg, CONTRASTS, data, results, seen)
    cfg, final_acc = run_stage("normalize", cfg, NORMALIZES, data, results, seen)

    # ---- table 1.1
    df = pd.DataFrame(results)
    df["chosen_in_stage"] = False
    for stage in df["stage"].unique():
        sub = df[df["stage"] == stage]
        df.loc[sub["val_acc"].idxmax(), "chosen_in_stage"] = True
    df = df.drop_duplicates(subset=["stage", "config"])
    df.to_csv(os.path.join(args.out_dir, "table_1_1_preprocessing.csv"), index=False)

    # ---- final config
    final = {
        "config": cfg,
        "name": pp.config_name(cfg),
        "pipeline_order": "resize -> filter -> contrast -> normalise",
        "val_acc_1nn_probe": final_acc,
        "baseline_val_acc_1nn_probe": base_acc,
        "selection": "one step changed at a time; best 1-NN VAL accuracy kept (ties keep simpler)",
        "descriptor": "probe: RGB hist 8x3 + hue hist 16 + gradient-orientation hist (16px cells, 9 bins)",
        "classifier": "1-NN, Euclidean, features standardised with TRAIN statistics",
        "n_train": int(len(data[128][0])), "n_val": int(len(data[128][2])),
        "hardware": f"{cpu_name()} | {platform.system()} {platform.release()} | Python {platform.python_version()}",
    }
    with open(os.path.join(args.out_dir, "final_preprocessing_config.json"), "w") as f:
        json.dump(final, f, indent=2)

    # ---- figures
    print("Making figures...")
    fig_accuracy(df, base_acc, os.path.join(args.out_dir, "fig_val_accuracy.png"))

    tr = pd.read_csv(os.path.join(args.splits_dir, "train.csv"))
    ex_rows = [tr[tr["species"] == "cat"].iloc[0], tr[tr["species"] == "dog"].iloc[0]]
    ex_imgs = [pp.resize(pp.load_rgb(os.path.join(args.data_dir, r["image_path"])), 128) for r in ex_rows]
    fig_resize([r["image_path"] for r in ex_rows], args.data_dir,
               os.path.join(args.out_dir, "fig_examples_resize.png"))
    steps = {
        "mean3": {"filter": "mean", "filter_k": 3},
        "mean5": {"filter": "mean", "filter_k": 5},
        "gaussian_s1": {"filter": "gaussian", "sigma": 1.0},
        "median3": {"filter": "median", "filter_k": 3},
        "median5": {"filter": "median", "filter_k": 5},
        "histeq": {"contrast": "histeq"},
        "stretch": {"contrast": "stretch"},
        "zscore": {"normalize": "zscore"},
        "zscore_channel": {"normalize": "zscore_channel"},
        "final": {k: v for k, v in cfg.items() if k != "size"},
    }
    for label, change in steps.items():
        fig_before_after(ex_imgs, pp.make_config(**change), label,
                         os.path.join(args.out_dir, f"fig_examples_{label}.png"))

    print("\n=== Final preprocessing configuration ===")
    print(f"  {pp.config_name(cfg)}")
    print(f"  1-NN VAL accuracy: baseline {base_acc:.4f} -> final {final_acc:.4f}")
    print(f"  Saved table, config and figures to {args.out_dir}/")


if __name__ == "__main__":
    main()
