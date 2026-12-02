"""
extract_handcrafted.py  —  CSE480 Milestone 1, Method 1 (handcrafted descriptors)

1. Reads the chosen preprocessing (results/preprocessing/final_preprocessing_config.json)
2. Extracts colour, LBP, GLCM, HOG and pooled-HOG features for TRAIN, VAL and TEST
3. Saves  features/handcrafted/X_{train,val,test}.npy, y_{...}.npy,
          families.json (column range of each family) and feature_dictionary.json
4. Saves  results/handcrafted/extraction_time.csv  (ms per image per family, memory)
          results/handcrafted/quick_1nn_val.csv    (sanity check only, NOT Table 1.2)
5. Saves the required figures in results/handcrafted/

Usage (repo root):
    python src/extract_handcrafted.py
    python src/extract_handcrafted.py --limit 200    # quick test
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
from features_io import cpu_name                         # noqa: E402
import handcrafted as hc                           # noqa: E402
from run_preprocessing import load_resized         # noqa: E402
from probe import standardize, one_nn_predict      # noqa: E402

SPLITS = ("train", "val", "test")


def extract_split(X, cfg):
    """Returns {family: (n, d) array} and {family: total seconds}."""
    out = {f: [] for f in hc.FAMILIES}
    t = {f: 0.0 for f in hc.FAMILIES}
    t["preprocess"] = 0.0
    for k, img in enumerate(X):
        t0 = time.perf_counter()
        im = pp.preprocess(img, cfg, already_resized=True)
        t["preprocess"] += time.perf_counter() - t0
        for f, fn in hc.FAMILIES.items():
            t0 = time.perf_counter()
            out[f].append(fn(im))
            t[f] += time.perf_counter() - t0
        if (k + 1) % 1000 == 0:
            print(f"    {k + 1}/{len(X)}")
    return {f: np.stack(v) for f, v in out.items()}, t


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def pick_examples(df, n=4):
    """n images of different breeds: half cats, half dogs (first of each breed)."""
    cats = df[df.species == "cat"].drop_duplicates("breed").head(n // 2)
    dogs = df[df.species == "dog"].drop_duplicates("breed").head(n - n // 2)
    return pd.concat([cats, dogs])


def fig_color(imgs, titles, path):
    fig, ax = plt.subplots(len(imgs), 3, figsize=(13, 2.8 * len(imgs)))
    w = 256 // hc.COLOR_HIST_BINS
    for r, (im, t) in enumerate(zip(imgs, titles)):
        f = hc.color_features(im)
        ax[r, 0].imshow(im); ax[r, 0].set_title(t, fontsize=9); ax[r, 0].axis("off")
        for c, col in enumerate("rgb"):
            h = f[24 + c * hc.COLOR_HIST_BINS: 24 + (c + 1) * hc.COLOR_HIST_BINS]
            ax[r, 1].plot(np.arange(hc.COLOR_HIST_BINS) * w + w / 2, h, color=col, marker=".")
        ax[r, 1].set_title("RGB histograms (16 bins)", fontsize=9)
        hue = f[-hc.HUE_BINS:]
        cols = plt.cm.hsv((np.arange(hc.HUE_BINS) + 0.5) / hc.HUE_BINS)
        ax[r, 2].bar(np.arange(hc.HUE_BINS) * 20 + 10, hue, width=18, color=cols)
        ax[r, 2].set_title("Hue histogram (18 bins)", fontsize=9); ax[r, 2].set_xlabel("hue (deg)", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_lbp(imgs, titles, path):
    fig, ax = plt.subplots(len(imgs), 3, figsize=(12, 2.8 * len(imgs)))
    for r, (im, t) in enumerate(zip(imgs, titles)):
        lab = hc.lbp_image(hc.to_gray(im))
        ax[r, 0].imshow(im); ax[r, 0].set_title(t, fontsize=9); ax[r, 0].axis("off")
        ax[r, 1].imshow(lab, cmap="nipy_spectral", vmin=0, vmax=hc.LBP_BINS - 1)
        ax[r, 1].set_title("LBP label image (P=8, R=1, uniform)", fontsize=9); ax[r, 1].axis("off")
        ax[r, 2].bar(range(hc.LBP_BINS), hc.lbp_features(im)[:hc.LBP_BINS], color="tab:blue")
        ax[r, 2].set_xticks(range(hc.LBP_BINS))
        ax[r, 2].set_title("full-image LBP histogram (9 = non-uniform)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_glcm(imgs, titles, path):
    fig, ax = plt.subplots(1, len(hc.GLCM_PROPS) + 1, figsize=(18, 3.6))
    q0 = hc.quantize(hc.to_gray(imgs[0]))
    ax[0].imshow(hc.glcm(q0, 1, 0), cmap="viridis")
    ax[0].set_title(f"GLCM d=1, 0 deg\n{titles[0]}", fontsize=8)
    ax[0].set_xlabel("level j"); ax[0].set_ylabel("level i")
    for k, prop in enumerate(hc.GLCM_PROPS, start=1):
        for t, im in zip(titles, imgs):
            q = hc.quantize(hc.to_gray(im))
            vals = [np.mean([hc.glcm_props(hc.glcm(q, d, a))[prop] for a in hc.GLCM_ANGLES])
                    for d in hc.GLCM_DISTANCES]
            ax[k].plot(hc.GLCM_DISTANCES, vals, marker="o", label=t)
        ax[k].set_title(f"{prop} (mean over angles)", fontsize=9); ax[k].set_xlabel("distance (px)")
    ax[-1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def draw_hog(ax, im):
    """HOG glyphs: in each cell, one line per bin along the EDGE direction
    (perpendicular to the gradient), length proportional to the bin value."""
    ch = hc.cell_histograms(hc.to_gray(im))
    ch = ch / (ch.max() + 1e-8)
    c = hc.HOG_CELL
    ax.imshow(im, alpha=0.35)
    for y in range(ch.shape[0]):
        for x in range(ch.shape[1]):
            cy, cx = y * c + c / 2, x * c + c / 2
            for o in range(hc.HOG_BINS):
                theta = np.deg2rad(10 + 20 * o + 90)             # edge direction
                L = ch[y, x, o] * c / 2
                ax.plot([cx - L * np.cos(theta), cx + L * np.cos(theta)],
                        [cy + L * np.sin(theta), cy - L * np.sin(theta)], color="red", lw=1)
    ax.set_xlim(0, im.shape[1]); ax.set_ylim(im.shape[0], 0); ax.axis("off")


def fig_hog_lbp(imgs, titles, path):
    fig, ax = plt.subplots(len(imgs), 3, figsize=(10, 3.3 * len(imgs)))
    for r, (im, t) in enumerate(zip(imgs, titles)):
        ax[r, 0].imshow(im); ax[r, 0].set_title(t, fontsize=9); ax[r, 0].axis("off")
        draw_hog(ax[r, 1], im); ax[r, 1].set_title("HOG (8x8 cells, 9 bins)", fontsize=9)
        ax[r, 2].imshow(hc.lbp_image(hc.to_gray(im)), cmap="nipy_spectral")
        ax[r, 2].set_title("LBP labels", fontsize=9); ax[r, 2].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/oxford-iiit-pet")
    ap.add_argument("--splits_dir", default="data/splits")
    ap.add_argument("--preproc", default="results/preprocessing/final_preprocessing_config.json")
    ap.add_argument("--features_dir", default="features/handcrafted")
    ap.add_argument("--results_dir", default="results/handcrafted")
    ap.add_argument("--cache_dir", default="cache/preprocessing")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(args.features_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    with open(args.preproc) as f:
        pre = json.load(f)
    cfg, size = pre["config"], pre["config"]["size"]
    print(f"Preprocessing: {pre['name']}   (resolution {size}x{size})\n")

    feats, labels, times, counts = {}, {}, {}, {}
    for s in SPLITS:
        print(f"Extracting {s.upper()} ...")
        X, y, resize_ms = load_resized(os.path.join(args.splits_dir, f"{s}.csv"),
                                       args.data_dir, size, args.cache_dir, args.limit)
        feats[s], t = extract_split(X, cfg)
        t["resize"] = resize_ms * len(X) / 1000
        labels[s], times[s], counts[s] = y, t, len(X)

    # ---- save matrices
    fams = list(hc.FAMILIES)
    families, start = {}, 0
    for f in fams:
        d = feats["train"][f].shape[1]
        families[f] = [start, start + d]
        start += d
    for s in SPLITS:
        Xs = np.concatenate([feats[s][f] for f in fams], axis=1).astype(np.float32)
        np.save(os.path.join(args.features_dir, f"X_{s}.npy"), Xs)
        np.save(os.path.join(args.features_dir, f"y_{s}.npy"), labels[s])
        print(f"  saved X_{s}.npy  {Xs.shape}")
    with open(os.path.join(args.features_dir, "families.json"), "w") as f:
        json.dump(families, f, indent=2)

    # ---- feature dictionary
    entries, idx = [], 0
    for fam in fams:
        for name in hc.family_names(fam, size):
            entries.append({
                "index": idx, "name": name, "method": "handcrafted", "family": fam,
                "computation": hc.describe(name),
                "preprocessing": pre["name"], "resolution": f"{size}x{size}",
            })
            idx += 1
    assert idx == start, "names and columns do not line up"
    with open(os.path.join(args.features_dir, "feature_dictionary.json"), "w") as f:
        json.dump({"method": "handcrafted", "n_features": idx,
                   "preprocessing": pre["config"], "families": families,
                   "features": entries}, f, indent=1)
    print(f"  saved feature_dictionary.json ({idx} features)")

    # ---- timing / memory
    n_all = sum(counts.values())
    rows = []
    for f in ["resize", "preprocess"] + fams:
        ms = 1000 * sum(times[s][f] for s in SPLITS) / n_all
        nf = families[f][1] - families[f][0] if f in families else ""
        mem = round(nf * 4 * n_all / 2 ** 20, 2) if f in families else ""
        rows.append({"step": f, "n_features": nf, "ms_per_image": round(ms, 3), "memory_MB_all_splits": mem})
    total_feat_ms = sum(r["ms_per_image"] for r in rows)
    rows.append({"step": "TOTAL (all handcrafted)", "n_features": start,
                 "ms_per_image": round(total_feat_ms, 3),
                 "memory_MB_all_splits": round(start * 4 * n_all / 2 ** 20, 2)})
    tdf = pd.DataFrame(rows)
    tdf["hardware"] = f"{cpu_name()} | {platform.system()} | Python {platform.python_version()}"
    tdf.to_csv(os.path.join(args.results_dir, "extraction_time.csv"), index=False)
    print("\n" + tdf.drop(columns="hardware").to_string(index=False))

    # ---- quick sanity check: 1-NN on VAL per family (NOT the final Table 1.2)
    print("\nQuick 1-NN VAL check (sanity only; Table 1.2 comes from the K-NN code):")
    q = []
    sets = {f: [f] for f in fams}
    sets["all_handcrafted"] = fams
    for name, fs in sets.items():
        cols = np.concatenate([np.arange(*families[f]) for f in fs])
        Xtr = np.concatenate([feats["train"][f] for f in fs], 1)
        Xva = np.concatenate([feats["val"][f] for f in fs], 1)
        a, b = standardize(Xtr, Xva)
        acc = float((one_nn_predict(a, labels["train"], b) == labels["val"]).mean())
        q.append({"feature_set": name, "n_features": len(cols), "val_acc_1nn": round(acc, 4)})
        print(f"  {name:16s} {len(cols):5d} features   VAL 1-NN acc = {acc:.4f}")
    pd.DataFrame(q).to_csv(os.path.join(args.results_dir, "quick_1nn_val.csv"), index=False)

    # ---- figures
    print("\nMaking figures...")
    tr = pd.read_csv(os.path.join(args.splits_dir, "train.csv"))
    ex = pick_examples(tr, 4)
    imgs = [pp.preprocess(pp.load_rgb(os.path.join(args.data_dir, p)), cfg) for p in ex.image_path]
    titles = list(ex.breed)
    fig_color(imgs, titles, os.path.join(args.results_dir, "fig_color_histograms.png"))
    fig_lbp(imgs, titles, os.path.join(args.results_dir, "fig_lbp_histograms.png"))
    fig_glcm(imgs, titles, os.path.join(args.results_dir, "fig_glcm_stats.png"))
    fig_hog_lbp(imgs, titles, os.path.join(args.results_dir, "fig_hog_lbp_visualisation.png"))
    print(f"Done. Features in {args.features_dir}/, tables and figures in {args.results_dir}/")


if __name__ == "__main__":
    main()
