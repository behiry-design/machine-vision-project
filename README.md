# CSE480 Machine Vision — Oxford-IIIT Pet

Ain Shams University, Faculty of Engineering, Mechatronics Engineering Department · Fall 2026

Image recognition on the **Oxford-IIIT Pet** dataset (7,349 photos of 37 cat and dog breeds), built in two milestones.
This repository currently contains **Milestone 1**: feature extraction with three methods, mRMR feature selection, and
1-NN / K-NN classifiers written from scratch.

## Milestone 1 overview

**Data.** The official `trainval` list is split 80/20 into TRAIN (2,944) and VAL (736), stratified by breed with seed 42;
the official `test` list is TEST (3,669). The index files are in [data/splits/](data/splits/). Everything is fitted on
TRAIN, every setting is chosen on VAL, and TEST is evaluated once per chosen setting.

**Pipeline.**

| Step | What it does | Features |
|---|---|---|
| Preprocessing | From-scratch filters, contrast and normalisation, tested one change at a time with 1-NN on VAL. Chosen: 64×64 → Gaussian σ=1 → contrast stretching → per-image z-score | — |
| Method 1: handcrafted | Colour statistics and histograms, uniform LBP, GLCM statistics, HOG and pooled HOG, all implemented from scratch | 2,228 |
| Method 2: backbone | Frozen ImageNet-pretrained DeiT-Small (`deit_small_patch16_224.fb_in1k`); the CLS token is the feature vector | 384 |
| Method 3: bag of visual words | OpenCV SIFT descriptors, k-means vocabulary fitted on TRAIN, vocabulary size chosen on VAL (100 words) | 100 |
| ALL | The three methods concatenated, with a merged feature dictionary | 2,712 |
| mRMR | `mrmr_classif` (F-statistic relevance, mean |Pearson| redundancy, ratio) on ALL, fitted on TRAIN, k ∈ {20, 50, 100} chosen on VAL | 20–100 |
| 1-NN / K-NN | NumPy only; TRAIN standardisation; grid over K ∈ {3, 5, 9, 15} × {Euclidean, cosine} on VAL | — |

**Main results** (accuracy, chosen K-NN setting; chance level 2.7 %):

| Feature set | Features | K-NN setting | VAL | TEST |
|---|---:|---|---:|---:|
| Frozen DeiT-S backbone | 384 | K=3, cosine | 91.8 % | **89.3 %** |
| mRMR on ALL (k = 100, all picks from the backbone) | 100 | K=15, cosine | 89.7 % | 87.8 % |
| ALL (concatenation) | 2,712 | K=15, cosine | 71.1 % | 67.3 % |
| All handcrafted | 2,228 | K=15, cosine | 13.7 % | 10.1 % |
| Bag of visual words | 100 | K=15, cosine | 10.6 % | 9.2 % |

The pretrained embedding outperforms the handcrafted descriptors by about 80 points. Concatenating everything hurts,
because after standardisation the 2,328 weak columns dominate the distance; mRMR recovers the performance by selecting
backbone dimensions only. Full tables: `results/` (Tables 1.1–1.5) and the milestone report.

## Setup

Python 3.12 with `numpy pandas matplotlib pillow scipy opencv-python scikit-learn threadpoolctl torch torchvision timm
mrmr_selection pytest` (plus `jupyter` for the notebook).

The images are not in git. Put the dataset in `data/oxford-iiit-pet/` (`images/`, `annotations/`); see
[data/splits/README.md](data/splits/README.md). Our copy of the images came from the Hugging Face mirror
`timm/oxford-iiit-pet`; `src/verify_dataset.py` checks it against the official archive.

The K-NN, mRMR and cost steps only need the cached matrices in `features/` (no images, no PyTorch).

## Run everything (from the repo root, in this order)

```bash
python src/run_preprocessing.py        # Table 1.1: preprocessing study, chosen configuration
python src/extract_handcrafted.py      # Method 1: colour, LBP, GLCM, HOG, pooled HOG
python src/extract_backbone.py --force # Method 2: frozen DeiT-S (GPU if available)
python src/extract_bovw.py             # Method 3: SIFT bag of visual words, vocabulary size on VAL
python src/build_all.py                # ALL = handcrafted | backbone | bovw
python src/run_knn.py                  # Tables 1.2 and 1.3, confusion matrices
python src/run_mrmr.py                 # Table 1.4 (uses the K-NN setting chosen for ALL)
python src/make_cost_table.py          # Table 1.5
python src/sanity_shuffled_labels.py   # sanity check: shuffled TRAIN labels -> chance accuracy
python -m pytest -q tests/
```

About 12 minutes on an i7-13650HX + RTX 5070 laptop (measured). All reported timings come from one run on that machine.

`notebooks/demo_table_1_3.ipynb` reproduces Table 1.3 from the cached features in a few seconds.

## Where things are

| Folder | Contents |
|---|---|
| `data/splits/` | fixed TRAIN / VAL / TEST index files (2944 / 736 / 3669, seed 42) |
| `src/` | all code; one script per step above |
| `features/<method>/` | `X_{split}.npy`, `y_{split}.npy`, `families.json`, `feature_dictionary.json` for `handcrafted`, `backbone`, `bovw`, `all` |
| `results/` | tables (CSV) and figures: `preprocessing/` (1.1), `knn/` (1.2, 1.3), `mrmr/` (1.4), `table_1_5_cost.csv`, per-method extraction times |
| `tests/` | pytest tests for every from-scratch function |
| `notebooks/` | demonstration notebook |
| `report/` | milestone report (PDF) |
