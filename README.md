# CSE480 Machine Vision — Oxford-IIIT Pet

Milestone 1: features from three methods (handcrafted, frozen ViT backbone, bag of visual words),
mRMR feature selection, and our own 1-NN / K-NN classifiers.

## Setup

Python 3.12 with: `numpy pandas matplotlib pillow scipy opencv-python scikit-learn threadpoolctl
torch torchvision timm mrmr_selection pytest` (+ `jupyter` for the notebook).

Images are not in git. Put the dataset in `data/oxford-iiit-pet/` (`images/`, `annotations/`);
see [data/splits/README.md](data/splits/README.md). Our copy of the images came from the Hugging Face
mirror `timm/oxford-iiit-pet`; `src/verify_dataset.py` checks it against the official archive.

The K-NN, mRMR and cost steps only need the cached matrices in `features/` (no images, no torch).

## Run everything (from the repo root, in this order)

```bash
python src/run_preprocessing.py        # Table 1.1: preprocessing study, chosen configuration
python src/extract_handcrafted.py      # Method 1: colour, LBP, GLCM, HOG, pooled HOG
python src/extract_backbone.py --force # Method 2: frozen DeiT-S (GPU if available)
python src/extract_bovw.py             # Method 3: SIFT bag of visual words, vocabulary size on VAL
python src/build_all.py                # section 5: ALL = handcrafted | backbone | bovw
python src/run_knn.py                  # section 7: Tables 1.2 and 1.3, confusion matrices
python src/run_mrmr.py                 # section 6: Table 1.4 (uses the K-NN setting chosen for ALL)
python src/make_cost_table.py          # Table 1.5
python src/sanity_shuffled_labels.py   # leakage check: shuffled TRAIN labels -> chance accuracy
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
| `report/` | milestone report |

Rules followed throughout: everything is fitted on TRAIN only, settings are chosen on VAL,
and TEST is evaluated once per chosen setting.
