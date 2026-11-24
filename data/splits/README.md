# Data Splits — Oxford-IIIT Pet (CSE480 Milestone 1)

This folder holds the **fixed TRAIN / VAL / TEST splits** for the whole project (Milestone 1 and Milestone 2).
**Do not re-run or change the split.** Everyone loads images through these CSV files so we all use exactly the same images.

## What was done

- **Dataset:** Oxford-IIIT Pet, 7,349 images, 37 cat and dog breeds.
- **TRAIN + VAL:** the official `annotations/trainval.txt` (3,680 images) was split **80 / 20, stratified by breed** (every breed keeps the same ratio), random seed **42**.
- **TEST:** the official `annotations/test.txt` (3,669 images), used unchanged.
- **Script:** `src/make_splits.py`

| Split | Images | Per breed | Source |
|-------|-------:|----------:|--------|
| TRAIN | 2,944 | 74–80 | 80% of official trainval |
| VAL   |   736 | 19–20 | 20% of official trainval |
| TEST  | 3,669 | 88–100 | official test |
| **Total** | **7,349** | | |

## Files in this folder

| File | What it is |
|------|------------|
| `train.csv`, `val.csv`, `test.csv` | The index files: one row per image |
| `classes.json` | Label number (0–36) → breed name |
| `split_info.json` | Seed, split sizes, number of classes |
| `split_counts_per_breed.csv` | How many images of each breed are in each split |

**CSV columns:**

| Column | Example | Meaning |
|--------|---------|---------|
| `image` | `Abyssinian_1` | Image name |
| `label` | `0` | Breed class, 0–36 |
| `breed` | `Abyssinian` | Breed name |
| `species` | `cat` | cat or dog |
| `image_path` | `images/Abyssinian_1.jpg` | Path relative to `data/oxford-iiit-pet/` |
| `mask_path` | `annotations/trimaps/Abyssinian_1.png` | Trimap mask (for Milestone 2) |

## Setup for teammates

The images are **not** in git (too big). After cloning the repo:

1. Download `images.tar.gz` and `annotations.tar.gz` from https://www.robots.ox.ac.uk/~vgg/data/pets/
2. Extract both into `data/oxford-iiit-pet/` so you have:

```
data/oxford-iiit-pet/
    images/          (.jpg files)
    annotations/
        trainval.txt
        test.txt
        trimaps/
```

In Git Bash:

```bash
mkdir -p data/oxford-iiit-pet
cd data/oxford-iiit-pet
tar -xzf /c/Users/<you>/Downloads/images.tar.gz
tar -xzf /c/Users/<you>/Downloads/annotations.tar.gz
cd ../..
```

## How to load a split

```python
import os
import pandas as pd
from PIL import Image

DATA_DIR = "data/oxford-iiit-pet"
train = pd.read_csv("data/splits/train.csv")

for _, row in train.iterrows():
    img = Image.open(os.path.join(DATA_DIR, row["image_path"])).convert("RGB")
    y = row["label"]
    ...
```

Always use `.convert("RGB")` (or `cv2.imread(path, cv2.IMREAD_COLOR)`): a few images are greyscale, CMYK or 4-channel.

## Rules (from the project description)

- **Fit everything on TRAIN only:** scaling, BoVW vocabulary, mRMR, classifiers.
- **Use VAL to choose settings:** preprocessing, K, distance, vocabulary size, mRMR k, hyper-parameters.
- **Use TEST once, only for the final numbers.** Never use TEST to make a decision.

## Re-creating the split (only to verify it)

```bash
python src/make_splits.py --data_dir data/oxford-iiit-pet --out_dir data/splits
```

With seed 42 this gives the same files. You don't need to run it.
