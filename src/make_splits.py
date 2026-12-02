"""
make_splits.py  —  CSE480 Machine Vision, Milestone 1: data splits

Creates fixed, stratified TRAIN / VAL / TEST index files for Oxford-IIIT Pet.
  TRAIN + VAL  <- official annotations/trainval.txt, split stratified by breed
  TEST         <- official annotations/test.txt (untouched)

Usage (from the repo root):
    python src/make_splits.py --data_dir data/oxford-iiit-pet --out_dir data/splits
Optional:
    --val_frac 0.2   (fraction of trainval that goes to VAL)
    --seed 42
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def read_official_list(path):
    """Read annotations/trainval.txt or test.txt.
    Each line: <image_name> <class_id 1-37> <species 1=cat 2=dog> <breed_id>"""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, class_id, species, breed_id = line.split()[:4]
            rows.append({
                "image": name,                              # e.g. Abyssinian_1
                "label": int(class_id) - 1,                 # 0..36
                "breed": name.rsplit("_", 1)[0],            # e.g. Abyssinian
                "species": "cat" if species == "1" else "dog",
            })
    return pd.DataFrame(rows)


def add_paths(df, data_dir):
    # Forward slashes on every OS: they work on Windows, Linux and macOS alike,
    # whereas os.path.join would write backslashes on Windows that break elsewhere.
    df["image_path"] = df["image"].apply(lambda n: f"images/{n}.jpg")
    df["mask_path"] = df["image"].apply(lambda n: f"annotations/trimaps/{n}.png")
    # sanity check: every file must exist
    missing = [p for p in df["image_path"] if not os.path.exists(os.path.join(data_dir, p))]
    if missing:
        print(f"WARNING: {len(missing)} images listed but not found, e.g. {missing[:3]}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/oxford-iiit-pet")
    ap.add_argument("--out_dir", default="data/splits")
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ann = os.path.join(args.data_dir, "annotations")
    trainval = read_official_list(os.path.join(ann, "trainval.txt"))
    test = read_official_list(os.path.join(ann, "test.txt"))

    # Stratified split of the official trainval set (same breed proportions in TRAIN and VAL)
    train, val = train_test_split(
        trainval,
        test_size=args.val_frac,
        stratify=trainval["label"],
        random_state=args.seed,
        shuffle=True,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    for split_name, df in [("train", train), ("val", val), ("test", test)]:
        df = add_paths(df.sort_values("image").reset_index(drop=True), args.data_dir)
        df.to_csv(os.path.join(args.out_dir, f"{split_name}.csv"), index=False)

    # Leakage checks
    assert set(train.image).isdisjoint(val.image)
    assert set(train.image).isdisjoint(test.image)
    assert set(val.image).isdisjoint(test.image)

    # Class-name list (label index -> breed name)
    classes = (trainval.drop_duplicates("label").sort_values("label")["breed"].tolist())
    with open(os.path.join(args.out_dir, "classes.json"), "w") as f:
        json.dump(classes, f, indent=2)

    # Summary for the report ("Data and splits" section)
    per_class = pd.DataFrame({
        "breed": classes,
        "train": train.label.value_counts().sort_index().values,
        "val": val.label.value_counts().sort_index().values,
        "test": test.label.value_counts().sort_index().values,
    })
    per_class.to_csv(os.path.join(args.out_dir, "split_counts_per_breed.csv"), index=False)

    info = {
        "seed": args.seed,
        "val_frac": args.val_frac,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "n_classes": len(classes),
        "source": "official trainval.txt -> TRAIN/VAL (stratified by breed); official test.txt -> TEST",
    }
    with open(os.path.join(args.out_dir, "split_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(json.dumps(info, indent=2))
    print(per_class.describe().loc[["min", "max"]])


if __name__ == "__main__":
    main()
