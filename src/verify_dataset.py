"""
verify_dataset.py  —  check that our images are the official Oxford-IIIT Pet images.

The official server was too slow, so the JPEGs were taken from the Hugging Face copy
timm/oxford-iiit-pet (revision 089695c834a7deb60505b7cc506672db1c31a6aa): each image's raw
JPEG bytes were written unchanged to data/oxford-iiit-pet/images/<image>.jpg. The annotations
(trimaps, trainval.txt, test.txt) are from the official annotations.tar.gz.

This script checks that every image in data/splits/*.csv exists, then streams the official
images.tar.gz from Oxford and compares the first --n images byte for byte (MD5).
Writes results/data/dataset_verification.json.

Usage (repo root):
    python src/verify_dataset.py [--n 800]
"""
import argparse
import hashlib
import json
import os
import tarfile
import urllib.request

import pandas as pd

OFFICIAL_URL = "https://thor.robots.ox.ac.uk/datasets/pets/images.tar.gz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/oxford-iiit-pet")
    ap.add_argument("--n", type=int, default=800, help="number of official images to compare")
    args = ap.parse_args()

    csv = pd.concat([pd.read_csv(f"data/splits/{s}.csv") for s in ("train", "val", "test")])
    paths = dict(zip(csv["image"], csv["image_path"]))
    missing = [p for p in paths.values() if not os.path.exists(os.path.join(args.data_dir, p))]
    print(f"images in CSVs: {len(paths)}, missing on disk: {len(missing)}")

    same, different = 0, []
    with urllib.request.urlopen(OFFICIAL_URL, timeout=60) as stream, tarfile.open(fileobj=stream, mode="r|gz") as tf:
        for m in tf:
            name = os.path.splitext(os.path.basename(m.name))[0]
            # the official archive also holds a few stray .mat files with image names: skip them
            if not m.isfile() or not m.name.endswith(".jpg") or name not in paths:
                continue
            with open(os.path.join(args.data_dir, paths[name]), "rb") as f:
                ours = f.read()
            if hashlib.md5(tf.extractfile(m).read()).digest() == hashlib.md5(ours).digest():
                same += 1
            else:
                different.append(name)
            if same + len(different) >= args.n:
                break
    print(f"compared with official archive: {same} identical, {len(different)} different")

    os.makedirs("results/data", exist_ok=True)
    with open("results/data/dataset_verification.json", "w") as f:
        json.dump({"mirror": "Hugging Face timm/oxford-iiit-pet @ 089695c834a7deb60505b7cc506672db1c31a6aa",
                   "official": OFFICIAL_URL, "images_in_csvs": len(paths), "missing": len(missing),
                   "compared": same + len(different), "identical": same, "different": different}, f, indent=2)


if __name__ == "__main__":
    main()
