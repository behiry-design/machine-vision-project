"""
verify_dataset.py  —  check that the images on disk are the official Oxford-IIIT Pet images.

Why: the official server was too slow, so the JPEGs were taken from the Hugging Face copy
timm/oxford-iiit-pet (revision 089695c834a7deb60505b7cc506672db1c31a6aa), writing each
image's raw JPEG bytes unchanged to data/oxford-iiit-pet/images/<image>.jpg.
The annotations (trimaps, trainval.txt, test.txt) are from the official annotations.tar.gz.

Checks:
  1. every image listed in data/splits/*.csv exists on disk and decodes;
  2. every CSV label equals the official class id - 1 in annotations/{trainval,test}.txt;
  3. byte comparison (MD5) with the official images.tar.gz, read as a stream either from a
     local file or straight from the Oxford URL, for as many images as --max_mb allows.

Writes results/data/dataset_verification.json.

Usage (repo root):
    python src/verify_dataset.py                       # streams the first 100 MB from Oxford
    python src/verify_dataset.py --max_mb 0            # whole official archive (~790 MB)
    python src/verify_dataset.py --official_tar path/to/images.tar.gz
"""
import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.request
import zlib

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_rgb       # noqa: E402

OFFICIAL_URL = "https://thor.robots.ox.ac.uk/datasets/pets/images.tar.gz"
MIRROR = {"source": "Hugging Face dataset timm/oxford-iiit-pet",
          "revision": "089695c834a7deb60505b7cc506672db1c31a6aa",
          "how": "raw JPEG bytes from the parquet 'image' column written unchanged as <image_id>.jpg"}


class LimitedReader:
    """File-like wrapper that stops after max_bytes (0 = no limit)."""
    def __init__(self, f, max_bytes):
        self.f, self.left = f, max_bytes or None

    def read(self, n=-1):
        if self.left is not None:
            if self.left <= 0:
                return b""
            n = self.left if n < 0 else min(n, self.left)
        data = self.f.read(n)
        if self.left is not None:
            self.left -= len(data)
        return data


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/oxford-iiit-pet")
    ap.add_argument("--splits_dir", default="data/splits")
    ap.add_argument("--official_tar", default=None, help="local official images.tar.gz (else stream URL)")
    ap.add_argument("--max_mb", type=float, default=100, help="MB of the official archive to read; 0 = all")
    ap.add_argument("--out", default="results/data/dataset_verification.json")
    args = ap.parse_args()

    csv = pd.concat([pd.read_csv(os.path.join(args.splits_dir, f"{s}.csv")) for s in ("train", "val", "test")])

    # 1. files exist and decode
    missing, unreadable = [], []
    for p in csv["image_path"]:
        path = os.path.join(args.data_dir, p)
        if not os.path.exists(path):
            missing.append(p)
            continue
        try:
            load_rgb(path)
        except Exception:                                      # noqa: BLE001
            unreadable.append(p)
    print(f"images in CSVs: {len(csv)}, missing: {len(missing)}, unreadable: {len(unreadable)}")

    # 2. labels vs the official lists
    official = {}
    for name in ("trainval.txt", "test.txt"):
        with open(os.path.join(args.data_dir, "annotations", name)) as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    img, cls = line.split()[:2]
                    official[img] = int(cls) - 1
    label_mismatch = int(sum(official.get(i) != l for i, l in zip(csv["image"], csv["label"])))
    print(f"label mismatches vs official lists: {label_mismatch}")

    # 3. byte comparison with the official archive
    local = {r: os.path.join(args.data_dir, p) for r, p in zip(csv["image"], csv["image_path"])}
    same, diff, stopped = 0, [], "end of archive"
    max_bytes = int(args.max_mb * 2 ** 20)
    src = open(args.official_tar, "rb") if args.official_tar else urllib.request.urlopen(OFFICIAL_URL, timeout=60)
    try:
        with tarfile.open(fileobj=LimitedReader(src, max_bytes), mode="r|gz") as tf:
            for m in tf:
                if not (m.isfile() and m.name.endswith(".jpg")):
                    continue
                name = os.path.splitext(os.path.basename(m.name))[0]
                if name not in local or not os.path.exists(local[name]):
                    continue
                data = tf.extractfile(m).read()
                if hashlib.md5(data).hexdigest() == md5(local[name]):
                    same += 1
                else:
                    diff.append(name)
                if (same + len(diff)) % 500 == 0:
                    print(f"    compared {same + len(diff)} images")
    except (EOFError, tarfile.ReadError, zlib.error, OSError) as e:
        stopped = f"stopped after the --max_mb limit or a read error ({type(e).__name__})"
    finally:
        src.close()
    print(f"byte comparison with official archive: identical {same}, different {len(diff)} ({stopped})")

    out = {"mirror": MIRROR, "official_archive": args.official_tar or OFFICIAL_URL,
           "official_bytes_read_limit_MB": args.max_mb or "all",
           "n_images_in_csvs": len(csv), "missing": len(missing), "unreadable": len(unreadable),
           "label_mismatches_vs_official_lists": label_mismatch,
           "byte_compared": same + len(diff), "byte_identical": same, "byte_different": diff,
           "comparison_end": stopped}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
