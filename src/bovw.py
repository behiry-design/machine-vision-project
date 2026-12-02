"""
bovw.py  —  CSE480 Milestone 1, Method 3: Bag of Visual Words on SIFT descriptors

Pipeline:
  1. Image -> RGB -> resize to 224 x 224 (bicubic, aspect ratio not kept, the same input
     size as Method 2) -> greyscale (library conversion, BT.601).
  2. OpenCV SIFT (cv2.SIFT_create, default settings: no cap on keypoints, 3 octave layers,
     contrast threshold 0.04, edge threshold 10, sigma 1.6) detects keypoints and computes
     one 128-D descriptor per keypoint.
  3. Visual vocabulary: k-means on a random subsample of the TRAIN descriptors, at most
     200 per image. VAL and TEST descriptors never enter the vocabulary.
  4. Every descriptor of an image (not only the subsample) is assigned to its nearest
     word (Euclidean), and the counts are L1-normalised into a k-bin histogram.
     An image with no keypoints gets an all-zero histogram.

OpenCV stores SIFT descriptors as float32, but their values are whole numbers 0..255,
so they are cached as uint8 without any loss (4x less memory).
"""
import cv2
import numpy as np
from PIL import Image

INPUT_SIZE = 224
MAX_PER_IMAGE = 200            # descriptors per TRAIN image used to fit the vocabulary
VOCAB_SIZES = (100, 200, 500)  # chosen on VAL
DESC_DIM = 128

_SIFT = None


def sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create()
    return _SIFT


def to_gray224(img):
    """RGB uint8 (H, W, 3) of any size -> greyscale uint8 (224, 224)."""
    im = Image.fromarray(img).resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)


def sift_descriptors(gray):
    """Greyscale uint8 image -> (keypoints, descriptors (n, 128) uint8). n may be 0."""
    kps, desc = sift().detectAndCompute(gray, None)
    if desc is None or len(kps) == 0:
        return [], np.zeros((0, DESC_DIM), dtype=np.uint8)
    assert desc.min() >= 0 and desc.max() <= 255, "SIFT values outside 0..255"
    return kps, desc.astype(np.uint8)


def sample_for_vocab(descs, rng, max_per_image=MAX_PER_IMAGE):
    """Random subsample of at most max_per_image descriptors from each image (TRAIN only)."""
    out = []
    for d in descs:
        if len(d) > max_per_image:
            d = d[rng.choice(len(d), max_per_image, replace=False)]
        out.append(d)
    return np.concatenate(out).astype(np.float32)


KMEANS_MAX_ITER = 1000         # high enough that every fit converges (n_iter_ < max_iter is recorded)
KMEANS_N_INIT = 1              # one k-means++ start: a single fit on ~545k x 128 already takes minutes


def fit_vocabulary(sample, k, seed=42, return_info=False):
    """k-means (scikit-learn, k-means++ init, Lloyd iterations) -> centroids (k, 128).

    Run single-threaded on purpose: multithreaded k-means sums in a different order on
    every run, so even with a fixed seed the vocabulary changes slightly from run to run.
    With one thread the same seed gives a bit-identical vocabulary."""
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    km = KMeans(n_clusters=k, init="k-means++", n_init=KMEANS_N_INIT,
                max_iter=KMEANS_MAX_ITER, random_state=seed)
    with threadpool_limits(limits=1):
        km.fit(sample)
    C = km.cluster_centers_.astype(np.float32)
    if return_info:
        return C, {"n_iter": int(km.n_iter_), "converged": bool(km.n_iter_ < KMEANS_MAX_ITER),
                   "inertia": float(km.inertia_)}
    return C


def assign(desc, centroids, chunk=4096):
    """Index of the nearest centroid for every descriptor (vectorised, Euclidean).
    ||a - c||^2 = ||a||^2 - 2 a.c + ||c||^2; ||a||^2 is the same for every c, so it is dropped.
    Computed in float64: in float32 the large values (up to ~8e6) make a few near-ties
    flip depending on the chunk shape; float64 removes that."""
    desc = desc.astype(np.float64)
    centroids = centroids.astype(np.float64)
    c_sq = (centroids ** 2).sum(axis=1)
    out = np.empty(len(desc), dtype=np.int64)
    for s in range(0, len(desc), chunk):
        d = desc[s:s + chunk]
        out[s:s + chunk] = np.argmin(c_sq[None, :] - 2.0 * d @ centroids.T, axis=1)
    return out


def bovw_histogram(desc, centroids):
    """Descriptors of one image -> L1-normalised word histogram (k,). All zeros if no descriptors."""
    k = len(centroids)
    if len(desc) == 0:
        return np.zeros(k, dtype=np.float32)
    h = np.bincount(assign(desc, centroids), minlength=k).astype(np.float32)
    return h / h.sum()


def histograms(descs, centroids):
    """Many images at once: list of (n_i, 128) descriptor arrays -> (n_images, k)
    L1-normalised histograms, identical to calling bovw_histogram on each image.
    One bincount over the flattened index image_id * k + word builds the whole matrix;
    images with no descriptors stay all zero (no division by zero)."""
    k = len(centroids)
    counts = np.array([len(d) for d in descs])
    if counts.sum() == 0:
        return np.zeros((len(descs), k), dtype=np.float32)
    words = assign(np.concatenate(descs), centroids)
    image_id = np.repeat(np.arange(len(descs)), counts)
    H = np.bincount(image_id * k + words, minlength=len(descs) * k).reshape(len(descs), k)
    H = H.astype(np.float32)
    nz = counts > 0
    H[nz] /= H[nz].sum(axis=1, keepdims=True)
    return H


def feature_names(k):
    return [f"bovw_word{i:03d}" for i in range(k)]


def describe(i, k):
    return (f"Fraction of the image's SIFT descriptors whose nearest visual word (Euclidean) is "
            f"word {i} of a {k}-word k-means vocabulary fitted on TRAIN descriptors "
            f"(<= {MAX_PER_IMAGE} per image); histogram L1-normalised, all zeros if no keypoints")
