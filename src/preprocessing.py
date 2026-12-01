"""
preprocessing.py  —  CSE480 Machine Vision, Milestone 1: Preprocessing

All preprocessing steps implemented from scratch with NumPy.
Allowed library use (per the project description): image I/O, resizing,
colour conversion (RGB <-> HSV, greyscale) and histogram counting (np.bincount).

Every function takes and returns an RGB uint8 image of shape (H, W, 3)
unless stated otherwise.

Pipeline order (see `preprocess`):
    resize  ->  filter  ->  contrast  ->  normalise
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb
from PIL import Image

# --------------------------------------------------------------------------
# Default configuration (baseline = resize only)
# --------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "size": 128,          # 128, 96 or 64  (square output)
    "filter": "none",     # none | mean | gaussian | median
    "filter_k": 3,        # kernel size for mean / median (odd)
    "sigma": 1.0,         # Gaussian sigma (kernel size = 2*ceil(3*sigma)+1)
    "contrast": "none",   # none | histeq | stretch
    "stretch_low": 2.0,   # lower percentile for contrast stretching
    "stretch_high": 98.0, # upper percentile for contrast stretching
    "normalize": "none",  # none | zscore | zscore_channel
}


# --------------------------------------------------------------------------
# I/O and resizing (library allowed)
# --------------------------------------------------------------------------
def load_rgb(path):
    """Load any image as RGB uint8 (handles greyscale / CMYK / RGBA files)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def resize(img, size):
    """Resize to size x size (aspect ratio is not kept), bilinear interpolation."""
    im = Image.fromarray(img)
    im = im.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def to_gray(img):
    """RGB uint8 -> greyscale float (ITU-R BT.601 luminance), range 0..255."""
    return img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _to_uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# 1) Filtering  (own convolution, own kernels)
# --------------------------------------------------------------------------
def convolve2d(img, kernel):
    """Correlate every channel of img (H, W, C) with a 2-D kernel (k, k).
    Reflect padding keeps the output the same size as the input."""
    k = kernel.shape[0]
    assert kernel.shape == (k, k) and k % 2 == 1, "kernel must be square and odd"
    x = img.astype(np.float32)
    if x.ndim == 2:
        x = x[..., None]
    p = k // 2
    padded = np.pad(x, ((p, p), (p, p), (0, 0)), mode="reflect")
    windows = sliding_window_view(padded, (k, k), axis=(0, 1))   # (H, W, C, k, k)
    out = np.einsum("hwcij,ij->hwc", windows, kernel.astype(np.float32))
    return out if img.ndim == 3 else out[..., 0]


def mean_kernel(k=3):
    return np.full((k, k), 1.0 / (k * k), dtype=np.float32)


def gaussian_kernel(sigma=1.0, k=None):
    """2-D Gaussian kernel, normalised to sum 1. Default size 2*ceil(3*sigma)+1."""
    if k is None:
        k = 2 * int(np.ceil(3 * sigma)) + 1
    ax = np.arange(k, dtype=np.float32) - k // 2
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return (g / g.sum()).astype(np.float32)


def mean_filter(img, k=3):
    return _to_uint8(convolve2d(img, mean_kernel(k)))


def gaussian_filter(img, sigma=1.0):
    return _to_uint8(convolve2d(img, gaussian_kernel(sigma)))


def median_filter(img, k=3):
    """Median of every k x k neighbourhood, per channel."""
    p = k // 2
    padded = np.pad(img, ((p, p), (p, p), (0, 0)), mode="reflect")
    windows = sliding_window_view(padded, (k, k), axis=(0, 1))   # (H, W, C, k, k)
    return _to_uint8(np.median(windows, axis=(-2, -1)))


# --------------------------------------------------------------------------
# 2) Contrast  (own histogram code)
# --------------------------------------------------------------------------
def histogram(channel, bins=256):
    """Histogram of a uint8 array (counts per intensity level 0..255)."""
    return np.bincount(channel.ravel(), minlength=bins)[:bins]


def equalize_channel(channel):
    """Classic histogram equalisation of one uint8 channel via its CDF."""
    h = histogram(channel)
    cdf = np.cumsum(h)
    n = cdf[-1]
    cdf_min = cdf[np.nonzero(cdf)[0][0]]
    if n == cdf_min:                      # constant image: nothing to equalise
        return channel.copy()
    lut = np.rint((cdf - cdf_min) / (n - cdf_min) * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[channel]


def hist_equalize(img):
    """Equalise the V (brightness) channel of HSV so hues are not changed."""
    hsv = rgb_to_hsv(img.astype(np.float32) / 255.0)          # library conversion
    v = _to_uint8(hsv[..., 2] * 255.0)
    hsv[..., 2] = equalize_channel(v).astype(np.float32) / 255.0
    return _to_uint8(hsv_to_rgb(hsv) * 255.0)


def percentile_from_hist(h, q, side="left"):
    """Intensity level at the q-th percentile, read from our own histogram's CDF.
    side="right" gives the first level whose CDF is strictly above q (used for the low end)."""
    cdf = np.cumsum(h) / h.sum()
    return int(min(np.searchsorted(cdf, q / 100.0, side=side), len(h) - 1))


def contrast_stretch(img, low=2.0, high=98.0):
    """Linear stretch: the low..high percentile range is mapped to 0..255.
    One range for all three channels (pooled histogram) so colours keep their balance."""
    h = histogram(img)
    lo, hi = percentile_from_hist(h, low, "right"), percentile_from_hist(h, high)
    if hi <= lo:
        return img.copy()
    out = (img.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return _to_uint8(out)


# --------------------------------------------------------------------------
# 3) Per-image intensity normalisation
# --------------------------------------------------------------------------
def intensity_normalize(img, per_channel=False, clip=2.5):
    """Z-score the image's intensities, then map [-clip, +clip] back to 0..255.
    per_channel=False: one mean/std for the whole image (keeps colour ratios).
    per_channel=True : one mean/std per R, G, B channel (also balances colour)."""
    x = img.astype(np.float32)
    axes = (0, 1) if per_channel else (0, 1, 2)
    mu = x.mean(axis=axes, keepdims=True)
    sd = x.std(axis=axes, keepdims=True) + 1e-6
    z = np.clip((x - mu) / sd, -clip, clip)
    return _to_uint8((z + clip) / (2 * clip) * 255.0)


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------
def make_config(**changes):
    cfg = dict(DEFAULT_CONFIG)
    for k, v in changes.items():
        if k not in cfg:
            raise KeyError(f"unknown preprocessing option: {k}")
        cfg[k] = v
    return cfg


def preprocess(img, cfg, already_resized=False):
    """Apply resize -> filter -> contrast -> normalise according to cfg."""
    if not already_resized:
        img = resize(img, cfg["size"])

    f = cfg["filter"]
    if f == "mean":
        img = mean_filter(img, cfg["filter_k"])
    elif f == "gaussian":
        img = gaussian_filter(img, cfg["sigma"])
    elif f == "median":
        img = median_filter(img, cfg["filter_k"])
    elif f != "none":
        raise ValueError(f"unknown filter: {f}")

    c = cfg["contrast"]
    if c == "histeq":
        img = hist_equalize(img)
    elif c == "stretch":
        img = contrast_stretch(img, cfg["stretch_low"], cfg["stretch_high"])
    elif c != "none":
        raise ValueError(f"unknown contrast: {c}")

    n = cfg["normalize"]
    if n == "zscore":
        img = intensity_normalize(img, per_channel=False)
    elif n == "zscore_channel":
        img = intensity_normalize(img, per_channel=True)
    elif n != "none":
        raise ValueError(f"unknown normalize: {n}")

    return img


def config_name(cfg):
    """Short readable name, e.g. 'size128|median3|histeq|zscore'."""
    parts = [f"size{cfg['size']}"]
    if cfg["filter"] == "gaussian":
        parts.append(f"gauss_s{cfg['sigma']:g}")
    elif cfg["filter"] != "none":
        parts.append(f"{cfg['filter']}{cfg['filter_k']}")
    if cfg["contrast"] != "none":
        parts.append(cfg["contrast"])
    if cfg["normalize"] != "none":
        parts.append(cfg["normalize"])
    return "|".join(parts)
