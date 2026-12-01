"""
handcrafted.py  —  CSE480 Milestone 1, Method 1: handcrafted descriptors (from scratch)

Three descriptor families, each a separate function: image in -> feature vector out.
Allowed library use only: colour conversion (RGB->HSV), histogram counting (np.bincount).
No ready-made descriptor functions (no skimage.feature.*, no cv2.HOGDescriptor).

Input to every function: preprocessed RGB uint8 image (H, W, 3).

Family A  colour statistics        color_features()       90 features
Family B  texture: LBP             lbp_features()        170 features
          texture: GLCM            glcm_features()        60 features
Family C  gradients: HOG           hog_features()       1764 features (64x64)
          gradients: pooled HOG    pooled_hog_features() 144 features

Every function also has a *_names() helper that returns one name per column, used to
build the feature dictionary (features/handcrafted/feature_dictionary.json).
"""
import numpy as np
from matplotlib.colors import rgb_to_hsv

# --------------------------------------------------------------------------
# Chosen parameters (documented in the feature dictionary and the report)
# --------------------------------------------------------------------------
COLOR_HIST_BINS = 16          # per RGB channel
HUE_BINS = 18                 # 20 degrees per bin

LBP_P, LBP_R = 8, 1           # neighbours, radius
LBP_GRID = 4                  # 4 x 4 cells
LBP_BINS = LBP_P + 2          # rotation-invariant uniform patterns: 0..P uniform + 1 "non-uniform"

GLCM_LEVELS = 16              # grey levels after quantisation
GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES = (0, 45, 90, 135)  # degrees
GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation", "entropy")

HOG_CELL = 8                  # pixels per cell
HOG_BLOCK = 2                 # cells per block side (block = 2 x 2 cells, stride 1 cell)
HOG_BINS = 9                  # unsigned orientations 0..180 deg, 20 deg per bin
HOG_POOL_GRID = 4             # pooled HOG: average over a 4 x 4 grid of regions

EPS = 1e-8


def to_gray(img):
    """RGB uint8 -> greyscale float 0..255 (BT.601 luminance)."""
    return img.astype(np.float64) @ np.array([0.299, 0.587, 0.114])


# ==========================================================================
# Family A: colour statistics
# ==========================================================================
def _moments(x):
    """mean, std, skewness, excess kurtosis of a 1-D array."""
    mu = x.mean()
    sd = x.std()
    if sd < EPS:
        return [mu, 0.0, 0.0, 0.0]
    z = (x - mu) / sd
    return [mu, sd, float((z ** 3).mean()), float((z ** 4).mean() - 3.0)]


def color_features(img):
    rgb = img.astype(np.float64) / 255.0
    hsv = rgb_to_hsv(rgb)                                    # library conversion (allowed)
    n = img.shape[0] * img.shape[1]

    stats = []
    for c in range(3):
        stats += _moments(rgb[..., c].ravel())
    for c in range(3):
        stats += _moments(hsv[..., c].ravel())

    width = 256 // COLOR_HIST_BINS
    rgb_hist = [np.bincount((img[..., c] // width).ravel(), minlength=COLOR_HIST_BINS) / n
                for c in range(3)]

    hue_bin = np.minimum((hsv[..., 0] * HUE_BINS).astype(np.int64), HUE_BINS - 1)
    hue_hist = np.bincount(hue_bin.ravel(), minlength=HUE_BINS) / n

    return np.concatenate([stats] + rgb_hist + [hue_hist]).astype(np.float32)


def color_names():
    names = []
    for ch in ("R", "G", "B", "H", "S", "V"):
        names += [f"color_{ch}_mean", f"color_{ch}_std", f"color_{ch}_skew", f"color_{ch}_kurt"]
    for ch in ("R", "G", "B"):
        names += [f"color_hist_{ch}_bin{b:02d}" for b in range(COLOR_HIST_BINS)]
    names += [f"color_huehist_bin{b:02d}" for b in range(HUE_BINS)]
    return names


# ==========================================================================
# Family B: texture — uniform LBP
# ==========================================================================
def _uniform_lut(P=LBP_P):
    """Map every P-bit code to its rotation-invariant uniform label (0..P+1)."""
    lut = np.empty(2 ** P, dtype=np.int64)
    for code in range(2 ** P):
        bits = [(code >> i) & 1 for i in range(P)]
        transitions = sum(bits[i] != bits[(i + 1) % P] for i in range(P))
        lut[code] = sum(bits) if transitions <= 2 else P + 1
    return lut


_LUT = _uniform_lut()


def _sample(padded, pad, dy, dx, H, W):
    """Bilinear sample of the padded image at offset (dy, dx) for every pixel."""
    fy, fx = int(np.floor(dy)), int(np.floor(dx))
    wy, wx = dy - fy, dx - fx
    def sh(oy, ox):
        return padded[pad + oy: pad + oy + H, pad + ox: pad + ox + W]
    return ((1 - wy) * (1 - wx) * sh(fy, fx) + (1 - wy) * wx * sh(fy, fx + 1)
            + wy * (1 - wx) * sh(fy + 1, fx) + wy * wx * sh(fy + 1, fx + 1))


def lbp_image(gray, P=LBP_P, R=LBP_R):
    """Per-pixel rotation-invariant uniform LBP label (0..P+1)."""
    H, W = gray.shape
    pad = R + 1
    padded = np.pad(gray, pad, mode="edge")
    code = np.zeros((H, W), dtype=np.int64)
    for p in range(P):
        a = 2 * np.pi * p / P
        dy, dx = round(-R * np.sin(a), 5), round(R * np.cos(a), 5)
        neigh = _sample(padded, pad, dy, dx, H, W)
        code |= ((neigh - gray) >= -1e-9).astype(np.int64) << p
    return _LUT[code]


def lbp_features(img):
    """Normalised LBP histogram of the full image + one per cell of a GRID x GRID grid."""
    lab = lbp_image(to_gray(img))
    H, W = lab.shape
    feats = [np.bincount(lab.ravel(), minlength=LBP_BINS) / lab.size]
    ys = np.linspace(0, H, LBP_GRID + 1).astype(int)
    xs = np.linspace(0, W, LBP_GRID + 1).astype(int)
    for i in range(LBP_GRID):
        for j in range(LBP_GRID):
            cell = lab[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            feats.append(np.bincount(cell.ravel(), minlength=LBP_BINS) / cell.size)
    return np.concatenate(feats).astype(np.float32)


def lbp_names():
    names = [f"lbp_full_u{b}" for b in range(LBP_BINS)]
    for i in range(LBP_GRID):
        for j in range(LBP_GRID):
            names += [f"lbp_cell{i}{j}_u{b}" for b in range(LBP_BINS)]
    return names


# ==========================================================================
# Family B: texture — GLCM
# ==========================================================================
def quantize(gray, levels=GLCM_LEVELS):
    return np.minimum((gray * levels / 256.0).astype(np.int64), levels - 1)


def glcm(q, d, angle_deg, levels=GLCM_LEVELS):
    """Symmetric, normalised grey-level co-occurrence matrix for one offset."""
    a = np.deg2rad(angle_deg)
    dr, dc = int(round(d * np.sin(a))), int(round(d * np.cos(a)))   # same convention as skimage
    H, W = q.shape
    r0, r1 = max(0, -dr), min(H, H - dr)
    c0, c1 = max(0, -dc), min(W, W - dc)
    i = q[r0:r1, c0:c1]
    j = q[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    m = np.bincount((i * levels + j).ravel(), minlength=levels * levels).reshape(levels, levels)
    m = m + m.T                                   # symmetric
    return m / max(m.sum(), 1)


def glcm_props(P):
    L = P.shape[0]
    I, J = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    contrast = (P * (I - J) ** 2).sum()
    homogeneity = (P / (1.0 + (I - J) ** 2)).sum()
    energy = np.sqrt((P ** 2).sum())
    mu_i, mu_j = (I * P).sum(), (J * P).sum()
    sd_i = np.sqrt((P * (I - mu_i) ** 2).sum())
    sd_j = np.sqrt((P * (J - mu_j) ** 2).sum())
    correlation = 1.0 if sd_i < EPS or sd_j < EPS else ((I - mu_i) * (J - mu_j) * P).sum() / (sd_i * sd_j)
    nz = P[P > 0]
    entropy = -(nz * np.log2(nz)).sum()
    return {"contrast": contrast, "homogeneity": homogeneity, "energy": energy,
            "correlation": correlation, "entropy": entropy}


def glcm_features(img):
    q = quantize(to_gray(img))
    feats = []
    for d in GLCM_DISTANCES:
        for a in GLCM_ANGLES:
            p = glcm_props(glcm(q, d, a))
            feats += [p[k] for k in GLCM_PROPS]
    return np.array(feats, dtype=np.float32)


def glcm_names():
    return [f"glcm_{k}_d{d}_a{a}" for d in GLCM_DISTANCES for a in GLCM_ANGLES for k in GLCM_PROPS]


# ==========================================================================
# Family C: gradients — HOG and pooled HOG
# ==========================================================================
def cell_histograms(gray, cell=HOG_CELL, bins=HOG_BINS):
    """Orientation histograms per cell, magnitude-weighted, votes split between the
    two nearest orientation bins. Returns (n_cells_y, n_cells_x, bins)."""
    H, W = gray.shape
    ncy, ncx = H // cell, W // cell
    g = gray[:ncy * cell, :ncx * cell]
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]               # [-1, 0, 1] filter
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0     # unsigned 0..180

    width = 180.0 / bins
    pos = ang / width - 0.5                          # bin centres at 10, 30, ... 170
    b0 = np.floor(pos).astype(np.int64)
    w1 = pos - b0
    b1 = (b0 + 1) % bins
    b0 = b0 % bins

    cy = (np.arange(g.shape[0]) // cell)[:, None]
    cx = (np.arange(g.shape[1]) // cell)[None, :]
    cidx = (cy * ncx + cx) * bins
    hist = (np.bincount((cidx + b0).ravel(), weights=(mag * (1 - w1)).ravel(), minlength=ncy * ncx * bins)
            + np.bincount((cidx + b1).ravel(), weights=(mag * w1).ravel(), minlength=ncy * ncx * bins))
    return hist.reshape(ncy, ncx, bins)


def _l2hys(v, clip=0.2):
    v = v / np.sqrt((v ** 2).sum(axis=-1, keepdims=True) + EPS)
    v = np.minimum(v, clip)
    return v / np.sqrt((v ** 2).sum(axis=-1, keepdims=True) + EPS)


def hog_blocks(img):
    """Block-normalised HOG, shape (n_blocks_y, n_blocks_x, block*block*bins)."""
    ch = cell_histograms(to_gray(img))
    ncy, ncx, nb = ch.shape
    b = HOG_BLOCK
    nby, nbx = ncy - b + 1, ncx - b + 1
    blocks = np.empty((nby, nbx, b * b * nb))
    for y in range(nby):
        for x in range(nbx):
            blocks[y, x] = ch[y:y + b, x:x + b].ravel()
    return _l2hys(blocks)


def hog_features(img):
    return hog_blocks(img).ravel().astype(np.float32)


def pooled_hog_features(img):
    """Lower-dimensional HOG: each cell's histogram is averaged over every block that
    contains it (after block normalisation), then cells are average-pooled into a
    POOL_GRID x POOL_GRID grid of regions -> POOL_GRID^2 * bins features."""
    blk = hog_blocks(img)
    nby, nbx, _ = blk.shape
    b, nb = HOG_BLOCK, HOG_BINS
    ncy, ncx = nby + b - 1, nbx + b - 1
    acc = np.zeros((ncy, ncx, nb)); cnt = np.zeros((ncy, ncx, 1))
    blk = blk.reshape(nby, nbx, b, b, nb)
    for i in range(b):
        for j in range(b):
            acc[i:i + nby, j:j + nbx] += blk[:, :, i, j]
            cnt[i:i + nby, j:j + nbx] += 1
    cells = acc / cnt
    ys = np.linspace(0, ncy, HOG_POOL_GRID + 1).astype(int)
    xs = np.linspace(0, ncx, HOG_POOL_GRID + 1).astype(int)
    out = [cells[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean(axis=(0, 1))
           for i in range(HOG_POOL_GRID) for j in range(HOG_POOL_GRID)]
    return np.concatenate(out).astype(np.float32)


def hog_names(size):
    n = size // HOG_CELL - HOG_BLOCK + 1
    return [f"hog_blk{y}_{x}_c{i}{j}_o{o}" for y in range(n) for x in range(n)
            for i in range(HOG_BLOCK) for j in range(HOG_BLOCK) for o in range(HOG_BINS)]


def pooled_hog_names():
    return [f"phog_r{i}{j}_o{o}" for i in range(HOG_POOL_GRID) for j in range(HOG_POOL_GRID)
            for o in range(HOG_BINS)]


# ==========================================================================
# Registry used by the extraction script
# ==========================================================================
FAMILIES = {
    "color": color_features,
    "lbp": lbp_features,
    "glcm": glcm_features,
    "hog": hog_features,
    "pooled_hog": pooled_hog_features,
}


def family_names(family, size):
    return {"color": color_names, "lbp": lbp_names, "glcm": glcm_names,
            "pooled_hog": pooled_hog_names}.get(family, lambda: hog_names(size))()


DESCRIPTIONS = {
    "color_stat": "{stat} of the {ch} channel over all pixels ({space}, values 0..1; skew = 3rd standardised moment, kurt = excess kurtosis)",
    "color_hist": f"Fraction of pixels in {COLOR_HIST_BINS}-bin histogram of the {{ch}} channel, bin {{b}} (levels {{lo}}..{{hi}})",
    "color_huehist": f"Fraction of pixels in {HUE_BINS}-bin hue histogram, bin {{b}} (hue {{lo}}..{{hi}} deg)",
    "lbp_full": f"Fraction of pixels with rotation-invariant uniform LBP label {{u}} (P={LBP_P}, R={LBP_R}, bilinear sampling; label {LBP_P + 1} = non-uniform), whole image",
    "lbp_cell": f"Fraction of pixels with rotation-invariant uniform LBP label {{u}} (P={LBP_P}, R={LBP_R}) inside cell row {{i}}, col {{j}} of a {LBP_GRID}x{LBP_GRID} grid",
    "glcm": f"GLCM {{prop}} for distance {{d}} px, angle {{a}} deg ({GLCM_LEVELS} grey levels, symmetric, normalised)",
    "hog": f"HOG value: block ({{by}},{{bx}}), cell ({{i}},{{j}}) in block, orientation bin {{o}} (bin centre {{c}} deg); cell {HOG_CELL}x{HOG_CELL}px, block {HOG_BLOCK}x{HOG_BLOCK} cells, stride 1 cell, {HOG_BINS} unsigned bins, L2-Hys",
    "phog": f"Pooled HOG: mean block-normalised cell histogram over region ({{i}},{{j}}) of a {HOG_POOL_GRID}x{HOG_POOL_GRID} grid, orientation bin {{o}} (centre {{c}} deg)",
}


def describe(name):
    """Human-readable 'how it is computed' for one feature name."""
    p = name.split("_")
    if p[0] == "color":
        if p[1] in ("hist",):
            b = int(p[3][3:]); w = 256 // COLOR_HIST_BINS
            return DESCRIPTIONS["color_hist"].format(ch=p[2], b=b, lo=b * w, hi=(b + 1) * w - 1)
        if p[1] == "huehist":
            b = int(p[2][3:]); w = 360 // HUE_BINS
            return DESCRIPTIONS["color_huehist"].format(b=b, lo=b * w, hi=(b + 1) * w)
        stat = {"mean": "Mean", "std": "Standard deviation", "skew": "Skewness", "kurt": "Kurtosis"}[p[2]]
        return DESCRIPTIONS["color_stat"].format(stat=stat, ch=p[1], space="RGB" if p[1] in "RGB" else "HSV")
    if p[0] == "lbp":
        u = p[-1][1:]
        if p[1] == "full":
            return DESCRIPTIONS["lbp_full"].format(u=u)
        return DESCRIPTIONS["lbp_cell"].format(u=u, i=p[1][4], j=p[1][5])
    if p[0] == "glcm":
        return DESCRIPTIONS["glcm"].format(prop=p[1], d=p[2][1:], a=p[3][1:])
    if p[0] == "hog":
        by, bx = p[1][3:], p[2]
        o = int(p[4][1:])
        return DESCRIPTIONS["hog"].format(by=by, bx=bx, i=p[3][1], j=p[3][2], o=o, c=10 + 20 * o)
    if p[0] == "phog":
        o = int(p[2][1:])
        return DESCRIPTIONS["phog"].format(i=p[1][1], j=p[1][2], o=o, c=10 + 20 * o)
    return ""
