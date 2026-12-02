"""
make_report.py  —  builds the Milestone 1 report (report/M1_report.docx; convert to PDF with LibreOffice).

Tables are filled directly from the CSVs in results/, the per-breed analysis is recomputed from the
cached features with src/knn.py, and the two diagrams (pipeline, DeiT-S) are drawn here.
Formatting: Times New Roman everywhere, black text; body 12 pt, subheadings 14 pt, headings 16 pt.

Usage (repo root):
    python report/make_report.py
    soffice --headless --convert-to pdf --outdir report report/M1_report.docx
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, "src")
from features_io import load_features                     # noqa: E402
from knn import standardize, knn_predict, confusion_matrix  # noqa: E402

FONT, BLACK = "Times New Roman", RGBColor(0, 0, 0)
FIG_DIR = "report/figures"
R = "results"


# ==========================================================================
# Diagrams
# ==========================================================================
def _tnr():
    """Use Times New Roman inside the diagrams too (if installed)."""
    import glob
    from matplotlib import font_manager
    for f in glob.glob(os.path.expanduser("~/.local/share/fonts/**/Times*.TTF"), recursive=True):
        font_manager.fontManager.addfont(f)
    names = {f.name for f in font_manager.fontManager.ttflist}
    return "Times New Roman" if "Times New Roman" in names else "serif"


DFONT = None


def box(ax, x, y, w, h, text, fs=7.2, fill="white", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fill, ec="black", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, family=DFONT,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9))


def draw_pipeline(path):
    fig, ax = plt.subplots(figsize=(7.4, 3.5)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.7); ax.axis("off")
    box(ax, 0.0, 1.95, 1.3, 0.9, "Oxford-IIIT Pet\n7,349 images\nTRAIN / VAL / TEST", fs=6.8, fill="#eeeeee")
    rows = [(3.6, "64×64, Gaussian,\nstretch, z-score", "M1: handcrafted\ncolour, LBP, GLCM,\nHOG, pooled HOG", "2228"),
            (2.0, "224×224 RGB,\nImageNet norm.", "M2: frozen DeiT-S\nCLS token", "384"),
            (0.4, "224×224\ngreyscale", "M3: SIFT + k-means\nbag of visual words", "100")]
    for y, pre, meth, dims in rows:
        box(ax, 1.6, y, 1.65, 0.8, pre)
        box(ax, 3.55, y, 1.9, 0.8, meth)
        arrow(ax, 1.3, 2.4, 1.6, y + 0.4); arrow(ax, 3.25, y + 0.4, 3.55, y + 0.4); arrow(ax, 5.45, y + 0.4, 6.0, 2.4)
        ax.text(5.72, y + 0.55, dims, fontsize=6.8, family=DFONT, ha="center")
    box(ax, 6.0, 1.95, 1.15, 0.9, "ALL\n2712\nfeatures", fill="#eeeeee")
    box(ax, 7.45, 3.05, 1.3, 0.8, "mRMR\nk = 20, 50, 100\n(fit on TRAIN)")
    box(ax, 7.45, 0.95, 1.3, 0.8, "Standardise\n(TRAIN mean\nand std)")
    box(ax, 9.0, 1.95, 1.0, 0.9, "1-NN /\nK-NN\nVAL → TEST", fill="#eeeeee")
    arrow(ax, 7.15, 2.4, 7.45, 3.45); arrow(ax, 7.15, 2.4, 7.45, 1.35)
    arrow(ax, 8.75, 3.45, 9.0, 2.6); arrow(ax, 8.75, 1.35, 9.0, 2.2)
    ax.text(5.0, 4.55, "Every feature set (each family, each method, ALL, mRMR subsets) goes through the same "
            "standardisation and nearest-neighbour classifiers", ha="center", fontsize=6.8, family=DFONT, style="italic")
    fig.tight_layout(pad=0.2); fig.savefig(path, dpi=250); plt.close(fig)


def preprocessing_montage(path):
    """One page with every preprocessing step: the 'after' image and histogram of the first example (cat)
    from each results/preprocessing/fig_examples_<step>.png; the shared 'before' panels appear once."""
    from PIL import Image
    steps = ["mean3", "mean5", "gaussian_s1", "median3", "median5", "histeq", "stretch", "zscore", "zscore_channel"]
    def cuts(top):
        """x positions between the 4 panels: middles of the 3 widest all-white column runs."""
        ink = (np.asarray(top.convert("L")) < 245).any(axis=0)
        runs, start = [], None
        for x, v in enumerate(ink):
            if not v and start is None:
                start = x
            elif v and start is not None:
                runs.append((x - start, start, x)); start = None
        inner = [r for r in runs if r[1] > 0]
        mids = sorted((a + b) // 2 for _, a, b in sorted(inner, reverse=True)[:3])
        return [0] + mids + [top.size[0]]

    def strip(name, before=False):
        im = Image.open(f"{R}/preprocessing/fig_examples_{name}.png").convert("RGB")
        w, h = im.size; top = im.crop((0, 0, w, h // 2)); x = cuts(top)
        panels = [top.crop((x[c], 0, x[c + 1], h // 2)) for c in ((0, 2) if before else (1, 3))]
        out = Image.new("RGB", (sum(p.size[0] for p in panels), h // 2), "white")
        out.paste(panels[0], (0, 0)); out.paste(panels[1], (panels[0].size[0], 0))
        return out.resize((w // 2, h // 2))
    tiles = [strip("final", before=True)] + [strip(s) for s in steps]
    tw, th = tiles[0].size; cols = 2; rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * tw, (i // cols) * th))
    sheet.save(path)


def draw_deit(path):
    fig, ax = plt.subplots(figsize=(7.4, 2.8)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.8); ax.axis("off")
    steps = [("Input image\n3×224×224", "#eeeeee"),
             ("Patch embedding\nconv 16×16,\nstride 16\n196 × 384", "white"),
             ("+ CLS token\n+ position\nembedding\n197 × 384", "white"),
             ("12 × transformer\nblock: LN, 6-head\nself-attention, LN,\nMLP 384-1536-384,\nresiduals", "white"),
             ("Final\nLayerNorm\n197 × 384", "white"),
             ("CLS token\n384-D feature\n(cached .npy)", "#eeeeee")]
    w, gap, y = 1.48, 0.22, 1.25
    for i, (t, c) in enumerate(steps):
        x = 0.0 + i * (w + gap)
        box(ax, x, y, w, 1.55, t, fs=6.9, fill=c)
        if i:
            arrow(ax, x - gap, y + 0.77, x, y + 0.77)
    box(ax, 7.0, 0.05, 2.95, 0.7, "Classification head (linear 384 → 1000): removed", fs=6.9, fill="#dddddd")
    arrow(ax, 8.88, 1.25, 8.88, 0.75)
    ax.text(0.0, 3.45, "deit_small_patch16_224.fb_in1k: 21,665,664 parameters, all pretrained on ImageNet-1k and frozen",
            fontsize=7.2, family=DFONT)
    ax.text(0.0, 3.05, "Eval mode, no gradients, nothing trained; features extracted once for TRAIN, VAL and TEST",
            fontsize=7.2, family=DFONT, style="italic")
    fig.tight_layout(pad=0.2); fig.savefig(path, dpi=250); plt.close(fig)


# ==========================================================================
# docx helpers
# ==========================================================================
def style_font(style, size, bold=False, italic=False):
    style.font.name, style.font.size, style.font.bold, style.font.italic = FONT, Pt(size), bold, italic
    style.font.color.rgb = BLACK
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)


class Report:
    def __init__(self):
        self.doc = Document()
        s = self.doc.sections[0]
        s.page_height, s.page_width = Cm(29.7), Cm(21.0)
        s.left_margin = s.right_margin = Cm(2.3); s.top_margin = s.bottom_margin = Cm(2.2)
        st = self.doc.styles
        style_font(st["Normal"], 12)
        st["Normal"].paragraph_format.space_after = Pt(6)
        st["Normal"].paragraph_format.line_spacing = 1.1
        style_font(st["Title"], 16, bold=True)
        style_font(st["Heading 1"], 16, bold=True)
        style_font(st["Heading 2"], 14, bold=True)
        style_font(st["Heading 3"], 12, bold=True)
        style_font(st["List Bullet"], 12)
        for h in ("Heading 1", "Heading 2", "Heading 3"):
            st[h].paragraph_format.space_before = Pt(12 if h == "Heading 1" else 9)
            st[h].paragraph_format.space_after = Pt(5)
            st[h].paragraph_format.keep_with_next = True
        self.n_fig, self.n_tab = 0, 0
        self._page_numbers()
        self._tnr_bullets()

    def _tnr_bullets(self):
        """Bullet glyphs default to the Symbol font; use Times New Roman's own bullet."""
        numbering = self.doc.part.numbering_part.element
        for lvl in numbering.iter(qn("w:lvl")):
            fmt = lvl.find(qn("w:numFmt"))
            if fmt is not None and fmt.get(qn("w:val")) == "bullet":
                lvl.find(qn("w:lvlText")).set(qn("w:val"), "•")
                rpr = lvl.find(qn("w:rPr"))
                if rpr is None:
                    rpr = OxmlElement("w:rPr"); lvl.append(rpr)
                rf = rpr.find(qn("w:rFonts"))
                if rf is None:
                    rf = OxmlElement("w:rFonts"); rpr.append(rf)
                for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                    rf.set(qn(a), FONT)
                for a in ("w:hint",):
                    if rf.get(qn(a)) is not None:
                        del rf.attrib[qn(a)]

    def _page_numbers(self):
        p = self.doc.sections[0].footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(); run.font.name, run.font.size = FONT, Pt(10)
        for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if kind:
                el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
            else:
                el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text
            run._r.append(el)

    def h1(self, t): self.doc.add_heading(t, level=1)
    def h2(self, t): self.doc.add_heading(t, level=2)
    def h3(self, t): self.doc.add_heading(t, level=3)
    def page_break(self): self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def p(self, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, italic=False, bold_prefix=None):
        para = self.doc.add_paragraph(); para.alignment = align
        if bold_prefix:
            r = para.add_run(bold_prefix); r.bold = True
            if size: r.font.size = Pt(size)
        r = para.add_run(text); r.italic = italic
        if size: r.font.size = Pt(size)
        return para

    def bullets(self, items):
        for it in items:
            para = self.doc.add_paragraph(style="List Bullet"); para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            para.paragraph_format.space_after = Pt(2)
            if isinstance(it, tuple):
                para.add_run(it[0]).bold = True; para.add_run(it[1])
            else:
                para.add_run(it)

    def caption(self, label, text):
        para = self.doc.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_after = Pt(10)
        r = para.add_run(label + " "); r.bold = True; r.font.size = Pt(11)
        r = para.add_run(text); r.font.size = Pt(11)

    def figure(self, path, width_cm, text):
        para = self.doc.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True; para.paragraph_format.space_after = Pt(2)
        para.add_run().add_picture(path, width=Cm(width_cm))
        self.n_fig += 1; self.caption(f"Figure {self.n_fig}.", text)
        return self.n_fig

    def figure_pair(self, paths, width_cm, text):
        t = self.doc.add_table(rows=1, cols=len(paths)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        self._set_widths(t, [width_cm + 0.2] * len(paths))
        for c, pth in zip(t.rows[0].cells, paths):
            para = c.paragraphs[0]; para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.add_run().add_picture(pth, width=Cm(width_cm))
        self.n_fig += 1; self.caption(f"Figure {self.n_fig}.", text)
        return self.n_fig

    def table(self, df, label, text, widths=None, size=10, bold_rows=()):
        cap = self.doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.keep_with_next = True; cap.paragraph_format.space_after = Pt(3)
        r = cap.add_run(label + " "); r.bold = True; r.font.size = Pt(11)
        r = cap.add_run(text); r.font.size = Pt(11)
        t = self.doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, col in enumerate(df.columns):
            self._cell(t.rows[0].cells[j], str(col), size, bold=True, shade=True)
        trpr = t.rows[0]._tr.get_or_add_trPr(); hdr = OxmlElement("w:tblHeader"); hdr.set(qn("w:val"), "true")
        trpr.append(hdr)
        for i, row in enumerate(df.itertuples(index=False)):
            cells = t.add_row().cells
            for j, v in enumerate(row):
                self._cell(cells[j], "" if (isinstance(v, float) and np.isnan(v)) else str(v), size,
                           bold=i in bold_rows, left=(j == 0))
        self._set_widths(t, widths or [16.4 / len(df.columns)] * len(df.columns))
        for i, row in enumerate(t.rows):                     # keep the whole table on one page
            trpr = row._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true")
            trpr.append(cs)
            if i < len(t.rows) - 1:
                for c in row.cells:
                    for para in c.paragraphs:
                        para.paragraph_format.keep_with_next = True
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    @staticmethod
    def _set_widths(t, widths):
        """Fixed column widths, written both as the table grid (read by LibreOffice) and per cell (Word)."""
        t.autofit = False
        tblpr = t._tbl.tblPr
        layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); tblpr.append(layout)
        for col, w in zip(t.columns, widths):
            col.width = Cm(w)
        for row in t.rows:
            for c, w in zip(row.cells, widths):
                c.width = Cm(w)

    @staticmethod
    def _cell(cell, text, size, bold=False, shade=False, left=False):
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.LEFT if left else WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_after = Pt(0); para.paragraph_format.line_spacing = 1.0
        r = para.add_run(text); r.font.size = Pt(size); r.bold = bold
        if shade:
            shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "E6E6E6")
            cell._tc.get_or_add_tcPr().append(shd)

    def save(self, path):
        self.doc.save(path)


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def exact_pct(x, n, d=1):
    """Accuracy as % from the exact number of correct images out of n, rounded half up."""
    from decimal import Decimal, ROUND_HALF_UP
    value = Decimal(100 * round(x * n)) / Decimal(n)
    return str(value.quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def va(x, d=1):
    return exact_pct(x, 736, d)          # VAL has 736 images


def te(x, d=1):
    return exact_pct(x, 3669, d)         # TEST has 3669 images


def f3(x):
    return f"{x:.3f}"


# ==========================================================================
# Analysis numbers recomputed from the cached features
# ==========================================================================
def breed_analysis():
    classes = json.load(open("data/splits/classes.json"))
    df = pd.read_csv("data/splits/test.csv")
    is_cat = df.drop_duplicates("label").sort_values("label")["species"].eq("cat").to_numpy()
    out = {"dog_share_test": float((df["species"] == "dog").mean())}
    for name, method, k in (("backbone", "backbone", 3), ("all_handcrafted", "handcrafted", 15), ("all", "all", 15)):
        Xtr, ytr = load_features(method, "train"); Xte, yte = load_features(method, "test")
        a, b = standardize(Xtr, Xte)
        p = knn_predict(a, ytr, b, k=k, metric="cosine")
        cm = confusion_matrix(yte, p, 37)
        ok = yte == p
        res = {"acc": ok.mean(), "cats": ok[is_cat[yte]].mean(), "dogs": ok[~is_cat[yte]].mean(),
               "species": (is_cat[yte] == is_cat[p]).mean()}
        if name == "backbone":
            rec = np.diag(cm) / cm.sum(1)
            order = np.argsort(rec)
            res["worst"] = [(classes[i].replace("_", " "), rec[i]) for i in order[:5]]
            off = cm.copy(); np.fill_diagonal(off, 0)
            top = np.argsort(-off.ravel())[:5]
            res["confusions"] = [(classes[i].replace("_", " "), classes[j].replace("_", " "), int(off[i, j]))
                                 for i, j in zip(*np.unravel_index(top, off.shape))]
            res["n_perfect"] = int((rec == 1).sum())
        out[name] = res
    return out


# ==========================================================================
# The report
# ==========================================================================
def main():
    global DFONT
    DFONT = _tnr()
    os.makedirs(FIG_DIR, exist_ok=True)
    draw_pipeline(f"{FIG_DIR}/pipeline.png")
    draw_deit(f"{FIG_DIR}/deit_s.png")
    preprocessing_montage(f"{FIG_DIR}/preprocessing_steps.png")

    t11 = pd.read_csv(f"{R}/preprocessing/table_1_1_preprocessing.csv")
    t12 = pd.read_csv(f"{R}/knn/table_1_2_feature_sets.csv").set_index("feature_set")
    t13 = pd.read_csv(f"{R}/knn/table_1_3_knn_grid.csv")
    t14 = pd.read_csv(f"{R}/mrmr/table_1_4_mrmr.csv")
    t15 = pd.read_csv(f"{R}/table_1_5_cost.csv")
    vocab = pd.read_csv(f"{R}/bovw/vocab_selection.csv")
    kp = pd.read_csv(f"{R}/bovw/keypoint_stats.csv")
    sanity = pd.read_csv(f"{R}/sanity/shuffled_labels.csv")
    hc_time = pd.read_csv(f"{R}/handcrafted/extraction_time.csv")
    bb_time = pd.read_csv(f"{R}/backbone/extraction_time.csv")
    verify = json.load(open(f"{R}/data/dataset_verification.json"))
    split = json.load(open("data/splits/split_info.json"))
    an = breed_analysis()

    bb, al, hc, bv = t12.loc["backbone"], t12.loc["all"], t12.loc["all_handcrafted"], t12.loc["bovw"]
    m100 = t14[t14.k == 100].iloc[0]
    grid = t13.pivot_table(index="feature_set", columns=["distance", "K"], values="val_acc", sort=False)
    bb_k15_cos = grid.loc["backbone", ("cosine", 15)]
    se = lambda p_, n=736: np.sqrt(p_ * (1 - p_) / n)            # noqa: E731
    kp_mean = (kp.mean_keypoints * kp.images).sum() / kp.images.sum()
    tot = bb_time[bb_time.step == "TOTAL per image"].set_index("device").ms_per_image
    bb_gpu, bb_cpu = tot["cuda"], tot["cpu"]
    bovw_ms = t15[t15.setting.str.startswith("Method 3")].extraction_ms_per_image.iloc[0]

    rp = Report()
    d = rp.doc

    # ---------------------------------------------------------------- title
    for txt, size, bold in (("Ain Shams University, Faculty of Engineering, Mechatronics Engineering Department", 12, False),
                            ("CSE480: Machine Vision, Fall 2026", 12, False),
                            ("Milestone 1 Report", 16, True),
                            ("Features, mRMR Selection and Nearest-Neighbour Classification on Oxford-IIIT Pet", 14, True),
                            ("Team: see Section 8 (Individual contributions)   |   Repository tag: m1-final", 12, False)):
        para = d.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = para.add_run(txt); r.font.size = Pt(size); r.bold = bold

    # ---------------------------------------------------------------- 1 summary
    rp.h1("1. Summary")
    rp.p(f"We built and compared three feature-extraction methods for 37-breed classification on the Oxford-IIIT Pet "
         f"dataset: handcrafted descriptors implemented from scratch (colour statistics, LBP, GLCM, HOG and pooled HOG; "
         f"2,228 features), a frozen ImageNet-pretrained Vision Transformer (DeiT-Small; 384 features) and a SIFT "
         f"bag of visual words (100 words). Every feature set, their concatenation ALL (2,712 features) and mRMR-selected "
         f"subsets of ALL were classified with our own NumPy 1-NN and K-NN. All settings were chosen on VAL; TEST was "
         f"evaluated once per chosen setting.")
    summ = pd.DataFrame([
        ["Frozen DeiT-S backbone", 384, f"K={bb.knn_K}, {bb.knn_distance}", va(bb.val_acc_knn), te(bb.test_acc_knn), f"{bb.test_f1_knn:.3f}"],
        ["mRMR on ALL (k = 100)", 100, f"K={m100.knn_K}, {m100.knn_distance}", va(m100.val_acc), te(m100.test_acc), f"{m100.test_f1:.3f}"],
        ["ALL (concatenation)", 2712, f"K={al.knn_K}, {al.knn_distance}", va(al.val_acc_knn), te(al.test_acc_knn), f"{al.test_f1_knn:.3f}"],
        ["All handcrafted", 2228, f"K={hc.knn_K}, {hc.knn_distance}", va(hc.val_acc_knn), te(hc.test_acc_knn), f"{hc.test_f1_knn:.3f}"],
        ["Bag of visual words", 100, f"K={bv.knn_K}, {bv.knn_distance}", va(bv.val_acc_knn), te(bv.test_acc_knn), f"{bv.test_f1_knn:.3f}"],
    ], columns=["Feature set", "Features", "Chosen K-NN (on VAL)", "VAL acc. (%)", "TEST acc. (%)", "TEST macro-F1"])
    rp.n_tab += 1
    rp.table(summ, "Table A.", "Main results (chance level is 2.7 %).", widths=[4.4, 1.8, 3.4, 2.2, 2.3, 2.3], bold_rows=(0,))
    rp.p("Main findings.", italic=False).runs[0].bold = True
    rp.bullets([
        ("The pretrained embedding dominates. ", f"The frozen DeiT-S features reach {te(bb.test_acc_knn)} % TEST accuracy, "
         f"about 80 points above the best handcrafted set ({te(hc.test_acc_knn)} %) and the bag of visual words "
         f"({te(bv.test_acc_knn)} %). Handcrafted features at 64×64 capture coarse colour and texture, which barely "
         f"separates 37 fine-grained breeds."),
        ("Naive concatenation hurts. ", f"ALL scores {te(al.test_acc_knn)} % on TEST, far below the backbone alone. "
         f"After per-feature standardisation every column has equal weight, so 2,328 weak columns dominate the distance "
         f"over 384 strong ones."),
        ("mRMR repairs ALL. ", f"With k = 100, mRMR keeps only backbone dimensions (100 of 100) and recovers "
         f"{te(m100.test_acc)} % TEST accuracy with 27× fewer features than ALL."),
        ("Cosine distance gave the best setting ", "for every feature set on VAL; the margin is clear for the backbone, HOG and the concatenations and within noise for the weakest families."),
        ("Cost. ", f"The backbone is also the cheapest to extract on a GPU ({bb_gpu:.1f} ms per image; "
         f"{bb_cpu:.1f} ms on the CPU) versus "
         f"{hc_time.iloc[-1].ms_per_image:.1f} ms for all handcrafted descriptors. K-NN prediction costs well under 0.1 ms per image."),
    ])

    rp.h2("How to read this report")
    rmap = pd.DataFrame([
        ["2", "Dataset, splits, data provenance", "make_splits.py, verify_dataset.py", "data/splits/"],
        ["3.2", "Preprocessing study (Table 1.1)", "preprocessing.py, run_preprocessing.py, probe.py", "results/preprocessing/"],
        ["3.3", "Method 1: handcrafted descriptors", "handcrafted.py, extract_handcrafted.py", "features/handcrafted/"],
        ["3.4, 4", "Method 2: frozen DeiT-S", "backbone.py, extract_backbone.py", "features/backbone/"],
        ["3.5", "Method 3: bag of visual words", "bovw.py, extract_bovw.py", "features/bovw/"],
        ["3.6", "ALL + feature dictionary", "build_all.py", "features/all/"],
        ["3.7", "mRMR (Table 1.4)", "run_mrmr.py", "results/mrmr/"],
        ["3.8", "1-NN / K-NN (Tables 1.2, 1.3)", "knn.py, run_knn.py", "results/knn/"],
        ["6.7", "Cost (Table 1.5)", "make_cost_table.py", "results/table_1_5_cost.csv"],
    ], columns=["Section", "Topic", "Code (src/)", "Outputs"])
    rp.n_tab += 1
    rp.table(rmap, "Table B.", "Report map: where each part lives in the repository.", widths=[1.5, 5.3, 6.0, 4.2], size=9.5)
    rp.p("The complete pipeline runs with the commands listed in README.md (about 12 minutes on the machine in "
         "Section 5); notebooks/demo_table_1_3.ipynb reproduces Table 1.3 from the cached features in seconds; "
         "61 pytest tests cover every from-scratch function.")

    # ---------------------------------------------------------------- 2 data
    rp.h1("2. Data and Splits")
    rp.p(f"Oxford-IIIT Pet contains 7,349 colour photographs of 37 cat and dog breeds (12 cat, 25 dog), about 200 per "
         f"breed, at varying sizes, each with a breed label and a trimap. The official trainval list (3,680 images) was "
         f"split 80/20 into TRAIN and VAL, stratified by breed with seed {split['seed']}; the official test list is TEST.")
    rp.n_tab += 1
    rp.table(pd.DataFrame([["TRAIN", f"{split['n_train']:,}", "74–80", "80 % of official trainval"],
                           ["VAL", f"{split['n_val']:,}", "19–20", "20 % of official trainval"],
                           ["TEST", f"{split['n_test']:,}", "88–100", "official test list"]],
                          columns=["Split", "Images", "Per breed", "Source"]),
             "Table C.", "Split sizes (data/splits/split_info.json, split_counts_per_breed.csv).", widths=[2.5, 2.5, 2.5, 6])
    rp.p("Index files. Each split is a CSV (image name, label, breed, species, image path, trimap path) in "
         "data/splits/. Every script reads images in the row order of these files, so row i is the same image in "
         "every feature matrix; build_all.py and run_knn.py assert that the label vectors (and saved image IDs) are "
         "identical across methods before using them. The split is reproducible: re-running make_splits.py gives "
         "byte-identical files.")
    rp.p(f"Data provenance. The official server was too slow, so the JPEG files were taken from the Hugging Face copy "
         f"timm/oxford-iiit-pet, writing each image's original bytes unchanged; annotations and split lists come from "
         f"the official archive. src/verify_dataset.py checked that all {verify['images_in_csvs']:,} listed images exist "
         f"and compared {verify['compared']} images byte for byte with the official images.tar.gz: {verify['identical']} "
         f"identical, {len(verify['different'])} different.")

    # ---------------------------------------------------------------- 3 methods
    rp.h1("3. Methods")
    rp.h2("3.1 Pipeline overview")
    rp.figure(f"{FIG_DIR}/pipeline.png", 16.0, "Milestone 1 pipeline. Three independent feature extractors produce "
              "cached matrices; their concatenation ALL feeds mRMR; every feature set is standardised with TRAIN "
              "statistics and classified by the same 1-NN / K-NN.")

    rp.h2("3.2 Preprocessing (for the handcrafted descriptors)")
    rp.p("All steps are implemented from scratch in NumPy (src/preprocessing.py); only image I/O, resizing and the "
         "RGB→HSV/greyscale conversions use libraries. The pipeline order is resize → filter → contrast → normalise.")
    rp.bullets([
        ("Resizing: ", "bilinear to 128×128, 96×96 or 64×64 (aspect ratio not kept)."),
        ("Filtering: ", "mean (3×3, 5×5), Gaussian (σ = 1, 7×7 kernel) and median (3×3, 5×5), with our own "
         "reflect-padded convolution and sliding-window median."),
        ("Contrast: ", "histogram equalisation of the HSV V channel (hue preserved) and linear contrast stretching of "
         "the 2nd–98th percentile to 0–255, both from our own histogram and cumulative histogram."),
        ("Normalisation: ", "per-image z-score over all channels or per channel, clipped to ±2.5 σ and mapped back to 0–255."),
    ])
    rp.p("Protocol. Following the PDF, one step was changed at a time while the descriptor and the classifier were kept "
         "fixed; each stage kept the best setting by 1-NN VAL accuracy (Euclidean, TRAIN-standardised). The fixed "
         "descriptor (src/probe.py) is a reduced handcrafted descriptor taken from Families A and C: an 8-bin RGB "
         "histogram per channel, a 16-bin hue histogram and 9-bin gradient-orientation histograms on 16×16-pixel cells "
         "(184 features at 64×64). It was chosen because it is cheap to recompute for 16 configurations and every one "
         "of its parts reacts directly to filtering, contrast and normalisation. This is a simplification of the full "
         "descriptor set; the chosen configuration was then applied to all Method 1 descriptors. Final choice: "
         "64×64 → Gaussian σ = 1 → contrast stretching → per-image z-score.")

    rp.h2("3.3 Method 1: handcrafted descriptors")
    rp.p("Each family is a separate, tested function that takes the preprocessed 64×64 RGB image and returns a vector "
         "(src/handcrafted.py). No ready-made descriptor functions are used.")
    rp.n_tab += 1
    rp.table(pd.DataFrame([
        ["A: colour", "Mean, std, skewness, excess kurtosis per R, G, B, H, S, V (24); 16-bin histogram per RGB channel (48); 18-bin hue histogram, 20° bins (18)", 90],
        ["B: LBP", "Rotation-invariant uniform LBP, P = 8, R = 1 (bilinear sampling), 10 labels; histogram of the full image + a 4×4 grid of cells (17 × 10)", 170],
        ["B: GLCM", "16 grey levels, symmetric and normalised; distances 1, 2, 4 px × angles 0°, 45°, 90°, 135°; contrast, homogeneity, energy, correlation, entropy (12 × 5)", 60],
        ["C: HOG", "Central-difference gradients, 9 unsigned bins (votes split between neighbouring bins), 8×8-px cells, 2×2-cell blocks with stride 1, L2-Hys (7 × 7 blocks × 36)", 1764],
        ["C: pooled HOG", "Block-normalised cell histograms averaged over the blocks that contain each cell, then average-pooled over a 4×4 grid of regions (16 × 9)", 144],
    ], columns=["Family", "Computation and chosen parameters", "Features"]),
        "Table D.", "Handcrafted descriptors (features/handcrafted/feature_dictionary.json describes every column).",
        widths=[2.5, 12.3, 1.9], size=9.5)
    rp.p("Parameter choices aim for compact, standard settings at 64×64: 16 colour bins keep histograms stable with "
         "4,096 pixels; P = 8, R = 1 is the classic LBP neighbourhood and the uniform rotation-invariant mapping keeps "
         "10 bins; three GLCM distances over four angles capture texture at several scales without favouring one "
         "direction; 8-px HOG cells with 2×2 blocks are the Dalal–Triggs defaults scaled to the image. Pooled HOG "
         "gives a 12× smaller gradient descriptor that is less sensitive to exact position.")

    rp.h2("3.4 Method 2: frozen pretrained Vision Transformer")
    rp.p("We use DeiT-Small with 16×16 patches (timm weights deit_small_patch16_224.fb_in1k, ImageNet-1k, torch "
         "2.14.1, timm 1.0.31) as a frozen feature extractor (src/backbone.py). Each original image is converted to RGB, "
         "resized to 224×224 with bicubic interpolation (the interpolation these weights were trained with; aspect "
         "ratio not kept, so no part of the pet is cropped away), scaled to 0–1 and normalised with the ImageNet mean "
         "(0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225), which are the statistics these weights "
         "expect. The classification head is removed and the 384-D CLS token after the final LayerNorm is the image "
         "vector. The network runs in eval mode under torch.inference_mode with every parameter frozen; the vectors "
         "were computed once in full fp32 precision and cached to features/backbone/. DeiT-S was preferred over "
         "ViT-B/16 because it is four times smaller (22 M vs 86 M parameters), uses exactly the ImageNet normalisation "
         "required by the project, and its 384-D output keeps the ALL matrix compact.")

    rp.h2("3.5 Method 3: bag of visual words")
    rp.p(f"Each original image is resized to 224×224 (bicubic) and converted to greyscale; OpenCV SIFT with default "
         f"settings detects keypoints and computes 128-D descriptors (src/bovw.py). Every image has keypoints (mean "
         f"{kp_mean:.0f} per image, minimum {kp.min_keypoints.min()}). The visual vocabulary is built "
         f"with k-means (scikit-learn, k-means++ initialisation with n_init = 1, at most 1,000 Lloyd iterations, "
         f"all runs converged, seed 42, run single-threaded so that it is "
         f"bit-reproducible) on at most 200 random descriptors per TRAIN image, {545461:,} descriptors in total; VAL and "
         f"TEST descriptors never enter the vocabulary. Every descriptor of an image is assigned to its nearest word "
         f"and the word histogram is L1-normalised. The vocabulary size was chosen on VAL from {{100, 200, 500}} by "
         f"1-NN accuracy, the same criterion as everywhere else (Table E, Section 6.3); k = 100 was selected.")

    rp.h2("3.6 Feature matrices, ALL and the feature dictionary")
    rp.p("Each method saves X_{train,val,test}.npy (images × features, float32), the labels y_{split}.npy and, for "
         "Methods 2 and 3, the image IDs in row order. ALL concatenates the methods column by column in the order "
         "handcrafted | backbone | bag of visual words (2,228 + 384 + 100 = 2,712 columns) after checking that labels "
         "and IDs agree (src/build_all.py). Each folder holds families.json (column range of every family) and "
         "feature_dictionary.json with the schema below; in ALL the entries of the three methods are merged and "
         "re-indexed from 0 to 2,711.")
    rp.bullets([
        ("Top level: ", "method, n_features, families (name → [start, end)), features (one entry per column) and, "
         "where relevant, method-level settings (network for Method 2; sift and vocabulary for Method 3; order for ALL)."),
        ("Per column: ", "index, name (e.g. hog_blk3_4_c01_o5, vit_dim145, bovw_word042), method, family, "
         "computation (how the value is computed), preprocessing, resolution."),
    ])
    rp.p(f"Extraction time per image is recorded by each extraction script (Table 1.5): "
         f"{hc_time.iloc[-1].ms_per_image:.2f} ms for all handcrafted descriptors including preprocessing, "
         f"{bb_gpu:.2f} ms for the backbone on the GPU and {bovw_ms:.2f} ms for the bag of visual words.")

    rp.h2("3.7 Feature selection with mRMR")
    rp.p("We use mrmr_classif from the mrmr-selection package, version 0.2.8 (src/run_mrmr.py). Reading the installed "
         "source: relevance is the ANOVA F-statistic between each feature and the class label; redundancy is the "
         "absolute Pearson correlation between a candidate and each already-selected feature (floored at 0.001), "
         "averaged over the selected features; the two are combined as a ratio, score = F / mean |r| (the FCQ "
         "variant), not as a difference. The selection is greedy: the first feature is the one with the highest F, "
         "then each step adds the candidate with the best score. The selector is fitted on TRAIN of ALL only, "
         "separately for k = 20, 50 and 100 (to time each run). The original values of the selected columns are then "
         "standardised with TRAIN statistics and classified with the K-NN setting chosen for ALL in Table 1.3; k is "
         "chosen on VAL.")

    rp.h2("3.8 Nearest-neighbour classifiers")
    rp.p("1-NN and K-NN are implemented with NumPy only (src/knn.py). Every feature is standardised with the TRAIN "
         "mean and standard deviation (a constant feature keeps standard deviation 1). Distances are vectorised with "
         "one matrix product per batch of 256 query images: Euclidean via |q − t|² = |q|² + |t|² − 2 q·t, cosine as "
         "1 − q·t / (|q| |t|). 1-NN returns the label of the closest TRAIN image under the Euclidean distance. K-NN takes "
         "a uniform majority vote over the K nearest TRAIN images; a tie between classes is broken by the nearest "
         "neighbour among the tied classes. For each feature set a grid over K in {3, 5, 9, 15} × {Euclidean, cosine} is "
         "scored on VAL; the best setting (ties: smaller K, then Euclidean) is evaluated once on TEST. Accuracy, "
         "macro-F1 (mean of per-class F1 over the 37 classes) and confusion matrices are computed with our own code.")

    # ---------------------------------------------------------------- 4 architecture
    rp.h1("4. Network Architecture")
    rp.p(f"Milestone 1 uses one network, the frozen DeiT-S backbone of Method 2 (Figure {rp.n_fig + 1}). Nothing is trained or "
         "fine-tuned and no new head is attached: the network is used purely as a fixed function from an image to "
         "a 384-D vector.")
    rp.figure(f"{FIG_DIR}/deit_s.png", 16.0, "DeiT-S block diagram with input and output sizes. All blocks are "
              "pretrained on ImageNet-1k and frozen; the classification head is removed.")
    rp.n_tab += 1
    rp.table(pd.DataFrame([
        ["Patch embedding", "3×224×224 → 196×384", "Conv 16×16, stride 16", "pretrained, frozen"],
        ["CLS token + position embedding", "→ 197×384", "learned vectors", "pretrained, frozen"],
        ["12 transformer blocks", "197×384 → 197×384", "LN, 6-head self-attention, LN, MLP 384→1536→384, residuals", "pretrained, frozen"],
        ["Final LayerNorm", "197×384", "", "pretrained, frozen"],
        ["Output (our feature)", "CLS token: 384", "first token", "—"],
        ["Classification head", "384 → 1000", "Linear", "removed"],
    ], columns=["Component", "Size", "Operation", "Status"]),
        "Table F.", f"DeiT-S components; {int(bb_time.n_parameters.iloc[0]):,} parameters in total, all pretrained and frozen.",
        widths=[4.2, 3.6, 6.0, 3.0], size=9.5)

    # ---------------------------------------------------------------- 5 protocol
    rp.h1("5. Protocol")
    rp.n_tab += 1
    rp.table(pd.DataFrame([
        ["TRAIN", "Standardisation statistics, visual vocabulary (k-means), mRMR selector, K-NN reference set"],
        ["VAL", "Preprocessing configuration, vocabulary size, K and distance per feature set, mRMR k"],
        ["TEST", "One evaluation per chosen setting; never used for a decision"],
    ], columns=["Split", "Used for"]), "Table G.", "What was fitted or chosen on which split.", widths=[2.5, 14])
    rp.bullets([
        ("Seeds: ", "split 42; descriptor subsample and k-means 42 (single-threaded, bit-reproducible); shuffled-label "
         "control seeds 0–4. Every other step is deterministic: re-running the pipeline reproduced the backbone and "
         "bag-of-words features and the vocabulary bit for bit."),
        ("Hardware and software: ", "Intel Core i7-13650HX (14 cores, 20 threads), NVIDIA RTX 5070 Laptop GPU (8 GB), "
         "31 GB RAM, Ubuntu Linux, Python 3.12.3, NumPy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, OpenCV 5.1.0, "
         "PyTorch 2.14.1 (CUDA 13.0), timm 1.0.31, mrmr-selection 0.2.8."),
        ("Time budget: ", "the full pipeline (preprocessing study, three extractions, ALL, K-NN, mRMR, cost table) "
         "takes about 12 minutes; all reported timings come from one run on this machine, plugged in, in "
         "performance mode, with no other load."),
        ("Timing conditions: ", "JPEG decoding is excluded for every method. Handcrafted times are per image on one "
         "CPU process. Backbone GPU time uses batches of 64 real images with CUDA synchronisation; CPU time uses "
         "batches of 32; a warm-up batch is excluded on both devices. K-NN and mRMR prediction times are the median of 5 runs over batches "
         "of 256 queries and exclude standardisation; mRMR uses all cores; k-means uses one thread."),
        ("Sanity check: ", "with shuffled TRAIN labels, 1-NN VAL accuracy falls to chance for every feature set, "
         "confirming that features and labels are correctly aligned (Section 6.5)."),
    ])

    # ---------------------------------------------------------------- 6 results
    rp.h1("6. Results")
    rp.p(f"Accuracies on VAL are based on 736 images, so one image equals 0.14 percentage points and the binomial "
         f"standard error is about ±{pct(se(0.11))} points at 11 % and ±{pct(se(0.9))} at 90 %. Differences of a few "
         f"images are therefore within noise, and we say so where it matters.")

    rp.h2("6.1 Preprocessing (Table 1.1)")
    t = t11.drop_duplicates("config", keep="first")
    t = t[["stage", "config", "n_features", "val_acc", "total_ms_per_image", "chosen_in_stage"]].copy()
    t["val_acc"] = t.val_acc.map(lambda x: va(x, 2))
    t["chosen_in_stage"] = t.chosen_in_stage.map({True: "yes", False: ""})
    t.columns = ["Stage", "Configuration", "Features", "1-NN VAL acc. (%)", "ms / image", "Kept"]
    rp.table(t, "Table 1.1.", "Preprocessing study: one change at a time, fixed probe descriptor, 1-NN on VAL.",
             widths=[2.2, 6.6, 1.8, 2.8, 2.0, 1.2], size=9.5)
    rp.figure(f"{R}/preprocessing/fig_val_accuracy.png", 11.5, "1-NN VAL accuracy for each preprocessing change "
              "(dashed line: baseline 128×128, resize only).")
    base, s64 = t11.iloc[0].val_acc, t11[(t11.config == "size64")].val_acc.iloc[0]
    fin = t11[t11.chosen_in_stage].val_acc.iloc[-1]
    rp.p(f"Resizing is the only change clearly beyond noise: 128×128 → 64×64 raised VAL accuracy from {va(base, 2)} % "
         f"to {va(s64, 2)} % (+{round((s64 - base) * 736)} images) while cutting the descriptor from 616 to 184 features "
         f"and the time per image by a factor of 2.7. Coarser images average out fur texture, pose and background clutter "
         f"that vary strongly within a breed. The later stages each moved accuracy by only 1–2 images "
         f"(Gaussian +2, stretch +2, z-score +1), which is far inside the ±8-image standard error; we kept them because "
         f"the protocol keeps the best VAL setting, but we do not claim they help. The per-channel z-score was "
         f"clearly worse (−11 images relative to no normalisation): equalising the three channels removes coat colour, a real cue. "
         f"Final configuration: {va(fin, 2)} % VAL. Because the stages were optimised greedily in a fixed order, a "
         f"different order could have selected a different combination of these near-equivalent options.")
    rp.figure(f"{R}/preprocessing/fig_examples_final.png", 15.5, "Two TRAIN images before and after the final "
              "preprocessing, with their RGB histograms. All other steps have the same figure in results/preprocessing/.")
    rp.figure(f"{FIG_DIR}/preprocessing_steps.png", 15.5, "Every preprocessing step on the same TRAIN image "
              "(each step applied at 128×128 for visibility; the pipeline itself uses 64×64): top-left the input and its histogram, then the result and "
              "histogram after each step on its own (mean 3/5, Gaussian, median 3/5, equalisation, stretching, "
              "z-score, per-channel z-score). Full two-image versions are in results/preprocessing/.")
    rp.p("The histograms show what each step does: the Gaussian blur smooths edges; stretching spreads the occupied range over "
         "0–255, so some output levels stay empty (the comb-like pattern); the z-score with clipping at ±2.5 σ moves every image to the same mean and spread, which removes "
         "global brightness differences between photographs.")

    rp.h2("6.2 What the descriptors capture")
    rp.figure(f"{R}/handcrafted/fig_color_histograms.png", 13.0, "Colour features for four breeds: RGB histograms "
              "(16 bins) and hue histograms (18 bins).")
    rp.p("The colour histograms differ mainly by background and illumination rather than by breed: two cats of "
         "different breeds can have nearly identical hue histograms if they sit on similar backgrounds. This explains "
         "why colour alone reaches only about 10 % on VAL.")
    rp.figure(f"{R}/handcrafted/fig_lbp_histograms.png", 12.5, "LBP label images and full-image LBP histograms "
              "(labels 0–8 uniform, 9 non-uniform).")
    rp.p("Most pixels fall into a few uniform patterns (flat areas, edges, corners); fur, grass and fabric produce "
         "similar distributions, so the histograms vary little between breeds. The 4×4 grid adds coarse spatial "
         "layout, which helps only slightly because pets appear at different positions.")
    rp.figure(f"{R}/handcrafted/fig_glcm_stats.png", 16.5, "Example GLCM (d = 1, 0°) and the five GLCM statistics "
              "versus distance, averaged over angles, for four breeds.")
    rp.p("Contrast grows and correlation falls with distance for every image, as expected for natural textures. The "
         "curves differ in level more than in shape, so GLCM statistics separate smooth from busy images but carry "
         "little breed-specific information; GLCM is the weakest family (Table 1.2).")
    rp.figure(f"{R}/handcrafted/fig_hog_lbp_visualisation.png", 10.0, "HOG glyphs (dominant edge directions per "
              "8×8 cell) and LBP label images.")
    rp.p("HOG captures the outline of head, ears and body, the most shape-related cue among the handcrafted families, "
         "which is why HOG improves most with K-NN and cosine distance (Table 1.3). At 64×64 the 8×8 grid is too "
         "coarse for fine details such as eye shape or fur pattern.")
    rp.figure(f"{R}/bovw/fig_keypoints.png", 12.0, "SIFT keypoints (circle = scale, line = orientation) and the "
              "100-word histograms of the same images.")
    rp.p("Many keypoints fall on the background (grass, fences, furniture) and on artificial edges such as the "
         "letterbox borders in the last example; these contribute visual words unrelated to the breed. With about 330 "
         "descriptors per image the histograms are also sparse, which limits the bag of visual words.")

    rp.h2("6.3 Choice of the vocabulary size")
    v = vocab[["vocab_size", "val_acc_1nn", "val_correct", "kmeans_fit_s", "kmeans_iterations", "train_hist_zero_fraction"]].copy()
    v["val_acc_1nn"] = v.val_acc_1nn.map(lambda x: va(x, 2))
    v["train_hist_zero_fraction"] = (v.train_hist_zero_fraction * 100).map("{:.1f}".format)
    v.columns = ["Words k", "1-NN VAL acc. (%)", "Correct / 736", "k-means fit (s)", "Iterations", "Empty bins (%)"]
    rp.n_tab += 1
    rp.table(v, "Table E.", "Vocabulary size chosen on VAL (results/bovw/vocab_selection.csv).", widths=[2, 3, 2.5, 2.5, 2.2, 2.5])
    rp.p(f"Accuracy falls as the vocabulary grows. k = 100 and k = 200 differ by 7 images, about one standard error, so "
         f"they are statistically close; k = 500 is clearly worse. With about 330 descriptors spread over 500 words, "
         f"{v.iloc[2, 5]} % of the histogram bins are empty and most others hold one or two counts, so two images of the "
         f"same breed share few words and the distance is dominated by quantisation noise. k = 100 is also the cheapest "
         f"to fit and to assign.")

    rp.h2("6.4 Feature sets and K-NN (Tables 1.2 and 1.3)")
    order = ["color", "lbp", "glcm", "hog", "pooled_hog", "all_handcrafted", "backbone", "bovw", "all"]
    t = t12.loc[order].reset_index()
    tt = pd.DataFrame({"Feature set": t.feature_set, "Feat.": t.n_features,
                       "1-NN VAL": t.val_acc_1nn.map(va), "1-NN VAL F1": t.val_f1_1nn.map(f3),
                       "1-NN TEST": t.test_acc_1nn.map(te), "1-NN TEST F1": t.test_f1_1nn.map(f3),
                       "K-NN (K, dist.)": [f"{k}, {m[:3]}" for k, m in zip(t.knn_K, t.knn_distance)],
                       "K-NN VAL": t.val_acc_knn.map(va), "K-NN VAL F1": t.val_f1_knn.map(f3),
                       "K-NN TEST": t.test_acc_knn.map(te), "K-NN TEST F1": t.test_f1_knn.map(f3)})
    rp.table(tt, "Table 1.2.", "Feature sets: feature count, 1-NN and tuned K-NN accuracy (%) and macro-F1 on VAL and TEST.",
             widths=[2.3, 1.1, 1.3, 1.5, 1.3, 1.5, 1.6, 1.3, 1.5, 1.3, 1.7], size=8.5, bold_rows=(6,))
    rp.p(f"The backbone is in a different league: {va(bb.val_acc_1nn)} % with 1-NN, which has no settings, so the "
         f"difference comes from the features alone. Every handcrafted family scores 4–9 % on TEST (chance 2.7 %); "
         f"combining them helps (all handcrafted {te(hc.test_acc_knn)} %), as does the bag of visual words with "
         f"K-NN ({te(bv.test_acc_knn)} %). Macro-F1 tracks accuracy closely because the classes are balanced. "
         f"VAL accuracy is consistently higher than TEST, also for 1-NN (all handcrafted {va(hc.val_acc_1nn)} vs "
         f"{te(hc.test_acc_1nn)} %). Since 1-NN has no settings this is not tuning bias; a likely reason is that VAL "
         f"is a random part of the official trainval list, so near-duplicate photographs of the same animal or scene "
         f"can appear in both TRAIN and VAL, which low-level features exploit. VAL is therefore somewhat optimistic, "
         f"and TEST is the number to quote.")
    g = t13.pivot_table(index="feature_set", columns=["distance", "K"], values="val_acc", sort=False).loc[order]
    gt = pd.DataFrame({"Feature set": order})
    for dist in ("euclidean", "cosine"):
        for k in (3, 5, 9, 15):
            gt[f"{'Euc' if dist == 'euclidean' else 'Cos'} K={k}"] = [va(x) for x in g[(dist, k)]]
    ch = t13[t13.chosen].set_index("feature_set").loc[order]
    gt["Chosen"] = [f"{k}, {m[:3]}" for k, m in zip(ch.K, ch.distance)]
    gt["TEST"] = [te(x) for x in ch.test_acc]
    rp.table(gt, "Table 1.3.", "K-NN grid: VAL accuracy (%) for every K and distance, the chosen setting and its "
             "single TEST evaluation.", widths=[2.6] + [1.3] * 8 + [1.6, 1.3], size=8.5)
    rp.figure(f"{R}/knn/fig_val_acc_vs_k.png", 16.0, "VAL accuracy versus K for every feature set (stars: 1-NN). "
              "Each panel has its own y-axis; for the handcrafted sets the whole range is only a few images.")
    rp.p(f"Cosine was selected for all nine feature sets. The advantage is clear where it is large compared with the "
         f"noise: for the backbone cosine beats Euclidean at every K by 14–25 images, and the same holds for HOG, all "
         f"handcrafted and ALL. After standardisation, cosine compares the direction of the vectors and ignores their "
         f"length, which mostly reflects overall activation or contrast energy rather than the breed; in high "
         f"dimensions Euclidean distances also concentrate and a few 'hub' images become the nearest neighbour of "
         f"many queries. For colour, GLCM and pooled HOG the best cosine and the best Euclidean setting differ by only 1–3 images, so the choice there is "
         f"within noise. The backbone prefers a small K (its neighbourhoods are clean), whereas noisy feature sets "
         f"benefit from averaging over K = 15; several sets peak at K = 15, the edge of the grid fixed by the PDF, so "
         f"a larger K might help them slightly.")
    bb_cm, all_cm = an["backbone"], an["all"]
    rp.figure_pair([f"{R}/knn/fig_confusion_backbone.png", f"{R}/knn/fig_confusion_all.png"], 8.2,
                   "TEST confusion matrices (row-normalised) for the chosen settings of the backbone (left) and ALL "
                   "(right). The other seven are in results/knn/.")
    conf = "; ".join(f"{a} → {b} ({n})" for a, b, n in bb_cm["confusions"][:4])
    rp.p(f"The backbone's errors concentrate on visually similar pairs: {conf}. It identifies the species (cat vs dog) "
         f"correctly for {pct(bb_cm['species'])} % of TEST images, and {bb_cm['n_perfect']} breeds are recognised "
         f"perfectly; cats are harder ({pct(bb_cm['cats'])} %) than dogs ({pct(bb_cm['dogs'])} %) because several cat "
         f"breeds differ only in coat pattern or colour shade. ALL shows the same structure with much more spread. "
         f"For comparison, the handcrafted features get the species right for only {pct(an['all_handcrafted']['species'])} % "
         f"of images, barely above always answering 'dog' ({pct(an['dog_share_test'])} %).")

    rp.h2("6.5 Label-alignment sanity check")
    s = sanity.set_index("feature_set").loc[order].reset_index()
    st_ = pd.DataFrame({"Feature set": s.feature_set, "True labels (%)": s.val_acc_true_labels.map(va),
                        "Shuffled, mean of 5 (%)": (s.val_acc_shuffled_mean * 100).round(1),
                        "Shuffled, max (%)": (s.val_acc_shuffled_max * 100).round(1)})
    rp.n_tab += 1
    rp.table(st_, "Table H.", "1-NN VAL accuracy with true and with randomly shuffled TRAIN labels "
             "(results/sanity/shuffled_labels.csv; chance 2.7 %).", widths=[3.5, 3, 3.6, 3], size=9.5)
    rp.p("With shuffled TRAIN labels every feature set drops to chance level. This label-alignment sanity check shows "
         "that the accuracies come from the pairing of features with their own labels (no row misalignment between "
         "methods, no label information leaking into the features). It cannot detect near-duplicate images shared by "
         "TRAIN and VAL, which remain a possible, untested explanation of the VAL–TEST gap (Section 6.4).")

    rp.h2("6.6 mRMR feature selection (Table 1.4)")
    m = t14.copy()
    mt = pd.DataFrame({"k": m.k, "K-NN (Table 1.3)": [f"K={a}, {b}" for a, b in zip(m.knn_K, m.knn_distance)],
                       "VAL acc. (%)": m.val_acc.map(va), "VAL F1": m.val_f1.map(f3),
                       "TEST acc. (%)": m.test_acc.map(te), "TEST F1": m.test_f1.map(f3),
                       "Selection (s)": m.selection_s,
                       "Selected (hand / backbone / BoVW)": [f"{a} / {b} / {c}" for a, b, c in zip(m.n_handcrafted, m.n_backbone, m.n_bovw)],
                       "Chosen": m.chosen.map({True: "yes", False: ""})})
    rp.table(mt, "Table 1.4.", "mRMR on ALL for each k, classified with the K-NN setting chosen for ALL.",
             widths=[1.0, 2.6, 1.6, 1.3, 1.7, 1.3, 1.7, 3.4, 1.4], size=9)
    rp.figure(f"{R}/mrmr/fig_val_acc_vs_k.png", 9.5, "VAL accuracy versus the number of selected features k "
              "(dashed: ALL with all 2,712 features).")
    rp.p(f"mRMR selected only backbone dimensions for every k. On TRAIN, all 384 backbone features have a higher "
         f"F-statistic than the best handcrafted or bag-of-words feature, and the backbone dimensions are only weakly "
         f"correlated with each other, so the redundancy penalty never lets a weaker feature win. The 20- and "
         f"50-feature selections are exactly the first 20 and 50 of the 100-feature selection, as expected from a "
         f"greedy method. Accuracy rises with k and k = 100 is chosen on VAL ({va(m100.val_acc)} %); since it is the "
         f"largest k allowed, more features might help further. The selected subset improves ALL from "
         f"{va(al.val_acc_knn)} to {va(m100.val_acc)} % on VAL with 27× fewer features, and comes close to the "
         f"full backbone with the same K-NN setting (K = 15, cosine: {va(bb_k15_cos)} % on VAL). Selection takes "
         f"{m.selection_s.min():.1f}–{m.selection_s.max():.1f} s and prediction on 100 features is about six times "
         f"faster than on ALL.")

    rp.h2("6.7 Cost (Table 1.5)")
    c = t15.copy()
    scope = {"feature matrix, all 3 splits": "all splits", "TRAIN matrix (selected columns)": "TRAIN (k cols)",
             "TRAIN matrix": "TRAIN"}
    ct = pd.DataFrame({"Part": c.component, "Setting": c.setting, "Device": c.device,
                       "Extract ms/img": c.extraction_ms_per_image.map(lambda x: "" if pd.isna(x) else f"{x:.2f}"),
                       "One-off s": c.one_off_s.map(lambda x: "" if pd.isna(x) else f"{x:.1f}"),
                       "Predict ms/img": c.prediction_ms_per_image.map(lambda x: "" if pd.isna(x) else f"{x:.3f}"),
                       "MiB": c.memory_MB, "Memory of": c.memory_scope.map(scope)})
    rp.table(ct, "Table 1.5.", "Cost of each method, mRMR at each k and K-NN at each K on ALL (one-off: k-means fit or mRMR "
             "selection time). Hardware for every "
             "row: Intel i7-13650HX, NVIDIA RTX 5070 Laptop (cuda rows), Linux, Python 3.12.3.",
             widths=[1.7, 5.6, 1.3, 1.6, 1.4, 1.6, 1.4, 1.8], size=8.5)
    rp.p("Feature extraction dominates the cost; classification is almost free at this dataset size (2,944 TRAIN "
         "images). On the GPU the backbone is the fastest extractor and by far the most accurate; on the CPU it is "
         "about four times slower than the handcrafted pipeline but still only 20 ms per image. The bag of visual "
         "words adds a one-off k-means cost of about a minute. mRMR needs 6–19 s once and makes prediction cheaper. "
         "Memory is small throughout: the largest matrix, ALL, needs 30 MB for TRAIN.")

    # ---------------------------------------------------------------- 7 discussion
    rp.h1("7. Discussion")
    rp.h3("What worked and why")
    rp.p("Transfer learning from ImageNet worked best by far. Its features were learned from millions of labelled "
         "images to separate object categories, including many dog breeds, so a frozen network already maps images of "
         "the same breed close together; even 1-NN reaches about 90 %. Cosine distance and a small K (3) add about 2 points. "
         "mRMR is effective as a filter: it found the informative block of ALL without being told which method it came "
         "from.")
    rp.h3("What did not work and why")
    rp.p("Handcrafted descriptors and the bag of visual words reach only 9–10 % on TEST. Breeds differ in fine shape "
         "and fur details that do not survive downscaling to 64×64, while colour, texture and gradient statistics "
         "are dominated by background, pose and lighting, which vary more within a breed than between breeds. The "
         "bag of visual words ignores where words occur and is diluted by background keypoints. Concatenating "
         "everything into ALL was harmful: standardisation gives each of the 2,712 columns the same influence on the "
         "distance, so the 2,328 weak columns (1,764 of them HOG) bury the 384 informative ones.")
    rp.h3("Accuracy versus cost")
    rp.p("The most accurate representation is also cheap: 3 ms per image on a GPU, 384 numbers per image and a "
         "sub-millisecond classifier. The handcrafted pipeline on the CPU (4.7 ms) is about as fast as the backbone on "
         "the GPU but roughly nine times less accurate. For deployment without a GPU the backbone still costs only about 20 ms per image.")
    rp.h3("Limitations")
    rp.bullets([
        "A single fixed split: differences of a few VAL images (one image = 0.14 %) are not significant, and VAL appears optimistic compared with TEST.",
        "Table 1.1 used a reduced handcrafted probe descriptor and greedy, fixed-order stages.",
        "Several choices sit at the edge of the grids fixed by the project (K = 15, mRMR k = 100).",
        "Images are resized without keeping the aspect ratio, and timings exclude JPEG decoding.",
    ])

    # ---------------------------------------------------------------- 8 contributions
    rp.h1("8. Individual Contributions")
    rp.n_tab += 1
    rp.table(pd.DataFrame([
        ["[Name] (Ahmed124327)", "Data splits; preprocessing study (Table 1.1); Method 1 handcrafted descriptors and their figures; section 7 K-NN (Tables 1.2, 1.3, confusion matrices)"],
        ["[Name] (KenzoAhmed)", "Method 2 frozen DeiT-S; Method 3 bag of visual words; dataset verification and leakage control; section 5 ALL; section 6 mRMR (Table 1.4); Table 1.5; final timing run; demo notebook; README; report"],
        ["[Name] (behiry)", "Repository owner; review and merging of pull requests; [to be completed]"],
        ["[Name]", "[to be completed]"],
        ["[Name]", "[to be completed]"],
    ], columns=["Member", "Contribution"]), "Table I.", "Individual contributions per member (names to be completed by the team).",
        widths=[4.0, 12.7], size=10)

    os.makedirs("report", exist_ok=True)
    rp.save("report/M1_report.docx")
    print("saved report/M1_report.docx")


if __name__ == "__main__":
    main()
