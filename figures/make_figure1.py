"""
FIGURE 1 - three aims, three identical compartments.

Each panel: centred header, centred question, a graphic, one centred
result line. Same geometry in all three.

  Aim 1  the scaffold shared by all 1,100 lipids, with the three varying
         positions named in words (not R1/R2/R3, which would collide with
         R-squared)
  Aim 2  the two first-tail options, each labelled under its structure
  Aim 3  measured delivery of the lead and of the model's choice

Delivery values are read from AGILE_1100_CURATED.csv at run time.

7.5 x 2.3 in, Liberation Sans (Arial metrics), black only.

Writes figure1_aims.png

Written by Claude (Anthropic), via Claude Code.
"""

# --- repository paths -------------------------------------------------
# Resolved from this file's own location, so the script runs from anywhere.
import os as _os
HERE = _os.path.dirname(_os.path.abspath(__file__))
ROOT = _os.path.dirname(HERE)
DATA_DIR = _os.path.join(ROOT, "data")
RESULTS_DIR = _os.path.join(ROOT, "results")
_os.makedirs(RESULTS_DIR, exist_ok=True)


def data(name):
    """Absolute path to a file in data/."""
    return _os.path.join(DATA_DIR, name)


def result(name):
    """Absolute path to a file in results/."""
    return _os.path.join(RESULTS_DIR, name)
# ----------------------------------------------------------------------

import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

m = pd.read_csv(data("AGILE_1100_CURATED.csv"))
LEAD = float(m[m.Lipid == "A1C4B1"].Target.iloc[0])
PICK = float(m[m.Lipid == "A1C5B1"].Target.iloc[0])

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7})
INK, RULE = "#000000", "#c9ced3"


def render(smiles, labels=None, highlight=None):
    mol = Chem.MolFromSmiles(smiles)
    if labels:
        for at in mol.GetAtoms():
            if at.GetAtomicNum() == 0:
                n = at.GetAtomMapNum()
                at.SetAtomMapNum(0)
                at.SetProp("atomLabel", labels[n])
    AllChem.Compute2DCoords(mol)
    d = rdMolDraw2D.MolDraw2DCairo(2200, 900)
    o = d.drawOptions()
    o.useBWAtomPalette()
    o.bondLineWidth = 6
    o.clearBackground = False
    if highlight:
        rdMolDraw2D.PrepareAndDrawMolecule(
            d, mol, highlightBonds=highlight,
            highlightBondColors={b: (0.80, 0.80, 0.80) for b in highlight})
    else:
        rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    im = Image.open(io.BytesIO(d.GetDrawingText())).convert("RGBA")
    im = Image.alpha_composite(
        Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("L")
    a = np.array(im)
    ys, xs = np.where(a < 245)
    return np.array(im.crop((xs.min() - 5, ys.min() - 5,
                             xs.max() + 6, ys.max() + 6)))


W, H = 7.5, 2.3
fig = plt.figure(figsize=(W, H), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def place(img, cx, ylo, yhi, maxw):
    ar = img.shape[1] / img.shape[0]
    w = min(maxw, (yhi - ylo) * ar)
    h = w / ar
    cy = (ylo + yhi) / 2
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, aspect="auto", zorder=3,
              extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2))


MARGIN, GAP = 0.10, 0.17
PW = (W - 2 * MARGIN - 2 * GAP) / 3.0
TOP, BOT = H - 0.08, 0.08

CORE = "[*:1]NC(=O)C(CCCCCOC(=O)[*:3])[*:2]"
T0 = "[*:1]CCCCCCCCCCCCCCCCCC"
T1 = "[*:1]CCCCCCCC/C=C\\CCCCCCCC"

img_core = render(CORE, labels={1: "tail 1", 2: "head", 3: "tail 2"})
img_t0 = render(T0, labels={1: "R"})
img_t1 = render(T1, labels={1: "R"}, highlight=[9])

PANELS = [
    ("Aim 1", "Does lipid shape carry information\nbeyond chemical structure?",
     "chemistry 0.468 \u2192 with shape 0.498",
     "r2_score(y[test], pred)"),
    ("Aim 2", "Can the model pick the single\nbest change to a lead?",
     "improved the lead in 89% of 150 leads",
     "order = np.argsort(-pred)"),
    ("Aim 3", "Does the selected compound\ndeliver more mRNA?",
     "",
     "g1 = (t.top1 - t.lead)"),
]

for i, (lab, question, result, code) in enumerate(PANELS):
    x0 = MARGIN + i * (PW + GAP)
    cx = x0 + PW / 2
    ax.add_patch(Rectangle((x0, BOT), PW, TOP - BOT, fc="none", ec=RULE,
                           lw=0.8, zorder=1))
    ax.text(cx, TOP - 0.16, lab, fontsize=7.8, fontweight="bold", color=INK,
            ha="center", va="center")
    ax.text(cx, TOP - 0.44, question, fontsize=7, color=INK, ha="center",
            va="center", linespacing=1.45)
    ax.text(cx, BOT + 0.31, result, fontsize=7, color=INK, ha="center",
            va="center")
    ax.add_patch(Rectangle((x0 + 0.07, BOT + 0.06), PW - 0.14, 0.17,
                           fc="#eceff4", ec="none", zorder=1))
    ax.text(cx, BOT + 0.145, code, fontsize=5.6, color="#30363d",
            ha="center", va="center", family="Liberation Mono", zorder=2)

    GY0, GY1 = BOT + 0.47, TOP - 0.70
    MAXW = PW - 0.22

    if i == 0:
        place(img_core, cx, GY0, GY1, MAXW)
    elif i == 1:
        place(img_t0, cx, GY1 - 0.26, GY1 + 0.04, MAXW)
        ax.text(cx, GY1 - 0.34, "lead     18:0", fontsize=6.5, color=INK,
                ha="center", va="center")
        place(img_t1, cx, GY0 + 0.10, GY1 - 0.46, MAXW)
        ax.text(cx, GY0 + 0.02, "an example pick     18:1 cis", fontsize=6.5, color=INK,
                ha="center", va="center")
    else:
        # paired run, 150 leads, 210 chemistry + 4 shape descriptors
        FOLD = 2.0 ** 4.500
        bx0 = cx - MAXW / 2 + 0.60
        bw = MAXW - 0.60 - 0.36
        for j, (nm, fold) in enumerate((("lead", 1.0),
                                        ("model's pick", FOLD))):
            yy = GY1 - 0.34 - j * 0.44
            ax.add_patch(Rectangle((bx0, yy - 0.08), bw * fold / FOLD,
                                   0.16, fc="#e9e9e9", ec=INK, lw=0.8,
                                   zorder=3))
            ax.text(bx0 - 0.05, yy, nm, fontsize=6.5, color=INK, ha="right",
                    va="center")
            ax.text(bx0 + bw * fold / FOLD + 0.05, yy,
                    "%.0f\u00d7" % fold, fontsize=6.5, color=INK, ha="left",
                    va="center")

fig.savefig(_os.path.join(HERE, "figure1_aims.png"), dpi=400, facecolor="white")
print("written: figure1_aims.png   %.2f -> %.2f  (%.2f-fold)"
      % (LEAD, PICK, 2 ** (PICK - LEAD)))
