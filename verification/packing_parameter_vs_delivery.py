"""
What actually moves when the cis double bond is added, and does any of it
track delivery?

The project's stated mechanism is: double bond -> wider tail splay -> larger
packing parameter P = v / (a0 * lc) -> better endosomal escape. P is built
from v_tanford, a_core and length_lc, all of which are in the descriptor
file, so the claim is directly checkable on the 220 matched pairs.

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

import numpy as np
import pandas as pd
from scipy import stats

SHAPE = ["tail_ext", "rg_ratio", "rg_tail", "length_lc",
         "v_tanford", "a_core", "rg_head"]

m = pd.read_csv(data("AGILE_1100_CURATED.csv"))
g = pd.read_csv(data("descriptors_1100_extended.csv"))
d = m[["Lipid", "amine_head", "isocyanide", "aldehyde", "Target"]].merge(
    g[["Lipid"] + SHAPE], on="Lipid", how="inner")
d["P"] = d.v_tanford / (d.a_core * d.length_lc)

print("=" * 72)
print("1. Does each descriptor track delivery across the whole library?")
print("=" * 72)
for c in SHAPE + ["P"]:
    r, p = stats.pearsonr(d[c], d.Target)
    flag = "" if p < 0.05 else "   n.s."
    print("   %-11s r = %+.3f   p = %.3g%s" % (c, r, p, flag))

print()
print("=" * 72)
print("2. The 220 matched pairs: 18:0 -> 18:1 cis, head and second tail held")
print("=" * 72)
key = ["amine_head", "aldehyde"]
c4 = d[d.isocyanide == "C4"].set_index(key)
c5 = d[d.isocyanide == "C5"].set_index(key)
both = c4.index.intersection(c5.index)
c4, c5 = c4.loc[both], c5.loc[both]
print("   n = %d pairs" % len(both))

dT = (c5.Target - c4.Target).values
print("\n   delivery      %+.4f log2  (%.2f-fold), up in %d/%d, p = %.2g"
      % (dT.mean(), 2 ** dT.mean(), (dT > 0).sum(), len(dT),
         stats.wilcoxon(dT).pvalue))

print("\n   what moves with the bond, and does the move explain the gain?")
for c in SHAPE + ["P"]:
    dx = (c5[c] - c4[c]).values
    if np.allclose(dx, 0):
        print("   %-11s unchanged in all %d pairs" % (c, len(dx)))
        continue
    r, p = stats.pearsonr(dx, dT)
    print("   %-11s %+.4f mean  (down in %d/%d)   corr with gain r = %+.3f p = %.3g"
          % (c, dx.mean(), (dx < 0).sum(), len(dx), r, p))

print()
print("=" * 72)
print("3. Is the packing parameter higher in the better lipid of each pair?")
print("=" * 72)
dP = (c5.P - c4.P).values
print("   P rises in %d of %d pairs" % ((dP > 0).sum(), len(dP)))
print("   mechanism predicts: P rises wherever delivery rises")
agree = ((dP > 0) == (dT > 0)).mean()
print("   sign agreement between dP and d(delivery): %.1f%%  (50%% = chance)"
      % (100 * agree))

print()
print("=" * 72)
print("4. Within C4 and C5 separately, does P track delivery?")
print("=" * 72)
for iso, lab in (("C4", "18:0"), ("C5", "18:1 cis")):
    s = d[d.isocyanide == iso]
    r, p = stats.pearsonr(s.P, s.Target)
    print("   %-9s n = %4d   P vs delivery  r = %+.3f  p = %.3g"
          % (lab, len(s), r, p))
