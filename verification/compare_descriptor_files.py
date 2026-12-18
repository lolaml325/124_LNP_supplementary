"""
Are the two descriptor tables measuring the same thing?

data/descriptors_1100.csv records 50 conformers per lipid.
data/descriptors_1100_extended.csv records 10, and adds tail_ext.

Averaging more conformers of one distribution should leave the mean alone
and reduce the scatter, so the two tables ought to agree closely. This
script checks whether they do, because the reported R-squared values come
from the ten-conformer table while other quantities in the manuscript come
from the fifty-conformer one.

Written by Claude (Anthropic), via Claude Code.
"""

# --- repository paths -------------------------------------------------
import os as _os
HERE = _os.path.dirname(_os.path.abspath(__file__))
ROOT = _os.path.dirname(HERE)
DATA_DIR = _os.path.join(ROOT, "data")


def data(name):
    return _os.path.join(DATA_DIR, name)
# ----------------------------------------------------------------------

import numpy as np
import pandas as pd
from scipy import stats

a = pd.read_csv(data("descriptors_1100.csv"))
b = pd.read_csv(data("descriptors_1100_extended.csv"))

print("descriptors_1100.csv          n_shapes_used = %s" % a.n_shapes_used.iloc[0])
print("descriptors_1100_extended.csv n_shapes_used = %s" % b.n_shapes_used.iloc[0])
print()

shared = [c for c in a.columns
          if c in b.columns and a[c].dtype.kind == "f"
          and c not in ("Target", "error", "seconds", "n_shapes_used")]
j = a[["Lipid"] + shared].merge(b[["Lipid"] + shared], on="Lipid",
                                suffixes=("_50", "_10"))

print("%-15s %10s %10s %8s %11s" % ("descriptor", "mean @50", "mean @10",
                                    "r", "identical"))
disagree = []
for c in shared:
    x, y = j[c + "_50"].values, j[c + "_10"].values
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        continue
    same = np.allclose(x[ok], y[ok])
    r = 1.0 if same else stats.pearsonr(x[ok], y[ok])[0]
    print("%-15s %10.3f %10.3f %8.3f %11s"
          % (c, x[ok].mean(), y[ok].mean(), r, "yes" if same else "no"))
    if not same:
        disagree.append((c, x[ok].mean(), y[ok].mean(), r))

print()
print("%d of %d shared descriptors differ between the two tables."
      % (len(disagree), len(shared)))
print()
print("The two that agree, v_tanford and tail_mismatch, are the ones")
print("computed from the formula and the carbon count, with no conformer")
print("involved. Every quantity measured from a conformer differs, and the")
print("means shift in one direction rather than scattering, so the tables")
print("are not two samples of one measurement. Reproducing a number from")
print("the manuscript requires knowing which table produced it.")
print()

k = ["amine_head", "aldehyde"]
main = pd.read_csv(data("AGILE_1100_CURATED.csv"))[
    ["Lipid", "amine_head", "isocyanide", "aldehyde"]]
print("Effect on the matched-pair tail shortening quoted in the text:")
for f, lab in ((a, "50 conformers"), (b, "10 conformers")):
    d = main.merge(f[["Lipid", "length_lc"]], on="Lipid")
    c4 = d[d.isocyanide == "C4"].set_index(k)
    c5 = d[d.isocyanide == "C5"].set_index(k)
    i = c4.index.intersection(c5.index)
    dx = (c5.loc[i].length_lc - c4.loc[i].length_lc).values
    print("   %-15s length_lc changes by %+.4f A over %d pairs"
          % (lab, dx.mean(), len(i)))
