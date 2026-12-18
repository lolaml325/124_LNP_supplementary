"""
How many of the 210 standard descriptors cannot see the cis double bond?

Holding the amine head and second tail fixed and swapping the 18:0 first
tail for 18:1 cis gives 220 matched pairs whose only structural difference
is that bond. This counts the descriptors that return the same value for
both members of every one of those pairs.

A descriptor that never varies anywhere in the library is not evidence of
blindness to this particular change, so the two groups are reported apart.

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

main = pd.read_csv(data("AGILE_1100_CURATED.csv"))
expert = pd.read_csv(data("AGILE_1100_expert210.csv"))

d = main[["Lipid", "amine_head", "isocyanide", "aldehyde"]].merge(
    expert, on="Lipid", how="inner")
ecols = [c for c in d.columns if c.startswith("expert_")]

key = ["amine_head", "aldehyde"]
c4 = d[d.isocyanide == "C4"].set_index(key)
c5 = d[d.isocyanide == "C5"].set_index(key)
idx = c4.index.intersection(c5.index)
c4, c5 = c4.loc[idx], c5.loc[idx]

print("descriptors: %d" % len(ecols))
print("matched pairs (18:0 -> 18:1 cis, head and second tail held): %d\n"
      % len(idx))

exact = [c for c in ecols if (c4[c].values == c5[c].values).all()]
close = [c for c in ecols if np.allclose(c4[c].values, c5[c].values)]
constant = [c for c in exact if d[c].std() == 0]

print("identical in every pair, bit for bit        %3d" % len(exact))
print("identical to floating point tolerance       %3d" % len(close))
print()
print("   of the %d, constant across all 1,100 lipids %3d"
      % (len(exact), len(constant)))
print("   of the %d, varying elsewhere but blind here %3d"
      % (len(exact), len(exact) - len(constant)))
print()
print("The second figure is the one that supports the argument: these")
print("descriptors do distinguish other lipids, and not this change.")

extra = [c for c in close if c not in exact]
if extra:
    worst = max(np.abs(c4[c].values - c5[c].values).max() for c in extra)
    print("\nThe %d caught only by tolerance differ by at most %.2g, which is"
          % (len(extra), worst))
    print("rounding and not information.")
