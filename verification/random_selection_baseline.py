"""
How often does picking at random improve the lead?

This is the control the model's hit rate is quoted against. For each lead,
one of its 33 single-component analogs is drawn at random and compared with
the lead on measured delivery, repeated many times per lead. No model is
fitted anywhere in this script.

The leads are the same 150 drawn by paired_shape_test.py, using the same
generator and seed, so the two hit rates are measured on identical leads.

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

SEED = 0
N_LEADS = 12 if _os.environ.get("QUICK") else 150
N_DRAWS = 200                      # random picks per lead

main = pd.read_csv(data("AGILE_1100_CURATED.csv"))
d = main[["Lipid", "amine_head", "isocyanide", "aldehyde", "Target"]] \
    .reset_index(drop=True)
y = d.Target.values.astype(float)

heads = sorted(d.amine_head.unique())
isos = sorted(d.isocyanide.unique())
alds = sorted(d.aldehyde.unique())
key_to_row = {(r.amine_head, r.isocyanide, r.aldehyde): i
              for i, r in d.iterrows()}

rng = np.random.default_rng(SEED)                 # matches paired_shape_test
lead_rows = rng.choice(len(d), size=N_LEADS, replace=False)

draw = np.random.default_rng(12345)
hit, gain, n_cand = [], [], 0
for li in lead_rows:
    h, i_, a = d.amine_head[li], d.isocyanide[li], d.aldehyde[li]
    keys = [(hh, i_, a) for hh in heads if hh != h]
    keys += [(h, ii, a) for ii in isos if ii != i_]
    keys += [(h, i_, aa) for aa in alds if aa != a]
    rows = [key_to_row[k] for k in keys if k in key_to_row]
    n_cand = len(rows)
    g = y[draw.choice(rows, size=N_DRAWS, replace=True)] - y[li]
    hit.append((g > 0).mean())
    gain.append(g.mean())

print("leads %d, candidates per lead %d, random draws per lead %d\n"
      % (N_LEADS, n_cand, N_DRAWS))
print("random selection improves the lead in %.1f%% of leads"
      % (100 * np.mean(hit)))
print("mean gain %+.3f log2  ->  %.2f-fold" % (np.mean(gain),
                                               2 ** np.mean(gain)))
print()
print("For comparison, paired_shape_test.py reports 89% for the model.")
