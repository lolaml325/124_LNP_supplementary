"""
The lead-optimization experiment in the configuration actually used.

Reconstructed from the description Lara gave: 120 leads drawn with
numpy.default_rng(0) from the 990 compounds below the 90th percentile of
delivery, and a nine-column geometry subset taken from the fifty-conformer
descriptor table beside the 210 chemistry descriptors.

Two details confirm the reconstruction before any model is fitted. The lead
set has a mean starting score of 4.3672, which is the value she reports.
And descriptors_1100.csv holds exactly 20 descriptor columns, the count she
gives for the file she used; the ten-conformer table holds 23.

Written by Claude (Anthropic), via Claude Code.
"""

# --- repository paths -------------------------------------------------
import os as _os
HERE = _os.path.dirname(_os.path.abspath(__file__))
ROOT = _os.path.dirname(HERE)
DATA_DIR = _os.path.join(ROOT, "data")
RESULTS_DIR = _os.path.join(ROOT, "results")
_os.makedirs(RESULTS_DIR, exist_ok=True)


def data(name):
    return _os.path.join(DATA_DIR, name)


def result(name):
    return _os.path.join(RESULTS_DIR, name)
# ----------------------------------------------------------------------

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

SEED = 0
N_LEADS = 12 if _os.environ.get("QUICK") else 120
N_TREES = 300
PERCENTILE = 90

NINE = ["rg_ratio", "length_lc", "rg_tail", "a_core", "mu_axial_abs",
        "mu_total", "u_dd_kT_eps5", "tail_mismatch", "mu_axial_sd"]

main = pd.read_csv(data("AGILE_1100_CURATED.csv"))
expert = pd.read_csv(data("AGILE_1100_expert210.csv"))
geo = pd.read_csv(data("descriptors_1100.csv"))          # fifty conformers

d = (main[["Lipid", "amine_head", "isocyanide", "aldehyde", "Target"]]
     .merge(expert, on="Lipid", how="inner")
     .merge(geo[["Lipid"] + NINE], on="Lipid", how="inner")
     .reset_index(drop=True))

ecols = [c for c in d.columns if c.startswith("expert_")]
y = d.Target.values.astype(float)
X_chem = d[ecols].values.astype(float)
X_geo = d[ecols + NINE].values.astype(float)

heads = sorted(d.amine_head.unique())
isos = sorted(d.isocyanide.unique())
alds = sorted(d.aldehyde.unique())
key_to_row = {(h, i, a): n for n, (h, i, a) in
              enumerate(zip(d.amine_head, d.isocyanide, d.aldehyde))}

cut = np.percentile(y, PERCENTILE)
pool = np.where(y < cut)[0]
lead_rows = np.random.default_rng(SEED).choice(pool, size=N_LEADS,
                                               replace=False)

print("%dth percentile of delivery %.4f, pool %d compounds"
      % (PERCENTILE, cut, len(pool)))
print("%d leads, mean starting score %.4f\n" % (N_LEADS, y[lead_rows].mean()))

rows = []
for n, li in enumerate(lead_rows, 1):
    h, i_, a = d.amine_head[li], d.isocyanide[li], d.aldehyde[li]
    keys = [(hh, i_, a) for hh in heads if hh != h]
    keys += [(h, ii, a) for ii in isos if ii != i_]
    keys += [(h, i_, aa) for aa in alds if aa != a]
    cand = [key_to_row[k] for k in keys if k in key_to_row]
    train = [j for j in range(len(d)) if j not in set(cand) | {int(li)}]

    rec = {"lead": y[li], "best_available": y[cand].max()}
    for lab, X in (("chem", X_chem), ("geo", X_geo)):
        m = RandomForestRegressor(n_estimators=N_TREES, random_state=SEED,
                                  min_samples_leaf=2, n_jobs=-1)
        m.fit(X[train], y[train])
        order = np.argsort(-m.predict(X[cand]))
        rec[lab] = y[np.asarray(cand)[order[0]]]
    rows.append(rec)
    if n % 20 == 0:
        print("   %d/%d leads" % (n, N_LEADS), flush=True)

t = pd.DataFrame(rows)
t.to_csv(result("optimisation_as_run.csv"), index=False)

print()
for lab, name in (("chem", "chemistry only (210)"),
                  ("geo", "chemistry + 9 geometry (219)")):
    g = t[lab] - t.lead
    avail = t.best_available - t.lead
    print("%-30s improved %5.1f%% of leads   mean gain %+.3f log2 "
          "(%.1f-fold)   captures %.0f%% of available"
          % (name, 100 * (g > 0).mean(), g.mean(), 2 ** g.mean(),
             100 * g.sum() / avail.sum()))

print("\nwritten to %s" % result("optimisation_as_run.csv"))
