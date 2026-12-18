"""
PAIRED TEST - does the shape block change which lipid the model picks?

For every lead: identical holdout, identical seed, identical candidate set.
Only the feature matrix differs.

    A   210 expert descriptors
    B   210 expert descriptors + rg_ratio, length_lc, rg_tail, tail_ext

Recorded per lead: the measured delivery of each model's top-ranked
candidate, and the gain of each over the lead. Because the two arms see
the same lead and the same 33 candidates, the per-lead difference is
paired and a sign test on it is the right summary.

This is the test that decides whether the geometry block contributes to
lead optimisation. A single unpaired comparison of two run summaries,
which is what I did first, cannot answer it.

Needs in the same folder:
    canonical/AGILE_1100_CURATED.csv
    canonical/AGILE_1100_expert210.csv
    descriptors_1100_extended.csv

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
from sklearn.ensemble import RandomForestRegressor

N_LEADS = 12 if _os.environ.get("QUICK") else 150
N_TREES = 300
SEED = 0
SHAPE = ["rg_ratio", "length_lc", "rg_tail", "tail_ext"]

main = pd.read_csv(data("AGILE_1100_CURATED.csv"))
expert = pd.read_csv(data("AGILE_1100_expert210.csv"))
geo = pd.read_csv(data("descriptors_1100_extended.csv"))[["Lipid"] + SHAPE]

d = (main[["Lipid", "amine_head", "isocyanide", "aldehyde", "Target"]]
     .merge(expert, on="Lipid", how="inner")
     .merge(geo, on="Lipid", how="inner")
     .reset_index(drop=True))
ecols = [c for c in d.columns if c.startswith("expert_")]

XA = d[ecols].values.astype(float)
XB = d[ecols + SHAPE].values.astype(float)
y = d.Target.values.astype(float)
print("n = %d,  A = %d features,  B = %d features"
      % (len(d), XA.shape[1], XB.shape[1]))

key_to_row = {(r.amine_head, r.isocyanide, r.aldehyde): i
              for i, r in enumerate(d.itertuples())}
heads = sorted(d.amine_head.unique())
isos = sorted(d.isocyanide.unique())
alds = sorted(d.aldehyde.unique())

rng = np.random.default_rng(SEED)
lead_rows = rng.choice(len(d), size=N_LEADS, replace=False)

rec = []
for n, li in enumerate(lead_rows, 1):
    h, i_, a = d.amine_head[li], d.isocyanide[li], d.aldehyde[li]
    keys = ([(hh, i_, a) for hh in heads if hh != h]
            + [(h, ii, a) for ii in isos if ii != i_]
            + [(h, i_, aa) for aa in alds if aa != a])
    cand = [key_to_row[k] for k in keys if k in key_to_row]
    if len(cand) < 10:
        continue

    hold = set(cand) | {int(li)}
    train = np.array([j for j in range(len(d)) if j not in hold])
    truth = y[cand]

    picks = {}
    for arm, X in (("A", XA), ("B", XB)):
        m = RandomForestRegressor(n_estimators=N_TREES, random_state=SEED,
                                  n_jobs=-1, min_samples_leaf=2)
        m.fit(X[train], y[train])
        picks[arm] = truth[int(np.argmax(m.predict(X[cand])))]

    rec.append({"lead": y[li], "A": picks["A"], "B": picks["B"],
                "best": truth.max()})
    if n % 25 == 0:
        print("  %d/%d" % (n, N_LEADS), flush=True)

t = pd.DataFrame(rec)
gA = t.A - t.lead
gB = t.B - t.lead
diff = gB - gA

print("\n" + "=" * 62)
print("PAIRED COMPARISON, n = %d leads" % len(t))
print("=" * 62)
print("\n%-28s%10s%10s" % ("", "A chem", "B +shape"))
print("-" * 62)
print("%-28s%10.3f%10.3f" % ("mean gain over lead", gA.mean(), gB.mean()))
print("%-28s%9.0f%%%9.0f%%" % ("leads improved",
                               100 * (gA > 0).mean(), 100 * (gB > 0).mean()))
print("%-28s%9.1fx%9.1fx" % ("mean fold change",
                             2 ** gA.mean(), 2 ** gB.mean()))

print("\npaired difference (B - A), per lead")
print("  mean   %+.4f log2" % diff.mean())
print("  median %+.4f" % diff.median())
print("  B better %d, worse %d, identical %d"
      % ((diff > 0).sum(), (diff < 0).sum(), (diff == 0).sum()))
nz = diff[diff != 0]
if len(nz) >= 5:
    print("  Wilcoxon signed-rank p = %.4f" % stats.wilcoxon(nz).pvalue)
    print("  sign test p           = %.4f"
          % stats.binomtest((nz > 0).sum(), len(nz), 0.5).pvalue)
boot = [np.random.default_rng(s).choice(diff.values, len(diff),
                                        replace=True).mean()
        for s in range(2000)]
print("  95%% bootstrap CI       [%+.3f, %+.3f]"
      % (np.percentile(boot, 2.5), np.percentile(boot, 97.5)))
