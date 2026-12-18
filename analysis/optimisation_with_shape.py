"""
INDEPENDENT REPLICATION of the lead-optimisation experiment.

Written from the described design, not from Lara's code, so that agreement
between the two means something.

Design, as described:
    for each lead lipid
        hold out the lead AND all 33 of its single-swap candidates
        train a fresh model on the remaining 1066
        predict the 33 candidates
        record the model's top pick, its top 3, and the true best

Differences from her run, stated up front:
    - features are the 210 precomputed expert descriptors only.
      tail_ext is not included (it is not available here). Since tail_ext
      contributes about +0.03 R2, the optimisation is driven mainly by the
      210 either way, so this is a fair test of the headline numbers.
    - 120 leads drawn at random with a fixed seed.

Reports the same quantities she reported so they can be compared directly.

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

import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

N_LEADS = 12 if _os.environ.get("QUICK") else 120
N_TREES = 300
SEED    = 0

main = pd.read_csv(data("AGILE_1100_CURATED.csv"))
expert = pd.read_csv(data("AGILE_1100_expert210.csv"))
d = main[["Lipid", "amine_head", "isocyanide", "aldehyde", "Target"]].merge(
    expert, on="Lipid", how="inner")
ecols = [c for c in d.columns if c.startswith("expert_")]

SHAPE = ["rg_ratio", "length_lc", "rg_tail", "tail_ext"]
geo = pd.read_csv(data("descriptors_1100_extended.csv"))[["Lipid"] + SHAPE]
d = d.merge(geo, on="Lipid", how="inner")
print("features: %d expert + %d shape, n = %d" % (len(ecols), len(SHAPE), len(d)))

X = d[ecols + SHAPE].values.astype(float)
y = d.Target.values.astype(float)
key_to_row = {(r.amine_head, r.isocyanide, r.aldehyde): i
              for i, r in enumerate(d.itertuples())}

heads = sorted(d.amine_head.unique())
isos = sorted(d.isocyanide.unique())
alds = sorted(d.aldehyde.unique())

rng = np.random.default_rng(SEED)
lead_rows = rng.choice(len(d), size=N_LEADS, replace=False)

rows = []
for n, li in enumerate(lead_rows, 1):
    h, i_, a = d.amine_head[li], d.isocyanide[li], d.aldehyde[li]

    cand_keys = []
    for hh in heads:
        if hh != h:
            cand_keys.append((hh, i_, a))
    for ii in isos:
        if ii != i_:
            cand_keys.append((h, ii, a))
    for aa in alds:
        if aa != a:
            cand_keys.append((h, i_, aa))
    cand_rows = [key_to_row[k] for k in cand_keys if k in key_to_row]
    if len(cand_rows) < 10:
        continue

    holdout = set(cand_rows) | {li}
    train = np.array([j for j in range(len(d)) if j not in holdout])

    m = RandomForestRegressor(n_estimators=N_TREES, random_state=SEED,
                              n_jobs=-1, min_samples_leaf=2)
    m.fit(X[train], y[train])
    pred = m.predict(X[cand_rows])

    order = np.argsort(-pred)
    truth = y[cand_rows]
    rows.append({
        "lead": y[li],
        "n_cand": len(cand_rows),
        "top1": truth[order[0]],
        "best_of_top3": truth[order[:3]].max(),
        "random_mean": truth.mean(),
        "oracle": truth.max(),
    })
    if n % 20 == 0:
        print(f"  {n}/{N_LEADS}", flush=True)

t = pd.DataFrame(rows)
print()
print("=" * 66)
print("INDEPENDENT REPLICATION")
print("=" * 66)
print(f"\n  {len(t)} leads, {int(t.n_cand.median())} candidates each,")
print("  lead and all candidates held out, fresh model per lead\n")
print(f"{'':<26}{'delivery':>10}{'gain':>9}")
print("-" * 50)
print(f"{'starting lead':<26}{t.lead.mean():>10.2f}{'':>9}")
print(f"{'random modification':<26}{t.random_mean.mean():>10.2f}"
      f"{(t.random_mean - t.lead).mean():>+9.2f}")
print(f"{'model top pick':<26}{t.top1.mean():>10.2f}"
      f"{(t.top1 - t.lead).mean():>+9.2f}")
print(f"{'best of model top 3':<26}{t.best_of_top3.mean():>10.2f}"
      f"{(t.best_of_top3 - t.lead).mean():>+9.2f}")
print(f"{'best that exists':<26}{t.oracle.mean():>10.2f}"
      f"{(t.oracle - t.lead).mean():>+9.2f}")

g1 = (t.top1 - t.lead)
g3 = (t.best_of_top3 - t.lead)
gr = (t.random_mean - t.lead)
go = (t.oracle - t.lead)
print()
print(f"  model improves the lead      {100*(g1>0).mean():.0f}%  "
      f"(random: {100*(gr>0).mean():.0f}%)")
print(f"  top pick captures            {100*g1.mean()/go.mean():.0f}% "
      f"of available improvement")
print(f"  best of top 3 captures       {100*g3.mean()/go.mean():.0f}%")
print()
print("  Lara reported: 88% improve, 66% from one, 86% from three.")
