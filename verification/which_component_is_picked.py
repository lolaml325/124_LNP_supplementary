"""
Which component does the model's top-ranked change actually alter?

Figure 1, Aim 2 illustrates the pick as a first-tail change, 18:0 -> 18:1 cis.
That illustration is only honest if a first-tail change is in fact what the
model usually selects. This counts it, over the same 150 leads and the same
feature matrix (210 expert + 4 shape) used for the numbers in the figures.

Nothing here is new modelling. It is the same loop as paired_shape_test.py,
recording the identity of order[0] instead of only its delivery value.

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
from sklearn.ensemble import RandomForestRegressor

SEED, N_LEADS, N_TREES = 0, (12 if _os.environ.get("QUICK") else 150), 300
SHAPE = ["rg_ratio", "length_lc", "rg_tail", "tail_ext"]

main = pd.read_csv(data("AGILE_1100_CURATED.csv"))
expert = pd.read_csv(data("AGILE_1100_expert210.csv"))
geo = pd.read_csv(data("descriptors_1100_extended.csv"))

d = (main[["Lipid", "amine_head", "isocyanide", "aldehyde", "Target"]]
     .merge(expert, on="Lipid", how="inner")
     .merge(geo[["Lipid"] + SHAPE], on="Lipid", how="inner")
     .reset_index(drop=True))

ecols = [c for c in d.columns if c.startswith("expert_")]
X = d[ecols + SHAPE].values.astype(float)
y = d.Target.values.astype(float)

heads = sorted(d.amine_head.unique())
isos = sorted(d.isocyanide.unique())
alds = sorted(d.aldehyde.unique())
key_to_row = {(r.amine_head, r.isocyanide, r.aldehyde): i
              for i, r in d.iterrows()}

# first-tail identity, verified against the SMILES earlier:
ISO_NAME = {"C1": "12:0", "C2": "14:0", "C3": "16:0",
            "C4": "18:0", "C5": "18:1 cis"}

rng = np.random.default_rng(SEED)
lead_rows = rng.choice(len(d), size=N_LEADS, replace=False)

rows = []
for li in lead_rows:
    h, i_, a = d.amine_head[li], d.isocyanide[li], d.aldehyde[li]

    cand_keys = [(hh, i_, a) for hh in heads if hh != h]
    kinds = ["head"] * len(cand_keys)
    cand_keys += [(h, ii, a) for ii in isos if ii != i_]
    kinds += ["first tail"] * (len(cand_keys) - len(kinds))
    cand_keys += [(h, i_, aa) for aa in alds if aa != a]
    kinds += ["second tail"] * (len(cand_keys) - len(kinds))

    keep = [j for j, k in enumerate(cand_keys) if k in key_to_row]
    cand_rows = [key_to_row[cand_keys[j]] for j in keep]
    kinds = [kinds[j] for j in keep]
    cand_keys = [cand_keys[j] for j in keep]

    train = [j for j in range(len(d)) if j not in set(cand_rows) | {li}]
    m = RandomForestRegressor(n_estimators=N_TREES, random_state=SEED,
                              min_samples_leaf=2, n_jobs=-1)
    m.fit(X[train], y[train])
    order = np.argsort(-m.predict(X[cand_rows]))
    t = order[0]

    rows.append({
        "lead_iso": i_,
        "kind": kinds[t],
        "pick_iso": cand_keys[t][1],
        "gain": y[cand_rows[t]] - y[li],
    })

t = pd.DataFrame(rows)
print("n leads = %d\n" % len(t))

print("which component the top pick changes")
for k, n in t.kind.value_counts().items():
    print("   %-12s %3d  (%4.1f%%)   mean gain %+.3f log2"
          % (k, n, 100 * n / len(t), t.gain[t.kind == k].mean()))

ft = t[t.kind == "first tail"]
print("\nfirst-tail picks, by the tail chosen")
for k, n in ft.pick_iso.value_counts().items():
    print("   -> %-9s %3d" % (ISO_NAME.get(k, k), n))

sub = t[(t.kind == "first tail") & (t.lead_iso == "C4") & (t.pick_iso == "C5")]
print("\nthe exact change drawn in Figure 1 (18:0 lead -> 18:1 cis pick): "
      "%d of %d leads" % (len(sub), len(t)))
print("overall: %.0f%% improved, mean %.1fx"
      % (100 * (t.gain > 0).mean(), 2 ** t.gain.mean()))
