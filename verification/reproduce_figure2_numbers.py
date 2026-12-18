"""
Execute the code exactly as it appears in Figure 2 and check that it
produces the numbers printed beside it.

Block 1 is run twice, because the figure does not show where fold_r2 is
created. A reader can only guess, and the two guesses give different
answers:
    (a) fold_r2 = [] outside the arm loop   - folds accumulate across arms
    (b) fold_r2 = [] inside the arm loop    - each arm scored on its own

Blocks 2 and 3 are run as one piece over the 120 leads.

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
from sklearn.metrics import r2_score

N_FOLDS, N_SEEDS, N_TREES = 5, (1 if _os.environ.get("QUICK") else 10), 300
SHAPE = ["rg_ratio", "length_lc", "rg_tail", "tail_ext"]

main = pd.read_csv(data("AGILE_1100_CURATED.csv"))
expert = pd.read_csv(data("AGILE_1100_expert210.csv"))
geo = pd.read_csv(data("descriptors_1100_extended.csv"))

df = (main[["Lipid", "amine_head", "isocyanide", "aldehyde", "Target"]]
      .merge(expert, on="Lipid", how="inner")
      .merge(geo[["Lipid"] + SHAPE], on="Lipid", how="inner")
      .reset_index(drop=True))
expert_cols = [c for c in df.columns if c.startswith("expert_")]
y = df.Target.values.astype(float)
groups = (df.isocyanide + "_" + df.aldehyde).values

rng0 = np.random.default_rng(12345)
for i in range(len(SHAPE)):
    df["placebo_%d" % i] = rng0.normal(size=len(df))
placebo_cols = ["placebo_%d" % i for i in range(len(SHAPE))]


def grouped_folds(groups, n_folds, seed):
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups)))
    rng.shuffle(uniq)
    assign = {g: i % n_folds for i, g in enumerate(uniq)}
    fold_of = np.array([assign[g] for g in groups])
    for f in range(n_folds):
        test = np.where(fold_of == f)[0]
        train = np.where(fold_of != f)[0]
        if len(test) and len(train):
            yield train, test


def block1(reset_inside):
    arms = [("chemistry", expert_cols),
            ("+ shape", expert_cols + SHAPE),
            ("+ placebo", expert_cols + placebo_cols)]
    out = {}
    fold_r2 = []                       # (a) created outside
    for name, cols in arms:
        if reset_inside:
            fold_r2 = []               # (b) created inside
        X = df[cols].values
        for seed in range(N_SEEDS):
            for train, test in grouped_folds(groups, N_FOLDS, seed):
                model = RandomForestRegressor(n_estimators=N_TREES,
                                              random_state=seed,
                                              min_samples_leaf=2, n_jobs=-1)
                model.fit(X[train], y[train])
                fold_r2.append(r2_score(y[test], model.predict(X[test])))
        out[name] = float(np.mean(fold_r2))
    return out


print("BLOCK 1 - figure prints 0.468 / 0.493 / 0.455")
for lab, inside in (("(a) fold_r2 outside the arm loop", False),
                    ("(b) fold_r2 inside the arm loop", True)):
    r = block1(inside)
    print("  %-34s %s" % (lab, "  ".join("%s %.4f" % (k, v)
                                         for k, v in r.items())))
