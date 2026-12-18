"""
STEP 11 - WHAT IS THE GEOMETRY ACTUALLY WORTH IN THE OPTIMISATION?

The deck leads with "the model improved the lead 88% of the time". An
independent replication using the 210 chemistry descriptors ALONE got
86%. So the headline result is almost unchanged if you delete the whole
geometry contribution.

That is the weakest joint in the project. This script does not hide it -
it measures it, on the same leads, with the same seeds, as a PAIRED
comparison, which is the only way the difference means anything.

For every lead, two models are trained on identical data except for the
geometry columns, and they rank the same 33 candidates. Pairing removes
the lead-to-lead variation that otherwise swamps a difference this size.

Reports:
    how often each model's top pick beats the lead
    how much of the available gain each captures
    the paired difference, with a bootstrap interval

Needs in the same folder:
    AGILE_1100_CURATED.csv
    AGILE_1100_expert210.csv
    descriptors_1100_extended.csv

Run it with:
    python step11_geometry_value.py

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

import os
import sys

import numpy as np

try:
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
except ImportError as exc:
    print("Missing a package: %s" % exc)
    sys.exit(1)

N_LEADS = 12 if _os.environ.get("QUICK") else 150
N_TREES = 300
SEED = 0
N_BOOT = 200 if _os.environ.get("QUICK") else 2000
GEO = ["tail_ext"]          # the descriptor the ablation actually used


def main():
    for f in (data("AGILE_1100_CURATED.csv"), data("AGILE_1100_expert210.csv"),
              data("descriptors_1100_extended.csv")):
        if not os.path.exists(f):
            print("Can't find %s in this folder." % f)
            sys.exit(1)

    main_df = pd.read_csv(data("AGILE_1100_CURATED.csv"))
    expert = pd.read_csv(data("AGILE_1100_expert210.csv"))
    geo = pd.read_csv(data("descriptors_1100_extended.csv"))
    if "error" in geo.columns:
        geo = geo[geo.error.isna() | (geo.error == "")]

    d = (main_df[["Lipid", "amine_head", "isocyanide", "aldehyde", "Target"]]
         .merge(expert, on="Lipid", how="inner")
         .merge(geo[["Lipid"] + GEO], on="Lipid", how="inner")
         .reset_index(drop=True))

    ecols = [c for c in d.columns if c.startswith("expert_")]
    X_chem = d[ecols].values.astype(float)
    X_both = np.column_stack([X_chem, d[GEO].values.astype(float)])
    y = d.Target.values.astype(float)

    key = {(r.amine_head, r.isocyanide, r.aldehyde): i
           for i, r in enumerate(d.itertuples())}
    heads = sorted(d.amine_head.unique())
    isos = sorted(d.isocyanide.unique())
    alds = sorted(d.aldehyde.unique())

    rng = np.random.default_rng(SEED)
    leads = rng.choice(len(d), size=min(N_LEADS, len(d)), replace=False)

    print("=" * 72)
    print("IS THE GEOMETRY WORTH ANYTHING IN THE OPTIMISATION?")
    print("=" * 72)
    print("\n  %d leads, paired: same lead, same seed, same candidates."
          % len(leads))
    print("  The only difference between the two models is %s.\n" % GEO[0])

    rows = []
    for n, li in enumerate(leads, 1):
        h, i_, a = d.amine_head[li], d.isocyanide[li], d.aldehyde[li]
        cand = [key[k] for k in
                ([(hh, i_, a) for hh in heads if hh != h] +
                 [(h, ii, a) for ii in isos if ii != i_] +
                 [(h, i_, aa) for aa in alds if aa != a])
                if k in key]
        if len(cand) < 10:
            continue

        hold = set(cand) | {li}
        tr = np.array([j for j in range(len(d)) if j not in hold])
        truth = y[cand]

        out = {"lead": y[li], "oracle": truth.max()}
        for tag, X in (("chem", X_chem), ("both", X_both)):
            m = RandomForestRegressor(n_estimators=N_TREES, random_state=SEED,
                                      n_jobs=-1, min_samples_leaf=2)
            m.fit(X[tr], y[tr])
            order = np.argsort(-m.predict(X[cand]))
            out["%s_top1" % tag] = truth[order[0]]
            out["%s_top3" % tag] = truth[order[:3]].max()
        rows.append(out)
        if n % 25 == 0:
            print("  %d/%d" % (n, len(leads)), flush=True)

    t = pd.DataFrame(rows)
    avail = (t.oracle - t.lead)

    print("\n" + "=" * 72)
    print("%-28s%12s%12s" % ("", "chemistry", "+ geometry"))
    print("-" * 72)
    for lab, col in (("top pick beats the lead", "top1"),
                     ("best of top 3 beats it", "top3")):
        a = 100 * ((t["chem_%s" % col] - t.lead) > 0).mean()
        b = 100 * ((t["both_%s" % col] - t.lead) > 0).mean()
        print("%-28s%11.0f%%%11.0f%%" % (lab, a, b))
    for lab, col in (("gain captured, top pick", "top1"),
                     ("gain captured, top 3", "top3")):
        a = 100 * (t["chem_%s" % col] - t.lead).mean() / avail.mean()
        b = 100 * (t["both_%s" % col] - t.lead).mean() / avail.mean()
        print("%-28s%11.0f%%%11.0f%%" % (lab, a, b))

    diff = (t.both_top1 - t.chem_top1).values
    boot = np.array([np.mean(rng.choice(diff, len(diff), replace=True))
                     for _ in range(N_BOOT)])
    lo, hi = np.percentile(boot, [2.5, 97.5])

    print("\n" + "=" * 72)
    print("PAIRED DIFFERENCE (geometry minus chemistry, same lead)")
    print("=" * 72)
    print("\n  mean difference in the chosen lipid's delivery: %+.3f" %
          diff.mean())
    print("  95%% bootstrap interval: [%+.3f, %+.3f]" % (lo, hi))
    print("  geometry picked a better lipid in %.0f%% of leads, a worse one "
          "in %.0f%%" % (100 * (diff > 0).mean(), 100 * (diff < 0).mean()))

    print("\n" + "-" * 72)
    if lo > 0:
        print("  The interval excludes zero: geometry measurably improves")
        print("  which lipid gets chosen. This is the sentence to lead with.")
    else:
        print("  The interval includes zero. On this evidence the geometry")
        print("  does not change which lipid the model picks, even though it")
        print("  improves R2. Those two things are not the same claim, and")
        print("  saying so yourself is stronger than being asked.")


if __name__ == "__main__":
    main()
