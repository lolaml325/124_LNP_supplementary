"""
STEP 5 - THE ABLATION

The experiment. Train the same model on the same 1,100 lipids several
times over, changing ONLY which columns it is allowed to see, and report
whether the versions that can see the packing numbers predict better.

The arms:
    baseline      the 210 standard chemistry descriptors
    + headsize    baseline plus head size alone  (the control)
    + P           baseline plus single-molecule shape
    + C           baseline plus the collective proxies
    + P + C       baseline plus both
    + placebo     baseline plus random numbers   (must show NO gain)
    fingerprint   Morgan + Expert, as a reference ceiling (optional)

Needs in the same folder:
    AGILE_1100_CURATED.csv
    AGILE_1100_expert210.csv
    descriptors_1100_extended.csv   (ten conformers, tails all-trans;
                                     the only file carrying tail_ext)
    circular_matrix.npy           (optional - for the fingerprint arm)

Run it with:
    python step5_ablation.py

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
import time
import json

import numpy as np

try:
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import r2_score, mean_squared_error
    from scipy.stats import spearmanr
except ImportError as e:
    print(f"Missing a package: {e}")
    print("Run:  pip install pandas scikit-learn scipy")
    sys.exit(1)


# ===============================================================
# SETTINGS
# ===============================================================
N_SEEDS        = 1 if _os.environ.get("QUICK") else 10
N_FOLDS        = 5
TRAIN_FRACTIONS = [1.00]   # full training set only
N_TREES        = 300
TARGET         = "Target"
# How to group the folds. Options, all built below:
#   "amine_head"  hold out whole head groups     (20 groups) - hardest
#   "aldehyde"    hold out whole aldehydes       (11 groups)
#   "tail_pair"   hold out isocyanide+aldehyde   (55 groups) - recommended
GROUP_COL      = "tail_pair"
OUT_FILE       = result("ablation_tail_ext_results.csv")

# which of our columns go in which block.
# step4_collinearity.py prints the lists it recommends - paste them here.
# v_tanford dropped: r = 0.946 with expert_121, redundant.
# tail_ext added: without it this block adds nothing (0.466 vs a
# 0.468 baseline). It carries the whole effect.
# length_lc and rg_tail added: they are the descriptors that actually
# respond to a cis double bond (-0.48 and -0.29 SD on matched C4/C5 pairs).
BLOCK_P        = ["rg_ratio", "length_lc", "rg_tail", "tail_ext"]
BLOCK_C        = ["a_core", "mu_axial_abs", "mu_total",
                  "u_dd_kT_eps5", "tail_mismatch", "mu_axial_sd"]
HEADSIZE_ONLY  = ["rg_head"]


# ===============================================================
# Loading
# ===============================================================
def load_everything():
    need = [data("AGILE_1100_CURATED.csv"), data("AGILE_1100_expert210.csv"),
            data("descriptors_1100_extended.csv")]
    for f in need:
        if not os.path.exists(f):
            print(f"Can't find {f}")
            sys.exit(1)

    main = pd.read_csv(data("AGILE_1100_CURATED.csv"))
    expert = pd.read_csv(data("AGILE_1100_expert210.csv"))
    desc = pd.read_csv(data("descriptors_1100_extended.csv"))

    # build the grouping columns so GROUP_COL can be switched in one word
    main["tail_pair"] = (main.isocyanide.astype(str) + "_"
                         + main.aldehyde.astype(str))
    if GROUP_COL not in main.columns:
        print(f"  GROUP_COL '{GROUP_COL}' is not a column. Options: "
              f"amine_head, isocyanide, aldehyde, tail_pair")
        sys.exit(1)

    if "error" in desc.columns:
        n_bad = (~(desc.error.isna() | (desc.error == ""))).sum()
        if n_bad:
            print(f"  {n_bad} lipid(s) failed measurement and will be dropped")

    expert_cols = [c for c in expert.columns if c.startswith("expert_")]
    our_cols = [c for c in BLOCK_P + BLOCK_C + HEADSIZE_ONLY if c in desc.columns]
    missing = [c for c in BLOCK_P + BLOCK_C + HEADSIZE_ONLY if c not in desc.columns]
    if missing:
        print(f"  WARNING: not in descriptors file: {missing}")

    df = (main[["Lipid", GROUP_COL, TARGET]]
          .merge(expert[["Lipid"] + expert_cols], on="Lipid", how="inner")
          .merge(desc[["Lipid"] + our_cols], on="Lipid", how="inner"))

    before = len(df)
    df = df.dropna(subset=[TARGET] + our_cols + expert_cols)
    print(f"  usable lipids: {len(df)} (dropped {before - len(df)} with gaps)")

    fp = None
    if os.path.exists(data("circular_matrix.npy")):
        M = np.load(data("circular_matrix.npy"))
        if len(M) == len(main):
            fp_df = pd.DataFrame(M, columns=[f"fp_{i}" for i in range(M.shape[1])])
            fp_df.insert(0, "Lipid", main.Lipid.values)
            df = df.merge(fp_df, on="Lipid", how="inner")
            fp = [c for c in df.columns if c.startswith("fp_")]
            print(f"  fingerprint arm available ({len(fp)} bits)")

    return df, expert_cols, our_cols, fp


# ===============================================================
# Grouped folds, reshuffled per seed
# ===============================================================
def grouped_folds(groups, n_folds, seed):
    """
    Split so that every lipid sharing a head group lands on the same side.
    Shuffling WHICH groups go together is what the seed changes.
    """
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


def subsample_by_group(train_idx, groups, fraction, seed):
    """Keep a fraction of the TRAINING groups - whole groups, never split."""
    if fraction >= 0.999:
        return train_idx
    rng = np.random.default_rng(seed + 9973)
    g_train = np.array([groups[i] for i in train_idx])
    uniq = np.array(sorted(set(g_train)))
    rng.shuffle(uniq)
    keep_n = max(2, int(round(len(uniq) * fraction)))
    keep = set(uniq[:keep_n])
    return np.array([i for i in train_idx if groups[i] in keep])


# ===============================================================
# One arm
# ===============================================================
def run_arm(name, cols, df, y, groups, rng_master):
    rows = []
    for frac in TRAIN_FRACTIONS:
        for seed in range(N_SEEDS):
            fold_r2, fold_rmse, fold_rho = [], [], []
            for train, test in grouped_folds(groups, N_FOLDS, seed):
                tr = subsample_by_group(train, groups, frac, seed)
                if len(tr) < 30:
                    continue
                X = df[cols].values
                model = RandomForestRegressor(
                    n_estimators=N_TREES, random_state=seed,
                    n_jobs=-1, min_samples_leaf=2)
                model.fit(X[tr], y[tr])
                pred = model.predict(X[test])
                fold_r2.append(r2_score(y[test], pred))
                fold_rmse.append(float(np.sqrt(mean_squared_error(y[test], pred))))
                rho = spearmanr(y[test], pred).statistic
                fold_rho.append(float(rho) if np.isfinite(rho) else np.nan)
            if fold_r2:
                rows.append({
                    "arm": name, "n_features": len(cols),
                    "train_fraction": frac, "seed": seed,
                    "r2": float(np.mean(fold_r2)),
                    "rmse": float(np.mean(fold_rmse)),
                    "spearman": float(np.nanmean(fold_rho)),
                })
    return rows


# ===============================================================
def main():
    print("=" * 76)
    print("ABLATION")
    print("=" * 76)
    print("\nLoading:")
    df, expert_cols, our_cols, fp_cols = load_everything()

    y = df[TARGET].values.astype(float)
    groups = df[GROUP_COL].values
    print(f"  grouping by {GROUP_COL}: {len(set(groups))} groups -> "
          f"{N_FOLDS} folds, {N_SEEDS} seeds each")

    # placebo: random columns, same count as P + C together
    n_placebo = len([c for c in BLOCK_P + BLOCK_C if c in df.columns])
    rng = np.random.default_rng(12345)
    for i in range(n_placebo):
        df[f"placebo_{i}"] = rng.normal(size=len(df))
    placebo_cols = [f"placebo_{i}" for i in range(n_placebo)]

    P = [c for c in BLOCK_P if c in df.columns]
    C = [c for c in BLOCK_C if c in df.columns]
    H = [c for c in HEADSIZE_ONLY if c in df.columns]

    arms = [
        ("baseline",     expert_cols),
        ("+ headsize",   expert_cols + H),
        ("+ P",          expert_cols + P),
        ("+ C",          expert_cols + C),
        ("+ P + C",      expert_cols + P + C),
        ("+ placebo",    expert_cols + placebo_cols),
    ]
    if fp_cols:
        arms.append(("fingerprint", expert_cols + fp_cols))

    total_fits = len(arms) * len(TRAIN_FRACTIONS) * N_SEEDS * N_FOLDS
    print(f"  {len(arms)} arms, about {total_fits} model fits\n")

    all_rows = []
    t0 = time.time()
    for i, (name, cols) in enumerate(arms, 1):
        t1 = time.time()
        rows = run_arm(name, cols, df, y, groups, rng)
        all_rows += rows
        full = [r["r2"] for r in rows if r["train_fraction"] == 1.0]
        print(f"  [{i}/{len(arms)}] {name:<14} {len(cols):>5} features   "
              f"R2 = {np.mean(full):.4f} +/- {np.std(full):.4f}   "
              f"({time.time()-t1:.0f}s)")

    res = pd.DataFrame(all_rows)
    res.to_csv(OUT_FILE, index=False)

    # ---------- the table ----------
    full = res[res.train_fraction == 1.0]
    summary = (full.groupby("arm")
                   .agg(r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                        rmse=("rmse", "mean"), rho=("spearman", "mean"),
                        n_features=("n_features", "first"))
                   .reindex([a[0] for a in arms]))

    base_r2 = summary.loc["baseline", "r2_mean"]
    base_sd = summary.loc["baseline", "r2_sd"]

    print("\n" + "=" * 76)
    print("RESULT - trained on all the data")
    print("=" * 76)
    print(f"{'arm':<14}{'features':>9}{'R2':>9}{'+/-':>8}{'vs base':>9}"
          f"{'RMSE':>8}{'rho':>7}")
    print("-" * 76)
    for arm in summary.index:
        r = summary.loc[arm]
        delta = r.r2_mean - base_r2
        mark = ""
        if arm != "baseline":
            if abs(delta) > 2 * base_sd:
                mark = "  *" if delta > 0 else "  (worse)"
        print(f"{arm:<14}{int(r.n_features):>9}{r.r2_mean:>9.4f}"
              f"{r.r2_sd:>8.4f}{delta:>+9.4f}{r.rmse:>8.3f}{r.rho:>7.3f}{mark}")

    print(f"\nNoise floor: the baseline varies by +/- {base_sd:.4f} across seeds,")
    print(f"so a difference smaller than about {2*base_sd:.4f} is not detectable.")

    # ---------- the checks ----------
    print("\n" + "=" * 76)
    print("CHECKS")
    print("=" * 76)
    plac = summary.loc["+ placebo", "r2_mean"] - base_r2
    if abs(plac) <= 2 * base_sd:
        print(f"  PASS  placebo moved R2 by {plac:+.4f}, within noise, as it must")
    else:
        print(f"  FAIL  placebo moved R2 by {plac:+.4f} - the pipeline is leaking.")
        print("        Random numbers cannot help. Do not trust any other row.")

    # ---------- the learning curve ----------
    print("\n" + "=" * 76)
    print("LEARNING CURVE - R2 by how much training data the model got")
    print("=" * 76)
    piv = (res.groupby(["arm", "train_fraction"]).r2.mean().unstack()
              .reindex([a[0] for a in arms]))
    print(f"{'arm':<14}" + "".join(f"{int(f*100):>10}%" for f in TRAIN_FRACTIONS))
    print("-" * 76)
    for arm in piv.index:
        print(f"{arm:<14}" + "".join(f"{piv.loc[arm, f]:>11.4f}"
                                     for f in TRAIN_FRACTIONS))
    print("\nIf the packing arms beat the baseline most at 25% and the gap")
    print("closes by 100%, the physics is helping the model learn from less")
    print("data - which is the interesting result.")

    print(f"\nEvery number written to {OUT_FILE}")
    print(f"Total time: {(time.time()-t0)/60:.1f} minutes")


if __name__ == "__main__":
    main()
