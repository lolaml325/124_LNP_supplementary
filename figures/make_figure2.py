"""
FIGURE 2 - the computation behind each question.

Single framed listing, continuous line numbering, dashed separators between
sections, caption below. Follows the usual conventions for code in a paper:
monospace with indentation preserved, line numbers in the left margin, short
excerpts rather than whole programs.

Code is taken from step5_ablation.py and replicate_optimisation.py, with file
loading, argument parsing and the multi-seed loop removed. The descriptor
block shown is the four-term version run on descriptors_1100_extended.csv,
the configuration that produces R2 = 0.493.

Writes figure2_code.png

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

SANS, MONO = "Liberation Sans", "Liberation Mono"
INK, GREY = "#000000", "#6b7280"

SECTIONS = [
    ("Does lipid shape carry information beyond chemical structure?", [
        ('SHAPE = ["rg_ratio", "length_lc", "rg_tail", "tail_ext"]', None),
        ('arms = [("chemistry", ecols),', None),
        ('        ("+ shape",   ecols + SHAPE),', None),
        ('        ("+ placebo", ecols + placebo_cols)]', None),
        ('for name, cols in arms:', None),
        ('    X = d[cols].values', None),
        ('    fold_r2 = []', 'scores for this arm only'),
        ('    for train, test in grouped_folds(groups, N_FOLDS, seed):',
         'tail pairs held out whole'),
        ('        model = RandomForestRegressor(n_estimators=300,', None),
        ('                   random_state=seed, min_samples_leaf=2)', None),
        ('        model.fit(X[train], y[train])', None),
        ('        fold_r2.append(r2_score(y[test], model.predict(X[test])))',
         None),
        ('    scores[name] = np.mean(fold_r2)', '0.468 / 0.498 / 0.460'),
    ]),
    ("Can the model pick the single best change to a lead?", [
        ('X = d[ecols + SHAPE].values', 'same 214 features as above'),
        ('cand_keys  = [(hh, i_, a) for hh in heads if hh != h]',
         '19 head swaps'),
        ('cand_keys += [(h, ii, a)  for ii in isos  if ii != i_]',
         '4 first-tail'),
        ('cand_keys += [(h, i_, aa) for aa in alds  if aa != a]',
         '10 second-tail'),
        ('cand_rows  = [key_to_row[k] for k in cand_keys if k in key_to_row]',
         None),
        ('train = [j for j in range(len(d)) if j not in set(cand_rows)|{li}]',
         'hide lead + 33 analogs'),
        ('m = RandomForestRegressor(n_estimators=300, random_state=SEED,',
         None),
        ('                          min_samples_leaf=2)', None),
        ('m.fit(X[train], y[train])', 'fit on the remaining 1,066'),
        ('order = np.argsort(-m.predict(X[cand_rows]))',
         'rank the 33; order[0] is the pick'),
    ]),
    ("Does the selected compound deliver more mRNA?", [
        ('truth = y[cand_rows]', 'measured delivery, withheld until now'),
        ('rows.append({"lead": y[li], "top1": truth[order[0]]})',
         'repeated for 150 leads'),
        ('t  = pd.DataFrame(rows)', None),
        ('g1 = t.top1 - t.lead', 'gain from the first choice'),
        ('(g1 > 0).mean()', '0.89   of leads improved'),
        ('2 ** g1.mean()', '23x    mean fold change in delivery'),
    ]),
]

LH = 0.088
QH = 0.265
PAD = 0.095
CAP_H = 0.26

n_code = sum(len(c) for _, c in SECTIONS)
box_h = n_code * LH + len(SECTIONS) * QH + 2 * PAD
W = 7.5
H = box_h + CAP_H + 0.10

fig = plt.figure(figsize=(W, H), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

BX0, BX1 = 0.10, W - 0.10
BTOP = H - 0.05
ax.add_patch(Rectangle((BX0, BTOP - box_h), BX1 - BX0, box_h, fc="white",
                       ec=INK, lw=0.9, zorder=2))

X_NUM, X_CODE, X_COM = 0.46, 0.60, 4.30
ty = BTOP - PAD
ln = 0

for s, (question, lines) in enumerate(SECTIONS):
    if s > 0:
        ax.plot([BX0, BX1], [ty - 0.040, ty - 0.040], color=GREY,
                lw=0.6, ls=(0, (2.5, 2.5)), zorder=3)
    ax.text(X_CODE, ty - 0.105, question, fontsize=6.8, color=INK,
            style="italic", va="center", family=SANS, zorder=3)
    ty -= QH

    for code, comment in lines:
        ln += 1
        ax.text(X_NUM, ty - LH * 0.5, "%d" % ln, fontsize=5.5, color=GREY,
                ha="right", va="center", family=MONO, zorder=3)
        ax.text(X_CODE, ty - LH * 0.5, code, fontsize=6.1, color=INK,
                va="center", family=MONO, zorder=3)
        if comment:
            ax.text(X_COM, ty - LH * 0.5, "# " + comment, fontsize=5.8,
                    color=GREY, va="center", family=MONO, zorder=3)
        ty -= LH

ax.text(W / 2, BTOP - box_h - 0.15,
        "Fig. 2.  The computation behind each question. Excerpts; the loops "
        "over seeds and over the 150 leads are omitted.",
        fontsize=6.6, color=INK, ha="center", va="center", family=SANS)

fig.savefig(_os.path.join(HERE, "figure2_code.png"), dpi=400, facecolor="white")
print("written: figure2_code.png  (%.2f x %.2f in)" % (W, H))
