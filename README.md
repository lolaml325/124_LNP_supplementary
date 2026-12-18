# Geometric descriptors for ionizable lipid optimization

Supplementary code and data for the accompanying proposal.

The work asks whether descriptors of lipid shape, computed from single
molecules without molecular dynamics, carry predictive information that
standard cheminformatics descriptors do not supply, and whether a model
trained on them can select a beneficial single-component modification to a
lead ionizable lipid.

All analyses use the AGILE combinatorial library: 20 amine heads x 5 first
tails x 11 second tails = 1,100 lipids, a complete factorial. The target
variable throughout is log2 of mean luminescence of transfected cells
divided by untreated, from firefly luciferase mRNA in HeLa cells, read at
24 h on One-Glo.

---

## Authorship

Every script in this repository was written by Claude (Anthropic), via
Claude Code. Each file carries that line in its docstring.

## Not included

The code that generates the geometric
descriptors from SMILES is not here; the descriptor tables in `data/` are
its output. The ablation script that produced the manuscript's reported
R-squared values is also not here, and `analysis/ablation.py` was written
from the described design. Agreement between them is therefore evidence,
and not a guarantee that the same code ran.

---

## Running

```
pip install -r requirements.txt
python analysis/paired_shape_test.py
```

Every script is self-contained, takes no arguments, and resolves `data/`
from its own location, so it can be run from any working directory. Output
tables are written to `results/`, which is created on first run and is not
tracked.

Set `QUICK=1` to run any script on a reduced number of seeds or leads. This
is for checking that the repository works, and the numbers it prints are not
the reported ones. Leaving it unset reproduces the full configuration.

```
QUICK=1 python analysis/ablation_tail_ext.py     # a minute
python analysis/ablation_tail_ext.py             # 300 model fits
```

Random forests use 300 trees and `min_samples_leaf=2` throughout.
Cross-validation is grouped by tail pair, so no tail combination appears in
both training and test folds. Seeds are fixed in each script.

| script | model fits at full configuration |
|---|---|
| `analysis/ablation.py` | 300 |
| `analysis/ablation_tail_ext.py` | 300 |
| `analysis/paired_shape_test.py` | 300 |
| `analysis/optimisation_as_run.py` | 240 |
| `analysis/geometry_value_paired.py` | 300 |
| `analysis/optimisation_chemistry_only.py` | 120 |
| `analysis/optimisation_with_shape.py` | 120 |
| `verification/reproduce_figure2_numbers.py` | 300 |
| `verification/which_component_is_picked.py` | 150 |
| `verification/packing_parameter_vs_delivery.py` | none; correlations only |
| `verification/descriptor_blindness.py` | none; counting only |
| `verification/random_selection_baseline.py` | none; random draws only |
| `verification/compare_descriptor_files.py` | none; correlations only |

---

## analysis/

**`ablation.py`** — trains the same model on the same 1,100 lipids while
changing only which columns it may see: the 210 chemistry descriptors
alone, plus head size, plus tail geometry, plus the collective proxies,
plus both, and plus an equally sized block of random numbers as a control.
Ten seeds, five grouped folds. `TRAIN_FRACTIONS` is set to the full
training set only; the learning-curve sweep it supports is switched off.

**`ablation_tail_ext.py`** — the same experiment with `tail_ext` added to
the tail-geometry block and reading the ten-conformer descriptor table.
This matters: without `tail_ext` the tail-geometry block moves
cross-validated R-squared from 0.468 to 0.466, and with it the same block
reaches 0.493. One descriptor carries the entire effect. The placebo arm
stays below baseline in both.

**`paired_shape_test.py`** — the decisive comparison. For each of 150
leads, two models are trained on identical data differing only in the four
shape columns, and both rank the same withheld candidates. Pairing removes
the lead-to-lead variation that otherwise swamps a difference of this size.
Chemistry alone improves the lead in 88% of leads; adding shape gives 89%.
The paired difference is +0.254 log2 with a median of zero, Wilcoxon
p = 0.43, and a bootstrap interval of [-0.123, +0.669] that contains zero.
The two models select the same compound for 97 of the 150 leads.

**`optimisation_as_run.py`** — the configuration used in the project's own
optimization run, which differs from `paired_shape_test.py` in its lead
pool, its descriptor table and its feature subset: 120 leads drawn with
`default_rng(0)` from the 990 compounds below the 90th percentile of
delivery, the nine-column geometry subset, and the fifty-conformer table.
The lead set reproduces exactly, at a mean starting score of 4.3672.
Chemistry alone improves 89.2% of leads, 25.5-fold; adding the nine
geometry columns gives 90.0%, 25.9-fold. The headline result therefore
survives a change of lead pool, descriptor table and feature set, and
geometry is worth about one percentage point under either. The larger fold
change follows from the restricted pool: those leads start lower, at 4.367
against 5.07, so there is more room above them.

**`geometry_value_paired.py`** — the same design run against `tail_ext`
alone.

**`optimisation_chemistry_only.py`** and **`optimisation_with_shape.py`** —
the lead-optimization experiment written independently from the described
design, as a check that the result does not depend on one implementation.
For each lead the lead and all 33 of its single-change analogs are withheld,
a fresh model is trained on the remaining 1,066, and the 33 are ranked on
predicted delivery. Measured delivery is used only afterward, to score the
selection.

## verification/

**`reproduce_figure2_numbers.py`** — executes the code printed in Figure 2
and checks that it returns the values printed beside it.

**`which_component_is_picked.py`** — records which component the top-ranked
change alters. Across 150 leads the model selects a head swap 82 times, a
second tail 40 times, and a first tail 28 times. Of those 28 first-tail
picks, 26 choose the unsaturated chain. Head swaps are 19 of the 33
candidates available per lead, so their share of selections is close to
what availability alone would give.

**`packing_parameter_vs_delivery.py`** — tests the packing parameter
P = v / (a0 * lc) directly. Within the AGILE library P does not track
delivery (r = -0.030, not significant), and the magnitude of the change in
P across the 220 matched pairs does not predict the magnitude of the
delivery gain (r = -0.008). On the 48 lipids of the external set, which
span distinct published chemistries, the same quantity predicts delivery
strongly (r = +0.771, p = 1.5e-10). AGILE is a single combinatorial series
on one scaffold, and packing geometry has little left to discriminate
within it.

The matched-pair result this script also reports is the most robust
observation in the project: substituting the 18:1 cis first tail for 18:0,
with the head and second tail held fixed, raises delivery by +1.117 log2
(2.17-fold) in 174 of 220 pairs, Wilcoxon p = 4.7e-16.

**`descriptor_blindness.py`** — counts the standard descriptors that return
the same value for both members of all 220 matched pairs. 137 are identical
bit for bit, and 150 to floating-point tolerance. Of the 137, 86 are
constant across the whole library and so say nothing about any lipid; the
remaining **51** vary elsewhere and are blind to this change alone.

**`random_selection_baseline.py`** — the control the model's hit rate is
quoted against. Drawing one of the 33 analogs at random, 200 times per
lead, over the same 150 leads, improves the lead in **52.0%** of cases,
mean gain +0.221 log2. Nothing is fitted.

**`compare_descriptor_files.py`** — checks whether the two descriptor
tables measure the same thing. They do not; see below.

## figures/

`make_figure1.py` and `make_figure2.py` redraw the two figures and
overwrite the PNG files beside them. Both write at 400 dpi and need RDKit
for the structures. The committed PNGs are the ones in the proposal, and
re-running either script reproduces its file byte for byte.

## data/

| file | contents |
|---|---|
| `AGILE_1100_CURATED.csv` | library: identifiers, components, SMILES, measured delivery |
| `AGILE_1100_expert210.csv` | the 210 standard cheminformatics descriptors |
| `descriptors_1100.csv` | geometric descriptors, averaged over 50 conformers |
| `descriptors_1100_extended.csv` | geometric descriptors, 10 conformers, includes `tail_ext` |
| `descriptors_54_external.csv` | the external set, with measured delivery and the same descriptors |

Each lipid's descriptors are averaged over the number of conformers in its
`n_shapes_used` column, 50 in one table and 10 in the other.

**The embedding algorithm and force field are not recorded.** They cannot
be recovered from these files, the generation code is not available, and so
they are deliberately not named here. What the data does support is that no
molecular dynamics was involved: generation took a median of 56 s per lipid
at 50 conformers and 12 s at 10, scaling with the conformer count as
expected, against the roughly four days per system that Collins et al.
report for their simulations.

### The two descriptor tables are not interchangeable

`descriptors_1100.csv` and `descriptors_1100_extended.csv` cover the same
1,100 lipids and are named for their conformer counts, 50 and 10. Averaging
more conformers of one distribution should leave the mean where it is, so
the two ought to agree. Run `verification/compare_descriptor_files.py` and
they do not: 15 of the 17 shared descriptors differ, the means shift in one
direction instead of scattering, and correlations run as low as 0.08. The
only two that agree are `v_tanford` and `tail_mismatch`, which are computed
from a formula and a carbon count with no conformer involved.

The practical consequence is that every conformer-derived quantity depends
on which table produced it. `length_lc` falls by 0.33 A across the matched
pairs in the 50-conformer table and by 1.30 A in the 10-conformer one. The
reported R-squared values come from the 10-conformer table, since
`tail_ext` exists only there.

Resolving this needs the descriptor-generation code, which is not in this
repository.

`circular_matrix.npy` is named in the ablation scripts as an optional
Morgan-fingerprint reference arm. It is not included, and both scripts skip
that arm when it is absent.

The underlying AGILE measurements are from Xu et al., *Nature
Communications* 15 (2024), doi:10.1038/s41467-024-50619-z. The external set
derives from Collins et al., *Nature Communications* 17:2464 (2026),
doi:10.1038/s41467-026-68818-1. Check the terms attached to both before
redistributing these tables.
