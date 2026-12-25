# Swoosh Across Sources: code and results

Code, saved results and generated tables and figures for the paper *Swoosh Across Sources: Generic Entity Resolution over Duplicate-Free Data Sources*. Table, figure, theorem and section numbers below refer to the paper. Table 7 and the appendices are in its extended version.

## Set up

You need Python 3.9, 3.10 or 3.11 and about 3 GB of disk space. The paper used Python 3.9.

```bash
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Do not use Python 3.12 or later. Its `sum()` rounds differently, which changes the last digit of two entries in Table 7.

## Rebuild the tables and figures (no data needed)

This takes under a minute and reads only `results/`.

```bash
.venv/bin/python code/make_tables.py
.venv/bin/python code/make_figures.py
.venv/bin/python code/make_dense.py
git diff --stat output/tables
```

The last command should print nothing. The figure files can differ in their metadata even when the images are the same.

## Check the theorems numerically (no data needed)

Each script tests a result on small instances and takes under a minute.

| Script | Checks |
|---|---|
| `check_uniqueness.py` | Theorem 3.7 (unique if and only if no fork is reachable) and Theorem 4.5 (mutual-best merging) |
| `check_scswoosh.py` | Theorem 4.7 and Proposition 4.8 (SC-Swoosh: output, cost bound, lower bound) |
| `check_tight_bound.py` | Lemma 5.4, Theorem 5.5 and Proposition 5.6 (the factor 1/K and its tightness) |
| `check_zhang_thm41.py`, `find_k3_witness.py` | Section 5.3 (counterexamples to the published factor 1/2) |
| `check_greedy_bound.py` | Appendix C.5 (the weaker bound from the repaired dual) |

## Get the data

```bash
.venv/bin/python code/get_data.py
.venv/bin/python code/smoke_test.py
```

`get_data.py` downloads about 235 MB from the official sites and checks every archive against its SHA-256. If a site is down, download the files by hand from the pages below, put them in `data/raw/leipzig/` or `data/raw/alaska/`, and run the script again.

| Dataset | Source | Licence |
|---|---|---|
| Geographic Settlements, NC Voters 5 and 10, DBLP-ACM | [Leipzig benchmark page](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) | CC BY 4.0 |
| Alaska camera and monitor | [merialdo/research.alaska](https://github.com/merialdo/research.alaska) | MIT |

NC Voters is built from real voter records. The files in `results/` refer to its records by number and contain no names or addresses. Please keep it that way if you share new results.

## Rerun the experiments

Run the scripts in this order, because later ones read `results/rq12.csv` (the thresholds) and `results/rs_own_theta.csv`. They overwrite the saved files in `results/`. Several take 15 to 25 minutes on one core.

| Command | Used in |
|---|---|
| `exp_rq12.py` | thresholds for everything below, Table 2 |
| `exp_rs_theta.py` | R-Swoosh at its own best threshold, Figure 3 |
| `exp_rq34.py` | Table 4 |
| `exp_rq3_bound.py` | Table 5, Figure 3c |
| `exp_rq56.py` | Figure 5a, Table 6, Figure 7 |
| `exp_dense.py runs DATASET` | Figure 3, Table 4, Table 7 |
| `exp_dense.py sweep DATASET` | Figure 4 |
| `exp_dense.py percomp` | Figure 5b |
| `exp_dense.py ties` | Table 4 |
| `exp_dense.py thsweep DATASET` | Figure 6 |
| `exp_forks.py DATASET` | Table 3 |
| `check_greedy_misses.py` | text of Section 6.2 |
| `exp_intro_fig.py` | Example 1.1, Figure 1b |

`DATASET` is one of `Geographic`, `NCVoters-5`, `NCVoters-10`, `Alaska-camera`, `Alaska-monitor`, `Geographic-hard`, `NCVoters-5-hard`, `Synth-K5-rho0.0`, `Synth-K5-rho0.1`, `Synth-K5-rho0.2` and `Synth-K5-rho0.4`. Give it exactly where the table shows it, and run those commands once per dataset.

**What to expect.** Sentence embeddings differ between machines at about the seventh decimal, which can change which equally similar pairs are kept as candidates. We recomputed the embeddings and candidate scores of all 11 datasets from the raw archives on a second machine (Linux instead of macOS):

- At the thresholds of the paper, no pairwise or k-tuple F1 of greedy, CLIP or mutual-best merging with single, average or complete linkage changed by more than 0.002.
- Single runs of the order-dependent baselines (R-Swoosh and SEQ) can move more, by up to 0.017 in F1 on the dataset we checked. Their means over the orders moved by less than 0.005.
- The counts of tied best partners in Table 4 depend on exact equality of scores and do change. For example, the tied forks went from 4 to 5 on Geographic and from 6 to 8 on Geographic-H.
- The evaluation counts in Table 6 can change slightly, and running times depend on the machine.

## Folders

| Path | Contents |
|---|---|
| `code/scswoosh.py` | SC-Swoosh (Algorithm 2) |
| `code/er_methods.py` | The baselines and mutual-best merging |
| `code/er_data.py`, `code/er_sim.py`, `code/er_metrics.py`, `code/exp_common.py` | Data, similarity and blocking, metrics, shared setup |
| `code/exp_*.py`, `code/check_*.py`, `code/make_*.py` | Experiments, checks, tables and figures |
| `results/` | Saved results behind every table and figure |
| `output/` | The tables and figures as they appear in the paper |

## Licence and citation

The code is released under the [MIT licence](LICENSE). The datasets keep their own licences, listed in the data table above, and so do the short record excerpts in some files in `results/`.

If you use this code, please cite the paper:

> Mayank Kejriwal and Zhisheng Tang. *Swoosh Across Sources: Generic Entity Resolution over Duplicate-Free Data Sources*. Manuscript, 2026.

```bibtex
@misc{KejriwalTang2026Swoosh,
  author = {Mayank Kejriwal and Zhisheng Tang},
  title  = {Swoosh Across Sources: Generic Entity Resolution over Duplicate-Free Data Sources},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/jasontangzs0/swoosh-across-sources-code}
}
```
