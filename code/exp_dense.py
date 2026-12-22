"""Data for Figures 3 to 6 and Table 4.

Three independent parts, each writing its own CSV, so they can run in parallel:

  python3 exp_dense.py runs      -> results/dense_runs.csv, results/dense_ties.csv
      Every method on every dataset at theta* (from results/rq12.csv), plus R-Swoosh at its own best
      threshold (results/rs_own_theta.csv). RS, SEQ and every MB variant run in 30 processing orders
      with the seeds of exp_rq12.py (1000 + r), so distinct-output counts and F1 ranges reproduce
      results/rq12.csv. GR and CLIP are deterministic and run once. Every run stores pairwise P/R/F1,
      k-tuple P/R/F1 and W at theta* (the objective of the quality table, whatever threshold the
      method ran at). dense_ties.csv counts exact ties among the matching scores.

  python3 exp_dense.py sweep     -> results/fork_sweep.csv
      Thresholds 0.2 to 0.8 in steps of 0.1 on every dataset. For each threshold: components of the
      theta-graph with two or more records, split into source-consistent ones and ones that repeat a
      source; R-Swoosh in 30 orders (distinct outputs, mean 1-ARI to the first run, components on
      which the runs disagree, by kind); MB-single in 30 orders (distinct outputs).

  python3 exp_dense.py percomp   -> results/percomp.csv
      Every connected component of the theta*-graph with 2 to 30 records: exact OPT by integer
      programming (exp_rq34.opt_component), and the W of greedy, CLIP, MB-average and MB-complete
      restricted to the component.
"""
import csv
import os
import random
import sys
from collections import defaultdict

from er_methods import METHODS, W, cc, mb
from er_metrics import ari, ktuple, pairwise, truth_partition
from exp_common import prepared
from exp_rq12 import datasets
from exp_rq34 import opt_component

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
R = 30
SWEEP = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def thetas():
    with open(os.path.join(RES, "rq12.csv")) as f:
        star = {r["dataset"]: float(r["theta"]) for r in csv.DictReader(f) if r["method"] == "GR"}
    with open(os.path.join(RES, "rs_own_theta.csv")) as f:
        own = {r["dataset"]: float(r["theta_rs"]) for r in csv.DictReader(f)}
    return star, own


def restrict(partition, comp):
    return frozenset(frozenset(c) for c in partition if c & comp)


ONLY = sys.argv[2] if len(sys.argv) > 2 else None


def selected():
    for name, fn, hard in datasets():
        tag = name if hard is None else f"{name}-hard"
        if ONLY is None or ONLY == tag:
            yield name, fn, hard


def write(name, rows):
    if ONLY is not None:
        name = name.replace(".csv", f"__{ONLY}.csv")
    with open(os.path.join(RES, name), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


def part_runs():
    star, own = thetas()
    rows, ties = [], []
    for name, fn, hard in selected():
        ds, E, src, w = prepared(name, fn, "hybrid", hard=hard)
        n = len(src); truth = truth_partition(ds); th = star[ds.name]
        meths = [("RS", METHODS["RS"], th, R), ("RS-own", METHODS["RS"], own[ds.name], R),
                 ("SEQ", METHODS["SEQ"], th, R), ("CLIP", METHODS["CLIP"], th, 1), ("GR", METHODS["GR"], th, 1),
                 ("MB-single", METHODS["MB-single"], th, R), ("MB-average", METHODS["MB-average"], th, R),
                 ("MB-complete", METHODS["MB-complete"], th, R),
                 ("MB-centroid", (lambda n_, s_, w_, t_, rng=None: mb(n_, s_, w_, t_, rng=rng, linkage="centroid", E=E)), th, R)]
        for m, f, t, runs in meths:
            first = None
            for r in range(runs):
                out = f(n, src, w, t, rng=random.Random(1000 + r))
                pp, pr, pf = pairwise(out, truth)
                kp, kr, kf = ktuple(out, truth)
                if first is None:
                    first = out
                rows.append(dict(dataset=ds.name, method=m, order=r, theta=t, theta_star=th,
                                 pair_p=round(pp, 4), pair_r=round(pr, 4), pair_f1=round(pf, 4),
                                 tuple_p=round(kp, 4), tuple_r=round(kr, 4), tuple_f1=round(kf, 4),
                                 W=round(W(out, w, th), 4), one_minus_ari_to_first=round(1 - ari(first, out, n), 6),
                                 signature=hash(frozenset(out)) & 0xffffffff))
            print(ds.name, m, "done", flush=True)
        # exact ties among matching scores: records whose two best compatible partners at or above
        # theta* have the same score, and score values shared by two or more matching pairs
        best = defaultdict(list)
        vals = defaultdict(int)
        for (i, j), s in w.items():
            if s >= th:
                best[i].append(s); best[j].append(s); vals[s] += 1
        rec_ties = sum(1 for v in best.values() if len(v) >= 2 and sorted(v)[-1] == sorted(v)[-2])
        ties.append(dict(dataset=ds.name, theta_star=th, matching_pairs=sum(vals.values()),
                         records_with_tied_best=rec_ties,
                         pairs_with_shared_score=sum(c for c in vals.values() if c >= 2)))
        write("dense_runs.csv", rows)
        write("dense_ties.csv", ties)


def part_sweep():
    rows = []
    for name, fn, hard in selected():
        ds, E, src, w = prepared(name, fn, "hybrid", hard=hard)
        n = len(src)
        for th in SWEEP:
            comps = [c for c in cc(n, src, w, th) if len(c) >= 2]
            kinds = {c: ("sc" if len({src[x] for x in c}) == len(c) else "rep") for c in comps}
            rs = [METHODS["RS"](n, src, w, th, rng=random.Random(1000 + r)) for r in range(R)]
            dis = sum(1 - ari(rs[0], o, n) for o in rs[1:]) / (R - 1)
            disagree = defaultdict(int)
            for c in comps:
                if len({restrict(o, c) for o in rs}) > 1:
                    disagree[kinds[c]] += 1
            mbs = {frozenset(METHODS["MB-single"](n, src, w, th, rng=random.Random(1000 + r))) for r in range(R)}
            rows.append(dict(dataset=ds.name, K=ds.K, theta=th, components=len(comps),
                             sc_components=sum(1 for k in kinds.values() if k == "sc"),
                             rep_components=sum(1 for k in kinds.values() if k == "rep"),
                             rs_distinct=len({frozenset(o) for o in rs}), rs_mean_1_minus_ari=round(dis, 6),
                             rs_disagree_sc=disagree["sc"], rs_disagree_rep=disagree["rep"],
                             mb_single_distinct=len(mbs)))
            print(rows[-1], flush=True)
            write("fork_sweep.csv", rows)


def part_percomp():
    star, _ = thetas()
    rows = []
    for name, fn, hard in datasets():
        ds, E, src, w = prepared(name, fn, "hybrid", hard=hard)
        n = len(src); th = star[ds.name]
        outs = {m: METHODS[m](n, src, w, th, rng=random.Random(1000)) for m in ("GR", "CLIP", "MB-average", "MB-complete")}
        for comp in cc(n, src, w, th):
            if not 2 <= len(comp) <= 30:
                continue
            o = opt_component(comp, src, w, th)
            if not o or o <= 1e-12:
                continue
            row = dict(dataset=ds.name, K=ds.K, size=len(comp), sources=len({src[x] for x in comp}), opt=round(o, 5))
            for m, p in outs.items():
                row[f"W_{m}"] = round(W(list(restrict(p, comp)), w, th), 5)
            rows.append(row)
        print(ds.name, "components", sum(1 for r in rows if r["dataset"] == ds.name), flush=True)
        write("percomp.csv", rows)




def part_ties():
    """Tied best partners at theta*: records whose best matching partner is not unique, and the
    subset where two tied best partners come from the same source (a tied fork, the only kind of
    tie that can make mutual-best merging order dependent). Writes results/dense_ties2.csv."""
    star, _ = thetas()
    rows = []
    for name, fn, hard in datasets():
        ds, E, src, w = prepared(name, fn, "hybrid", hard=hard)
        th = star[ds.name]
        nb = defaultdict(list)
        for (i, j), s in w.items():
            if s >= th:
                nb[i].append((s, j)); nb[j].append((s, i))
        tied = tied_fork = 0
        for x, lst in nb.items():
            top = max(s for s, _ in lst)
            best = [y for s, y in lst if s == top]
            if len(best) >= 2:
                tied += 1
                srcs = [src[y] for y in best]
                tied_fork += len(set(srcs)) < len(srcs)
        rows.append(dict(dataset=ds.name, theta_star=th, matched_records=len(nb), tied_best=tied, tied_fork=tied_fork))
        print(rows[-1], flush=True)
    write("dense_ties2.csv", rows)


THGRID = [round(0.20 + 0.05 * i, 2) for i in range(13)]
R_SWEEP = 5


def part_thsweep():
    """Threshold sensitivity (Figure 6). Every method at every theta in 0.20..0.80 (step
    0.05). RS, SEQ and MB-centroid in 5 random orders (seeds 1000 + r), the order-independent
    methods once. Pairwise and k-tuple F1. Writes results/thsweep.csv (or thsweep__<tag>.csv)."""
    rows = []
    for name, fn, hard in selected():
        ds, E, src, w = prepared(name, fn, "hybrid", hard=hard)
        n = len(src); truth = truth_partition(ds)
        meths = [("RS", METHODS["RS"], R_SWEEP), ("SEQ", METHODS["SEQ"], R_SWEEP), ("CLIP", METHODS["CLIP"], 1),
                 ("GR", METHODS["GR"], 1), ("MB-single", METHODS["MB-single"], 1),
                 ("MB-average", METHODS["MB-average"], 1), ("MB-complete", METHODS["MB-complete"], 1),
                 ("MB-centroid", (lambda n_, s_, w_, t_, rng=None: mb(n_, s_, w_, t_, rng=rng, linkage="centroid", E=E)), R_SWEEP)]
        for th in THGRID:
            for m, f, runs in meths:
                for r in range(runs):
                    out = f(n, src, w, th, rng=random.Random(1000 + r))
                    _, _, pf = pairwise(out, truth)
                    _, _, kf = ktuple(out, truth)
                    rows.append(dict(dataset=ds.name, method=m, theta=th, order=r,
                                     pair_f1=round(pf, 4), tuple_f1=round(kf, 4)))
            print(ds.name, th, "done", flush=True)
            write("thsweep.csv", rows)


if __name__ == "__main__":
    {"runs": part_runs, "sweep": part_sweep, "percomp": part_percomp, "ties": part_ties, "thsweep": part_thsweep}[sys.argv[1]]()
