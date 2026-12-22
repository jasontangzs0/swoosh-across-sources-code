"""Data for the introduction (Example 1.1 and Figure 1).

1. Real forks on Geographic (the non-hardened benchmark, public place names): the smallest
   components of the theta*-graph that repeat a source and on which R-Swoosh's 30 runs disagree.
   Prints each record's source, text, true entity and the pairwise scores, so that Example 1.1
   uses a real fork. Writes results/intro_forks.txt.
2. Per-order accuracy: pairwise and k-tuple F1 of every one of the 30 processing orders for the
   order-dependent methods (RS, SEQ, MB-centroid) and greedy (GR), on the datasets of Figure 1.
   The same seeds as exp_rq12.py, so min/max match results/rq12.csv. Writes
   results/intro_orders.csv.
"""
import csv
import os
import random
import sys

from er_methods import METHODS, cc, mb
from er_metrics import ktuple, pairwise, truth_partition
from exp_common import prepared, registry
from exp_rq12 import R, datasets

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG_DATASETS = ("Geographic", "NCVoters-5", "Alaska-camera",
                "Geographic-hard(c0.4,s0.3)", "NCVoters-5-hard(c0.4,s0.3)")


def theta_star():
    with open(os.path.join(RES, "rq12.csv")) as f:
        return {r["dataset"]: float(r["theta"]) for r in csv.DictReader(f) if r["method"] == "GR"}


def restrict(partition, comp):
    return frozenset(frozenset(c) for c in partition if c & comp)


def forks(name="Geographic", show=12, theta=None, outname="intro_forks.txt"):
    reg = registry()
    ds, E, src, w = prepared(name, reg[name], "hybrid")
    th = theta_star()[ds.name] if theta is None else theta
    n = len(src)
    runs = [METHODS["RS"](n, src, w, th, rng=random.Random(1000 + r)) for r in range(R)]
    gr = METHODS["GR"](n, src, w, th)
    out = [f"{ds.name}, theta* = {th}, sources = {ds.source_names}\n"]
    cands = []
    for comp in cc(n, src, w, th):
        if len(comp) < 3 or len({src[x] for x in comp}) == len(comp):
            continue
        variants = {restrict(o, comp) for o in runs}
        if len(variants) > 1:
            cands.append((len(comp), sorted(comp), variants))
    cands.sort(key=lambda c: c[0])
    for size, comp, variants in cands[:show]:
        out.append(f"\n--- component of {size} records, {len(variants)} R-Swoosh variants ---")
        for x in comp:
            r = ds.records[x]
            out.append(f"  [{x}] src={ds.source_names[src[x]]:<10} entity={r.entity:<12} {r.text[:90]}")
        for i, x in enumerate(comp):
            for y in comp[i + 1:]:
                s = w.get((min(x, y), max(x, y)), 0.0)
                if s >= th:
                    out.append(f"    score({x},{y}) = {s:.3f}")
        out.append("  R-Swoosh variants: " + " | ".join(
            str(sorted(sorted(c) for c in v if len(c) > 1)) for v in variants))
        out.append("  greedy: " + str(sorted(sorted(c) for c in restrict(gr, set(comp)) if len(c) > 1)))
    out.append(f"\n{len(cands)} disagreeing components with 3+ records in total")
    text = "\n".join(out)
    with open(os.path.join(RES, outname), "w") as f:
        f.write(text + "\n")
    print(text)


def orders():
    ths = theta_star()
    with open(os.path.join(RES, "rs_own_theta.csv")) as f:
        rs_th = {r["dataset"]: float(r["theta_rs"]) for r in csv.DictReader(f)}
    rows = []
    for name, fn, hard in datasets():
        ds, E, src, w = prepared(name, fn, "hybrid", hard=hard)
        if ds.name not in FIG_DATASETS:
            continue
        n = len(src); truth = truth_partition(ds); th = ths[ds.name]
        meths = {m: METHODS[m] for m in ("RS", "SEQ", "GR")}
        meths["RS-own"] = METHODS["RS"]  # R-Swoosh at its own best threshold
        meths["MB-centroid"] = lambda n_, s_, w_, t_, rng=None: mb(n_, s_, w_, t_, rng=rng, linkage="centroid", E=E)
        for m, f in meths.items():
            t_m = rs_th[ds.name] if m == "RS-own" else th
            for r in range(R if m != "GR" else 1):
                o = f(n, src, w, t_m, rng=random.Random(1000 + r))
                rows.append(dict(dataset=ds.name, method=m, order=r, theta=t_m,
                                 pair_f1=round(pairwise(o, truth)[2], 4), tuple_f1=round(ktuple(o, truth)[2], 4)))
            print(ds.name, m, "done", flush=True)
    with open(os.path.join(RES, "intro_orders.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    if what in ("forks", "both"):
        forks()
        forks(theta=0.55, outname="intro_forks_rs_theta.txt")  # R-Swoosh's own best threshold
    if what in ("orders", "both"):
        orders()
