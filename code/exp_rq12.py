"""RQ1 (order dependence) and RQ2 (forks), Sections 6.2 and 6.3.

For each dataset: pick theta* = GR's best pairwise-F1 threshold (hybrid similarity). Run each
method under R random processing orders. Report distinct outputs, mean 1-ARI to the first run,
and the spread of pairwise / k-tuple F1.

RQ2 / Theorem 3.7 test: components of the theta*-graph that are source-consistent must be resolved
identically by R-Swoosh in every order (Corollary 3.8); disagreement can only occur in
components that repeat a source. We report, per dataset, the number of components of each kind
and the fraction of each kind on which R-Swoosh runs disagree.
Writes results/rq12.csv and results/rq12_components.csv.
"""
import csv
import os
import random
import sys
from collections import defaultdict

from er_data import generate
from er_methods import METHODS, cc, mb
from er_metrics import ari, ktuple, pairwise, truth_partition
from exp_common import prepared, registry

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

R = int(os.environ.get("R", 30))
THETAS = [round(0.10 + 0.05 * i, 2) for i in range(17)]


def datasets():
    reg = registry()
    out = [(n, reg[n], None) for n in ("Geographic", "NCVoters-5", "NCVoters-10", "Alaska-camera", "Alaska-monitor")]
    out += [("Geographic", reg["Geographic"], (0.4, 0.3)), ("NCVoters-5", reg["NCVoters-5"], (0.4, 0.3))]
    for rho in (0.0, 0.1, 0.2, 0.4):
        out.append((f"Synth-K5-rho{rho}", (lambda rho=rho: generate(K=5, n_entities=400, sibling_rate=rho, seed=1)), None))
    return out


def best_theta(n, src, w, truth):
    return max((pairwise(METHODS["GR"](n, src, w, t), truth)[2], t) for t in THETAS)[1]


def restrict(partition, comp):
    return frozenset(frozenset(c) for c in partition if c & comp)


if __name__ == "__main__":
    rows, comp_rows = [], []
    for name, fn, hard in datasets():
        ds, E, src, w = prepared(name, fn, "hybrid", hard=hard)
        n = len(src); truth = truth_partition(ds)
        th = best_theta(n, src, w, truth)
        methods = {m: METHODS[m] for m in ("RS", "SEQ", "GR", "CLIP", "MB-single", "MB-average", "MB-complete")}
        methods["MB-centroid"] = lambda n_, s_, w_, t_, rng=None: mb(n_, s_, w_, t_, rng=rng, linkage="centroid", E=E)
        runs = {}
        for m, f in methods.items():
            outs = [f(n, src, w, th, rng=random.Random(1000 + r)) for r in range(R)]
            runs[m] = outs
            pf = [pairwise(o, truth)[2] for o in outs]
            kf = [ktuple(o, truth)[2] for o in outs]
            dis = sum(1 - ari(outs[0], o, n) for o in outs[1:]) / max(1, len(outs) - 1)
            row = dict(dataset=ds.name, theta=th, method=m, runs=R,
                       distinct=len({frozenset(o) for o in outs}), mean_1_minus_ari=round(dis, 5),
                       pair_f1_min=round(min(pf), 4), pair_f1_max=round(max(pf), 4),
                       tuple_f1_min=round(min(kf), 4), tuple_f1_max=round(max(kf), 4))
            rows.append(row); print(row, flush=True)
        # RQ2: component-level test of Theorem 3.7 / Corollary 3.8 on R-Swoosh runs
        comps = cc(n, src, w, th)
        stats = defaultdict(lambda: [0, 0])  # kind -> [components, disagreeing components]
        for comp in comps:
            if len(comp) < 2:
                continue
            kind = "source-consistent" if len({src[x] for x in comp}) == len(comp) else "repeats-a-source"
            variants = {restrict(o, comp) for o in runs["RS"]}
            stats[kind][0] += 1
            stats[kind][1] += len(variants) > 1
        for kind, (tot, dis) in stats.items():
            r = dict(dataset=ds.name, theta=th, kind=kind, components=tot, disagreeing=dis,
                     frac=round(dis / tot, 4) if tot else 0)
            comp_rows.append(r); print(r, flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    for fn_, data in ((os.path.join(RESULTS, "rq12.csv"), rows), (os.path.join(RESULTS, "rq12_components.csv"), comp_rows)):
        with open(fn_, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)
