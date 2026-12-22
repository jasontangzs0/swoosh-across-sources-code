"""RQ3 (quality against the optimum) and RQ4 (reducibility in practice), Sections 6.3 and 6.4.

RQ3: at theta* (GR's best threshold), split the theta*-graph into connected components; solve the
exact best source-consistent partition (max within-entity weight over pairs >= theta*) by MILP on
components with <= MAXN records (sparse triangle constraints); report, per method, the total
W / total OPT over solved components, the worst component ratio, and the share of components
solved optimally. The theory floor is 1/K.

RQ4: for each merge function (single, average, complete linkage over base scores, and the
'centroid' consolidating merge on normalised embeddings), sample triples (r, s, t) with r, s a
matching pair (score >= theta*) and t a compatible candidate neighbour of r or s, and count
violations of sigma(mu(r, s), t) <= max(sigma(r, t), sigma(s, t)).
Writes results/rq3.csv and results/rq4.csv.
"""
import csv
import itertools
import os
import random
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from er_methods import METHODS, W, _ws, cc, mb
from er_metrics import pairwise, truth_partition
from exp_rq12 import best_theta, datasets
from exp_common import prepared
from er_sim import grams

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

MAXN = int(os.environ.get("MAXN", 30))


def opt_component(nodes, src, w, theta):
    nodes = sorted(nodes)
    pairs = [(a, b) for a, b in itertools.combinations(nodes, 2)]
    idx = {p: k for k, p in enumerate(pairs)}
    c = -np.array([(_ws(w, a, b) if _ws(w, a, b) >= theta else 0.0) for a, b in pairs])
    ub = np.array([0.0 if src[a] == src[b] else 1.0 for a, b in pairs])
    rows, cols, vals = [], [], []
    r = 0
    for a, b, d in itertools.combinations(nodes, 3):
        for x, y, z in (((a, b), (b, d), (a, d)), ((a, b), (a, d), (b, d)), ((a, d), (b, d), (a, b))):
            rows += [r, r, r]; cols += [idx[x], idx[y], idx[z]]; vals += [1, 1, -1]; r += 1
    cons = [LinearConstraint(sp.csr_matrix((vals, (rows, cols)), shape=(r, len(pairs))), -np.inf, 1)] if r else []
    res = milp(c, constraints=cons, integrality=np.ones(len(pairs)), bounds=Bounds(0, ub),
               options={"time_limit": 60})
    return -res.fun if res.status == 0 else None


def rq3(name, ds, E, src, w, th):
    n = len(src)
    comps = [c for c in cc(n, src, w, th) if len(c) >= 2]
    meths = {m: METHODS[m] for m in ("GR", "CLIP", "SEQ", "RS", "MB-single", "MB-average", "MB-complete")}
    preds = {m: f(n, src, w, th, rng=random.Random(0)) for m, f in meths.items()}
    acc = defaultdict(lambda: [0.0, 0.0, 1.0, 0, 0])  # W, OPT, worst ratio, optimal comps, comps
    solved = skipped = 0
    for comp in comps:
        if len(comp) > MAXN:
            skipped += 1
            continue
        o = opt_component(comp, src, w, th)
        if o is None or o <= 1e-12:
            continue
        solved += 1
        for m, p in preds.items():
            wm = W([c & comp for c in p if c & comp], w, th)
            a = acc[m]
            a[0] += wm; a[1] += o; a[2] = min(a[2], wm / o); a[3] += wm >= o - 1e-9; a[4] += 1
    rows = []
    for m, (wm, o, worst, nopt, nc) in acc.items():
        rows.append(dict(dataset=ds.name, theta=th, K=ds.K, method=m, solved_components=solved,
                         skipped_large=skipped, W_over_OPT=round(wm / o, 4) if o else None,
                         worst_component_ratio=round(worst, 4), share_optimal=round(nopt / nc, 4) if nc else None,
                         floor_1_over_K=round(1 / ds.K, 4)))
    return rows


def rq4(ds, E, src, w, th, samples=4000, seed=0):
    rng = random.Random(seed)
    nb = defaultdict(set)
    for (i, j) in w:
        nb[i].add(j); nb[j].add(i)
    matched = [(i, j) for (i, j), s in w.items() if s >= th]
    out = {k: [0, 0] for k in ("single", "average", "complete", "centroid", "concat-lex")}
    G = {}
    def g(i):
        if i not in G:
            G[i] = grams(ds.records[i].text)
        return G[i]
    jac = lambda A, B: len(A & B) / max(1, len(A | B))
    for _ in range(samples):
        if not matched:
            break
        r, s = rng.choice(matched)
        cand = [t for t in (nb[r] | nb[s]) if t not in (r, s) and src[t] not in (src[r], src[s])]
        if not cand:
            continue
        t = rng.choice(cand)
        sr, ss = _ws(w, r, t), _ws(w, s, t)
        vals = {"single": max(sr, ss), "average": (sr + ss) / 2, "complete": min(sr, ss)}
        v = E[r] + E[s]; v = v / (np.linalg.norm(v) + 1e-12)
        vals["centroid"] = float(v @ E[t])
        vals["concat-lex"] = jac(g(r) | g(s), g(t))
        base = {"single": max(sr, ss), "average": max(sr, ss), "complete": max(sr, ss),
                "centroid": max(float(E[r] @ E[t]), float(E[s] @ E[t])),
                "concat-lex": max(jac(g(r), g(t)), jac(g(s), g(t)))}
        for k in out:
            out[k][0] += 1
            out[k][1] += vals[k] > base[k] + 1e-9
    return [dict(dataset=ds.name, theta=th, merge=k, triples=a, violations=b,
                 rate=round(b / a, 4) if a else None) for k, (a, b) in out.items()]


if __name__ == "__main__":
    r3, r4 = [], []
    for name, fn, hard in datasets():
        ds, E, src, w = prepared(name, fn, "hybrid", hard=hard)
        th = best_theta(len(src), src, w, truth_partition(ds))
        for row in rq3(name, ds, E, src, w, th):
            r3.append(row); print(row, flush=True)
        for row in rq4(ds, E, src, w, th):
            r4.append(row); print(row, flush=True)
    for fn_, data in ((os.path.join(RESULTS, "rq3.csv"), r3), (os.path.join(RESULTS, "rq4.csv"), r4)):
        with open(fn_, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)
