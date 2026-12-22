"""RQ3 on every component, including the giant ones (Alaska).

The exact MILP (exp_rq34.opt_component) only handles components with <= MAXN records. For larger
components we use an LP upper bound on OPT, so that W / (sum of OPT or bound) is a certified
LOWER bound on W / OPT over the whole dataset.

The LP relaxation, for a component at threshold theta:
  variables  x_e in [0, 1] for every pair e with score >= theta (weight w_e), plus zero-weight
             auxiliary pairs added during separation;
  maximise   sum_e w_e x_e;
  source     for each record i and each other source k: sum_{j in k} x_ij <= 1
             (an entity holds at most one record of source k);
  triangle   x_ab + x_bc - x_ac <= 1, added lazily for violated wedges a-b-c.
Every kept constraint is satisfied by the 0/1 vector of any source-consistent partition,
restricted to the chosen variables, so the LP value is an upper bound on OPT after every round,
whether or not separation has converged. With only the source rows the LP splits into one
bipartite matching per pair of sources, which is the LP (12) of Zhang et al.; we report that
value too ('match bound').

On components small enough for the MILP we also compute the LP bound, to measure how tight the
bound is (OPT / LP).
Writes results/rq3_bound.csv and results/rq3_bound_tightness.csv.
"""
import csv
import os
import random
import time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from er_methods import METHODS, W, _ws, cc
from er_metrics import truth_partition
from exp_common import prepared
from exp_rq12 import best_theta, datasets
from exp_rq34 import opt_component

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

MAXN = int(os.environ.get("MAXN", 30))
ROUNDS = int(os.environ.get("ROUNDS", 60))
TOL = 1e-7


def lp_bound(nodes, src, w, theta, rounds=ROUNDS):
    """Returns (match_bound, lp_bound, rounds_used, converged, n_vars, n_triangles)."""
    nodes = set(nodes)
    pairs, weight = [], []
    for (a, b), s in w.items():
        if s >= theta and a in nodes and b in nodes and src[a] != src[b]:
            pairs.append((a, b)); weight.append(s)
    if not pairs:
        return 0.0, 0.0, 0, True, 0, 0
    idx = {p: k for k, p in enumerate(pairs)}
    tris = set()  # (ab, bc, ac) index triples meaning x_ab + x_bc - x_ac <= 1
    match_bound = None
    for rnd in range(rounds + 1):
        nv = len(pairs)
        rows, cols, vals, r = [], [], [], 0
        inc = defaultdict(list)
        for k, (a, b) in enumerate(pairs):
            inc[(a, src[b])].append(k); inc[(b, src[a])].append(k)
        for ks in inc.values():
            if len(ks) > 1:
                rows += [r] * len(ks); cols += ks; vals += [1.0] * len(ks); r += 1
        for (p, q, t) in tris:
            rows += [r, r, r]; cols += [p, q, t]; vals += [1.0, 1.0, -1.0]; r += 1
        c = -np.array(weight + [0.0] * (nv - len(weight)))
        A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv)) if r else None
        res = linprog(c, A_ub=A, b_ub=np.ones(r) if r else None, bounds=(0, 1), method="highs")
        if res.status != 0:
            raise RuntimeError(res.message)
        val = -res.fun
        if match_bound is None:
            match_bound = val
        x = res.x
        # separation: wedges a-b-c with x_ab + x_bc - x_ac > 1
        nb = defaultdict(list)
        for k, (a, b) in enumerate(pairs):
            if x[k] > TOL:
                nb[a].append((b, k)); nb[b].append((a, k))
        new = 0
        for b, lst in nb.items():
            for i in range(len(lst)):
                a, kab = lst[i]
                for j in range(i + 1, len(lst)):
                    cc_, kbc = lst[j]
                    if src[a] == src[cc_] or x[kab] + x[kbc] <= 1 + TOL:
                        continue
                    key = (min(a, cc_), max(a, cc_))
                    kac = idx.get(key)
                    if kac is None:
                        kac = len(pairs); pairs.append(key); idx[key] = kac
                    xac = x[kac] if kac < len(x) else 0.0  # pairs added this round are 0 in x
                    if x[kab] + x[kbc] - xac > 1 + TOL and (kab, kbc, kac) not in tris:
                        tris.add((kab, kbc, kac)); new += 1
        if new == 0:
            return match_bound, val, rnd, True, len(pairs), len(tris)
    return match_bound, val, rounds, False, len(pairs), len(tris)


if __name__ == "__main__":
    rows, tight = [], []
    meth_names = ("GR", "CLIP", "SEQ", "RS", "MB-single", "MB-average", "MB-complete")
    for name, fn, hard in datasets():
        ds, E, src, w = prepared(name, fn, "hybrid", hard=hard)
        n = len(src)
        th = best_theta(n, src, w, truth_partition(ds))
        preds = {m: METHODS[m](n, src, w, th, rng=random.Random(0)) for m in meth_names}
        comps = [c for c in cc(n, src, w, th) if len(c) >= 2]
        denom_exact = denom_bound = denom_match = 0.0
        n_exact = n_bound = 0
        largest = max((len(c) for c in comps), default=0)
        notconv = 0
        wsum = defaultdict(float)
        t0 = time.time()
        for comp in comps:
            o = opt_component(comp, src, w, th) if len(comp) <= MAXN else None
            if o is not None:
                n_exact += 1; denom_exact += o
                if len(comp) >= 4:  # tightness of the LP on components where OPT is known
                    mb_, lb, _, conv, _, _ = lp_bound(comp, src, w, th)
                    tight.append(dict(dataset=ds.name, size=len(comp), opt=round(o, 5),
                                      lp=round(lb, 5), match=round(mb_, 5), converged=conv))
            else:
                mb_, lb, rnd, conv, nv, nt = lp_bound(comp, src, w, th)
                n_bound += 1; denom_bound += lb; denom_match += mb_
                notconv += not conv
                print(f"  {ds.name}: component of {len(comp)} records, match bound {mb_:.2f}, "
                      f"LP bound {lb:.2f}, rounds {rnd}, converged {conv}, vars {nv}, triangles {nt}",
                      flush=True)
            for m, p in preds.items():
                wsum[m] += W([c & comp for c in p if c & comp], w, th)
        for m in meth_names:
            rows.append(dict(dataset=ds.name, theta=th, K=ds.K, method=m, components=len(comps),
                             exact_components=n_exact, bounded_components=n_bound,
                             largest_component=largest, bound_not_converged=notconv,
                             W=round(wsum[m], 3), opt_or_bound=round(denom_exact + denom_bound, 3),
                             W_over_bound=round(wsum[m] / (denom_exact + denom_bound), 4),
                             W_over_matchbound=round(wsum[m] / (denom_exact + denom_match), 4),
                             floor_1_over_K=round(1 / ds.K, 4)))
            print(rows[-1], flush=True)
        print(f"  {ds.name}: {time.time() - t0:.1f} s", flush=True)
    for fn_, data in ((os.path.join(RESULTS, "rq3_bound.csv"), rows), (os.path.join(RESULTS, "rq3_bound_tightness.csv"), tight)):
        if data:
            with open(fn_, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)
