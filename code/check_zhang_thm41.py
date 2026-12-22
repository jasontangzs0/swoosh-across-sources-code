"""Counterexamples to the guarantee of Zhang, Rubinstein & Gemmell (TKDE 2015, Theorem 4.2,
which is Theorem 4.1 in the arXiv version). See Section 5.3.

Theorem 4.1 (arXiv:1402.0282v1, Sect. 4.2): "On any weighted m-partite graph, the total weight
of greedy max-weight multi-partite graph matching is at least half the max-weight matching."

Greedy (Sect. 4.2): sort pairs by score, drop those below a threshold, scan in order. Merge the
cliques of the two endpoints if every entity in the union comes from a different source,
otherwise skip the pair.

We compare greedy against two optima:
  LP12  : their own primal (12), pairwise one-to-one, no transitivity (an upper bound).
  TRANS : best partition into source-consistent cliques, objective = sum of within-clique
          pairwise weights (the MPEM objective of the factor graph, S_ijk = s_ij + s_jk + s_ik).
Greedy weight is reported as the sum of within-clique weights of its output (in the examples
below this equals the sum of accepted edges).

Construction (n >= 2, m = n + 1 sources): u_1..u_n in sources 1..n, w_1..w_n all in source 0.
s(u_i, w_i) = 1, s(u_i, u_j) = 1 - eps, all other pairs 0.
"""
import itertools
import random
import sys

import numpy as np
from scipy.optimize import LinearConstraint, linprog, milp, Bounds


def greedy(n_rec, src, edges, theta=0.0):
    """Zhang et al. greedy. edges: dict (i, j) -> weight. Returns list of cliques."""
    clique = {i: {i} for i in range(n_rec)}
    order = sorted((e for e in edges.items() if e[1] > theta), key=lambda kv: -kv[1])
    for (i, j), _ in order:
        ci, cj = clique[i], clique[j]
        if ci is cj:
            continue
        srcs = [src[r] for r in ci | cj]
        if len(srcs) == len(set(srcs)):
            merged = ci | cj
            for r in merged:
                clique[r] = merged
    out, seen = [], set()
    for c in clique.values():
        if id(c) not in seen:
            seen.add(id(c))
            out.append(c)
    return out


def clique_weight(cliques, edges):
    tot = 0.0
    for c in cliques:
        for a, b in itertools.combinations(sorted(c), 2):
            tot += edges.get((a, b), 0.0)
    return tot


def lp12(n_rec, src, edges):
    """Paper's primal (12): max sum s_ij d_ij, for each record i and other source v,
    sum of d_ij over j in source v is <= 1, 0 <= d <= 1."""
    keys = [k for k, w in edges.items() if w > 0]
    if not keys:
        return 0.0
    c = -np.array([edges[k] for k in keys])
    rows = {}
    for idx, (i, j) in enumerate(keys):
        rows.setdefault((i, src[j]), []).append(idx)
        rows.setdefault((j, src[i]), []).append(idx)
    A = np.zeros((len(rows), len(keys)))
    for r, (_, idxs) in enumerate(rows.items()):
        A[r, idxs] = 1
    res = linprog(c, A_ub=A, b_ub=np.ones(len(rows)), bounds=(0, 1), method="highs")
    return -res.fun


def trans_opt(n_rec, src, edges):
    """Best source-consistent clique partition, sum of within-clique weights (exact MILP)."""
    pairs = list(itertools.combinations(range(n_rec), 2))
    pidx = {p: k for k, p in enumerate(pairs)}
    c = -np.array([edges.get(p, 0.0) for p in pairs])
    ub = np.array([0.0 if src[a] == src[b] else 1.0 for a, b in pairs])
    rows = []
    for a, b, d in itertools.combinations(range(n_rec), 3):
        for x, y, z in ((pidx[(a, b)], pidx[(b, d)], pidx[(a, d)]),
                        (pidx[(a, b)], pidx[(a, d)], pidx[(b, d)]),
                        (pidx[(a, d)], pidx[(b, d)], pidx[(a, b)])):
            row = np.zeros(len(pairs))
            row[x] += 1; row[y] += 1; row[z] -= 1
            rows.append(row)
    cons = [LinearConstraint(np.array(rows), -np.inf, 1)] if rows else []
    res = milp(c, constraints=cons, integrality=np.ones(len(pairs)), bounds=Bounds(0, ub))
    return -res.fun


def construction(n, eps=1e-3):
    # records 0..n-1 are u_1..u_n (sources 1..n), records n..2n-1 are w_1..w_n (source 0)
    src = list(range(1, n + 1)) + [0] * n
    edges = {}
    for i in range(n):
        edges[(i, n + i)] = 1.0
    for i, j in itertools.combinations(range(n), 2):
        edges[(i, j)] = 1.0 - eps
    return 2 * n, src, edges


def proof_dual_check(n_rec, src, edges, cliques):
    """Build the dual point the proof suggests (lambda_{u v i} = weight of the greedy edge at i
    toward source v, else 0) and list violated constraints s_ij <= lambda_{i,src j} + lambda_{j,src i}."""
    lam = {}
    for c in cliques:
        for a, b in itertools.combinations(sorted(c), 2):
            w = edges.get((a, b), 0.0)
            lam[(a, src[b])] = max(lam.get((a, src[b]), 0.0), w)
            lam[(b, src[a])] = max(lam.get((b, src[a]), 0.0), w)
    bad = [(i, j, w) for (i, j), w in edges.items()
           if w > lam.get((i, src[j]), 0.0) + lam.get((j, src[i]), 0.0) + 1e-12]
    return bad


def random_search(m, n_per, trials, seed=0):
    """Random small instances: smallest greedy/LP12 and greedy/TRANS ratios found."""
    rng = random.Random(seed)
    worst_lp, worst_tr = (1.0, None), (1.0, None)
    for _ in range(trials):
        src = [s for s in range(m) for _ in range(n_per)]
        n_rec = len(src)
        edges = {}
        for i, j in itertools.combinations(range(n_rec), 2):
            if src[i] != src[j] and rng.random() < 0.6:
                edges[(i, j)] = round(rng.uniform(0.01, 1.0), 3)
        g = clique_weight(greedy(n_rec, src, edges), edges)
        lp, tr = lp12(n_rec, src, edges), trans_opt(n_rec, src, edges)
        if lp > 1e-9 and g / lp < worst_lp[0]:
            worst_lp = (g / lp, edges)
        if tr > 1e-9 and g / tr < worst_tr[0]:
            worst_tr = (g / tr, edges)
    return worst_lp[0], worst_tr[0]


if __name__ == "__main__":
    print("Construction: m = n + 1 sources, eps = 1e-3")
    print(f"{'n':>2} {'m':>2} {'greedy':>8} {'LP12':>8} {'TRANS':>8} {'g/LP12':>7} {'g/TRANS':>8} {'dual violations':>16}")
    for n in range(2, 7):
        n_rec, src, edges = construction(n)
        cl = greedy(n_rec, src, edges)
        g = clique_weight(cl, edges)
        lp, tr = lp12(n_rec, src, edges), trans_opt(n_rec, src, edges)
        bad = proof_dual_check(n_rec, src, edges, cl)
        print(f"{n:>2} {n+1:>2} {g:8.3f} {lp:8.3f} {tr:8.3f} {g/lp:7.3f} {g/tr:8.3f} {len(bad):>16}")
    n_rec, src, edges = construction(4)
    bad = proof_dual_check(n_rec, src, edges, greedy(n_rec, src, edges))
    print("\nExample violated dual constraint at n=4 (record ids 0-3 are u's):", bad[0])
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    for m, n_per in ((3, 2), (3, 3), (4, 2)):
        wl, wt = random_search(m, n_per, trials, seed=m * 10 + n_per)
        print(f"Random search m={m}, {n_per} records/source, {trials} trials: "
              f"min g/LP12 = {wl:.3f}, min g/TRANS = {wt:.3f}")
