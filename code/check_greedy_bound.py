"""Numerical checks for the weaker bound 1/(2(K-1)) from the repaired dual (Appendix C.5).

Checks, on random instances with K sources:
  (1) Charging lemma: every positive cross-source edge e = (x, y) has an endpoint v that, when e
      is scanned, already has an incident accepted (forest) edge f with w(f) >= w(e), unless e is
      itself accepted.
  (2) Repaired dual: lambda_{v,s} = m_v (max accepted edge weight at v) for every other source s
      is feasible for the dual LP (13) of Zhang et al., so LP12 <= (K-1) * sum_v m_v <= 2(K-1) w(F).
  (3) Bound: greedy >= OPT / (2(K-1)) and greedy >= LP12 / (2(K-1)).
Then an adversarial hill-climb looks for the smallest greedy / OPT and greedy / LP12 ratios
for small K.
"""
import itertools
import random
import sys

from check_zhang_thm41 import clique_weight, lp12, trans_opt


def greedy_trace(n_rec, src, edges):
    """Zhang et al. greedy, returning cliques, accepted edges, and lemma (1) violations."""
    clique = {i: {i} for i in range(n_rec)}
    forest_max = {i: 0.0 for i in range(n_rec)}  # m_v at the current time
    accepted, lemma_viol = [], 0
    order = sorted((e for e in edges.items() if e[1] > 0), key=lambda kv: -kv[1])
    for (i, j), w in order:
        ci, cj = clique[i], clique[j]
        srcs = [src[r] for r in ci | cj]
        if ci is not cj and len(srcs) == len(set(srcs)):
            merged = ci | cj
            for r in merged:
                clique[r] = merged
            accepted.append((i, j, w))
            forest_max[i] = max(forest_max[i], w)
            forest_max[j] = max(forest_max[j], w)
        elif max(forest_max[i], forest_max[j]) < w - 1e-12:
            lemma_viol += 1
    out, seen = [], set()
    for c in clique.values():
        if id(c) not in seen:
            seen.add(id(c))
            out.append(c)
    return out, accepted, forest_max, lemma_viol


def dual_feasible(src, edges, m):
    return all(w <= max(m[i], m[j]) + 1e-12 for (i, j), w in edges.items() if w > 0)


def random_instance(rng, K, per_src, p=0.6):
    src = [s for s in range(K) for _ in range(per_src)]
    edges = {}
    for i, j in itertools.combinations(range(len(src)), 2):
        if src[i] != src[j] and rng.random() < p:
            edges[(i, j)] = round(rng.uniform(0.01, 1.0), 3)
    return len(src), src, edges


def evaluate(n_rec, src, edges):
    cl, acc, m, viol = greedy_trace(n_rec, src, edges)
    g = clique_weight(cl, edges)
    wf = sum(w for _, _, w in acc)
    return g, wf, m, viol, lp12(n_rec, src, edges), trans_opt(n_rec, src, edges)


def check_random(trials, seed=1):
    rng = random.Random(seed)
    bad = {"lemma": 0, "dual": 0, "thmB_opt": 0, "thmB_lp": 0, "dual_value": 0}
    for t in range(trials):
        K = rng.randint(2, 6)
        n_rec, src, edges = random_instance(rng, K, rng.randint(1, 3 if K <= 4 else 2))
        if not edges:
            continue
        g, wf, m, viol, lp, opt = evaluate(n_rec, src, edges)
        bad["lemma"] += viol > 0
        bad["dual"] += not dual_feasible(src, edges, m)
        bad["dual_value"] += lp > (K - 1) * sum(m.values()) + 1e-9
        bad["thmB_opt"] += g < opt / (2 * (K - 1)) - 1e-9
        bad["thmB_lp"] += g < lp / (2 * (K - 1)) - 1e-9
    return bad


def hill_climb(K, per_src, steps, seed):
    """Perturb weights to minimise greedy/OPT (and track greedy/LP12)."""
    rng = random.Random(seed)
    n_rec, src, edges = random_instance(rng, K, per_src, p=0.8)
    pairs = [p for p in itertools.combinations(range(n_rec), 2) if src[p[0]] != src[p[1]]]

    def score(e):
        g, _, _, _, lp, opt = evaluate(n_rec, src, e)
        return (g / opt if opt > 1e-9 else 1.0), (g / lp if lp > 1e-9 else 1.0)

    best, best_lp = score(edges)
    best_lp_seen = best_lp
    for _ in range(steps):
        cand = dict(edges)
        for p in rng.sample(pairs, k=min(3, len(pairs))):
            cand[p] = round(min(1.0, max(0.0, cand.get(p, 0.0) + rng.gauss(0, 0.25))), 3)
        r_opt, r_lp = score(cand)
        best_lp_seen = min(best_lp_seen, r_lp)
        if r_opt <= best:
            edges, best = cand, r_opt
    return best, best_lp_seen


if __name__ == "__main__":
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    print("Random checks over", trials, "instances, K in 2..6. Counts of failures:")
    print(check_random(trials))
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    print(f"\nAdversarial hill-climb ({steps} steps, 4 restarts each):")
    for K, per in ((3, 2), (3, 3), (4, 2), (5, 2)):
        res = [hill_climb(K, per, steps, seed=100 * K + per * 10 + s) for s in range(4)]
        print(f"K={K}, {per}/source: min greedy/OPT = {min(r[0] for r in res):.3f}, "
              f"min greedy/LP12 = {min(r[1] for r in res):.3f}, "
              f"floor 1/(2(K-1)) = {1/(2*(K-1)):.3f}")
