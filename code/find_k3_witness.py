"""Find and shrink a K=3 instance where Zhang et al.'s greedy gets < 1/2 of the optimum
(leads to Proposition 5.7)."""
import itertools, random, json
from check_zhang_thm41 import clique_weight, lp12, trans_opt, greedy
from check_greedy_bound import random_instance

def ratios(n, src, e):
    g = clique_weight(greedy(n, src, e), e)
    return g, trans_opt(n, src, e), lp12(n, src, e)

best = None
for seed in range(40):
    rng = random.Random(seed)
    n, src, e = random_instance(rng, 3, 2, p=0.8)
    pairs = [p for p in itertools.combinations(range(n), 2) if src[p[0]] != src[p[1]]]
    cur = ratios(n, src, e); r = cur[0] / cur[1]
    for _ in range(400):
        c = dict(e)
        for p in rng.sample(pairs, 2):
            c[p] = round(min(1, max(0, c.get(p, 0) + rng.gauss(0, .25))), 3)
        v = ratios(n, src, c)
        if v[1] > 0 and v[0] / v[1] <= r:
            e, r = c, v[0] / v[1]
    if best is None or r < best[0]:
        best = (r, src, e)
r, src, e = best
# shrink: drop edges and round weights while ratio stays < 0.5
e = {k: v for k, v in e.items() if v > 0}
for k in sorted(e, key=lambda k: e[k]):
    t = dict(e); del t[k]
    g, o, _ = ratios(len(src), src, t)
    if o > 0 and g / o < 0.5:
        e = t
g, o, lp = ratios(len(src), src, e)
print("sources:", src)
print("edges:", json.dumps({f"{i}-{j}": w for (i, j), w in sorted(e.items())}))
print("greedy cliques:", [sorted(c) for c in greedy(len(src), src, e)])
print(f"greedy={g:.3f} OPT={o:.3f} LP12={lp:.3f} ratio_OPT={g/o:.3f} ratio_LP={g/lp:.3f}")
