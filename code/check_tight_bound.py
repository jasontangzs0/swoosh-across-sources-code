"""Checks for Theorem 5.5 and Proposition 5.6: greedy >= OPT / K and >= LP12 / K, tight via the star-of-stars family.

Counting lemma (Lemma 5.4, unweighted): if F is a maximal source-consistent forest of a graph H (every edge
of H joins two records already in one tree, or two trees whose union repeats a source), and O is
any set of edges of H lying inside the blocks of some source-consistent partition, then
|O| <= K |F|. Layering over weight thresholds turns this into W(G) >= w(F) >= OPT / K.
"""
import itertools
import random

from check_zhang_thm41 import clique_weight, greedy, lp12, trans_opt
from check_greedy_bound import greedy_trace, random_instance


def star_of_stars(K, eps=1e-3):
    """Greedy block: centre a0 (source 0) plus one record from each other source.
    Each of its K records is the centre of an optimal star with K-1 fresh records."""
    src, edges = [], {}

    def add(s):
        src.append(s)
        return len(src) - 1

    block = [add(s) for s in range(K)]           # block[0] = a0 in source 0
    for leaf in block[1:]:
        edges[(block[0], leaf)] = 1.0            # greedy star, heaviest edges
    for centre in block:
        for s in range(K):
            if s != src[centre]:
                y = add(s)
                edges[(min(centre, y), max(centre, y))] = 1.0 - eps
    return len(src), src, edges


def counting_lemma_check(trials, seed=3):
    """Unweighted lemma on random graphs: greedy forest F (random order), O = edges of the best
    SC partition restricted to H. Returns number of violations of |O| <= K |F|."""
    rng = random.Random(seed)
    viol = 0
    for _ in range(trials):
        K = rng.randint(2, 5)
        n, src, e = random_instance(rng, K, rng.randint(1, 3 if K <= 4 else 2), p=rng.uniform(0.2, 0.8))
        if not e:
            continue
        H = {k: 1.0 for k in e}
        # random scan order = greedy on equal weights with random tie-breaking
        keys = list(H)
        rng.shuffle(keys)
        Hs = {k: 1.0 + 1e-6 * i for i, k in enumerate(reversed(keys))}
        _, acc, _, _ = greedy_trace(n, src, Hs)
        opt_edges = trans_opt(n, src, H)  # number of H-edges inside the best SC partition
        if opt_edges > K * len(acc) + 1e-9:
            viol += 1
    return viol


if __name__ == "__main__":
    print("Star-of-stars family (records per source = K):")
    for K in range(2, 6):
        n, src, e = star_of_stars(K)
        g = clique_weight(greedy(n, src, e), e)
        o = trans_opt(n, src, e) if n <= 16 else None
        lp = lp12(n, src, e)
        print(f"  K={K}: n={n}, greedy={g:.3f}, OPT={o if o is None else round(o, 3)}, "
              f"LP12={lp:.3f}, greedy/LP12={g/lp:.4f}, 1/K={1/K:.4f}")
    print("Counting lemma |O| <= K|F| on 500 random graphs, violations:", counting_lemma_check(500))
    rng = random.Random(5)
    v_opt = v_lp = 0
    for _ in range(500):
        K = rng.randint(2, 5)
        n, src, e = random_instance(rng, K, rng.randint(1, 3 if K <= 4 else 2))
        if not e:
            continue
        g = clique_weight(greedy(n, src, e), e)
        v_opt += g < trans_opt(n, src, e) / K - 1e-9
        v_lp += g < lp12(n, src, e) / K - 1e-9
    print(f"Weighted bound on 500 random instances: greedy < OPT/K in {v_opt}, greedy < LP12/K in {v_lp}")
