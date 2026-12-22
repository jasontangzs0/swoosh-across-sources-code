"""Checks for Theorem 4.7 and Proposition 4.8: SC-Swoosh equals greedy/mutual-best merging, stays within
(4n-2)(n-1) similarity evaluations, never evaluates a source-conflicting pair, and on inputs
with no matches uses exactly sum_{k<l} n_k n_l evaluations (exactly the lower bound)."""
import itertools
import random

from scswoosh import Rec, greedy_merge, make_linkage, partition, sc_swoosh, union_merge


def instance(rng, K, sizes, theta_range=(0.2, 0.8)):
    src = [k for k in range(K) for _ in range(sizes[k])]
    n = len(src)
    w = {(i, j): rng.random() for i, j in itertools.combinations(range(n), 2)}
    recs = [Rec(i, frozenset([i]), 1 << src[i]) for i in range(n)]
    return src, w, recs, rng.uniform(*theta_range)


if __name__ == "__main__":
    rng = random.Random(42)
    mismatch = over_bound = conflict_evals = 0
    worst_frac = 0.0
    trials = 600
    for t in range(trials):
        K = rng.randint(2, 6)
        sizes = [rng.randint(1, 4) for _ in range(K)]
        src, w, recs, theta = instance(rng, K, sizes)
        kind = ("single", "average", "complete")[t % 3]
        sim = make_linkage(w, kind)

        def guarded(a, b, sim=sim):
            if a.mask & b.mask:
                raise AssertionError("source-conflicting pair evaluated")
            return sim(a, b)

        n = len(recs)
        # random input order to stress order independence
        order = recs[:]
        rng.shuffle(order)
        try:
            out, st = sc_swoosh(order, guarded, union_merge, theta)
        except AssertionError:
            conflict_evals += 1
            continue
        ref = greedy_merge(recs, sim, union_merge, theta)
        if partition(out) != partition(ref):
            mismatch += 1
        bound = (4 * n - 2) * (n - 1)
        if st.sim_calls > bound:
            over_bound += 1
        if bound:
            worst_frac = max(worst_frac, st.sim_calls / bound)
    print(f"{trials} random instances (K 2-6, single/average/complete):")
    print(f"  differs from greedy: {mismatch}, over (4n-2)(n-1) bound: {over_bound}, "
          f"source-conflicting evaluations: {conflict_evals}, worst calls/bound = {worst_frac:.3f}")

    # no-match inputs: every cross-source pair must be checked; count evaluations exactly
    exact = 0
    for _ in range(100):
        K = rng.randint(2, 6)
        sizes = [rng.randint(1, 5) for _ in range(K)]
        src, w, recs, _ = instance(rng, K, sizes)
        out, st = sc_swoosh(recs, make_linkage(w, "single"), union_merge, theta=2.0)
        cross = sum(sizes[a] * sizes[b] for a, b in itertools.combinations(range(K), 2))
        exact += st.sim_calls == cross
    print(f"No-match inputs: evaluations == cross-source pairs (the lower bound) in {exact}/100")

    # an entity covering all K sources costs zero evaluations once formed
    from scswoosh import Stats
    full = Rec(99, frozenset(range(4)), 0b1111)
    others = [Rec(i, frozenset([10 + i]), 1 << (i % 4)) for i in range(6)]
    st = Stats()
    calls_before = 0
    def sim(a, b):
        global calls_before
        if 99 in (a.rid, b.rid):
            calls_before += 1
        return 0.0
    sc_swoosh([full] + others, sim, union_merge, 0.5, stats=st)
    print("Full-coverage entity: similarity evaluations involving it =", calls_before,
          "| conflicting pairs skipped =", st.skipped_conflict)
