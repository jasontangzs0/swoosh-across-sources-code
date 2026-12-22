"""Exhaustive checks of Theorems 3.7 and 4.5 on small random instances.

Theorem 3.7 (Boolean). With a match that satisfies ICAR (here the union-class match: two records
match iff some pair of their base records matches), the free merge system with the source-aware
match has exactly one normal form iff no reachable state contains a fork.
A fork is a state with current records r, s, t such that M^S(r, s), M^S(r, t) and
B(r) u B(s) u B(t) is not source-consistent.

Theorem 4.5 (scored). With a reducible similarity (sigma(rs, t) <= max(sigma(r, t), sigma(s, t))),
no ties, and the source-aware score (-inf on conflict), merging mutual-best pairs with score
>= theta has exactly one normal form, equal to greedy (always merge the global best pair).
We also test a non-reducible similarity to see order dependence appear.
"""
import itertools
import random
from functools import lru_cache

NEG = float("-inf")


def sc(base, src):
    s = [src[x] for x in base]
    return len(s) == len(set(s))


# ---------------- Boolean ----------------
def bool_instance(rng, K, per, p):
    src = [k for k in range(K) for _ in range(per)]
    n = len(src)
    m = {(i, j) for i, j in itertools.combinations(range(n), 2) if rng.random() < p}
    return n, src, m


def bool_explore(n, src, m):
    def M(a, b):
        return any((min(x, y), max(x, y)) in m for x in a for y in b)

    def MS(a, b):
        return M(a, b) and sc(a | b, src)

    start = frozenset(frozenset([i]) for i in range(n))
    seen, stack, normals, fork = {start}, [start], set(), False
    while stack:
        st = stack.pop()
        recs = list(st)
        moves = [(a, b) for a, b in itertools.combinations(recs, 2) if MS(a, b)]
        if not fork:
            for r in recs:
                partners = [s for s in recs if s is not r and MS(r, s)]
                for s, t in itertools.combinations(partners, 2):
                    if not sc(r | s | t, src):
                        fork = True
                        break
                if fork:
                    break
        if not moves:
            normals.add(st)
        for a, b in moves:
            nxt = (st - {a, b}) | {a | b}
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return normals, fork


# ---------------- Scored ----------------
LINKAGES = {
    "single": lambda vals: max(vals),
    "complete": lambda vals: min(vals),
    "average": lambda vals: sum(vals) / len(vals),
    # not reducible: merged records look more similar the larger they get
    "boosted": lambda vals: max(vals) + 0.05 * (len(vals) - 1),
}


def scored_explore(n, src, w, link, theta):
    f = LINKAGES[link]

    def sig(a, b):
        if not sc(a | b, src):
            return NEG
        return f([w[(min(x, y), max(x, y))] for x in a for y in b])

    def mb_pairs(recs):
        best = {}
        for r in recs:
            cand = [(sig(r, s), s) for s in recs if s is not r]
            cand = [c for c in cand if c[0] > NEG]
            if cand:
                best[r] = max(cand, key=lambda c: c[0])
        out = []
        for r, (v, s) in best.items():
            if v >= theta and s in best and best[s][1] == r and min(r) < min(s):
                out.append((r, s))
        return out

    start = frozenset(frozenset([i]) for i in range(n))
    seen, stack, normals = {start}, [start], set()
    while stack:
        st = stack.pop()
        moves = mb_pairs(list(st))
        if not moves:
            normals.add(st)
        for a, b in moves:
            nxt = (st - {a, b}) | {a | b}
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    # greedy: always merge the global best pair
    st = start
    while True:
        recs = list(st)
        cands = [(sig(a, b), a, b) for a, b in itertools.combinations(recs, 2)]
        cands = [c for c in cands if c[0] >= theta]
        if not cands:
            break
        _, a, b = max(cands, key=lambda c: c[0])
        st = (st - {a, b}) | {a | b}
    return normals, st


if __name__ == "__main__":
    rng = random.Random(11)
    # Boolean check
    agree = disagree = uniq = nonuniq = 0
    for _ in range(400):
        K = rng.randint(2, 4)
        n, src, m = bool_instance(rng, K, rng.randint(1, 3 if K < 4 else 2), rng.uniform(0.15, 0.6))
        normals, fork = bool_explore(n, src, m)
        unique = len(normals) == 1
        uniq += unique; nonuniq += not unique
        if unique == (not fork):
            agree += 1
        else:
            disagree += 1
    print(f"Theorem 3.7 (Boolean), 400 instances: unique={uniq}, non-unique={nonuniq}, "
          f"'unique iff no reachable fork' held in {agree}, failed in {disagree}")

    # Scored check
    for link in ("single", "average", "complete", "boosted"):
        bad_unique = bad_greedy = multi = 0
        for _ in range(300):
            K = rng.randint(2, 4)
            per = rng.randint(1, 3 if K < 4 else 2)
            src = [k for k in range(K) for _ in range(per)]
            n = len(src)
            w = {(i, j): rng.random() for i, j in itertools.combinations(range(n), 2)}
            theta = rng.uniform(0.2, 0.7)
            normals, g = scored_explore(n, src, w, link, theta)
            if len(normals) != 1:
                multi += 1
            elif g not in normals:
                bad_greedy += 1
        print(f"Theorem 4.5 ({link:8s}), 300 instances: multiple normal forms in {multi}, "
              f"unique but differs from greedy in {bad_greedy}")
