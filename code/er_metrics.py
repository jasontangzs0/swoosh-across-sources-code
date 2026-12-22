"""Metrics: pairwise and k-tuple precision/recall/F1, ARI between runs, source violations.

k-tuple metrics (cluster level): a predicted cluster of size >= 2 counts as correct only if it
equals a true cluster exactly. Precision = correct / predicted clusters of size >= 2,
recall = correct / true clusters of size >= 2.
"""
import itertools
from collections import Counter, defaultdict
from math import comb


def _pairs(partition):
    out = set()
    for c in partition:
        out.update(itertools.combinations(sorted(c), 2))
    return out


def prf(tp, npred, ntrue):
    p = tp / npred if npred else 1.0
    r = tp / ntrue if ntrue else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def truth_partition(ds):
    g = defaultdict(set)
    for r in ds.records:
        g[r.entity].add(r.rid)
    return [frozenset(c) for c in g.values()]


def pairwise(pred, truth):
    P, T = _pairs(pred), _pairs(truth)
    return prf(len(P & T), len(P), len(T))


def ktuple(pred, truth):
    P = {c for c in pred if len(c) >= 2}
    T = {c for c in truth if len(c) >= 2}
    return prf(len(P & T), len(P), len(T))


def ari(p1, p2, n):
    lab1, lab2 = {}, {}
    for k, c in enumerate(p1):
        for x in c:
            lab1[x] = k
    for k, c in enumerate(p2):
        for x in c:
            lab2[x] = k
    cont = Counter((lab1[i], lab2[i]) for i in range(n))
    a = Counter(lab1[i] for i in range(n)); b = Counter(lab2[i] for i in range(n))
    sij = sum(comb(v, 2) for v in cont.values())
    sa = sum(comb(v, 2) for v in a.values()); sb = sum(comb(v, 2) for v in b.values())
    exp = sa * sb / comb(n, 2) if n > 1 else 0
    mx = (sa + sb) / 2
    return 1.0 if mx == exp else (sij - exp) / (mx - exp)


def violations(pred, src):
    return sum(1 for c in pred if len({src[x] for x in c}) < len(c))
