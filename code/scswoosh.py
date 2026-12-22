"""SC-Swoosh: source-consistent mutual-best merging by a nearest-neighbour chain (Algorithm 2 of the paper).

Generic in the Swoosh sense: the similarity of two (possibly merged) records is a black box
`sim(a, b)` on record objects, and `merge(a, b)` builds the merged record. Every record carries
its base set and the bitmask of sources it covers. A pair whose source masks overlap is never
passed to `sim`, so same-source pairs, and any entity that already covers all K sources, cost no
similarity evaluations.

Guarantee (Theorem 4.7): if `sim` is reducible and has no ties, the output equals the
unique result of mutual-best merging (Theorem 4.5) and greedy merging, using at most
(4n - 2)(n - 1) similarity evaluations on n input records.
"""
from dataclasses import dataclass, field


@dataclass
class Rec:
    rid: int
    base: frozenset
    mask: int
    payload: object = None


@dataclass
class Stats:
    sim_calls: int = 0
    skipped_conflict: int = 0
    nn_queries: int = 0
    merges: int = 0
    retires: int = 0
    truncations: int = 0  # only possible when sim is NOT reducible


def sc_swoosh(records, sim, merge, theta, neighbours=None, stats=None):
    """records: list of Rec (inputs). sim(a, b) -> float. merge(a, b, rid) -> Rec.
    neighbours(rec, active_ids) -> iterable of candidate ids (blocking); default: all active.
    Returns (list of final Rec, Stats)."""
    st = stats or Stats()
    active = {r.rid: r for r in records}
    next_id = max(active) + 1 if active else 0
    chain = []
    finals = []

    def nn(x):
        st.nn_queries += 1
        best, best_v = None, None
        cands = neighbours(x, active) if neighbours else active.keys()
        for yid in cands:
            if yid == x.rid or yid not in active:
                continue
            y = active[yid]
            if x.mask & y.mask:
                st.skipped_conflict += 1
                continue
            st.sim_calls += 1
            v = sim(x, y)
            if v >= theta and (best_v is None or v > best_v or (v == best_v and yid < best.rid)):
                best, best_v = y, v
        return best

    while active or chain:
        if not chain:
            # start a new chain from any active record
            chain.append(next(iter(active.values())))
        x = chain[-1]
        y = nn(x)
        if y is None:
            chain.pop()
            del active[x.rid]
            finals.append(x)
            st.retires += 1
        elif len(chain) >= 2 and chain[-2].rid == y.rid:
            chain.pop(); chain.pop()
            del active[x.rid]; del active[y.rid]
            m = merge(x, y, next_id)
            next_id += 1
            active[m.rid] = m
            st.merges += 1
        elif any(c.rid == y.rid for c in chain):
            # y is deeper in the chain: impossible under reducibility (scores rise along the
            # chain). For non-reducible similarities, cut the chain back to y and continue.
            st.truncations += 1
            while chain[-1].rid != y.rid:
                chain.pop()
        else:
            chain.append(y)
    return finals, st


def greedy_merge(records, sim, merge, theta):
    """Reference: always merge the globally best source-compatible pair (re-scoring merges)."""
    active = {r.rid: r for r in records}
    next_id = max(active) + 1 if active else 0
    while True:
        best = None
        ids = sorted(active)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                x, y = active[a], active[b]
                if x.mask & y.mask:
                    continue
                v = sim(x, y)
                if v >= theta and (best is None or v > best[0]):
                    best = (v, a, b)
        if best is None:
            return list(active.values())
        _, a, b = best
        m = merge(active.pop(a), active.pop(b), next_id)
        next_id += 1
        active[m.rid] = m


# ---- linkage-based similarity over fixed base-pair scores (reducible) ----
def make_linkage(w, kind):
    def sim(a, b):
        vals = [w[(min(x, y), max(x, y))] for x in a.base for y in b.base]
        if kind == "single":
            return max(vals)
        if kind == "complete":
            return min(vals)
        if kind == "average":
            return sum(vals) / len(vals)
        raise ValueError(kind)
    return sim


def union_merge(a, b, rid):
    return Rec(rid, a.base | b.base, a.mask | b.mask)


def partition(recs):
    return frozenset(r.base for r in recs)
