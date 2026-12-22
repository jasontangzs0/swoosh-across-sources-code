"""Why greedy (GR) misses some recoverable forks (Section 6.2, supports the text on Table 3).

A recoverable fork is a record r whose true match t outscores r's other partners from t's source at
theta* (exp_forks.py). Greedy scans pairs by decreasing score and accepts (r, t) unless the clusters
of r and t already share a source, so each miss is a source conflict at the moment (r, t) is
scanned. This script replays greedy and records which conflict it was:

  record_side   r's cluster already holds another record of t's source
  match_side    t's cluster already holds another record of r's source
  both          both of the above
  third_source  neither, the clusters only share some other source

Writes results/greedy_misses.csv, one row per dataset.

    python code/check_greedy_misses.py
"""
import csv
import os
from collections import Counter, defaultdict

from er_methods import METHODS
from exp_common import prepared
from exp_forks import RES, theta_star
from exp_rq12 import datasets

KINDS = ("record_side", "match_side", "both", "third_source")


def replay(n, src, w, th):
    """Greedy merging as in er_methods.greedy. Returns the partition and, for each rejected pair,
    the kind of source conflict."""
    cl = {i: frozenset([i]) for i in range(n)}
    why = {}
    for s, i, j in sorted(((s, i, j) for (i, j), s in w.items() if s >= th), reverse=True):
        a, b = cl[i], cl[j]
        if a is b:
            continue
        sa, sb = {src[x] for x in a}, {src[x] for x in b}
        if sa & sb:
            why[(i, j)] = (src[j] in sa, src[i] in sb)
            continue
        m = a | b
        for x in m:
            cl[x] = m
    return set(cl.values()), why


def main():
    star, rows, total = theta_star(), [], Counter()
    for name, fn, hard in datasets():
        ds, _, src, w = prepared(name, fn, "hybrid", hard=hard)
        n, th = len(src), star[ds.name]
        ent = [r.entity for r in ds.records]
        part, why = replay(n, src, w, th)
        assert part == set(METHODS["GR"](n, src, w, th)), "the replay differs from GR"
        own = {x: c for c in part for x in c}
        nb = defaultdict(lambda: defaultdict(list))
        for (i, j), s in w.items():
            if s >= th:
                nb[i][src[j]].append((s, j)); nb[j][src[i]].append((s, i))
        c = Counter()
        for x, bysrc in nb.items():
            for cand in bysrc.values():
                true = [(s, y) for s, y in cand if ent[y] == ent[x]]
                if len(cand) < 2 or not true:
                    continue
                ts, t = true[0]
                if ts <= max(s for s, y in cand if y != t):
                    continue
                c["recoverable"] += 1
                if t in own[x]:
                    continue
                c["missed"] += 1
                first, second = why[(min(x, t), max(x, t))]
                rec, mat = (first, second) if x < t else (second, first)
                c["both" if rec and mat else "record_side" if rec else "match_side" if mat else "third_source"] += 1
        total.update(c)
        rows.append(dict(dataset=ds.name, theta=th, **{k: c[k] for k in ("recoverable", "missed") + KINDS}))
        print(rows[-1], flush=True)
    rows.append(dict(dataset="All", theta="", **{k: total[k] for k in ("recoverable", "missed") + KINDS}))
    print(rows[-1])
    with open(os.path.join(RES, "greedy_misses.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
