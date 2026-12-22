"""The anatomy of real forks at theta* (Table 3).

An input fork (Definition 3.6 on the input state) is a record r with two matching partners s, t
(w >= theta*) from one source. A source is duplicate-free, so at most one partner of r in that
source is a true match. Each fork (r, source) is classified by the ground truth:

  recoverable  r's true match is among the partners and outscores every other partner from that
               source: mutual-best merging joins r to it, an order-dependent method may not
  inverted     r's true match is among the partners but some other partner scores at least as
               high: no method that trusts the scores can be sure to resolve it
  spurious     none of the partners is r's true match

For every fork we record whether greedy (GR) and R-Swoosh (10 random orders) resolve it
correctly: r ends with its true partner (recoverable, inverted), or with none of the partners
(spurious). Writes results/forks_anatomy.csv (one row per fork, or forks_anatomy__<tag>.csv) and
prints a few examples of each kind with their texts and scores.

    python3 exp_forks.py [dataset-tag]
"""
import csv
import os
import random
import sys
from collections import defaultdict

from er_methods import METHODS
from exp_common import prepared
from exp_rq12 import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
R = 10
ONLY = sys.argv[1] if len(sys.argv) > 1 else None


def theta_star():
    with open(os.path.join(RES, "rq12.csv")) as f:
        return {r["dataset"]: float(r["theta"]) for r in csv.DictReader(f) if r["method"] == "GR"}


def owner(partition, n):
    o = [0] * n
    for k, c in enumerate(partition):
        for x in c:
            o[x] = k
    return o


def main():
    star = theta_star()
    for name, fn, hard in datasets():
        tag = name if hard is None else f"{name}-hard"
        if ONLY is not None and ONLY != tag:
            continue
        ds, E, src, w = prepared(name, fn, "hybrid", hard=hard)
        n = len(src); th = star[ds.name]
        ent = [r.entity for r in ds.records]
        nb = defaultdict(lambda: defaultdict(list))  # r -> source -> [(score, y)]
        for (i, j), s in w.items():
            if s >= th:
                nb[i][src[j]].append((s, j)); nb[j][src[i]].append((s, i))
        gr = owner(METHODS["GR"](n, src, w, th), n)
        rs = [owner(METHODS["RS"](n, src, w, th, rng=random.Random(1000 + r)), n) for r in range(R)]

        def show(x, k):
            # NC Voters texts are names of people, so the results keep only the record id
            return f"#{x}" if name.startswith("NCVoters") else ds.records[x].text[:k]

        def correct(o, x, cand, true):
            if true is not None:
                return o[x] == o[true]
            return all(o[x] != o[y] for _, y in cand)

        rows = []
        for x, bysrc in nb.items():
            for s_, cand in bysrc.items():
                if len(cand) < 2:
                    continue
                cand.sort(reverse=True)
                true = next((y for _, y in cand if ent[y] == ent[x]), None)
                if true is None:
                    kind = "spurious"
                else:
                    ts = next(s for s, y in cand if y == true)
                    best_other = max(s for s, y in cand if y != true)
                    kind = "recoverable" if ts > best_other else "inverted"
                rows.append(dict(dataset=ds.name, record=x, source=s_, partners=len(cand), kind=kind,
                                 top=round(cand[0][0], 4), second=round(cand[1][0], 4),
                                 gap=round(cand[0][0] - cand[1][0], 4),
                                 gr_correct=int(correct(gr, x, cand, true)),
                                 rs_correct=round(sum(correct(o, x, cand, true) for o in rs) / R, 3),
                                 text=show(x, 80),
                                 partner_texts=" || ".join(f"{s:.3f}{'*' if y == true else ''} {show(y, 60)}"
                                                           for s, y in cand)))
        out = "forks_anatomy.csv" if ONLY is None else f"forks_anatomy__{ONLY}.csv"
        if rows:
            with open(os.path.join(RES, out), "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        cnt = defaultdict(int)
        for r in rows:
            cnt[r["kind"]] += 1
        print(ds.name, "theta*", th, "forks", len(rows), dict(cnt), flush=True)


if __name__ == "__main__":
    main()
