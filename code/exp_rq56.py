"""RQ5 (planted worst cases) and RQ6 (scaling), Sections 6.4 and 6.5.

RQ5: the star-of-stars instance for K in {3, 4, 5} (Proposition 5.6), with random noise
pairs added at density p (weights uniform in [0, 1]). Report greedy W / OPT (exact MILP) over
20 seeds per (K, p).

RQ6: similarity evaluations and runtime of SC-Swoosh (MB-single and MB-average) against
R-Swoosh (match evaluations) and greedy, as N grows (NC Voters, 5 sources, 1k to 20k sampled
entities) and as K grows (synthetic, K = 3 to 20, 600 entities). Also the source-conflicting
pairs SC-Swoosh skipped without evaluation.
Writes results/rq5.csv and results/rq6.csv.
"""
import csv
import itertools
import os
import random
import time

from check_tight_bound import star_of_stars
from er_data import generate, load_ncvr
from er_methods import METHODS, W, mb
from exp_common import prepared
from exp_rq34 import opt_component

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def rq5(seeds=20):
    rows = []
    for K in (3, 4, 5):
        n, src, e = star_of_stars(K, eps=0.05)
        for p in (0.0, 0.05, 0.1, 0.2, 0.4):
            ratios = []
            for s in range(seeds):
                rng = random.Random(1000 * K + s)
                w = dict(e)
                for i, j in itertools.combinations(range(n), 2):
                    if src[i] != src[j] and (i, j) not in w and rng.random() < p:
                        w[(i, j)] = rng.random()
                g = W(METHODS["GR"](n, src, w, 1e-9), w, 1e-9)
                o = opt_component(range(n), src, w, 1e-9)
                if o:
                    ratios.append(g / o)
            rows.append(dict(K=K, noise_density=p, seeds=len(ratios), mean_ratio=round(sum(ratios) / len(ratios), 4),
                             min_ratio=round(min(ratios), 4), floor_1_over_K=round(1 / K, 4)))
            print(rows[-1], flush=True)
    return rows


def rs_counting(n, src, w, theta, rng):
    """R-Swoosh with the source-aware union-class match, counting match evaluations."""
    adj = {}
    for (i, j), s in w.items():
        if s >= theta:
            adj.setdefault(i, set()).add(j); adj.setdefault(j, set()).add(i)
    I = [(frozenset([i]), 1 << src[i]) for i in range(n)]
    rng.shuffle(I)
    Rp, evals, skipped = [], 0, 0
    while I:
        r, mr = I.pop()
        hit = None
        for k, (s, ms) in enumerate(Rp):
            if mr & ms:
                skipped += 1
                continue
            evals += 1
            if any(y in adj.get(x, ()) for x in r for y in s):
                hit = k
                break
        if hit is None:
            Rp.append((r, mr))
        else:
            s, ms = Rp.pop(hit)
            I.append((r | s, mr | ms))
    return evals, skipped


def rs_blocked_counting(n, src, w, theta, rng):
    """R-Swoosh with the same blocking as SC-Swoosh: a record is compared only with the
    processed records that contain one of its blocking neighbours."""
    nb = {}
    for (i, j) in w:
        nb.setdefault(i, set()).add(j); nb.setdefault(j, set()).add(i)
    adj = {}
    for (i, j), s in w.items():
        if s >= theta:
            adj.setdefault(i, set()).add(j); adj.setdefault(j, set()).add(i)
    I = [(frozenset([i]), 1 << src[i]) for i in range(n)]
    rng.shuffle(I)
    Rp, owner, nid, evals, skipped = {}, {}, 0, 0, 0
    while I:
        r, mr = I.pop()
        cands = {owner[y] for x in r for y in nb.get(x, ()) if y in owner}
        hit = None
        for k in sorted(cands):
            s, ms = Rp[k]
            if mr & ms:
                skipped += 1
                continue
            evals += 1
            if any(y in adj.get(x, ()) for x in r for y in s):
                hit = k
                break
        if hit is None:
            Rp[nid] = (r, mr)
            for x in r:
                owner[x] = nid
            nid += 1
        else:
            s, ms = Rp.pop(hit)
            for x in s:
                del owner[x]
            I.append((r | s, mr | ms))
    return evals, skipped


def measure(tag, ds_name, ds_fn, theta):
    ds, E, src, w = prepared(ds_name, ds_fn, "hybrid")
    n = len(src)
    out = dict(setting=tag, n=n, K=ds.K, candidate_pairs=len(w), theta=theta)
    for link in ("single", "average"):
        t0 = time.time()
        mb(n, src, w, theta, rng=random.Random(0), linkage=link)
        st = mb.last_stats
        out[f"MB-{link}_evals"] = st.sim_calls
        out[f"MB-{link}_skipped"] = st.skipped_conflict
        out[f"MB-{link}_sec"] = round(time.time() - t0, 3)
    t0 = time.time()
    ev, sk = rs_counting(n, src, w, theta, random.Random(0))
    out["RS_evals"] = ev; out["RS_skipped"] = sk; out["RS_sec"] = round(time.time() - t0, 3)
    t0 = time.time()
    ev, sk = rs_blocked_counting(n, src, w, theta, random.Random(0))
    out["RSb_evals"] = ev; out["RSb_skipped"] = sk; out["RSb_sec"] = round(time.time() - t0, 3)
    t0 = time.time(); METHODS["GR"](n, src, w, theta); out["GR_sec"] = round(time.time() - t0, 3)
    print(out, flush=True)
    return out


def rq6():
    rows = []
    for ne in (1000, 2000, 5000, 10000, 20000):
        rows.append(measure("N-scaling", f"NCVoters-5-n{ne}", (lambda ne=ne: load_ncvr(5, ne)), 0.6))
    for K in (3, 5, 10, 15, 20):
        rows.append(measure("K-scaling", f"Synth-K{K}-scal",
                            (lambda K=K: generate(K=K, n_entities=600, sibling_rate=0.2, seed=2)), 0.5))
    return rows


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["rq5", "rq6"]
    outs = []
    if "rq5" in parts:
        outs.append((os.path.join(RESULTS, "rq5.csv"), rq5()))
    if "rq6" in parts:
        outs.append((os.path.join(RESULTS, "rq6.csv"), rq6()))
    for fn_, data in outs:
        with open(fn_, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)
