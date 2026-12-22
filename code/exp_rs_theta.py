"""R-Swoosh at its own best threshold.

In RQ1 to RQ3, R-Swoosh ran at theta* = greedy's best threshold. Here R-Swoosh gets its own
threshold: for each dataset we sweep the same theta grid, run R-Swoosh under SEL random orders
per theta, and keep the theta with the best mean pairwise F1 (oracle tuning, as for every
other method). At that threshold we rerun the RQ1 measurements (R orders: distinct outputs,
1-ARI, pairwise and k-tuple F1 spread) and the RQ2 component test, and list greedy at theta*
alongside for comparison.
Writes results/rs_own_theta.csv and results/rs_own_theta_components.csv.
"""
import csv
import os
import random
import statistics as stats
from collections import defaultdict

from er_methods import METHODS, cc
from er_metrics import ari, ktuple, pairwise, truth_partition
from exp_common import prepared
from exp_rq12 import THETAS, best_theta, datasets, restrict

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

R = int(os.environ.get("R", 30))
SEL = int(os.environ.get("SEL", 5))

if __name__ == "__main__":
    rows, comp_rows = [], []
    for name, fn, hard in datasets():
        ds, E, src, w = prepared(name, fn, "hybrid", hard=hard)
        n = len(src); truth = truth_partition(ds)
        rs = METHODS["RS"]
        sweep = []
        for t in THETAS:
            f1 = [pairwise(rs(n, src, w, t, rng=random.Random(r)), truth)[2] for r in range(SEL)]
            sweep.append((stats.mean(f1), t))
        sel_f1, th_rs = max(sweep)
        outs = [rs(n, src, w, th_rs, rng=random.Random(1000 + r)) for r in range(R)]
        pf = [pairwise(o, truth)[2] for o in outs]
        kf = [ktuple(o, truth)[2] for o in outs]
        dis = sum(1 - ari(outs[0], o, n) for o in outs[1:]) / max(1, len(outs) - 1)
        th_gr = best_theta(n, src, w, truth)
        gr = METHODS["GR"](n, src, w, th_gr)
        row = dict(dataset=ds.name, K=ds.K, theta_gr=th_gr, theta_rs=th_rs, runs=R,
                   rs_distinct=len({frozenset(o) for o in outs}), rs_mean_1_minus_ari=round(dis, 5),
                   rs_pair_f1_min=round(min(pf), 4), rs_pair_f1_mean=round(stats.mean(pf), 4),
                   rs_pair_f1_max=round(max(pf), 4), rs_tuple_f1_min=round(min(kf), 4),
                   rs_tuple_f1_mean=round(stats.mean(kf), 4), rs_tuple_f1_max=round(max(kf), 4),
                   gr_pair_f1=round(pairwise(gr, truth)[2], 4), gr_tuple_f1=round(ktuple(gr, truth)[2], 4),
                   rs_sweep=" ".join(f"{t}:{f:.3f}" for f, t in sweep))
        rows.append(row); print(row, flush=True)
        st = defaultdict(lambda: [0, 0])
        for comp in cc(n, src, w, th_rs):
            if len(comp) < 2:
                continue
            kind = "source-consistent" if len({src[x] for x in comp}) == len(comp) else "repeats-a-source"
            st[kind][0] += 1
            st[kind][1] += len({restrict(o, comp) for o in outs}) > 1
        for kind, (tot, d) in st.items():
            r = dict(dataset=ds.name, theta=th_rs, kind=kind, components=tot, disagreeing=d,
                     frac=round(d / tot, 4) if tot else 0)
            comp_rows.append(r); print(r, flush=True)
    for fn_, data in ((os.path.join(RESULTS, "rs_own_theta.csv"), rows),
                      (os.path.join(RESULTS, "rs_own_theta_components.csv"), comp_rows)):
        with open(fn_, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)
