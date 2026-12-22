"""Smoke test: every method on Geographic and one synthetic dataset, one threshold."""
import random, time
from er_data import load_geo, generate
from er_sim import embed, candidate_scores
from er_methods import METHODS, ORDER_DEPENDENT, W
from er_metrics import truth_partition, pairwise, ktuple, violations, ari

for ds in (load_geo(), generate(K=5, n_entities=400, sibling_rate=0.2, seed=1)):
    E = embed(ds); src = [r.src for r in ds.records]; n = len(src)
    t0 = time.time(); w = candidate_scores(ds, E, "hybrid", k=10)
    truth = truth_partition(ds)
    print(f"\n{ds.name}: n={n}, K={ds.K}, candidate pairs={len(w)} ({time.time()-t0:.1f}s)")
    for theta in (0.5,):
        for name, f in METHODS.items():
            t0 = time.time()
            outs = [f(n, src, w, theta, rng=random.Random(s)) for s in range(5 if name in ORDER_DEPENDENT or name.startswith('MB') else 1)]
            p = outs[0]
            dis = sum(1 - ari(outs[0], o, n) for o in outs[1:]) / max(1, len(outs) - 1)
            pw = pairwise(p, truth); kt = ktuple(p, truth)
            print(f"  {name:12s} pairF1={pw[2]:.3f} tupleF1={kt[2]:.3f} W={W(p,w,theta):8.1f} viol={violations(p,src):4d} "
                  f"distinct={len(set(frozenset(o) for o in outs))}/{len(outs)} 1-ARI={dis:.4f} ({time.time()-t0:.1f}s)")
