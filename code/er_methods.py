"""Methods compared in the experiments (Section 6.1).

All methods take n records with sources `src`, candidate scores `w` ((i, j) -> s, i < j; absent
pairs score 0) and a threshold theta, and return a partition as a list of frozensets of record
ids. Methods whose output can depend on processing order take an `rng`.
"""
import itertools
import random
from collections import defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp

from scswoosh import Rec, sc_swoosh


def _adj(n, w, theta):
    adj = defaultdict(dict)
    for (i, j), s in w.items():
        if s >= theta:
            adj[i][j] = s
            adj[j][i] = s
    return adj


def _ws(w, i, j):
    return w.get((i, j) if i < j else (j, i), 0.0)


# ---------- CC: connected components, ignoring sources ----------
def cc(n, src, w, theta, rng=None):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for (i, j), s in w.items():
        if s >= theta:
            parent[find(i)] = find(j)
    groups = defaultdict(set)
    for i in range(n):
        groups[find(i)].add(i)
    return [frozenset(g) for g in groups.values()]


# ---------- GR: Zhang et al. greedy multi-partite matching ----------
def greedy(n, src, w, theta, rng=None):
    cl = {i: frozenset([i]) for i in range(n)}
    mask = {i: 1 << src[i] for i in range(n)}
    edges = sorted(((s, i, j) for (i, j), s in w.items() if s >= theta), reverse=True)
    for s, i, j in edges:
        ci, cj = cl[i], cl[j]
        if ci is cj:
            continue
        mi = mask[next(iter(ci))]; mj = mask[next(iter(cj))]
        if mi & mj:
            continue
        m = ci | cj
        for r in m:
            cl[r] = m
            mask[r] = mi | mj
    return list({id(c): c for c in cl.values()}.values())


# ---------- RS: R-Swoosh with the source-aware Boolean match (union-class match) ----------
def rswoosh(n, src, w, theta, rng):
    adj = _adj(n, w, theta)
    I = [(frozenset([i]), 1 << src[i]) for i in range(n)]
    rng.shuffle(I)
    Rp = []
    while I:
        r, mr = I.pop()
        hit = None
        order = list(range(len(Rp)))
        rng.shuffle(order)
        for k in order:
            s, ms = Rp[k]
            if mr & ms:
                continue
            if any(y in adj[x] for x in r for y in s):
                hit = k
                break
        if hit is None:
            Rp.append((r, mr))
        else:
            s, ms = Rp.pop(hit)
            I.append((r | s, mr | ms))
    return [r for r, _ in Rp]


# ---------- MB: SC-Swoosh mutual-best merging ----------
def mb(n, src, w, theta, rng=None, linkage="single", E=None):
    adjall = defaultdict(set)
    for (i, j) in w:
        adjall[i].add(j); adjall[j].add(i)

    def base_scores(a, b):
        return [_ws(w, x, y) for x in a.base for y in b.base]

    if linkage == "single":
        sim = lambda a, b: max(base_scores(a, b))
    elif linkage == "average":
        sim = lambda a, b: sum(base_scores(a, b)) / (len(a.base) * len(b.base))
    elif linkage == "complete":
        sim = lambda a, b: min(base_scores(a, b))
    elif linkage == "centroid":  # consolidating merge: normalised embedding centroid (not reducible)
        sim = lambda a, b: float(a.payload @ b.payload)
    else:
        raise ValueError(linkage)

    def merge(a, b, rid):
        p = None
        if linkage == "centroid":
            v = E[list(a.base | b.base)].mean(axis=0)
            p = v / (np.linalg.norm(v) + 1e-12)
        return Rec(rid, a.base | b.base, a.mask | b.mask, p)

    def neighbours(x, active):
        # candidate partners: active records containing a blocking neighbour of x's base
        owner = neighbours.owner
        out = set()
        for b in x.base:
            for y in adjall[b]:
                o = owner.get(y)
                if o is not None and o in active:
                    out.add(o)
        return out

    recs = [Rec(i, frozenset([i]), 1 << src[i], E[i] if (linkage == "centroid") else None) for i in range(n)]
    if rng is not None:
        rng.shuffle(recs)
    owner = {i: i for i in range(n)}
    neighbours.owner = owner

    def merge_tracked(a, b, rid):
        m = merge(a, b, rid)
        for x in m.base:
            owner[x] = rid
        return m
    finals, st = sc_swoosh(recs, sim, merge_tracked, theta, neighbours=neighbours)
    mb.last_stats = st
    return [r.base for r in finals]


# ---------- SEQ: source-by-source matching with optimal assignment per step ----------
def seq(n, src, w, theta, rng):
    K = max(src) + 1
    order = list(range(K))
    rng.shuffle(order)
    by_src = defaultdict(list)
    for i in range(n):
        by_src[src[i]].append(i)
    clusters = [[i] for i in by_src[order[0]]]
    cmask = [1 << order[0] for _ in clusters]
    for k in order[1:]:
        new = by_src[k]
        if not new:
            continue
        S = np.full((len(clusters), len(new)), -1.0)
        for a, c in enumerate(clusters):
            for b, r in enumerate(new):
                s = max(_ws(w, x, r) for x in c)
                if s >= theta:
                    S[a, b] = s
        assigned = set()
        if clusters:
            rows, cols = linear_sum_assignment(-S)
            for a, b in zip(rows, cols):
                if S[a, b] >= theta:
                    clusters[a].append(new[b]); cmask[a] |= 1 << k; assigned.add(b)
        for b, r in enumerate(new):
            if b not in assigned:
                clusters.append([r]); cmask.append(1 << k)
    return [frozenset(c) for c in clusters]


# ---------- CLIP (Saeedi, Peukert, Rahm, ESWC 2018, Algorithm 1) ----------
def clip(n, src, w, theta, rng=None, priority="famer"):
    """Faithful to Algorithm 1 of the CLIP paper.
    Similarity graph = candidate links with s >= theta.
    Link strength: strong if the maximum link to the other source for both endpoints, normal if
    for one, weak otherwise. Link degree = min vertex degree of the endpoints.
    Phase 1: connected components of strong links; keep complete clusters (source-consistent,
    all K sources). Phase 2: remove them, drop weak links, take connected components of strong +
    normal links; accept source-consistent components as they are; in inconsistent components
    merge linked clusters by link priority unless that would repeat a source.
    Priority: the CLIP paper lists similarity, strength and degree without fixing how they combine. We
    follow the authors' implementation (FAMER_Clustering, CLIPConfig and
    Edge2EdgeInfo): priority = 0.5 * similarity + 0.3 * strength, with strong = 2, normal = 1; the
    degree coefficient is defined there but not used in phase 2. priority="lex" ranks by
    (strength, similarity, -degree) instead."""
    K = max(src) + 1
    full = (1 << K) - 1
    edges = [(s, i, j) for (i, j), s in w.items() if s >= theta]
    deg = defaultdict(int)
    best = defaultdict(lambda: -1.0)
    for s, i, j in edges:
        deg[i] += 1; deg[j] += 1
        best[(i, src[j])] = max(best[(i, src[j])], s)
        best[(j, src[i])] = max(best[(j, src[i])], s)
    strength = {}
    for s, i, j in edges:
        a = s >= best[(i, src[j])]; b = s >= best[(j, src[i])]
        strength[(i, j)] = 2 if (a and b) else (1 if (a or b) else 0)

    def components(nodes, links):
        par = {v: v for v in nodes}
        def f(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for _, i, j in links:
            par[f(i)] = f(j)
        g = defaultdict(set)
        for v in nodes:
            g[f(v)].add(v)
        return list(g.values())

    def mask_of(c):
        m = 0
        for v in c:
            m |= 1 << src[v]
        return m

    def consistent(c):
        return len({src[v] for v in c}) == len(c)

    out = []
    strong = [e for e in edges if strength[(e[1], e[2])] == 2]
    done = set()
    for c in components(range(n), strong):                      # phase 1
        if consistent(c) and mask_of(c) == full:
            out.append(frozenset(c)); done |= c
    rest = [v for v in range(n) if v not in done]
    links = [e for e in edges if strength[(e[1], e[2])] >= 1 and e[1] not in done and e[2] not in done]
    for comp in components(rest, links):                         # phase 2
        if consistent(comp):
            out.append(frozenset(comp)); continue
        intra = [e for e in links if e[1] in comp and e[2] in comp]
        if priority == "lex":
            intra.sort(key=lambda e: (strength[(e[1], e[2])], e[0], -min(deg[e[1]], deg[e[2]])), reverse=True)
        else:
            intra.sort(key=lambda e: 0.5 * e[0] + 0.3 * strength[(e[1], e[2])], reverse=True)
        cl = {v: frozenset([v]) for v in comp}
        for s, i, j in intra:
            ci, cj = cl[i], cl[j]
            if ci is cj or (mask_of(ci) & mask_of(cj)):
                continue                                         # conflicting link removed
            m = ci | cj
            for v in m:
                cl[v] = m
        out.extend({id(c): c for c in cl.values()}.values())
    return out


# ---------- OPT: exact best source-consistent partition per component (small components) ----------
def opt_component(nodes, src, w, theta, max_nodes=40):
    nodes = sorted(nodes)
    if len(nodes) > max_nodes:
        return None
    pairs = list(itertools.combinations(nodes, 2))
    if not pairs:
        return 0.0
    idx = {p: k for k, p in enumerate(pairs)}
    c = -np.array([(_ws(w, a, b) if _ws(w, a, b) >= theta else 0.0) for a, b in pairs])
    ub = np.array([0.0 if src[a] == src[b] else 1.0 for a, b in pairs])
    rows = []
    for a, b, d in itertools.combinations(nodes, 3):
        for x, y, z in (((a, b), (b, d), (a, d)), ((a, b), (a, d), (b, d)), ((a, d), (b, d), (a, b))):
            row = np.zeros(len(pairs)); row[idx[x]] += 1; row[idx[y]] += 1; row[idx[z]] -= 1
            rows.append(row)
    cons = [LinearConstraint(np.array(rows), -np.inf, 1)] if rows else []
    res = milp(c, constraints=cons, integrality=np.ones(len(pairs)), bounds=Bounds(0, ub))
    return -res.fun if res.success else None


def W(partition, w, theta):
    tot = 0.0
    for c in partition:
        for a, b in itertools.combinations(sorted(c), 2):
            s = _ws(w, a, b)
            if s >= theta:
                tot += s
    return tot


METHODS = {"CC": cc, "GR": greedy, "RS": rswoosh, "SEQ": seq, "CLIP": clip,
           "MB-single": lambda *a, **k: mb(*a, linkage="single", **k),
           "MB-average": lambda *a, **k: mb(*a, linkage="average", **k),
           "MB-complete": lambda *a, **k: mb(*a, linkage="complete", **k)}
ORDER_DEPENDENT = {"RS", "SEQ"}
