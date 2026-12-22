"""Similarity and blocking (Section 6.1).

Base pair scores s(x, y) in [0, 1] for candidate pairs only (non-candidates score 0):
  emb    : cosine of all-MiniLM-L6-v2 sentence embeddings (normalised), clipped at 0
  lex    : Jaccard similarity of character 3-gram sets
  hybrid : mean of emb and lex
For datasets with coordinates (Geographic), the score is multiplied by a distance factor
exp(-d / 100 km) when both records have coordinates.
Blocking: each record's top-k embedding neighbours among records of other sources.
"""
import math
import os

import numpy as np

CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "cache")
_model = None


def embed(ds, tag=None):
    global _model
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{tag or ds.name}.npy")
    if os.path.exists(path):
        E = np.load(path)
        if len(E) == len(ds.records):
            return E
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    E = _model.encode([r.text for r in ds.records], batch_size=128, normalize_embeddings=True,
                      show_progress_bar=False).astype(np.float32)
    np.save(path, E)
    return E


def grams(t, n=3):
    t = f"  {t.lower()} "
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def geo_factor(a, b):
    if a.lat is None or b.lat is None or a.lon is None or b.lon is None:
        return 1.0
    p = math.pi / 180
    dlat, dlon = (b.lat - a.lat) * p, (b.lon - a.lon) * p
    h = math.sin(dlat / 2) ** 2 + math.cos(a.lat * p) * math.cos(b.lat * p) * math.sin(dlon / 2) ** 2
    d = 2 * 6371 * math.asin(min(1.0, math.sqrt(h)))
    return math.exp(-d / 100.0)


def candidate_scores(ds, E, mode="hybrid", k=10):
    """Returns dict (i, j) -> score for candidate pairs i < j from different sources."""
    n = len(ds.records)
    src = np.array([r.src for r in ds.records])
    G = [grams(r.text) for r in ds.records]
    pairs = set()
    for start in range(0, n, 1024):
        S = E[start:start + 1024] @ E.T
        for a in range(S.shape[0]):
            i = start + a
            row = S[a].copy()
            row[src == src[i]] = -2.0          # never block same-source pairs
            top = np.argpartition(-row, min(k, n - 1))[:k]
            for j in top:
                if row[j] > -2.0:
                    pairs.add((min(i, int(j)), max(i, int(j))))
    w = {}
    for i, j in pairs:
        e = max(0.0, float(E[i] @ E[j]))
        if mode == "emb":
            s = e
        else:
            gi, gj = G[i], G[j]
            lx = len(gi & gj) / max(1, len(gi | gj))
            s = lx if mode == "lex" else 0.5 * (e + lx)
        s *= geo_factor(ds.records[i], ds.records[j])
        w[(i, j)] = s
    return w
