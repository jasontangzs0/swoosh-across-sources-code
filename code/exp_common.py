"""Shared experiment setup: dataset registry, hardening by perturbation, cached candidate scores."""
import copy
import os
import pickle
import random

from er_data import Dataset, Record, corrupt, generate, load_alaska, load_geo, load_ncvr
from er_sim import candidate_scores, embed

CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "cache")
QUALIFIERS = ["North", "South", "New", "Old", "II", "Pro", "Mini", "Plus", "Lake", "Port", "West", "East"]


def sibling_text(text, rng):
    """A distinct but near-identical entity: change or add one distinguishing token."""
    toks = text.split()
    nums = [i for i, t in enumerate(toks) if any(ch.isdigit() for ch in t)]
    r = rng.random()
    if nums and r < 0.4:
        i = rng.choice(nums)
        t = toks[i]
        digs = [k for k, ch in enumerate(t) if ch.isdigit()]
        k = rng.choice(digs)
        toks[i] = t[:k] + str((int(t[k]) + rng.randint(1, 9)) % 10) + t[k + 1:]
    elif r < 0.75:
        toks.insert(rng.randrange(len(toks) + 1), rng.choice(QUALIFIERS))
    else:
        i = rng.randrange(len(toks))
        toks[i] = rng.choice(QUALIFIERS)
    return " ".join(toks)


def harden(ds, corruption=0.4, sibling_rate=0.3, seed=0):
    """Perturb a real benchmark: (1) per-source corruption of every record's text, with a level
    drawn per source in [0.5c, 1.5c]; (2) for a fraction of entities, a sibling entity with
    near-identical records in a random subset of the same sources (coordinates moved 20-80 km).
    Sources stay duplicate-free because siblings are new entities."""
    rng = random.Random(seed)
    K = ds.K
    levels = [min(1.0, rng.uniform(0.5 * corruption, 1.5 * corruption)) for _ in range(K)]
    by_ent = {}
    for r in ds.records:
        by_ent.setdefault(r.entity, []).append(r)
    recs = []
    for r in ds.records:
        recs.append(Record(len(recs), r.src, r.entity, corrupt(r.text, levels[r.src], rng), r.lat, r.lon))
    for e, rs in by_ent.items():
        if rng.random() >= sibling_rate:
            continue
        canon = max((r.text for r in rs), key=len)
        stext = sibling_text(canon, rng)
        dlat = rng.choice([-1, 1]) * rng.uniform(0.2, 0.7)
        keep = [r for r in rs if rng.random() < 0.8] or [rs[0]]
        for r in keep:
            lat = None if r.lat is None else r.lat + dlat
            recs.append(Record(len(recs), r.src, e + "#sib", corrupt(stext, levels[r.src], rng), lat, r.lon))
    out = Dataset(f"{ds.name}-hard(c{corruption},s{sibling_rate})", K, recs, ds.source_names)
    assert out.check_duplicate_free() == 0
    return out


def registry(hard=False):
    base = {
        "Geographic": lambda: load_geo(),
        "NCVoters-5": lambda: load_ncvr(5, 2000),
        "NCVoters-10": lambda: load_ncvr(10, 2000),
        "Alaska-camera": lambda: load_alaska("camera"),
        "Alaska-monitor": lambda: load_alaska("monitor"),
    }
    return base


def prepared(name, ds_fn, mode="hybrid", k=10, hard=None):
    """Returns (ds, E, src, w), cached on disk."""
    tag = f"{name}{'' if hard is None else f'-hard-c{hard[0]}-s{hard[1]}'}-{mode}-k{k}"
    path = os.path.join(CACHE, f"{tag}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    ds = ds_fn()
    if hard is not None:
        ds = harden(ds, *hard)
    E = embed(ds, tag=f"{name}{'' if hard is None else f'-hard-c{hard[0]}-s{hard[1]}'}")
    w = candidate_scores(ds, E, mode, k)
    src = [r.src for r in ds.records]
    out = (ds, E, src, w)
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out
