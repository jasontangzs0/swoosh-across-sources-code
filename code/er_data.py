"""Data loaders and the K-partite perturbation generator (Section 6.1).

Every loader returns a Dataset: a list of records, each with a source index, the true entity
id, a text rendering for similarity, and optional coordinates. Every dataset is checked to be
source-consistent: no (source, entity) pair has two records.
"""
import csv
import json
import os
import random
import re
import string
from collections import Counter, defaultdict
from dataclasses import dataclass, field

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "extracted")


@dataclass
class Record:
    rid: int
    src: int
    entity: str
    text: str
    lat: float = None
    lon: float = None


@dataclass
class Dataset:
    name: str
    K: int
    records: list
    source_names: list = field(default_factory=list)

    def check_duplicate_free(self):
        c = Counter((r.src, r.entity) for r in self.records)
        dup = sum(v - 1 for v in c.values() if v > 1)
        return dup

    def summary(self):
        ents = Counter(r.entity for r in self.records)
        return {"name": self.name, "K": self.K, "records": len(self.records),
                "entities": len(ents),
                "avg_records_per_entity": round(len(self.records) / max(1, len(ents)), 2),
                "duplicates_within_source": self.check_duplicate_free()}


# ---------------- A. Geographic settlements (Leipzig) ----------------
def load_geo():
    d = os.path.join(ROOT, "leipzig", "geographicalSettelments", "geographicalSettelments")
    recs_raw = {}
    with open(os.path.join(d, "settlements.json")) as f:
        for line in f:
            line = line.strip()
            if line:
                o = json.loads(line)
                recs_raw[o["id"]] = o["data"]
    ent = {}
    with open(os.path.join(d, "combinedSettlements(PerfectMatch).json")) as f:
        for line in f:
            line = line.strip()
            if line:
                o = json.loads(line)
                for v in o["data"]["clusteredVertices"]:
                    ent[v] = f"C{o['id']}"
    srcs = sorted({v["ontology"] for v in recs_raw.values()})
    sidx = {s: i for i, s in enumerate(srcs)}
    records = []
    for i, (vid, v) in enumerate(sorted(recs_raw.items())):
        records.append(Record(i, sidx[v["ontology"]], ent.get(vid, f"S{vid}"), v.get("label", ""),
                              v.get("lat"), v.get("lon")))
    return Dataset("Geographic", len(srcs), records, srcs)


# ---------------- A. North Carolina voters (Leipzig) ----------------
def load_ncvr(parties=5, n_entities=2000, seed=0):
    d = os.path.join(ROOT, "leipzig", f"{parties}Party-ocp20", f"{parties}Party-ocp20")
    files = sorted(f for f in os.listdir(d) if f.endswith(".csv"))
    rows = []
    for k, fn in enumerate(files):
        with open(os.path.join(d, fn), newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                rows.append((k, row["recid"], " ".join(row[c] for c in ("givenname", "surname", "suburb", "postcode"))))
    rng = random.Random(seed)
    ids = sorted({r[1] for r in rows})
    keep = set(rng.sample(ids, min(n_entities, len(ids))))
    records = [Record(i, k, e, t) for i, (k, e, t) in enumerate((r for r in rows if r[1] in keep))]
    for i, r in enumerate(records):
        r.rid = i
    return Dataset(f"NCVoters-{parties}", len(files), records, files)


# ---------------- B. Alaska, made duplicate-free ----------------
def load_alaska(vertical="camera", seed=0, sources=None):
    base = os.path.join(ROOT, "alaska", vertical, vertical)
    gt = os.path.join(base, f"{vertical}_ground_truths", f"{vertical}_entity_resolution_gt.csv")
    per = defaultdict(list)
    with open(gt) as f:
        for row in csv.DictReader(f):
            src, sid = row["spec_id"].split("//")
            per[(src, row["entity_id"])].append(sid)
    rng = random.Random(seed)
    all_srcs = sorted({s for s, _ in per})
    use = all_srcs if sources is None else [s for s in all_srcs if s in set(sources)]
    sidx = {s: i for i, s in enumerate(use)}
    records = []
    for (src, eid), sids in sorted(per.items()):
        if src not in sidx:
            continue
        sid = rng.choice(sorted(set(sids)))  # one record per (source, entity): duplicate-free
        with open(os.path.join(base, f"{vertical}_specs", src, f"{sid}.json")) as f:
            spec = json.load(f)
        title = spec.get("<page title>", "")
        extras = " ".join(f"{k} {v}" for k, v in spec.items()
                          if k != "<page title>" and isinstance(v, str) and len(v) < 60)[:300]
        records.append(Record(len(records), sidx[src], eid, f"{title} {extras}".strip()))
    return Dataset(f"Alaska-{vertical}", len(use), records, use)


# ---------------- C. K-partite perturbation generator ----------------
def _typo(w, rng):
    if len(w) < 3:
        return w
    i = rng.randrange(len(w))
    op = rng.random()
    if op < 0.33:
        return w[:i] + w[i + 1:]
    if op < 0.66:
        return w[:i] + rng.choice(string.ascii_lowercase) + w[i + 1:]
    j = min(i + 1, len(w) - 1)
    return w[:i] + w[j] + w[i] + w[j + 1:]


def corrupt(text, level, rng):
    """level in [0, 1]: probability-scaled typos, token drops, abbreviations and swaps."""
    toks = text.split()
    out = []
    for t in toks:
        r = rng.random()
        if r < 0.15 * level and len(toks) > 3:
            continue                                   # drop token
        if r < 0.35 * level:
            t = _typo(t, rng)                          # typo
        elif r < 0.45 * level and len(t) > 4:
            t = t[0] + "."                             # abbreviate
        out.append(t)
    if rng.random() < 0.3 * level and len(out) > 2:
        i = rng.randrange(len(out) - 1)
        out[i], out[i + 1] = out[i + 1], out[i]        # swap
    return " ".join(out)


def load_dblp_seeds():
    path = os.path.join(ROOT, "leipzig", "DBLP-ACM", "DBLP2.csv")
    seeds = []
    with open(path, newline="", encoding="latin-1") as f:
        for row in csv.DictReader(f):
            seeds.append((row["id"], f"{row['title']} {row['authors']} {row['venue']} {row['year']}"))
    return seeds


def make_sibling(text, rng):
    """A distinct but near-identical entity (creates forks): change one content word or the year."""
    toks = text.split()
    yrs = [i for i, t in enumerate(toks) if re.fullmatch(r"(19|20)\d\d", t)]
    if yrs and rng.random() < 0.5:
        i = yrs[-1]
        toks[i] = str(int(toks[i]) + rng.choice([-2, -1, 1, 2]))
    else:
        i = rng.randrange(len(toks))
        toks[i] = rng.choice(["Efficient", "Scalable", "Adaptive", "Robust", "Parallel", "Distributed"])
    return " ".join(toks)


def generate(K=5, n_entities=500, coverage=0.6, quality=(0.2, 0.6), sibling_rate=0.1,
             seeds=None, seed=0, skew=False):
    """K duplicate-free sources from clean seed entities.
    coverage: probability an entity appears in a source (skew=True: per-source coverage varies).
    quality: (min, max) corruption level, one level per source.
    sibling_rate: fraction of entities that get a near-identical distinct sibling."""
    rng = random.Random(seed)
    seeds = seeds or load_dblp_seeds()
    base = rng.sample(seeds, n_entities)
    ents = [(eid, txt) for eid, txt in base]
    for eid, txt in base:
        if rng.random() < sibling_rate:
            ents.append((eid + "#sib", make_sibling(txt, rng)))
    levels = [rng.uniform(*quality) for _ in range(K)]
    covs = [min(0.95, max(0.1, rng.betavariate(1.2, 1.2))) if skew else coverage for _ in range(K)]
    records = []
    for eid, txt in ents:
        present = [k for k in range(K) if rng.random() < covs[k]]
        if not present:
            present = [rng.randrange(K)]
        for k in present:                              # at most once per source
            records.append(Record(len(records), k, eid, corrupt(txt, levels[k], rng)))
    return Dataset(f"Synth-K{K}-rho{sibling_rate}", K, records, [f"s{k}" for k in range(K)])


if __name__ == "__main__":
    for ds in (load_geo(), load_ncvr(5, 2000), load_ncvr(10, 2000),
               load_alaska("camera"), load_alaska("monitor"),
               generate(K=5, n_entities=500, sibling_rate=0.1)):
        print(ds.summary())
