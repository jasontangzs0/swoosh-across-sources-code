"""Table 2 (datasets). Writes output/tables/datasets.tex."""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "output", "tables")

SHORT = {
    "Geographic": "Geographic", "NCVoters-5": "NC Voters 5", "NCVoters-10": "NC Voters 10",
    "Alaska-camera": "Alaska camera", "Alaska-monitor": "Alaska monitor",
    "Geographic-hard(c0.4,s0.3)": "Geographic-H", "NCVoters-5-hard(c0.4,s0.3)": "NC Voters 5-H",
    "Synth-K5-rho0.0": r"Synthetic $\rho=0$", "Synth-K5-rho0.1": r"Synthetic $\rho=0.1$",
    "Synth-K5-rho0.2": r"Synthetic $\rho=0.2$", "Synth-K5-rho0.4": r"Synthetic $\rho=0.4$",
}
ORDER = list(SHORT)
# dataset statistics, from exp_common.prepared
STATS = {
    "Geographic": (4, 3054, 820, 786, 21245), "NCVoters-5": (5, 2840, 2000, 265, 21348),
    "NCVoters-10": (10, 3069, 2000, 158, 22171), "Alaska-camera": (24, 874, 103, 100, 6196),
    "Alaska-monitor": (26, 1273, 232, 179, 9940),
    "Geographic-hard(c0.4,s0.3)": (4, 3815, 1079, 1013, 26600),
    "NCVoters-5-hard(c0.4,s0.3)": (5, 3662, 2605, 346, 28511),
    "Synth-K5-rho0.0": (5, 1190, 400, 362, 8434), "Synth-K5-rho0.1": (5, 1310, 438, 392, 9226),
    "Synth-K5-rho0.2": (5, 1391, 473, 430, 9912), "Synth-K5-rho0.4": (5, 1590, 540, 485, 11107),
}


def read(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


def f3(x):
    s = f"{float(x):.3f}"
    return s[1:] if s.startswith("0.") else s


def midrule_before(d):
    return d in ("Geographic-hard(c0.4,s0.3)", "Synth-K5-rho0.0")


def datasets_table(rq12):
    gr = {r["dataset"]: r for r in rq12 if r["method"] == "GR"}
    lines = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}", r"\toprule",
             r"Dataset & $K$ & Records & Entities & Multi & Pairs & $\theta^*$ & $k$-F1 \\", r"\midrule"]
    for d in ORDER:
        K, n, e, m, p = STATS[d]
        if midrule_before(d):
            lines.append(r"\midrule")
        lines.append(f"{SHORT[d]} & {K} & {n:,} & {e:,} & {m:,} & {p:,} & {float(gr[d]['theta']):.2f} & "
                     f"{f3(gr[d]['tuple_f1_min'])} \\\\".replace(",", "{,}"))
    lines += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    body = datasets_table(read("rq12.csv"))
    with open(os.path.join(OUT, "datasets.tex"), "w") as f:
        f.write(body + "\n")
    print(body)
