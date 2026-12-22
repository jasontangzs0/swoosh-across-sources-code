"""Tables 3 to 7 and Figures 3 to 7, generated from results/*.csv.

Tables (output/tables/):
  dense.tex      Table 7: outputs in 30 orders, pairwise F1, k-tuple F1 and W/OPT, methods x datasets
  conditions.tex Table 4: reducibility violations, ties and order dependence of mutual-best merging
  bounds.tex     Table 5: certified bounds on OPT per dataset
  cost.tex       Table 6: similarity evaluations and seconds, scaling in n and in K
Figures (output/figs/):
  forks.pdf      Figure 4: fork law across thresholds, R-Swoosh order dependence against theta
  quality.pdf    Figure 5: planted worst case under noise, per-component greedy W/OPT on real data
  cost.pdf       Figure 7: evaluations against n, evaluations per record against K
Each part is skipped if its input file does not exist yet.
"""
import csv
import os
import random
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
TAB = os.path.join(HERE, "..", "output", "tables")
FIG = os.path.join(HERE, "..", "output", "figs")
C = ["#2a78d6", "#eb6834", "#1baf7a"]          # validated categorical slots 1-3
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "serif", "font.size": 6.5, "axes.labelsize": 6.5, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.1,
    "legend.fontsize": 5.6, "legend.frameon": False,
})

ORDER = ["Geographic", "NCVoters-5", "NCVoters-10", "Alaska-camera", "Alaska-monitor",
         "Geographic-hard(c0.4,s0.3)", "NCVoters-5-hard(c0.4,s0.3)",
         "Synth-K5-rho0.0", "Synth-K5-rho0.1", "Synth-K5-rho0.2", "Synth-K5-rho0.4"]
COLHEAD = ["Geo", "NCV5", "NCV10", "Cam", "Mon", "Geo-H", "NCV5-H",
           r"$\rho{=}0$", r"$\rho{=}.1$", r"$\rho{=}.2$", r"$\rho{=}.4$"]
SHORT = {"Geographic": "Geographic", "NCVoters-5": "NC Voters 5", "NCVoters-10": "NC Voters 10",
         "Alaska-camera": "Alaska camera", "Alaska-monitor": "Alaska monitor",
         "Geographic-hard(c0.4,s0.3)": "Geographic-H", "NCVoters-5-hard(c0.4,s0.3)": "NC Voters 5-H",
         "Synth-K5-rho0.0": r"Synthetic $\rho=0$", "Synth-K5-rho0.1": r"Synthetic $\rho=0.1$",
         "Synth-K5-rho0.2": r"Synthetic $\rho=0.2$", "Synth-K5-rho0.4": r"Synthetic $\rho=0.4$"}


def family(d):
    return 2 if d.startswith("Synth") else (1 if "hard" in d else 0)


FAMILY = ["real", "hardened", "synthetic"]


def read(name):
    """Reads results/<name>; for the per-dataset outputs also merges <stem>_part0.csv and
    every <stem>__<dataset>.csv, keeping one copy of each dataset."""
    import glob
    stem = name[:-4]
    paths = [os.path.join(RES, name)] if not glob.glob(os.path.join(RES, stem + "__*.csv")) else \
        sorted(glob.glob(os.path.join(RES, stem + "_part0.csv")) + glob.glob(os.path.join(RES, stem + "__*.csv")))
    rows, seen = [], set()
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p) as f:
            part = list(csv.DictReader(f))
        ds = {r.get("dataset") for r in part}
        if ds & seen:
            part = [r for r in part if r.get("dataset") not in seen]
        seen |= ds
        rows += part
    return rows or None


def f3(x):
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0.") else s


def save(name, body):
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, name), "w") as f:
        f.write(body + "\n")
    print("wrote", name)


def savefig(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=250)
    print("wrote", name)


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ Table 7 (dense)
def dense_table():
    runs = read("dense_runs.csv")
    bound = read("rq3_bound.csv")
    if not runs or not bound:
        return
    opt = {r["dataset"]: float(r["opt_or_bound"]) for r in bound if r["method"] == "GR"}
    bounded = {r["dataset"]: r["bounded_components"] != "0" for r in bound if r["method"] == "GR"}
    by = defaultdict(list)
    for r in runs:
        by[(r["method"], r["dataset"])].append(r)
    meths = [("RS", "RS"), ("RS-own", r"RS, own $\theta$"), ("SEQ", "SEQ"), ("CLIP", "CLIP"), ("GR", "GR"),
             ("MB-single", "MB-single"), ("MB-average", "MB-average"), ("MB-complete", "MB-complete"),
             ("MB-centroid", "MB-centroid")]
    ours = {"MB-single", "MB-average", "MB-complete"}
    det = {"CLIP", "GR"}

    def cell(m, d, metric):
        rs = by.get((m, d))
        if not rs:
            return None
        if metric == "outputs":
            return len({r["signature"] for r in rs})
        if metric == "W":
            return sum(float(r["W"]) for r in rs) / len(rs) / opt[d]
        return sum(float(r[metric]) for r in rs) / len(rs)

    blocks = [("outputs", "(a) Distinct outputs in 30 random processing orders"),
              ("pair_f1", "(b) Pairwise F1, mean over orders"),
              ("tuple_f1", r"(c) $k$-tuple F1, mean over orders"),
              ("W", r"(d) $\W/\OPT$, mean over orders ($\ast$: certified lower bound)")]
    rows_m = list(meths)
    ncol = len(ORDER)
    heads = [h + (r"$^\ast$" if bounded[d] else "") for h, d in zip(COLHEAD, ORDER)]
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "r" * ncol + r"@{}}", r"\toprule",
             "Method & " + " & ".join(heads) + r" \\"]
    for bi, (metric, title) in enumerate(blocks):
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{%d}{@{}l}{\textit{%s}} \\[1pt]" % (ncol + 1, title))
        vals = {m: [cell(m, d, metric) for d in ORDER] for m, _ in rows_m}
        best = []
        for j in range(ncol):
            col = [vals[m][j] for m, _ in rows_m if vals[m][j] is not None]
            best.append(max(col) if (metric != "outputs" and col) else None)
        for m, lab in rows_m:
            cells = []
            for j, v in enumerate(vals[m]):
                if v is None:
                    cells.append("--")
                elif metric == "outputs":
                    cells.append("det." if m in det else str(v))
                else:
                    s_ = f3(v)
                    cells.append(r"\textbf{" + s_ + "}" if best[j] is not None and abs(v - best[j]) < 5e-4 else s_)
            row = lab + " & " + " & ".join(cells) + r" \\"
            if m in ours:
                pass
            lines.append(row)
    lines += [r"\bottomrule", r"\end{tabular*}"]
    save("dense.tex", "\n".join(lines))


# ------------------------------------------------------------------ Table 4 (conditions)
def conditions_table():
    rq4 = read("rq4.csv")
    ties = read("dense_ties2.csv")
    runs = read("dense_runs.csv")
    if not rq4 or not ties or not runs:
        return
    rate = {(r["dataset"], r["merge"]): float(r["rate"]) for r in rq4}
    tie = {r["dataset"]: r for r in ties}
    outs = defaultdict(set)
    for r in runs:
        outs[(r["method"], r["dataset"])].add(r["signature"])
    lines = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"\toprule",
             r"& \multicolumn{2}{c}{Violations (\%)} & \multicolumn{2}{c}{Tied best partner} & \multicolumn{2}{c}{Outputs in 30 orders} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"Dataset & Centroid & Concat & Records & Forks & MB-single & MB-centroid \\", r"\midrule"]
    for d in ORDER:
        if d not in tie:
            continue
        if d in ("Geographic-hard(c0.4,s0.3)", "Synth-K5-rho0.0"):
            lines.append(r"\midrule")
        t = tie[d]
        lines.append(f"{SHORT[d]} & {100 * rate[(d, 'centroid')]:.1f} & {100 * rate[(d, 'concat-lex')]:.1f} & "
                     f"{int(t['tied_best']):,} & {t['tied_fork']} & {len(outs[('MB-single', d)])} & "
                     f"{len(outs[('MB-centroid', d)])} \\\\".replace(",", "{,}"))
    lines += [r"\bottomrule", r"\end{tabular*}"]
    save("conditions.tex", "\n".join(lines))


# ------------------------------------------------------------------ Table 5 (bounds)
def bounds_table():
    rows = read("rq3_bound.csv")
    tight = read("rq3_bound_tightness.csv")
    if not rows or not tight:
        return
    gr = {r["dataset"]: r for r in rows if r["method"] == "GR"}
    tt = defaultdict(lambda: [0, 0])
    for r in tight:
        tt[r["dataset"]][0] += 1
        tt[r["dataset"]][1] += abs(float(r["opt"]) - float(r["lp"])) <= 1e-6 * max(1.0, float(r["opt"]))
    lines = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"\toprule",
             r"& \multicolumn{3}{c}{Components} & Bound & \multicolumn{2}{c}{Greedy $\W$ /} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){6-7}",
             r"Dataset & All & LP & Largest & tight & Alg.~\ref{alg:lpbound} & $\mathrm{LP}$ \\", r"\midrule"]
    for d in ORDER:
        if d in ("Geographic-hard(c0.4,s0.3)", "Synth-K5-rho0.0"):
            lines.append(r"\midrule")
        r = gr[d]
        n, eq = tt[d]
        tight_s = f"{100 * eq / n:.1f}" if n else "--"
        lines.append(f"{SHORT[d]} & {int(r['components']):,} & {r['bounded_components']} & "
                     f"{int(r['largest_component']):,} & {tight_s} & {f3(float(r['W_over_bound']))} & "
                     f"{f3(float(r['W_over_matchbound']))} \\\\".replace(",", "{,}"))
    lines += [r"\bottomrule", r"\end{tabular*}"]
    save("bounds.tex", "\n".join(lines))


# ------------------------------------------------------------------ Table 6 (cost)
def cost_table():
    rows = read("rq6.csv")
    if not rows:
        return

    def k(x):
        x = int(x)
        if x >= 10 ** 6:
            return f"{x / 10 ** 6:.1f}M"
        if x >= 10 ** 3:
            return f"{x / 10 ** 3:.1f}K" if x < 10 ** 5 else f"{x / 10 ** 3:.0f}K"
        return str(x)

    lines = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}rrrrrrrrr@{}}", r"\toprule",
             r"& & \multicolumn{2}{c}{SC-Swoosh} & \multicolumn{2}{c}{RS, blocked} & \multicolumn{2}{c}{RS} & GR \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-9}",
             r"$K$ & $n$ & eval. & sec & eval. & sec & eval. & sec & sec \\", r"\midrule"]
    for setting, title in (("N-scaling", r"(a) NC Voters, $K=5$, $\theta=0.6$"),
                           ("K-scaling", r"(b) Synthetic, 600 base entities, $\theta=0.5$")):
        lines.append(r"\multicolumn{9}{@{}l}{\textit{%s}} \\" % title)
        for r in rows:
            if r["setting"] != setting:
                continue
            lines.append(f"{r['K']} & {int(r['n']):,} & {k(r['MB-single_evals'])} & {float(r['MB-single_sec']):.2f} & "
                         f"{k(r['RSb_evals'])} & {float(r['RSb_sec']):.2f} & {k(r['RS_evals'])} & "
                         f"{float(r['RS_sec']):.2f} & {float(r['GR_sec']):.2f} \\\\".replace(",", "{,}"))
        if setting == "N-scaling":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    save("cost.tex", "\n".join(lines))


# ------------------------------------------------------------------ Figure: forks
def forks_figure():
    rows = read("fork_sweep.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.6))
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.25, top=0.88, wspace=0.45)
    ax = axes[0]
    mx = max(int(r["rep_components"]) for r in rows) * 1.08 + 1
    ax.plot([0, mx], [0, mx], color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
    for fam in range(3):
        pts = [r for r in rows if family(r["dataset"]) == fam]
        ax.scatter([int(r["rep_components"]) for r in pts],
                   [int(r["rs_disagree_rep"]) + int(r["rs_disagree_sc"]) for r in pts],
                   s=7, color=C[fam], alpha=0.8, linewidths=0, label=FAMILY[fam], zorder=3)
    ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel("components repeating a source")
    ax.set_ylabel("disagreeing components")
    ax.set_title("(a) Forks", loc="left")
    ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1, markerscale=1.2)
    style(ax)
    ax = axes[1]
    for d in ORDER:
        pts = sorted((float(r["theta"]), float(r["rs_mean_1_minus_ari"])) for r in rows if r["dataset"] == d)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C[family(d)], linewidth=0.8, alpha=0.85,
                    marker="o", markersize=1.8)
    mbmax = max(int(r["mb_single_distinct"]) for r in rows)
    ax.axhline(0, color=INK, linewidth=1.2)
    ax.text(0.205, 0.035, "MB-single", fontsize=5.4, ha="left", va="bottom", color=INK)
    ax.set_xlabel(r"threshold $\theta$")
    ax.set_ylabel(r"R-Swoosh $1-\mathrm{ARI}$")
    ax.set_title("(b) Order dependence", loc="left")
    ax.set_ylim(-0.02, 1.0)
    style(ax)
    savefig(fig, "forks")


# ------------------------------------------------------------------ Figure: quality
def quality_figure():
    rq5 = read("rq5.csv")
    pc = read("percomp.csv")
    if not rq5 or not pc:
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.6))
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.25, top=0.88, wspace=0.42)
    ax = axes[0]
    for k, (K, m) in enumerate(((3, "o"), (4, "s"), (5, "^"))):
        rr = [r for r in rq5 if int(r["K"]) == K]
        x = [float(r["noise_density"]) for r in rr]
        ax.plot(x, [float(r["mean_ratio"]) for r in rr], color=C[k], marker=m, markersize=2.6, label=f"$K={K}$")
        ax.plot(x, [float(r["min_ratio"]) for r in rr], color=C[k], linestyle=":", linewidth=0.8)
        ax.axhline(1 / K, color=C[k], linewidth=0.5, linestyle=(0, (4, 3)), alpha=0.8)
    ax.set_xlim(-0.01, 0.42); ax.set_ylim(0.15, 0.8)
    ax.set_xlabel("density of noise pairs")
    ax.set_ylabel(r"greedy $W/\mathrm{OPT}$")
    ax.set_title("(a) Planted worst case", loc="left")
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.1)
    style(ax)
    ax = axes[1]
    rng = random.Random(0)
    for fam in range(3):
        pts = [r for r in pc if family(r["dataset"]) == fam]
        ax.scatter([int(r["size"]) + rng.uniform(-0.3, 0.3) for r in pts],
                   [float(r["W_GR"]) / float(r["opt"]) for r in pts], s=3, color=C[fam], alpha=0.55,
                   linewidths=0, label=FAMILY[fam])
    ax.axhline(0.25, color=MUTED, linewidth=0.6, linestyle=(0, (4, 3)))
    ax.text(1.5, 0.27, r"largest floor $1/K$", fontsize=5.2, ha="left", color=MUTED)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("component size (records)")
    ax.set_ylabel(r"greedy $W/\mathrm{OPT}$")
    ax.set_title("(b) Real components", loc="left")
    ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.1, markerscale=2, bbox_to_anchor=(1.0, 0.27))
    style(ax)
    savefig(fig, "quality")


# ------------------------------------------------------------------ Figure: cost
def cost_figure():
    rows = read("rq6.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.6))
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.25, top=0.88, wspace=0.42)
    ax = axes[0]
    nr = [r for r in rows if r["setting"] == "N-scaling"]
    n = [int(r["n"]) for r in nr]
    series = (("SC-Swoosh", "MB-single_evals", "o"), ("R-Swoosh, blocked", "RSb_evals", "s"),
              ("R-Swoosh", "RS_evals", "^"))
    for k, (lab, col, m) in enumerate(series):
        ax.plot(n, [int(r[col]) for r in nr], color=C[k], marker=m, markersize=2.6, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(5e3, 2e10)
    ax.set_xticks([2000, 5000, 10000, 20000])
    ax.set_xticklabels(["2K", "5K", "10K", "20K"])
    ax.minorticks_off()
    ax.set_xlabel("input records $n$")
    ax.set_ylabel("similarity evaluations")
    ax.set_title(r"(a) Scaling in $n$", loc="left")
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.1)
    style(ax)
    ax = axes[1]
    kr = [r for r in rows if r["setting"] == "K-scaling"]
    K = [int(r["K"]) for r in kr]
    for k, (lab, col, m) in enumerate(series[:2]):
        ax.plot(K, [int(r[col]) / int(r["n"]) for r in kr], color=C[k], marker=m, markersize=2.6, label=lab)
    ax.set_xlabel("sources $K$")
    ax.set_ylabel("evaluations per record")
    ax.set_ylim(0, 21)
    ax.set_title(r"(b) Scaling in $K$", loc="left")
    ax.legend(loc="center right", handletextpad=0.3, borderaxespad=0.1)
    style(ax)
    savefig(fig, "cost")


# ------------------------------------------------------------------ Figure 3 (dense)
DMETH = [  # key, label, colour slot, marker, filled (filled = one output in every order)
    ("RS", r"RS", 1, "o", False), ("RS-own", r"RS, own $\theta$", 1, "s", False), ("SEQ", "SEQ", 1, "^", False),
    ("CLIP", "CLIP", 2, "D", True), ("MB-centroid", "MB-centroid", 0, "D", False),
    ("MB-single", "MB-single (= GR)", 0, "o", True), ("MB-average", "MB-average", 0, "s", True),
    ("MB-complete", "MB-complete", 0, "^", True)]


def dense_figure():
    with plt.rc_context({"mathtext.fontset": "dejavuserif"}):
        _dense_figure()


def _dense_figure():
    runs = read("dense_runs.csv")
    bound = read("rq3_bound.csv")
    if not runs or not bound:
        return
    opt = {r["dataset"]: float(r["opt_or_bound"]) for r in bound if r["method"] == "GR"}
    bounded = {r["dataset"]: r["bounded_components"] != "0" for r in bound if r["method"] == "GR"}
    by = defaultdict(list)
    for r in runs:
        by[(r["method"], r["dataset"])].append(r)

    def vals(m, d, metric):
        rs = by[(m, d)]
        v = [float(r["W"]) / opt[d] if metric == "W" else float(r[metric]) for r in rs]
        return sum(v) / len(v), min(v), max(v)

    rows = [("pair_f1", "(a) pairwise F1", (0, 1.03), ""), ("tuple_f1", r"(b) $k$-tuple F1", (0, 1.03), ""),
            ("W", r"(c) $W/\mathrm{OPT}$", (0.38, 1.015), "")]
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 3.05), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.075, top=0.885, hspace=0.12)
    nm = len(DMETH); step = 0.8 / nm
    for ax, (metric, ylab, ylim, tag) in zip(axes, rows):
        for j, d in enumerate(ORDER):
            if j:
                sep = j in (5, 7)
                ax.axvline(j - 0.5, color=MUTED if sep else GRID, linewidth=0.7 if sep else 0.5, zorder=0)
            for k, (m, lab, c, mk, filled) in enumerate(DMETH):
                x = j - 0.4 + step * (k + 0.5)
                mean, lo, hi = vals(m, d, metric)
                if hi - lo > 1e-9:
                    ax.plot([x, x], [lo, hi], color=C[c], linewidth=0.8, solid_capstyle="butt", zorder=2)
                ax.plot([x], [mean], marker=mk, markersize=2.9 if mk != "D" else 2.5, linestyle="none",
                        markerfacecolor=C[c] if filled else "white", markeredgecolor=C[c],
                        markeredgewidth=0.7, zorder=3)
        ax.set_ylim(*ylim); ax.set_xlim(-0.5, len(ORDER) - 0.5)
        ax.set_ylabel(ylab)
        ax.grid(True, axis="y", color=GRID, linewidth=0.5); ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    plain = ["Geo", "NCV5", "NCV10", "Cam", "Mon", "Geo-H", "NCV5-H", "ρ=0", "ρ=0.1", "ρ=0.2", "ρ=0.4"]
    labels = [h + ("*" if bounded[d] else "") for h, d in zip(plain, ORDER)]
    axes[-1].set_xticks(range(len(ORDER))); axes[-1].set_xticklabels(labels)
    for x, t in ((2, "real"), (5.5, "hardened"), (8.5, r"synthetic, $K=5$")):
        axes[0].text(x, 1.04, t, transform=axes[0].get_xaxis_transform(), ha="center", va="bottom",
                     fontsize=6.3, color=MUTED, style="italic")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker=mk, markersize=3.2 if mk != "D" else 2.8, linestyle="-" if not filled else "none",
                 linewidth=0.8, color=C[c], markerfacecolor=C[c] if filled else "white", markeredgewidth=0.7)
          for _, _, c, mk, filled in DMETH]
    fig.legend(hs, [lab for _, lab, *_ in DMETH], loc="upper center", ncol=nm, bbox_to_anchor=(0.53, 1.0),
               handletextpad=0.3, columnspacing=1.3, fontsize=6.2)
    savefig(fig, "dense")


# ------------------------------------------------------------------ Table 3 (forks)
def forks_table():
    rows = read("forks_anatomy.csv")
    if not rows:
        return
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0.0]))
    for r in rows:
        a = agg[r["dataset"]][r["kind"]]
        a[0] += 1; a[1] += int(r["gr_correct"]); a[2] += float(r["rs_correct"])
    lines = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"\toprule",
             r"& & \multicolumn{3}{c}{Kind (\%)} & \multicolumn{2}{c}{Correct (\%)} \\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
             r"Dataset & Forks & Rec. & Inv. & Spur. & GR & RS \\", r"\midrule"]
    tot = defaultdict(lambda: [0, 0.0, 0.0])
    for d in ORDER:
        if d not in agg:
            continue
        if d in ("Geographic-hard(c0.4,s0.3)", "Synth-K5-rho0.0"):
            lines.append(r"\midrule")
        a = agg[d]; n = sum(v[0] for v in a.values())
        for k, v in a.items():
            for i in range(3):
                tot[k][i] += v[i]
        rec = a["recoverable"]
        gr, rs = 100 * rec[1] / rec[0], 100 * rec[2] / rec[0]
        lines.append(f"{SHORT[d]} & {n:,} & {100 * a['recoverable'][0] / n:.0f} & {100 * a['inverted'][0] / n:.0f} & "
                     f"{100 * a['spurious'][0] / n:.0f} & {gr:.0f} & {rs:.0f} \\\\".replace(",", "{,}"))
    n = sum(v[0] for v in tot.values()); rec = tot["recoverable"]
    gr, rs = 100 * rec[1] / rec[0], 100 * rec[2] / rec[0]
    lines += [r"\midrule", f"All & {n:,} & {100 * tot['recoverable'][0] / n:.0f} & {100 * tot['inverted'][0] / n:.0f} & "
              f"{100 * tot['spurious'][0] / n:.0f} & {gr:.0f} & {rs:.0f} \\\\".replace(",", "{,}"),
              r"\bottomrule", r"\end{tabular*}"]
    save("forks.tex", "\n".join(lines))
    for k, v in tot.items():
        print("forks", k, v[0], round(v[1] / v[0], 3), round(v[2] / v[0], 3))


# ------------------------------------------------------------------ Figure 6: threshold sensitivity
TMETH = [("RS", "RS", 1, "o", "-", False), ("SEQ", "SEQ", 1, "^", "--", False), ("CLIP", "CLIP", 2, "D", "-", True),
         ("MB-centroid", "MB-centroid", 0, "D", ":", False), ("MB-single", "MB-single", 0, "o", "-", True),
         ("MB-average", "MB-average", 0, "s", "--", True)]
TPANELS = ["Geographic-hard(c0.4,s0.3)", "NCVoters-5-hard(c0.4,s0.3)", "Alaska-camera", "Synth-K5-rho0.4"]


def thsweep_means():
    rows = read("thsweep.csv")
    if not rows:
        return None
    acc = defaultdict(list)
    for r in rows:
        acc[(r["dataset"], r["method"], float(r["theta"]))].append(float(r["pair_f1"]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def threshold_figure():
    with plt.rc_context({"mathtext.fontset": "dejavuserif"}):
        _threshold_figure()


def _threshold_figure():
    mean = thsweep_means()
    if not mean:
        return
    star, _ = __import__("exp_dense").thetas() if False else (None, None)
    with open(os.path.join(RES, "rq12.csv")) as f:
        star = {r["dataset"]: float(r["theta"]) for r in csv.DictReader(f) if r["method"] == "GR"}
    fig, axes = plt.subplots(2, 2, figsize=(3.33, 2.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.115, right=0.99, bottom=0.145, top=0.79, wspace=0.08, hspace=0.36)
    for ax, d in zip(axes.flat, TPANELS):
        for m, lab, c, mk, ls, filled in TMETH:
            pts = sorted((t, v) for (dd, mm, t), v in mean.items() if dd == d and mm == m)
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C[c], linestyle=ls, linewidth=0.9 if m != "MB-single" else 1.3,
                    marker=mk, markersize=2.2, markerfacecolor=C[c] if filled else "white", markeredgewidth=0.5,
                    zorder=4 if m == "MB-single" else 3)
        ax.axvline(star[d], color=MUTED, linewidth=0.5, linestyle=(0, (1, 1.5)), zorder=1)
        ax.set_title(SHORT[d].replace("Synthetic $\\rho=0.4$", r"Synthetic, $\rho=0.4$"), loc="left", fontsize=6.5, pad=2)
        ax.set_ylim(0, 1.02); ax.set_xlim(0.18, 0.82)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel(r"threshold $\theta$")
    for ax in axes[:, 0]:
        ax.set_ylabel("pairwise F1")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=C[c], linestyle=ls, marker=mk, markersize=2.6, linewidth=0.9,
                 markerfacecolor=C[c] if filled else "white", markeredgewidth=0.5) for _, _, c, mk, ls, filled in TMETH]
    fig.legend(hs, [t[1] for t in TMETH], loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0),
               handlelength=2.2, handletextpad=0.4, columnspacing=1.0, fontsize=5.8)
    savefig(fig, "threshold")


def threshold_summary():
    """Numbers for the text: how often each method is within 0.01 of the best at each (dataset, theta)."""
    mean = thsweep_means()
    if not mean:
        return
    settings = sorted({(d, t) for d, _, t in mean})
    meths = sorted({m for _, m, _ in mean})
    for m in meths:
        near = sum(1 for d, t in settings if (d, m, t) in mean and
                   max(mean[(d, mm, t)] for mm in meths if (d, mm, t) in mean) - mean[(d, m, t)] <= 0.01)
        best = [mean[(d, m, t)] for d, t in settings if (d, m, t) in mean]
        print(f"{m:12s} within .01 of best at {near}/{len(settings)} settings")
    # MB-single minus RS and SEQ, per setting
    for o in ("RS", "SEQ", "CLIP", "MB-average", "MB-centroid"):
        diffs = [mean[(d, "MB-single", t)] - mean[(d, o, t)] for d, t in settings if (d, o, t) in mean and (d, "MB-single", t) in mean]
        print(f"MB-single - {o:11s}: min {min(diffs):+.3f} median {sorted(diffs)[len(diffs)//2]:+.3f} max {max(diffs):+.3f} "
              f"positive {sum(x > 0 for x in diffs)}/{len(diffs)}  >= -0.01: {sum(x >= -0.01 for x in diffs)}")


if __name__ == "__main__":
    for f in (dense_table, dense_figure, forks_table, threshold_figure, threshold_summary, conditions_table, bounds_table, cost_table, forks_figure, quality_figure, cost_figure):
        f()
