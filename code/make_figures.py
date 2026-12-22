"""Figure 1b, drawn from results/intro_orders.csv. Writes output/figs/intro_orders.pdf."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "output", "figs")
C = ["#2a78d6", "#eb6834", "#1baf7a"]          # validated categorical slots 1-3
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
})


def read(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------------------------
# Figure 1b (introduction): pairwise F1 of R-Swoosh at its own best threshold in 30 orders,
# against greedy merging (= mutual-best merging; the four datasets below have no tied scores).
# Data: results/intro_orders.csv (code/exp_intro_fig.py).
def intro_figure():
    rows = read("intro_orders.csv")
    sets = (("Geographic", "Geo"), ("NCVoters-5", "NCV5"), ("NCVoters-5-hard(c0.4,s0.3)", "NCV5-H"),
            ("Alaska-camera", "Alaska"))
    fig, ax = plt.subplots(figsize=(1.72, 1.38), constrained_layout=True)
    import random as _r
    rng = _r.Random(0)
    for i, (d, lab) in enumerate(sets):
        rs = [float(r["pair_f1"]) for r in rows if r["dataset"] == d and r["method"] == "RS-own"]
        gr = [float(r["pair_f1"]) for r in rows if r["dataset"] == d and r["method"] == "GR"][0]
        xs = [i + rng.uniform(-0.17, 0.17) for _ in rs]
        ax.scatter(xs, rs, s=5, color=C[1], alpha=0.75, linewidths=0, zorder=3,
                   label="R-Swoosh, 30 orders" if i == 0 else None)
        ax.plot([i - 0.3, i + 0.3], [gr, gr], color=C[0], linewidth=2.0, solid_capstyle="round", zorder=4,
                label="mutual-best" if i == 0 else None)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([l for _, l in sets], fontsize=5.6)
    ax.set_xlim(-0.55, len(sets) - 0.45)
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="y", labelsize=5.6, length=2)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylabel("pairwise F1", fontsize=6, labelpad=1)
    ax.legend(frameon=False, fontsize=5.4, loc="lower left", handlelength=1.0, borderaxespad=0.1,
              handletextpad=0.4, markerscale=1.5)
    ax.grid(True, axis="y", color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    fig.savefig(os.path.join(OUT, "intro_orders.pdf"))
    fig.savefig(os.path.join(OUT, "intro_orders.png"), dpi=300)
    print("wrote intro_orders")


if __name__ == "__main__" and os.path.exists(os.path.join(RES, "intro_orders.csv")):
    os.makedirs(OUT, exist_ok=True)
    intro_figure()
