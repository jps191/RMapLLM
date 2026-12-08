"""Draws the figures for the project update.  python paper/make_figures.py

Baseline numbers come from results/baselines_dev.json (python -m relmap.baselines --json ...);
Gemma numbers are the dev results in results_dev_final.txt and results_dev_round2.txt.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

MAROON, GOLD = "#501214", "#8d734a"          # Texas State University maroon and gold
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d4", "#ffffff"
ERRBAR = "#000000"                           # error bars: black, with end caps

base = json.loads((ROOT / "results" / "baselines_dev.json").read_text())["baselines"]
pct = lambda r: (100 * r["accuracy"], 100 * r["ci"][0], 100 * r["ci"][1])

rows = [  # (label, accuracy, lo, hi, group)
    ("Random guess", *pct(base["random"]), "base"),
    ("Always answer A", *pct(base["always A"]), "base"),
    ("Closest word count", *pct(base["length"]), "base"),
    ("TF-IDF most similar", *pct(base["tfidf_most"]), "base"),
    ("TF-IDF least similar", *pct(base["tfidf_least"]), "base"),
    ("Direct answer", 21.3, 13.7, 29.4, "llm"),
    ("Step-by-step (CoT)", 43.4, 33.6, 53.4, "llm"),
    ("List relations, then answer", 7.4, 2.6, 12.9, "llm"),
    ("Model lists, code matches", 46.7, 37.9, 55.2, "llm"),   # rescored with the Dec 2026 parser
    ("Hybrid (code, else CoT)", 64.8, 56.5, 73.2, "llm"),     # rescored with the Dec 2026 parser
    ("Gold relations, direct*", 45.9, 37.2, 54.5, "llm"),
    ("Gold relations, CoT*", 70.5, 62.6, 78.2, "llm"),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK})
fig, ax = plt.subplots(figsize=(3.3, 3.9), dpi=300)
fig.patch.set_facecolor(SURFACE)
ys = list(range(len(rows)))[::-1]
for y, (label, acc, lo, hi, g) in zip(ys, rows):
    color = GOLD if g == "base" else MAROON
    ax.barh(y, max(acc, 0.4), height=0.62, color=color, edgecolor=SURFACE, linewidth=1)
    if hi > lo:
        ax.plot([lo, hi], [y, y], color=ERRBAR, linewidth=0.9, solid_capstyle="butt")
        ax.plot([lo, lo], [y - 0.15, y + 0.15], color=ERRBAR, linewidth=0.9)
        ax.plot([hi, hi], [y - 0.15, y + 0.15], color=ERRBAR, linewidth=0.9)
    ax.text(max(hi, acc) + 1.5, y, f"{acc:.1f}", va="center", ha="left", fontsize=7, color=INK2)
ax.axvline(25, color=INK2, linestyle=(0, (3, 2)), linewidth=0.7, zorder=0)
ax.axhline(ys[4] - 0.5, color=GRID, linewidth=0.8)
ax.set_yticks(ys, [r[0] for r in rows])
ax.set_xlim(0, 100)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlabel("Accuracy (%), dev split, n = 122")
ax.xaxis.grid(True, color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GOLD), plt.Rectangle((0, 0), 1, 1, color=MAROON)],
          labels=["No-model baseline", "Gemma 4 E4B prompt"], loc="lower center", bbox_to_anchor=(0.28, 1.0), ncol=2, fontsize=7,
          frameon=False, handlelength=1.2, columnspacing=1.0)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"baselines.{ext}", facecolor=SURFACE)
print("wrote", OUT / "baselines.pdf")
