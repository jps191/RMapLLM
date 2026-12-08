"""Draws one figure per headline finding that had no figure yet.  python paper/make_findings_figures.py

  finding1_listing_vs_cot   listing then answering vs step-by-step reasoning, every model and split
  finding2_hybrid_vs_cot    hybrid minus step-by-step reasoning (paired), every model and split
  finding4_reread           re-read gain over the hybrid (paired), dev vs test

All runs are single runs at temperature 0. Gemma thinking off: results/gemma-4-E4B-q4.jsonl;
Gemma thinking on, test: results/gemma-4-E4B-q4.think.test.jsonl; Qwen3 4B (8000-token cap):
results/qwen3-4b-instruct-2507{,.test}.jsonl. Intervals are the report's bootstrap over paraphrase
groups (relmap.evaluate.ci), paired on the same questions for differences.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from relmap import evaluate as ev  # noqa: E402
from relmap.verify import load  # noqa: E402

OUT = ROOT / "paper" / "figures"
R = ROOT / "results"

MAROON, GOLD = "#501214", "#8d734a"          # Texas State University maroon and gold
GREY = "#9a9994"                             # step-by-step reference, drawn hollow
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d4", "#ffffff"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK, "text.color": INK})

GEMMA = dict(color=MAROON, marker="o", name="Gemma 4 E4B")
QWEN = dict(color=GOLD, marker="s", name="Qwen3 4B")


def split(rows, which):
    return [r for r in rows if (r["split"] == "dev") == (which == "dev")]


gemma = load(R / "gemma-4-E4B-q4.jsonl")
qwen = load(R / "qwen3-4b-instruct-2507.jsonl") + load(R / "qwen3-4b-instruct-2507.test.jsonl")
SETTINGS = [  # (row label, model style, rows)
    ("Gemma, dev", GEMMA, split(gemma, "dev")),
    ("Gemma, test", GEMMA, split(gemma, "test")),
    ("Gemma + thinking, test", GEMMA, load(R / "gemma-4-E4B-q4.think.test.jsonl")),
    ("Qwen, dev", QWEN, split(qwen, "dev")),
    ("Qwen, test", QWEN, split(qwen, "test")),
]
SETTINGS = [(lab, sty, ev.by_condition(rows)) for lab, sty, rows in SETTINGS]


def acc(by, c):
    rs = list(by[c].values())
    return 100 * sum(r["correct"] for r in rs) / len(rs)


def paired(by, a, b):
    """(mean difference, low, high, n) in points, a minus b on shared questions."""
    ids = sorted(set(by[a]) & set(by[b]))
    diffs = [{"group": by[a][i]["group"], "d": by[a][i]["correct"] - by[b][i]["correct"]} for i in ids]
    lo, hi = ev.ci(ev.grouped(diffs, lambda r: r["d"]))
    return 100 * sum(r["d"] for r in diffs) / len(diffs), 100 * lo, 100 * hi, len(ids)


def frame(ax, ys, labels):
    ax.set_yticks(ys, labels)
    ax.set_ylim(min(ys) - 0.7, max(ys) + 0.7)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def model_legend(ax, y=1.0):
    handles = [plt.Line2D([], [], color=s["color"], marker=s["marker"], linestyle="", markersize=5)
               for s in (GEMMA, QWEN)]
    ax.legend(handles, [GEMMA["name"], QWEN["name"]], loc="lower center", bbox_to_anchor=(0.3, y), ncol=2,
              fontsize=7, frameon=False, handletextpad=0.3, columnspacing=1.2)


def save(fig, name):
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", facecolor=SURFACE, dpi=300)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ---------- finding 1: listing then answering is the worst method everywhere ----------

def finding1():
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ys = list(range(len(SETTINGS)))[::-1]
    for y, (lab, sty, by) in zip(ys, SETTINGS):
        lst, cot = acc(by, "extract_llm"), acc(by, "cot")
        ax.plot([lst, cot], [y, y], color=GRID, linewidth=2.5, solid_capstyle="round", zorder=1)
        ax.plot(cot, y, "o", markerfacecolor=SURFACE, markeredgecolor=GREY, markersize=6, markeredgewidth=1.4,
                zorder=3)
        ax.plot(lst, y, sty["marker"], color=sty["color"], markersize=6, markeredgecolor=SURFACE,
                markeredgewidth=1, zorder=3)
        ax.text(cot + 3, y, f"{lst - cot:+.1f}", ha="left", va="center", fontsize=7, color=INK)
        print(f"  {lab:24s} listing {lst:5.1f}  cot {cot:5.1f}  gap {lst - cot:+.1f}")
    ax.axvline(25, color=INK2, linestyle=(0, (3, 2)), linewidth=0.7, zorder=0)
    ax.text(25, max(ys) + 0.55, "chance", ha="center", va="bottom", fontsize=7, color=INK2)
    frame(ax, ys, [s[0] for s in SETTINGS])
    ax.set_xlim(0, 88)
    ax.set_xticks([0, 25, 50, 75])
    ax.set_xlabel("Accuracy (%)")
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="", markersize=5)
               for c, m in ((MAROON, "o"), (GOLD, "s"))]
    handles.append(plt.Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=SURFACE,
                              markeredgecolor=GREY, markeredgewidth=1.4))
    ax.legend(handles, ["List, then answer (Gemma)", "List, then answer (Qwen)", "Step-by-step"],
              loc="lower center", bbox_to_anchor=(0.35, 1.04), ncol=2, fontsize=6.5, frameon=False,
              handletextpad=0.3, columnspacing=1.0)
    save(fig, "finding1_listing_vs_cot")


# ---------- paired-difference forest plot (findings 2 and 4) ----------

def forest(a, b, name, xlabel, xlim, ticks):
    rows = [(lab, sty, paired(by, a, b)) for lab, sty, by in SETTINGS if a in by and b in by]
    fig, ax = plt.subplots(figsize=(3.3, 0.34 * len(rows) + 0.8))
    ys = list(range(len(rows)))[::-1]
    for y, (lab, sty, (d, lo, hi, n)) in zip(ys, rows):
        ax.plot([lo, hi], [y, y], color=sty["color"], linewidth=1.6, solid_capstyle="butt", zorder=2)
        for x in (lo, hi):  # end caps
            ax.plot([x, x], [y - 0.18, y + 0.18], color=sty["color"], linewidth=1.6, zorder=2)
        ax.plot(d, y, sty["marker"], color=sty["color"], markersize=6, markeredgecolor=SURFACE,
                markeredgewidth=1, zorder=3)
        ax.text(hi + 1, y, f"{d:+.1f}", va="center", ha="left", fontsize=7, color=INK)
        print(f"  {lab:24s} {d:+5.1f} [{lo:+.1f}, {hi:+.1f}]  n={n}")
    ax.axvline(0, color=INK2, linewidth=0.8, zorder=1)
    frame(ax, ys, [r[0] for r in rows])
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_xlabel(xlabel)
    model_legend(ax, 1.0)
    save(fig, name)


if __name__ == "__main__":
    print("finding 1: listing vs step-by-step")
    finding1()
    print("finding 2: hybrid minus step-by-step")
    forest("hybrid", "cot", "finding2_hybrid_vs_cot",
           "Hybrid minus step-by-step (points)", (-15, 38), [-10, 0, 10, 20, 30])
    print("finding 4: re-read gain over hybrid")
    forest("hybrid_reread", "hybrid", "finding4_reread",
           "Re-read gain over hybrid (points)", (-12, 17), [-10, -5, 0, 5, 10])
