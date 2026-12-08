"""Redraws the report figures that depend on the stored results.  python docs/make_report_figures.py

  2_accuracy_by_condition.png    thinking off, dev split: accuracy with 95% interval per condition
  4_reading_errors_by_style.png  thinking off, dev split: true relationships missed, active vs passive sentences
  6_thinking_off_vs_on.png       dev split: every condition with thinking off and on

Numbers come from results/gemma-4-E4B-q4.jsonl (thinking off) and results/gemma-4-E4B-q4.think.jsonl
(thinking on), scored by the current parsers: run `python -m relmap.evaluate rescore <file>` first if a
parser changed. Intervals are the report's bootstrap over paraphrase groups (relmap.evaluate.ci).
Figures 1, 3 and 5 do not use parsed lists and are not redrawn here.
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

OUT = ROOT / "docs" / "figures"
OFF = ROOT / "results" / "gemma-4-E4B-q4.jsonl"
ON = ROOT / "results" / "gemma-4-E4B-q4.think.jsonl"

MAROON, MAROON_LIGHT = "#501214", "#d9b8b9"   # Texas State University maroon, light tint
GREY, GREY_LIGHT = "#c6c5ba", "#e9e9e5"
INK, INK2, INK3, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"
FONT = "Segoe UI" if any(f.name == "Segoe UI" for f in matplotlib.font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 10, "text.color": INK, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2})

CONDITIONS = [  # (condition, label in the report)
    ("direct", "Direct answer"),
    ("cot", "Step-by-step reasoning"),
    ("cot_brief", "Brief reasoning"),
    ("restate", "Restate the stories"),
    ("extract_llm", "List relationships"),
    ("extract_compare", "List, then compare"),
    ("extract_code", "Model lists, code matches"),
    ("hybrid", "Hybrid: code, else reasoning"),
    ("map_llm", "Pair characters first"),
    ("gold_llm", "True relationships, direct"),
    ("gold_cot", "True relationships, reasoning"),
]


def dev(path):
    rows = [r for r in load(path) if r["split"] == "dev"]
    return rows, ev.by_condition(rows)


def accuracy(by, cond):
    """(accuracy %, low %, high %, n) on the dev split."""
    rs = list(by[cond].values())
    lo, hi = ev.ci(ev.grouped(rs, lambda r: r["correct"]))
    return 100 * sum(r["correct"] for r in rs) / len(rs), 100 * lo, 100 * hi, len(rs)


def header(fig, title, subtitle, top=0.95, sub_gap=0.055, size=12):
    fig.text(0.03, top, title, fontsize=size, fontweight="bold", color=INK, va="top")
    fig.text(0.03, top - sub_gap, subtitle, fontsize=10, color=INK2, va="top", linespacing=1.5)


def row_labels(fig, ax, ys, labels, bold):
    """Left-aligned row names at the figure's left margin, one per data row."""
    ax.set_yticks([])
    tr = matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData)
    for y, lab, b in zip(ys, labels, bold):
        ax.text(0.03, y, lab, transform=tr, ha="left", va="center", fontsize=10.5,
                color=INK if b else INK2, fontweight="bold" if b else "normal")


def clean(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path.relative_to(ROOT))


# ---------- 2: accuracy by condition ----------

def fig_accuracy(by):
    stats = {c: accuracy(by, c) for c, _ in CONDITIONS}
    n = stats["direct"][3]
    lst = stats["extract_llm"][0]
    below_all = all(lst < stats[c][0] for c, _ in CONDITIONS if c != "extract_llm")
    title = f"Listing relationships scores {lst:.1f}%, below chance" + (" and every other condition" if below_all else "")

    fig = plt.figure(figsize=(6.62, 4.0))
    header(fig, title, f"Accuracy with 95% interval. Gemma 4 E4B, development set, all {n} questions.")
    ax = fig.add_axes([0.335, 0.08, 0.6, 0.72])
    ys = list(range(len(CONDITIONS)))[::-1]
    for y, (c, _) in zip(ys, CONDITIONS):
        acc, lo, hi, _ = stats[c]
        hot = c == "extract_llm"
        col = MAROON if hot else GREY
        ax.plot([lo, hi], [y, y], color=col, linewidth=2, solid_capstyle="butt", zorder=2)
        ax.plot(acc, y, "o", color=col, markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
        ax.text(hi + 2, y, f"{acc:.1f}%", va="center", fontsize=10, color=INK,
                fontweight="bold" if hot else "normal")
    ax.axvline(25, color=INK3, linestyle=(0, (3, 2)), linewidth=1, zorder=1)
    ax.text(25, len(CONDITIONS) - 0.35, "chance 25%", ha="center", va="bottom", fontsize=9.5, color=INK2)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, len(CONDITIONS) - 0.4)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    row_labels(fig, ax, ys, [lab for _, lab in CONDITIONS], [c == "extract_llm" for c, _ in CONDITIONS])
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    clean(ax)
    save(fig, "2_accuracy_by_condition.png")


# ---------- 4: reading errors by sentence style ----------

def fig_reading(by):
    f = {}
    for r in by["extract_llm"].values():
        for k, v in (r.get("extraction") or {}).get("forms", {}).items():
            f[k] = f.get(k, 0) + v
    share = {k: (100 * f[k + "_missed"] / f[k + "_n"], 100 * f[k + "_reversed"] / f[k + "_n"])
             for k in ("active", "passive")}
    pm, pr = share["passive"]
    how = "mostly by reversing direction" if pr > pm / 2 else "often by reversing direction"
    fig = plt.figure(figsize=(6.62, 1.9))
    header(fig, f"Passive-style sentences are missed {pm:.1f}% of the time, {how}",
           "Share of true relationships the model failed to list correctly. Dark part: direction reversed.\n"
           "Light part: wrong type or left out.", top=0.92, sub_gap=0.115, size=11.3)
    ax = fig.add_axes([0.31, 0.17, 0.5, 0.42])
    rows = [("active", "Active sentences", GREY, GREY_LIGHT), ("passive", "Passive-style sentences", MAROON, MAROON_LIGHT)]
    for y, (k, lab, dark, light) in zip((1, 0), rows):
        missed, rev = share[k]
        ax.barh(y, missed, height=0.55, color=light, zorder=2)
        ax.barh(y, rev, height=0.55, color=dark, zorder=3)
        if rev:  # surface gap between the two parts
            ax.plot([rev, rev], [y - 0.275, y + 0.275], color=SURFACE, linewidth=1.2, zorder=4)
        ax.text(missed + 1, y, f"{missed:.1f}% missed, {rev:.1f}% reversed", va="center", fontsize=10,
                color=INK, fontweight="bold" if k == "passive" else "normal")
    ax.axvline(0, color=GREY, linewidth=1.5, zorder=5)
    xmax = 10 * (int(max(pm, share["active"][0]) // 10) + 2)
    ax.set_xlim(0, max(xmax, 50))
    ticks = list(range(0, max(xmax, 50) + 1, 10))
    ax.set_xticks(ticks, [f"{t}%" for t in ticks])
    row_labels(fig, ax, [1, 0], ["Active sentences", "Passive-style sentences"], [False, True])
    ax.set_ylim(-0.5, 1.5)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    clean(ax)
    save(fig, "4_reading_errors_by_style.png")


# ---------- 6: thinking off vs on ----------

def fig_thinking(by_off, by_on, rows_on):
    cut = {}
    for c in ("direct", "gold_llm"):
        rs = [r for r in rows_on if r["condition"] == c]
        cut[c] = 100 * sum(r["cut_off"] for r in rs) / len(rs)
    starred = {c for c, v in cut.items() if v > 0}
    stats = [(c, lab, accuracy(by_off, c), accuracy(by_on, c)) for c, lab in CONDITIONS]
    changes = [on[0] - off[0] for _, _, off, on in stats]
    verb = "lifts every condition" if min(changes) > 0 else "changes every condition"
    n = stats[0][2][3]

    fig = plt.figure(figsize=(10, 7.2))
    fig.text(0.04, 0.955, f"Thinking on {verb}, by {round(min(changes))} to {round(max(changes))} points",
             fontsize=20, fontweight="bold", va="top")
    fig.text(0.04, 0.905, f"Accuracy with 95% interval. Gemma 4 E4B, 4-bit, development set, {n} questions. "
             "Chance = 25%.", fontsize=12, color=INK2, va="top")
    x_lab, x_off, x_on, x_chg, right = 0.04, 0.5, 0.7, 0.92, 0.96
    y0, step = 0.845, 0.0617
    fig.text(x_lab, y0, "Condition", fontsize=12.5, color=INK3, va="center")
    fig.text(x_off, y0, "Thinking off", fontsize=12.5, color=INK3, va="center", ha="right")
    fig.text(x_on, y0, "Thinking on", fontsize=12.5, color=MAROON, fontweight="bold", va="center", ha="right")
    fig.text(x_chg, y0, "Change", fontsize=12.5, color=INK3, va="center", ha="right")
    line = lambda y, c, w: fig.add_artist(plt.Line2D([x_lab, right], [y, y], color=c, linewidth=w,
                                                      transform=fig.transFigure))
    line(y0 - 0.028, INK2, 1.2)
    for i, (c, lab, off, on) in enumerate(stats):
        y = y0 - 0.06 - i * step
        hot = c == "hybrid"
        fig.text(x_lab, y, lab, fontsize=13.5, va="center", fontweight="bold" if hot else "normal")
        fig.text(x_off, y + 0.008, f"{off[0]:.1f}%", fontsize=13.5, color=INK2, ha="right", va="center")
        fig.text(x_off, y - 0.017, f"{off[1]:.0f}–{off[2]:.0f}", fontsize=9.5, color=INK3, ha="right", va="center")
        fig.text(x_on, y + 0.008, f"{on[0]:.1f}%" + ("*" if c in starred else ""), fontsize=13.5,
                 fontweight="bold", ha="right", va="center")
        fig.text(x_on, y - 0.017, f"{on[1]:.0f}–{on[2]:.0f}", fontsize=9.5, color=INK3, ha="right", va="center")
        fig.text(x_chg, y, f"{on[0] - off[0]:+.1f} pts", fontsize=13.5, ha="right", va="center")
        if i < len(stats) - 1:
            line(y - step / 2, GRID, 0.8)
    names = {"direct": "direct", "gold_llm": "true relationships"}
    note = ", ".join(f"{names[c]} {cut[c]:.0f}%" for c in ("direct", "gold_llm") if c in starred)
    fig.text(x_lab, 0.062, f"* Underestimate: replies that ran out of tokens while thinking scored wrong ({note}).",
             fontsize=10.5, color=INK2, va="center")
    fig.text(x_lab, 0.032, "Thinking on allowed up to 8000 output tokens (4096 for answer-only prompts); "
             "thinking off allowed 3000 (16).", fontsize=10.5, color=INK2, va="center")
    save(fig, "6_thinking_off_vs_on.png")


if __name__ == "__main__":
    rows_off, by_off = dev(OFF)
    rows_on, by_on = dev(ON)
    fig_accuracy(by_off)
    fig_reading(by_off)
    fig_thinking(by_off, by_on, rows_on)
