"""Seeded follow-up experiments: run each over several sampling seeds, then summarise and plot.

    python -m relmap.experiments check --model gemma-4-E4B-q4 --thinking off|on   # writes nothing
    python -m relmap.experiments run neutral  --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
    python -m relmap.experiments run family   --model qwen3-4b-instruct-2507 --base-url http://127.0.0.1:8081/v1
    python -m relmap.experiments run thinking --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
    python -m relmap.experiments plot neutral|thinking --model gemma-4-E4B-q4
    python -m relmap.experiments plot family --models gemma-4-E4B-q4,qwen3-4b-instruct-2507
    python -m relmap.experiments annotators --human Collin=sheet.xlsx [--ai Claude=sheet.csv ...]

Experiments (dev split by default; every one runs its own baselines under the same seeds):
  neutral   cot, cot_neutral, extract, extract_neutral, then lists_named, lists_neutral
            Does accuracy rise, and does the look-alike lose its pull, when no name is shared?
  family    direct, cot, extract, gold, gold_cot, then reread (gives hybrid and hybrid_reread)
            Run once per model; `plot family --models a,b` compares them.
  thinking  direct, cot, extract, gold, map with thinking off and with thinking on.
            Thinking on uses --think-cap tokens (default 12000); the analysis also scores every
            reply as if capped at 6000 tokens, the budget of the 21-question pilot.
  annotators  human review sheets against the four AI annotators and the key. No model calls;
            the seeds are bootstrap seeds for the confidence intervals.

Seeds: each seed is sent as the request's sampling seed at --temperature (default 0.7), so the
seeds measure run-to-run variation; at temperature 0 they would all give the same replies.
neutral also uses the seed to number the X-names. One results file per (model, thinking, seed):
results/seeds/<model>/think_<off|on>/seed<k>.jsonl. Runs resume: rerun the same command.
neutral, family and thinking (off arm) share a file per seed, so shared conditions run once.

Outputs: results/seeds/summary_<experiment>[_<model>].txt and docs/figures/seeds/<experiment>_*.png.
Across seeds: mean, standard deviation and a 95% t-interval (n = number of seeds) of the per-seed
accuracy or of the per-seed paired difference (same questions, same seed).
"""
import argparse
import csv
import json
import random
import re
from argparse import Namespace
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from . import evaluate as ev
from .verify import load

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "seeds"
FIGS = ROOT / "docs" / "figures" / "seeds"
PILOT_CAP = 6000

EXPERIMENTS = {
    "neutral": {"arms": ["off"],
                "phases": [["cot", "cot_neutral", "extract", "extract_neutral"], ["lists_named", "lists_neutral"]]},
    "family": {"arms": ["off"], "phases": [["direct", "cot", "extract", "gold", "gold_cot"], ["reread"]]},
    "thinking": {"arms": ["off", "on"], "phases": [["direct", "cot", "extract", "gold", "map"]]},
}

# 97.5th percentile of Student's t, by degrees of freedom
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def tcrit(df):
    return T975[max(k for k in T975 if k <= df)] if df >= 1 else float("nan")


def summ(xs):
    """(mean, sd, 95% half-width, n) of per-seed values."""
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, None, 0
    if len(xs) == 1:
        return xs[0], 0.0, None, 1
    sd = stdev(xs)
    return mean(xs), sd, tcrit(len(xs) - 1) * sd / sqrt(len(xs)), len(xs)


def fmt(xs, pct=True, signed=False):
    m, sd, hw, n = summ(xs)
    if m is None:
        return "-"
    k = 100 if pct else 1
    s = f"{m * k:+.1f}" if signed else f"{m * k:.1f}"
    s += f" ± {sd * k:.1f} sd"
    if hw is not None:
        s += f"  [{(m - hw) * k:+.1f}, {(m + hw) * k:+.1f}]" if signed else f"  [{(m - hw) * k:.1f}, {(m + hw) * k:.1f}]"
    return s + f"  (n={n})"


def safe(name):
    return re.sub(r"[^\w.-]", "_", name)


def seed_path(model, arm, seed):
    return RESULTS / safe(model) / f"think_{arm}" / f"seed{seed}.jsonl"


ONLY_SEEDS = None   # set from --seeds: summarise and plot only these seeds (e.g. leave out one still running)


def seed_files(model, arm):
    d = RESULTS / safe(model) / f"think_{arm}"
    files = sorted(d.glob("seed*.jsonl"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    out = [(int(re.sub(r"\D", "", p.stem)), p) for p in files]
    return [(s, p) for s, p in out if ONLY_SEEDS is None or s in ONLY_SEEDS]


# ---------- run ----------

def arm_body(args, thinking_on):
    """Request extras for one arm. enable_thinking switches Gemma 4 / Qwen3 templates per request (ignored by
    templates without the switch). cache_prompt=false: llama.cpp's prompt cache changes the numerics slightly,
    so the same seed would not always reproduce the same reply."""
    if args.plain_api:
        return {}
    return {"chat_template_kwargs": {"enable_thinking": thinking_on}, "cache_prompt": False}


def run(args):
    exp = EXPERIMENTS[args.experiment]
    seeds = [int(s) for s in args.seeds.split(",")]
    user_body = json.loads(args.extra_body) if args.extra_body else {}
    for seed in seeds:
        for arm in exp["arms"]:
            body = arm_body(args, arm == "on")
            body.update(user_body)
            cap_a, cap_r = (args.answer_cap, ev.REASONING_CAP) if arm == "off" else (args.think_cap, args.think_cap)
            out = seed_path(args.model, arm, seed)
            for phase in exp["phases"]:
                print(f"\n=== {args.experiment}: {args.model}, thinking {arm}, seed {seed}, {','.join(phase)} -> {out}")
                ev.run(Namespace(model=args.model, base_url=args.base_url, data=args.data, split=args.split,
                                 answer_cap=cap_a, reasoning_cap=cap_r, temperature=args.temperature,
                                 token_param=args.token_param, extra_body=body, seed=seed,
                                 conditions=",".join(phase), limit=args.limit, out=str(out),
                                 workers=args.workers, quiet=True))
    global ONLY_SEEDS
    ONLY_SEEDS = set(seeds)   # the closing figures show the seeds this run covered
    if args.experiment == "family":
        plot_family([args.model] + [m for m in (args.compare_with or "").split(",") if m])
    else:
        PLOTS[args.experiment](args.model)


def check(args):
    """relmap.evaluate check with the same request settings as one arm of the seeded runs."""
    body = arm_body(args, args.thinking == "on")
    on = args.thinking == "on"
    ev.check(Namespace(model=args.model, base_url=args.base_url, data=args.data, n=args.n,
                       answer_cap=args.think_cap if on else args.answer_cap,
                       reasoning_cap=args.think_cap if on else ev.REASONING_CAP,
                       temperature=args.temperature, token_param=args.token_param, extra_body=body, seed=0))
    print(f"\nexpected: the 'thinking' column is {'non-zero' if on else '0'} with thinking {args.thinking}")


# ---------- per-seed metrics ----------

def acc(by, c, ids=None):
    rows = by.get(c, {})
    ids = sorted(rows) if ids is None else [i for i in ids if i in rows]
    return sum(rows[i]["correct"] for i in ids) / len(ids) if ids else None


def diff(by, a, b):
    ids = sorted(set(by.get(a, {})) & set(by.get(b, {})))
    return sum(by[a][i]["correct"] - by[b][i]["correct"] for i in ids) / len(ids) if ids else None


def lookalike_share(by, c):
    wrong = [r for r in by.get(c, {}).values() if not r["correct"] and r["pred"]]
    return sum(r["picked_role"] == "lexical" for r in wrong) / len(wrong) if wrong else None


def reading_f1(by, c):
    ex = [r["extraction"] for r in by.get(c, {}).values() if r.get("extraction")]
    tp, npred, ngold = (sum(e[k] for e in ex) for k in ("tp", "n_pred", "n_gold"))
    return 2 * tp / (npred + ngold) if npred + ngold else None


def capped(rows, cap):
    """Rows re-scored as if every reply longer than `cap` output tokens had been cut off there."""
    out = []
    for r in rows:
        if (r.get("output_tokens") or 0) > cap:
            r = {**r, "pred": None, "correct": False, "cut_off": True, "picked_role": None, "picked_edit": None}
        out.append(r)
    return out


def per_seed(model, arm, fn):
    """{seed: fn(by_condition rows, raw rows)} for every seed file of this model and arm."""
    out = {}
    for seed, path in seed_files(model, arm):
        rows = load(path)
        out[seed] = fn(ev.by_condition(rows), rows)
    return out


def collect(table, key):
    return [v[key] for v in table.values() if v.get(key) is not None]


# ---------- plotting helpers ----------

MAROON, GOLD, GOLD_LIGHT = "#501214", "#8d734a", "#d9c9a0"   # Texas State maroon and gold, plus a light gold for a third series
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d4", "#ffffff"
ERRBAR = "#000000"                                       # error bars: black, with end caps
SERIES = [MAROON, GOLD, GOLD_LIGHT]


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
                         "axes.titlesize": 9, "axes.titleweight": "bold"})
    return plt


def style(ax, grid_axis="x"):
    getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    path = FIGS / f"{name}.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print("wrote", path.relative_to(ROOT))


def errbar(ax, lo, hi, y, cap):
    """Horizontal error bar from lo to hi at height y, with a vertical end cap of half-height cap at each end."""
    ax.plot([lo, hi], [y, y], color=ERRBAR, linewidth=0.9, solid_capstyle="butt", zorder=2.5)
    for x in (lo, hi):
        ax.plot([x, x], [y - cap, y + cap], color=ERRBAR, linewidth=0.9, zorder=2.5)


def grouped_hbars(ax, labels, series, values, xlabel, chance=None, pct=True, xmax=109, extra=None):
    """Horizontal grouped bars: per label, one bar per series at the mean over seeds, a 95% t-interval,
    and one dot per seed. values[label][series] = list of per-seed values (fractions)."""
    k = 100 if pct else 1
    n = len(series)
    h = 0.8 / n
    ys = list(range(len(labels)))[::-1]
    for y, lab in zip(ys, labels):
        for j, s in enumerate(series):
            vals = [v for v in values.get(lab, {}).get(s, []) if v is not None]
            yy = y + (n - 1) / 2 * h - j * h
            if not vals:
                continue
            m, sd, hw, cnt = summ(vals)
            ax.barh(yy, max(m * k, 0.3), height=h * 0.86, color=SERIES[j], edgecolor=SURFACE, linewidth=1)
            if hw:  # a proportion's interval is clipped to [0, 100]
                errbar(ax, max(m - hw, 0) * k, min(m + hw, 1) * k, yy, h * 0.22)
            rng = random.Random(f"{lab}{s}")
            ax.scatter([v * k for v in vals], [yy + rng.uniform(-h * 0.22, h * 0.22) for _ in vals],
                       s=9, color=SURFACE, edgecolor=INK, linewidth=0.6, zorder=3)
            mark = extra.get(lab, {}).get(s) if extra else None   # keep the label clear of the pilot marker
            right = max(min(max(m + (hw or 0), max(vals)), 1) * k, (mark * k + 1.5) if mark is not None else 0)
            ax.text(right + 1.2, yy, f"{m * k:.1f}", va="center", fontsize=6.5, color=INK2)
            if extra and extra.get(lab, {}).get(s) is not None:
                ax.scatter([extra[lab][s] * k], [yy], marker="D", s=26, facecolor="none",
                           edgecolor=SERIES[j], linewidth=1.3, zorder=4)
    if chance is not None:
        ax.axvline(chance, color=INK2, linestyle=(0, (3, 2)), linewidth=0.7, zorder=0)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, xmax)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel(xlabel)
    style(ax)


def diff_dots(ax, labels, series, values, xlabel):
    """Paired differences: one row per label (and per series), seed dots, mean with 95% t-interval."""
    n = len(series)
    h = 0.7 / max(n, 1)
    ys = list(range(len(labels)))[::-1]
    lo_all, hi_all = [0.0], [0.0]
    for y, lab in zip(ys, labels):
        for j, s in enumerate(series):
            vals = [v * 100 for v in values.get(lab, {}).get(s, []) if v is not None]
            if not vals:
                continue
            yy = y + (n - 1) / 2 * h - j * h
            m, sd, hw, cnt = summ(vals)
            if hw:
                ax.plot([m - hw, m + hw], [yy, yy], color=SERIES[j], linewidth=2.2, solid_capstyle="round")
                lo_all.append(m - hw)
                hi_all.append(m + hw)
            ax.scatter(vals, [yy] * len(vals), s=12, color=SURFACE, edgecolor=SERIES[j], linewidth=0.9, zorder=3)
            ax.scatter([m], [yy], s=34, color=SERIES[j], edgecolor=SURFACE, linewidth=1, zorder=4)
            right = max([m + (hw or 0)] + vals)
            ax.text(right, yy, "  " + f"{m + 0.0:+.1f}".replace("-0.0", "+0.0"), ha="left", va="center",
                    fontsize=6.5, color=INK2)
            hi_all.append(right + 0.12 * (max(hi_all) - min(lo_all) or 10))
            lo_all += vals
            hi_all += vals
    ax.axvline(0, color=INK2, linewidth=0.8, zorder=0)
    pad = 0.08 * (max(hi_all) - min(lo_all) or 10)
    ax.set_xlim(min(lo_all) - pad, max(hi_all) + pad)
    ax.set_yticks(ys, labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel(xlabel)
    style(ax)


def legend(fig, ax, names, colors, ncol=None, extra=None):
    import matplotlib.pyplot as plt
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    if extra:
        handles += [plt.Line2D([], [], marker=m, linestyle="", markerfacecolor=fc, markeredgecolor=INK,
                               markersize=ms) for m, fc, ms, _ in extra]
        names = list(names) + [lab for *_, lab in extra]
    ax.legend(handles, names, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=ncol or len(names),
              frameon=False, fontsize=7, handlelength=1.2, columnspacing=1.0)


def write_summary(name, lines):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"summary_{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("wrote", path.relative_to(ROOT))


def seed_note(table):
    return f"seeds: {', '.join(map(str, sorted(table)))}" if table else "no seed files found"


# ---------- neutral names ----------

NEUTRAL_PAIRS = [("Step-by-step reasoning (control)", "cot", "cot_neutral"),
                 ("List relations, then answer", "extract_llm", "extract_llm_neutral"),
                 ("Model matches its own lists", "lists_named", "lists_neutral"),
                 ("Code matches the lists", "extract_code", "extract_code_neutral")]


def plot_neutral(model):
    def metrics(by, rows):
        m = {}
        for _, a, b in NEUTRAL_PAIRS:
            m[a], m[b] = acc(by, a), acc(by, b)
            m[f"d:{a}"] = diff(by, b, a)
            m[f"look:{a}"], m[f"look:{b}"] = lookalike_share(by, a), lookalike_share(by, b)
        m["f1:named"], m["f1:neutral"] = reading_f1(by, "extract_llm"), reading_f1(by, "extract_llm_neutral")
        m["n"] = len(by.get("cot", {}))
        return m

    t = per_seed(model, "off", metrics)
    if not t:
        return print(f"no results for {model}; run the experiment first")
    lines = [f"Neutral-names test, {model}, thinking off, {seed_note(t)}",
             "Per-seed values; mean ± sd [95% t-interval] across seeds. Named = original names; "
             "neutral = every character renamed X1, X2, ... with no name shared between stories.", "",
             "Accuracy (%)"]
    for lab, a, b in NEUTRAL_PAIRS:
        lines.append(f"  {lab:34s} named   {fmt(collect(t, a))}")
        lines.append(f"  {'':34s} neutral {fmt(collect(t, b))}")
    lines += ["", "Paired difference, neutral - named (points; same questions and seed)"]
    for lab, a, _ in NEUTRAL_PAIRS:
        lines.append(f"  {lab:34s} {fmt(collect(t, f'd:{a}'), signed=True)}")
        lines.append(f"  {'':34s} per seed: " + ", ".join(f"{s}: {v[f'd:{a}'] * 100:+.1f}" for s, v in sorted(t.items())
                                                       if v.get(f"d:{a}") is not None))
    lines += ["", "Share of wrong answers that picked the look-alike (%)"]
    for lab, a, b in NEUTRAL_PAIRS[:3]:
        lines.append(f"  {lab:34s} named {fmt(collect(t, f'look:{a}'))}")
        lines.append(f"  {'':34s} neutral {fmt(collect(t, f'look:{b}'))}")
    lines += ["", f"Reading F1 of the extract lists: named {fmt(collect(t, 'f1:named'))}, "
                  f"neutral {fmt(collect(t, 'f1:neutral'))}",
              "", "Reading the result: the name hypothesis predicts a large rise for 'list, then answer' and",
              "'model matches its own lists', a fall in the look-alike share, and little change for the",
              "step-by-step control and for code matching (code ignores names)."]
    write_summary(f"neutral_{safe(model)}", lines)

    plt = plt_setup()
    labels = [p[0] for p in NEUTRAL_PAIRS]
    vals = {lab: {"named": collect(t, a), "neutral": collect(t, b)} for lab, a, b in NEUTRAL_PAIRS}
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    grouped_hbars(ax, labels, ["named", "neutral"], vals,
                  f"Accuracy (%), dev, n = {t[min(t)]['n']} questions; bars = mean of {len(t)} seeds, "
                  "line = 95% CI, dots = seeds", chance=25)
    legend(fig, ax, ["Original names", "Neutral names (X1, X2, ...)"], [MAROON, GOLD])
    ax.set_title(f"Neutral names: accuracy, {model}", loc="left", pad=22)
    save(fig, f"neutral_1_accuracy_{safe(model)}")

    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    labs3 = labels[:3]
    vals = {lab: {"named": collect(t, f"look:{a}"), "neutral": collect(t, f"look:{b}")} for lab, a, b in NEUTRAL_PAIRS[:3]}
    grouped_hbars(ax, labs3, ["named", "neutral"], vals,
                  "Wrong answers that picked the look-alike (%); 33% if wrong picks were spread evenly",
                  chance=100 / 3)
    legend(fig, ax, ["Original names", "Neutral names"], [MAROON, GOLD])
    ax.set_title("Neutral names: pull of the look-alike", loc="left", pad=22)
    save(fig, f"neutral_2_lookalike_{safe(model)}")

    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    diff_dots(ax, labels, ["d"], {lab: {"d": collect(t, f"d:{a}")} for lab, a, _ in NEUTRAL_PAIRS},
              "Neutral minus original names (accuracy points); dots = seeds, line = 95% CI")
    ax.set_title("Neutral names: paired effect per seed", loc="left")
    save(fig, f"neutral_3_paired_{safe(model)}")


# ---------- second model family ----------

FAMILY_CONDS = [("Direct answer", "direct"), ("Step-by-step (CoT)", "cot"), ("List, then answer", "extract_llm"),
                ("Model lists, code matches", "extract_code"), ("Hybrid", "hybrid"),
                ("Hybrid + re-read", "hybrid_reread"), ("True relations, direct", "gold_llm"),
                ("True relations, CoT", "gold_cot")]
FAMILY_DIFFS = [("Hybrid - CoT", "hybrid", "cot"), ("List then answer - CoT", "extract_llm", "cot"),
                ("Hybrid + re-read - hybrid", "hybrid_reread", "hybrid"),
                ("True relations - code on lists", "gold_llm", "extract_code")]


def plot_family(models):
    models = [m for m in dict.fromkeys(models) if m]
    if len(models) > 3:
        print("note: only the first three models are plotted (three distinguishable colours)")
        models = models[:3]

    def metrics(by, rows):
        m = {c: acc(by, c) for _, c in FAMILY_CONDS}
        m.update({f"d:{a}:{b}": diff(by, a, b) for _, a, b in FAMILY_DIFFS})
        m["look:extract_llm"] = lookalike_share(by, "extract_llm")
        m["f1"] = reading_f1(by, "extract_llm")
        m["n"] = len(by.get("cot", {}))
        return m

    tabs = {m: per_seed(m, "off", metrics) for m in models}
    lines = ["Second model family: the same methods on each model, thinking off",
             "mean ± sd [95% t-interval] across seeds; differences are paired within seed", ""]
    for m, t in tabs.items():
        lines.append(f"{m}: {seed_note(t)}")
    lines += ["", "Accuracy (%)"]
    for lab, c in FAMILY_CONDS:
        for m, t in tabs.items():
            lines.append(f"  {lab:30s} {m:28s} {fmt(collect(t, c))}")
    lines += ["", "Paired differences (points)"]
    for lab, a, b in FAMILY_DIFFS:
        for m, t in tabs.items():
            lines.append(f"  {lab:30s} {m:28s} {fmt(collect(t, f'd:{a}:{b}'), signed=True)}")
    lines += ["", "Other"]
    for m, t in tabs.items():
        lines.append(f"  {m}: reading F1 {fmt(collect(t, 'f1'))}; wrong extract_llm answers that are the "
                     f"look-alike {fmt(collect(t, 'look:extract_llm'))}")
    write_summary("family", lines)

    tabs = {m: t for m, t in tabs.items() if t}
    if not tabs:
        return
    plt = plt_setup()
    labels = [lab for lab, _ in FAMILY_CONDS]
    vals = {lab: {m: collect(t, c) for m, t in tabs.items()} for lab, c in FAMILY_CONDS}
    fig, ax = plt.subplots(figsize=(6.2, 0.42 * len(labels) * max(1, len(tabs) * 0.7) + 1.0))
    grouped_hbars(ax, labels, list(tabs), vals,
                  "Accuracy (%), dev; bars = mean over seeds, line = 95% CI, dots = seeds; dashed = chance",
                  chance=25)
    legend(fig, ax, list(tabs), SERIES[:len(tabs)])
    ax.set_title("Second model family: accuracy by method", loc="left", pad=22)
    save(fig, "family_1_accuracy")

    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    diff_dots(ax, [lab for lab, *_ in FAMILY_DIFFS], list(tabs),
              {lab: {m: collect(t, f"d:{a}:{b}") for m, t in tabs.items()} for lab, a, b in FAMILY_DIFFS},
              "Paired difference (accuracy points); dots = seeds, line = 95% CI")
    legend(fig, ax, list(tabs), SERIES[:len(tabs)])
    ax.set_title("Second model family: do the main contrasts hold?", loc="left", pad=22)
    save(fig, "family_2_contrasts")


# ---------- thinking on vs off ----------

THINK_CONDS = [("Direct answer", "direct"), ("Step-by-step (CoT)", "cot"), ("List, then answer", "extract_llm"),
               ("Model lists, code matches", "extract_code"), ("Hybrid", "hybrid"), ("Pairing, model answers", "map_llm"),
               ("Pairing, code checks", "map_code"), ("True relations, direct", "gold_llm")]
SIZE_CONDS = [("Direct answer", "direct"), ("Step-by-step (CoT)", "cot"), ("Hybrid", "hybrid"),
              ("True relations, direct", "gold_llm")]
PILOT_ON = ROOT / "results" / "gemma-4-E4B-q4-thinking.jsonl"
PILOT_OFF = ROOT / "results" / "gemma-4-E4B-q4.jsonl"


def plot_thinking(model):
    pilot_ids = sorted({r["id"] for r in load(PILOT_ON)}) if PILOT_ON.exists() else []

    def metrics(by, rows):
        m = {c: acc(by, c) for _, c in THINK_CONDS}
        m.update({f"pilot:{c}": acc(by, c, pilot_ids) for _, c in THINK_CONDS})
        capped_by = ev.by_condition(capped(rows, PILOT_CAP))
        m.update({f"cap:{c}": acc(capped_by, c) for _, c in THINK_CONDS})
        for _, c in THINK_CONDS:
            rs = list(by.get(c, {}).values())
            if rs and c not in ("extract_code", "map_code", "hybrid"):
                m[f"over6k:{c}"] = sum((r.get("output_tokens") or 0) > PILOT_CAP for r in rs) / len(rs)
                m[f"cut:{c}"] = sum(r["cut_off"] for r in rs) / len(rs)
                m[f"tok:{c}"] = mean((r.get("output_tokens") or 0) for r in rs)
        for _, c in SIZE_CONDS:
            for e in (2, 3, 4, 5):
                ids = [i for i, r in by.get(c, {}).items() if r["n_edges"] == e]
                m[f"size{e}:{c}"] = acc(by, c, ids)
        m["n"] = len(by.get("cot", {}))
        return m

    off, on = per_seed(model, "off", metrics), per_seed(model, "on", metrics)
    pilot = {}
    if PILOT_ON.exists() and PILOT_OFF.exists():
        pon = ev.by_condition(load(PILOT_ON))
        poff = ev.by_condition([r for r in load(PILOT_OFF) if r["id"] in set(pilot_ids)])
        pilot = {c: (acc(poff, c, pilot_ids), acc(pon, c, pilot_ids)) for _, c in THINK_CONDS}

    lines = [f"Thinking off vs on, {model}; off {seed_note(off)}; on {seed_note(on)}",
             f"Thinking on: up to the run's token cap; 'at {PILOT_CAP}' re-scores replies longer than {PILOT_CAP} "
             "output tokens as cut off (the pilot's budget).",
             "mean ± sd [95% t-interval] across seeds", "",
             "Accuracy (%), all dev questions"]
    for lab, c in THINK_CONDS:
        lines.append(f"  {lab:28s} off        {fmt(collect(off, c))}")
        lines.append(f"  {'':28s} on         {fmt(collect(on, c))}")
        lines.append(f"  {'':28s} on, at {PILOT_CAP} {fmt(collect(on, f'cap:{c}'))}")
    lines += ["", f"Paired difference on - off (points), per seed then across seeds"]
    common = sorted(set(off) & set(on))
    for lab, c in THINK_CONDS:
        ds = [on[s][c] - off[s][c] for s in common if on[s].get(c) is not None and off[s].get(c) is not None]
        lines.append(f"  {lab:28s} {fmt(ds, signed=True)}")
    if pilot_ids:
        lines += ["", f"The pilot's {len(pilot_ids)} questions (T = 0, {PILOT_CAP}-token cap, one run) against "
                      "this run on the same questions and on all questions"]
        for lab, c in THINK_CONDS:
            po, pn = pilot.get(c, (None, None))
            lines.append(f"  {lab:28s} pilot off {po * 100 if po is not None else float('nan'):5.1f}  "
                         f"pilot on {pn * 100 if pn is not None else float('nan'):5.1f}  |  "
                         f"seeded on, pilot questions {fmt(collect(on, f'pilot:{c}'))}")
        sizes = Counter(r["n_edges"] for r in load(PILOT_ON) if r["raw_condition"] == "direct")
        lines.append(f"  pilot questions by number of relationships: {dict(sorted(sizes.items()))}")
    lines += ["", "Thinking on: replies over the token budgets and mean output tokens (incl. thinking)"]
    for lab, c in THINK_CONDS:
        if collect(on, f"tok:{c}"):
            lines.append(f"  {lab:28s} over {PILOT_CAP}: {fmt(collect(on, f'over6k:{c}'))};  cut off at the run's cap: "
                         f"{fmt(collect(on, f'cut:{c}'))};  tokens {fmt(collect(on, f'tok:{c}'), pct=False)}")
    write_summary(f"thinking_{safe(model)}", lines)
    if not off and not on:
        return

    plt = plt_setup()
    labels = [lab for lab, _ in THINK_CONDS]
    vals = {lab: {"off": collect(off, c), "on": collect(on, c)} for lab, c in THINK_CONDS}
    extra = {lab: {"off": pilot.get(c, (None, None))[0], "on": pilot.get(c, (None, None))[1]} for lab, c in THINK_CONDS}
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    grouped_hbars(ax, labels, ["off", "on"], vals,
                  "Accuracy (%), all dev questions; bars = mean of seeds, line = 95% CI, dots = seeds",
                  chance=25, extra=extra if pilot else None)
    legend(fig, ax, ["Thinking off", "Thinking on"], [MAROON, GOLD],
           extra=[("D", "none", 5, f"21-question pilot")] if pilot else None)
    ax.set_title(f"Thinking off vs on, {model}", loc="left", pad=22)
    save(fig, f"thinking_1_accuracy_{safe(model)}")

    if on:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1.5, 1]}, sharey=True)
        cap_run = None
        for _, p in seed_files(model, "on"):
            cap_run = (load(p)[0].get("settings") or {}).get("cap")
            break
        vals = {lab: {"6k": collect(on, f"cap:{c}"), "full": collect(on, c)} for lab, c in THINK_CONDS}
        grouped_hbars(a1, labels, ["6k", "full"], vals, "Accuracy with thinking on (%)", chance=25)
        legend(fig, a1, [f"Budget {PILOT_CAP} (pilot)", f"Budget {cap_run or 'run cap'}"], [MAROON, GOLD])
        lab2 = [lab for lab, c in THINK_CONDS if collect(on, f"over6k:{c}")]
        vals2 = {lab: {"over": collect(on, f"over6k:{c}")} for lab, c in THINK_CONDS if lab in lab2}
        ys = list(range(len(labels)))[::-1]
        for y, lab in zip(ys, labels):
            v = vals2.get(lab, {}).get("over")
            if v:
                m = mean(v) * 100
                if m > 0:
                    a2.barh(y, m, height=0.5, color=MAROON, edgecolor=SURFACE)
                a2.scatter([x * 100 for x in v], [y] * len(v), s=9, color=SURFACE, edgecolor=INK, linewidth=0.6, zorder=3)
                a2.text(max(max(v) * 100, m) + 0.8, y, f"{m:.1f}", va="center", fontsize=6.5, color=INK2)
        a2.set_xlabel(f"Replies longer than {PILOT_CAP} tokens (%)")
        a2.set_xlim(0, max([mean(v["over"]) * 100 for v in vals2.values()] + [5]) * 1.35)
        style(a2)
        a1.set_title("Thinking budget: does 6,000 tokens change the result?", loc="left", pad=22)
        save(fig, f"thinking_2_budget_{safe(model)}")

    fig, axes = plt.subplots(1, len(SIZE_CONDS), figsize=(7.4, 2.5), sharey=True)
    for ax, (lab, c) in zip(axes, SIZE_CONDS):
        for j, (arm, t) in enumerate((("off", off), ("on", on))):
            xs, ms, lo, hi = [], [], [], []
            for e in (2, 3, 4, 5):
                m, sd, hw, n = summ(collect(t, f"size{e}:{c}"))
                if m is None:
                    continue
                xs.append(e)
                ms.append(m * 100)
                lo.append(max(m - (hw or 0), 0) * 100)
                hi.append(min(m + (hw or 0), 1) * 100)
            if xs:
                ax.fill_between(xs, lo, hi, color=SERIES[j], alpha=0.15, linewidth=0)
                ax.plot(xs, ms, color=SERIES[j], linewidth=2, marker="o", markersize=4,
                        markeredgecolor=SURFACE, label=f"Thinking {arm}")
        ax.axhline(25, color=INK2, linestyle=(0, (3, 2)), linewidth=0.7, zorder=0)
        ax.set_title(lab, fontsize=8, loc="left")
        ax.set_xticks([2, 3, 4, 5])
        ax.set_ylim(0, 100)
        ax.set_xlabel("Relationships per story")
        style(ax, "y")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Thinking off vs on by story size (band = 95% CI over seeds)", x=0.01, ha="left",
                 fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, f"thinking_3_by_size_{safe(model)}")


PLOTS = {"neutral": plot_neutral, "thinking": plot_thinking, "family": lambda m: plot_family([m])}


# ---------- human vs AI annotators ----------

def ai_from_summary(path, key):
    """AI answers rebuilt from results/review_agreement_ai.txt: every annotator agreed with the key except on
    the items listed under 'Items where any annotator differs'. Also the naturalness distributions and the
    by-size means. Per-item naturalness is not in the summary."""
    text = Path(path).read_text(encoding="utf-8")
    names = [n.strip() for n in re.search(r"annotators \((.+?)\)", text).group(1).split(",")]
    ans = {n: {i: {"answer": key[i]["answer"], "natural": None} for i in key} for n in names}
    tail = text.split("Items where any annotator differs from the key", 1)[-1]
    for i, picks in re.findall(r"^\s+(q\d+) .*?: key [A-D]; (.+)$", tail, re.M):
        for n, letter in re.findall(r"(\w+) ([A-D]) \(", picks):
            ans[n][i]["answer"] = letter
    dist = {n: [int(x) for x in d] for n, *d in
            re.findall(r"^\s+(\w+)\s+mean [\d.]+\s+1:(\d+)\s+2:(\d+)\s+3:(\d+)\s+4:(\d+)\s+5:(\d+)", text, re.M)}
    m = re.search(r"mean naturalness by relationships per story: (.+)", text)
    by_size = {int(k): float(v) for k, v in re.findall(r"(\d): ([\d.]+) \(n=", m.group(1))} if m else {}
    return ans, dist, by_size


def cohen(x, y):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    px, py = Counter(x), Counter(y)
    pe = sum(px[c] * py[c] for c in set(x) | set(y)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot(items, stat, seed, n=2000):
    rng = random.Random(seed)
    vals = sorted(stat([rng.choice(items) for _ in items]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


def annotators(args):
    from .review_agreement import load_sheet
    key = {r["id"]: r for r in csv.DictReader(open(args.key, encoding="utf-8-sig"))}
    seeds = [int(s) for s in args.seeds.split(",")]
    humans = {n: load_sheet(p) for n, p in (s.split("=", 1) for s in args.human)}
    if args.ai:
        ai = {n: load_sheet(p) for n, p in (s.split("=", 1) for s in args.ai)}
        ai_dist, ai_size, source = None, None, "filled AI sheets"
    else:
        ai, ai_dist, ai_size = ai_from_summary(args.ai_summary, key)
        source = (f"AI answers rebuilt from {args.ai_summary} (answers exact; per-item naturalness not available, "
                  "so naturalness uses the summary's distributions). Pass --ai NAME=sheet for full per-item analysis.")
    everyone = {**humans, **ai}
    ids = [i for i in key if all(i in s for s in everyone.values())]
    size = {i: int(key[i]["n_relationships"]) for i in ids}
    role = {i: {L: key[i][f"{L}_type"] for L in "ABCD"} for i in ids}
    right = lambda s, i: s[i]["answer"] == key[i]["answer"]

    lines = [f"Human vs AI annotators on the {len(ids)}-question review sample",
             f"humans: {', '.join(humans)}; AI: {', '.join(ai)}", f"source of AI data: {source}",
             f"95% intervals: bootstrap over items, 2000 resamples, one interval per seed ({', '.join(map(str, seeds))}); "
             "the pooled interval uses all seeds' resamples together.", "", "Agreement with the key"]
    accs = {}
    for n, s in everyone.items():
        a = sum(right(s, i) for i in ids) / len(ids)
        cis = [boot(ids, lambda xs: sum(right(s, i) for i in xs) / len(xs), seed) for seed in seeds]
        pooled = (mean(c[0] for c in cis), mean(c[1] for c in cis))
        accs[n] = (a, pooled)
        kind = "human" if n in humans else "AI"
        lines.append(f"  {n:<10} {kind:5s} {a:6.1%}  pooled CI [{pooled[0]:.1%}, {pooled[1]:.1%}]  per seed: "
                     + "; ".join(f"[{lo:.0%}, {hi:.0%}]" for lo, hi in cis))
    ai_mean = lambda xs: mean(sum(right(ai[n], i) for i in xs) / len(xs) for n in ai)
    hu_mean = lambda xs: mean(sum(right(humans[n], i) for i in xs) / len(xs) for n in humans)
    d = hu_mean(ids) - ai_mean(ids)
    cis = [boot(ids, lambda xs: hu_mean(xs) - ai_mean(xs), seed) for seed in seeds]
    lines.append(f"  human mean - AI mean: {d:+.1%}; per seed: " + "; ".join(f"[{lo:+.0%}, {hi:+.0%}]" for lo, hi in cis))

    majority = {i: Counter(ai[n][i]["answer"] for n in ai).most_common(1)[0][0] for i in ids}
    lines += ["", "Answer agreement, Cohen's kappa"]
    for h in humans:
        hx = [humans[h][i]["answer"] for i in ids]
        lines.append(f"  {h} vs AI majority: agreement {sum(a == majority[i] for a, i in zip(hx, ids)) / len(ids):.1%}, "
                     f"kappa {cohen(hx, [majority[i] for i in ids]):.3f}")
        for n in ai:
            lines.append(f"  {h} vs {n}: kappa {cohen(hx, [ai[n][i]['answer'] for i in ids]):.3f}")
    names_h = list(humans)
    pairs = [(names_h[a_], names_h[b_]) for a_ in range(len(names_h)) for b_ in range(a_ + 1, len(names_h))]
    for x, y in pairs:
        lines.append(f"  {x} vs {y}: kappa {cohen([humans[x][i]['answer'] for i in ids], [humans[y][i]['answer'] for i in ids]):.3f}")
    for x, y in pairs:
        lines += human_pair(x, humans[x], y, humans[y], ids, key, seeds)

    lines += ["", "Human wrong answers by distractor type (look-alike = 'lexical')"]
    for h in humans:
        w = Counter(role[i].get(humans[h][i]["answer"], "blank") for i in ids if not right(humans[h], i))
        lines.append(f"  {h}: {dict(w)}")
    lines += ["", "Accuracy by relationships per story (%)"]
    sizes = sorted(set(size.values()))
    for grp, members in (("humans", humans), ("AI", ai)):
        cells = []
        for e in sizes:
            sub = [i for i in ids if size[i] == e]
            cells.append(f"{e}: {mean(sum(right(members[n], i) for i in sub) / len(sub) for n in members):.0%} (n={len(sub)})")
        lines.append(f"  {grp:7s} " + ", ".join(cells))

    lines += ["", "Naturalness (1-5)"]
    nat = lambda s, sub: [s[i]["natural"] for i in sub if s[i]["natural"] is not None]
    for h in humans:
        v = nat(humans[h], ids)
        lines.append(f"  {h:<10} human mean {mean(v):.2f}  " + "  ".join(f"{k}:{Counter(int(x) for x in v)[k]}" for k in range(1, 6)))
    if ai_dist:
        for n, d_ in ai_dist.items():
            lines.append(f"  {n:<10} AI    mean {sum(k * c for k, c in zip(range(1, 6), d_)) / sum(d_):.2f}  "
                         + "  ".join(f"{k}:{c}" for k, c in zip(range(1, 6), d_)))
    else:
        for n in ai:
            v = nat(ai[n], ids)
            if v:
                lines.append(f"  {n:<10} AI    mean {mean(v):.2f}  " + "  ".join(f"{k}:{Counter(int(x) for x in v)[k]}" for k in range(1, 6)))
    hum_size = {e: mean(x for h in humans for x in nat(humans[h], [i for i in ids if size[i] == e])) for e in sizes}
    if ai_size is None:
        ai_size = {e: mean(x for n in ai for x in nat(ai[n], [i for i in ids if size[i] == e]) or [float("nan")])
                   for e in sizes}
    lines.append("  mean by size, humans: " + ", ".join(f"{e}: {hum_size[e]:.2f}" for e in sizes))
    lines.append("  mean by size, AI:     " + ", ".join(f"{e}: {ai_size.get(e, float('nan')):.2f}" for e in sizes))
    per_item = None
    if args.ai and all(nat(ai[n], ids) for n in ai):
        hx = [mean(humans[h][i]["natural"] for h in humans) for i in ids]
        ax_ = [mean(ai[n][i]["natural"] for n in ai) for i in ids]
        per_item = (hx, ax_)
        r = pearson(hx, ax_)
        cis = [boot(list(range(len(ids))), lambda xs: pearson([hx[k] for k in xs], [ax_[k] for k in xs]), seed)
               for seed in seeds]
        lines.append(f"  per-item correlation, human mean vs AI mean: r = {r:.2f}; per seed CI: "
                     + "; ".join(f"[{lo:.2f}, {hi:.2f}]" for lo, hi in cis))
    write_summary("annotators", lines)

    plt = plt_setup()
    names = list(humans) + list(ai)
    fig, ax = plt.subplots(figsize=(6.0, 0.36 * len(names) + 1.1))
    ys = list(range(len(names)))[::-1]
    for y, n in zip(ys, names):
        a, (lo, hi) = accs[n]
        c = GOLD if n in humans else MAROON
        ax.barh(y, max(a * 100, 0.4), height=0.6, color=c, edgecolor=SURFACE)
        errbar(ax, lo * 100, hi * 100, y, 0.15)
        ax.text(hi * 100 + 1.2, y, f"{a * 100:.1f}", va="center", fontsize=6.5, color=INK2)
    ax.axvline(25, color=INK2, linestyle=(0, (3, 2)), linewidth=0.7, zorder=0)
    ax.set_yticks(ys, names)
    ax.set_xlim(0, 110)
    ax.set_xlabel(f"Answers matching the key (%), {len(ids)} questions; line = 95% bootstrap CI ({len(seeds)} seeds)")
    style(ax)
    legend(fig, ax, ["Human", "AI annotator"], [GOLD, MAROON])
    ax.set_title("Human vs AI annotators: agreement with the key", loc="left", pad=22)
    save(fig, "annotators_1_accuracy")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for j, (grp, members) in enumerate((("AI annotators (mean)", ai), ("Humans (mean)", humans))):
        ys_ = [100 * mean(sum(right(members[n], i) for i in [i for i in ids if size[i] == e]) /
                          max(1, sum(size[i] == e for i in ids)) for n in members) for e in sizes]
        a1.plot(sizes, ys_, color=[MAROON, GOLD][j], linewidth=2, marker="o", markersize=4,
                markeredgecolor=SURFACE, label=grp)
    a1.axhline(25, color=INK2, linestyle=(0, (3, 2)), linewidth=0.7, zorder=0)
    a1.set_ylim(0, 105)
    a1.set_ylabel("Answers matching the key (%)")
    a2.plot(sizes, [ai_size.get(e) for e in sizes], color=MAROON, linewidth=2, marker="o", markersize=4,
            markeredgecolor=SURFACE, label="AI annotators (mean)")
    a2.plot(sizes, [hum_size[e] for e in sizes], color=GOLD, linewidth=2, marker="o", markersize=4,
            markeredgecolor=SURFACE, label="Humans (mean)")
    a2.set_ylim(1, 5)
    a2.set_ylabel("Naturalness (1-5)")
    for a in (a1, a2):
        a.set_xticks(sizes)
        a.set_xlabel("Relationships per story")
        style(a, "y")
    a1.legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Human vs AI annotators by story size", x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "annotators_2_by_size")

    ramp = ["#f1e4e4", "#d9b3b4", "#b07476", "#7d3538", "#501214"]  # one hue, light (1) to dark (5)
    dists = {}
    for h in humans:
        v = nat(humans[h], ids)
        dists[h] = [Counter(int(x) for x in v)[k] for k in range(1, 6)]
    if ai_dist:
        dists.update(ai_dist)
    else:
        for n in ai:
            v = nat(ai[n], ids)
            if v:
                dists[n] = [Counter(int(x) for x in v)[k] for k in range(1, 6)]
    fig, ax = plt.subplots(figsize=(6.0, 0.36 * len(dists) + 1.1))
    ys = list(range(len(dists)))[::-1]
    for y, (n, d_) in zip(ys, dists.items()):
        left = 0
        tot = sum(d_) or 1
        for k, cnt in enumerate(d_):
            w = 100 * cnt / tot
            if w:
                ax.barh(y, w, left=left, height=0.6, color=ramp[k], edgecolor=SURFACE, linewidth=2)
                if w >= 7:
                    ax.text(left + w / 2, y, f"{cnt}", ha="center", va="center", fontsize=6.5,
                            color=SURFACE if k >= 3 else INK)
            left += w
    ax.set_yticks(ys, [f"{n} ({'human' if n in humans else 'AI'})" for n in dists])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of items (%); numbers are item counts")
    style(ax)
    legend(fig, ax, [f"{k}" for k in range(1, 6)], ramp, ncol=5)
    ax.set_title("Naturalness ratings, 1 (unnatural) to 5 (natural)", loc="left", pad=22)
    save(fig, "annotators_3_naturalness")

    if per_item:
        hx, ax_ = per_item
        fig, ax = plt.subplots(figsize=(3.4, 3.2))
        rng = random.Random(0)
        ax.plot([1, 5], [1, 5], color=GRID, linewidth=1, zorder=0)
        ax.scatter([x + rng.uniform(-0.08, 0.08) for x in ax_], [y + rng.uniform(-0.08, 0.08) for y in hx],
                   s=18, color=MAROON, edgecolor=SURFACE, linewidth=0.8)
        ax.set_xlim(0.8, 5.2)
        ax.set_ylim(0.8, 5.2)
        ax.set_xlabel("AI mean naturalness")
        ax.set_ylabel("Human mean naturalness")
        ax.set_title(f"Per item, r = {pearson(hx, ax_):.2f}", loc="left")
        style(ax)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        save(fig, "annotators_4_naturalness_items")

    for x, y in pairs:
        plot_human_pair(plt, x, humans[x], y, humans[y], ids)


def kappa_label(k):
    """Landis & Koch (1977) wording."""
    if k != k:
        return "n/a"
    for cut, word in ((0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
        if k <= cut:
            return word
    return "almost perfect"


def weighted_kappa(x, y, cats=(1, 2, 3, 4, 5)):
    """Cohen's kappa with quadratic weights, for ordinal ratings: a 1-vs-2 split counts less than 1-vs-5."""
    n, k = len(x), len(cats)
    w = {(a, b): ((a - b) / (k - 1)) ** 2 for a in cats for b in cats}
    px, py = Counter(x), Counter(y)
    obs = sum(w[a, b] for a, b in zip(x, y)) / n
    exp = sum(w[a, b] * px[a] * py[b] for a in cats for b in cats) / n ** 2
    return 1 - obs / exp if exp else float("nan")


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1   # ties share their average rank
            i = j + 1
        return r
    return pearson(ranks(x), ranks(y))


def human_pair(x, sx, y, sy, ids, key, seeds):
    """Inter-annotator agreement between two human annotators: answer letters and naturalness ratings."""
    def ci(items, stat):
        cis = [boot(items, stat, seed) for seed in seeds]
        return mean(c[0] for c in cis), mean(c[1] for c in cis)
    ans = lambda s, i: s[i]["answer"]
    ok = lambda s, i: ans(s, i) == key[i]["answer"]
    same = lambda xs: sum(ans(sx, i) == ans(sy, i) for i in xs) / len(xs)
    kap = lambda xs: cohen([ans(sx, i) for i in xs], [ans(sy, i) for i in xs])
    k = kap(ids)
    lo_s, hi_s = ci(ids, same)
    lo_k, hi_k = ci(ids, kap)
    both_ok = sum(ok(sx, i) and ok(sy, i) for i in ids)
    both_bad = [i for i in ids if not ok(sx, i) and not ok(sy, i)]
    same_bad = sum(ans(sx, i) == ans(sy, i) for i in both_bad)
    out = ["", f"Inter-annotator agreement: {x} vs {y} ({len(ids)} questions; 95% bootstrap CI over questions, "
               f"averaged over {len(seeds)} seeds)",
           f"  Answers (A-D)",
           f"    same letter        {same(ids):6.1%}  [{lo_s:.1%}, {hi_s:.1%}]",
           f"    Cohen's kappa      {k:6.3f}  [{lo_k:.2f}, {hi_k:.2f}]  ({kappa_label(k)})",
           f"    both right {both_ok}, both wrong {len(both_bad)} (same wrong letter {same_bad}), "
           f"only {x} right {sum(ok(sx, i) and not ok(sy, i) for i in ids)}, "
           f"only {y} right {sum(ok(sy, i) and not ok(sx, i) for i in ids)}"]
    rated = [i for i in ids if sx[i]["natural"] is not None and sy[i]["natural"] is not None]
    if len(rated) >= 5:
        nx = lambda xs: [int(sx[i]["natural"]) for i in xs]
        ny = lambda xs: [int(sy[i]["natural"]) for i in xs]
        stats = [("exact same rating", lambda xs: sum(a == b for a, b in zip(nx(xs), ny(xs))) / len(xs), True),
                 ("within 1 point", lambda xs: sum(abs(a - b) <= 1 for a, b in zip(nx(xs), ny(xs))) / len(xs), True),
                 ("weighted kappa", lambda xs: weighted_kappa(nx(xs), ny(xs)), False),
                 ("Spearman rho", lambda xs: spearman(nx(xs), ny(xs)), False),
                 (f"mean {y} - {x}", lambda xs: mean(ny(xs)) - mean(nx(xs)), False)]
        out.append(f"  Naturalness (1-5), {len(rated)} questions rated by both; "
                   f"means {x} {mean(nx(rated)):.2f}, {y} {mean(ny(rated)):.2f}")
        for name, fn, pct in stats:
            v = fn(rated)
            lo, hi = ci(rated, fn)
            val = f"{v:6.1%}  [{lo:.1%}, {hi:.1%}]" if pct else f"{v:+6.2f}  [{lo:+.2f}, {hi:+.2f}]"
            extra = f"  ({kappa_label(v)}; quadratic weights)" if name == "weighted kappa" else ""
            out.append(f"    {name:<18} {val}{extra}")
    return out


def plot_human_pair(plt, x, sx, y, sy, ids):
    """Two count grids: answer letters (A-D) and naturalness ratings (1-5), rows = x, columns = y."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("maroon", ["#f7efef", "#8a3a3d", "#3a0d0f"])
    grids = [("Answer chosen", list("ABCD"), lambda s, i: s[i]["answer"]),
             ("Naturalness rating", [1, 2, 3, 4, 5],
              lambda s, i: int(s[i]["natural"]) if s[i]["natural"] is not None else None)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), gridspec_kw={"width_ratios": [4, 5]})
    for ax, (title, cats, get) in zip(axes, grids):
        cnt = Counter((get(sx, i), get(sy, i)) for i in ids)
        top = max(cnt.values()) or 1
        agree = sum(cnt[c, c] for c in cats)
        total = sum(cnt[a, b] for a in cats for b in cats)
        for r, a in enumerate(cats):
            for c, b in enumerate(cats):
                v = cnt[a, b]
                ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=cmap(v / top) if v else SURFACE,
                                           edgecolor=INK if a == b else GRID, linewidth=1.2 if a == b else 0.6))
                if v:
                    ax.text(c + 0.5, r + 0.5, str(v), ha="center", va="center", fontsize=7.5,
                            color=SURFACE if v / top > 0.55 else INK)
        ax.set_xlim(0, len(cats))
        ax.set_ylim(len(cats), 0)
        ax.set_xticks([k + 0.5 for k in range(len(cats))], cats)
        ax.set_yticks([k + 0.5 for k in range(len(cats))], cats)
        ax.tick_params(length=0)
        ax.xaxis.set_label_position("top")
        ax.xaxis.tick_top()
        ax.set_xlabel(y)
        ax.set_ylabel(x)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_aspect("equal")
        ax.set_title(f"{title}: same on {agree} of {total}", loc="left", fontsize=8.5, pad=24)
    fig.suptitle(f"{x} vs {y}: questions per pair of answers (outlined diagonal = agreement)",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, f"annotators_5_agreement_{safe(x)}_{safe(y)}")


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx, sy = sqrt(sum((a - mx) ** 2 for a in x)), sqrt(sum((b - my) ** 2 for b in y))
    return sxy / (sx * sy) if sx and sy else float("nan")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    def common(r):
        r.add_argument("--model", required=True, help="model name the server expects, or 'mock'")
        r.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
        r.add_argument("--temperature", type=float, default=0.7)
        r.add_argument("--answer-cap", type=int, default=16)
        r.add_argument("--think-cap", type=int, default=12000,
                       help="output tokens (thinking included) for every prompt when thinking is on")
        r.add_argument("--token-param", default="max_tokens", choices=["max_tokens", "max_completion_tokens"])
        r.add_argument("--plain-api", action="store_true",
                       help="send no llama.cpp extras (enable_thinking switch, cache_prompt); for hosted APIs")
        r.add_argument("--data", default="data/questions.jsonl")

    r = sub.add_parser("run", help="run an experiment over seeds, then summarise and plot")
    r.add_argument("experiment", choices=list(EXPERIMENTS))
    common(r)
    r.add_argument("--seeds", default="0,1,2,3,4")
    r.add_argument("--split", default="dev")
    r.add_argument("--limit", type=int)
    r.add_argument("--workers", type=int, default=4, help="requests at once; match the server's --parallel")
    r.add_argument("--extra-body", help="JSON merged into every request, after the thinking switch")
    r.add_argument("--compare-with", help="family only: other models to include in the figures")
    c = sub.add_parser("check", help="try the server on a few questions with one arm's settings; writes nothing")
    common(c)
    c.add_argument("--thinking", choices=["off", "on"], default="off")
    c.add_argument("--n", type=int, default=4)
    p = sub.add_parser("plot", help="summarise and plot from the stored seed files")
    p.add_argument("experiment", choices=list(EXPERIMENTS))
    p.add_argument("--model")
    p.add_argument("--models", help="family: comma-separated models to compare (up to three)")
    p.add_argument("--seeds", help="only these seeds, e.g. 0,1 (default: every seed file found)")
    a = sub.add_parser("annotators", help="human vs AI annotators on the review sample")
    a.add_argument("--human", nargs="+", required=True, help="NAME=filled review sheet (.csv or .xlsx)")
    a.add_argument("--ai", nargs="*", help="NAME=filled AI review sheet; if omitted, answers come from --ai-summary")
    a.add_argument("--ai-summary", default=str(ROOT / "results" / "review_agreement_ai.txt"))
    a.add_argument("--key", default=str(ROOT / "data" / "review" / "review_key.csv"))
    a.add_argument("--seeds", default="0,1,2,3,4", help="bootstrap seeds")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args)
    elif args.cmd == "check":
        check(args)
    elif args.cmd == "plot":
        global ONLY_SEEDS
        if args.seeds:
            ONLY_SEEDS = {int(s) for s in args.seeds.split(",")}
        if args.experiment == "family":
            plot_family((args.models or args.model or "").split(","))
        else:
            PLOTS[args.experiment](args.model)
    else:
        annotators(args)


if __name__ == "__main__":
    main()
