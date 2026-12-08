"""H4: the extract prompt never asks for a comparison, so the answer is chosen without one.

    python Listing_Hypothesis_Testing/H4_no_comparison_step/experiment.py analyze        # Stage A (stored replies)
    python Listing_Hypothesis_Testing/H4_no_comparison_step/experiment.py run \
        --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1                       # Stage B, then analyse

Stage A (stored list-then-answer replies, seeds 0-2): replies sorted by what the model wrote between its
lists and its answer (nothing / a short remark / a comparison); accuracy per group. Observational.
Stage B (new requests, seeds 0-2): a 2 x 2 factorial.
                         no reasoning after the lists     step-by-step after the lists
  same reply             ctl_extract                      extract_cot
  second request         lists_direct                     ctl_lists_named
See README.md for the reasoning.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Listing_Hypothesis_Testing import common as C  # noqa: E402

np = C.np
FOLDER = "H4_no_comparison_step"
TITLE = "H4: no comparison step between the lists and the answer"
HYPOTHESIS = ("Listing hurts because the extract prompt goes straight from the lists to the answer: the model never "
              "compares the lists, so the letter is a snap judgement made right after writing text that favours the "
              "look-alike. Adding a reasoning step after the lists should raise accuracy, whether the lists are in "
              "the same reply or in a second request.")
NULL = ("A reasoning step after the lists makes no difference: averaged over the two settings (same reply, second "
        "request), accuracy with step-by-step reasoning after the lists equals accuracy without it.")
NEW = ["ctl_extract", "extract_cot", "lists_direct", "ctl_lists_named"]
CLASSES = [("none", "Nothing after the lists (< 5 words)"), ("short", "A short remark"),
           ("comparison", "A comparison (>= 10 words, compares)")]


def stage_a(args):
    ref = C.ref_by_seed(args.ref_model, args.seed_list)
    if not C.has(ref, "extract_llm"):
        return [f"Stage A needs stored extract_llm replies for {args.ref_model}; none found."], [], None
    rows = {s: [] for s in ref}
    for s, by in ref.items():
        for r in by["extract_llm"].values():
            lay = C.reply_layout(r["response"])
            rows[s].append((r["group"], C.post_class(lay["post_text"]), r["correct"], r["picked_role"] == "lexical",
                            lay["post_list_words"]))
    seeds = sorted(ref)
    vals = {}
    lines = ["## Stage A: what does the model write between its lists and its answer? (stored replies)", "",
             f"Model: {args.ref_model}; seeds {', '.join(map(str, seeds))}. Classes: fewer than 5 words = nothing; "
             "at least 10 words that use comparison words (match, same, map, pair, structure, ...) = a comparison; "
             "anything else = a short remark.", "",
             "| What follows the lists | share of replies | accuracy | picked look-alike |", "|---|---|---|---|"]
    for key, lab in CLASSES:
        share = [np.mean([x[1] == key for x in rows[s]]) for s in seeds]
        acc = [np.mean([x[2] for x in rows[s] if x[1] == key]) if any(x[1] == key for x in rows[s]) else None for s in seeds]
        la = [np.mean([x[3] for x in rows[s] if x[1] == key]) if any(x[1] == key for x in rows[s]) else None for s in seeds]
        vals[lab] = {"Share of replies": share, "Accuracy": acc, "Picked the look-alike": la}
        lines.append(f"| {lab} | {C.pct_seeds(share)} | {C.pct_seeds(acc)} | {C.pct_seeds(la)} |")
    comp = [(g, float(c)) for s in seeds for g, k, c, *_ in rows[s] if k == "comparison"]
    none = [(g, float(c)) for s in seeds for g, k, c, *_ in rows[s] if k == "none"]
    t = C.contrast(comp, none)
    words = [w for s in seeds for *_, w in rows[s] if w is not None]
    lines += ["", f"Median words after the lists: {np.median(words):.0f}." if words else "",
              f"- Accuracy, comparison minus nothing: {C.fmt_test(t)}",
              "- Observational only: the model may write a comparison when a question looks easy, so this cannot "
              "show cause. Stage B does."]
    series = ["Share of replies", "Accuracy", "Picked the look-alike"]
    tests = {}
    for key, lab in CLASSES:   # same quantities as the table, as pooled items for the bootstrap interval
        ps = lambda v: {s: x for s, x in zip(seeds, v) if x is not None}
        tests[lab] = {
            "Share of replies": C.mean_test([(x[0], float(x[1] == key)) for s in seeds for x in rows[s]],
                                            ps(vals[lab]["Share of replies"])),
            "Accuracy": C.mean_test([(x[0], float(x[2])) for s in seeds for x in rows[s] if x[1] == key],
                                    ps(vals[lab]["Accuracy"])),
            "Picked the look-alike": C.mean_test([(x[0], float(x[3])) for s in seeds for x in rows[s] if x[1] == key],
                                                 ps(vals[lab]["Picked the look-alike"]))}
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    C.boot_hbars(ax, [lab for _, lab in CLASSES], series, tests,
                 f"%; bars = pooled mean of {len(seeds)} seeds, {C.BOOT_NOTE}")
    C.xp.legend(fig, ax, series, [C.MAROON, C.GOLD, C.GOLD_LIGHT])
    ax.set_title("H4 Stage A: list-then-answer replies, by what follows the lists", loc="left", pad=22)
    return lines, [C.save(fig, FOLDER, "h4_stageA_post_list_text", args.ref_model)], t


def interaction_plot(ax, new):
    cells = {("Same reply", 0): "ctl_extract", ("Same reply", 1): "extract_cot",
             ("Second request", 0): "lists_direct", ("Second request", 1): "ctl_lists_named"}
    for k, (setting, color) in enumerate((("Same reply", C.GOLD), ("Second request", C.MAROON))):
        means = []
        off = (k - 0.5) * 0.06   # small horizontal offset so the two settings' intervals do not overlap
        for x in (0, 1):
            t = C.boot(new, cells[(setting, x)])
            m, lo, hi = t["diff"] * 100, t["ci"][0] * 100, t["ci"][1] * 100
            means.append(m)
            ax.plot([x + off, x + off], [lo, hi], color=color, linewidth=1.4, zorder=2)   # bootstrap 95% CI
            for yv in (lo, hi):
                ax.plot([x + off - 0.025, x + off + 0.025], [yv, yv], color=color, linewidth=1.4, zorder=2)
            per = [v * 100 for v in t["per_seed"].values()]
            ax.scatter([x + off + 0.05] * len(per), per, s=12, color="white", edgecolor=color, zorder=3)
        ax.plot([0 + off, 1 + off], means, color=color, linewidth=2, marker="o", label=setting, zorder=4)
        for x, m in zip((0, 1), means):
            ax.text(x + 0.1, m, f"{m:.1f}", va="center", fontsize=7, color=C.INK2)
    ax.axhline(25, color=C.INK2, linestyle=(0, (3, 2)), linewidth=0.7)
    ax.set_xticks([0, 1], ["No reasoning after the lists", "Step-by-step after the lists"])
    ax.set_xlim(-0.3, 1.4)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Vertical bars = 95% bootstrap CI over paraphrase groups, seeds pooled; dots = seeds",
                  fontsize=7, color=C.INK2)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    C.xp.style(ax, "y")


def stage_b(args):
    new = C.new_by_seed(args.model, args.seed_list)
    if not C.has(new, *NEW):
        return ["## Stage B: the 2 x 2 factorial (not run yet)", "",
                "Run `experiment.py run --model <model> --base-url <server>`."], [], None
    t_same = C.paired(new, "extract_cot", "ctl_extract")
    t_second = C.paired(new, "ctl_lists_named", "lists_direct")
    t_main = C.mean_test(*C.items(new, NEW, lambda ex, cot, ld, ln:
                                  ((cot["correct"] - ex["correct"]) + (ln["correct"] - ld["correct"])) / 2))
    t_inter = C.mean_test(*C.items(new, NEW, lambda ex, cot, ld, ln:
                                   (cot["correct"] - ex["correct"]) - (ln["correct"] - ld["correct"])))
    words = {c: [r.get("post_list_words") for by in new.values() for r in by[c].values() if r.get("post_list_words") is not None]
             for c in ("ctl_extract", "extract_cot")}
    lines = ["## Stage B: adding a reasoning step after the lists (new requests)", "",
             f"Model: {args.model}; seeds {', '.join(map(str, sorted(new)))}. The second-request cells show the lists "
             "from the same seed's ctl_extract reply.", "",
             "| | no reasoning after the lists | step-by-step after the lists |", "|---|---|---|"]
    acc = lambda c: C.pct_seeds([np.mean([r["correct"] for r in by[c].values()]) for by in new.values()])
    lines += [f"| Same reply | {acc('ctl_extract')} | {acc('extract_cot')} |",
              f"| Second request | {acc('lists_direct')} | {acc('ctl_lists_named')} |", "",
              "Manipulation check, median words between the lists and the answer: "
              + ", ".join(f"{c} {np.median(w):.0f}" for c, w in words.items() if w) + ".", "",
              f"- Main effect of reasoning, averaged over both settings (primary): {C.fmt_test(t_main)}",
              f"  - {C.verdict(t_main, +1, what='the effect of a reasoning step')}",
              f"- Reasoning effect in the same reply (extract_cot - ctl_extract): {C.fmt_test(t_same)}",
              f"- Reasoning effect in a second request (ctl_lists_named - lists_direct): {C.fmt_test(t_second)}",
              f"- Interaction (same-reply effect minus second-request effect): {C.fmt_test(t_inter)}",
              "- The effect of the setting itself (second request vs same reply) is H6's question; see that folder."]
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    interaction_plot(ax, new)
    ax.set_title("H4 Stage B: does a reasoning step after the lists help?", loc="left")
    figs = [C.save(fig, FOLDER, "h4_stageB_factorial", args.model)]
    return lines, figs, t_main


def analyze(args):
    la, fa, ta = stage_a(args)
    lb, fb, tb = stage_b(args)
    concl = ["## Conclusion", "", "- Stage A (association only): comparison minus nothing, "
             + (f"{C.pts(ta['diff'])} points, p = {ta['p']:.3g}." if ta else "not available.")]
    if tb:
        concl.append("- Stage B (causal): " + C.verdict(tb, +1, what="the effect of a reasoning step"))
    concl.append("- H4 is supported if Stage B rejects H0 with a positive effect in both settings.")
    C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, la + [""] + lb + [""] + concl, fa + fb)


if __name__ == "__main__":
    C.cli(__doc__, NEW, analyze)
