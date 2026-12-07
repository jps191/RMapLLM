"""H10: why list-then-answer still trails step-by-step once the look-alike is gone.

    python Listing_Hypothesis_Testing/H10_remaining_gap/experiment.py run \
        --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1

All conditions use the questions with the look-alike replaced (common.disguise, see H9). New requests, seeds
0-2:
  extract_cot_disguised   lists, then step-by-step, in one reply                      (comparison asked for)
  lists_named_disguised   the model's own lists (from extract_disguised), step-by-step,
                          in a fresh request without the stories                      (stories out of view)
  gold_disguised          the correct lists instead of the stories, answer only        (perfect reading, no reasoning)
  gold_cot_disguised      the correct lists instead of the stories, step-by-step       (perfect reading, reasoning)
Reused from H9: direct_disguised, extract_disguised, cot_disguised_long. Reasoning replies have a 12,000-token
cap, as cot_disguised_long does. See README.md for the reasoning.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Listing_Hypothesis_Testing import common as C  # noqa: E402

np = C.np
FOLDER = "H10_remaining_gap"
TITLE = "H10: what is left of the listing penalty without a look-alike"
HYPOTHESIS = ("Without a look-alike, list-then-answer still trails step-by-step because the model does not compare its "
              "lists before answering, not because it reads the stories wrongly. Asking for step-by-step reasoning "
              "after the lists should close most of the remaining gap; with the correct lists supplied, answering "
              "without reasoning should still do poorly, and reasoning over them should do well.")
NULL = ("A comparison step does not help: with the look-alike replaced, lists followed by step-by-step reasoning are no "
        "more accurate than lists followed directly by the answer, and supplying the correct lists does not change "
        "how much reasoning helps.")
NEW = ["extract_disguised", "extract_cot_disguised", "lists_named_disguised", "gold_disguised", "gold_cot_disguised"]
H9 = ["direct_disguised", "cot_disguised_long"]
LADDER = [("direct_disguised", "Stories, direct answer", "stories"),
          ("extract_disguised", "Stories, lists, then answer", "stories"),
          ("extract_cot_disguised", "Stories, lists, then step-by-step", "stories"),
          ("lists_named_disguised", "Own lists only (new request), step-by-step", "lists"),
          ("cot_disguised_long", "Stories, step-by-step (no lists)", "stories"),
          ("gold_disguised", "Correct lists, direct answer", "gold"),
          ("gold_cot_disguised", "Correct lists, step-by-step", "gold")]
ROLES = [("true_match", "True match", C.BLUE), ("lexical", "Replaced look-alike", C.ORANGE),
         ("direction_flip", "Direction flip", C.AQUA), ("label_swap", "Type swap", "#a0a09b"),
         (None, "No answer", "#e4e3df")]


def seed_means(new, cond, fn):
    return [np.mean([fn(r) for r in by[cond].values()]) for by in new.values()]


def lists_vs_answer(new):
    """How well the model's own lists in extract_disguised would do if code compared them, and how often the
    model's answer follows them."""
    R = [r for by in new.values() for r in by["extract_disguised"].values()]
    parsed = [r for r in R if "extraction" in r]
    perfect = [r for r in parsed if r["extraction"]["all_correct"]]
    flawed = [r for r in parsed if not r["extraction"]["all_correct"]]
    unique = [r for r in parsed if r.get("n_code_matches") == 1]
    code_right = [r for r in unique if r["code_pred"] == r["answer"]]
    errs = {}
    for r in parsed:
        for k, v in r["extraction"].get("errors", {}).items():
            errs[k] = errs.get(k, 0) + v
    code_acc = np.mean([r.get("n_code_matches") == 1 and r.get("code_pred") == r["answer"] for r in R])
    rate = lambda rows: f"{np.mean([r['correct'] for r in rows]):.1%}" if rows else "-"
    return [
        "## What the lists already contain (extract_disguised replies, no new requests)", "",
        "relmap's matcher (`code_match`) checks which candidates' lists are an exact analogy of the source list. "
        "Applied to the model's own lists, it shows whether the lists hold the answer.", "",
        f"| | share of replies | model accuracy |", "|---|---|---|",
        f"| all five lists exactly right | {len(perfect) / len(R):.1%} | {rate(perfect)} |",
        f"| at least one list wrong | {len(flawed) / len(R):.1%} | {rate(flawed)} |",
        f"| the lists single out the true match | {len(code_right) / len(R):.1%} | {rate(code_right)} |", "",
        f"- Code comparing the model's own lists: {code_acc:.1%} correct (no single fit counts as wrong); the model "
        f"itself: {np.mean([r['correct'] for r in R]):.1%}.",
        f"- List errors: " + ", ".join(f"{k} {v}" for k, v in sorted(errs.items(), key=lambda kv: -kv[1])) + ".",
        "- If the model used its lists, its accuracy would be much higher when they are all right than when one is "
        "wrong."], code_acc


def analyze(args):
    new = C.new_by_seed(args.model, args.seed_list)
    if not C.has(new, *NEW, *H9):
        body = ["## Test (not run yet)", "",
                "Run H9 first (it provides direct_disguised and cot_disguised_long), then "
                "`experiment.py run --model <model> --base-url <server>`."]
        C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, body, [])
        return
    acc = lambda r: r["correct"]
    part0, code_acc = lists_vs_answer(new)
    lines = part0 + ["", "## New requests: all on the questions with the look-alike replaced", "",
                     f"Model: {args.model}; seeds {', '.join(map(str, sorted(new)))}. Reasoning replies have a "
                     f"{C.LONG_CAP:,}-token cap; answer-only replies 16 tokens.", "",
                     "| Condition | input | accuracy | cut off | median words |", "|---|---|---|---|---|"]
    vals = {}
    for c, lab, kind in LADDER:
        v = seed_means(new, c, acc)
        vals[lab] = {"Accuracy": v}
        cut = np.mean(seed_means(new, c, lambda r: bool(r.get("cut_off"))))
        words = int(np.median([r["output_words"] for by in new.values() for r in by[c].values()]))
        lines.append(f"| {lab} | {kind} | {C.pct_seeds(v)} | {cut:.1%} | {words} |")

    T = {
        "compare": C.paired(new, "extract_cot_disguised", "extract_disguised"),
        "left": C.paired(new, "cot_disguised_long", "extract_cot_disguised"),
        "stories": C.paired(new, "lists_named_disguised", "extract_cot_disguised"),
        "gold_direct": C.paired(new, "gold_disguised", "extract_disguised"),
        "gold_reason": C.paired(new, "gold_cot_disguised", "gold_disguised"),
        "gold_vs_cot": C.paired(new, "gold_cot_disguised", "cot_disguised_long"),
    }
    T["inter"] = C.mean_test(*C.items(
        new, ["extract_cot_disguised", "extract_disguised", "gold_cot_disguised", "gold_disguised"],
        lambda ec, e, gc, g: (float(ec["correct"]) - float(e["correct"])) - (float(gc["correct"]) - float(g["correct"]))))
    lines += [
        "", "### 1. Does asking for a comparison close the gap? (primary)", "",
        f"- Lists then step-by-step minus lists then answer: {C.fmt_test(T['compare'])}",
        f"  - {C.verdict(T['compare'], +1, what='the gain from a comparison step')}",
        f"- What is left: step-by-step without lists minus lists then step-by-step: {C.fmt_test(T['left'])}",
        "  - Near zero means the comparison step accounts for the remaining penalty; a clear positive value means "
        "writing the lists still costs accuracy even when the model reasons afterwards.",
        "", "### 2. Reading or comparing? (correct lists supplied)", "",
        f"- Correct lists, direct answer, minus the model's own lists then answer: {C.fmt_test(T['gold_direct'])}",
        "  - Small means that even perfect lists do not help without reasoning: the bottleneck is the comparison, "
        "not the reading.",
        f"- Correct lists: step-by-step minus direct answer: {C.fmt_test(T['gold_reason'])}",
        f"- Correct lists with step-by-step minus stories with step-by-step: {C.fmt_test(T['gold_vs_cot'])}",
        "  - The value of perfect reading when the model reasons: what reading errors cost.",
        f"- Gain from reasoning with the model's lists minus gain with correct lists: {C.fmt_test(T['inter'])}",
        "", "### 3. Do the stories still get in the way without a look-alike?", "",
        f"- Own lists in a fresh request without the stories, minus lists then step-by-step in the same reply: "
        f"{C.fmt_test(T['stories'])}",
        "  - Both reason over model-written lists; the fresh request shows the lists from extract_disguised, the "
        "same-reply condition its own, so the lists differ by sampling as well as by context.",
        "", "### Where the answers go", "",
        "| Condition | " + " | ".join(n for _, n, _ in ROLES) + " |", "|---|" + "---|" * len(ROLES)]
    picks = {}
    for c, lab, _ in LADDER:
        sh = [np.mean(seed_means(new, c, lambda r, role=role: r["picked_role"] == role)) for role, _, _ in ROLES]
        picks[lab] = sh
        lines.append(f"| {lab} | " + " | ".join(f"{s:.1%}" for s in sh) + " |")

    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    C.xp.grouped_hbars(ax, [lab for _, lab, _ in LADDER], ["Accuracy"], vals,
                       f"Accuracy (%); bars = mean of {len(new)} seeds, line = 95% CI, dots = seeds", chance=25)
    ax.axvline(code_acc * 100, color=C.ORANGE, linestyle=(0, (1, 1.5)), linewidth=1)
    ax.text(code_acc * 100 + 1, -0.75, "code on the model's own lists", color=C.ORANGE, fontsize=6.5, va="top")
    ax.set_title("H10: accuracy without a look-alike, by what the model sees and is asked to do", loc="left")
    figs = [C.save(fig, FOLDER, "h10_ladder", args.model)]

    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    labels = list(picks)
    ys = list(range(len(labels)))[::-1]
    for y, lab in zip(ys, labels):
        left = 0.0
        for (role, name, color), f in zip(ROLES, picks[lab]):
            ax.barh(y, f * 100, left=left, color=color, edgecolor="white", linewidth=0.8, height=0.7)
            if f >= 0.06:
                ax.text(left + f * 50, y, f"{f * 100:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if color in (C.BLUE, C.ORANGE) else C.INK)
            left += f * 100
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of replies (mean of seeds)")
    C.xp.style(ax)
    C.xp.legend(fig, ax, [n for _, n, _ in ROLES], [c for _, _, c in ROLES], ncol=5)
    ax.set_title("H10: which candidate is picked", loc="left", pad=22)
    figs.append(C.save(fig, FOLDER, "h10_picks", args.model))

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    show = {"Comparison step (lists + reasoning − lists)": T["compare"],
            "Still left (no lists − lists + reasoning)": T["left"],
            "Correct lists, no reasoning − own lists": T["gold_direct"],
            "Reasoning on correct lists": T["gold_reason"],
            "Stories removed (fresh request)": T["stories"]}
    C.xp.diff_dots(ax, list(show), ["d"], {k: {"d": list(t["per_seed"].values())} for k, t in show.items()},
                   "Points; dots = seeds, line = 95% t-interval over seeds")
    ax.set_title("H10: paired effects", loc="left")
    figs.append(C.save(fig, FOLDER, "h10_effects", args.model))

    concl = ["## Conclusion", "",
             "- Comparison step (primary): " + C.verdict(T["compare"], +1, what="the gain from a comparison step"),
             f"- Penalty left after asking for a comparison: {C.pts(T['left']['diff'])} points (p = {T['left']['p']:.3g}).",
             f"- Correct lists without reasoning vs the model's own lists: {C.pts(T['gold_direct']['diff'])} points "
             f"(p = {T['gold_direct']['p']:.3g}); with reasoning, correct lists vs the stories: "
             f"{C.pts(T['gold_vs_cot']['diff'])} points (p = {T['gold_vs_cot']['p']:.3g}).",
             f"- Stories out of view: {C.pts(T['stories']['diff'])} points (p = {T['stories']['p']:.3g})."]
    C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, lines + [""] + concl, figs)


if __name__ == "__main__":
    C.cli(__doc__, NEW, analyze)
