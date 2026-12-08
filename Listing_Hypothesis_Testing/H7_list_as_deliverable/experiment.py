"""H7: the model treats the list as the deliverable and the answer as an afterthought.

    python Listing_Hypothesis_Testing/H7_list_as_deliverable/experiment.py analyze       # Stage A (stored replies)
    python Listing_Hypothesis_Testing/H7_list_as_deliverable/experiment.py run \
        --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1                       # Stage B, then analyse

Stage A (stored replies, seeds 0-2): how much the model writes after its lists in list-then-answer replies,
and how replies end, compared with step-by-step replies. Descriptive.
Stage B (new requests, seeds 0-2): the same list instruction framed two ways, with no comparison asked in
either:
  ctl_extract   "First list every relationship ... Then end with Answer: <letter>"      (relmap's wording)
  extract_goal  "Your task is to find the analogous candidate. As working notes for that task, first list ..."
See README.md for the reasoning.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Listing_Hypothesis_Testing import common as C  # noqa: E402

np = C.np
FOLDER = "H7_list_as_deliverable"
TITLE = "H7: the list is treated as the deliverable"
HYPOTHESIS = ("The extract instruction reads like a transcription task: the model spends its effort on the lists and "
              "treats the answer as an afterthought. Framing the lists as working notes for finding the analogous "
              "candidate, without asking for any comparison, should make the model use them: more reasoning after "
              "the lists and higher accuracy.")
NULL = ("Framing makes no difference: with the same list instruction and no request to compare, presenting the lists "
        "as working notes for the task leaves accuracy (and the amount written after the lists) unchanged.")
NEW = ["ctl_extract", "extract_goal"]


def stage_a(args):
    ref = C.ref_by_seed(args.ref_model, args.seed_list)
    if not C.has(ref, "extract_llm", "cot"):
        return [f"Stage A needs stored extract_llm and cot replies for {args.ref_model}."], [], None
    seeds = sorted(ref)
    post = {s: [C.reply_layout(r["response"])["post_list_words"] for r in by["extract_llm"].values()]
            for s, by in ref.items()}
    stop = [np.mean([w is not None and w < 5 for w in post[s]]) for s in seeds]
    med = [np.median([w for w in post[s] if w is not None]) for s in seeds]
    words = lambda c: [np.median([r["output_words"] for r in ref[s][c].values()]) for s in seeds]
    cut = lambda c: [np.mean([bool(r.get("cut_off")) for r in ref[s][c].values()]) for s in seeds]
    lines = ["## Stage A: how much does the model write after its lists? (stored replies)", "",
             f"Model: {args.ref_model}; seeds {', '.join(map(str, seeds))}.", "",
             f"- List-then-answer replies that go straight from the last list line to the answer (< 5 words in between): "
             f"{C.pct_seeds(stop)}.",
             f"- Median words after the lists, per seed: {', '.join(f'{m:.0f}' for m in med)}.",
             f"- Median reply length in words: list-then-answer {', '.join(f'{m:.0f}' for m in words('extract_llm'))}; "
             f"step-by-step {', '.join(f'{m:.0f}' for m in words('cot'))} (per seed).",
             f"- Replies cut off at the token cap: list-then-answer {C.pct_seeds(cut('extract_llm'))}; "
             f"step-by-step {C.pct_seeds(cut('cot'))}.",
             "- Descriptive only: a reply that stops right after the lists fits H7 and H4 alike. Stage B separates "
             "them, because extract_goal changes the framing without asking for a comparison."]
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    allw = [w for s in seeds for w in post[s] if w is not None]
    bins = [0, 5, 10, 20, 40, 80, 160, 10 ** 6]
    labs = ["0-4", "5-9", "10-19", "20-39", "40-79", "80-159", "160+"]
    counts = [[np.mean([(w is not None) and bins[k] <= w < bins[k + 1] for w in post[s]]) * 100 for s in seeds]
              for k in range(len(labs))]
    ax.bar(range(len(labs)), [np.mean(c) for c in counts], color=C.MAROON, width=0.7)
    for k, c in enumerate(counts):
        ax.scatter([k] * len(c), c, s=10, color="white", edgecolor=C.INK, zorder=3)
    ax.set_xticks(range(len(labs)), labs)
    ax.set_xlabel("Words between the last list line and the answer (list-then-answer replies)")
    ax.set_ylabel("% of replies")
    ax.set_title(f"H7 Stage A: what follows the lists ({len(allw)} replies, {len(seeds)} seeds; dots = seeds)", loc="left")
    C.xp.style(ax, "y")
    return lines, [C.save(fig, FOLDER, "h7_stageA_words_after_lists", args.ref_model)], None


def stage_b(args):
    new = C.new_by_seed(args.model, args.seed_list)
    if not C.has(new, *NEW):
        return ["## Stage B: framing the lists as working notes (not run yet)", "",
                "Run `experiment.py run --model <model> --base-url <server>`."], [], None
    la = lambda r: r["picked_role"] == "lexical"
    t_acc = C.paired(new, "extract_goal", "ctl_extract")
    t_la = C.paired(new, "extract_goal", "ctl_extract", la)
    t_words = C.paired(new, "extract_goal", "ctl_extract", lambda r: min(r.get("post_list_words") or 0, 400) / 100,
                       keep=lambda a, b: a.get("post_list_words") is not None and b.get("post_list_words") is not None)
    t_comp = C.paired(new, "extract_goal", "ctl_extract", lambda r: r.get("post_class") == "comparison")
    conds = [("ctl_extract", "Lists as the task (control)"), ("extract_goal", "Lists as working notes for the task")]
    vals = {lab: {"Accuracy": [np.mean([r["correct"] for r in by[c].values()]) for by in new.values()],
                  "Picked the look-alike": [np.mean([la(r) for r in by[c].values()]) for by in new.values()],
                  "Wrote a comparison after the lists": [np.mean([r.get("post_class") == "comparison" for r in by[c].values()])
                                                         for by in new.values()]}
            for c, lab in conds}
    lines = ["## Stage B: framing the lists as working notes (new requests)", "",
             f"Model: {args.model}; seeds {', '.join(map(str, sorted(new)))}. Neither prompt asks for a comparison.", ""]
    lines += [f"- {lab}: accuracy {C.pct_seeds(v['Accuracy'])}; look-alike {C.pct_seeds(v['Picked the look-alike'])}; "
              f"wrote a comparison {C.pct_seeds(v['Wrote a comparison after the lists'])}" for lab, v in vals.items()]
    lines += ["", f"- Accuracy, working notes minus control (primary): {C.fmt_test(t_acc)}",
              f"  - {C.verdict(t_acc, +1, what='the accuracy gain')}",
              f"- Look-alike picks: {C.fmt_test(t_la)}",
              f"- Replies with a comparison after the lists (mechanism check): {C.fmt_test(t_comp)}",
              f"- Words after the lists (each reply capped at 400 words): {C.fmt_test(t_words, unit='words')}",
              "- Reading the result: higher accuracy *with* more post-list reasoning supports H7 (framing makes the "
              "model use its lists). No change in either supports H4 over H7: the model needs to be told to compare."]
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    series = ["Accuracy", "Picked the look-alike", "Wrote a comparison after the lists"]
    C.xp.grouped_hbars(ax, [lab for _, lab in conds], series, vals,
                       f"% of questions; bars = mean of {len(new)} seeds, line = 95% CI, dots = seeds", chance=25)
    C.xp.legend(fig, ax, series, [C.MAROON, C.GOLD, C.GOLD_LIGHT])
    ax.set_title("H7 Stage B: lists as the task vs lists as working notes", loc="left", pad=22)
    return lines, [C.save(fig, FOLDER, "h7_stageB_framing", args.model)], t_acc


def analyze(args):
    la, fa, _ = stage_a(args)
    lb, fb, tb = stage_b(args)
    concl = ["## Conclusion", ""]
    concl.append("- Stage B (causal): " + C.verdict(tb, +1, what="the accuracy gain") if tb else
                 "- Stage B not run yet; Stage A is descriptive and cannot reject H0 on its own.")
    C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, la + [""] + lb + [""] + concl, fa + fb)


if __name__ == "__main__":
    C.cli(__doc__, NEW, analyze)
