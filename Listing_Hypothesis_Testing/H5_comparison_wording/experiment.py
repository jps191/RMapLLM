"""H5: the comparison wording asks for the wrong check (a line-by-line diff instead of a character pairing).

    python Listing_Hypothesis_Testing/H5_comparison_wording/experiment.py run \
        --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1

New requests only, seeds 0-2. Every condition writes the same lists in the same reply; only the instruction
for what to do after the lists differs:
  ctl_extract      nothing (answer straight after the lists)
  extract_compare  "check each candidate's list against the source list"   (relmap's wording)
  extract_cot      "think step by step"
  extract_defn     "use the definition of analogy ... paired one-to-one"
  extract_pair     "pair every source character with a candidate character, then check every relationship"
See README.md for the reasoning.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Listing_Hypothesis_Testing import common as C  # noqa: E402

np = C.np
FOLDER = "H5_comparison_wording"
TITLE = "H5: the comparison wording asks for the wrong check"
HYPOTHESIS = ("Even when the model compares its lists, the instruction \"check each candidate's list against the "
              "source list\" invites a line-by-line diff, which favours the look-alike and the direction flip. An "
              "instruction that makes the model pair characters by role first should do better than the line-check "
              "wording and should shift errors away from the look-alike and the direction flip.")
NULL = ("The wording of the comparison step does not matter: the pairing instruction and the line-check instruction "
        "give the same accuracy and the same rate of look-alike or direction-flip picks.")
CONDS = [("ctl_extract", "No instruction (answer after lists)"), ("extract_compare", "\"Check each list against the source\""),
         ("extract_cot", "\"Think step by step\""), ("extract_defn", "\"Use the definition of analogy\""),
         ("extract_pair", "\"Pair characters, then check\"")]
NEW = [c for c, _ in CONDS]


def analyze(args):
    new = C.new_by_seed(args.model, args.seed_list)
    if not C.has(new, *NEW):
        body = ["## Test (not run yet)", "", "Run `experiment.py run --model <model> --base-url <server>` "
                f"({len(NEW)} conditions x {len(args.seed_list)} seeds)."]
        C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, body, [])
        return
    la = lambda r: r["picked_role"] == "lexical"
    surface = lambda r: r["picked_role"] in ("lexical", "direction_flip")
    t_primary = C.paired(new, "extract_pair", "extract_compare")
    t_surface = C.paired(new, "extract_compare", "extract_pair", surface)
    vs_ctl = {c: C.paired(new, c, "ctl_extract") for c, _ in CONDS[1:]}
    per = lambda c, f: [np.mean([f(r) for r in by[c].values()]) for by in new.values()]
    lines = ["## Test: one reply, same lists, different instruction after the lists (new requests)", "",
             f"Model: {args.model}; seeds {', '.join(map(str, sorted(new)))}.", "",
             "| Instruction after the lists | accuracy | look-alike | direction flip | type swap | median words after lists |",
             "|---|---|---|---|---|---|"]
    vals = {}
    for c, lab in CONDS:
        w = [r.get("post_list_words") for by in new.values() for r in by[c].values() if r.get("post_list_words") is not None]
        acc, lk = per(c, lambda r: r["correct"]), per(c, la)
        fl, sw = per(c, lambda r: r["picked_role"] == "direction_flip"), per(c, lambda r: r["picked_role"] == "label_swap")
        vals[lab] = {"Accuracy": acc, "Picked the look-alike": lk, "Picked the direction flip": fl}
        lines.append(f"| {lab} | {C.pct_seeds(acc)} | {C.pct_seeds(lk)} | {C.pct_seeds(fl)} | {C.pct_seeds(sw)} | "
                     f"{np.median(w):.0f} |" if w else f"| {lab} | {C.pct_seeds(acc)} | {C.pct_seeds(lk)} | "
                     f"{C.pct_seeds(fl)} | {C.pct_seeds(sw)} | - |")
    pair_rows = [r for by in new.values() for r in by["extract_pair"].values()]
    written = [r for r in pair_rows if r.get("mapping_right") is not None]
    right = [r for r in written if r["mapping_right"]]
    wrong = [r for r in written if not r["mapping_right"]]
    lines += ["", f"- Pairing minus line-check wording, accuracy (primary): {C.fmt_test(t_primary)}",
              f"  - {C.verdict(t_primary, +1, what='the accuracy gain')}",
              f"- Line-check minus pairing wording, look-alike or direction-flip picks: {C.fmt_test(t_surface)}",
              f"  - {C.verdict(t_surface, +1, what='the extra surface-type errors')}"]
    lines += [f"- {lab} minus no instruction, accuracy: {C.fmt_test(vs_ctl[c])}" for c, lab in CONDS[1:]]
    if written:
        lines += ["", f"Pairing check (extract_pair): a readable pairing for the true match in {len(written)}/{len(pair_rows)} "
                      f"replies; it was correct in {len(right) / len(written) * 100:.1f}% of them. Accuracy when the "
                      f"true-match pairing was right: {np.mean([r['correct'] for r in right]) * 100 if right else float('nan'):.1f}%; "
                      f"when wrong: {np.mean([r['correct'] for r in wrong]) * 100 if wrong else float('nan'):.1f}%."]
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    series = ["Accuracy", "Picked the look-alike", "Picked the direction flip"]
    C.xp.grouped_hbars(ax, [lab for _, lab in CONDS], series, vals,
                       f"% of questions; bars = mean of {len(new)} seeds, line = 95% CI, dots = seeds", chance=25)
    C.xp.legend(fig, ax, series, [C.MAROON, C.GOLD, C.GOLD_LIGHT])
    ax.set_title("H5: what the model is told to do after its lists", loc="left", pad=22)
    figs = [C.save(fig, FOLDER, "h5_wordings", args.model)]
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    C.xp.diff_dots(ax, [lab for _, lab in CONDS[1:]], ["d"],
                   {lab: {"d": list(vs_ctl[c]["per_seed"].values())} for c, lab in CONDS[1:]},
                   "Accuracy minus no instruction (points); dots = seeds, line = 95% t-interval over seeds")
    ax.set_title("H5: effect of each instruction against answering straight after the lists", loc="left")
    figs.append(C.save(fig, FOLDER, "h5_vs_no_instruction", args.model))
    concl = ["## Conclusion", "", "- Primary: " + C.verdict(t_primary, +1, what="the accuracy gain"),
             "- Error mix: " + C.verdict(t_surface, +1, what="the extra surface-type errors"),
             "- H5 is supported if the pairing wording beats the line-check wording and the line-check wording "
             "produces more look-alike or direction-flip picks."]
    C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, lines + [""] + concl, figs)


if __name__ == "__main__":
    C.cli(__doc__, NEW, analyze)
