"""H6: having the raw stories in view while comparing lists brings back the look-alike's surface pull.

    python Listing_Hypothesis_Testing/H6_stories_in_context/experiment.py run \
        --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1

New requests only, seeds 0-2. Both conditions are second requests that show the same seed's ctl_extract
lists and ask for step-by-step reasoning; they differ only in whether the stories are shown too:
  ctl_lists_named     lists only (relmap's lists_named prompt)
  lists_with_stories  the same prompt with the source and candidate stories added above the lists
extract_cot (lists then step-by-step in one reply, stories in view) is shown for reference when it exists.
See README.md for the reasoning.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Listing_Hypothesis_Testing import common as C  # noqa: E402

np = C.np
FOLDER = "H6_stories_in_context"
TITLE = "H6: keeping the stories in view brings back the surface pull"
HYPOTHESIS = ("Comparing lists in the same context as the stories fails because the stories, where the look-alike is "
              "a near copy of the source, keep pulling the model towards surface similarity. Showing the stories "
              "next to the same lists should lower accuracy and raise look-alike picks compared with the lists alone.")
NULL = ("Showing the stories next to the lists changes nothing: with the same lists and the same instruction, accuracy "
        "and the look-alike pick rate are the same with and without the stories.")
NEW = ["ctl_extract", "ctl_lists_named", "lists_with_stories"]
REF = "extract_cot"   # run by H4/H5; shown if present


def analyze(args):
    new = C.new_by_seed(args.model, args.seed_list)
    if not C.has(new, "ctl_lists_named", "lists_with_stories"):
        body = ["## Test (not run yet)", "", "Run `experiment.py run --model <model> --base-url <server>`."]
        C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, body, [])
        return
    la = lambda r: r["picked_role"] == "lexical"
    t_acc = C.paired(new, "lists_with_stories", "ctl_lists_named")
    t_la = C.paired(new, "lists_with_stories", "ctl_lists_named", la)
    conds = [("ctl_lists_named", "Lists only (second request)"), ("lists_with_stories", "Lists + stories (second request)")]
    if C.has(new, REF):
        conds.append((REF, "Lists written in the same reply (stories in view)"))
    vals = {lab: {"Accuracy": [np.mean([r["correct"] for r in by[c].values()]) for by in new.values()],
                  "Picked the look-alike": [np.mean([la(r) for r in by[c].values()]) for by in new.values()]}
            for c, lab in conds}
    lines = ["## Test: same lists, with and without the stories (new requests)", "",
             f"Model: {args.model}; seeds {', '.join(map(str, sorted(new)))}.", ""]
    lines += [f"- {lab}: accuracy {C.pct_seeds(v['Accuracy'])}; look-alike {C.pct_seeds(v['Picked the look-alike'])}"
              for lab, v in vals.items()]
    lines += ["", f"- Lists + stories minus lists only, accuracy (primary): {C.fmt_test(t_acc)}",
              f"  - {C.verdict(t_acc, -1, what='the drop in accuracy')}",
              f"- Lists + stories minus lists only, look-alike picks: {C.fmt_test(t_la)}",
              f"  - {C.verdict(t_la, +1, what='the rise in look-alike picks')}"]
    if C.has(new, REF):
        t_ctx = C.paired(new, "ctl_lists_named", REF)
        lines.append(f"- For reference, lists only (second request) minus lists in the same reply (extract_cot): "
                     f"{C.fmt_test(t_ctx)}. If H6 explains this gap, lists + stories should fall close to extract_cot.")
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    series = ["Accuracy", "Picked the look-alike"]
    C.xp.grouped_hbars(ax, [lab for _, lab in conds], series, vals,
                       f"% of questions; bars = mean of {len(new)} seeds, line = 95% CI, dots = seeds", chance=25)
    C.xp.legend(fig, ax, series, [C.BLUE, C.ORANGE])
    ax.set_title("H6: does showing the stories next to the lists hurt?", loc="left", pad=22)
    figs = [C.save(fig, FOLDER, "h6_stories_in_context", args.model)]
    fig, ax = plt.subplots(figsize=(6.2, 2.0))
    C.xp.diff_dots(ax, ["Accuracy", "Picked the look-alike"], ["d"],
                   {"Accuracy": {"d": list(t_acc["per_seed"].values())},
                    "Picked the look-alike": {"d": list(t_la["per_seed"].values())}},
                   "Lists + stories minus lists only (points); dots = seeds, line = 95% t-interval over seeds")
    ax.set_title("H6: paired effect of adding the stories", loc="left")
    figs.append(C.save(fig, FOLDER, "h6_paired", args.model))
    concl = ["## Conclusion", "", "- Accuracy: " + C.verdict(t_acc, -1, what="the drop in accuracy"),
             "- Look-alike picks: " + C.verdict(t_la, +1, what="the rise in look-alike picks"),
             "- H6 is supported if adding the stories lowers accuracy and raises look-alike picks."]
    C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, lines + [""] + concl, figs)


if __name__ == "__main__":
    C.cli(__doc__, NEW, analyze)
