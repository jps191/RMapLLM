"""H9: is the listing penalty caused by the look-alike's resemblance to the source?

    python Listing_Hypothesis_Testing/H9_lookalike_replaced/experiment.py run \
        --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1

New requests only, seeds 0-2. Three prompts (relmap's direct, cot and extract wordings) x two versions of
each question:
  original   the question as built (ctl_direct, ctl_cot, ctl_extract)
  replaced   the look-alike swapped, in the same slot, for a candidate with the same wrong structure set in
             an unused domain with new names and new wording (direct_disguised, cot_disguised,
             extract_disguised); see common.disguise
See README.md for the reasoning.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Listing_Hypothesis_Testing import common as C  # noqa: E402

np = C.np
FOLDER = "H9_lookalike_replaced"
TITLE = "H9: the listing penalty comes from the look-alike's resemblance to the source"
HYPOTHESIS = ("Listing then answering in one reply does badly because one distractor, the look-alike, is a near copy "
              "of the source. Replace it with a distractor that is wrong in exactly the same way but looks nothing "
              "like the source, and list-then-answer should recover: its accuracy should rise, and its gap to "
              "step-by-step reasoning should shrink.")
NULL = ("The resemblance does not matter. With the look-alike replaced by a candidate of the same structure in another "
        "setting, the gap between step-by-step and list-then-answer accuracy is the same as with the original "
        "look-alike.")
NEW = ["ctl_direct", "direct_disguised", "ctl_cot", "cot_disguised", "ctl_extract", "extract_disguised",
       "ctl_cot_long", "cot_disguised_long"]
BASE = NEW[:6]   # the first run; the *_long step-by-step reruns (12,000-token cap) are analysed when present
LONG = ["ctl_cot_long", "cot_disguised_long"]
PROMPTS = [("Direct answer", "ctl_direct", "direct_disguised"),
           ("Step-by-step", "ctl_cot", "cot_disguised"),
           ("List, then answer", "ctl_extract", "extract_disguised")]
ROLES = [("true_match", "True match", C.BLUE), ("lexical", "Look-alike slot", C.ORANGE),
         ("direction_flip", "Direction flip", C.AQUA), ("label_swap", "Type swap", "#a0a09b"),
         (None, "No answer", "#e4e3df")]


def seed_means(new, cond, fn):
    return [np.mean([fn(r) for r in by[cond].values()]) for by in new.values()]


def manipulation_check(qs):
    before = C.tfidf_similarity(qs)
    after = C.tfidf_similarity([C.disguised_question(q) for q in qs])
    la = lambda q: C.role_label(q, "lexical")
    others = [before[q["id"]][c["label"]] for q in qs for c in q["candidates"] if c["role"] in ("direction_flip", "label_swap")]
    same_names = np.mean([bool(set(next(c for c in q["candidates"] if c["role"] == "lexical")["entities"])
                               & set(q["source"]["entities"])) for q in qs])
    return [
        "Manipulation check (all questions of the split):", "",
        f"- Replaced in {len(qs)}/{len(qs)} questions; the replacement's relationships form the same structure as the "
        "look-alike's in every question (checked by graph isomorphism), so it is still wrong, for the same reason.",
        f"- TF-IDF similarity to the source: look-alike {np.mean([before[q['id']][la(q)] for q in qs]):.3f}, "
        f"replacement {np.mean([after[q['id']][la(q)] for q in qs]):.3f}; the other two distractors "
        f"{np.mean(others):.3f}.",
        f"- Shares the source's character names: look-alike {same_names:.0%}, replacement 0%. "
        "Shares the source's setting: look-alike 100%, replacement 0%.",
        "- The replacement keeps the look-alike's letter, so answer positions are unchanged."]


def analyze(args):
    new = C.new_by_seed(args.model, args.seed_list)
    if not C.has(new, *BASE):
        body = ["## Test (not run yet)", "", "Run `experiment.py run --model <model> --base-url <server>`."]
        C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, body, [])
        return
    qs = C.questions(args.split)
    la = lambda r: r["picked_role"] == "lexical"
    acc = lambda r: r["correct"]
    lines = ["## Test: the look-alike replaced by a distractor that does not resemble the source (new requests)", "",
             f"Model: {args.model}; seeds {', '.join(map(str, sorted(new)))}; {len(qs)} {C.SPLIT} questions per seed.", ""]
    lines += manipulation_check(qs) + [""]

    vals_acc, vals_la = {}, {}
    rows = ["| Prompt | accuracy, original | accuracy, replaced | picks of the look-alike slot, original | "
            "picks of that slot, replaced |", "|---|---|---|---|---|"]
    for lab, a, b in PROMPTS:
        vals_acc[lab] = {"Original look-alike": seed_means(new, a, acc), "Look-alike replaced": seed_means(new, b, acc)}
        vals_la[lab] = {"Original look-alike": seed_means(new, a, la), "Look-alike replaced": seed_means(new, b, la)}
        rows.append(f"| {lab} | {C.pct_seeds(vals_acc[lab]['Original look-alike'])} | "
                    f"{C.pct_seeds(vals_acc[lab]['Look-alike replaced'])} | "
                    f"{C.pct_seeds(vals_la[lab]['Original look-alike'])} | {C.pct_seeds(vals_la[lab]['Look-alike replaced'])} |")
    lines += rows + [""]

    # primary: does the gap between step-by-step and list-then-answer shrink?
    gap = lambda cot, ext: float(cot["correct"]) - float(ext["correct"])
    t_gap_orig = C.paired(new, "ctl_cot", "ctl_extract")
    t_gap_repl = C.paired(new, "cot_disguised", "extract_disguised")
    t_inter = C.mean_test(*C.items(new, ["cot_disguised", "extract_disguised", "ctl_cot", "ctl_extract"],
                                   lambda cd, ed, c, e: gap(cd, ed) - gap(c, e)))
    t_inter_nocut = C.mean_test(*C.items(
        new, ["cot_disguised", "extract_disguised", "ctl_cot", "ctl_extract"],
        lambda cd, ed, c, e: None if cd.get("cut_off") or c.get("cut_off") else gap(cd, ed) - gap(c, e)))
    t_ext = C.paired(new, "extract_disguised", "ctl_extract")
    t_cot = C.paired(new, "cot_disguised", "ctl_cot")
    t_dir = C.paired(new, "direct_disguised", "ctl_direct")
    t_ext_la = C.paired(new, "extract_disguised", "ctl_extract", la)
    t_ext_vs_dir_orig = C.paired(new, "ctl_extract", "ctl_direct")
    t_ext_vs_dir_repl = C.paired(new, "extract_disguised", "direct_disguised")
    lines += [
        "Listing penalty = step-by-step accuracy minus list-then-answer accuracy, on the same question and seed.", "",
        f"- Penalty with the original look-alike: {C.fmt_test(t_gap_orig)}",
        f"- Penalty with the look-alike replaced: {C.fmt_test(t_gap_repl)}",
        f"- **Change in the penalty (replaced minus original; primary):** {C.fmt_test(t_inter)}",
        f"  - {C.verdict(t_inter, -1, what='the shrinking of the listing penalty')}",
        f"- Robustness: the same change, leaving out questions where either step-by-step reply was cut off at the "
        f"token cap (cut-offs are scored wrong and are more common with the look-alike replaced, which by itself "
        f"shrinks the penalty): {C.fmt_test(t_inter_nocut)}",
        f"  - {C.verdict(t_inter_nocut, -1, what='the shrinking of the listing penalty')}",
        "",
        "Effect of replacing the look-alike, per prompt (replaced minus original):", "",
        f"- List, then answer, accuracy: {C.fmt_test(t_ext)}",
        f"  - {C.verdict(t_ext, +1, what='the accuracy gain')}",
        f"- List, then answer, picks of the look-alike slot: {C.fmt_test(t_ext_la)}",
        f"- Step-by-step, accuracy: {C.fmt_test(t_cot)}",
        f"- Direct answer, accuracy: {C.fmt_test(t_dir)}",
        "",
        "List-then-answer against answering directly (no reasoning, no lists):", "",
        f"- Original look-alike, list-then-answer minus direct: {C.fmt_test(t_ext_vs_dir_orig)}",
        f"- Look-alike replaced, list-then-answer minus direct: {C.fmt_test(t_ext_vs_dir_repl)}",
        "",
        "Where the answers go (share of replies picking each candidate, mean over seeds):", ""]
    pick_rows = {}
    lines += ["| Prompt | version | " + " | ".join(n for _, n, _ in ROLES) + " |", "|---|---|" + "---|" * len(ROLES)]
    for lab, a, b in PROMPTS:
        for ver, c in (("original", a), ("replaced", b)):
            shares = [np.mean(seed_means(new, c, lambda r, role=role: r["picked_role"] == role)) for role, _, _ in ROLES]
            pick_rows[f"{lab}, {ver}"] = shares
            lines.append(f"| {lab} | {ver} | " + " | ".join(f"{s:.1%}" for s in shares) + " |")
    cut = {c: np.mean(seed_means(new, c, lambda r: bool(r.get("cut_off")))) for c in NEW if C.has(new, c)}
    lines += ["", "Replies cut off at the 3000-token cap (scored wrong): "
              + ", ".join(f"{c} {v:.1%}" for c, v in cut.items() if not C.CONDITIONS[c].get("answer_only")) + "."]
    ext_rows = [r for by in new.values() for r in by["extract_disguised"].values()]
    lc = [r["lookalike_correct"] for r in ext_rows if r.get("lookalike_correct") is not None]
    lc0 = [r["lookalike_correct"] for by in new.values() for r in by["ctl_extract"].values()
           if r.get("lookalike_correct") is not None]
    if lc and lc0:
        lines.append(f"Lists of the look-alike slot written without error: original {np.mean(lc0):.1%}, "
                     f"replaced {np.mean(lc):.1%}.")

    t_long = None
    if C.has(new, *LONG):
        t_long = C.mean_test(*C.items(new, ["cot_disguised_long", "extract_disguised", "ctl_cot_long", "ctl_extract"],
                                      lambda cd, ed, c, e: gap(cd, ed) - gap(c, e)))
        words = lambda c: int(np.median([r["output_words"] for by in new.values() for r in by[c].values()]))
        lines += ["", f"### Step-by-step rerun with a {C.LONG_CAP:,}-token cap", "",
                  "The first run's step-by-step replies were cut off more often with the look-alike replaced, and cut-offs "
                  "are scored wrong, which shrinks the penalty by itself. Both step-by-step conditions were sent again "
                  f"with a {C.LONG_CAP:,}-token cap (same prompts, seeds and settings).", "",
                  "| Step-by-step | cap | accuracy | cut off | median words |", "|---|---|---|---|---|"]
        for lab, c, cap in (("original", "ctl_cot", "3,000"), ("replaced", "cot_disguised", "3,000"),
                            ("original", "ctl_cot_long", f"{C.LONG_CAP:,}"),
                            ("replaced", "cot_disguised_long", f"{C.LONG_CAP:,}")):
            lines.append(f"| {lab} | {cap} | {C.pct_seeds(seed_means(new, c, acc))} | "
                         f"{np.mean(seed_means(new, c, lambda r: bool(r.get('cut_off')))):.1%} | {words(c)} |")
        lines += ["",
                  f"- Penalty, original look-alike: {C.fmt_test(C.paired(new, 'ctl_cot_long', 'ctl_extract'))}",
                  f"- Penalty, look-alike replaced: {C.fmt_test(C.paired(new, 'cot_disguised_long', 'extract_disguised'))}",
                  f"- **Change in the penalty, {C.LONG_CAP:,}-token cap:** {C.fmt_test(t_long)}",
                  f"  - {C.verdict(t_long, -1, what='the shrinking of the listing penalty')}",
                  f"- Step-by-step accuracy, replaced minus original: "
                  f"{C.fmt_test(C.paired(new, 'cot_disguised_long', 'ctl_cot_long'))}"]

    plt = C.plt_setup()
    series = ["Original look-alike", "Look-alike replaced"]
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    C.xp.grouped_hbars(ax, [p[0] for p in PROMPTS], series, vals_acc,
                       f"Accuracy (%); bars = mean of {len(new)} seeds, line = 95% CI, dots = seeds", chance=25)
    C.xp.legend(fig, ax, series, [C.BLUE, C.ORANGE])
    ax.set_title("H9: accuracy with the look-alike replaced", loc="left", pad=22)
    figs = [C.save(fig, FOLDER, "h9_accuracy", args.model)]

    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    labels = list(pick_rows)
    ys = list(range(len(labels)))[::-1]
    for y, lab in zip(ys, labels):
        left = 0.0
        for (role, name, color), f in zip(ROLES, pick_rows[lab]):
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
    ax.set_title("H9: which candidate is picked", loc="left", pad=22)
    figs.append(C.save(fig, FOLDER, "h9_picks", args.model))

    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    diffs = {"Listing penalty, original": t_gap_orig, "Listing penalty, replaced": t_gap_repl,
             "Change in the penalty": t_inter, "List-then-answer accuracy gain": t_ext}
    C.xp.diff_dots(ax, list(diffs), ["d"], {k: {"d": list(t["per_seed"].values())} for k, t in diffs.items()},
                   "Points; dots = seeds, line = 95% t-interval over seeds")
    ax.set_title("H9: the listing penalty with and without the look-alike", loc="left")
    figs.append(C.save(fig, FOLDER, "h9_penalty", args.model))

    concl = ["## Conclusion", "",
             "- Primary (does the listing penalty shrink?): " + C.verdict(t_inter, -1, what="the shrinking of the penalty"),
             "- Primary without step-by-step cut-offs: " + C.verdict(t_inter_nocut, -1, what="the shrinking of the penalty"),
             *([f"- Primary with a {C.LONG_CAP:,}-token step-by-step cap: "
                + C.verdict(t_long, -1, what="the shrinking of the penalty")] if t_long else []),
             "- List-then-answer accuracy: " + C.verdict(t_ext, +1, what="the accuracy gain"),
             "- H9 is supported if the penalty shrinks. If it shrinks to about zero, the look-alike's resemblance "
             "explains the whole listing penalty; if it shrinks only partly, something about listing hurts even "
             "without a look-alike."]
    C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, lines + [""] + concl, figs)


if __name__ == "__main__":
    C.cli(__doc__, NEW, analyze)
