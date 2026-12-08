"""H8: by the time the model answers, the source list is too far back in the reply.

    python Listing_Hypothesis_Testing/H8_source_distance/experiment.py analyze           # Stage A (stored replies)
    python Listing_Hypothesis_Testing/H8_source_distance/experiment.py run \
        --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1                       # Stage B, then analyse

Stage A (stored list-then-answer replies, seeds 0-2): logistic regression of correctness on the number of
words between the end of the source list and the answer line, holding story size fixed.
Stage B (new requests, seeds 0-2): the source list moved next to the answer:
  ctl_extract           Source, A, B, C, D, then the answer (relmap's wording)
  extract_source_last   A, B, C, D, Source, then the answer
  extract_repeat        Source, A, B, C, D, the source list copied again, then the answer
See README.md for the reasoning.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Listing_Hypothesis_Testing import common as C  # noqa: E402

np = C.np
FOLDER = "H8_source_distance"
TITLE = "H8: the source list is too far from the answer"
HYPOTHESIS = ("The model answers worse after listing because, by the time it writes the letter, the source list is "
              "hundreds of words back. Replies with more text between the source list and the answer should be "
              "less accurate, and moving the source list next to the answer should raise accuracy.")
NULL = ("Distance does not matter: with story size held fixed, accuracy does not fall as the distance between the "
        "source list and the answer grows, and placing the source list last or repeating it before the answer leaves "
        "accuracy unchanged.")
NEW = ["ctl_extract", "extract_source_last", "extract_repeat"]
TERCILES = ["shortest third", "middle third", "longest third"]


def design(rows):
    """X = [log(1 + words), intercept, 3, 4 and 5 relationships], y, clusters."""
    X, y, yla, cl = [], [], [], []
    for r, d in rows:
        X.append([np.log1p(d), 1.0] + [float(r["n_edges"] == k) for k in (3, 4, 5)])
        y.append(float(r["correct"]))
        yla.append(float(r["picked_role"] == "lexical"))
        cl.append(r["group"])
    return np.array(X), np.array(y), np.array(yla), cl


def stage_a(args):
    ref = C.ref_by_seed(args.ref_model, args.seed_list)
    if not C.has(ref, "extract_llm"):
        return [f"Stage A needs stored extract_llm replies for {args.ref_model}."], [], None
    seeds = sorted(ref)
    rows = {s: [(r, C.reply_layout(r["response"])["source_distance_words"]) for r in ref[s]["extract_llm"].values()]
            for s in seeds}
    rows = {s: [(r, d) for r, d in v if d is not None] for s, v in rows.items()}
    X, y, yla, cl = design([x for s in seeds for x in rows[s]])
    b, se, p, _ = C.logit(X, y, cl)
    bl, sel, pl, _ = C.logit(X, yla, cl)
    per = {}
    for s in seeds:
        Xs, ys, _, cls = design(rows[s])
        per[s] = C.logit(Xs, ys, cls)[0][0]
    t = {"diff": float(b[0]), "p": float(p[0]), "per_seed": per}
    # Accuracy by distance tercile, terciles taken within each story size
    vals = {lab: {"Accuracy": [], "Picked the look-alike": []} for lab in TERCILES}
    for s in seeds:
        groups = {lab: [] for lab in TERCILES}
        for k in (2, 3, 4, 5):
            sub = sorted([(d, r) for r, d in rows[s] if r["n_edges"] == k], key=lambda x: x[0])
            for j, (d, r) in enumerate(sub):
                groups[TERCILES[min(2, 3 * j // max(len(sub), 1))]].append(r)
        for lab in TERCILES:
            vals[lab]["Accuracy"].append(np.mean([r["correct"] for r in groups[lab]]) if groups[lab] else None)
            vals[lab]["Picked the look-alike"].append(np.mean([r["picked_role"] == "lexical" for r in groups[lab]])
                                                      if groups[lab] else None)
    dists = [d for s in seeds for _, d in rows[s]]
    lines = ["## Stage A: does a longer gap between the source list and the answer go with more errors? (stored replies)", "",
             f"Model: {args.ref_model}; seeds {', '.join(map(str, seeds))}; {len(dists)} replies with a readable source list. "
             f"Words between the source list and the answer: median {np.median(dists):.0f}, "
             f"interquartile range {np.percentile(dists, 25):.0f}-{np.percentile(dists, 75):.0f}.", "",
             "Logistic regression, seeds pooled, cluster-robust SEs over paraphrase groups, story size as fixed effects:", "",
             f"- Correct ~ log(1 + words): {b[0]:+.3f} per log-word (95% CI {b[0] - 1.96 * se[0]:+.3f} to "
             f"{b[0] + 1.96 * se[0]:+.3f}; p = {p[0]:.3g}); per seed " + ", ".join(f"{v:+.3f}" for v in per.values()),
             f"  - {C.verdict(t, -1, what='the distance slope')}",
             f"- Picked the look-alike ~ log(1 + words): {bl[0]:+.3f} (p = {pl[0]:.3g})",
             "- Low power: list-then-answer is right on only about one question in ten, so this slope is estimated "
             "from few correct replies. Distance also tracks how much the model wrote, which may reflect how hard "
             "it found the question. Stage B manipulates distance directly."]
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    series = ["Accuracy", "Picked the look-alike"]
    C.xp.grouped_hbars(ax, [f"Gap: {lab}" for lab in TERCILES], series, {f"Gap: {k}": v for k, v in vals.items()},
                       f"% of replies (terciles within each story size); bars = mean of {len(seeds)} seeds, dots = seeds",
                       chance=25)
    C.xp.legend(fig, ax, series, [C.MAROON, C.GOLD])
    ax.set_title("H8 Stage A: accuracy by words between the source list and the answer", loc="left", pad=22)
    return lines, [C.save(fig, FOLDER, "h8_stageA_by_distance", args.ref_model)], t


def stage_b(args):
    new = C.new_by_seed(args.model, args.seed_list)
    if not C.has(new, *NEW):
        return ["## Stage B: moving the source list next to the answer (not run yet)", "",
                "Run `experiment.py run --model <model> --base-url <server>`."], [], None
    la = lambda r: r["picked_role"] == "lexical"
    t = {c: C.paired(new, c, "ctl_extract") for c in NEW[1:]}
    tl = {c: C.paired(new, c, "ctl_extract", la) for c in NEW[1:]}
    conds = [("ctl_extract", "Source listed first (control)"), ("extract_source_last", "Source listed last"),
             ("extract_repeat", "Source list repeated before the answer")]
    dist = {c: [r.get("source_distance_words") for by in new.values() for r in by[c].values()
                if r.get("source_distance_words") is not None] for c, _ in conds}
    vals = {lab: {"Accuracy": [np.mean([r["correct"] for r in by[c].values()]) for by in new.values()],
                  "Picked the look-alike": [np.mean([la(r) for r in by[c].values()]) for by in new.values()]}
            for c, lab in conds}
    lines = ["## Stage B: moving the source list next to the answer (new requests)", "",
             f"Model: {args.model}; seeds {', '.join(map(str, sorted(new)))}.", "",
             "Manipulation check, median words between the (last) source list and the answer: "
             + ", ".join(f"{lab} {np.median(dist[c]):.0f}" for c, lab in conds if dist[c]) + ".", ""]
    lines += [f"- {lab}: accuracy {C.pct_seeds(v['Accuracy'])}; look-alike {C.pct_seeds(v['Picked the look-alike'])}"
              for lab, v in vals.items()]
    lines += ["", f"- Source last minus control, accuracy (primary): {C.fmt_test(t['extract_source_last'])}",
              f"  - {C.verdict(t['extract_source_last'], +1, what='the accuracy gain')}",
              f"- Source repeated minus control, accuracy: {C.fmt_test(t['extract_repeat'])}",
              f"  - {C.verdict(t['extract_repeat'], +1, what='the accuracy gain')}",
              f"- Look-alike picks: source last {C.fmt_test(tl['extract_source_last'])}; repeated "
              f"{C.fmt_test(tl['extract_repeat'])}",
              "- Neither change touches the order of lines within a list, so an effect here is not an H1 effect."]
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    series = ["Accuracy", "Picked the look-alike"]
    C.xp.grouped_hbars(ax, [lab for _, lab in conds], series, vals,
                       f"% of questions; bars = mean of {len(new)} seeds, line = 95% CI, dots = seeds", chance=25)
    C.xp.legend(fig, ax, series, [C.MAROON, C.GOLD])
    ax.set_title("H8 Stage B: does bringing the source list next to the answer help?", loc="left", pad=22)
    return lines, [C.save(fig, FOLDER, "h8_stageB_source_position", args.model)], t["extract_source_last"]


def analyze(args):
    la, fa, ta = stage_a(args)
    lb, fb, tb = stage_b(args)
    concl = ["## Conclusion", "", "- Stage A (association, low power): " + C.verdict(ta, -1, what="the distance slope")]
    if tb:
        concl.append("- Stage B (causal): " + C.verdict(tb, +1, what="the accuracy gain"))
    concl.append("- H8 is supported if Stage B rejects H0 with a gain; Stage A alone cannot separate distance from "
                 "how much the model chose to write.")
    C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, la + [""] + lb + [""] + concl, fa + fb)


if __name__ == "__main__":
    C.cli(__doc__, NEW, analyze)
