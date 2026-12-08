"""H1: after listing, the model compares the lists line by line.

    python Listing_Hypothesis_Testing/H1_line_alignment/experiment.py analyze            # Stage A (stored replies)
    python Listing_Hypothesis_Testing/H1_line_alignment/experiment.py run \
        --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1                       # Stage B, then analyse

Stage A (stored extract_llm, cot, lists_named and direct replies, seeds 0-2): a conditional (choice) logit of
which candidate the model picked, with each candidate's positional line alignment with the source as the
variable of interest, holding its role, its size interactions and its TF-IDF similarity fixed.
Stage B (new requests, seeds 0-2): the model's own lists shown again in a second request with
  ctl_lists_named     the lines in the order the model wrote them (control)
  lists_shuffled      every story's lines in a random order
  lists_true_aligned  only the true match's lines reordered so line i is the counterpart of source line i
See README.md for the reasoning.
"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Listing_Hypothesis_Testing import common as C  # noqa: E402

np = C.np
FOLDER = "H1_line_alignment"
TITLE = "H1: the model compares lists line by line"
HYPOTHESIS = ("After listing, the model judges each candidate by how well its list lines up with the source list "
              "position by position. The look-alike, whose lines follow the source's order with one change, "
              "therefore wins; a candidate whose lines line up with the source's is picked more often, and "
              "breaking or creating that line-up changes what the model picks.")
NULL = ("Line position plays no part in the choice. With a candidate's role, size and surface similarity held "
        "fixed, its line alignment with the source does not change how often it is picked (alignment "
        "coefficient = 0), and reordering the lines of the lists the model reasons over leaves accuracy and the "
        "look-alike pick rate unchanged.")
NEW = ["ctl_extract", "ctl_lists_named", "lists_shuffled", "lists_true_aligned"]

ROLES = ["true_match", "lexical", "direction_flip", "label_swap"]
FEATURES = ["line alignment", "TF-IDF similarity", "is look-alike", "is direction flip", "is type swap",
            "look-alike x size", "direction flip x size", "type swap x size"]
STAGE_A = [("extract_llm", "List, then answer"), ("cot", "Step-by-step"),
           ("lists_named", "Step-by-step over own lists"), ("direct", "Direct answer")]
BINS = [("fully aligned (1.0)", lambda a: a >= 0.999), ("partly aligned", lambda a: 0.5 <= a < 0.999),
        ("mostly unaligned (< 0.5)", lambda a: a < 0.5)]


def candidate_features(qs):
    """{question id: array (4 candidates in letter order, features)} from the true relationships, which
    are stored in sentence order, i.e. the order a reader lists them in."""
    sim = C.tfidf_similarity(qs)
    out = {}
    for q in qs:
        size = q["n_edges"] - 3.5
        rows = []
        for c in sorted(q["candidates"], key=lambda c: c["label"]):
            d = [float(c["role"] == r) for r in ROLES[1:]]
            rows.append([C.positional_alignment(q["source"]["triples"], c["triples"]), sim[q["id"]][c["label"]],
                         *d, *(x * size for x in d)])
        out[q["id"]] = np.array(rows)
    return out


def choice_sets(by_seed, cond, feats, seeds=None):
    X, y, cl = [], [], []
    for s, by in sorted(by_seed.items()):
        if seeds is not None and s not in seeds:
            continue
        for i, r in by.get(cond, {}).items():
            if r["pred"] and r["pred"] in C.ev.LETTERS and i in feats:
                X.append(feats[i])
                y.append(C.ev.LETTERS.index(r["pred"]))
                cl.append(r["group"])
    return np.array(X), np.array(y), cl


def stage_a(args, qs):
    ref = C.ref_by_seed(args.ref_model, args.seed_list)
    if not C.has(ref, "extract_llm"):
        return [f"Stage A needs stored dev seed runs in {C.ref_path(args.ref_model, 0).parent}; none for this split."], [], (None, None)
    feats = candidate_features(qs)
    qm = {q["id"]: q for q in qs}
    lines = ["## Stage A: does line alignment predict the pick? (stored replies, no new requests)", "",
             f"Model: {args.ref_model}; seeds {', '.join(map(str, sorted(ref)))}; {len(qs)} dev questions per seed.", "",
             "Conditional logit of the chosen candidate (cluster-robust SEs over paraphrase groups, seeds pooled). "
             "The coefficient on *line alignment* is the change in log-odds of being picked when a candidate goes "
             "from no line aligned to all lines aligned, with its role, role x size and TF-IDF similarity fixed.", "",
             "| Condition | line-alignment coef. | 95% CI | p | per seed | choices |", "|---|---|---|---|---|---|"]
    fits = {}
    for cond, lab in STAGE_A:
        X, y, cl = choice_sets(ref, cond, feats)
        if len(y) < 40:
            continue
        b, se, p, V = C.clogit(X, y, cl)
        per = {}
        for s in sorted(ref):
            Xs, ys, cls = choice_sets(ref, cond, feats, {s})
            if len(ys) >= 40:
                per[s] = C.clogit(Xs, ys, cls)[0][0]
        fits[cond] = (b, se, p, V, per, X, y, cl)
        lines.append(f"| {lab} | {b[0]:+.2f} | {b[0] - 1.96 * se[0]:+.2f} to {b[0] + 1.96 * se[0]:+.2f} | {p[0]:.3g} | "
                     + ", ".join(f"{v:+.2f}" for v in per.values()) + f" | {len(y)} |")
    # Difference between list-then-answer and step-by-step: one stacked, fully interacted fit, so the
    # cluster-robust covariance between the two coefficients is accounted for.
    diff_line = None
    if "extract_llm" in fits and "cot" in fits:
        Xa, ya, ca = fits["extract_llm"][5:]
        Xb, yb, cb = fits["cot"][5:]
        k = Xa.shape[2]
        Xs = np.concatenate([np.concatenate([Xa, np.zeros_like(Xa)], 2), np.concatenate([np.zeros_like(Xb), Xb], 2)])
        b, se, p, V = C.clogit(Xs, np.concatenate([ya, yb]), list(ca) + list(cb))
        d = b[0] - b[k]
        sd = float(np.sqrt(V[0, 0] + V[k, k] - 2 * V[0, k]))
        pd = C.math.erfc(abs(d) / sd / C.math.sqrt(2))
        diff_line = (d, sd, pd)
        lines += ["", f"Difference, list-then-answer minus step-by-step: {d:+.2f} (95% CI {d - 1.96 * sd:+.2f} to "
                      f"{d + 1.96 * sd:+.2f}; p = {pd:.3g}). The hypothesis predicts a positive difference: line "
                      "alignment should matter more after listing than after free reasoning."]
    if "extract_llm" in fits:
        b, se, p = fits["extract_llm"][:3]
        lines += ["", "Full fit for list-then-answer:", "", "| feature | coef. | SE | p |", "|---|---|---|---|"]
        lines += [f"| {f} | {b[j]:+.2f} | {se[j]:.2f} | {p[j]:.3g} |" for j, f in enumerate(FEATURES)]

    # A model-free check: what would a reader that picks the candidate with the most aligned lines choose?
    picks = defaultdict(float)
    for q in qs:
        f = feats[q["id"]][:, 0]
        best = np.flatnonzero(f == f.max())
        for j in best:
            picks[sorted(q["candidates"], key=lambda c: c["label"])[j]["role"]] += 1 / len(best)
    lines += ["", "Model-free baseline, *pick the candidate whose lines align best with the source's* (ties split): "
              + ", ".join(f"{C.ROLE_NAME[r]} {picks[r] / len(qs) * 100:.1f}%" for r in ROLES)
              + ". If positional alignment were the model's rule, its picks would look like this."]

    # Descriptive: how often each condition picks the true match, by how well the true match's lines align.
    vals = {}
    counts = {}
    for lab_bin, test in BINS:
        ids = {q["id"] for q in qs if test(C.positional_alignment(q["source"]["triples"],
                                                                     next(c for c in q["candidates"] if c["role"] == "true_match")["triples"]))}
        counts[lab_bin] = len(ids)
        vals[lab_bin] = {}
        for cond, lab in STAGE_A[:3]:
            vals[lab_bin][lab] = [np.mean([by[cond][i]["correct"] for i in ids if i in by.get(cond, {})])
                                  if ids and by.get(cond) else None for by in ref.values()]
    lines += ["", "Share of questions where the true match is picked, by how well the true match's lines align with "
                  "the source's (questions per bin: " + ", ".join(f"{k}: {v}" for k, v in counts.items()) + "):", ""]
    for lab_bin, _ in BINS:
        lines.append(f"- {lab_bin}: " + "; ".join(f"{lab} {C.pct_seeds(vals[lab_bin][lab])}" for _, lab in STAGE_A[:3]))
    lines += ["", "Caveat: line alignment of the true match is higher in small stories, which are also easier; the "
                  "logit holds size fixed through the role x size terms, the bins above do not."]

    figs = []
    if fits:
        plt = C.plt_setup()
        fig, ax = plt.subplots(figsize=(6.2, 2.6))
        labs = [lab for cond, lab in STAGE_A if cond in fits]
        est = [fits[c][0][0] for c, _ in STAGE_A if c in fits]
        se = [fits[c][1][0] for c, _ in STAGE_A if c in fits]
        C.coef_plot(ax, labs, est, [e - 1.96 * s for e, s in zip(est, se)], [e + 1.96 * s for e, s in zip(est, se)],
                    "Line-alignment coefficient (log-odds of being picked, 0 = no effect); line = 95% CI",
                    colors=[C.GOLD, C.MAROON, C.GOLD_LIGHT, C.INK2][:len(labs)])
        ax.set_title("H1 Stage A: does a candidate's line alignment with the source predict the pick?", loc="left")
        figs.append(C.save(fig, FOLDER, "h1_stageA_alignment_coefficient", args.ref_model))

        fig, ax = plt.subplots(figsize=(6.2, 3.0))
        series = [lab for _, lab in STAGE_A[:3]]
        C.xp.grouped_hbars(ax, [f"{k} (n={counts[k]})" for k, _ in BINS], series,
                           {f"{k} (n={counts[k]})": vals[k] for k, _ in BINS},
                           f"True match picked (%); bars = mean of {len(ref)} seeds, line = 95% CI, dots = seeds",
                           chance=25)
        C.xp.legend(fig, ax, series, [C.MAROON, C.GOLD, C.GOLD_LIGHT])
        ax.set_title("H1 Stage A: true match picked, by its line alignment with the source", loc="left", pad=22)
        figs.append(C.save(fig, FOLDER, "h1_stageA_by_alignment", args.ref_model))
    primary = None
    if "extract_llm" in fits:
        b, se, p = fits["extract_llm"][:3]
        primary = {"diff": float(b[0]), "p": float(p[0]), "per_seed": fits["extract_llm"][4]}
    return lines, figs, (primary, diff_line)


def stage_b(args):
    new = C.new_by_seed(args.model, args.seed_list)
    if not C.has(new, "ctl_lists_named", "lists_shuffled", "lists_true_aligned"):
        return ["## Stage B: reordering the lists (not run yet)", "",
                "Run `experiment.py run --model <model> --base-url <server>` to send the requests "
                f"({len(NEW)} conditions x {len(args.seed_list)} seeds)."], [], None
    la = lambda r: r["picked_role"] == "lexical"
    manip = lambda a, b: a.get("manipulated")
    t = {"shuf_la": C.paired(new, "lists_shuffled", "ctl_lists_named", la, manip),
         "shuf_acc": C.paired(new, "lists_shuffled", "ctl_lists_named", keep=manip),
         "align_acc": C.paired(new, "lists_true_aligned", "ctl_lists_named", keep=manip),
         "align_la": C.paired(new, "lists_true_aligned", "ctl_lists_named", la, manip)}
    conds = [("ctl_lists_named", "Lists as the model wrote them (control)"),
             ("lists_shuffled", "Every list's lines shuffled"),
             ("lists_true_aligned", "True match's lines aligned to the source")]
    lines = ["## Stage B: reordering the lines of the model's own lists (new requests)", "",
             f"Model: {args.model}; seeds {', '.join(map(str, sorted(new)))}. Each seed's lists come from that seed's "
             "ctl_extract reply; the three conditions show the same lines, in different orders, in the same "
             "second-request prompt (relmap's lists_named wording).", "",
             "Manipulation check (mean over seeds):", "",
             "| Condition | true match's lines aligned | look-alike's lines aligned | order changed |",
             "|---|---|---|---|"]
    for c, lab in conds:
        rows = [r for by in new.values() for r in by[c].values() if "align_tm" in r]
        if rows:
            lines.append(f"| {lab} | {np.mean([r['align_tm'] for r in rows]) * 100:.1f}% | "
                         f"{np.mean([r['align_la'] for r in rows]) * 100:.1f}% | "
                         f"{np.mean([bool(r.get('manipulated')) for r in rows]) * 100:.0f}% |")
    acc = {lab: {"Accuracy": [np.mean([r["correct"] for r in by[c].values()]) for by in new.values()],
                 "Picked the look-alike": [np.mean([la(r) for r in by[c].values()]) for by in new.values()]}
           for c, lab in conds}
    lines += ["", "Accuracy and look-alike picks (all questions):", ""]
    lines += [f"- {lab}: accuracy {C.pct_seeds(v['Accuracy'])}; look-alike {C.pct_seeds(v['Picked the look-alike'])}"
              for lab, v in acc.items()]
    lines += ["", "Paired effects (only questions whose order the manipulation actually changed):", "",
              f"- Shuffled minus control, look-alike picks: {C.fmt_test(t['shuf_la'])}",
              f"  - {C.verdict(t['shuf_la'], -1, what='the drop in look-alike picks')}",
              f"- Shuffled minus control, accuracy: {C.fmt_test(t['shuf_acc'])}",
              f"  - {C.verdict(t['shuf_acc'], +1, what='the gain in accuracy')} (H1 predicts a gain: shuffling "
              "breaks the look-alike's line-up with the source.)",
              f"- True match aligned minus control, accuracy: {C.fmt_test(t['align_acc'])}",
              f"  - {C.verdict(t['align_acc'], +1, what='the gain in accuracy')}",
              f"- True match aligned minus control, look-alike picks: {C.fmt_test(t['align_la'])}"]
    plt = C.plt_setup()
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    C.xp.grouped_hbars(ax, [lab for _, lab in conds], ["Accuracy", "Picked the look-alike"], acc,
                       f"% of questions; bars = mean of {len(new)} seeds, line = 95% CI, dots = seeds", chance=25)
    C.xp.legend(fig, ax, ["Accuracy", "Picked the look-alike"], [C.MAROON, C.GOLD])
    ax.set_title("H1 Stage B: same lists, different line order", loc="left", pad=22)
    figs = [C.save(fig, FOLDER, "h1_stageB_reordering", args.model)]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    C.xp.diff_dots(ax, ["Shuffled: look-alike picks", "Shuffled: accuracy", "True match aligned: accuracy",
                        "True match aligned: look-alike picks"], ["d"],
                   {"Shuffled: look-alike picks": {"d": list(t["shuf_la"]["per_seed"].values())},
                    "Shuffled: accuracy": {"d": list(t["shuf_acc"]["per_seed"].values())},
                    "True match aligned: accuracy": {"d": list(t["align_acc"]["per_seed"].values())},
                    "True match aligned: look-alike picks": {"d": list(t["align_la"]["per_seed"].values())}},
                   "Manipulation minus control (points); dots = seeds, line = 95% t-interval over seeds")
    ax.set_title("H1 Stage B: paired effects per seed", loc="left")
    figs.append(C.save(fig, FOLDER, "h1_stageB_paired", args.model))
    return lines, figs, t


def analyze(args):
    qs = C.questions(args.split)
    la, fa, (primary, diff_line) = stage_a(args, qs)
    lb, fb, t = stage_b(args)
    concl = ["## Conclusion", ""]
    if primary:
        concl.append("- Stage A (association): " + C.verdict(primary, +1, what="the line-alignment coefficient"))
    if diff_line:
        d, sd, pd = diff_line
        concl.append(f"- Stage A, listing vs step-by-step: difference {d:+.2f}, p = {pd:.3g} "
                     + ("(alignment matters more after listing)." if pd < C.ALPHA and d > 0 else
                        "(no reliable difference)." if pd >= C.ALPHA else "(alignment matters less after listing)."))
    if t:
        concl.append("- Stage B (causal), shuffling, look-alike picks: "
                     + C.verdict(t["shuf_la"], -1, what="the drop in look-alike picks"))
        concl.append("- Stage B (causal), shuffling, accuracy: " + C.verdict(t["shuf_acc"], +1, what="the gain"))
        concl.append("- Stage B (causal), aligning the true match: " + C.verdict(t["align_acc"], +1, what="the gain"))
        concl.append("- H1 is supported only if Stage B rejects H0 in the predicted direction; Stage A alone shows "
                     "association, not cause.")
    C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, la + [""] + lb + [""] + concl, fa + fb)


if __name__ == "__main__":
    C.cli(__doc__, NEW, analyze)
