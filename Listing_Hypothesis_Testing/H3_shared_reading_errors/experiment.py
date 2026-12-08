"""H3: the source and the look-alike share reading mistakes, so the model's own lists make the look-alike fit.

    python Listing_Hypothesis_Testing/H3_shared_reading_errors/experiment.py analyze

Stored replies only (no new requests): every list-then-answer reply of every stored seed (0-2) is parsed,
code checks which candidates the model's own lists make analogous to its own source list, and the model's
answer is cross-tabulated against that. Run for the main model and, when its seed runs exist, for Qwen3 4B,
whose reading is much worse (a built-in replication with more reading errors).
See README.md for the reasoning.
"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Listing_Hypothesis_Testing import common as C  # noqa: E402
from relmap import graphs  # noqa: E402
from relmap.verify import to_graph  # noqa: E402

np = C.np
FOLDER = "H3_shared_reading_errors"
TITLE = "H3: shared reading mistakes make the look-alike fit"
HYPOTHESIS = ("The look-alike reuses the source's sentence templates, so a reading mistake in the source (above "
              "all a reversed passive-style sentence) is repeated in the look-alike. The model's own lists then make "
              "the look-alike, not the true match, analogous to the source, and the model picks it because its lists "
              "say so.")
NULL = ("Whether the model's own lists make the look-alike fit has no bearing on whether the model picks it: the "
        "look-alike pick rate is the same when the lists fit the look-alike only as when they fit no candidate.")
NEW = []
OTHER_MODELS = ["qwen3-4b-instruct-2507"]
CATS = [("tm", "Lists fit the true match only"), ("la", "Lists fit the look-alike only"),
        ("other", "Lists fit another distractor only"), ("none", "Lists fit no candidate"),
        ("several", "Lists fit several candidates")]
PICKS = [("true_match", "true match", C.GOLD_LIGHT), ("lexical", "look-alike", C.GOLD),
         ("direction_flip", "direction flip", C.MAROON), ("label_swap", "type swap", "#8f8d86"),
         (None, "no answer", "#d9d8d4")]


def graph(triples):
    ts = [list(t) for t in {tuple(t) for t in triples}]
    return to_graph(ts) if ts else None


def fitting(stories, q):
    """Roles of the candidates whose model-written list is analogous to the model-written source list."""
    src = graph(stories["source"])
    out = []
    for c in q["candidates"]:
        g = graph(stories[c["label"]])
        if src and g and graphs.matches(src, g):
            out.append(c["role"])
    return out


def misreads(gold, pred):
    p = {tuple(t) for t in pred}
    out = set()
    for h, r, t in gold:
        if (h, r, t) in p:
            continue
        if (t, r, h) in p:
            out.add((h, r, t, "reversed"))
        elif any({ph, pt} == {h, t} for ph, _, pt in p):
            out.add((h, r, t, "type"))
        else:
            out.add((h, r, t, "missing"))
    return out


def classify(model, seeds, qs):
    """[(seed, group, category, picked role, shared misread)] for every parsed list-then-answer reply."""
    qm = {q["id"]: q for q in qs}
    out = []
    for s, by in C.ref_by_seed(model, seeds).items():
        for i, r in by.get("extract_llm", {}).items():
            q = qm.get(i)
            stories = C.ev.parse_extraction(r["response"]) if q else None
            if not stories:
                continue
            f = fitting(stories, q)
            cat = ("several" if len(f) > 1 else "none" if not f else
                   {"true_match": "tm", "lexical": "la"}.get(f[0], "other"))
            la = next(c for c in q["candidates"] if c["role"] == "lexical")
            shared = bool(misreads(q["source"]["triples"], stories["source"]) & misreads(la["triples"], stories[la["label"]]))
            out.append((s, q["paraphrase_group"], cat, r["picked_role"], shared))
    return out


def summarise(model, rows):
    seeds = sorted({s for s, *_ in rows})
    lines = [f"### {model}", "", f"Seeds {', '.join(map(str, seeds))}; {len(rows)} parsed replies.", "",
             "| What the model's own lists support | replies | picked look-alike | picked true match | "
             "replies with a shared misread |", "|---|---|---|---|---|"]
    rate = {}
    for key, lab in CATS:
        sub = [x for x in rows if x[2] == key]
        if not sub:
            continue
        per = lambda pred: [np.mean([pred(x) for x in sub if x[0] == s]) if [x for x in sub if x[0] == s] else None
                            for s in seeds]
        rate[lab] = per(lambda x: x[3] == "lexical")
        lines.append(f"| {lab} | {len(sub)} | {C.pct_seeds(rate[lab])} | {C.pct_seeds(per(lambda x: x[3] == 'true_match'))} | "
                     f"{np.mean([x[4] for x in sub]) * 100:.0f}% |")
    la_pick = lambda key: [(g, float(p == "lexical")) for s, g, c, p, _ in rows if c == key]
    t_none = C.contrast(la_pick("la"), la_pick("none"))
    t_tm = C.contrast(la_pick("la"), la_pick("tm"))
    for t, key in ((t_none, "none"), (t_tm, "tm")):
        if t:
            t["per_seed"] = {}
            for s in seeds:
                a = [p == "lexical" for ss, g, c, p, _ in rows if ss == s and c == "la"]
                b = [p == "lexical" for ss, g, c, p, _ in rows if ss == s and c == key]
                if a and b:
                    t["per_seed"][s] = np.mean(a) - np.mean(b)
    # Share of all look-alike picks that happen when the lists fit the look-alike only
    by_g = defaultdict(lambda: [0.0, 0.0])
    for s, g, c, p, _ in rows:
        if p == "lexical":
            by_g[g][1] += 1
            by_g[g][0] += c == "la"
    A = np.array([a for a, _ in by_g.values()])
    B = np.array([b for _, b in by_g.values()])
    share = A.sum() / B.sum() if B.sum() else float("nan")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(A), size=(5000, len(A)))
    boot = A[idx].sum(1) / np.maximum(B[idx].sum(1), 1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    lines += ["",
              f"- Look-alike pick rate, lists fit the look-alike only minus lists fit no candidate (primary): {C.fmt_test(t_none)}",
              f"  - {C.verdict(t_none, +1, what='the difference')}",
              f"- Same, minus lists fit the true match only: {C.fmt_test(t_tm)}",
              f"- Share of all look-alike picks that come from replies whose lists fit the look-alike only: "
              f"{share * 100:.1f}% (95% CI {lo * 100:.1f} to {hi * 100:.1f}). This bounds how much of the look-alike's "
              "pull H3 can explain."]
    return lines, rate, t_none, share


def stacked(ax, rows, title):
    labels, fracs, ns = [], [], []
    for key, lab in CATS:
        sub = [x for x in rows if x[2] == key]
        if not sub:
            continue
        labels.append(lab)
        ns.append(len(sub))
        fracs.append([np.mean([x[3] == role for x in sub]) for role, *_ in PICKS])
    ys = list(range(len(labels)))[::-1]
    for y, fr, n in zip(ys, fracs, ns):
        left = 0
        for (role, name, color), f in zip(PICKS, fr):
            ax.barh(y, f * 100, left=left, color=color, edgecolor="white", linewidth=0.8, height=0.7)
            if f >= 0.08:
                ax.text(left + f * 50, y, f"{f * 100:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if color not in ("#d9d8d4",) else C.INK)
            left += f * 100
        ax.text(101, y, f"n={n}", va="center", fontsize=6.5, color=C.INK2)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Share of replies (%) by the candidate the model picked; seeds pooled")
    ax.set_title(title, loc="left", pad=22)
    C.xp.style(ax)
    import matplotlib.pyplot as plt
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for *_, c in PICKS]
    ax.legend(handles, [n for _, n, _ in PICKS], loc="lower left", bbox_to_anchor=(0, 1.01), ncol=5, frameon=False,
              fontsize=7, handlelength=1.2)


def analyze(args):
    qs = C.questions(args.split)
    models = [args.ref_model] + [m for m in OTHER_MODELS if m != args.ref_model and C.ref_path(m, 0).exists()]
    body = ["## Test (stored replies, no new requests)", "",
            "For every stored list-then-answer reply, code matches the model's own lists exactly as relmap's "
            "extract_code does, but records every candidate that fits rather than only a unique one. A *shared "
            "misread* is a relationship that the source and the look-alike both contain (same names, same type, "
            "same direction) and that the model misread the same way in both lists.", ""]
    figs, rates, verdicts = [], {}, []
    plt = C.plt_setup()
    for m in models:
        rows = classify(m, args.seed_list, qs)
        if not rows:
            body += [f"### {m}", "", "No stored list-then-answer replies found.", ""]
            continue
        lines, rate, t, share = summarise(m, rows)
        body += lines + [""]
        rates[m] = rate
        verdicts.append((m, t, share))
        fig, ax = plt.subplots(figsize=(6.6, 2.8))
        stacked(ax, rows, f"H3: what the model picks, by what its own lists support ({m})")
        figs.append(C.save(fig, FOLDER, "h3_picks_by_list_support", m))
    if rates:
        labels = [lab for _, lab in CATS if any(lab in r for r in rates.values())]
        fig, ax = plt.subplots(figsize=(6.2, 3.0))
        vals = {lab: {m: rates[m].get(lab, []) for m in rates} for lab in labels}
        C.xp.grouped_hbars(ax, labels, list(rates), vals,
                           "Picked the look-alike (%); bars = mean of seeds, line = 95% CI, dots = seeds")
        C.xp.legend(fig, ax, list(rates), [C.MAROON, C.GOLD, C.GOLD_LIGHT][:len(rates)])
        ax.set_title("H3: look-alike picks, by what the model's own lists support", loc="left", pad=22)
        figs.append(C.save(fig, FOLDER, "h3_lookalike_rate", args.ref_model))
    concl = ["## Conclusion", ""]
    for m, t, share in verdicts:
        concl.append(f"- {m}: {C.verdict(t, +1, what='the difference')} Look-alike picks explained by lists that fit "
                     f"the look-alike: {share * 100:.0f}%.")
    concl += ["- Rejecting H0 shows that the model follows its lists when they point to the look-alike. H3 is a "
              "main cause of the look-alike's pull only if that share is also large; a small share means most "
              "look-alike picks happen even when the lists do not support it, which points to H1, H2 or H4."]
    C.write_report(FOLDER, args.ref_model, TITLE, HYPOTHESIS, NULL, body + concl, figs)


if __name__ == "__main__":
    C.cli(__doc__, NEW, analyze)
