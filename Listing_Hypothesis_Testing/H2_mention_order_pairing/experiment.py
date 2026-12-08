"""H2: the model pairs characters by name or by the order they are mentioned, not by role.

    python Listing_Hypothesis_Testing/H2_mention_order_pairing/experiment.py analyze     # Stage A (stored replies)
    python Listing_Hypothesis_Testing/H2_mention_order_pairing/experiment.py run \
        --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1                       # Stage B, then analyse

Stage A (stored map_llm replies, seeds 0-2): the character pairings the model wrote, compared with the
mention-order pairing (k-th character mentioned in the source <-> k-th in the candidate), the correct
pairing and a random pairing.
Stage B (new requests, seeds 0-2): a 2 x 2 design on list-then-answer:
  names          original (ctl_extract)            | neutral X-names (ctl_extract_neutral)
  look-alike     as generated                      | rewritten in the other voice (extract_voiceswap[_neutral])
The voice swap changes which character the look-alike mentions first in each sentence, and nothing else
about it: same sentences in the same order, same names, same relationships, so the same correct lists.
See README.md for the reasoning.
"""
import sys
from math import factorial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Listing_Hypothesis_Testing import common as C  # noqa: E402

np = C.np
FOLDER = "H2_mention_order_pairing"
TITLE = "H2: the model pairs characters by mention order, not by role"
HYPOTHESIS = ("When the model matches stories it pairs characters by surface position (the same name, or the "
              "same place in the order of first mention) rather than by the role each plays. The look-alike, "
              "which keeps the source's names and sentence order, gets an almost-correct pairing for free, so "
              "changing the order in which the look-alike mentions its characters should weaken its pull.")
NULL = ("Surface position does not drive the pairing: the model writes the mention-order pairing no more often "
        "than a random pairing when that pairing is wrong, and changing the look-alike's first-mention order "
        "(with names neutralised) leaves the rate at which the look-alike is picked unchanged.")
NEW = ["ctl_extract", "ctl_extract_neutral", "extract_voiceswap", "extract_voiceswap_neutral"]
ROLES = [("true_match", "True match"), ("lexical", "Look-alike"), ("direction_flip", "Direction flip"),
         ("label_swap", "Type swap")]


def complete(m, q):
    return m if m and all(s in m for s in q["source"]["entities"]) else None


def stage_a(args, qs):
    ref = C.ref_by_seed(args.ref_model, args.seed_list)
    if not C.has(ref, "map_llm"):
        return [f"Stage A needs stored map_llm replies for {args.ref_model}; none found."], [], None
    qm = {q["id"]: q for q in qs}
    # per seed and role: [is mention order, is correct, chance of a random pairing matching mention order]
    stats = {s: {r: [] for r, _ in ROLES} for s in ref}
    tm_items = []   # true match where mention order is NOT a correct pairing: value 1 if the model wrote it
    tm_excess = []  # same items: wrote mention order minus chance
    tm_vs_gold = []  # same items: wrote mention order minus wrote the correct pairing
    for s, by in ref.items():
        for i, row in by["map_llm"].items():
            q = qm.get(i)
            if not q:
                continue
            maps = C.ev.parse_mapping(row["response"], q)
            if not maps:
                continue
            for c in q["candidates"]:
                m = complete(maps.get(c["label"]), q)
                mo = C.mention_pairing(q["source"], c)
                if m is None or mo is None:
                    continue
                chance = 1 / factorial(len(mo))
                correct = c["role"] == "true_match" and m in q["gold_mappings"]
                same_name = all(m.get(n) == n for n in q["source"]["entities"])
                stats[s][c["role"]].append((m == mo, correct, chance, mo in q["gold_mappings"], same_name,
                                            mo == {n: n for n in q["source"]["entities"]}))
                if c["role"] == "true_match" and mo not in q["gold_mappings"]:
                    tm_items.append((s, q["paraphrase_group"], float(m == mo)))
                    tm_excess.append((q["paraphrase_group"], float(m == mo) - chance))
                    tm_vs_gold.append((q["paraphrase_group"], float(m == mo) - float(correct)))
    t_excess = C.mean_test(tm_excess)
    t_vs = C.mean_test(tm_vs_gold)

    def per_seed(s, role, k, cond=None):
        xs = [x[k] for x in stats[s][role] if cond is None or cond(x)]
        return float(np.mean(xs)) if xs else None

    mo_wrong = lambda x: not x[3]   # the mention-order pairing is not a correct pairing
    if t_excess:
        t_excess["per_seed"] = {}
        for s in ref:
            a, b = per_seed(s, "true_match", 0, mo_wrong), per_seed(s, "true_match", 2, mo_wrong)
            if a is not None and b is not None:
                t_excess["per_seed"][s] = a - b
    lines = ["## Stage A: which pairing does the model write? (stored map_llm replies, no new requests)", "",
             f"Model: {args.ref_model}; seeds {', '.join(map(str, sorted(ref)))}. For each candidate the model paired "
             "every source character with one candidate character (map condition). Only complete pairings are used.", "",
             "| Candidate | pairings | = mention-order pairing | chance for a random pairing | = a correct pairing |",
             "|---|---|---|---|---|"]
    vals = {}
    for role, lab in ROLES:
        allv = [x for s in ref for x in stats[s][role]]
        if not allv:
            continue
        mo = [per_seed(s, role, 0) for s in ref]
        ch = [per_seed(s, role, 2) for s in ref]
        lines.append(f"| {lab} | {len(allv)} | {C.pct_seeds(mo)} | {C.pct_seeds(ch)} | "
                     + (C.pct_seeds([per_seed(s, role, 1) for s in ref]) if role == "true_match" else "-") + " |")
        vals[lab] = {"Pairing = mention order": mo, "Random pairing (chance)": ch}
    tm_wrong = [per_seed(s, "true_match", 0, mo_wrong) for s in ref]
    tm_gold = [per_seed(s, "true_match", 1, mo_wrong) for s in ref]
    vals["True match, mention order wrong"] = {"Pairing = mention order": tm_wrong,
                                               "Random pairing (chance)": [per_seed(s, "true_match", 2, mo_wrong) for s in ref],
                                               "Pairing correct": tm_gold}
    la_all = [x for s in ref for x in stats[s]["lexical"]]
    if la_all:
        lines += ["", f"Look-alike: its mention-order pairing is the same-name pairing in "
                      f"{np.mean([x[5] for x in la_all]) * 100:.0f}% of these pairings (a rewired first sentence can "
                      f"change the mention order); the model wrote the same-name pairing in "
                      f"{C.pct_seeds([per_seed(s, 'lexical', 4) for s in ref])}."]
    lines += ["",
              "Decisive items: true-match candidates whose mention-order pairing is *not* a correct pairing "
              f"({len(tm_items)} pairings over all seeds). Here, writing the mention-order pairing can only come from "
              "a surface heuristic.", "",
              f"- Wrote the mention-order pairing: {C.pct_seeds(tm_wrong)}; wrote a correct pairing: {C.pct_seeds(tm_gold)}.",
              f"- Mention-order pairing minus chance: {C.fmt_test(t_excess, pkey='p_boot')}",
              f"  - {C.verdict(t_excess, +1, pkey='p_boot', what='the excess over chance')}",
              f"- Mention-order pairing minus correct pairing: {C.fmt_test(t_vs)}"]
    plt = C.plt_setup()
    labels = ["True match, mention order wrong"] + [lab for _, lab in ROLES if lab in vals]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    series = ["Pairing = mention order", "Random pairing (chance)", "Pairing correct"]
    C.xp.grouped_hbars(ax, labels, series, vals,
                       f"% of the model's pairings for that candidate; bars = mean of {len(ref)} seeds, dots = seeds")
    C.xp.legend(fig, ax, series, [C.MAROON, C.GOLD, C.GOLD_LIGHT])
    ax.set_title("H2 Stage A: does the model pair characters by mention order?", loc="left", pad=22)
    figs = [C.save(fig, FOLDER, "h2_stageA_pairings", args.ref_model)]
    return lines, figs, t_excess


def manipulation_check(qs):
    """How much the voice swap changes the look-alike: first-mention order, surface similarity."""
    sim0 = C.tfidf_similarity(qs)
    swapped = [C.voiceswap_question(q) for q in qs]
    sim1 = C.tfidf_similarity(swapped)
    changed, still_identity_before, still_identity_after = 0, 0, 0
    for q, w in zip(qs, swapped):
        la0 = next(c for c in q["candidates"] if c["role"] == "lexical")
        la1 = next(c for c in w["candidates"] if c["role"] == "lexical")
        changed += la0["text"] != la1["text"]
        ident = lambda c: C.mention_pairing(q["source"], c) == {n: n for n in q["source"]["entities"]}
        still_identity_before += ident(la0)
        still_identity_after += ident(la1)
    lab = lambda q: next(c["label"] for c in q["candidates"] if c["role"] == "lexical")
    s0 = np.mean([sim0[q["id"]][lab(q)] for q in qs])
    s1 = np.mean([sim1[q["id"]][lab(q)] for q in qs])
    return [f"- Look-alike text changed in {changed}/{len(qs)} questions.",
            f"- Mention-order pairing of the look-alike equals the same-name pairing in {still_identity_before}/{len(qs)} "
            f"questions before the swap and {still_identity_after}/{len(qs)} after.",
            f"- TF-IDF similarity of the look-alike to the source: {s0:.3f} before, {s1:.3f} after (the swap also "
            "lowers word overlap; see README, limitations)."]


def stage_b(args, qs):
    new = C.new_by_seed(args.model, args.seed_list)
    cells = [("ctl_extract", "Original names", "Look-alike as generated"),
             ("extract_voiceswap", "Original names", "Look-alike in the other voice"),
             ("ctl_extract_neutral", "Neutral names (X1, X2, ...)", "Look-alike as generated"),
             ("extract_voiceswap_neutral", "Neutral names (X1, X2, ...)", "Look-alike in the other voice")]
    if not C.has(new, *[c for c, *_ in cells]):
        return ["## Stage B: changing the look-alike's mention order (not run yet)", "",
                "Run `experiment.py run --model <model> --base-url <server>`."], [], None
    la = lambda r: r["picked_role"] == "lexical"
    # both replies read the source and the look-alike without error, so shared reading errors (H3) cannot act
    src_ok = lambda a, b: all(r.get("source_correct") and r.get("lookalike_correct") for r in (a, b))
    t = {"neutral_la": C.paired(new, "extract_voiceswap_neutral", "ctl_extract_neutral", la),
         "named_la": C.paired(new, "extract_voiceswap", "ctl_extract", la),
         "neutral_acc": C.paired(new, "extract_voiceswap_neutral", "ctl_extract_neutral"),
         "named_acc": C.paired(new, "extract_voiceswap", "ctl_extract"),
         "inter": C.mean_test(*C.items(new, [c for c, *_ in cells],
                                       lambda a, b, c, d: (la(d) - la(c)) - (la(b) - la(a)))),
         "neutral_la_clean": C.paired(new, "extract_voiceswap_neutral", "ctl_extract_neutral", la, src_ok)}
    vals = {}
    for c, names, voice in cells:
        vals.setdefault(names, {})[voice] = [np.mean([la(r) for r in by[c].values()]) for by in new.values()]
    accs = {}
    for c, names, voice in cells:
        accs.setdefault(names, {})[voice] = [np.mean([r["correct"] for r in by[c].values()]) for by in new.values()]
    lines = ["## Stage B: changing the order in which the look-alike mentions its characters (new requests)", "",
             f"Model: {args.model}; seeds {', '.join(map(str, sorted(new)))}.", "", "Manipulation check:", ""]
    lines += manipulation_check(qs)
    lines += ["", "| Names | Look-alike | look-alike picked | accuracy |", "|---|---|---|---|"]
    for c, names, voice in cells:
        lines.append(f"| {names} | {voice} | {C.pct_seeds(vals[names][voice])} | {C.pct_seeds(accs[names][voice])} |")
    lines += ["", "Paired effects of the voice swap (swap minus as generated):", "",
              f"- Neutral names, look-alike picks (primary test): {C.fmt_test(t['neutral_la'])}",
              f"  - {C.verdict(t['neutral_la'], -1, what='the drop in look-alike picks')}",
              "- Neutral names, same test restricted to questions where both replies list the source and the "
              f"look-alike without error, so shared reading errors (H3) cannot explain it: {C.fmt_test(t['neutral_la_clean'])}",
              f"- Original names, look-alike picks: {C.fmt_test(t['named_la'])}",
              f"- Interaction (effect with neutral names minus effect with original names): {C.fmt_test(t['inter'])}",
              f"- Accuracy, neutral names: {C.fmt_test(t['neutral_acc'])}; original names: {C.fmt_test(t['named_acc'])}"]
    plt = C.plt_setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6), sharey=True)
    voices = ["Look-alike as generated", "Look-alike in the other voice"]
    C.xp.grouped_hbars(axes[0], list(vals), voices, vals, "Picked the look-alike (%)")
    C.xp.grouped_hbars(axes[1], list(accs), voices, accs, "Accuracy (%)", chance=25)
    C.xp.legend(fig, axes[0], voices, [C.MAROON, C.GOLD])
    axes[0].set_title("H2 Stage B: look-alike voice x names (list, then answer)", loc="left", pad=22)
    figs = [C.save(fig, FOLDER, "h2_stageB_voiceswap", args.model)]
    return lines, figs, t


def analyze(args):
    qs = C.questions(args.split)
    la, fa, ta = stage_a(args, qs)
    lb, fb, tb = stage_b(args, qs)
    concl = ["## Conclusion", "",
             "- Stage A (the pairing heuristic exists): " + C.verdict(ta, +1, pkey="p_boot", what="the excess over chance")]
    if tb:
        concl.append("- Stage B (it drives the look-alike's pull after listing): "
                     + C.verdict(tb["neutral_la"], -1, what="the drop in look-alike picks"))
        concl.append("- H2 is supported if both stages reject H0 in the predicted direction. A Stage B effect with "
                     "original names but not neutral names would point to name identity rather than mention order.")
    C.write_report(FOLDER, args.model, TITLE, HYPOTHESIS, NULL, la + [""] + lb + [""] + concl, fa + fb)


if __name__ == "__main__":
    C.cli(__doc__, NEW, analyze)
