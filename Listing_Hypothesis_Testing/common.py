"""Shared code for the listing-hypothesis experiments (H1-H8).

Every hypothesis folder holds an experiment.py with up to two stages:

  Stage A  analyses of replies relmap has already stored, three seeds per model:
           results/seeds/<model>/think_off/seed{0,1,2}.jsonl. No model calls.
  Stage B  new prompt conditions, sent to a model server for seeds 0, 1 and 2 at temperature 0.7, with the
           request settings of the stored seed runs (thinking off, prompt cache off, 3000-token cap for
           replies that write before answering, 16 tokens for answer-only replies). Every Stage B
           comparison is against a control condition sent in the same run (ctl_*), never against
           replies stored weeks earlier, so server version and parser changes cannot masquerade as effects.

Second requests (lists_*) are built from the same seed's ctl_extract reply, so a seed's list conditions
all show the model the same relationship lists, differing only in the manipulation.

Statistics. A paired comparison pairs the two conditions on the same question and seed. The reported
difference pools the three seeds; its 95% interval comes from a bootstrap and its p-value from a
sign-flip permutation test, both over paraphrase groups (a question and its reworded twin move
together, so they are never treated as independent). Per-seed values are reported and plotted too.

New-run results go to Listing_Hypothesis_Testing/results/<model>/seed<k>.jsonl. Runs resume: rerun the
same command after an interruption.
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
from argparse import Namespace
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from relmap import evaluate as ev  # noqa: E402
from relmap import experiments as xp  # noqa: E402
from relmap import graphs  # noqa: E402
from relmap.realize import new_style, render  # noqa: E402
from relmap.realize import parse as parse_story  # noqa: E402
from relmap.schema import CONNECTIVES, DOMAINS, FAMILIAR_DOMAINS  # noqa: E402
from relmap.verify import load  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = ROOT / "data" / "questions.jsonl"
REF_DIR = ROOT / "results" / "seeds"
SEEDS = (0, 1, 2)
ROLE_NAME = {"true_match": "true match", "lexical": "look-alike", "direction_flip": "direction flip",
             "label_swap": "type swap", None: "no answer"}
ALPHA = 0.05

# Where new results, figures and reports go. --work-dir moves all of it (used for offline smoke tests).
WORK = HERE
SPLIT = "dev"   # set by --split; results, figures and reports of other splits are kept apart from dev's


def tag(model):
    return safe(model) + ("" if SPLIT == "dev" else f"_{SPLIT}")


def safe(name):
    return re.sub(r"[^\w.-]", "_", name)


# ---------- questions ----------

_QCACHE = {}


def questions(split="dev", limit=None):
    """Questions of one split ('test' = all three test splits); with limit, whole paraphrase groups up to
    about that many questions."""
    key = (split, limit)
    if key not in _QCACHE:
        qs = [q for q in load(DATA) if split in ("all", q["split"]) or (split == "test" and q["split"].startswith("test"))]
        if not qs:
            raise SystemExit(f"no questions in split {split!r}; use dev, test, test_familiar, test_heldout_shape, "
                             "test_heldout_domain or all")
        if limit:
            groups = sorted({q["paraphrase_group"] for q in qs})
            random.Random(0).shuffle(groups)
            keep, n = set(), 0
            for g in groups:
                if n >= limit:
                    break
                keep.add(g)
                n += sum(q["paraphrase_group"] == g for q in qs)
            qs = [q for q in qs if q["paraphrase_group"] in keep]
        _QCACHE[key] = qs
    return _QCACHE[key]


def qmap(split="dev"):
    return {q["id"]: q for q in questions(split)}


def role_label(q, role):
    return next(c["label"] for c in q["candidates"] if c["role"] == role)


# ---------- stored and new results ----------

def ref_path(model, seed):
    return REF_DIR / safe(model) / "think_off" / f"seed{seed}.jsonl"


def new_path(model, seed):
    sub = WORK / "results" / safe(model)
    return (sub if SPLIT == "dev" else sub / SPLIT) / f"seed{seed}.jsonl"


def ref_by_seed(model, seeds=SEEDS):
    """{seed: {condition: {question id: row}}} for the replies relmap stored (Stage A input). The stored seed
    runs cover the dev split only, so on any other split there is no Stage A input."""
    out = {}
    if SPLIT != "dev":
        return out
    for s in seeds:
        p = ref_path(model, s)
        if p.exists():
            out[s] = ev.by_condition(load(p))
    return out


def new_by_seed(model, seeds=SEEDS):
    """{seed: {condition: {question id: row}}} for this folder's own runs (Stage B input)."""
    out = {}
    for s in seeds:
        p = new_path(model, s)
        if p.exists():
            by = defaultdict(dict)
            for r in sorted(load(p), key=lambda r: r["id"]):
                by[r["condition"]][r["id"]] = r
            out[s] = by
    return out


def has(by_seed, *conds):
    """True when every seed in by_seed has rows for every condition."""
    return bool(by_seed) and all(all(by.get(c) for c in conds) for by in by_seed.values())


# ---------- prompts ----------

LIST = ("First list every relationship in the source story and in each candidate story, one per line as "
        "(head, TYPE, tail) using the relationship types above, under the headings Source, A, B, C and D.")
assert ev.ENDINGS["extract"] == f"{LIST} Then {ev.FINAL}", "relmap's extract wording changed; update LIST"
STEP = ev.ENDINGS["gold_cot"]          # "Think step by step, then end with ..."
ONLY = ev.ENDINGS["gold"]              # "Do not explain or restate anything. Reply with only ..."

ENDINGS = {
    # controls: the exact relmap wordings, sent again in the same run as the manipulations
    "ctl_extract": ev.ENDINGS["extract"],
    "ctl_extract_neutral": ev.ENDINGS["extract"],
    "ctl_lists_named": STEP,
    # H1: line order of the lists shown in a second request
    "lists_shuffled": STEP,
    "lists_true_aligned": STEP,
    # H2: the look-alike written in the other voice (first-mention order changes, the triples do not)
    "extract_voiceswap": ev.ENDINGS["extract"],
    "extract_voiceswap_neutral": ev.ENDINGS["extract"],
    # H4: a reasoning step after the lists, in the same reply / no reasoning in a second request
    "extract_cot": f"{LIST} Then think step by step, then {ev.FINAL}",
    "lists_direct": ONLY,
    # H5: what the model is told to do with the lists
    "extract_compare": ev.ENDINGS["extract_compare"],
    "extract_defn": (f"{LIST} Then use the definition of analogy given above to decide which candidate's "
                     "relationships can be paired one-to-one with the source's, with the same types and the "
                     f"same directions. Then {ev.FINAL}"),
    "extract_pair": (f"{LIST} Then, under the heading Pairings, for each candidate pair every character in the "
                     "source story with the character in that candidate who plays the same role, one pair per "
                     "line as <source name> = <candidate name>, under the subheadings A, B, C and D, and check "
                     "whether every source relationship holds in that candidate under that pairing. "
                     f"Then {ev.FINAL}"),
    # H6: the stories shown again next to the lists in a second request
    "lists_with_stories": STEP,
    # H7: the lists framed as working notes for the task
    "extract_goal": ("Your task is to find the candidate that is analogous to the source. As working notes for "
                     "that task, first list every relationship in the source story and in each candidate story, "
                     "one per line as (head, TYPE, tail) using the relationship types above, under the headings "
                     f"Source, A, B, C and D. Then {ev.FINAL}"),
    # H8: the source list moved next to the answer
    "extract_source_last": ("First list every relationship in each candidate story and then in the source story, "
                            "one per line as (head, TYPE, tail) using the relationship types above, under the "
                            f"headings A, B, C, D and Source, in that order. Then {ev.FINAL}"),
    "extract_repeat": (f"{LIST} Then, under the heading Source again, copy the source list once more. "
                       f"Then {ev.FINAL}"),
    # H9: the look-alike replaced by a distractor with the same wrong structure and no surface resemblance,
    # under three prompts (relmap's extract, cot and direct wordings)
    "extract_disguised": ev.ENDINGS["extract"],
    "ctl_cot": ev.ENDINGS["cot"],
    "cot_disguised": ev.ENDINGS["cot"],
    "ctl_cot_long": ev.ENDINGS["cot"],
    "cot_disguised_long": ev.ENDINGS["cot"],
    "ctl_direct": ev.ENDINGS["direct"],
    "direct_disguised": ev.ENDINGS["direct"],
    # H10: what remains once the look-alike is replaced (all on the replaced questions)
    "extract_cot_disguised": f"{LIST} Then think step by step, then {ev.FINAL}",
    "lists_named_disguised": STEP,
    "gold_disguised": ev.ENDINGS["gold"],
    "gold_cot_disguised": ev.ENDINGS["gold_cot"],
}


def story_prompt(qq, ending):
    """relmap's prompt for conditions that see the stories (identical text to ev.prompt)."""
    cands = "\n".join(f"{c['label']}. {c['text']}" for c in qq["candidates"])
    return (f"{ev.RULE}\n\n{ev.TYPES}\n\nSource story:\n{qq['source']['text']}\n\nCandidates:\n{cands}\n\n"
            f"Exactly one candidate is analogous to the source. {ending}")


def lists_prompt(lists, ending):
    """relmap's lists_named prompt (identical text to ev.prompt(q, 'lists_named', lists))."""
    return f"{ev.RULE}\n\n{ev.TYPES}\n\n{lists}\n\nExactly one candidate is analogous to the source. {ending}"


def layout(stories):
    """Parsed lists in the lists_named layout (identical to ev.lists_as_relationships for parsed replies)."""
    show = lambda ts: "; ".join(f"({h}, {r}, {t})" for h, r, t in ts) or "(none listed)"
    cands = "\n".join(f"{k}. {show(stories.get(k, []))}" for k in ev.LETTERS)
    return f"Source relationships:\n{show(stories['source'])}\n\nCandidates:\n{cands}"


# ---------- story manipulations ----------

NAME = r"[A-Z][a-z]+"
_TEMPLATES = {}


def _templates(domain):
    if domain not in _TEMPLATES:
        out = []
        for rel, forms in DOMAINS[domain]["lex"].items():
            for k, t in enumerate(forms):
                rx = re.escape(t).replace(r"\{x\}", f"(?P<x>{NAME})").replace(r"\{y\}", f"(?P<y>{NAME})")
                out.append((rel, k, re.compile(rx)))
        _TEMPLATES[domain] = out
    return _TEMPLATES[domain]


def split_story(story):
    """(intro, clauses) of a template story; each clause {conn, rel, form, x, y} in sentence order."""
    d = story["domain"]
    text = story["text"]
    intro = next(i for i in DOMAINS[d]["intros"] if text.startswith(i + " "))
    clauses = []
    for sent in text[len(intro) + 1:].rstrip(".").split(". "):
        conn = ""
        for c in sorted(set(CONNECTIVES), key=len, reverse=True):
            if c and sent.startswith(c):
                conn, sent = c, sent[len(c):]
                break
        hits = [(rel, k, m) for rel, k, rx in _templates(d) if (m := rx.fullmatch(sent))]
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} template matches for {sent!r}")
        rel, k, m = hits[0]
        clauses.append({"conn": conn, "rel": rel, "form": k, "x": m["x"], "y": m["y"]})
    return intro, clauses


def join_story(domain, intro, clauses):
    lex = DOMAINS[domain]["lex"]
    parts = [(intro + " " if i == 0 else c["conn"]) + lex[c["rel"]][c["form"]].format(x=c["x"], y=c["y"]) + "."
             for i, c in enumerate(clauses)]
    return " ".join(parts)


def voice_swap(story):
    """The same story with every sentence in the other voice: the passive-style template (the receiver
    named first) becomes the first active one and every active one becomes passive. Sentence order,
    names, setting and relationships are unchanged, so the triples, and the lists a correct reader
    writes, are identical; only the order in which characters are first mentioned changes."""
    intro, clauses = split_story(story)
    for c in clauses:
        c["form"] = 0 if c["form"] == 2 else 2
    text = join_story(story["domain"], intro, clauses)
    if parse_story(story["domain"], text) != story["triples"]:
        raise ValueError(f"voice swap changed the relationships of {story['text']!r}")
    return {**story, "text": text}


def voiceswap_question(q):
    """The question with only the look-alike rewritten in the other voice."""
    return {**q, "candidates": [voice_swap(c) if c["role"] == "lexical" else c for c in q["candidates"]]}


def story_graph(story):
    """(names, edges) of a story: names sorted, edges as (head index, TYPE, tail index) in sentence order."""
    names = sorted(story["entities"])
    idx = {n: k for k, n in enumerate(names)}
    return names, [(idx[h], r, idx[t]) for h, r, t in story["triples"]]


def disguise(q):
    """The look-alike rewritten as an ordinary distractor: the same (wrong) relationship structure, but set
    in a domain no other story in the question uses, with that domain's names and freshly drawn wording.
    It is wrong for exactly the same structural reason as before; only its surface resemblance to the
    source is gone. Deterministic: the domain and names depend on the paraphrase group (twins share them),
    the wording on the question id."""
    la = next(c for c in q["candidates"] if c["role"] == "lexical")
    _, edges = story_graph(la)
    n = len(la["entities"])
    used = {q["source"]["domain"]} | {c["domain"] for c in q["candidates"]}
    pool = FAMILIAR_DOMAINS if q["split"] != "test_heldout_domain" else list(DOMAINS)
    rng = random.Random(f"disguise|{q['paraphrase_group']}")
    dom = rng.choice([d for d in pool if d not in used] or [d for d in pool if d != q["source"]["domain"]])
    names = rng.sample(DOMAINS[dom]["names"], n)
    style = new_style(random.Random(f"disguise-style|{q['id']}"), dom, len(edges))
    text, triples = render(dom, names, edges, style)
    if parse_story(dom, text) != triples:
        raise ValueError(f"disguised look-alike of {q['id']} does not parse back")
    _, src_edges = story_graph(q["source"])
    _, new_edges = story_graph({"entities": names, "triples": triples})
    if graphs.matches(src_edges, new_edges) or not graphs.matches(edges, new_edges):
        raise ValueError(f"disguised look-alike of {q['id']} changed structure")
    new = {**la, "domain": dom, "entities": sorted(names), "triples": triples, "text": text, "disguised": True}
    return new


def disguised_question(q):
    """The question with the look-alike replaced by its disguised version, in the same slot (same letter)."""
    return {**q, "candidates": [disguise(q) if c["role"] == "lexical" else c for c in q["candidates"]]}


def mention_order(story):
    """Character names in the order the text first mentions them."""
    pos = {}
    for n in story["entities"]:
        m = re.search(rf"\b{re.escape(n)}\b", story["text"])
        if m:
            pos[n] = m.start()
    return sorted(pos, key=pos.get)


def mention_pairing(src, cand):
    """Pair the k-th character mentioned in the source with the k-th mentioned in the candidate."""
    a, b = mention_order(src), mention_order(cand)
    return dict(zip(a, b)) if len(a) == len(b) else None


def positional_alignment(a, b):
    """Share of line positions i at which line i of list b is line i of list a under one consistent
    one-to-one pairing of characters, built left to right (a line that would break the pairing is
    skipped). 1.0 means the line-by-line correspondence is itself an analogy mapping."""
    m, inv, hits = {}, {}, 0
    for (h1, r1, t1), (h2, r2, t2) in zip(a, b):
        if r1 != r2:
            continue
        if all(m.get(x, y) == y and inv.get(y, x) == x for x, y in ((h1, h2), (t1, t2))) and (h1 == t1) == (h2 == t2):
            m.update({h1: h2, t1: t2})
            inv.update({h2: h1, t2: t1})
            hits += 1
    n = max(len(a), len(b))
    return hits / n if n else 0.0


def shuffled_lines(lines, key):
    """The lines in a seeded random order that differs from the original whenever there are two or more."""
    out = list(lines)
    random.Random(key).shuffle(out)
    if len(out) >= 2 and out == list(lines):
        out = out[1:] + out[:1]
    return out


def align_true_match(stories, q):
    """The model's lists with only the true match's lines reordered so that its line i is the counterpart
    (under a correct character pairing) of the source's line i wherever the model wrote one. No line
    is added, removed or changed."""
    tm = role_label(q, "true_match")
    src, cand = stories["source"], stories[tm]
    best = None
    for m in q["gold_mappings"]:
        slots, used = [], set()
        for h, r, t in src:
            target = [m.get(h), r, m.get(t)]
            j = next((j for j, tr in enumerate(cand) if j not in used and list(tr) == target), None)
            slots.append(j)
            if j is not None:
                used.add(j)
        score = sum(j is not None for j in slots)
        if best is None or score > best[0]:
            best = (score, slots, used)
    _, slots, used = best
    rest = [j for j in range(len(cand)) if j not in used]
    new = []
    for j in slots:
        if j is not None:
            new.append(cand[j])
        elif rest:
            new.append(cand[rest.pop(0)])
    new += [cand[j] for j in rest]
    return {**stories, tm: new}


def shown_alignment(q, stories):
    """Positional alignment of the true match's and the look-alike's lists with the source list."""
    return {"align_tm": positional_alignment(stories["source"], stories[role_label(q, "true_match")]),
            "align_la": positional_alignment(stories["source"], stories[role_label(q, "lexical")])}


# ---------- reply layout ----------

WORD = re.compile(r"[A-Za-z0-9']+")
COMPARE = re.compile(r"\b(match\w*|same|identical|isomorph\w*|map\w*|pair\w*|correspond\w*|differ\w*|analog\w*|"
                     r"structure|compar\w*|consistent|fits?|mirror\w*)\b", re.I)


def reply_layout(text):
    """Where the lists end and the answer starts in a list reply.

    post_text: everything between the last line holding a triple and the final answer line (what the
    model wrote after its lists); source_distance_words: words between the end of the last source-list
    line and the final answer line."""
    lines = text.splitlines(keepends=True)
    offs, pos = [], 0
    for ln in lines:
        offs.append(pos)
        pos += len(ln)
    ans = max((i for i, ln in enumerate(lines) if ev.ANSWER.search(ln)), default=None)
    end = ans if ans is not None else len(lines)
    answer_start = offs[ans] if ans is not None else len(text)
    current, last_triple, last_source = None, None, None
    for i in range(end):
        m = ev.REOPEN.match(lines[i]) or ev.HEADING.match(lines[i])
        if m:
            current = "source" if m.group(1) else m.group(2).upper()
        if ev.read_triples(lines[i]):
            last_triple = i
            if current == "source":
                last_source = i
    after = lambda i: text[offs[i] + len(lines[i]):answer_start] if i is not None else None
    post = after(last_triple)
    dist = after(last_source)
    return {"post_text": post, "post_list_words": len(WORD.findall(post)) if post is not None else None,
            "source_distance_words": len(WORD.findall(dist)) if dist is not None else None}


def post_class(post_text):
    """What the model wrote between its lists and its answer: none, a short remark, or a comparison."""
    if post_text is None:
        return None
    n = len(WORD.findall(post_text))
    if n < 5:
        return "none"
    if n >= 10 and COMPARE.search(post_text):
        return "comparison"
    return "short"


# ---------- conditions ----------

def _single(name, transform=None, cap=None):
    spec = {"second": False, "lists": True, "transform": transform,
            "build": lambda qq, seed, resp: (story_prompt(qq, ENDINGS[name]), {})}
    if cap:
        spec["cap"] = cap
    return spec


LONG_CAP = 12000  # H9 rerun of step-by-step: 4x the usual reasoning cap, so almost no reply is cut off


def _story_only(name, transform=None, answer_only=False, cap=None):
    """A prompt over the stories that asks for no lists (relmap's cot or direct wording)."""
    spec = {"second": False, "lists": False, "answer_only": answer_only, "transform": transform,
            "build": lambda qq, seed, resp: (story_prompt(qq, ENDINGS[name]), {})}
    if cap:
        spec["cap"] = cap
    return spec


def _lists_named(qq, seed, resp):
    stories = ev.parse_extraction(resp)
    info = shown_alignment(qq, stories) if stories else {}
    return lists_prompt(ev.lists_as_relationships(resp), STEP), {"manipulated": False, **info}


def _lists_changed(change):
    def build(qq, seed, resp):
        stories = ev.parse_extraction(resp)
        if not stories:  # unparsed lists cannot be reordered: shown as written, flagged, left out of tests
            return lists_prompt(ev.lists_as_relationships(resp), STEP), {"manipulated": False,
                                                                         "lists_unparsed": True}
        new = change(stories, qq, seed)
        return lists_prompt(layout(new), STEP), {"manipulated": new != stories, **shown_alignment(qq, new)}
    return build


def _lists_direct(qq, seed, resp):
    return lists_prompt(ev.lists_as_relationships(resp), ONLY), {}


def _lists_with_stories(qq, seed, resp):
    cands = "\n".join(f"{c['label']}. {c['text']}" for c in qq["candidates"])
    text = (f"{ev.RULE}\n\n{ev.TYPES}\n\nSource story:\n{qq['source']['text']}\n\nCandidate stories:\n{cands}\n\n"
            f"{ev.lists_as_relationships(resp)}\n\nExactly one candidate is analogous to the source. {STEP}")
    return text, {}


CONDITIONS = {
    "ctl_extract": _single("ctl_extract"),
    "ctl_extract_neutral": _single("ctl_extract_neutral", lambda q, s: ev.neutralize(q, s)),
    "extract_voiceswap": _single("extract_voiceswap", lambda q, s: voiceswap_question(q)),
    "extract_voiceswap_neutral": _single("extract_voiceswap_neutral",
                                         lambda q, s: ev.neutralize(voiceswap_question(q), s)),
    "extract_cot": _single("extract_cot"),
    "extract_compare": _single("extract_compare"),
    "extract_defn": _single("extract_defn"),
    "extract_pair": _single("extract_pair"),
    "extract_goal": _single("extract_goal"),
    "extract_source_last": _single("extract_source_last"),
    "extract_repeat": _single("extract_repeat"),
    "ctl_lists_named": {"second": True, "build": _lists_named},
    "lists_shuffled": {"second": True, "build": _lists_changed(
        lambda st, q, seed: {k: shuffled_lines(v, f"{seed}|{q['id']}|{k}") for k, v in st.items()})},
    "lists_true_aligned": {"second": True, "build": _lists_changed(lambda st, q, seed: align_true_match(st, q))},
    "lists_direct": {"second": True, "answer_only": True, "build": _lists_direct},
    "lists_with_stories": {"second": True, "build": _lists_with_stories},
    "extract_disguised": _single("extract_disguised", lambda q, s: disguised_question(q)),
    "ctl_cot": _story_only("ctl_cot"),
    "cot_disguised": _story_only("cot_disguised", lambda q, s: disguised_question(q)),
    "ctl_cot_long": _story_only("ctl_cot_long", cap=LONG_CAP),
    "cot_disguised_long": _story_only("cot_disguised_long", lambda q, s: disguised_question(q), cap=LONG_CAP),
    "ctl_direct": _story_only("ctl_direct", answer_only=True),
    "direct_disguised": _story_only("direct_disguised", lambda q, s: disguised_question(q), answer_only=True),
    # H10 (replaced questions). Reasoning replies get the long cap so cut-offs cannot drive the comparisons
    # with cot_disguised_long.
    "extract_cot_disguised": _single("extract_cot_disguised", lambda q, s: disguised_question(q), cap=LONG_CAP),
    "lists_named_disguised": {"second": True, "from": "extract_disguised", "cap": LONG_CAP,
                              "transform": lambda q, s: disguised_question(q), "build": _lists_named},
    # the correct relationship lists instead of the stories (relmap's gold prompts, word for word)
    "gold_disguised": {"second": False, "lists": False, "answer_only": True,
                       "transform": lambda q, s: disguised_question(q),
                       "build": lambda qq, seed, resp: (ev.prompt(qq, "gold"), {})},
    "gold_cot_disguised": {"second": False, "lists": False, "cap": LONG_CAP,
                           "transform": lambda q, s: disguised_question(q),
                           "build": lambda qq, seed, resp: (ev.prompt(qq, "gold_cot"), {})},
}


def prompt_id(cond):
    key = f"{cond}|{ev.RULE}|{ev.TYPES}|{ENDINGS.get(cond, '')}|{'second' if CONDITIONS[cond].get('second') else ''}"
    return hashlib.sha1(key.encode()).hexdigest()[:8]


# ---------- scoring ----------

PAIRINGS = re.compile(r"^\W*pairings?\b", re.I | re.M)


def score(qq, cond, text):
    """One result row in relmap's format, plus list and layout measures for list replies."""
    roles = {c["label"]: c["role"] for c in qq["candidates"]}
    edits = {c["label"]: c["perturbation"] for c in qq["candidates"]}
    pred = ev.parse_letter(text)
    row = {"id": qq["id"], "group": qq["paraphrase_group"], "split": qq["split"], "n_edges": qq["n_edges"],
           "answer": qq["answer"], "condition": cond, "raw_condition": cond, "pred": pred,
           "correct": pred == qq["answer"], "picked_role": roles.get(pred), "picked_edit": edits.get(pred)}
    if CONDITIONS[cond].get("lists"):
        stories = ev.parse_extraction(text)
        if stories is None:
            row["parse_failed"] = True
        else:
            row["extraction"] = ev.score_extraction(qq, stories)
            row["code_pred"], row["n_code_matches"] = ev.code_match(stories)
            same = lambda st, label: {tuple(t) for t in st["triples"]} == {tuple(t) for t in stories[label]}
            row["source_correct"] = same(qq["source"], "source")
            la = next(c for c in qq["candidates"] if c["role"] == "lexical")
            row["lookalike_correct"] = same(la, la["label"])
        lay = reply_layout(text)
        row.update({k: v for k, v in lay.items() if k != "post_text"})
        row["post_class"] = post_class(lay["post_text"])
    if cond == "extract_pair":
        m = PAIRINGS.search(text)
        maps = ev.parse_mapping(text[m.end():], qq) if m else None
        if maps:
            row["mapping_right"], fits = ev.score_mapping(qq, maps)
            row["mapping_fits"] = fits
        else:
            row["mapping_right"] = None
    return row


def mock_reply(qq, cond, seed):
    """Offline stand-in: reads perfectly, guesses the answer. Only for checking the plumbing."""
    rng = random.Random(f"{seed}|{qq['id']}|{cond}")
    guess = f"Answer: {rng.choice(ev.LETTERS)}"
    if not CONDITIONS[cond].get("lists"):
        return guess if CONDITIONS[cond].get("answer_only") else f"Some reasoning.\n\n{guess}"
    stories = [("Source", qq["source"])] + [(c["label"], c) for c in qq["candidates"]]
    if cond == "extract_source_last":
        stories = stories[1:] + stories[:1]
    blocks = [f"{tag}:\n" + "\n".join(f"({h}, {r}, {t})" for h, r, t in s["triples"]) for tag, s in stories]
    if cond == "extract_repeat":
        blocks.append("Source again:\n" + "\n".join(f"({h}, {r}, {t})" for h, r, t in qq["source"]["triples"]))
    if cond == "extract_pair":
        pairs = []
        for c in qq["candidates"]:
            m = qq["gold_mappings"][0] if c["role"] == "true_match" else (mention_pairing(qq["source"], c) or {})
            pairs.append(f"{c['label']}:\n" + "\n".join(f"{s} = {t}" for s, t in m.items()))
        blocks.append("Pairings\n" + "\n".join(pairs))
    if cond in ("extract_cot", "extract_compare", "extract_defn"):
        blocks.append("Comparing the lists, the structure of one candidate matches the source.")
    return "\n\n".join(blocks) + f"\n\n{guess}"


# ---------- running ----------

def ask(q, cond, seed, args, body, extract_response=None):
    spec = CONDITIONS[cond]
    qq = spec["transform"](q, seed) if spec.get("transform") else q
    text_prompt, info = spec["build"](qq, seed, extract_response)
    cap = args.answer_cap if spec.get("answer_only") else spec.get("cap", ev.REASONING_CAP)
    if args.model == "mock":
        raw, tokens, finish, hidden = mock_reply(qq, cond, seed), None, "stop", ""
    else:
        opts = Namespace(token_param=args.token_param, temperature=args.temperature, seed=seed, extra_body=body)
        raw, tokens, finish, hidden = ev.call_openai(args.base_url, args.model, text_prompt, cap, opts)
    text = ev.strip_thinking(raw)
    row = score(qq, cond, text)
    row.update(info)
    row.update({"output_tokens": tokens, "output_words": len(text.split()), "cut_off": finish == "length",
                "empty_reply": not text.strip(), "response": text, "prompt_id": prompt_id(cond),
                "model": args.model, "settings": {"temperature": args.temperature, "cap": cap, "seed": seed,
                                                  "extra_body": body, "token_param": args.token_param}})
    if hidden:
        row["hidden_thinking"] = True
    return row


def _run_phase(qs, conds, seed, path, args, body):
    old = load(path) if path.exists() else []
    done = {(r["id"], r["condition"]) for r in old}
    for c in conds:
        stored = {r.get("prompt_id") for r in old if r["condition"] == c}
        if stored and stored != {prompt_id(c)}:
            print(f"warning: {path} holds '{c}' rows from a different wording ({', '.join(map(str, stored))}); "
                  "they are kept and not rerun. Move the file away to rerun with the current wording.")
    # second requests show the lists of an earlier reply of the same seed: ctl_extract's unless the condition
    # names another ("from")
    src = lambda c: CONDITIONS[c].get("from", "ctl_extract")
    ex = {s: {r["id"]: r["response"] for r in old if r["condition"] == s}
          for s in {src(c) for c in conds if CONDITIONS[c].get("second")}}
    first_reply = lambda q, c: ex[src(c)].get(q["id"]) if CONDITIONS[c].get("second") else None
    tasks = [(q, c) for q in qs for c in conds if (q["id"], c) not in done
             and (not CONDITIONS[c].get("second") or q["id"] in ex[src(c)])]
    skipped = sum(1 for q in qs for c in conds if CONDITIONS[c].get("second") and q["id"] not in ex[src(c)])
    if skipped:
        print(f"note: {skipped} second requests wait for an earlier reply that is not there yet")
    print(f"seed {seed}: {len(tasks)} requests ({', '.join(conds)}), {args.workers} at a time -> {path}")
    if not tasks:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(ask, q, c, seed, args, body, first_reply(q, c)) for q, c in tasks]
        try:
            for n, fut in enumerate(as_completed(futs), 1):
                f.write(json.dumps(fut.result()) + "\n")
                f.flush()
                print(f"\r  {n}/{len(tasks)}", end="", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    print()


def check_server(args):
    """Fail fast, with instructions, when nothing answers at --base-url."""
    if args.model == "mock":
        return
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(args.base_url.rstrip("/") + "/models", timeout=10) as r:
            r.read()
    except urllib.error.HTTPError:
        return  # something is listening; some servers just do not serve /models
    except (urllib.error.URLError, OSError) as e:
        raise SystemExit(
            f"No model server answers at {args.base_url} ({getattr(e, 'reason', e)}).\n"
            "Start it first in another terminal, with as many slots as --workers (default 4), e.g.\n"
            "  llama-server -m <path to gemma-4-E4B_q4_0-it.gguf> --host 127.0.0.1 --port 8080 -ngl 99 "
            "-c 32768 --parallel 4 --reasoning off\n"
            "then rerun this command. Nothing has been sent.")


def check_context(conds, args, prompt_tokens=1000):
    """llama.cpp only: stop before sending if a slot's context cannot hold the largest output cap requested
    (the server would cut those replies short and they would be scored as cut off)."""
    caps = [CONDITIONS[c]["cap"] for c in conds if CONDITIONS[c].get("cap")]
    if not caps or args.model == "mock":
        return
    import urllib.request
    try:
        with urllib.request.urlopen(args.base_url.rstrip("/").removesuffix("/v1") + "/props", timeout=10) as r:
            props = json.load(r)
        n_ctx = props["default_generation_settings"]["n_ctx"]
    except Exception:
        return  # not llama.cpp, or no /props: cannot check
    need = max(caps) + prompt_tokens
    if n_ctx < need:
        slots = props.get("total_slots", args.workers)
        raise SystemExit(f"The server gives each request {n_ctx} tokens of context, but these conditions need about "
                         f"{need} (a {max(caps)}-token reply cap plus the prompt). Restart llama-server with "
                         f"-c {need * slots} or more for --parallel {slots}. Nothing has been sent.")


def run_conditions(conds, args):
    """Send every (question, condition, seed) not yet stored. Second requests run after ctl_extract."""
    check_server(args)
    check_context(conds, args)
    conds = list(dict.fromkeys(conds))
    needed = [CONDITIONS[c].get("from", "ctl_extract") for c in conds if CONDITIONS[c].get("second")]
    conds = list(dict.fromkeys([s for s in needed if s not in conds] + conds))
    first = [c for c in conds if not CONDITIONS[c].get("second")]
    second = [c for c in conds if CONDITIONS[c].get("second")]
    qs = questions(args.split, args.limit)
    body = {} if args.model == "mock" else xp.arm_body(args, False)
    body.update(json.loads(args.extra_body) if args.extra_body else {})
    for seed in args.seed_list:
        path = new_path(args.model, seed)
        for phase in (first, second):
            if phase:
                _run_phase(qs, phase, seed, path, args, body)


# ---------- statistics ----------

def items(by_seed, conds, fn):
    """[(group, value)] for every (seed, question) with a row in each condition, and per-seed means.
    fn receives one row per condition and returns a number, or None to leave the item out."""
    out, per_seed = [], {}
    for s, by in sorted(by_seed.items()):
        tabs = [by.get(c, {}) for c in conds]
        if not all(tabs):
            continue
        vals = []
        for i in sorted(set.intersection(*(set(t) for t in tabs))):
            v = fn(*(t[i] for t in tabs))
            if v is None:
                continue
            vals.append(float(v))
            out.append((tabs[0][i]["group"], float(v)))
        if vals:
            per_seed[s] = sum(vals) / len(vals)
    return out, per_seed


def mean_test(its, per_seed=None, n_perm=20000, n_boot=5000, rng_seed=0):
    """Mean of item values with a 95% bootstrap interval over paraphrase groups, a sign-flip permutation
    p-value (H0: the values are symmetric around 0, the null for a paired difference) and a bootstrap
    p-value (for one-sample comparisons with a non-symmetric null)."""
    if not its:
        return None
    acc = defaultdict(lambda: [0.0, 0])
    for g, v in its:
        acc[g][0] += v
        acc[g][1] += 1
    S = np.array([a for a, _ in acc.values()])
    N = np.array([b for _, b in acc.values()], dtype=float)
    obs = S.sum() / N.sum()
    rng = np.random.default_rng(rng_seed)
    perm = (rng.choice([-1.0, 1.0], size=(n_perm, len(S))) @ S) / N.sum()
    p = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    idx = rng.integers(0, len(S), size=(n_boot, len(S)))
    boot = S[idx].sum(1) / N[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_boot = min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)) + 1 / n_boot)
    return {"diff": float(obs), "ci": (float(lo), float(hi)), "p": float(p), "p_boot": float(p_boot),
            "per_seed": per_seed or {}, "n_items": int(N.sum()), "n_groups": len(S)}


def paired(by_seed, a, b, value=lambda r: r["correct"], keep=None):
    """a minus b on the same questions and seeds. keep(row_a, row_b) can restrict the items."""
    def fn(ra, rb):
        if keep and not keep(ra, rb):
            return None
        return float(value(ra)) - float(value(rb))
    return mean_test(*items(by_seed, [a, b], fn))


def contrast(its_a, its_b, n_boot=5000, rng_seed=0):
    """Mean of group a minus mean of group b (unpaired items), bootstrap over paraphrase groups."""
    if not its_a or not its_b:
        return None
    groups = sorted({g for g, _ in its_a} | {g for g, _ in its_b})
    gi = {g: k for k, g in enumerate(groups)}
    Sa, Na, Sb, Nb = (np.zeros(len(groups)) for _ in range(4))
    for g, v in its_a:
        Sa[gi[g]] += v
        Na[gi[g]] += 1
    for g, v in its_b:
        Sb[gi[g]] += v
        Nb[gi[g]] += 1
    obs = Sa.sum() / Na.sum() - Sb.sum() / Nb.sum()
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    na, nb = Na[idx].sum(1), Nb[idx].sum(1)
    ok = (na > 0) & (nb > 0)
    boot = Sa[idx].sum(1)[ok] / na[ok] - Sb[idx].sum(1)[ok] / nb[ok]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)) + 1 / len(boot))
    return {"diff": float(obs), "ci": (float(lo), float(hi)), "p": float(p), "p_boot": float(p),
            "n_a": int(Na.sum()), "n_b": int(Nb.sum()), "per_seed": {}}


def _sandwich(scores, clusters, info):
    cl = defaultdict(lambda: np.zeros(scores.shape[1]))
    for s, c in zip(scores, clusters):
        cl[c] += s
    S = np.array(list(cl.values()))
    G = len(S)
    Hinv = np.linalg.inv(info)
    return Hinv @ (S.T @ S) @ Hinv * (G / (G - 1) if G > 1 else 1.0)


def _se(V):
    return np.sqrt(np.clip(np.diag(V), 0, None))


def _pvals(b, se):
    return np.array([math.erfc(abs(x / s) / math.sqrt(2)) if s > 0 else float("nan") for x, s in zip(b, se)])


def clogit(X, y, clusters, ridge=1e-2, iters=200):
    """Conditional (choice) logit: X (sets, alternatives, features), y the chosen alternative per set.
    A small ridge keeps rarely chosen alternatives finite. Returns coefficients, cluster-robust standard
    errors (clusters = paraphrase groups), two-sided normal p-values and the covariance matrix."""
    X = np.asarray(X, float)
    y = np.asarray(y)
    n, J, k = X.shape
    b = np.zeros(k)
    for _ in range(iters):
        u = X @ b
        u -= u.max(1, keepdims=True)
        p = np.exp(u)
        p /= p.sum(1, keepdims=True)
        xbar = np.einsum("nj,njk->nk", p, X)
        sc = X[np.arange(n), y] - xbar
        info = np.einsum("nj,njk,njl->kl", p, X, X) - xbar.T @ xbar + ridge * np.eye(k)
        step = np.linalg.solve(info, sc.sum(0) - ridge * b)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    u = X @ b
    u -= u.max(1, keepdims=True)
    p = np.exp(u)
    p /= p.sum(1, keepdims=True)
    sc = X[np.arange(n), y] - np.einsum("nj,njk->nk", p, X)
    V = _sandwich(sc, clusters, info)
    se = _se(V)
    return b, se, _pvals(b, se), V


def logit(X, y, clusters, ridge=1e-2, iters=200):
    """Binary logistic regression with cluster-robust standard errors."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ b)))
        info = (X.T * (p * (1 - p))) @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(info, X.T @ (y - p) - ridge * b)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-(X @ b)))
    V = _sandwich(X * (y - p)[:, None], clusters, info)
    se = _se(V)
    return b, se, _pvals(b, se), V


def tfidf_similarity(qs):
    """{question id: {label: cosine similarity of the candidate's text to the source's}}."""
    tok = lambda s: re.findall(r"\w+", s.lower())
    docs = [tok(s["text"]) for q in qs for s in [q["source"], *q["candidates"]]]
    df = Counter(w for d in docs for w in set(d))
    idf = {w: math.log(len(docs) / n) + 1 for w, n in df.items()}

    def vec(text):
        return {w: c * idf.get(w, 1.0) for w, c in Counter(tok(text)).items()}

    def cos(a, b):
        dot = sum(x * b.get(w, 0) for w, x in a.items())
        na, nb = math.sqrt(sum(x * x for x in a.values())), math.sqrt(sum(x * x for x in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    return {q["id"]: {c["label"]: cos(vec(q["source"]["text"]), vec(c["text"])) for c in q["candidates"]}
            for q in qs}


# ---------- formatting and verdicts ----------

def pts(x):
    return f"{x * 100:+.1f}"


def fmt_test(t, unit="points", pkey="p"):
    if t is None:
        return "not available"
    lo, hi = t["ci"]
    seeds = ", ".join(f"seed {s}: {pts(v)}" for s, v in sorted(t["per_seed"].items()))
    s = f"{pts(t['diff'])} {unit} (95% CI {pts(lo)} to {pts(hi)}; p = {t[pkey]:.3g}"
    if "n_items" in t:
        s += f"; {t['n_items']} question-seed pairs in {t['n_groups']} groups"
    s += ")"
    return s + (f"; per seed {seeds}" if seeds else "")


def verdict(t, direction, pkey="p", what="the difference"):
    """direction = +1 if the hypothesis predicts a positive value, -1 if negative."""
    if t is None:
        return "**Not run yet.**"
    sig = t[pkey] < ALPHA
    agree = sum(1 for v in t["per_seed"].values() if v * direction > 0)
    n = len(t["per_seed"])
    seeds = f" {agree} of {n} seeds go the predicted way." if n else ""
    if sig and t["diff"] * direction > 0:
        return f"**Reject H0** at α = {ALPHA}: {what} is in the direction the hypothesis predicts.{seeds}"
    if sig:
        return f"**H0 rejected, but in the opposite direction** to the hypothesis: the hypothesis is contradicted.{seeds}"
    return f"**Do not reject H0** at α = {ALPHA}: no reliable effect.{seeds}"


def pct_seeds(vals):
    """'mean ± sd [95% t-interval] (n=…)' for per-seed fractions."""
    return xp.fmt([v for v in vals if v is not None])


# ---------- figures and reports ----------

MAROON, GOLD, GOLD_LIGHT = xp.MAROON, xp.GOLD, xp.GOLD_LIGHT   # Texas State maroon and gold (relmap.experiments)
INK, INK2 = xp.INK, xp.INK2
BOOT_NOTE = "line = 95% bootstrap CI over paraphrase groups, seeds pooled; dots = seeds"


def boot(by_seed, cond, fn=lambda r: r["correct"]):
    """Mean of fn over one condition's rows, pooled over seeds, with the bootstrap interval of mean_test."""
    return mean_test(*items(by_seed, [cond], lambda r: float(fn(r))))


def boot_hbars(ax, labels, series, tests, xlabel, chance=None, xmax=109):
    """Horizontal grouped bars like relmap's grouped_hbars, but the interval is the bootstrap over paraphrase
    groups (seeds pooled) instead of a t-interval over seed means. tests[label][series] = mean_test result."""
    n = len(series)
    h = 0.8 / n
    ys = list(range(len(labels)))[::-1]
    for y, lab in zip(ys, labels):
        for j, s in enumerate(series):
            t = tests.get(lab, {}).get(s)
            if not t:
                continue
            yy = y + (n - 1) / 2 * h - j * h
            m, (lo, hi) = t["diff"] * 100, (t["ci"][0] * 100, t["ci"][1] * 100)
            seeds = [v * 100 for v in t["per_seed"].values()]
            ax.barh(yy, max(m, 0.3), height=h * 0.86, color=xp.SERIES[j], edgecolor=xp.SURFACE, linewidth=1)
            xp.errbar(ax, max(lo, 0), min(hi, 100), yy, h * 0.22)
            ax.scatter(seeds, [yy] * len(seeds), s=9, color=xp.SURFACE, edgecolor=INK, linewidth=0.6, zorder=3)
            ax.text(max([hi] + seeds) + 1.2, yy, f"{m:.1f}", va="center", fontsize=6.5, color=INK2)
    if chance is not None:
        ax.axvline(chance, color=INK2, linestyle=(0, (3, 2)), linewidth=0.7, zorder=0)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, xmax)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel(xlabel)
    xp.style(ax)


def boot_dots(ax, labels, tests, xlabel, color=MAROON):
    """Paired differences, one row per label: the pooled mean with its bootstrap interval over paraphrase groups
    (the interval reported in the text), capped, plus one dot per seed. tests[label] = mean_test result."""
    ys = list(range(len(labels)))[::-1]
    xs = [0.0]
    for y, lab in zip(ys, labels):
        t = tests[lab]
        m, lo, hi = t["diff"] * 100, t["ci"][0] * 100, t["ci"][1] * 100
        seeds = [v * 100 for v in t["per_seed"].values()]
        ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="butt", zorder=2)
        for x in (lo, hi):
            ax.plot([x, x], [y - 0.16, y + 0.16], color=color, linewidth=2, zorder=2)
        ax.scatter(seeds, [y] * len(seeds), s=12, color=xp.SURFACE, edgecolor=color, linewidth=0.9, zorder=3)
        ax.scatter([m], [y], s=36, color=color, edgecolor=xp.SURFACE, linewidth=1, zorder=4)
        right = max([hi] + seeds)
        ax.text(right, y, "  " + f"{m + 0.0:+.1f}".replace("-0.0", "+0.0"), ha="left", va="center",
                fontsize=6.5, color=INK2)
        xs += [lo, hi, right + 6] + seeds
    ax.axvline(0, color=INK2, linewidth=0.8, zorder=0)
    pad = 0.05 * (max(xs) - min(xs) or 10)
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_yticks(ys, labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel(xlabel)
    xp.style(ax)


def plt_setup():
    return xp.plt_setup()


def save(fig, folder, name, model):
    out = WORK / folder / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}_{tag(model)}.png"
    fig.patch.set_facecolor(xp.SURFACE)
    fig.savefig(path, dpi=200, facecolor=xp.SURFACE, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("wrote", path)
    return path.relative_to(WORK / folder).as_posix()


def coef_plot(ax, labels, est, lo, hi, xlabel, colors=None):
    """Point estimates with 95% intervals, one row per label."""
    ys = list(range(len(labels)))[::-1]
    for k, (y, e, a, b) in enumerate(zip(ys, est, lo, hi)):
        c = (colors or [MAROON] * len(labels))[k]
        ax.plot([a, b], [y, y], color=c, linewidth=2.2, solid_capstyle="round")
        ax.scatter([e], [y], s=36, color=c, edgecolor=xp.SURFACE, zorder=3)
        ax.text(b, y, f"  {e:+.2f}", va="center", fontsize=6.5, color=INK2)
    ax.axvline(0, color=INK2, linewidth=0.8, zorder=0)
    ax.set_yticks(ys, labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel(xlabel)
    xp.style(ax)


def write_report(folder, model, title, hypothesis, null, body, figures):
    """results_<model>.md in the hypothesis folder: the hypotheses, the numbers, the verdicts, the figures."""
    lines = [f"# {title}: results for {model}" + ("" if SPLIT == "dev" else f", {SPLIT} split"), "",
             "Generated by `experiment.py`; the design and the reasoning behind it are in [README.md](README.md).", "",
             f"**Hypothesis.** {hypothesis}", "", f"**Null hypothesis (H0).** {null}", ""]
    lines += body
    if figures:
        lines += ["", "## Figures", ""] + [f"![{f}]({f})" for f in figures]
    out = WORK / folder / f"results_{tag(model)}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out)
    return out


# ---------- command line ----------

def cli(description, conditions, analyze, argv=None):
    """`run` sends this hypothesis's new conditions for every seed, then analyses;
    `analyze` only analyses (Stage A always works; Stage B once its conditions have been run)."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "analyze"):
        s = sub.add_parser(name)
        s.add_argument("--model", default="gemma-4-E4B-q4", help="model name the server expects, or 'mock'")
        s.add_argument("--ref-model", help="model whose stored seed runs Stage A reads (default: --model)")
        s.add_argument("--seeds", default="0,1,2")
        s.add_argument("--split", default="dev")
        s.add_argument("--work-dir", help="write results, figures and reports here instead of this folder")
        if name == "run":
            s.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
            s.add_argument("--temperature", type=float, default=0.7)
            s.add_argument("--answer-cap", type=int, default=16)
            s.add_argument("--token-param", default="max_tokens", choices=["max_tokens", "max_completion_tokens"])
            s.add_argument("--plain-api", action="store_true", help="send no llama.cpp/vLLM extras")
            s.add_argument("--extra-body", help="JSON merged into every request")
            s.add_argument("--workers", type=int, default=4, help="requests at once; match the server's --parallel")
            s.add_argument("--limit", type=int, help="about this many questions (whole paraphrase groups); for trials")
    args = p.parse_args(argv)
    args.seed_list = [int(s) for s in args.seeds.split(",")]
    if len(args.seed_list) != 3:
        print(f"note: {len(args.seed_list)} seeds given; the design calls for three (0,1,2)")
    global WORK, SPLIT
    if args.work_dir:
        WORK = Path(args.work_dir).resolve()
    SPLIT = args.split
    if SPLIT != "dev":
        print(f"note: Stage A reads relmap's stored seed runs, which cover dev only; on {SPLIT} only Stage B "
              "has data")
    args.ref_model = args.ref_model or args.model
    if args.cmd == "run" and conditions:
        run_conditions(conditions, args)
    analyze(args)
    return args
