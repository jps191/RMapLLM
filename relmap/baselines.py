"""Baselines that use no language model and no training.

    python -m relmap.baselines                 # dev split
    python -m relmap.baselines --split all --json results/baselines.json

Baselines:
  random          uniform guess; expected 25%, interval from 2000 simulated guessers
  always A..D     always the same letter
  tfidf_most      candidate with the highest TF-IDF cosine similarity to the source
  tfidf_least     candidate with the lowest TF-IDF cosine similarity to the source
  length          candidate whose word count is closest to the source's
  emb_<model>_most / _least   (with --embed) candidate with the highest / lowest cosine similarity of
                  sentence embeddings to the source, from a local Ollama embedding model, e.g.
                  --embed all-minilm,nomic-embed-text (ollama pull <model> first)
Ties are broken by letter order. Intervals: bootstrap over paraphrase groups, as in relmap.evaluate.
"""
import argparse
import json
import math
import random
import re
import urllib.request
from collections import Counter, defaultdict

from relmap.evaluate import ci

tok = lambda s: re.findall(r"\w+", s.lower())


def load(path, split):
    qs = [json.loads(line) for line in open(path, encoding="utf-8")]
    return [q for q in qs if split == "all" or q["split"] == split]


def tfidf(qs):
    """TF-IDF vectoriser fitted on every story in the given questions (no labels used)."""
    docs = [tok(s["text"]) for q in qs for s in [q["source"], *q["candidates"]]]
    df = Counter(w for d in docs for w in set(d))
    idf = {w: math.log(len(docs) / n) + 1 for w, n in df.items()}

    def vec(text):
        return {w: c * idf[w] for w, c in Counter(tok(text)).items()}

    def cos(a, b):
        dot = sum(x * b.get(w, 0) for w, x in a.items())
        return dot / (math.sqrt(sum(x * x for x in a.values())) * math.sqrt(sum(x * x for x in b.values())))

    return lambda q: [cos(vec(q["source"]["text"]), vec(c["text"])) for c in q["candidates"]]


# nomic-embed-text expects a task prefix; "clustering: " is its prefix for symmetric text similarity
EMBED_PREFIX = {"nomic-embed-text": "clustering: "}


def embedder(model, url, texts):
    """{text: unit vector} from an Ollama embedding model, fetched in batches."""
    texts, out = sorted(set(texts)), {}
    for k in range(0, len(texts), 64):
        batch = texts[k:k + 64]
        body = json.dumps({"model": model, "input": [EMBED_PREFIX.get(model, "") + t for t in batch]}).encode()
        req = urllib.request.Request(url.rstrip("/") + "/api/embed", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            vecs = json.load(r)["embeddings"]
        for t, v in zip(batch, vecs):
            n = math.sqrt(sum(x * x for x in v))
            out[t] = [x / n for x in v]
    return out


def embedding_sims(qs, model, url):
    vec = embedder(model, url, [s["text"] for q in qs for s in [q["source"], *q["candidates"]]])
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    return lambda q: [dot(vec[q["source"]["text"]], vec[c["text"]]) for c in q["candidates"]]


def pickers(qs, embed=(), url="http://127.0.0.1:11434"):
    sims = tfidf(qs)
    letters = "ABCD"
    out = {f"always {L}": (lambda q, L=L: L) for L in letters}
    out["tfidf_most"] = lambda q: letters[max(range(4), key=lambda i: (sims(q)[i], -i))]
    out["tfidf_least"] = lambda q: letters[min(range(4), key=lambda i: (sims(q)[i], i))]
    out["length"] = lambda q: letters[min(range(4), key=lambda i: (
        abs(len(tok(q["candidates"][i]["text"])) - len(tok(q["source"]["text"]))), i))]
    for model in embed:
        es = embedding_sims(qs, model, url)
        out[f"emb_{model}_most"] = lambda q, es=es: letters[max(range(4), key=lambda i: (es(q)[i], -i))]
        out[f"emb_{model}_least"] = lambda q, es=es: letters[min(range(4), key=lambda i: (es(q)[i], i))]
    return out


def role_of(q, letter):
    return next(c["role"] for c in q["candidates"] if c["label"] == letter)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/questions.jsonl")
    p.add_argument("--split", default="dev", help="dev, test_familiar, test_heldout_shape, test_heldout_domain or all")
    p.add_argument("--json", help="also write the numbers to this file")
    p.add_argument("--embed", default="", help="comma-separated Ollama embedding models, e.g. all-minilm,nomic-embed-text")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = p.parse_args()
    qs = sorted(load(args.data, args.split), key=lambda q: q["id"])
    results = {}

    # random: expected 25%; the interval is the spread of 2000 simulated guessers' accuracy
    rng = random.Random(0)
    sims = sorted(sum(rng.random() < 0.25 for _ in qs) / len(qs) for _ in range(2000))
    results["random"] = {"accuracy": 0.25, "ci": [sims[50], sims[1949]], "picked": {}}

    for name, pick in pickers(qs, [m for m in args.embed.split(",") if m], args.ollama_url).items():
        by_group, roles = defaultdict(list), Counter()
        for q in qs:
            letter = pick(q)
            by_group[q["paraphrase_group"]].append(letter == q["answer"])
            roles[role_of(q, letter)] += 1
        acc = sum(v for g in by_group.values() for v in g) / len(qs)
        results[name] = {"accuracy": acc, "ci": list(ci(by_group)), "picked": dict(roles)}

    print(f"Baselines on {args.split} ({len(qs)} questions). Picked = which candidate the baseline chose.\n")
    print(f"{'baseline':<28} {'accuracy':>8}   95% CI          picked")
    for name, r in results.items():
        lo, hi = r["ci"]
        picked = ", ".join(f"{k} {v}" for k, v in sorted(r["picked"].items()))
        print(f"{name:<28} {r['accuracy']:>7.1%}   {lo:5.1%} to {hi:5.1%}   {picked}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"split": args.split, "n": len(qs), "baselines": results}, f, indent=1)
        print("\nwrote", args.json)


if __name__ == "__main__":
    main()
