"""Rerun only the replies that hit the output cap, with a higher cap, and report accuracy with them replaced.

    python -m relmap.rerun_cutoffs run    results/gemma-4-E4B-q4.jsonl --condition gold_cot --cap 8000
    python -m relmap.rerun_cutoffs report results/gemma-4-E4B-q4.jsonl --condition gold_cot

The reruns go to a separate file (<results>.<condition>_cap<cap>.jsonl by default), so the original results
are never changed. Each rerun uses the stored row's prompt condition, temperature, seed and extra request
body; only the cap differs. Start the model server as for relmap.evaluate run.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from relmap import evaluate as ev
from relmap.verify import load


def default_out(path, cond, cap):
    p = Path(path)
    return p.with_name(f"{p.stem}.{cond}_cap{cap}.jsonl")


def cut_rows(path, cond):
    """The stored rows of `cond` that were cut off at the cap, one per question."""
    rows = {r["id"]: r for r in load(path) if r["condition"] == cond and r.get("cut_off")}
    return [rows[i] for i in sorted(rows)]


def run(a):
    qs = {q["id"]: q for q in load(a.data)}
    out = Path(a.out or default_out(a.path, a.condition, a.cap))
    done = {r["id"] for r in load(out)} if out.exists() else set()
    todo = [r for r in cut_rows(a.path, a.condition) if r["id"] not in done]
    print(f"{len(todo)} cut-off {a.condition} replies to rerun with a {a.cap}-token cap "
          f"({len(done)} already in {out})")
    with out.open("a", encoding="utf-8") as f:
        for n, old in enumerate(todo, 1):
            st = old.get("settings") or {}
            args = SimpleNamespace(model=old["model"], base_url=a.base_url, temperature=st.get("temperature", 0.0),
                                   token_param=st.get("token_param", "max_tokens"), extra_body=st.get("extra_body") or {},
                                   seed=st.get("seed"), answer_cap=16, reasoning_cap=a.cap)
            for r in ev.ask(qs[old["id"]], old["raw_condition"], args):
                if r["condition"] == a.condition:
                    f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"\r{n}/{len(todo)}", end="", flush=True)
    print(f"\nresults in {out}")
    report(a)


def report(a):
    out = Path(a.out or default_out(a.path, a.condition, a.cap))
    rerun = {r["id"]: r for r in load(out)} if out.exists() else {}
    rows = [r for r in load(a.path) if r["condition"] == a.condition]
    split_of = lambda r: "dev" if r["split"] == "dev" else "test"
    print(f"{a.condition}: original replies vs cut-off replies rerun with a {a.cap}-token cap "
          f"({len(rerun)} reruns in {out})\n")
    print(f"{'split':6s} {'n':>4s} {'cut off':>8s} {'rerun':>6s} {'still cut':>9s} {'acc before':>18s} {'acc after':>18s}")
    for name in ("dev", "test"):
        rs = sorted((r for r in rows if split_of(r) == name), key=lambda r: r["id"])
        if not rs:
            continue
        new = [rerun.get(r["id"], r) if r.get("cut_off") else r for r in rs]
        fmt = lambda xs: (lambda lo_hi: f"{sum(r['correct'] for r in xs) / len(xs):6.1%} "
                                        f"[{lo_hi[0]:.1%}, {lo_hi[1]:.1%}]")(
            ev.ci(ev.grouped(xs, lambda r: r["correct"])))
        cut = [r for r in rs if r.get("cut_off")]
        redone = [rerun[r["id"]] for r in cut if r["id"] in rerun]
        print(f"{name:6s} {len(rs):4d} {len(cut):8d} {len(redone):6d} {sum(r['cut_off'] for r in redone):9d} "
              f"{fmt(rs):>18s} {fmt(new):>18s}")
        if redone:
            print(f"       reruns: {sum(r['correct'] for r in redone)}/{len(redone)} right, "
                  f"median {sorted(r['output_tokens'] for r in redone)[len(redone) // 2]} output tokens")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        s = sub.add_parser(name)
        s.add_argument("path", help="stored results file")
        s.add_argument("--condition", default="gold_cot")
        s.add_argument("--cap", type=int, default=8000)
        s.add_argument("--out")
        s.add_argument("--data", default="data/questions.jsonl")
        if name == "run":
            s.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    a = p.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
