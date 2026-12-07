"""Run all eight hypothesis tests.

    python Listing_Hypothesis_Testing/run_all.py analyze
        Stage A of every hypothesis (stored replies; no server needed), plus Stage B wherever its
        conditions have already been run.

    python Listing_Hypothesis_Testing/run_all.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
        Sends every new condition of every hypothesis once (shared controls are sent once, not per
        hypothesis) for seeds 0, 1 and 2, then analyses all eight. Resumes after an interruption.

Add --limit 10 to `run` for a quick trial on about ten questions.
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Listing_Hypothesis_Testing import common as C  # noqa: E402

FOLDERS = ["H1_line_alignment", "H2_mention_order_pairing", "H3_shared_reading_errors", "H4_no_comparison_step",
           "H5_comparison_wording", "H6_stories_in_context", "H7_list_as_deliverable", "H8_source_distance",
           "H9_lookalike_replaced", "H10_remaining_gap"]
MODULES = [importlib.import_module(f"Listing_Hypothesis_Testing.{f}.experiment") for f in FOLDERS]


def analyze_all(args):
    for f, m in zip(FOLDERS, MODULES):
        print(f"\n===== {f} =====")
        m.analyze(args)


if __name__ == "__main__":
    conds = list(dict.fromkeys(c for m in MODULES for c in m.NEW))
    C.cli(__doc__, conds, analyze_all)
