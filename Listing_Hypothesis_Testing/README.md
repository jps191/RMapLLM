# Why does listing relationships, then answering in the same reply, hurt?

With Gemma 4 E4B, listing every relationship and then answering in one reply scores 7.4% on dev, below chance and far below step-by-step reasoning (43.4%). 104 of its 113 wrong answers are the look-alike distractor. This folder tests ten explanations, one per subfolder. Each subfolder holds:

- `README.md`: what the hypothesis tests, the hypothesis and null hypothesis, the method, why the method is a valid test, the decision rule and the limitations;
- `experiment.py`: the program that runs the test and analyses it;
- `results_<model>.md` and `figures/`: written by the program, with every number, the verdict and the graphs.

| Folder | Hypothesis | Stage A (stored replies) | Stage B (new requests) |
|---|---|---|---|
| [H1_line_alignment](H1_line_alignment/) | the model compares lists line by line | choice model: does line alignment predict the pick? | same lists, lines shuffled / true match aligned |
| [H2_mention_order_pairing](H2_mention_order_pairing/) | characters are paired by mention order, not role | which pairing the model writes in `map` replies | look-alike rewritten in the other voice × neutral names |
| [H3_shared_reading_errors](H3_shared_reading_errors/) | shared reading mistakes make the look-alike fit | picks by what the model's own lists support (Gemma and Qwen) | none |
| [H4_no_comparison_step](H4_no_comparison_step/) | the prompt never asks for a comparison | what follows the lists | 2 × 2: reasoning after the lists × same reply / second request |
| [H5_comparison_wording](H5_comparison_wording/) | the comparison wording asks for a line diff | none | five instructions after the same lists |
| [H6_stories_in_context](H6_stories_in_context/) | the stories in view bring back the surface pull | none | same lists with and without the stories |
| [H7_list_as_deliverable](H7_list_as_deliverable/) | the list is treated as the deliverable | words written after the lists | lists framed as working notes |
| [H8_source_distance](H8_source_distance/) | the source list is too far from the answer | accuracy vs distance | source listed last / repeated before the answer |
| [H9_lookalike_replaced](H9_lookalike_replaced/) | the look-alike's resemblance causes the whole listing penalty | none | look-alike replaced by a same-structure distractor in another setting, under direct / step-by-step / list prompts |
| [H10_remaining_gap](H10_remaining_gap/) | without a look-alike, the remaining penalty is a missing comparison, not misreading | the model's own lists vs its answers | comparison step / correct lists supplied / stories removed, all with the look-alike replaced |

## Shared design

- **Three seeds.** Every stage uses seeds 0, 1 and 2 at temperature 0.7.
  - **Stage A** reads relmap's stored seed runs, `results/seeds/<model>/think_off/seed{0,1,2}.jsonl`.
  - **Stage B** sends new requests with the same settings: thinking off, llama.cpp prompt cache off, a 3000-token cap for replies that write before answering and 16 tokens for answer-only replies.
  - **Reporting:** per-seed values are shown as dots in every figure and listed in every report.
- **Controls sent in the same run.** Stage B never compares against replies stored weeks earlier, so server-version or parser changes can't look like effects.
  - **Same-run copies of relmap's prompts:** `ctl_extract`, `ctl_extract_neutral` and `ctl_lists_named` re-send them word for word. A check confirms the text is identical to `relmap.evaluate.prompt` on all 397 questions.
  - **Same lists for every second request:** second requests (`lists_*`) are built from the same seed's `ctl_extract` reply, so the lists the model sees are identical across conditions.
- **Paired tests over paraphrase groups.**
  - **Pairing:** a comparison pairs two conditions on the same question and seed.
  - **Statistics:** the difference pools the three seeds. Its 95% interval comes from a bootstrap and its p-value from a sign-flip permutation test (20,000 draws), both over paraphrase groups, so a question and its reworded twin are never treated as independent. This is the paper's convention.
  - **Regressions** (H1, H8) use cluster-robust standard errors over the same groups.
- **Decision rule.** H0 is rejected at α = 0.05 only in the direction the hypothesis predicts; each report also says how many of the three seeds agree. A significant effect in the opposite direction is reported as contradicting the hypothesis.
- **Stage A shows association; Stage B shows cause.** Where a hypothesis has both, the verdict on the hypothesis rests on Stage B.
- **Manipulation checks.** Every Stage B report confirms that the manipulation did what it was meant to, for example that shuffling changed the line order or that putting the source last shortened the distance to the answer.

## Running

Requirements are the same as relmap's (numpy, matplotlib); there's nothing else to install.

```
# Stage A of every hypothesis (stored replies; no server needed). Already run for gemma-4-E4B-q4.
python Listing_Hypothesis_Testing/run_all.py analyze

# Stage B of every hypothesis: sends each new condition once (shared controls once), then analyses all eight.
# Start the model server as for relmap.experiments (llama.cpp, --parallel matching --workers).
python Listing_Hypothesis_Testing/run_all.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1 --workers 4

# A quick trial on about ten questions first
python Listing_Hypothesis_Testing/run_all.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1 --limit 10 --work-dir trial_dir

# One hypothesis only
python Listing_Hypothesis_Testing/H4_no_comparison_step/experiment.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
```

- **Resuming:** runs resume. Rerun the same command after an interruption.
- **Where results go:** new replies go to `Listing_Hypothesis_Testing/results/<model>/seed<k>.jsonl`.
- **Offline check:** `--model mock` runs the whole pipeline without a server (random answers, perfect lists) to check the plumbing. Use it with `--ref-model gemma-4-E4B-q4 --work-dir <somewhere else>` so it doesn't write into this folder.
- **Other splits:** `--split test` runs Stage B on the test split and keeps its results, figures and reports separate (suffix `_test`). Stage A has dev data only.

## Request budget (all of Stage B, three seeds, 122 dev questions)

16 new conditions × 3 seeds × 122 questions = **5,856 requests**:

| Kind | Count | Conditions |
|---|---|---|
| Controls | 3 | `ctl_extract`, `ctl_extract_neutral`, `ctl_lists_named` |
| Same-reply variants | 9 | `extract_voiceswap`, `extract_voiceswap_neutral`, `extract_cot`, `extract_compare`, `extract_defn`, `extract_pair`, `extract_goal`, `extract_source_last`, `extract_repeat` |
| Second requests | 4 | `lists_shuffled`, `lists_true_aligned`, `lists_direct`, `lists_with_stories` |

Most are reasoning-length replies, similar in cost to the existing seed runs.

H9 was added after that run and sends 5 more conditions × 3 seeds × 122 = **1,830 requests**: `ctl_cot`, `ctl_direct` (controls), and `extract_disguised`, `cot_disguised`, `direct_disguised`. A rerun of its two step-by-step conditions with a 12,000-token cap added 732 more (`ctl_cot_long`, `cot_disguised_long`).

H10 sends 4 conditions × 3 seeds × 122 = **1,464 requests**: `extract_cot_disguised`, `lists_named_disguised`, `gold_disguised`, `gold_cot_disguised`.

## Files

- `common.py`: everything the eight tests share:
  - prompt conditions and the story manipulations (voice swap, line shuffling, true-match alignment);
  - reply parsing (reusing relmap's parsers) and the request runner;
  - statistics (paired permutation and bootstrap tests, conditional and binary logit with cluster-robust SEs);
  - figure and report helpers.
- `run_all.py`: runs all eight.
