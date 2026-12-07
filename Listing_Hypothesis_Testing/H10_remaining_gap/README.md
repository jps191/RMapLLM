# H10: what is left of the listing penalty without a look-alike

## What this tests

H9 replaced the look-alike with a distractor of the same structure that does not resemble the source. List-then-answer rose from 12.0% to 37.7%, but step-by-step reached 59.0% on the same questions (12,000-token cap), so a gap of about 21 points remains. This test asks where that remainder comes from. There are three candidates:

- **No comparison.** The model writes its lists and answers without comparing them (H4).
- **Reading errors.** The lists are wrong: only about 31% of replies list every relationship correctly, and most errors are reversed directions.
- **Stories in view.** The stories still influence the answer even without a near copy of the source (H6).

## Hypothesis

Without a look-alike, the remaining penalty is mainly a missing comparison, not misreading:
- asking for step-by-step reasoning after the lists should close most of the gap to step-by-step without lists;
- with the correct lists supplied, answering without reasoning should still do poorly, and reasoning over them should do well.

## Null hypothesis (H0)

A comparison step does not help. With the look-alike replaced, lists followed by step-by-step reasoning are no more accurate than lists followed directly by the answer.

## Method

### Part 0: what the lists already contain (no new requests)

For each `extract_disguised` reply (H9):
- whether every list is exactly right, and the model's accuracy when they are and when they are not;
- what relmap's matcher (`code_match`) picks from the model's own lists, and how often the model's answer agrees.

If the model used its lists, accuracy would be much higher with perfect lists than with flawed ones.

### New requests (seeds 0–2, all on the questions with the look-alike replaced)

| Condition | The model sees | Asked to |
|---|---|---|
| `direct_disguised` (H9) | stories | answer |
| `extract_disguised` (H9) | stories | list, then answer |
| `extract_cot_disguised` | stories | list, then think step by step |
| `lists_named_disguised` | its own lists from `extract_disguised`, no stories (fresh request) | think step by step |
| `cot_disguised_long` (H9) | stories | think step by step |
| `gold_disguised` | the correct lists, no stories | answer |
| `gold_cot_disguised` | the correct lists, no stories | think step by step |

- **Prompts:** relmap's wordings throughout. `gold_*` use relmap's `gold` and `gold_cot` prompts word for word.
- **Caps:** every reasoning reply has a 12,000-token cap, so cut-offs cannot drive the comparisons (see H9).

### Tests

All tests pair conditions on the same question and seed; p-values come from a sign-flip permutation test and CIs from a bootstrap, both over paraphrase groups.

1. **Comparison step (primary).** `extract_cot_disguised − extract_disguised`, predicted positive. Then the gap left after asking for a comparison: `cot_disguised_long − extract_cot_disguised`.
2. **Reading or comparing.**
   - `gold_disguised − extract_disguised`: do perfect lists help without reasoning?
   - `gold_cot_disguised − gold_disguised`: the value of reasoning when reading is perfect.
   - `gold_cot_disguised − cot_disguised_long`: the cost of reading errors when the model reasons.
3. **Stories in view.** `lists_named_disguised − extract_cot_disguised`.

## Why this method tests the hypothesis

- **One factor at a time.** Each pair of conditions differs in one thing: whether a comparison is asked for, whether the lists are the model's or correct, or whether the stories are in the prompt.
- **Correct lists remove reading as a cause.** With them supplied, any failure left must come from comparing. Without reasoning, the model has to compare in a single step; with reasoning, it can compare explicitly.
- **Reading the outcomes:**

| Result | Interpretation |
|---|---|
| Comparison step closes the gap; correct lists alone don't help | The remainder is a missing comparison |
| Correct lists with reasoning far above the stories with reasoning | Reading errors cost accuracy even when the model compares |
| Fresh request without the stories beats the same reply | The stories in the prompt still hurt without a look-alike |

## Decision rule

**H10 is supported** if `extract_cot_disguised` beats `extract_disguised` with p < 0.05 and the direction holds in at least two of the three seeds. Most of the remaining gap should close, and `gold_disguised` should stay well below `gold_cot_disguised`.

## Limitations

- **`lists_named_disguised` sees different lists** from those `extract_cot_disguised` writes, so the stories test also includes sampling differences between lists.
- **Correct lists also change the format.** `gold_*` show relationships instead of stories, so they test comparing in that format, not reading alone.
- **Reused conditions come from the H9 run.** `direct_disguised`, `extract_disguised` and `cot_disguised_long` were sent with the same server and settings.

## Run

```
python Listing_Hypothesis_Testing/H10_remaining_gap/experiment.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
```

Run H9 first. H10 sends 4 conditions × 3 seeds × 122 = 1,464 requests; reasoning replies need a server context of about 13,000 tokens per slot (the run checks this before sending).
