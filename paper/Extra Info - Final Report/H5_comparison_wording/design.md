# H5: the comparison wording asks for the wrong check

## What this tests

relmap's `extract_compare` asks the model to *"check each candidate's list against the source list"*. It scored 19.7%: better than listing alone (7.4%), far below reasoning over the same lists in a second request (40.4%). That wording invites a line-by-line diff, which favours candidates whose lines look like the source's: the look-alike and the direction flip. An analogy check instead needs the model to pair characters by role and then verify every relationship under that pairing. This test asks whether **what kind** of comparison the model is told to make matters, separately from **whether** it is told to compare (H4).

## Hypothesis

The line-check wording invites a line-by-line diff, so it does worse than an instruction to pair characters by role and check every relationship. It also produces more look-alike and direction-flip picks.

## Null hypothesis (H0)

The wording of the comparison step does not matter. The pairing instruction and the line-check instruction give the same accuracy and the same rate of look-alike or direction-flip picks.

## Method (new requests, seeds 0–2)

All five conditions are single replies that start with relmap's list instruction word for word. Only the instruction after the lists differs:

| Condition | After the lists |
|---|---|
| `ctl_extract` | nothing; answer |
| `extract_compare` | "check each candidate's list against the source list" (relmap's wording) |
| `extract_cot` | "think step by step" |
| `extract_defn` | "use the definition of analogy given above to decide which candidate's relationships can be paired one-to-one …" |
| `extract_pair` | "under the heading Pairings, pair every source character with the candidate character who plays the same role … and check whether every source relationship holds under that pairing" |

**Primary test:** accuracy, `extract_pair − extract_compare`. Paired by question and seed; sign-flip permutation p and bootstrap CI over paraphrase groups.

**Secondary test:** the share of answers that are the look-alike or the direction flip, `extract_compare − extract_pair` (predicted positive).

**Also reported:**
- each wording against `ctl_extract`;
- the median words written after the lists;
- for `extract_pair`, the pairing the model wrote for the true match, parsed with relmap's mapping parser: whether it is correct, and accuracy when it is right or wrong.

## Why this method tests the hypothesis

- **Only the post-list instruction varies.** Every condition gets the same stories, definitions and list instruction in one reply, so differences come from what the model is told to do with its lists.
- **The primary contrast isolates the kind of comparison.** Both sides of it ask for a comparison, so it tests the kind of comparison, not the presence of one. That keeps H5 separate from H4.
- **The error-mix test checks H5's specific mechanism.** A line diff should produce surface-type errors, so the test checks that, not just accuracy.
- **The pairing check confirms the instruction was followed**: that `extract_pair` replies actually contain role pairings, and whether a correct pairing goes with correct answers.

## Decision rule

**H5 is supported** if:
- `extract_pair` beats `extract_compare` with p < 0.05;
- the line-check wording produces more look-alike or direction-flip picks (p < 0.05);
- both hold in at least two of the three seeds.

The contrasts against `ctl_extract` are descriptive and not corrected for multiple comparisons.

## Limitations

- **The wordings differ in length and specificity**, not only in the kind of comparison. `extract_pair` asks for more output; the words-after-lists column shows how much.
- **One wording per idea.** A null result for one phrasing does not rule out others.

## Run

```
python Listing_Hypothesis_Testing/H5_comparison_wording/experiment.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
```

5 conditions × 3 seeds × 122 questions = 1,830 requests (`ctl_extract` and `extract_cot` are shared with other hypotheses).
