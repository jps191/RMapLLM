# H4: no comparison step between the lists and the answer

## What this tests

The extract prompt says *"First list every relationship … Then end with Answer: <letter>"*. It never asks the model to compare the lists. In the stored replies, about 93% go straight from the last list line to the answer line. The choice of letter is therefore a snap judgement made right after writing out text that primes the look-alike. This test asks whether that missing reasoning step causes the harm.

## Hypothesis

Listing hurts because nothing happens between the lists and the answer. Adding a step-by-step reasoning step after the lists should raise accuracy, whether the lists are in the same reply or shown again in a second request.

## Null hypothesis (H0)

A reasoning step after the lists makes no difference. Averaged over the two settings (same reply, second request), accuracy with step-by-step reasoning after the lists equals accuracy without it.

## Method

### Stage A: what follows the lists in stored replies (observational)

Each stored list-then-answer reply (seeds 0–2) is classed by the text between its last list line and its answer line:
- **nothing:** fewer than 5 words;
- **a comparison:** at least 10 words and comparison vocabulary (match, same, map, pair, structure, …);
- **a short remark:** anything else.

Accuracy and look-alike picks are reported for each class.

### Stage B: a 2 × 2 factorial (new requests, seeds 0–2)

| | no reasoning after the lists | step-by-step after the lists |
|---|---|---|
| **same reply** (stories in view) | `ctl_extract` — relmap's extract prompt | `extract_cot` — same list instruction, then "think step by step" |
| **second request** (lists only) | `lists_direct` — the lists, "reply with only Answer: <letter>" (16-token cap, like `gold_llm`) | `ctl_lists_named` — the lists, "think step by step" (relmap's `lists_named`) |

- **Same lists across cells:** the second-request cells show the lists from the same seed's `ctl_extract` reply.
- **Wording pairs:** the two second-request prompts are worded exactly like relmap's `gold_llm` / `gold_cot` pair.

**Primary test:** the main effect of reasoning, `((extract_cot − ctl_extract) + (ctl_lists_named − lists_direct)) / 2`. Computed per question and seed; sign-flip permutation p and bootstrap CI over paraphrase groups.

**Also reported:**
- the two simple effects;
- their interaction;
- a manipulation check: median words written after the lists.

## Why this method tests the hypothesis

- **The reasoning step is the only thing the columns change.**
  - **What varies:** within each row, the two cells differ only in the final instruction. The lists, the definitions and the setting are held constant.
  - **What it shows:** a difference between the columns can only come from adding the reasoning step.
- **Testing in two settings guards against the effect depending on one context.** The settings differ in whether the stories are in view and whether the lists are the model's current output.
- **The factorial also gives the setting effect**: second request vs same reply, which is the question H6 tests directly.
- **The observational result can't settle this alone.** In Stage A, the model chooses when to compare. Stage B decides who compares.

## Decision rule

**H4 is supported** if:
- the main effect is positive with p < 0.05;
- both simple effects are positive;
- the direction holds in at least two of the three seeds.

## Limitations

- **Step-by-step adds length as well as a comparison.** The paper's controls (brief reasoning and restating beat listing at similar or shorter length) argue against length alone.
- **`extract_cot`'s wording** differs from relmap's `cot` by including the list instruction. It's the closest same-reply version.

## Run

```
python Listing_Hypothesis_Testing/H4_no_comparison_step/experiment.py analyze   # Stage A only
python Listing_Hypothesis_Testing/H4_no_comparison_step/experiment.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
```

Stage B sends 4 conditions × 3 seeds × 122 questions = 1,464 requests (controls shared).
