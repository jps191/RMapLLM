# H8: the source list is too far from the answer

## What this tests

In a list-then-answer reply, the source list comes first and the answer comes after all four candidate lists. A 4B model answering a one-token decision may attend poorly to text written many lines earlier. This test asks whether the **distance** between the source list and the answer contributes to the harm.

Step-by-step (594 words) and restate (621 words) are longer than listing and still do better, which argues against distance. But their reasoning keeps the comparison close to the answer, so the question remains open.

## Hypothesis

By the time the model writes the letter, the source list is far back in the reply. Replies with more text between the source list and the answer should be less accurate, and moving the source list next to the answer should raise accuracy.

## Null hypothesis (H0)

Distance does not matter. With story size held fixed, accuracy does not fall as the distance grows, and placing the source list last or repeating it before the answer leaves accuracy unchanged.

## Method

### Stage A: association (stored replies, seeds 0–2)

- **Distance:** the number of words between the end of the source list and the answer line in each stored list-then-answer reply (`common.reply_layout`).
- **Model:** logistic regression of correctness on log(1 + distance), with story size (2–5 relationships) as fixed effects. Seeds pooled, standard errors clustered by paraphrase group; per-seed slopes also reported. The same model is fitted for look-alike picks.
- **Figure:** accuracy by distance tercile, with terciles taken within each story size.

### Stage B: moving the source list (new requests, seeds 0–2)

| Condition | Order in the reply |
|---|---|
| `ctl_extract` | Source, A, B, C, D, answer (relmap's wording) |
| `extract_source_last` | A, B, C, D, Source, answer |
| `extract_repeat` | Source, A, B, C, D, the source list copied again under "Source again", answer |

relmap's list parser reads all three layouts. A heading that returns to an already-listed story is skipped as a comparison, so `extract_repeat`'s copy doesn't overwrite the first list. The manipulation check reports the median distance in each condition.

**Primary test:** accuracy, `extract_source_last − ctl_extract`. Paired by question and seed; sign-flip permutation p and bootstrap CI over paraphrase groups. Predicted positive.

**Secondary test:** `extract_repeat − ctl_extract`, and look-alike picks for both.

## Why this method tests the hypothesis

- **Stage A checks whether distance and errors go together**, with story size held fixed. Larger stories are both longer and harder, so this control is needed.
- **Stage B shrinks the distance directly, in two different ways.**
  - **Same content:** the lists contain the same relationships and the same answer format, so the only intended change is where the source list sits.
  - **No H1 confound:** neither change touches the order of lines within a list.
- **The two manipulations have different side effects.** Putting the source last changes the reading order; repeating adds emphasis. If both help, distance is the common factor.

## Decision rule

**H8 is supported** if `extract_source_last` (and ideally `extract_repeat`) beats `ctl_extract` with p < 0.05 and the direction holds in at least two of the three seeds. Stage A alone cannot separate distance from how much the model chose to write.

## Limitations

- **Stage A has little power.** List-then-answer is right on about one question in ten.
- **Distance is partly chosen by the model.** It reflects verbosity, which may track how hard the model found the question.
- **`extract_source_last` makes the model read the candidates before the source**, a change beyond distance. `extract_repeat` keeps the original order but adds a second copy of the source list.

## Run

```
python Listing_Hypothesis_Testing/H8_source_distance/experiment.py analyze   # Stage A only
python Listing_Hypothesis_Testing/H8_source_distance/experiment.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
```

Stage B sends 3 conditions × 3 seeds × 122 questions = 1,098 requests (`ctl_extract` is shared).
