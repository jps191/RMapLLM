# H7: the list is treated as the deliverable

## What this tests

*"First list every relationship … under the headings Source, A, B, C and D"* reads like a transcription task. The model may spend its effort on getting the lists right and treat the answer line as an afterthought rather than something the lists are for. This is different from H4: H4 says the model needs to be *told* to compare; H7 says it would use its lists without being told if it understood they were working notes for the answer.

## Hypothesis

The extract instruction frames the lists as the deliverable. Framing them as working notes for finding the analogous candidate, without asking for any comparison, should make the model use them: more reasoning after the lists and higher accuracy.

## Null hypothesis (H0)

Framing makes no difference. With the same list instruction and no request to compare, presenting the lists as working notes for the task leaves accuracy, and the amount written after the lists, unchanged.

## Method

### Stage A: descriptive (stored replies, seeds 0–2)

How list-then-answer replies end:
- the share that go straight from the last list line to the answer (fewer than 5 words between them);
- the distribution of words written after the lists;
- reply length and cut-off rates compared with step-by-step replies.

### Stage B: framing (new requests, seeds 0–2)

| Condition | Instruction |
|---|---|
| `ctl_extract` | relmap's wording: "First list every relationship … Then end with … Answer: <letter>" |
| `extract_goal` | "Your task is to find the candidate that is analogous to the source. As working notes for that task, first list every relationship … Then end with … Answer: <letter>" |

The list instruction and the final line are word for word the same. Neither asks for a comparison.

**Primary test:** accuracy, `extract_goal − ctl_extract`. Paired by question and seed; sign-flip permutation p and bootstrap CI over paraphrase groups. Predicted positive.

**Mechanism checks:**
- the share of replies that write a comparison after the lists;
- words written after the lists;
- look-alike picks.

## Why this method tests the hypothesis

- **Framing is the only change.** The two prompts differ only in how the lists are framed; the list instruction, the stories and the answer format are identical.
- **Neither prompt asks for a comparison.** So a gain can't come from the model being told to compare (H4); it can only come from framing.
- **The mechanism checks show how a gain happened.** H7 predicts the gain comes with more reasoning after the lists, i.e. the model starts using its lists unprompted.
- **Reading the outcomes:**

| Accuracy | Reasoning after the lists | Interpretation |
|---|---|---|
| Up | Up | Supports H7 |
| No change | No change | Points to H4: the model needs to be told |
| Up | No change | The goal sentence helped by another route, e.g. as a reminder |

## Decision rule

**H7 is supported** if:
- `extract_goal` beats `ctl_extract` with p < 0.05;
- the direction holds in at least two of the three seeds;
- more replies write something after the lists.

**Stage A cannot reject H0 on its own:** a reply that stops at the lists fits H4 and H7 alike.

## Limitations

- **The goal sentence partly repeats the base prompt** ("Exactly one candidate is analogous to the source"). A positive result could come from the reminder rather than the framing as such.
- **One wording of the framing** is tested.

## Run

```
python Listing_Hypothesis_Testing/H7_list_as_deliverable/experiment.py analyze   # Stage A only
python Listing_Hypothesis_Testing/H7_list_as_deliverable/experiment.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
```

Stage B sends 2 conditions × 3 seeds × 122 questions = 732 requests (`ctl_extract` is shared).
