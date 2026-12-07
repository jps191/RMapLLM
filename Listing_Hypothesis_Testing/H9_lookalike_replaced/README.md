# H9: the listing penalty comes from the look-alike's resemblance to the source

## What this tests

Every question has three wrong candidates. Two of them (direction flip, type swap) are set in another domain with other names. The third, the look-alike, copies the source's setting, names and wording and changes one relationship. List-then-answer picks the look-alike about 80% of the time.

H2 and H6 showed that the look-alike's surface cues pull the model. This test asks a broader question: **is the look-alike the whole reason listing does badly?** It replaces the look-alike with a candidate that is wrong in exactly the same way but looks like the other distractors. If listing still does worse than step-by-step reasoning, something about listing hurts even without a look-alike.

## Hypothesis

List-then-answer does badly because one distractor is a near copy of the source. With that distractor replaced by one of the same structure that does not resemble the source, list-then-answer accuracy should rise and its gap to step-by-step reasoning should shrink.

## Null hypothesis (H0)

The resemblance does not matter. With the look-alike replaced, the gap between step-by-step and list-then-answer accuracy is the same as with the original look-alike.

## Method

### The replacement (`common.disguise`)

For each question, the look-alike's relationship graph is kept exactly. It is then rendered again with relmap's own generator (`relmap.realize`):
- in a domain that no other story in the question uses;
- with that domain's names, drawn at random;
- with freshly drawn sentence forms, sentence order, intro and connectives.

The new story keeps the look-alike's letter, so answer positions don't change. Checks run on every question:
- the story parses back to its relationships (`relmap.realize.parse`);
- its graph is isomorphic to the look-alike's and not to the source's, so it is still wrong, for the same reason;
- it shares no names or setting with the source.

Its TF-IDF similarity to the source drops from 0.96 to 0.05, the level of the other two distractors. Paraphrase twins get the same setting and names but different wording, as relmap builds them.

### Conditions (new requests, seeds 0–2, relmap's wordings)

| Prompt | Original question | Look-alike replaced |
|---|---|---|
| Direct answer | `ctl_direct` | `direct_disguised` |
| Step-by-step | `ctl_cot` | `cot_disguised` |
| List, then answer | `ctl_extract` | `extract_disguised` |

**Primary test.** The *listing penalty* is step-by-step accuracy minus list-then-answer accuracy, on the same question and seed. The test is the change in that penalty, `(cot_disguised − extract_disguised) − (ctl_cot − ctl_extract)`, computed per question and seed. Sign-flip permutation p and bootstrap CI over paraphrase groups. Predicted negative.

**Secondary tests:**
- `extract_disguised − ctl_extract` accuracy (predicted positive), and picks of the look-alike's slot;
- the same contrast for step-by-step and for direct answers;
- list-then-answer against direct answering, with and without the look-alike;
- where the answers go: the share of replies picking each candidate, per condition.

## Why this method tests the hypothesis

- **Only the resemblance changes.** The replacement has the look-alike's exact relationship structure, so the question has the same number of wrong answers, wrong in the same ways. The prompts are relmap's, word for word.
- **The interaction separates the look-alike from difficulty.** Removing the look-alike may make every prompt more accurate. The question is whether it helps listing *more* than step-by-step, which is what the change in the penalty measures.
- **Reading the outcomes:**

| Change in the penalty | Interpretation |
|---|---|
| Shrinks to about zero | The look-alike's resemblance explains the whole listing penalty |
| Shrinks, but a penalty remains | The resemblance explains part of it; listing hurts even without a look-alike |
| No change | The resemblance is not why listing does badly; the penalty would appear with any distractors |

## Decision rule

**H9 is supported** if the penalty shrinks with p < 0.05 and the direction holds in at least two of the three seeds.

## Limitations

- **Another distractor in a foreign setting.** The replacement makes the question easier in general, so the direct and step-by-step contrasts are needed to read the list-then-answer gain.
- **Two cues removed at once.** Names, setting and wording are removed together. H2 separates names from wording; this test does not.
- **`ctl_extract` is reused from the main run** made earlier with the same server and settings, rather than re-sent alongside the new conditions.

## Run

```
python Listing_Hypothesis_Testing/H9_lookalike_replaced/experiment.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
```

Stage B sends 5 new conditions × 3 seeds × 122 questions = 1,830 requests. `ctl_extract` is shared with the other tests; two of the five are answer-only.
