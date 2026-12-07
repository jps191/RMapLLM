# H6: keeping the stories in view brings back the surface pull

## What this tests

Comparing lists in the same reply as the stories (`extract_compare`, 19.7%) did about half as well as reasoning over the same lists in a fresh second request without the stories (`lists_named`, 40.4%). In the stories, the look-alike is nearly a copy of the source: a TF-IDF matcher picks it every time. This test asks whether having that text in view while comparing pulls the model back to surface similarity, independently of the lists.

## Hypothesis

The raw stories, where the look-alike is a near copy of the source, pull the model towards surface similarity. Showing the stories next to the same lists should lower accuracy and raise look-alike picks compared with the lists alone.

## Null hypothesis (H0)

Showing the stories next to the lists changes nothing. With the same lists and the same instruction, accuracy and the look-alike pick rate are the same with and without the stories.

## Method (new requests, seeds 0–2)

Two second requests, each showing the lists from the same seed's `ctl_extract` reply and asking the model to think step by step:

| Condition | Prompt |
|---|---|
| `ctl_lists_named` | relmap's `lists_named` prompt: definitions, the lists, the instruction |
| `lists_with_stories` | the same prompt with the source and candidate stories inserted above the lists, headed "Source story" / "Candidate stories" |

`extract_cot`, which writes the lists and then reasons step by step in one reply, is shown for reference when it has been run (H4/H5 run it).

**Primary test:** accuracy, `lists_with_stories − ctl_lists_named`. Paired by question and seed; sign-flip permutation p and bootstrap CI over paraphrase groups. Predicted negative.

**Secondary test:** look-alike picks, same contrast. Predicted positive.

## Why this method tests the hypothesis

- **One difference between conditions.** The two conditions show the same lists (same seed, same `ctl_extract` reply), the same definitions and the same instruction. They differ only in whether the stories are present.
- **Reading quality is identical.** Because both show the same lists, the difference can't come from better or worse reading.
- **It separates H6 from H4.** The only thing added is the stories, so the test separates "the stories pull the model" (H6) from "the model needs a separate step to compare" (H4).

## Decision rule

**H6 is supported** if:
- adding the stories lowers accuracy (p < 0.05);
- it raises look-alike picks;
- both hold in at least two of the three seeds.

## Limitations

- **The prompt gets longer** when the stories are added.
- **The stories are also correct information**: the model could use them to fix misread lists. That works *against* finding an H6 effect, so a negative result is weaker evidence against H6 than a positive one is for it.

## Run

```
python Listing_Hypothesis_Testing/H6_stories_in_context/experiment.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
```

3 conditions × 3 seeds × 122 questions = 1,098 requests (the two controls are shared).
