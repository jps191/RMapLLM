# H3: shared reading mistakes make the look-alike fit

## What this tests

The model reverses about a third of passive-style relationships when it lists them. The look-alike reuses the source's sentence templates, so the same mistake tends to happen in both lists. If the source list and the look-alike list carry the same mistake, the model's own lists can make the look-alike, not the true match, analogous to the source. The model would then be picking the look-alike *because its lists say so*.

This test asks:
1. whether the model follows its lists when they point to the look-alike, and
2. how much of the look-alike's pull this mechanism can explain at all.

## Hypothesis

A reading mistake in the source is repeated in the look-alike. The model's lists then make the look-alike analogous to the source, and the model picks it because its lists say so.

## Null hypothesis (H0)

Whether the model's own lists make the look-alike fit has no bearing on whether the model picks it. The look-alike pick rate is the same when the lists fit the look-alike only as when they fit no candidate.

## Method (stored replies, no new requests)

- **Data:**
  - every stored list-then-answer reply for Gemma 4 E4B (seeds 0–2, 122 dev questions each);
  - for replication, Qwen3 4B, which reads much worse and so produces many more errors.
- **Which candidates fit:** for each reply, code matches the model's own lists exactly as relmap's `extract_code` does (graph isomorphism). It records **every** candidate whose list fits the source list.
- **Grouping:** each reply goes into one of five groups:
  - the lists fit the true match only;
  - the look-alike only;
  - another distractor only;
  - no candidate;
  - several candidates.
- **Shared misread:** a relationship present in both the source and the look-alike (same names, type and direction) that the model misread the same way in both lists.

**Primary test:** look-alike pick rate when the lists fit the look-alike only, minus the rate when they fit no candidate. Bootstrap over paraphrase groups, seeds pooled; per-seed differences also reported.

**Secondary measures:**
- the same contrast against "fits the true match only";
- the **share of all look-alike picks** that come from replies whose lists fit the look-alike only, with a bootstrap 95% CI.

## Why this method tests the hypothesis

- **The mechanism has to pass through the lists.** If the model's lists don't make the look-alike fit, shared errors can't be why it picked the look-alike.
- **The comparison isolates where the errors point.**
  - **Both groups contain reading errors:** a list that fits no candidate also contains errors, so "has errors" or "found the question hard" is held roughly constant.
  - **What differs:** whether those errors point to the look-alike.
  - **What rejecting H0 shows:** the model's pick follows its lists' support.
- **The attributable share bounds H3's role.** Even if H0 is rejected, H3 can explain only the look-alike picks that occur when the lists fit the look-alike. If that share is small, most of the pull happens without list support and H3 is not the main cause.
- **Replication.** Repeating the analysis on Qwen, which makes many more errors, tests whether the conclusion depends on how often errors occur.

## Decision rule

- **H0 is rejected** at α = 0.05 if the primary difference is positive, with a bootstrap p below 0.05.
- **H3 counts as a main cause** of the look-alike's pull only if, in addition, the attributable share is large (we set the bar at more than half of look-alike picks).

## Limitations

- **Observational.** Questions whose errors happen to fit the look-alike may differ in other ways. The "fits no candidate" comparison group reduces but doesn't remove this.
- **Small group.** The "fits the look-alike only" group is small for Gemma (about 10 replies over three seeds), so its rate is imprecise. The bootstrap interval reflects this.
- **The optional generator change is not implemented here:** look-alikes written in templates of the opposite style. It would change the dataset, and it's only worth doing if this analysis finds a large attributable share.

## Run

```
python Listing_Hypothesis_Testing/H3_shared_reading_errors/experiment.py analyze
```

No requests are sent. Results are in `results_<model>.md` and `figures/`, with one stacked figure per model.
