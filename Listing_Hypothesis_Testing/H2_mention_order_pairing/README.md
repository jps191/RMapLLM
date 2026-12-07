# H2: the model pairs characters by mention order, not by role

## What this tests

To decide whether two stories are analogous, the model must pair each source character with the candidate character who plays the same role (role binding; map_llm showed this step decides the answer). A cheap shortcut is to pair by **surface position** instead:

- same name with same name, or
- the k-th character mentioned in the source with the k-th character mentioned in the candidate (the *mention-order pairing*).

The look-alike keeps the source's names and sentence choices, so these shortcuts give it a nearly correct pairing for free. The neutral-names experiment already removed the same-name shortcut without effect. This test asks whether the model uses the remaining shortcut, mention order, and whether that drives the look-alike's pull after listing.

## Hypothesis

The model pairs characters by surface position (same name, or the same place in the order of first mention) rather than by role. Changing the order in which the look-alike mentions its characters should weaken its pull.

## Null hypothesis (H0)

Surface position does not drive the pairing:
- when the mention-order pairing is wrong, the model writes it no more often than a random pairing would occur;
- changing the look-alike's first-mention order (with names neutralised) leaves the look-alike pick rate unchanged.

## Method

### Stage A: which pairing does the model write? (stored map_llm replies, seeds 0–2)

In the stored map condition, the model wrote an explicit pairing for every candidate. For each complete pairing, record whether it equals:
- the mention-order pairing,
- a correct pairing, and
- what a random one-to-one pairing would give by chance (1/k! for k characters).

**Decisive items:** true-match candidates whose mention-order pairing is *not* a correct pairing.

**Primary test:** on these items, how often the model wrote the mention-order pairing, minus chance. Bootstrap over paraphrase groups, seeds pooled; bootstrap p-value. The prediction is a positive excess.

### Stage B: changing the look-alike's mention order (new requests, seeds 0–2)

A 2 × 2 design on the list-then-answer prompt:

| | look-alike as generated | look-alike in the other voice |
|---|---|---|
| original names | `ctl_extract` | `extract_voiceswap` |
| neutral names (X1, X2, ...) | `ctl_extract_neutral` | `extract_voiceswap_neutral` |

**The voice swap** (`common.voice_swap`) rewrites every look-alike sentence in the other voice. Each relation has three templates and the third is passive-style. Passive becomes active and active becomes passive.
- **Example:** "Mags gets gunpowder from Rosa" → "Rosa hands gunpowder to Mags".
- **What stays the same:** sentence order, names, setting and relationships. Correct lists of the look-alike are identical before and after the swap, and line by line in the same order.
- **What changes:** which character each sentence mentions first.
- **Checks:** every swapped story is parsed back by relmap's parser to confirm the relationships are unchanged. On all 397 questions the swap succeeds and changes the first-mention order.

**Primary test:** look-alike picks with neutral names, swapped minus as generated. Paired by question and seed; sign-flip permutation p over paraphrase groups. The prediction is negative.

**Secondary tests:**
- the same contrast with original names;
- the interaction between the two contrasts;
- accuracy;
- the primary test restricted to replies that list both the source and the look-alike without error, so that shared reading errors (H3) cannot explain it.

## Why this method tests the hypothesis

- **Stage A observes the pairing directly** rather than guessing it from the answer.
  - **On the decisive items, solving the task can't explain it.** There, the mention-order pairing and the correct pairing disagree, so a model that writes the mention-order pairing is not doing so because it is right.
  - **Chance is subtracted.** Subtracting the rate at which a random pairing would match removes the base rate, which is high for small stories.
- **Stage B changes mention order and nothing else that H1 or a correct reader would see.**
  - **What stays fixed:** the swap leaves the look-alike's relationships, and their order in a correct list, unchanged. A model that compares structure, or diffs lines (H1), sees the same lists.
  - **Why neutral names:** they remove the same-name shortcut, so mention order is the only surface pairing cue left.
  - **The prediction:** if H2 is right, look-alike picks fall in the neutral-names cell.
  - **Ruling out H3:** the restricted analysis drops replies where a reading error could link the source and the look-alike.

## Decision rule

- **H2 is supported** if both stages reject H0 at α = 0.05 in the predicted direction:
  - Stage A: excess over chance;
  - Stage B: fewer look-alike picks after the swap with neutral names;
  - the direction holds in at least two of the three seeds.
- **Name identity rather than mention order:** an effect with original names only would point there.

## Limitations

- **Stage A uses the map prompt**, which asks for pairings explicitly. It shows whether the shortcut exists, not that it operates inside a list-then-answer reply; Stage B addresses that.
- **The voice swap also lowers word overlap** between the look-alike and the source (TF-IDF similarity 0.96 → 0.71 on dev). A drop in look-alike picks could come partly from less surface similarity in general rather than from mention order specifically.
- **The swap changes the look-alike's passive/active mix**, so the model's reading accuracy on the look-alike can change. The restricted analysis guards against this.

## Run

```
python Listing_Hypothesis_Testing/H2_mention_order_pairing/experiment.py analyze   # Stage A only
python Listing_Hypothesis_Testing/H2_mention_order_pairing/experiment.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
```

Stage B sends 4 conditions × 3 seeds × 122 questions = 1,464 requests (`ctl_extract` is shared).
