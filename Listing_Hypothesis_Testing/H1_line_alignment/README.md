# H1: the model compares lists line by line

## What this tests

After listing, the model may decide by comparing the lists **position by position**: line 1 of the source against line 1 of each candidate, and so on. This is a diff, not an analogy check. The look-alike is built from the source by a single edit and keeps the source's sentence choices and order, so its list mirrors the source list line for line except for one line. The true match is written with different templates and a random sentence order, so its list rarely lines up even though it is the correct answer. If the model diffs lists, the look-alike wins.

This test asks whether a candidate's **line alignment** with the source causes the model to pick it.

*Line alignment* of a list B with the source list A is the share of positions *i* at which line *i* of B is the counterpart of line *i* of A under one consistent one-to-one pairing of characters, built left to right (`common.positional_alignment`). 1.0 means the line-by-line correspondence is itself a correct analogy mapping.

## Hypothesis

After listing, the model judges each candidate by how well its list lines up with the source list position by position. A candidate whose lines line up with the source's is picked more often, and breaking or creating that line-up changes what the model picks.

## Null hypothesis (H0)

Line position plays no part in the choice. With a candidate's role, size and surface similarity held fixed, its line alignment does not change how often it is picked (alignment coefficient = 0). Reordering the lines of the lists the model reasons over leaves accuracy and the look-alike pick rate unchanged.

## Method

### Stage A: association in stored replies (no new requests)

- **Data:** relmap's three stored seed runs (Gemma 4 E4B, thinking off, temperature 0.7, seeds 0–2, 122 dev questions each). Four conditions: list-then-answer (`extract_llm`), step-by-step (`cot`), step-by-step over the model's own lists (`lists_named`) and direct answer.
- **Model:** a conditional (choice) logit over the four candidates of each question, i.e. which of the four the model picked. Features of each candidate:
  - **line alignment** with the source, the variable of interest. It is computed on the true relationships, which the dataset stores in sentence order, i.e. the order a reader lists them in.
  - **TF-IDF similarity** of the candidate's text to the source's, as a surface-overlap control.
  - **role dummies** (look-alike, direction flip, type swap; true match is the baseline), and **role × story size**.
- **Statistics:** seeds are pooled, with standard errors clustered by paraphrase group. Per-seed coefficients are also reported.
- **Contrast with step-by-step:** the same model is fitted on step-by-step replies. A stacked, fully interacted fit tests whether the alignment coefficient is larger after listing.
- **Two descriptive checks:**
  - a model-free "pick the best-aligned candidate" baseline;
  - the true-match pick rate by how well the true match's lines align.

### Stage B: causal test (new requests, seeds 0–2)

Each seed first sends `ctl_extract`, relmap's list-then-answer prompt. That reply's lists are then shown back to the model in a second request using relmap's `lists_named` wording ("think step by step"), in three versions:

| Condition | Lines shown |
|---|---|
| `ctl_lists_named` | as the model wrote them (control) |
| `lists_shuffled` | every story's lines in a seeded random order, always different from the original |
| `lists_true_aligned` | only the true match's lines reordered so that its line *i* is the counterpart of source line *i* |

Every line is shown in all three; nothing is added, removed or edited. Each manipulation is compared with the control on the same question and seed, using only questions whose order the manipulation actually changed. The report includes a manipulation check: mean alignment of the true match's and the look-alike's lists in each condition.

## Why this method tests the hypothesis

- **Stage A isolates position from the other things that make the look-alike attractive.**
  - **Variation comes from the generator.** The generator draws the true match's sentence order at random, independently of everything else. So the true match's alignment with the source varies from question to question.
  - **Role is held fixed.** Role dummies stop the look-alike's own attraction from being credited to alignment.
  - **Story size is held fixed.** The role × size terms stop "small stories are both easier and more often aligned" from being credited to alignment.
  - **Wording overlap is held fixed.** The TF-IDF term holds it constant.
  - **What remains:** a positive alignment coefficient then means aligned lines attract the pick for reasons beyond role, size and wording.
  - **Comparison with step-by-step:** H1 is a claim about listing, so it predicts a larger coefficient after listing than after free reasoning.
- **Stage B is a controlled experiment.**
  - **What varies:** the three conditions show identical content in an identical prompt, sent in the same run with the same seed. Only line order differs.
  - **Prediction for shuffling:** it removes the look-alike's positional advantage, so H1 predicts fewer look-alike picks. A model that compares structure is unaffected, because the set of relationships is the same.
  - **Prediction for aligning the true match:** it gives the true match the positional advantage, so H1 predicts more correct answers.
  - **Why it shows cause:** any difference from the control can only come from line order.

## Decision rule

- **H1 is supported** if Stage B rejects H0 at α = 0.05 in the predicted direction:
  - shuffling lowers look-alike picks, and aligning the true match raises accuracy;
  - p from the sign-flip permutation test over paraphrase groups, seeds pooled;
  - the direction holds in at least two of the three seeds.
- **Stage A alone** shows association, not cause.

## Limitations

- **Stage B tests matching over lists in a second request**, not inside the single list-then-answer reply. The order in which the model writes its own lists can't be controlled.
- **`lists_true_aligned` uses the answer key** to reorder the true match's lines. It is a probe of the mechanism, not a usable method.
- **Stage A uses alignment of the true relationships** as a stand-in for the alignment of the model's own lists. The model writes lines in sentence order in most replies, but not all.

## Run

```
python Listing_Hypothesis_Testing/H1_line_alignment/experiment.py analyze        # Stage A only
python Listing_Hypothesis_Testing/H1_line_alignment/experiment.py run --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
```

Stage B sends 4 conditions × 3 seeds × 122 questions = 1,464 requests; controls are shared with other hypotheses. Results: `results_<model>.md` and `figures/`.
