# Extra information: hypothesis tests not used in the report

These four tests were run alongside H2, H3, H4, H6, H9 and H10, but are left out of the report. They are kept here as supplementary material.

**Scope:** Gemma 4 E4B with thinking off, on the 122 dev questions, three seeds (0, 1, 2) at temperature 0.7.

**Statistics:** numbers below are from the paired bootstrap and sign-flip permutation test over paraphrase groups, with the seeds pooled.

**What each folder holds:**

| File | Contents |
|---|---|
| `design.md` | The test's design: hypothesis, null hypothesis, method, decision rule, limitations |
| `results.md` | Every number and the verdict |
| `figures/` | The figures, in maroon and gold |

**Intervals in these figures:** they show 95% *t*-intervals over the three seed means, which are wider than the bootstrap intervals in `results.md`. Cite the bootstrap numbers. Unlike the Discussion figures, these were not switched to bootstrap intervals.

**Code:** it stays in `Listing_Hypothesis_Testing/` (H1_line_alignment, H5_comparison_wording, H7_list_as_deliverable, H8_source_distance). `run_all.py` and the shared code depend on that layout, so the folders here are copies.

---

## H1: The model compares lists line by line. *Not supported.*

**What it tests:** whether, after listing, the model picks the candidate whose list lines up with the source list position by position. The look-alike's list does, because it copies the source's sentence order.

**Results:**
- **Shuffling every list's lines:** look-alike picks don't fall (+2.2, p = 0.49). Accuracy *drops* 9.6 points (p = 0.003), the opposite of the prediction.
- **Aligning the true match's lines to the source:** accuracy rises 7.0 points (p = 0.025, 2 of 3 seeds). Line order makes matching easier, but it isn't why the look-alike wins.
- **Inside list-then-answer replies:** line alignment doesn't predict the pick (coefficient −0.07, p = 0.91). Word overlap with the source does (TF-IDF coefficient +8.48, p = 0.003).

**Why it's left out:** it's a negative result. Its useful by-product (picks follow the story text's surface similarity) is covered by H6 in the report.

## H5: The wording of the comparison step matters. *Supported, but overlaps with H4.*

**What it tests:** five instructions shown after the same lists.

**Results:**

| Instruction | Accuracy | Gain over no instruction |
|---|---|---|
| None | 12.0% | — |
| "Check each list against the source" | 24.0% | +12.0 |
| "Use the definition of analogy" | 29.2% | +17.2 |
| "Pair characters, then check" | 33.1% | +21.0 |
| "Think step by step" | 35.5% | +23.5 |

All gains are p < 0.001.
- **Pairing vs. line-check:** "pair characters" beats "check each list" by 9.0 points (p = 0.005).
- **Errors from line-checking:** it gives 13.7 points more look-alike or direction-flip picks (p < 0.001).

**Why it's left out:** it's a prompt-wording detail. H4 already shows that asking for any comparison step is what matters.

## H7: The list is treated as the deliverable. *Supported, small effect.*

**What it tests:** whether framing the lists as "working notes for finding the analogous candidate" makes the model use them.

**Results:**
- **Accuracy:** 12.0% → 18.6% (+6.6, p = 0.047).
- **Look-alike picks:** −12.6 points (p < 0.001).
- **Replies that write a comparison:** 6% → 63% (+56.8, p < 0.001).

**Why it's left out:** the effect is small. Its main lesson is that *writing* a comparison barely helps unless the model reasons step by step, and H4 makes that point more directly.

## H8: The source list is too far from the answer. *Not supported.*

**What it tests:** whether accuracy falls because the source list is far back in the reply by the time the model answers.

**Results:**
- **Listing the source last:** −2.7 points (p = 0.27).
- **Repeating the source list just before the answer:** *hurts*, −6.6 points (p = 0.002), and raises look-alike picks by 8.5 points (p < 0.001).

**Why it's left out:** it's a negative result with no bearing on the main explanation.
