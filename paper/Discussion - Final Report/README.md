# Discussion figures: why listing relationships hurts

Working notes for the Discussion section. These are not report text.

**What the four tests cover:** H4, H6, H9 and H10 explain why listing every relationship and then answering in the same reply scores about 12%, far below step-by-step reasoning.

**Scope of every number here:**
- Gemma 4 E4B with thinking off, on the 122 dev questions.
- Three seeds (0, 1, 2) at temperature 0.7.
- Controls were re-sent in the same run, so the list-then-answer baseline is 12.0% here, not 7.4% (temperature-0 run) or 10.4% (earlier seed runs).

**Intervals:** every interval, in the figures and in the text below, is a 95% bootstrap interval over paraphrase groups, with the three seeds pooled. p-values come from the sign-flip permutation test over the same groups. This is the paper's convention, so the figures and the numbers you cite agree.

**What else the figures show:**
- **Bars and points:** the pooled mean over all three seeds.
- **Small open dots:** each seed's own mean. A seed dot can fall outside the interval, because the interval is for the pooled mean, not for single seeds.
- **Colours:** Texas State maroon and gold. Light gold is used for a third series.

Full numbers are in `Listing_Hypothesis_Testing/H*/results_gemma-4-E4B-q4.md`, and the designs are in each folder's `README.md`.

---

## H4: The prompt never asks for a comparison (the main cause)

**Question:** Does the model fail after listing because it never compares the lists before answering?

### `h4_stageA_post_list_text_gemma-4-E4B-q4.png`
**What it shows:** stored list-then-answer replies grouped by what comes after the lists. For each group it shows the share of replies, the accuracy and how often the look-alike was picked.

**Evidence** (pooled means, as drawn in the figure):
- **Nothing after the lists:** 92.9% of replies go straight from the last list line to the answer (fewer than 5 words in between). These score 10.3% and pick the look-alike 82.4% of the time.
- **A comparison after the lists:** only 6.0% of replies write one (at least 10 words that compare). They score 13.6%, and the +3.3 difference from "nothing" is not significant (p = 0.69).
- **Why the results file differs:** `results_gemma-4-E4B-q4.md` reports the mean of the three per-seed means instead (12.9% accuracy and 61.0% look-alike for "a comparison"). The two differ only where a group's size varies between seeds.
- **Takeaway:** the model almost never compares on its own, and an unprompted comparison doesn't fix the answer.

### `h4_stageB_factorial_gemma-4-E4B-q4.png`
**What it shows:** a 2 × 2 experiment.
- **First factor:** a step-by-step reasoning step after the lists, or none.
- **Second factor:** the lists in the same reply, or shown back in a second request.

**Accuracy in each cell** (95% bootstrap CI):

| | No reasoning | Step-by-step after the lists |
|---|---|---|
| Same reply | 12.0% (7.5–17.0) | 35.5% (28.9–42.8) |
| Second request | 33.3% (27.8–39.0) | 46.7% (40.0–53.4) |

**Evidence:**
- **Overall effect of a reasoning step:** +18.4 points (95% CI +13.0 to +24.0; p < 0.001; 3 of 3 seeds).
- **In the same reply:** +23.5 (+16.8 to +30.5; p < 0.001).
- **In a second request:** +13.4 (+5.4 to +21.3; p = 0.002).
- **Takeaway:** a reasoning step after the lists recovers a large part of the penalty. Moving the lists to a second request also helps by itself (12.0 → 33.3).

---

## H6: Having the stories in view pulls the model to the surface look-alike

**Question:** Is the model drawn to the look-alike because the stories are in view while it matches the lists?

### `h6_stories_in_context_gemma-4-E4B-q4.png`
**What it shows:** accuracy and look-alike picks when the model reasons over the same lists in three ways:
1. the lists alone, in a second request;
2. the lists plus the stories, in a second request;
3. the lists written in the same reply, with the stories in view.

**Evidence:**

| Setting | Accuracy | Look-alike picked |
|---|---|---|
| Lists only | 46.7% | 25.7% |
| Lists + stories | 32.0% | 39.1% |
| Same reply | 35.5% | 45.9% |

**Takeaway:** showing the stories next to identical lists makes the model worse and more drawn to the look-alike. Lists written with the stories in view behave like the "lists + stories" setting.

### `h6_paired_gemma-4-E4B-q4.png`
**What it shows:** the paired effect of adding the stories (lists + stories minus lists only) on accuracy and on look-alike picks.

**Evidence:**
- **Accuracy:** −14.8 points (95% CI −21.1 to −8.5; p < 0.001; 3 of 3 seeds).
- **Look-alike picks:** +13.4 points (+8.0 to +19.0; p < 0.001; 3 of 3 seeds).
- **Note on the figure:** one seed's dot (+5.7) sits below the interval. The seeds vary, but their pooled mean is clearly above zero.

**Takeaway:** the story text itself, where the look-alike is a near copy of the source, drives the surface pull. This fits H1's by-product: after listing, picks follow word overlap (TF-IDF coefficient +8.48, p = 0.003), not how the lists line up.

---

## H9: The look-alike causes a large part, but not all, of the listing penalty

**Question:** Does the listing penalty shrink if the look-alike is replaced?

**The replacement distractor:**
- **What stays the same:** it has the same structure as the look-alike, so it is still wrong in the same way.
- **What changes:** it is set in another setting, with different names, so it shares no names or setting with the source.

### `h9_accuracy_gemma-4-E4B-q4.png`
**What it shows:** accuracy of direct answer, step-by-step and list-then-answer, with the original look-alike and with it replaced.

**Evidence:**

| Prompt | Original | Replaced | Change |
|---|---|---|---|
| Direct answer | 21.0% | 30.3% | +9.3 |
| Step-by-step | 43.4% | 56.0% | +12.6 |
| List, then answer | 12.0% | 37.7% | **+25.7** (95% CI +18.9 to +32.8; p < 0.001) |

**Takeaway:** listing gains far more than the other prompts when the look-alike is removed.

### `h9_penalty_gemma-4-E4B-q4.png`
**What it shows:** the listing penalty (step-by-step minus list-then-answer), with the original look-alike and with it replaced, and the change between them.

**Evidence:**
- **Penalty, original look-alike:** 31.4 points (+24.1 to +38.9).
- **Penalty, look-alike replaced:** 18.3 points (+9.3 to +27.4).
- **Change:** −13.1 (−22.1 to −3.6; p = 0.010; 3 of 3 seeds).
- **Robustness:** leaving out questions where a step-by-step reply was cut off, the change is −10.1 (p = 0.062), so this result is weaker than the others.
- **Listing vs. direct answering:** with the look-alike, listing scores 9.0 points *below* direct answering. Without it, listing scores 7.4 points *above* (p = 0.025).

**Takeaway:** the look-alike explains a large part of the penalty, but about 18 points remain. H10 explains the rest.

### `h9_picks_gemma-4-E4B-q4.png`
**What it shows:** for each prompt and version, the share of answers that went to each candidate.

**Evidence:**
- **List then answer, original look-alike:** 80% of picks go to it.
- **Replaced:** only 18% go to the replacement, and answers spread to the true match (38%), the direction flip (27%) and the type swap (16%).
- **Change in picks of the look-alike slot:** −62.3 points (p < 0.001).
- **Takeaway:** the 80% pull comes from surface sameness, not from the structural edit.

---

## H10: Without the look-alike, the rest of the penalty is the missing comparison, not misreading

**Question:** With the look-alike replaced, what explains the remaining gap? Bad lists, or not comparing them?

### `h10_ladder_gemma-4-E4B-q4.png`
**What it shows:** accuracy, with the look-alike replaced, by what the model sees and is asked to do. The dotted line marks code matching on the model's own lists (52.2%).

**Evidence:**

| Condition | Accuracy |
|---|---|
| Stories, direct answer | 30.3% |
| Stories, lists, then answer | 37.7% |
| Stories, lists, then step-by-step | 55.5% |
| Own lists only, new request, step-by-step | 57.1% |
| Stories, step-by-step (no lists) | 59.0% |
| Correct lists, direct answer | 37.4% |
| Correct lists, step-by-step | 82.5% |

**Also:** code on the model's own lists gets 52.2%, more than the model itself gets from the same lists without reasoning (37.7%).

### `h10_effects_gemma-4-E4B-q4.png`
**What it shows:** the key paired contrasts.

**Evidence:**
- **Adding a comparison step after the lists:** +17.8 points (95% CI +9.3 to +26.2; p < 0.001; 3 of 3 seeds).
- **What is left after that:** step-by-step without lists is only 3.6 points better (−3.0 to +10.5; p = 0.34, not significant).
- **Correct lists without reasoning:** −0.3 compared with the model's own lists (p = 1.0). Perfect lists alone don't help.
- **Reasoning over correct lists:** +45.1 over correct lists with no reasoning (p < 0.001).
- **Removing the stories** (own lists in a fresh request): +1.6 (p = 0.74), no effect once the look-alike is gone.
- **From the stored replies:** accuracy is the same whether all five lists are right (37.5%) or not (37.8%).
- **Note on the figure:** in the "correct lists, no reasoning" row, the seed dots spread far outside the interval (+4.1, +10.7, −15.6), because the seeds disagree. The pooled result is still about zero (−8.1 to +7.7).

**Takeaway:** once the look-alike is gone, the penalty is almost entirely the missing comparison. Errors in the lists are not what limits the answer.

### `h10_picks_gemma-4-E4B-q4.png`
**What it shows:** the share of answers going to each candidate in every H10 condition.

**Evidence:**
- **The most common wrong pick shifts** to the direction flip (23–31%) in most conditions.
- **Correct lists plus step-by-step** cut wrong picks to 6% (replaced look-alike) and 11% (direction flip).
- **Takeaway:** without the surface trap, the remaining errors are structural (a reversed relationship), the kind that reasoning over correct relationships fixes.

---

## How the four fit together

1. **The model doesn't compare after listing.** 93% of replies go straight to the answer (H4).
2. **With the stories in view, the surface-similar look-alike wins that uncompared choice.** Adding the stories costs 14.8 points (H6), and the look-alike takes 80% of picks (H9).
3. **Remove the look-alike** and the penalty shrinks from 31 to 18 points (H9).
4. **The remaining 18 points are the missing comparison.** A reasoning step after the lists closes the gap to step-by-step, within 3.6 points (H10).
5. **Reading errors play almost no part** (H10: perfect lists don't help without reasoning; H3: the model's own lists explain only 3% of look-alike picks).

**Limits to state in the Discussion:**
- Gemma only (H3 also covers Qwen), dev split only, temperature 0.7.
- Many tests were run without correcting for multiple comparisons. H4, H6 and H10 hold at p < 0.001 in 3 of 3 seeds; H9's main result is p = 0.010, or 0.062 when cut-off replies are excluded.
- H9 and H10 use a constructed replacement distractor, so they are probes of the mechanism, not a variant of the benchmark.
