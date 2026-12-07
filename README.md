# RMapLLM: relationship mapping in structural analogy

Does asking a language model to write out the relationships in a story help it pick the
structurally analogous story? RMapLLM is a dataset and an evaluation pipeline for that
question. Each question gives a source story and four candidates; exactly one candidate has
the same relational structure. Relationship extraction is scored as an intermediate step.

The pipeline answers two questions:

- **Is listing relationships special?** Listing is compared against generic step-by-step
  reasoning, restating the stories, and brief reasoning, with the same output format and length cap.
- **When the model fails, is it misreading or mismatching?** Reading is scored alone (code
  matches the model's own lists) and matching is scored alone (the model gets the true relationships).

## Results

Gemma 4 E4B, 4-bit, thinking off, chance = 25%. Prompts were tuned on the 122 dev questions,
then frozen, and the 275 test questions were run once (28 Nov 2026).

| Method | Dev (122) | Test (275) | 95% CI, test |
|---|---|---|---|
| Direct answer | 21.3% | 23.3% | 18.3–28.4 |
| Step-by-step reasoning | 43.4% | 44.4% | 38.1–50.4 |
| List relationships, then answer | 7.4% | 9.8% | 6.3–13.5 |
| Model lists, code matches | 43.4% | 40.7% | 35.1–46.5 |
| **Hybrid**: model lists, code matches; step-by-step reasoning if code finds no single match | 61.5% | **60.0%** | 53.9–65.6 |
| **Hybrid + re-read**: as hybrid, but first the model re-reads its lists and code tries again | 68.0% | **62.5%** | 56.4–68.1 |
| True relationships given, direct answer | 45.9% | 46.5% | 40.4–53.1 |
| True relationships given, step-by-step reasoning | 70.5% | not run | |

In short: listing relationships hurts when the model does the matching and helps when code does.
The hybrid beats step-by-step reasoning on every test split, including graph shapes and settings
never seen in dev (+15.6 points on all test questions, McNemar p < 0.001), at fewer tokens per
question. The re-read step adds +2.5 points on test, which is not significant (p = 0.14); its
larger dev gain was partly fitted to dev errors. The model reads relationships fairly well but
loses track of which character plays which role: when its character pairing is right it answers
correctly 83% of the time, when wrong 15%.

Full numbers: `results_test_final.txt` (dev and every test split, abstentions, cost),
`results_significance.txt` (paired tests), `results_dev_reread.txt`, `results_dev_final.txt` and
`results_dev_round2.txt` (all dev conditions).

**Full report:** [`docs/REPORT.md`](docs/REPORT.md) has the design, every result with figures,
design decisions and their reasons, problems found during pilots, and a hand-off section for
anyone (person or AI agent) continuing the work.

## Quick start

Python 3.10 or later; no packages to install.

```bash
python -m relmap.build                          # rebuild data/questions.jsonl (seed 13; already included)
python -m relmap.verify data/questions.jsonl    # check every label, print dataset statistics
python -m relmap.evaluate run --model mock --limit 20 --out results/mock.jsonl   # offline test, no model
```

## Evaluating a model

The evaluator talks to any server that speaks the OpenAI chat-completions format. If the
server needs a key, set the environment variable `RELMAP_API_KEY`; keys are never written to files.

**1. Check the model first.** This sends a few dev questions under five prompts, writes
nothing, and says what to change if replies come back empty, cut off or unreadable.

```bash
python -m relmap.evaluate check --model <name> --base-url <server>/v1
```

**2. Run and report.** Runs are resumable: stop at any time and rerun the same command.

```bash
python -m relmap.evaluate run --model <name> --base-url <server>/v1 --split dev
python -m relmap.evaluate report results/<name>.jsonl
```

Examples of servers:

| Server | Base URL |
|---|---|
| llama.cpp `llama-server` | `http://127.0.0.1:8080/v1` |
| vLLM | `http://localhost:8000/v1` |
| LM Studio | `http://localhost:1234/v1` |
| OpenAI | `https://api.openai.com/v1` |
| Google Gemini (OpenAI-compatible endpoint) | `https://generativelanguage.googleapis.com/v1beta/openai` |

**3. The full pipeline (hybrid + re-read).** The re-read is a second request, sent only for
questions where code could not match the model's lists, so it runs after `extract` is stored:

```bash
python -m relmap.evaluate run --model <name> --base-url <server>/v1 --split dev --conditions extract,cot
python -m relmap.evaluate run --model <name> --base-url <server>/v1 --split dev --conditions reread
python -m relmap.evaluate report results/<name>.jsonl          # shows hybrid and hybrid_reread
python -m relmap.significance results/<name>.jsonl             # paired tests per split
```

The pipeline, per question:

1. The model lists every relationship in all five stories (`extract`).
2. Code tests which candidate's list has the same structure as the source's. If exactly one does, that is the answer.
3. Otherwise the model is shown its own lists, told that at least one relationship is probably
   wrong and how passive-style sentences encode direction, and writes corrected lists (`reread`).
   Code matches again.
4. If code still finds no single match, the step-by-step answer (`cot`) is used.

`lists_cot` is an experimental alternative to step 3 (step-by-step reasoning over the model's own
lists, worded like `gold_cot`); it was added after the test run and has only partial dev results.

The Gemma results above used:

```bash
llama-server -m gemma-4-E4B_q4_0-it.gguf --host 127.0.0.1 --port 8080 -ngl 99 -c 8192 --parallel 1 --reasoning off
```

**Faster runs.** `--workers N` sends N requests at once. Start the server with matching slots
(llama.cpp: `--parallel N -c <8192 x N>`). Results do not depend on completion order: the report
sorts rows by question. Answering several requests together can change a few temperature-0
answers, so compare models or settings that were run the same way.

### Running on Kaggle

`kaggle/rmapllm_kaggle.ipynb` runs the pipeline on a free Kaggle GPU: it uses the code and the
`.gguf` model attached as a Kaggle dataset (cloning this repository only if no code is attached),
installs the same llama.cpp build, checks the model file's size and fingerprint, starts the server
with several slots, runs `check`, then `run`, then the re-read step. Upload it to Kaggle, set the accelerator to a T4 and turn
internet on, edit the settings cell, and **Run All**. The notebook is generated by
`kaggle/make_notebook.py`; edit that file and rerun it to change the notebook.

### Models that think before answering

Answer-only prompts allow 16 output tokens. Models that reason before replying (Gemma 4 with
thinking on, Qwen3, DeepSeek-R1, Gemini 2.5, OpenAI o-series) can spend those tokens on hidden
reasoning and return nothing. `check` detects this. Fixes, in order of preference:

| Option | Use |
|---|---|
| Turn thinking off on the server | llama.cpp: `--reasoning off` |
| Turn it off per request | `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'` (tested on llama.cpp with Gemma 4; also used by vLLM and Qwen3) |
| Allow more answer tokens | `--answer-cap 2000` |
| Model rejects `temperature` or `max_tokens` | `--temperature none --token-param max_completion_tokens` |

Reasoning printed inside the reply (`<think>...</think>`, or the analysis channel of
harmony-format models) is removed before scoring and flagged in the results row. Turning
thinking off is preferred so that every model is compared under the same conditions; report
which setting you used.

### Seeded follow-up experiments

`python -m relmap.experiments` runs four follow-ups over several seeds (default 0–4) and writes
`results/seeds/summary_*.txt` and `docs/figures/seeds/*.png`. Each seed is sent as the request's
sampling seed at temperature 0.7 (at temperature 0 every seed would give the same reply), with one
results file per model, thinking setting and seed under `results/seeds/`. Every experiment reruns
its own baselines under the same seeds, so comparisons are paired within seed; across seeds the
summaries give mean, sd and a 95% t-interval. Runs resume like `evaluate run`.

| Experiment | Conditions | Question |
|---|---|---|
| `neutral` | `cot`, `cot_neutral`, `extract`, `extract_neutral`, then `lists_named`, `lists_neutral` | Does renaming every character X1, X2, ... (no name shared between stories) raise accuracy and remove the look-alike's pull? |
| `family` | `direct`, `cot`, `extract`, `gold`, `gold_cot`, then `reread` | Do the main contrasts hold on a second model? `plot family --models a,b` compares models. |
| `thinking` | `direct`, `cot`, `extract`, `gold`, `map`, thinking off and on | Full dev run with thinking on (12,000-token budget, also scored as if capped at 6,000 like the pilot) |
| `annotators` | none (no model calls) | Human review sheets against the AI annotators and the key; seeds are bootstrap seeds |

```bash
python -m relmap.experiments check --model gemma-4-E4B-q4 --thinking on       # writes nothing
python -m relmap.experiments run neutral --model gemma-4-E4B-q4 --base-url http://127.0.0.1:8080/v1
python -m relmap.experiments plot family --models gemma-4-E4B-q4,qwen3-4b-instruct-2507
python -m relmap.experiments annotators --human Ann1=sheet.xlsx [--ai Claude=claude.csv ...]
```

Without `--ai` sheets, the AI annotators' answers are rebuilt from `results/review_agreement_ai.txt`
(exact for answers; per-item naturalness is then not available). For llama.cpp the driver sends
`chat_template_kwargs.enable_thinking` and `cache_prompt: false` with every request; pass
`--plain-api` for hosted APIs.

## Conditions

All prompts share the same analogy rule and list of relationship types and end with
`Answer: <letter>`. Every condition that writes before answering has the same 3000-token cap.

| Name | Model sees | Writes first | Who matches | Tells us |
|---|---|---|---|---|
| `direct` | stories | nothing | model | baseline |
| `cot` | stories | step-by-step reasoning | model | effect of extra reasoning |
| `cot_brief` | stories | reasoning, asked for 150 words or fewer | model | reasoning at shorter length |
| `restate` | stories | each story in its own words | model | re-reading without structure |
| `extract_llm` | stories | every relationship as (head, TYPE, tail) | model | listing relationships |
| `extract_compare` | stories | the lists, then a comparison | model | listing plus comparison |
| `extract_code` | the lists from `extract_llm` | - | code | limited only by reading |
| `map_llm` | stories | character pairings for every candidate | model | role binding |
| `map_code` | the pairings from `map_llm` | - | code | is the pairing right |
| `gold_llm` | true relationships | nothing | model | limited only by matching |
| `gold_cot` | true relationships | step-by-step reasoning | model | matching with reasoning |
| `direct_shuf`, `gold_llm_shuf` | as `direct` / `gold_llm`, candidates moved two places | nothing | model | position bias |
| `hybrid` | derived in the report, no model calls | - | code, then model | `extract_code` if it finds one match, else `cot` |
| `reread` → `reread_code` | stories and the model's own lists, only where code abstained | corrected lists | code | whether re-reading fixes reading errors |
| `hybrid_reread` | derived in the report | - | code, code, then model | `extract_code`, else `reread_code`, else `cot` |
| `lists_cot` → `hybrid_lists` | the model's own lists, only where code abstained | step-by-step reasoning | model | experimental; partial dev results only |

## Dataset

397 four-choice questions (325 originals and 72 reworded twins), generated from small directed
graphs of 2 to 5 relationships over six types (AUTHORITY, SUPPLY, TEACH, PROTECT, EVALUATE,
OPPOSE) and written as short stories in nine settings. The correct answer is provable by graph
matching, and `relmap.verify` checks every label. Each question has one true match and three
distractors, each one structural edit away from the source:

- a **look-alike** with the source's setting, names and wording (a word-overlap baseline picks it 100% of the time),
- a **direction flip** (one relationship reversed),
- a **type swap** (one relationship type changed).

| Split | Questions | Purpose |
|---|---|---|
| `dev` | 122 | prompt development; all results above |
| `test_familiar` | 145 | familiar shapes and settings, unseen structures |
| `test_heldout_shape` | 60 | graph shapes that appear in no other split |
| `test_heldout_domain` | 70 | source or true match set in a setting unseen elsewhere |

Use `dev` for any tuning. Run the test splits once, after prompts are frozen.

**Human review.** `python -m relmap.review_sample` exports 40 questions to
`data/review/review_sheet.csv` (no answers) and `data/review/review_key.csv` (answers). The key
is in this repository, so annotators should be given only the sheet. Annotators fill in their
answer, a 1–5 naturalness score, whether more than one candidate fits, and notes. Compare the
filled sheets (`.csv` or `.xlsx`) with each other and with the key:

```bash
python -m relmap.review_agreement Ann1=sheet1.csv Ann2=sheet2.xlsx --key data/review/review_key.csv
```

So far four LLM annotators (given the sheet without the key) chose the keyed answer in 159 of
160 judgements (Fleiss' kappa 0.98); the one disagreement was an annotator error. Naturalness
averaged 3.2–4.5 and fell with story size. Human annotation is in progress. See
`results/review_agreement_ai.txt`.

**Baselines without a model.** `python -m relmap.baselines` scores random guessing, a fixed
letter, TF-IDF similarity (most and least similar) and closest word count. On dev: random 25.0%,
TF-IDF most similar 0.0% (it always picks the look-alike), least similar 28.7%.

## Files

| Path | Contents |
|---|---|
| `relmap/schema.py` | relationship types, settings, names, sentence templates |
| `relmap/graphs.py` | graph matching, random graphs, single-edit distractors |
| `relmap/realize.py` | graph to story text, and text back to graph |
| `relmap/build.py` | builds questions and assigns splits |
| `relmap/verify.py` | label checks, split-leak checks, TF-IDF baseline |
| `relmap/evaluate.py` | prompts, model calls, scoring, `check`, `run`, `report`, `rescore`, `compare` |
| `relmap/review_sample.py` | human-review export |
| `relmap/review_agreement.py` | agreement between review sheets and with the key |
| `relmap/baselines.py` | no-model baselines |
| `relmap/significance.py` | McNemar and permutation tests between conditions, per split |
| `relmap/experiments.py` | seeded follow-ups (neutral names, second model, thinking, human vs AI annotators): runs, summaries, figures |
| `relmap/dashboard.py` | live browser view of a results file during a run |
| `paper/` | project-update paper (ACL LaTeX), figure script |
| `data/questions.jsonl` | the dataset |
| `results/gemma-4-E4B-q4.jsonl` | every Gemma reply with its score, one row per question and condition |
| `results/gemma-4-E4B-q4.pilot1.jsonl` | an early pilot before fixes; not used in any number above |
| `results_dev_final.txt`, `results_dev_round2.txt`, `results_dev_reread.txt` | full dev report output |
| `results_test_final.txt`, `results_significance.txt` | dev and test results by split; paired tests |
| `results/gemma-4-E4B-q4-thinking.jsonl`, `results_thinking_pilot_compare.txt` | thinking-on pilot (21 dev questions) |
| `results/baselines_dev.json`, `results/review_agreement_ai.txt` | baseline numbers; LLM-annotator agreement |
| `docs/REPORT.md`, `docs/figures/` | project report and hand-off notes |
| `kaggle/rmapllm_kaggle.ipynb` | run the pipeline on a Kaggle GPU (generated by `kaggle/make_notebook.py`) |

## Reproducibility

- Dataset: fixed seed (13); `relmap.build` regenerates `data/questions.jsonl` exactly.
- Model calls: temperature 0, one independent request per question, no conversation history.
- Every result row stores the model name, request settings and a fingerprint of the prompt
  wording (`prompt_id`). The report warns if one file mixes prompt wordings.
- After changing a parser, `python -m relmap.evaluate rescore results/<name>.jsonl` re-scores
  all stored replies (a `.bak` copy is kept) so old and new results are scored alike.
- Confidence intervals: bootstrap over question groups (an original and its twin), 2000 resamples, fixed seed.

## Limitations

One model so far, one prompt wording per condition, and templated rather than natural text.
Labels are checked by code and by LLM annotators; human annotation is in progress. On test, only
direct, cot, extract (with re-read) and gold were run; gold_cot and the other controls are dev only.
The re-read prompt was written after looking at dev errors.

## Acknowledgement

Built as a course project. The dataset generator, templates and evaluation code were written
with the help of an AI assistant (Claude).

## License

MIT; see `LICENSE`.
