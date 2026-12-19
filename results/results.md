# Results log

All numbers on Spider 1.0. test = 500 examples from `dev.json` (20 databases), used only for final
evaluation; val = 200 examples from 15 held-out train databases, used for checkpoint selection.
Training: 1 seed per configuration.

## Summary table

_Filled in after the final evaluation._

## Log

### 2026-12-20 — data and splits

- Spider 1.0 archive sha256 `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`.
- `python -m src.splits --seed 42`: train 2000 (125 DBs), val 200 (15 DBs), test 500 (20 DBs).
  No database or id overlap between any pair of splits (checked in `src/splits.py`, report in
  `data/splits/split_report.json`).
- Dropped 15 gold queries before sampling: 8 return > 10 000 rows, 4 exceed the 2 s timeout,
  3 fail on SQLite (wrong ORDER BY/INTERSECT order, missing table).

### 2026-12-20 — shortcut check (`python -m src.shortcuts`, CPU, no Modal credits)

Execution accuracy of question-independent queries:

| query | val | test | train |
|---|---|---|---|
| `SELECT count(*) FROM <first table>` | 0.030 | 0.028 | 0.027 |
| `SELECT 1 WHERE 0` (empty result) | 0.025 | 0.056 | 0.041 |
| `SELECT * FROM <first table>` | 0.000 | 0.000 | 0.017 |
| any of the above | 0.055 | 0.084 | 0.070 |

Conclusion: chance level is not zero, mostly because 5.6 % of test gold results (28/500) are empty
and any query with an empty result matches them. 4 % of train examples have an empty gold result,
so an empty-result query earns reward 1 there: a possible reward-hacking route. We track
`empty_match` in every evaluation.

### 2026-12-20 — baseline (no training), Modal L40S

Same prompt, greedy decoding, max 512 new tokens, vLLM 0.35.0. Model `Qwen/Qwen2.5-Coder-1.5B-Instruct`
@ `2e1fd397`. Files: `results/{test,val}_base.jsonl` and `.summary.json`.

| split | n | execution accuracy | has SQL block | executable | empty_match | timeouts | mean tokens | truncated at 512 |
|---|---|---|---|---|---|---|---|---|
| test | 500 | **0.502** | 1.000 | 0.746 | 21 | 1 | 205 | 1 |
| val | 200 | **0.500** | 1.000 | 0.770 | 4 | 1 | 212 | 0 |

- Main failure: `no such column` (116 of 127 non-executable on test, 39 of 46 on val) — schema
  linking errors, i.e. what an execution reward can directly fix.
- 21 of 28 test examples with an empty gold result are matched; part of those 21 may be chance
  (see shortcut check: empty query alone gives 0.056).
- **Timeout is machine-dependent.** Re-scoring the same test predictions on the laptop gives 0.498
  (3 queries on `wta_1` take 2.8–3.0 s locally and < 2 s on Modal). All reported numbers are scored
  on Modal. Counting SQLite VM instructions is not a usable deterministic substitute: one of these
  queries runs 5 s with only ~3 M instructions (time goes into sorting/auto-index inside single opcodes).
- Modal credits: ≈ $0.5 (image build, model download, two evaluation calls).

### 2026-12-20 — smoke test, attempt 1: failed

- `modal run modal_app.py::train --config smoke` failed at step 0: transformers 5.25.1 enables Hub
  kernels by default and, on `model.train()`, tries to fetch `kernels-community/rotary` from the Hub,
  which fails with `HF_HUB_OFFLINE=1`.
- Tried uninstalling `kernels`: model loading then fails (`use_kernels` defaults to True).
- Fix: `USE_HUB_KERNELS=0` in the image env → models load with `use_kernels=False` (plain PyTorch).
  Verified with `check_train_step` (offline LoRA forward/backward in train mode on L40S).
- Modal credits: ≈ $0.2.

## Decisions

- **Splits by database, not by row**: prevents schema/value memorization from leaking into val/test.
- **Val databases drawn from those with ≥ 10 train examples** so 15 databases give 200 examples
  without one database dominating.
- **Broken gold queries dropped** rather than kept: with them, no model could score and the reward
  would be undefined.
- **Column order must match** in result comparison (stricter than Spider test-suite evaluation,
  which allows column permutations). Simpler, and identical for baseline and trained models.
- **Floats rounded to 6 digits** before comparison, to ignore floating-point noise.
- **> 10 000 rows is an error, not a truncation**: truncating both sides could create false matches.
- **Batch semantics**: in TRL `per_device_train_batch_size=8` counts completions, so with
  `gradient_accumulation_steps=4` and `num_generations=8` one optimizer step sees 4 prompts
  × 8 completions; 2000 prompts ≈ 500 steps per epoch.
- **Checkpoints evaluated as LoRA adapters in vLLM** (no merge per checkpoint): the base model is
  loaded once and all checkpoints of a run are scored in one call.
- **No prompt truncation**: TRL 1.20 has no `max_prompt_length` in `GRPOConfig`. Prompt lengths
  (Qwen tokenizer, chat template): median ≈ 300 tokens, max 2202 (val), 928 (test), 1454 (train).
  `vllm_max_model_length: 4096` ≥ 2202 + 512, so no schema is cut in training or evaluation.
- **Python 3.12 locally** (3.14 also installed, but not all packages support it yet).
