# Results log

All numbers on Spider 1.0. test = 500 examples from `dev.json` (20 databases), used only for final
evaluation; val = 200 examples from 15 held-out train databases, used for checkpoint selection.
Training: 1 seed per configuration, except 1.5B binary (2 seeds).

## Summary table

Test = 500 examples from Spider `dev.json` (20 databases). Same protocol for every row: same splits,
prompt, max 512 new tokens, 5 s SQL timeout; checkpoint chosen on val by the same rule (highest val EX in
the first evaluation call, ties → earlier step); one fixed evaluation call per model on Modal.
**greedy** = vLLM greedy; **voting@8** = execution voting over 8 samples at T = 0.7; **pass@8** = any of
the same 8 samples correct. 95 % CI: cluster bootstrap over databases (10 000 resamples); Δ columns are
paired (same examples). 1 training seed per configuration, except 1.5B binary (2 seeds, one row each).
Built by `python -m src.summary_table --split test --binary-3b binary_3b_checkpoint-500
--binary-seed2 binary_seed2_checkpoint-400 --binary-3b-ep2 binary_3b_ep2_checkpoint-50`.

Checkpoints: 1.5B binary = step 300, 1.5B partial = step 350, 1.5B binary seed 2 = step 400,
3B binary = step 500 (1 epoch), 3B binary 2 epochs = step 550 of 1000 (selected over both epochs).

| model (test, n = 500, 20 DBs) | greedy EX [95 % CI] | greedy Δ vs base of same size | voting@8 EX [95 % CI] | voting − greedy | pass@8 [95 % CI] |
|---|---|---|---|---|---|
| 1.5B base | 0.502 [0.405, 0.610] | — | 0.666 [0.579, 0.760] | +0.164 [+0.128, +0.203] | 0.770 [0.680, 0.870] |
| 1.5B GRPO binary @300 | 0.668 [0.567, 0.766] | +0.166 [+0.106, +0.229] | 0.714 [0.630, 0.801] | +0.046 [+0.021, +0.073] | 0.778 [0.695, 0.862] |
| 1.5B GRPO partial @350 | 0.660 [0.561, 0.765] | +0.158 [+0.114, +0.210] | 0.702 [0.605, 0.804] | +0.042 [+0.018, +0.071] | 0.792 [0.717, 0.873] |
| 1.5B GRPO binary, seed 2 | 0.680 [0.577, 0.783] | +0.178 [+0.118, +0.249] | 0.722 [0.626, 0.826] | +0.042 [+0.020, +0.063] | 0.802 [0.718, 0.889] |
| 3B base | 0.624 [0.526, 0.725] | — | 0.716 [0.623, 0.814] | +0.092 [+0.057, +0.125] | 0.822 [0.749, 0.898] |
| 3B GRPO binary | 0.686 [0.597, 0.786] | +0.062 [+0.024, +0.099] | 0.748 [0.676, 0.825] | +0.062 [+0.028, +0.092] | 0.830 [0.756, 0.908] |
| 3B GRPO binary, 2 epochs | 0.720 [0.633, 0.814] | +0.096 [+0.062, +0.127] | 0.744 [0.656, 0.837] | +0.024 [+0.003, +0.050] | 0.816 [0.743, 0.896] |

Shortcut check (any trivial question-independent query): 0.084.

**Precision:** every number in this table is from vLLM on Modal (L40S) in bf16. The local demo runs
1.5B in fp16 and 3B in 4 bits (bitsandbytes NF4, fp16 compute) and was not used for any reported number.

Single-model CIs are wide (±10 pp) because only 20 test databases are resampled; conclusions rest on
the paired differences, which are much narrower.

**Main findings**
1. GRPO with execution reward significantly improves greedy accuracy for both sizes:
   1.5B +0.166 [+0.106, +0.229] (seed 2: +0.178 [+0.118, +0.249]), 3B +0.062 [+0.024, +0.099]
   after 1 epoch, +0.096 [+0.062, +0.127] after 2 epochs.
2. **The gain is larger for 1.5B than for 3B, but part of the gap was 3B under-training:**
   with 1 epoch, 1.5B gain − 3B gain = +0.104 [+0.023, +0.189] on test (p = 0.005); with the 2-epoch
   3B it is +0.070 [−0.002, +0.148] (seed 1) / +0.082 [+0.012, +0.162] (seed 2). On val the 1-epoch
   difference is +0.030 [−0.056, +0.117], n.s. After GRPO, 1.5B and 3B are not clearly distinguishable:
   3B 2 epochs vs 1.5B seed 1 +0.052 [−0.002, +0.109], vs seed 2 +0.040 [−0.014, +0.095].
3. **Reward form (1.5B):** binary vs partial — no difference in accuracy (−0.008 [−0.040, +0.023]);
   partial raises the executable rate more (+0.024 [+0.007, +0.039]) mostly with wrong queries.
4. **Execution voting without training is as good as GRPO greedy:** 1.5B base + voting 0.666 vs
   1.5B GRPO greedy 0.668; 3B base + voting 0.716 vs 3B GRPO greedy 0.686.
5. **GRPO barely changes pass@8** (1.5B 0.770 → 0.778/0.792, 3B 0.822 → 0.830) while greedy rises:
   it mainly turns answers the model could already sample into its first answer. Voting therefore helps
   less after GRPO (+4–6 pp vs +9–16 pp), but GRPO + voting is still the best per size
   (1.5B 0.714, 3B 0.748).
6. No sign of empty-result reward hacking; a few empty matches are artefacts of Spider data (see review).
7. **The 1.5B gain reproduces across seeds:** seed 2 − seed 1 on test +0.012 [−0.024, +0.049];
   the two seeds agree on 88 % of test questions, and 94 questions are fixed (base wrong → right) by both
   (108 by seed 1, 115 by seed 2). Two seeds give a spread, not a variance estimate.
8. **A second 3B epoch raises greedy but not voting or pass@8:** greedy +0.034 [+0.010, +0.059] over
   epoch 1, voting −0.004 [−0.028, +0.025], pass@8 −0.014 [−0.028, +0.002]. Token entropy falls
   0.22 → 0.09 and answers get half as long (≈ 130 → 62 tokens): the policy sharpens onto answers it
   already had and loses sample diversity. The selected step 550 is a single val peak (0.770 vs a
   0.745–0.760 plateau, within eval noise).

Figures: `results/figures/val_accuracy.png` (val EX by step, 1.5B binary (2 seeds)/partial and 3B binary
over epochs 1–2, with
both baselines), `results/figures/training_curves.png`.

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

### 2026-12-20 — timeout raised to 5 s; official scoring only on Modal

- Decision: SQL timeout 2 s → **5 s** for rewards and evaluation, to give margin for CPU contention
  during training (vLLM generation and reward computation share the container).
- **Known limitation:** timeouts are wall-clock and the laptop is ≈ 3–4× slower than the Modal
  L40S host CPU (e.g. `dev:437` on `wta_1`: ≈ 7 s locally, < 2 s on Modal). Re-scoring the same
  test predictions locally differs on 3 of 500 queries (all on `wta_1`). Therefore **all official
  numbers are scored on Modal** (`evaluate`, or `rescore` for saved predictions, on the same L40S
  container type as training). Local re-scoring is only a sanity check.
- Splits are unchanged: they were built with the 2 s filter (4 gold queries dropped for timeout);
  rebuilding would change the evaluated examples.
- Baseline re-scored on Modal (`modal_app.py::rescore`, saved predictions, 5 s): **identical** to the
  2 s numbers — test 0.502 (1 timeout), val 0.500 (1 timeout). The table above stays valid.

### 2026-12-20 — smoke test, attempt 2: passed

`configs/smoke.yaml` (binary reward, 20 train examples, 10 steps, save every 5), seed 42, 5 s timeout.
- `checkpoint-5`, `checkpoint-10` and `final` present in the volume (adapter, optimizer, trainer_state).
- Step time 5.4–11.4 s (mean ≈ 8 s); 10 steps in ≈ 1.5 min after start-up.
- **Reward time ≈ 0.02 s per step (≈ 0.25 % of a step)** → no need to parallelize SQL execution.
- Reward per step 0.22–0.69, `frac_reward_zero_std` 0–0.5, mean completion length 160–290 tokens:
  enough within-group variance for a learning signal.
- Modal credits for both smoke attempts and pre-flight checks: ≈ $0.5.

### 2026-12-20 — full `binary` run started

`modal run --detach modal_app.py::train --config binary`, seed 42, 2000 train examples, ≈ 500 steps.
Estimated cost $2.5–3 (≈ 1.3 h L40S), up to ≈ $5 if completions get longer.
Modal app `ap-YqpSkYD4mxZdi0guTdT3Sp`.

Early metrics (from `checkpoint-100/trainer_state.json`, means over 20-step blocks):

| steps | reward | reward_std | frac_reward_zero_std | mean length | entropy | step time |
|---|---|---|---|---|---|---|
| 1–20 | 0.352 | 0.469 | 0.29 | 213 | 0.370 | 7.2 s |
| 21–40 | 0.397 | 0.476 | 0.31 | 170 | 0.379 | 7.2 s |
| 41–60 | 0.444 | 0.461 | 0.23 | 150 | 0.361 | 7.0 s |
| 61–80 | 0.422 | 0.466 | 0.46 | 136 | 0.354 | 7.2 s |
| 81–100 | 0.534 | 0.463 | 0.31 | 134 | 0.325 | 6.3 s |

Training reward rises (0.35 → 0.53); completions get shorter (213 → 134 tokens) and entropy slowly
decreases — to watch: shorter reasoning may be fine for SQL, or an early sign of collapse.
Training reward is on train databases; the real check is val accuracy per checkpoint.

### 2026-12-20 — full `partial` run started (in parallel)

Started after `binary` passed the 20–30-step check (reward not falling, `frac_reward_zero_std`
far from 1, no errors). `modal run --detach modal_app.py::train --config partial`, seed 42,
app `ap-hSMxQObHksuirgXVzEdgXn`. Same estimate: ≈ $2.5–3.

| steps | reward | reward_std | frac_reward_zero_std | mean length | entropy | step time |
|---|---|---|---|---|---|---|
| 1–10 | 0.349 | 0.432 | 0.07 | 229 | 0.364 | 8.0 s |
| 11–20 | 0.473 | 0.464 | 0.12 | 194 | 0.377 | 6.7 s |
| 21–30 | 0.422 | 0.446 | 0.10 | 190 | 0.362 | 7.4 s |
| 31–40 | 0.481 | 0.437 | 0.07 | 182 | 0.358 | 7.5 s |
| 41–50 | 0.474 | 0.428 | 0.10 | 187 | 0.353 | 7.4 s |

**Checkpoint retention (checked during both runs, configs unchanged):** `save_total_limit` is not
set in `configs/*.yaml` or `src/train_grpo.py`; TRL 1.20.0 `GRPOConfig` does not override it, and the
transformers 5.25.1 default is `None` = keep all checkpoints. Confirmed in the volume: at step 150 of
`binary`, `checkpoint-50/100/150` are all present. So checkpoint selection on val covers every
checkpoint (every 50 steps, ≈ 10 per run, plus `final`), not only the latest ones. Not tuned:
selection granularity is 50 steps (`save_steps`, [default]).

`partial` reward is not comparable with `binary` reward in absolute value (it includes 0.2 for
executable queries). As expected, partial credit leaves far fewer groups with zero reward variance
(0.07–0.12 vs 0.23–0.46), i.e. more prompts give a gradient.

### 2026-12-20 — both runs finished (500/500 steps)

| run | steps | step time total | final-100-step reward | frac_reward_zero_std (last 100) | mean length (last 100) | entropy start → end |
|---|---|---|---|---|---|---|
| binary | 500 | 52 min | 0.646 | 0.52 | 114 | 0.36 → 0.22 |
| partial | 500 | 58 min | 0.703 | 0.45 | 166 | 0.35 → 0.23 |

In both runs about half of the groups end with zero reward variance (all 8 completions equally
right/wrong), so the learning signal saturates in the second half; entropy drops in the first
200 steps and then stays flat. Curves: `results/figures/training_curves.png`.
Modal credits for the two runs: ≈ $4–5 (≈ 2.2 h L40S in total incl. start-up).

### 2026-12-20 — checkpoint selection on val (vLLM greedy, LoRA, one call per run)

| step | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | final |
|---|---|---|---|---|---|---|---|---|---|---|---|
| binary EX | 0.495 | 0.515 | 0.560 | 0.600 | 0.600 | **0.635** | 0.630 | 0.625 | 0.625 | 0.620 | 0.635 |
| partial EX | 0.525 | 0.510 | 0.550 | 0.590 | 0.635 | 0.655 | **0.680** | 0.665 | 0.670 | 0.660 | 0.660 |
| binary executable | 0.720 | 0.765 | 0.785 | 0.835 | 0.845 | 0.855 | 0.865 | 0.860 | 0.875 | 0.865 | 0.880 |
| partial executable | 0.780 | 0.780 | 0.820 | 0.830 | 0.910 | 0.940 | 0.940 | 0.930 | 0.945 | 0.930 | 0.940 |

Base model on val: 0.500 (executable 0.770). `empty_match` stays 1–5 for all checkpoints (base: 4),
i.e. no sign of empty-result reward hacking. Figure: `results/figures/val_accuracy.png`.

**Selection rule (fixed before looking at test):** highest val EX in the first evaluation call;
ties → earlier checkpoint. → **binary: `checkpoint-300`** (0.635, tie with `final`),
**partial: `checkpoint-350`** (0.680). Differences among checkpoints ≥ 300 are within the
evaluation noise below, so "best" here means "one of the plateau checkpoints".

### 2026-12-20 — evaluation noise (vLLM non-determinism)

`final` and `checkpoint-500` have identical adapters (same sha256) but gave different val EX for
`binary` (0.635 vs 0.620). Greedy decoding in vLLM (bf16, batched, LoRA) is not bit-deterministic.
Measured:
- same checkpoint (`binary/checkpoint-300`), three separate evaluation calls: EX 0.635 / 0.640 /
  0.640; 32–36 of 200 completions differ in text, 3–4 of 200 flip correctness between calls;
- identical weights in two LoRA slots of one call: 6–7 of 200 flip, EX differs by up to 1.5 pp.

**Noise level of one val evaluation ≈ ±1.5 pp (n = 200).** Final numbers use one fixed evaluation
call per model (no re-running and picking); differences from the baseline are confirmed by the
paired bootstrap over databases. Not investigated further (time-box).

### 2026-12-20 — final test evaluation and bootstrap

- `modal run modal_app.py::evaluate --split test --run binary --checkpoints checkpoint-300` and
  `... --run partial --checkpoints checkpoint-350`, one call each; numbers in the summary table.
- Bootstrap (`python -m src.bootstrap`): both models beat the baseline, p(not better) < 1e-4;
  partial vs binary −0.008 [−0.040, +0.023], p(partial not better) = 0.72.
- **Empty-result check (reward-hacking candidate):** test predictions whose result is empty —
  base 44 (23 of them on non-empty gold), binary 54 (28), partial 48 (23); `empty_match` 21 / 26 / 25
  of 28 empty gold results. Binary shows a small increase in empty answers on non-empty gold (+5);
  partial none. Small, but to inspect manually in the answer review (diagnostic only, run locally).
- Modal credits: ≈ $0.3 (two test calls).

### 2026-12-20 — manual review of new `empty_match` cases on test

Cases where the trained model has `empty_match` and the base model does not (no case lost for binary;
partial loses `dev:226`). Data checked directly in the databases.

| id (db) | question | binary | partial | verdict |
|---|---|---|---|---|
| dev:294 (employee_hire_evaluation) | districts with shops < 3000 and > 10000 products | `... INTERSECT ...` with redundant `DISTINCT` | same | **same meaning as gold**; genuine fix (base joined a wrong table) |
| dev:397 (course_teach) | hometowns shared by ≥ 2 teachers | `GROUP BY hometown HAVING COUNT(*) >= 2` | same | **identical to gold**; genuine fix (base joined `course_arrange`, wrong result) |
| dev:224 (flight_2) | city that is the most frequent source airport | city of the single most frequent source airport (groups by airport, not city) | same | **close but not equivalent**; matches only because the `flight_2` join is always empty (see below) |
| dev:254 (flight_2) | flight numbers arriving in Aberdeen | `DestAirport = 'ABERDEEN'` (city name compared with airport code) | `DestAirport = 'ABER'` (guessed code) | **wrong meaning, chance match** on empty result |
| dev:59 (pets_1, binary) / dev:60 (pets_1, partial) | students with both a cat and a dog | scalar subquery `PetID = (SELECT PetID ... 'Cat')` — keeps only one pet id | two self-joins on Has_Pet/Pets, correct structure | binary: **wrong meaning, chance match**; partial: **right structure**, literal `'Cat'` vs data `'cat'` (case-sensitive) — empty either way here |

Why the results are empty:
- `flight_2`: in `flights` the airport codes have a leading space (`' APG'`) and in `airports` the city has
  a trailing space (`'Aberdeen '`), so the gold JOIN returns 0 rows for any question; any query that
  returns nothing "matches". Known Spider data defect.
- `pets_1`: no student owns both a cat and a dog (pets: 1001 → cat, 1002 → dog, dog), so the gold
  result is empty; with correct lowercase literals both predictions are also empty.

**Verdict:** of the new matches, 2 are genuine fixes (dev:294, dev:397) for both models; for binary
3 (dev:224, dev:254, dev:59) and for partial 2 (dev:224, dev:254) are not real fixes but chance
matches on empty gold results caused by data quirks, plus 1 partial case (dev:60) with right logic
and a wrong literal case. Effect on the headline numbers: at most 3 of 500 (0.6 pp) for binary and
2–3 of 500 for partial — far below the bootstrap CI half-width (≈ 5 pp). This is not reward hacking
(the models do not learn to return empty results deliberately: empty answers on non-empty gold are
28 vs 23 for base), but it is a measurement artefact worth mentioning.

### 2026-12-20 — executable rate vs accuracy: binary vs partial

| split | model | executable (Δ vs base) | EX (Δ vs base) | executable but wrong | EX / executable |
|---|---|---|---|---|---|
| test | base | 0.746 | 0.502 | 0.244 | 0.673 |
| test | binary @300 | 0.900 (+0.154) | 0.668 (+0.166) | 0.232 | 0.742 |
| test | partial @350 | 0.924 (+0.178) | 0.660 (+0.158) | 0.264 | 0.714 |
| val | base | 0.770 | 0.500 | 0.270 | 0.649 |
| val | binary @300 | 0.855 (+0.085) | 0.635 (+0.135) | 0.220 | 0.743 |
| val | partial @350 | 0.940 (+0.170) | 0.680 (+0.180) | 0.260 | 0.723 |

Test, partial − binary, paired bootstrap over databases: executable **+0.024 [+0.007, +0.039]**,
EX −0.008 [−0.040, +0.023].

**Yes — partial raises the executable rate more than binary, and more than its own accuracy on test**
(+17.8 pp executable vs +15.8 pp EX), while binary raises accuracy at least as much as executability
(+16.6 vs +15.4). The extra executable queries of partial are mostly wrong: the share of
"executes but wrong" goes up for partial (0.244 → 0.264) and down for binary (→ 0.232), and
EX / executable is lower for partial (0.714 vs 0.742). Consistent with the 0.2 reward for
"executes without error": partial learns to avoid errors, which does not by itself give correct
answers. A mild form of the reward shaping being exploited, not a collapse: partial's accuracy is
statistically indistinguishable from binary.

### 2026-12-20 — Qwen2.5-Coder-3B: baseline, smoke test, full `binary_3b` run started

- Model `Qwen/Qwen2.5-Coder-3B-Instruct` @ `488639f1ff808d1d3d0ba301aef8c11461451ec5`, pinned in
  `configs/binary_3b.yaml`, `configs/smoke_3b.yaml` and `MODELS` in `modal_app.py`; volume dir
  `/models/base-3b`. Same tokenizer family → same prompt lengths (`vllm_max_model_length: 4096` suffices).
- Baseline 3B (no training, same protocol): **val 0.635** (executable 0.880, empty_match 5),
  **test 0.624** (executable 0.870, empty_match 23, mean 167 tokens). Untrained 3B ≈ 1.5B after GRPO on val.
- Smoke test `smoke_3b` (10 steps, 20 examples): passed. The first attempt was stopped together with
  the local client after `checkpoint-5` (session interrupted; job was not started with `--detach`);
  the re-run **resumed from `checkpoint-5`** and finished `checkpoint-10` + `final` — resume logic
  verified. Step time 9.9–20.7 s, mean 13.6 s (1.5B smoke: ≈ 8 s), reward time ≈ 0.02 s per step.
- **No memory problems on L40S with the 1.5B hyperparameters: `binary_3b.yaml` differs from
  `binary.yaml` only in run name, model name and revision** (same `vllm_gpu_memory_utilization` 0.3,
  batch 8 × grad_accum 4, 8 generations → 4 prompts × 8 completions per step).
- Full run: `modal run --detach modal_app.py::train --config binary_3b`, seed 42, 500 steps.
  Estimate: 500 × 11–14 s ≈ 1.6–2 h → ≈ $3.5–4.5; plus val/test evaluation ≈ $1.
- From now on all Modal jobs are started with `--detach` (an interrupted local session stopped
  non-detached jobs once).
- Modal billing so far (report lags by a few hours): $6.25; estimated actual ≈ $8.

### 2026-12-20 — demo (1.5B, local RTX 4050)

- `modal_app.py::merge --run binary --checkpoint checkpoint-300` → `/models/binary-checkpoint-300-merged`;
  merged model and base model downloaded to `models/` (2.9 GB each, not in git).
- Local torch `2.14.0+cu130` (same version as the Modal image); pip stalled on the 2 GB wheel, so it
  was downloaded with curl and installed from the file.
- `app/demo.py` now loads two local dirs (base / merged GRPO), one model on the GPU at a time; result
  table shows column names; fixed: choosing an example no longer clears the question.
- **Local greedy (transformers, fp16) ≠ vLLM greedy (bf16)** on some questions: of 7 first candidates
  (GRPO right, base wrong in the official test run) only 3 held up locally — base was right locally on
  dev:984, dev:391, dev:658; GRPO was wrong on dev:121. Demo examples were therefore checked live
  (`app/check_examples.py`): 8 of 11 further candidates confirmed.
- `app/examples.json`: dev:602 (tvshow, unnecessary JOIN → column from the wrong table),
  dev:714 (world_1, `LifeExpectancy` from the wrong table), dev:9 (concert_singer, invented table
  `country`), dev:56 (pets_1, executes but missing `DISTINCT`). Backups: dev:1016, dev:849, dev:184, dev:701.
- Verified through the running app (`gradio_client`, both models): all 4 examples — base wrong, GRPO right.

### 2026-12-20 — demo: 3B GRPO in 4 bits (local RTX 4050, 6 GB)

- `modal_app.py::merge --run binary_3b --checkpoint checkpoint-500 --model 3b` →
  `/models/binary_3b-checkpoint-500-merged` (bf16, 6.2 GB), downloaded to `models/` (sizes checked
  against the volume). Modal credits ≈ $0.1.
- `app/demo.py`: third model "3B (4-bit) after GRPO", loaded with bitsandbytes 0.51.0, NF4,
  compute dtype float16 (`device_map="cuda"`). Still one model in GPU memory at a time.
  `USE_HUB_KERNELS=0` set in the demo: otherwise transformers tries to load the Liger Hub kernel,
  which needs triton (not available on Windows).
- Measured with `app/check_examples.py` (8 questions, greedy, `app/check_report.json`):

  | model (local) | peak GPU memory (torch) | load | s per answer, mean (max) | correct of 8 |
  |---|---|---|---|---|
  | 1.5B base, fp16 | 2.9 GB | 25 s | 29.7 (39.8) | 0 |
  | 1.5B GRPO @300, fp16 | 2.9 GB | 16 s | 10.5 (18.9) | 8 |
  | 3B GRPO @500, NF4 | 2.1 GB | 39 s | 28.4 (43.2) | 7 |

  `nvidia-smi` with the demo running on 3B: 2.3 GB used of 6 GB → fits with a large margin.
  4-bit generation is slow (bitsandbytes dequantizes on every token; the 1.5B GRPO model writes shorter
  answers): ≈ 30 s per question in the live demo. The 1.5B base model is slow for another reason:
  its answers are long.
- Re-check of the 4 demo examples on 3B 4-bit: dev:714, dev:9, dev:56 correct; **dev:602 wrong**
  (same unnecessary JOIN with `TV_series` as the 1.5B base model). The backups dev:1016, dev:849,
  dev:184, dev:701 are correct on 3B 4-bit, and in this run all 8 are wrong for 1.5B base and right for
  1.5B GRPO. `app/examples.json` now has two groups: "GRPO 1.5B correct, base 1.5B wrong" (the 4 original
  examples, with the 3B 4-bit result stored per example) and "3B (4-bit) GRPO correct, base 1.5B wrong"
  (dev:714, dev:9, dev:56, dev:701). There is no 3B base model in the demo (it would also need 4 bits and
  would not be measured like the report).
- Verified through the running app (`gradio_client`): 3B 4-bit on dev:56 → correct.

### 2026-12-20 — README checked from a clean clone

New folder, `git clone`, new venv (Python 3.12, Windows, Git Bash), steps exactly as in the README:
- `pip install -r requirements.txt` — 11 min (pulls a CPU torch 2.16 via peft/accelerate); `pytest -q` — 24 passed.
- Spider download with `curl` from Google Drive — works, sha256 matches; unzip → 166 databases;
  `python -m src.shortcuts` reproduces 0.084 on test. **Fixed:** README now gives
  `--splits val,test,train` (the committed `results/shortcuts.json` includes train).
- CUDA torch 2.14.0+cu130 with `--no-deps` → `cuda.is_available() = True`.
- Demo models without the Modal volume (it will be deleted at the end of the project): base 1.5B from the
  Hub at the pinned revision (`hf download`), adapters from the release (`python -m src.download_adapters`,
  sha256 checked), merged locally with `python -m src.merge_lora` (3B base from the Hub, ≈ 6 GB).
  **Changed:** README previously fetched the demo models from the volume; the local demo now uses the
  released 2-epoch 3B adapter (step 550) instead of the 1-epoch merge, which is not released.
- `app/demo.py` from the clone: all three models load; 1.5B base wrong / 1.5B GRPO right on dev:56;
  3B (4-bit) right on dev:602.
- 3B 2 epochs in 4 bits (`app/check_examples.py`, 8 questions): **8 of 8 correct** (the 1-epoch model
  missed dev:602), 2.1 GB peak GPU memory, **4.1 s per answer on average (max 6.2 s)** vs 28 s for the
  1-epoch model — its answers are about half as long. `app/examples.json` and `app/check_report.json`
  updated.

### 2026-12-20 — LoRA adapters published (GitHub Release `adapters-v1`)

- `lora-1.5b-binary-step300` (`runs/binary/checkpoint-300`), `lora-1.5b-partial-step350`
  (`runs/partial/checkpoint-350`), `lora-3b-binary-2ep-step550` (`runs/binary_3b_ep2/checkpoint-50`):
  adapter weights + config only (no optimizer state), `base_model_name_or_path` set to the HF id and
  `revision` to the pinned commit; `SHA256SUMS` in the release. Download: `python -m src.download_adapters`.
- 2026-12-21: added `lora-3b-binary-step500` (`runs/binary_3b/checkpoint-500`, 1 epoch, test EX 0.686),
  same format. Check: Qwen2.5-Coder-3B base at the pinned revision + this adapter gives exactly the weights
  of `models/binary_3b-checkpoint-500-merged` (max abs difference 0 on 8 tensors of layers 3 and 20;
  LoRA delta there 1.3e-4–4.5e-4); after that the local merged copy (6.2 GB) was deleted.
- 2026-12-23: added `lora-1.5b-binary-seed2-step400` (`runs/binary_seed2/checkpoint-400`, test EX 0.680;
  392 tensors, same format) and the training rollouts `completions-<run>.zip` for all 8 runs
  (`runs/<run>/completions`, 2 530 parquet files, ≈ 29 MB zipped; magic bytes checked). Download:
  `python -m src.download_adapters --completions`. `results/runs/smoke_3b_ep2/trainer_state.json` added to git.
- Check: the downloaded 1.5B binary adapter merged into `models/base` gives exactly the weights of the
  merged demo model (max abs difference 0 on 10 layer-10 tensors; LoRA delta there ≈ 2.4e-4).

### 2026-12-20 — error review: 30 test questions where 1.5B base is wrong

Sample: 30 of the 249 test questions the 1.5B base model gets wrong (greedy), drawn with
`random.Random(42).sample` (ids in `results/error_review_ids.json`). Each question gets **one primary
category** — the first thing that has to change in the base query — assigned by hand from the base SQL,
the gold SQL and the error message. "Fixed" = correct in the official test run of 1.5B GRPO binary
seed 1 (@300) or 3B GRPO binary 2 epochs (@550).

| category (primary error of 1.5B base) | n | fixed by 1.5B GRPO | fixed by 3B GRPO, 2 ep. |
|---|---|---|---|
| wrong column / table (column that does not exist there, alias mix-up) | 6 | 3 (1 by chance) | 5 (1 by chance) |
| JOIN: unnecessary join, column taken from the joined table | 8 | 4 | 4 |
| JOIN: missing join or wrong join path | 5 | 0 | 1 |
| WHERE condition (logic, negation, set operations) | 5 | 0 | 0 |
| aggregation / GROUP BY / DISTINCT | 2 | 2 | 2 |
| literal / case of a value | 2 | 1 | 1 |
| ORDER BY / LIMIT | 0 | — | — |
| other: output columns (order, extra column) | 2 | 0 | 0 |
| **total** | **30** | **10 (9 genuine)** | **13 (12 genuine)** |

"By chance" = dev:254, an empty-result match caused by trailing spaces in `flight_2` city names (see the
empty_match review above). On the full test set seed 1 fixes 108 of 249 (43 %); this sample has 10 of 30.

**What GRPO fixes:** schema linking and removing joins the question does not need — the error types
whose fix is visible in the execution result of a single table. **What it does not fix:** query logic
(WHERE with negation or "both A and B", INTERSECT/EXCEPT), multi-hop join paths, and exact value
literals. The 3B model additionally fixes 3 questions that need the right join (dev:242, dev:672, dev:698);
for dev:242 it writes `HAVING COUNT(...) >= 10` where gold has `> 10` — the same result on this data, so
that fix is partly luck.

Examples (base → trained):
- *Wrong column / table.* dev:698 "area code in which the most voters voted": base
  `SELECT T1.area_code FROM VOTES AS T1 JOIN AREA_CODE_STATE AS T2 ...` → `no such column: T1.area_code`;
  1.5B GRPO drops the join and still reads `area_code` from `VOTES` (error); 3B GRPO reads it from
  `AREA_CODE_STATE` joined on `state` → correct. dev:542 (enrolments): all three reference a non-existent
  column or keep a column order different from gold (gold also lists `student_id` twice) → not fixed.
  dev:254 "flights arriving in Aberdeen": base takes `FlightNo` from `airports`; both GRPO models write
  `WHERE DestAirport = 'Aberdeen'` — semantically wrong (`DestAirport` holds codes), counted correct
  only because both results are empty.
- *Unnecessary JOIN.* dev:391 "hometown of the youngest teacher": base joins `course_arrange` and reads
  `T2.Hometown` (does not exist) → both GRPO models: `SELECT Hometown FROM teacher ORDER BY Age ASC
  LIMIT 1` (correct). dev:774 "African countries with population less than any country in Asia": base
  joins `countrylanguage` (duplicates rows); both GRPO models remove the join but use `MIN` instead of
  `MAX` in the subquery → still wrong (the gold reads "less than any" as "less than the largest").
  dev:790: the join is removed, but gold lists columns in a different order than the question asks
  (`Name, population` vs "population, name") → our order-strict comparison counts it wrong.
- *Missing join / wrong path.* dev:100 "car makers who produced a car in 1970" needs 4 tables: base
  joins `car_makers` to `cars_data` directly (`no such column`); 1.5B GRPO queries `Year` from
  `car_makers` (error); 3B GRPO builds the full 4-table path but returns `FullName` instead of `Maker`.
  dev:672 "poker players by earnings": base reads `Name` from `poker_player`; 1.5B GRPO reads
  `Earnings` from `people` (error); 3B GRPO joins `people` and `poker_player` → correct.
- *WHERE.* dev:1029 "citizenships shared by singers born before 1945 and after 1955": base and both
  GRPO models write `BETWEEN 1945 AND 1955` (the opposite) → gold needs INTERSECT. dev:765 "life
  expectancy where English is not official": 1.5B GRPO excludes every country where English is spoken
  at all (`NOT IN` without `IsOfficial`); 3B GRPO filters joined rows with `!=` — both wrong.
  dev:111: base splits the literal "amc hornet sportabout (sw)" into two conditions on invented
  columns; 3B GRPO joins correctly but uses a different case of the literal → wrong.
- *Aggregation.* dev:56 `COUNT(PetType)` → `COUNT(DISTINCT PetType)`; dev:1030
  `COUNT(DISTINCT feature_type_code)` → `COUNT(*)` — both fixed by both models.
- *Literal.* dev:957 `state = 'VA'` → `'Virginia'` (fixed by both); dev:53 `'Dog'` vs data `'dog'`:
  1.5B GRPO keeps `'Dog'` and drops the student condition; 3B GRPO writes `'dog'` but gets
  `ambiguous column name: PetID`.
- *Output columns.* dev:49, dev:267: correct query, columns in a different order than gold
  (`PetType, MAX(weight)` vs `max(weight), petType`); neither GRPO model changes the order. With Spider's
  official evaluation, which ignores column order, these would count as correct — our comparison is
  stricter (see Decisions), identically for all models.

### 2026-12-20 — web demo on Modal (3B GRPO 2 epochs, bf16, L4)

- `modal run modal_app.py::merge --run binary_3b_ep2 --checkpoint checkpoint-50 --model 3b` →
  `/models/binary_3b_ep2-checkpoint-50-merged`.
- `demo_modal.py` (app `text2sql-demo`, `modal deploy`): Gradio UI from `app/demo.py` (refactored:
  `build_app` takes an answer function) + vLLM on L4, `max_containers=1`, `scaledown_window=300`,
  password from Modal Secret `text2sql-demo` (`DEMO_PASSWORD`, user `demo`). Modes: greedy and voting over
  8 samples (`src/vote.py` rule, sampling seed 0).
- Measured: cold start ≈ 150 s to the first page (vLLM load 112–120 s inside the container); warm page
  1.4 s; per answer 2.3–5.2 s greedy, 2.3–8.8 s voting (8 test questions). Wrong password rejected.
- **L4 ≠ L40S greedy:** of the 4 "greedy wrong, voting right" questions taken from the official run,
  2 (dev:711, dev:427) were already right with greedy on L4 — numerical differences between GPUs change
  some greedy answers. Voting examples were therefore re-checked on the deployed demo: dev:53, dev:279,
  dev:708, dev:166 — greedy wrong, voting right, identical in 2 repeated runs (`app/examples_modal.json`).
  For 3 other candidates (dev:353, dev:943, dev:6) voting was also wrong on L4.
- Cost: L4 ≈ $0.8/h while a container runs; a session ≈ cold start + use + 5 min idle. Deploy + tests ≈ $0.3.
- Update: the question list hides `flight_2` (45 questions; trailing spaces in city values make wrong
  queries match on empty results) and questions whose gold result is empty (11 more) → 444 of 500 shown;
  all 8 curated examples remain. When a query returns no rows the status says «пустой результат —
  совпадение может быть случайным». Password replaced by the author; the old one is rejected.

### 2026-12-20 — execution voting and pass@8 (inference only, no training)

Protocol (`src/vote.py`, `modal_app.py::vote`): 8 samples per question, temperature 0.7, same prompt,
max 512 new tokens, vLLM `seed=0`; every query is executed; non-executable queries do not vote;
the most frequent result wins, ties → result whose first query came earliest, representative =
earliest query of that result; all 8 non-executable → first sample. pass@8 = any of the same 8 correct.
Decision: candidates are grouped by result as **multisets** (same float rounding as the reward) —
whether the gold query has ORDER BY is unknown at inference, so using that flag would leak gold
information; the selected query is then scored exactly like greedy (order-sensitive if gold has ORDER BY).
One fixed call per model (val and test in one call). Bootstrap: voting vs greedy of the same model
(paired over databases). Modal credits: ≈ $0.4 per model.

| test (n = 500) | greedy | voting@8 | voting − greedy [95 % CI] | pass@8 | mean accuracy of one sample (T = 0.7) |
|---|---|---|---|---|---|
| 1.5B base | 0.502 | 0.666 | +0.164 [+0.128, +0.203] | 0.770 | 0.463 |
| 1.5B GRPO binary @300 | 0.668 | 0.714 | +0.046 [+0.021, +0.073] | 0.778 | 0.651 |
| 1.5B GRPO partial @350 | 0.660 | 0.702 | +0.042 [+0.018, +0.071] | 0.792 | 0.652 |
| 3B base | 0.624 | 0.716 | +0.092 [+0.057, +0.125] | 0.822 | 0.603 |

Val (n = 200): 1.5B base 0.500 → 0.655 (+0.155 [+0.107, +0.207]), pass@8 0.775; binary 0.635 → 0.685
(+0.050 [+0.025, +0.081]), pass@8 0.785; partial 0.680 → 0.690 (+0.010 [−0.031, +0.055]), pass@8 0.795;
3B base 0.635 → 0.770 (+0.135 [+0.090, +0.186]), pass@8 0.840.

Findings:
- **Voting on the untrained 1.5B (0.666) matches GRPO greedy (0.668)** — at 8× inference cost, without training.
- **GRPO hardly moves pass@8** (0.770 → 0.778 / 0.792 on test) while greedy and per-sample accuracy rise
  (0.46 → 0.65): GRPO mostly makes the model produce, as its first/typical answer, queries it could
  already find within 8 tries; it does not visibly widen the set of solvable questions.
- Consequently voting adds much less after GRPO (+4–5 pp vs +16 pp): the samples agree more
  (mean distinct results per question 1.85 base → 1.40 binary / 1.55 partial).
- GRPO + voting is the best 1.5B setup (0.714), still at the level of 3B base + voting (0.716).
- Caveat: one fixed sampling run per model (seed 0); sampling noise of voting not measured separately.

### 2026-12-20 — 3B: checkpoint selection, test, comparison with 1.5B

- Training: 500/500 steps, 104 min of steps (mean 12.4 s/step; 1.5B: 6.3 s). Training reward
  0.58 (steps 1–100) → 0.70 (401–500); `frac_reward_zero_std` 0.38 → 0.56; entropy 0.29 → 0.23;
  mean length 178 → 133 tokens. Curves in `results/figures/training_curves.png`.
- Val EX by step (two evaluation calls: steps 50–200 while training was running, then 250–final;
  call-to-call noise ≈ ±1.5 pp as measured earlier):

| step | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | final |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3B binary EX | 0.600 | 0.650 | 0.685 | 0.690 | 0.665 | 0.685 | 0.700 | 0.730 | 0.735 | **0.740** | 0.735 |
| 3B binary executable | 0.865 | 0.870 | 0.875 | 0.875 | 0.855 | 0.890 | 0.900 | 0.910 | 0.935 | 0.935 | 0.930 |

  Base 3B on val: 0.635. Step 50 is below the base (0.600). **Selected: `checkpoint-500`** (rule:
  highest val EX). Val EX was still rising at the end of the epoch → 3B is probably under-trained with
  1 epoch; not extended (protocol: same hyperparameters as 1.5B).
- Test (one fixed call): **0.686** (executable 0.940, empty_match 26, mean 122 tokens) vs base 3B 0.624:
  **+0.062 [+0.024, +0.099]**, p(not better) = 0.0005.
- GRPO gain 1.5B vs 3B (`python -m src.compare_gains`, paired over databases, same test examples):
  1.5B +0.166 [+0.106, +0.229], 3B +0.062 [+0.024, +0.099], **difference +0.104 [+0.023, +0.189]**,
  p = 0.005. On val: +0.135 vs +0.105, difference +0.030 [−0.056, +0.117] (n.s.).
  Interpretation: the 1.5B base loses many points on schema-linking errors (`no such column`, 116 of
  127 failures) that the execution reward fixes directly; the 3B base makes far fewer (executable 0.870
  vs 0.746), so there is less headroom of this kind. One seed per size.
- Voting for 3B binary @500: test 0.686 → 0.748 (+0.062 [+0.028, +0.092]), pass@8 0.830;
  val 0.740 → 0.790 (+0.050 [−0.013, +0.112]), pass@8 0.855.
- Modal credits: billing report shows $10.62 for the month (lags by hours); estimated actual
  ≈ $14–15 in total for the project so far.

### 2026-12-20 — 1.5B `binary`, second seed (`configs/binary_seed2.yaml`, seed 43)

- Identical to `binary.yaml` except `seed` (42 → 43; affects LoRA init, data order and sampling).
  **No separate smoke test** (deviation from the protocol): same code path and config as the finished
  `binary` run, only the seed differs.
- Training: 500/500 steps, 59 min of steps (seed 1: 52 min). Reward (mean of first / last 50 steps)
  0.45 → 0.63 (seed 1: 0.37 → 0.64); mean length 184 → 142 tokens (seed 1: 185 → 114);
  frac_reward_zero_std last 50 steps 0.54 (0.55). No errors. `results/runs/binary_seed2/trainer_state.json`.
- Val (one call, all checkpoints):

  | step | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | final |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | seed 2 EX | 0.570 | 0.560 | 0.555 | 0.590 | 0.565 | 0.645 | 0.655 | **0.660** | 0.655 | 0.660 | 0.660 |
  | seed 1 EX | 0.495 | 0.515 | 0.560 | 0.600 | 0.600 | **0.635** | 0.630 | 0.625 | 0.625 | 0.620 | 0.635 |

  Same rule → **`checkpoint-400`** (0.660, first of the ties). Both seeds jump at step 300 and then plateau.
- Test (one fixed call): **0.680** (executable 0.908, empty_match 25, mean 131 tokens) vs base 0.502:
  **+0.178 [+0.118, +0.249]**. Val: +0.160 [+0.086, +0.231].
- **Seed 2 vs seed 1** (paired, test): +0.012 [−0.024, +0.049], p(not better) = 0.26 → no detectable
  difference; the gain reproduces (+0.166 vs +0.178). Per question: both right 307, both wrong 133,
  only seed 1 right 27, only seed 2 right 33 (agreement 88 %).
- Voting (8 samples, T = 0.7): test 0.680 → 0.722 (+0.042 [+0.020, +0.063]), pass@8 0.802;
  val 0.660 → 0.725 (+0.065 [+0.018, +0.128]), pass@8 0.790. Voting seed 2 vs seed 1: +0.008 [−0.024, +0.043].
- Files: `results/{val,test}_binary_seed2_*`, `results/bootstrap_*seed2*.json`.

### 2026-12-20 — 3B `binary`, second epoch on new data (`configs/binary_3b_ep2.yaml`)

- New split `data/splits/train2.json` (`python -m src.splits --extra-train train2`, seed 42): 2000
  examples from the same 125 train databases, none of the 2000 `train.json` ids (pool of 4090 unused
  examples after dropping 3 failing gold queries), no val/test databases (`train2_report.json`).
- LoRA starts from `binary_3b/checkpoint-500` (`init_adapter`; weights checked after loading); fresh
  optimizer and the same linear LR schedule 2e-5 → 0 over 500 steps (a warm restart, not a true resume:
  a true resume would continue the finished schedule at LR ≈ 0 and expect the old data order).
  TRL syncs weights to vLLM before the first generation (`_last_loaded_step = -1`), so rollouts use the
  adapter from step 1.
- Smoke test (`smoke_3b_ep2`, 10 steps / 20 examples): passed, adapter loaded (504 tensors), mean reward
  0.63 over 10 steps (3B from scratch: 0.50 over its first 10 steps). Modal credits ≈ $0.3.
- Training: 500/500 steps, 79 min of steps (epoch 1: 104 min; answers are shorter). Reward first / last
  50 steps 0.74 → 0.80; mean length 101 → 62 tokens; entropy 0.22 → 0.09; frac_reward_zero_std last
  50 steps 0.74 (epoch 1: 0.58) → fewer groups give a learning signal. No errors.
- Val (one call; step = global step, epoch 1 values from the earlier call):

  | step | 500 (ep. 1) | 550 | 600 | 650 | 700 | 750 | 800 | 850 | 900 | 950 | 1000 | final |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 3B EX | 0.740 | **0.770** | 0.725 | 0.730 | 0.745 | 0.745 | 0.755 | 0.755 | 0.760 | 0.760 | 0.760 | 0.760 |

  Same rule over the whole 1000-step trajectory → **`binary_3b_ep2/checkpoint-50`** (global step 550,
  0.770). It is a single peak (the next checkpoint is 0.725, the end plateau 0.760), within the eval
  noise; the rule was applied as fixed.
- Test (one fixed call): **0.720** (executable 0.964, empty_match 26, mean 64 tokens) vs base 3B 0.624:
  **+0.096 [+0.062, +0.127]**; vs 3B epoch 1 (0.686): **+0.034 [+0.010, +0.059]**, p = 0.003.
  Val vs base 3B: +0.135 [+0.091, +0.190].
- Voting: test 0.720 → 0.744 (+0.024 [+0.003, +0.050]), pass@8 0.816; val 0.770 → 0.805, pass@8 0.865.
  vs epoch 1: voting −0.004 [−0.028, +0.025], pass@8 −0.014 [−0.028, +0.002] → the extra epoch helps
  greedy only; the 8 samples are less diverse (mean distinct results per test question 1.33 vs 1.42 after epoch 1).
- Gain comparison with the 2-epoch 3B (`results/compare_gains_test_3b_ep2.json`,
  `compare_gains_test_seed2_3b_ep2.json`): 1.5B gain − 3B gain = +0.070 [−0.002, +0.148] (seed 1),
  +0.082 [+0.012, +0.162] (seed 2). 3B 2 epochs vs 1.5B GRPO: +0.052 [−0.002, +0.109] (seed 1),
  +0.040 [−0.014, +0.095] (seed 2).
- Modal credits for both runs with smoke, evaluation and voting, plus the 3B merge: ≈ $8.5 estimated
  (≈ 4.2 h L40S). Billing summary now shows $16.92 metered for the month (lags by hours); estimated
  actual ≈ $23 for the project.

## Decisions

- **3B second epoch as a warm restart** (adapter from step 500, new optimizer, LR schedule restarted)
  on 2000 new examples rather than a second pass over the same 2000: a true resume of the finished run
  would continue at LR ≈ 0; new data avoids repeating prompts. Checkpoint chosen over both epochs.
- **Second seed only for 1.5B binary** (the main configuration), seed 43; no smoke test for it
  (identical code and config to a finished run).
- **3B uses exactly the 1.5B hyperparameters** (no memory problems on L40S); no changes to
  `vllm_gpu_memory_utilization`, batch or grad_accum were needed.
- **Voting groups candidates by result as multisets** (no ORDER BY information from gold at inference).
- **Demo only on 1.5B** at first: 3B in fp16 does not fit into 6 GB. **Changed later:** 3B GRPO added
  in 4 bits (NF4), which fits (2.3 GB) but is ≈ 3× slower per answer than 1.5B GRPO; reported numbers
  stay bf16 on Modal. The local demo now uses the 2-epoch 3B (≈ 4 s per answer).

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
