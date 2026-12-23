# Text-to-SQL with GRPO

Fine-tuning `Qwen/Qwen2.5-Coder-1.5B-Instruct` (and `-3B-Instruct`) with GRPO (TRL) and an
execution-based reward on Spider 1.0. We compare a binary reward with a partial-credit reward, two model
sizes, a second seed, a second epoch for 3B, and execution voting over 8 samples.

Results, the full experiment log and the list of decisions: [`results/results.md`](results/results.md)
(summary table at the top; figures in `results/figures/`).

Training and evaluation run on [Modal](https://modal.com) (vLLM does not run on Windows); locally: code,
CPU tests and the demo. Commands below use Windows paths (`.venv/Scripts/python`) in Git Bash; on Linux/macOS
use `python3 -m venv .venv` and `.venv/bin/python`.

## Local setup

```bash
git clone https://github.com/haykarapetyan/text-to-sql-grpo.git && cd text-to-sql-grpo
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest -q          # unit tests on a toy SQLite database, no data needed
```

## Data

Spider 1.0, official archive from <https://yale-lily.github.io/spider>
(Google Drive id `1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J`).

- downloaded: 2026-12-20
- `spider_data.zip` sha256: `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`

```bash
mkdir -p data/raw
curl -L -o data/raw/spider_data.zip \
  "https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t"
sha256sum data/raw/spider_data.zip
unzip -q data/raw/spider_data.zip -d data/ && rm -rf data/__MACOSX
```

If the Google Drive download is refused, download the archive in a browser from the Spider page and put
it at `data/raw/spider_data.zip`.

### Splits (`data/splits/`, tracked in git)

Built by `python -m src.splits` (seed 42), disjoint by database:

| split | source | examples | databases |
|---|---|---|---|
| train | `train_spider.json`, databases not in val | 2000 | 125 |
| val | `train_spider.json`, 15 held-out databases | 200 | 15 |
| test | `dev.json` (final evaluation only) | 500 | 20 |
| train2 | `train_spider.json`, same databases as train, none of its examples (3B second epoch) | 2000 | 125 |

Gold queries that fail on SQLite, time out or return more than 10 000 rows are dropped before sampling
(13 in train, 2 in dev; list in `data/splits/split_report.json`). `train2` is built by
`python -m src.splits --extra-train train2` (`data/splits/train2_report.json`).

## Reproduction on Modal

All entry points are in `modal_app.py` (GPU L40S, data/models/checkpoints/results on the volume `text2sql`).
Versions are pinned in the image (`trl[vllm,peft]==1.20.0`); `results/pip_freeze.txt` is its `pip freeze`.

```bash
export MSYS_NO_PATHCONV=1                      # Git Bash only: keep /data/... volume paths unchanged
modal setup                                    # once
modal volume create text2sql
modal volume put text2sql data/spider_data/database /data/database
modal volume put text2sql data/spider_data/train_spider.json /data/train_spider.json
modal volume put text2sql data/spider_data/dev.json /data/dev.json

modal run modal_app.py::download_model                 # 1.5B at the pinned revision
modal run modal_app.py::download_model --model 3b      # 3B
modal run modal_app.py::evaluate --split test          # baseline (also --split val; --model 3b)

modal run modal_app.py::train --config smoke           # smoke test, 10 steps
modal run --detach modal_app.py::train --config binary # full run (also partial, binary_seed2, binary_3b,
                                                       # then binary_3b_ep2, which starts from binary_3b)
modal run modal_app.py::evaluate --split val --run binary --checkpoints all          # selection on val
modal run modal_app.py::evaluate --split test --run binary --checkpoints checkpoint-300
modal run modal_app.py::vote --run binary --checkpoint checkpoint-300                # voting, val + test
modal volume get text2sql /results/test_binary_checkpoint-300.jsonl results/         # fetch results
```

Analysis (local, CPU) on the fetched `results/*.jsonl`:

```bash
.venv/Scripts/python -m src.bootstrap results/test_base.jsonl results/test_binary_checkpoint-300.jsonl
.venv/Scripts/python -m src.summary_table --split test --binary-3b binary_3b_checkpoint-500 \
    --binary-seed2 binary_seed2_checkpoint-400 --binary-3b-ep2 binary_3b_ep2_checkpoint-50
.venv/Scripts/python -m src.plots --runs binary=results/runs/binary/trainer_state.json \
    partial=results/runs/partial/trainer_state.json binary_3b=results/runs/binary_3b/trainer_state.json \
    binary_seed2=results/runs/binary_seed2/trainer_state.json binary_3b_ep2=results/runs/binary_3b_ep2/trainer_state.json
.venv/Scripts/python -m src.shortcuts --splits val,test,train   # trivial-query lower bound (needs data/)
```

## Trained LoRA adapters (GitHub Release)

Adapters of the checkpoints selected on val are published in the release
[`adapters-v1`](https://github.com/haykarapetyan/text-to-sql-grpo/releases/tag/adapters-v1):

| adapter | base model | checkpoint | test EX (greedy) |
|---|---|---|---|
| `lora-1.5b-binary-step300` | Qwen/Qwen2.5-Coder-1.5B-Instruct | binary reward, step 300 | 0.668 |
| `lora-1.5b-binary-seed2-step400` | Qwen/Qwen2.5-Coder-1.5B-Instruct | binary reward, seed 2, step 400 | 0.680 |
| `lora-1.5b-partial-step350` | Qwen/Qwen2.5-Coder-1.5B-Instruct | partial reward, step 350 | 0.660 |
| `lora-3b-binary-step500` | Qwen/Qwen2.5-Coder-3B-Instruct | binary reward, 1 epoch, step 500 | 0.686 |
| `lora-3b-binary-2ep-step550` | Qwen/Qwen2.5-Coder-3B-Instruct | binary reward, 2 epochs, step 550 | 0.720 |

```bash
gh auth login                                   # the repository may be private
.venv/Scripts/python -m src.download_adapters   # -> adapters/<name>/, sha256 checked; --only <name> for one
```

Each `adapter_config.json` names the base model and its pinned revision. The 2-epoch 3B adapter
continues training from `lora-3b-binary-step500` (warm restart on 2 000 new examples).

The same release has the rollouts logged during training (TRL `log_completions=True`: prompts, completions
and rewards of every step), one archive per run, `completions-<run>.zip` (0.1–5 MB each):

```bash
.venv/Scripts/python -m src.download_adapters --completions   # -> adapters/completions/<run>/completions_<step>.parquet
.venv/Scripts/python -m pip install pyarrow                  # to read them with pandas.read_parquet
```

## Demo (local GPU)

Gradio app on a local GPU (tested on RTX 4050 Laptop, 6 GB) with `transformers`; one model in GPU
memory at a time. Models in the UI: "1.5B base" and "1.5B after GRPO" (binary, step 300; fp16), and
"3B (4-bit) after GRPO" (binary, 2 epochs, step 550) — 3B in fp16 does not fit into 6 GB, so it is
loaded in 4 bits with bitsandbytes (NF4, fp16 compute; ≈ 2.3 GB, ≈ 4 s per answer). All numbers in
`results/` are from bf16 vLLM on Modal, not from the demo. Needs the Spider databases (section Data).

```bash
# CUDA build of torch (the default PyPI wheel is CPU-only on Windows)
.venv/Scripts/python -m pip install --force-reinstall --no-deps torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130

# base model from the Hugging Face Hub at the pinned revision (≈ 3 GB)
.venv/Scripts/hf download Qwen/Qwen2.5-Coder-1.5B-Instruct --revision 2e1fd397ee46e1388853d2af2c993145b0f1098a \
    --local-dir models/base
# GRPO models: released adapters merged into the base models (bf16, on CPU)
.venv/Scripts/python -m src.download_adapters --only lora-1.5b-binary-step300,lora-3b-binary-2ep-step550
.venv/Scripts/python -m src.merge_lora --base models/base \
    --adapter adapters/lora-1.5b-binary-step300 --out models/binary-checkpoint-300-merged
.venv/Scripts/python -m src.merge_lora --base Qwen/Qwen2.5-Coder-3B-Instruct \
    --revision 488639f1ff808d1d3d0ba301aef8c11461451ec5 \
    --adapter adapters/lora-3b-binary-2ep-step550 --out models/binary_3b_ep2-checkpoint-50-merged   # optional, ≈ 6 GB download

.venv/Scripts/python app/demo.py          # http://127.0.0.1:7860
```

`app/examples.json` holds test questions checked live on this setup, in two groups: 1.5B GRPO right
and 1.5B base wrong; 3B (4-bit) GRPO right and 1.5B base wrong
(`python app/check_examples.py --ids ...` re-checks candidates and measures time and GPU memory).

## Web demo on Modal (3B GRPO, bf16, vLLM on L4)

`demo_modal.py` serves the same Gradio interface for the 3B GRPO binary model (2 epochs, global step
550) merged in bf16, with vLLM on one L4 — the same setting as the reported numbers. Two modes:
one answer (greedy) and voting over 8 samples (T = 0.7, most frequent execution result wins).
At most one container; it stops after 5 minutes without requests, so idle time costs nothing.

```bash
modal run modal_app.py::merge --run binary_3b_ep2 --checkpoint checkpoint-50 --model 3b   # once
modal secret create text2sql-demo DEMO_PASSWORD=<password> --force   # user name in the login form: demo
modal deploy demo_modal.py        # prints the URL
modal app stop text2sql-demo      # take it down
```

Cold start (first request after idle) ≈ 2–2.5 min, of which ≈ 2 min is vLLM loading the model; then
≈ 2–5 s per answer in greedy mode and ≈ 2–9 s with voting. A changed password is picked up by the next
container (after 5 idle minutes, or after `modal deploy` again). `app/examples_modal.json` holds
questions checked on the deployed demo.

## Repository layout

```
modal_app.py        Modal entry points: download_model, evaluate, vote, train, merge, rescore
demo_modal.py       web demo on Modal
configs/            experiment configs (YAML); [default] marks values that were not tuned
src/                sql_utils (prompt, SQL execution, comparison, rewards), splits, evaluate, train_grpo,
                    vote, bootstrap, compare_gains, summary_table, plots, shortcuts, merge_lora,
                    download_adapters
tests/              unit tests on a toy SQLite database
app/                local Gradio demo and checked examples
data/splits/        split files (the rest of data/ is not in git)
results/            results.md, per-example predictions, bootstrap outputs, figures, trainer states
```
