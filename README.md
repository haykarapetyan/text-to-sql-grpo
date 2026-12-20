# Text-to-SQL with GRPO

Fine-tuning `Qwen/Qwen2.5-Coder-1.5B-Instruct` with GRPO (TRL) and an execution-based reward on Spider 1.0.
We compare a binary reward with a partial-credit reward.

> Work in progress — full reproduction instructions will be added at the end of the project.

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

### Splits (`data/splits/`, tracked in git)

Built by `python -m src.splits` (seed 42), disjoint by database:

| split | source | examples | databases |
|---|---|---|---|
| train | `train_spider.json`, databases not in val | 2000 | 125 |
| val | `train_spider.json`, 15 held-out databases | 200 | 15 |
| test | `dev.json` (final evaluation only) | 500 | 20 |

Gold queries that fail on SQLite, exceed the 2 s timeout or return more than 10 000 rows are dropped
before sampling (13 in train, 2 in dev; list in `data/splits/split_report.json`).

## Local setup

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest -q
```

## Demo (local GPU)

Gradio app on a local GPU (tested on RTX 4050 Laptop, 6 GB) with `transformers`; one model in GPU
memory at a time. Models in the UI: "1.5B base" and "1.5B after GRPO" (fp16), and
"3B (4-bit) after GRPO" — 3B in fp16 does not fit into 6 GB, so it is loaded in 4 bits with
bitsandbytes (NF4, fp16 compute; ≈ 2.3 GB, ≈ 30 s per answer). All numbers in `results/` are from
bf16 vLLM on Modal, not from the demo.

```bash
# CUDA build of torch (the default PyPI wheel is CPU-only on Windows) and bitsandbytes for the 3B model
.venv/Scripts/python -m pip install --force-reinstall --no-deps torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
.venv/Scripts/python -m pip install bitsandbytes==0.51.0

# models from the Modal volume: base 1.5B, 1.5B GRPO checkpoint-300 and 3B GRPO checkpoint-500 (merged)
modal volume get text2sql /models/base models/
modal volume get text2sql /models/binary-checkpoint-300-merged models/
modal volume get text2sql /models/binary_3b-checkpoint-500-merged models/   # optional, 6.2 GB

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

Cold start (first request after idle) ≈ 2.5 min, of which ≈ 2 min is vLLM loading the model; then
≈ 2–5 s per answer in greedy mode and ≈ 2–9 s with voting. A changed password is picked up by the next
container (after 5 idle minutes, or after `modal deploy` again). `app/examples_modal.json` holds
questions checked on the deployed demo.

## Trained LoRA adapters (GitHub Release)

Adapters of the checkpoints selected on val are published in the release
[`adapters-v1`](https://github.com/haykarapetyan/text-to-sql-grpo/releases/tag/adapters-v1):

| adapter | base model | checkpoint | test EX (greedy) |
|---|---|---|---|
| `lora-1.5b-binary-step300` | Qwen/Qwen2.5-Coder-1.5B-Instruct | binary reward, step 300 | 0.668 |
| `lora-1.5b-partial-step350` | Qwen/Qwen2.5-Coder-1.5B-Instruct | partial reward, step 350 | 0.660 |
| `lora-3b-binary-2ep-step550` | Qwen/Qwen2.5-Coder-3B-Instruct | binary reward, 2 epochs, step 550 | 0.720 |

```bash
gh auth login                                   # the repository may be private
.venv/Scripts/python -m src.download_adapters   # -> adapters/<name>/, sha256 checked; --only <name> for one
# merge into the base model (pinned revision from adapter_config.json), e.g. for the local demo:
.venv/Scripts/python -m src.merge_lora --base Qwen/Qwen2.5-Coder-1.5B-Instruct \
    --revision 2e1fd397ee46e1388853d2af2c993145b0f1098a \
    --adapter adapters/lora-1.5b-binary-step300 --out models/binary-checkpoint-300-merged
```
