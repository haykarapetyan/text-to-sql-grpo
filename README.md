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

Gradio app on a local GPU (tested on RTX 4050 Laptop, 6 GB) with `transformers` in fp16; one model in
GPU memory at a time, switch "base model" / "after GRPO" in the UI. Only the 1.5B model is used:
3B in fp16 does not fit into 6 GB.

```bash
# CUDA build of torch (the default PyPI wheel is CPU-only on Windows)
.venv/Scripts/python -m pip install --force-reinstall --no-deps torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130

# models from the Modal volume (base model + GRPO binary checkpoint-300 merged into it)
modal volume get text2sql /models/base models/
modal volume get text2sql /models/binary-checkpoint-300-merged models/

.venv/Scripts/python app/demo.py          # http://127.0.0.1:7860
```

`app/examples.json` holds four test questions checked live on this setup where the GRPO model is
right and the base model is wrong (`python app/check_examples.py --ids ...` re-checks candidates).
