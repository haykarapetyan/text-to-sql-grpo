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
