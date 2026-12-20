"""Build database-disjoint train/val/test splits from Spider 1.0 and check for leakage.

Each split file is a list of {"id", "db_id", "question", "query"}; "id" is
"<source file>:<index in that file>".

Usage: python -m src.splits [--spider data/spider_data] [--out data/splits] [--seed 42]
       python -m src.splits --extra-train train2   # 2000 more train examples, existing splits kept
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.sql_utils import db_path, execute_sql

N_TRAIN, N_VAL, N_TEST, N_VAL_DBS = 2000, 200, 500, 15
MIN_VAL_DB_SIZE = 10  # val databases need enough examples to reach 200 from 15 databases


def load(spider: Path, name: str) -> list[dict]:
    data = json.loads((spider / name).read_text(encoding="utf-8"))
    return [{"id": f"{name.removesuffix('.json')}:{i}", "db_id": e["db_id"],
             "question": e["question"], "query": e["query"]} for i, e in enumerate(data)]


def gold_ok(examples: list[dict], root: Path) -> tuple[list[dict], list[dict]]:
    """Drop examples whose gold query fails, times out or returns too many rows."""
    ok, bad = [], []
    for e in examples:
        _, err = execute_sql(str(db_path(e["db_id"], root)), e["query"])
        (bad if err else ok).append({**e, "error": err} if err else e)
    return ok, bad


def build(spider: Path, seed: int):
    rng = random.Random(seed)
    root = spider / "database"
    train_all, bad_train = gold_ok(load(spider, "train_spider.json"), root)
    dev_all, bad_dev = gold_ok(load(spider, "dev.json"), root)

    by_db = defaultdict(list)
    for e in train_all:
        by_db[e["db_id"]].append(e)
    candidates = sorted(db for db, ex in by_db.items() if len(ex) >= MIN_VAL_DB_SIZE)
    val_dbs = set(rng.sample(candidates, N_VAL_DBS))

    val_pool = [e for e in train_all if e["db_id"] in val_dbs]
    train_pool = [e for e in train_all if e["db_id"] not in val_dbs]
    splits = {
        "train": rng.sample(train_pool, N_TRAIN),
        "val": rng.sample(val_pool, N_VAL),
        "test": rng.sample(dev_all, N_TEST),
    }
    stats = {"seed": seed, "dropped_gold_train": len(bad_train), "dropped_gold_dev": len(bad_dev),
             "dropped_examples": [{k: e[k] for k in ("id", "db_id", "error")} for e in bad_train + bad_dev],
             "val_dbs": sorted(val_dbs)}
    return splits, stats


def check_disjoint(splits: dict[str, list[dict]]) -> dict:
    dbs = {k: {e["db_id"] for e in v} for k, v in splits.items()}
    ids = {k: {e["id"] for e in v} for k, v in splits.items()}
    report = {}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        report[f"db_overlap_{a}_{b}"] = sorted(dbs[a] & dbs[b])
        report[f"id_overlap_{a}_{b}"] = len(ids[a] & ids[b])
    for k, v in splits.items():
        report[f"{k}_size"] = len(v)
        report[f"{k}_n_dbs"] = len(dbs[k])
        report[f"{k}_max_per_db"] = max(Counter(e["db_id"] for e in v).values())
        assert len(ids[k]) == len(v), f"duplicate ids in {k}"
    leaks = [k for k, v in report.items() if "overlap" in k and v]
    assert not leaks, f"leakage between splits: {leaks}"
    return report


def extra_train(spider: Path, out: Path, name: str, seed: int) -> dict:
    """A further N_TRAIN examples from the same train databases as train.json (no val databases),
    disjoint by id from train.json. Existing split files are not changed."""
    old = {k: json.loads((out / f"{k}.json").read_text(encoding="utf-8")) for k in ("train", "val", "test")}
    train_dbs = {e["db_id"] for e in old["train"]}
    used = {e["id"] for e in old["train"]}
    pool, bad = gold_ok([e for e in load(spider, "train_spider.json")
                         if e["db_id"] in train_dbs and e["id"] not in used], spider / "database")
    assert len(pool) >= N_TRAIN, f"only {len(pool)} unused train examples"
    new = random.Random(seed).sample(pool, N_TRAIN)
    report = check_disjoint({"train": new, "val": old["val"], "test": old["test"]})
    report.update(seed=seed, pool_size=len(pool), dropped_gold=len(bad),
                  id_overlap_with_train=len({e["id"] for e in new} & used),
                  new_dbs_vs_train=sorted({e["db_id"] for e in new} - train_dbs))
    assert report["id_overlap_with_train"] == 0 and not report["new_dbs_vs_train"]
    (out / f"{name}.json").write_text(json.dumps(new, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / f"{name}_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spider", default="data/spider_data")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra-train", default="", help="name of an additional train split to build")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.extra_train:
        print(json.dumps(extra_train(Path(args.spider), out, args.extra_train, args.seed), indent=1))
        return

    splits, stats = build(Path(args.spider), args.seed)
    report = check_disjoint(splits)
    for name, ex in splits.items():
        (out / f"{name}.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "split_report.json").write_text(json.dumps({**stats, **report}, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in {**stats, **report}.items() if k != "dropped_examples"}, indent=1))


if __name__ == "__main__":
    main()
