"""Shortcut check: execution accuracy of trivial, question-independent queries.

This is a lower bound: how many "correct" answers can be obtained by chance.
Usage: python -m src.shortcuts [--splits val,test]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from src.evaluate import load_split
from src.sql_utils import db_path, evaluate_completion


def first_table(path: str) -> str:
    conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    try:
        return conn.execute("SELECT name FROM sqlite_master WHERE type='table' "
                            "AND name NOT LIKE 'sqlite_%' ORDER BY rowid LIMIT 1").fetchone()[0]
    finally:
        conn.close()


SHORTCUTS = {
    "count_first_table": lambda t: f'SELECT count(*) FROM "{t}"',
    "empty_result": lambda t: "SELECT 1 WHERE 0",
    "select_all_first_table": lambda t: f'SELECT * FROM "{t}"',
}


def run(split: str, splits_dir: str = "data/splits") -> dict:
    examples = load_split(splits_dir, split)
    hits = {name: [] for name in SHORTCUTS}
    for e in examples:
        path = str(db_path(e["db_id"]))
        t = first_table(path)
        for name, make in SHORTCUTS.items():
            res = evaluate_completion(f"```sql\n{make(t)}\n```", e["query"], path)
            hits[name].append(res["correct"])
    n = len(examples)
    out = {"split": split, "n": n}
    out.update({name: sum(h) / n for name, h in hits.items()})
    out["any_shortcut"] = sum(any(col) for col in zip(*hits.values())) / n
    out["gold_empty_result"] = out["empty_result"]  # empty query matches iff gold result is empty
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="val,test")
    args = ap.parse_args()
    results = [run(s) for s in args.splits.split(",")]
    Path("results").mkdir(exist_ok=True)
    Path("results/shortcuts.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
