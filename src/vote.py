"""Execution-based voting (self-consistency over execution results) and pass@k.

For each question: sample k completions, execute every extracted query, group executable ones by
their result and return the query whose result occurs most often. Rules:
- non-executable queries (no SQL block, error, timeout, too many rows) do not vote;
- ties between results -> the result whose first query was generated earliest;
- the representative of the winning result is its earliest query;
- if no query is executable -> the first completion.
pass@k = at least one of the k completions is correct (upper bound for any selection rule).

Grouping uses the order-insensitive multiset comparison of the reward (same float rounding):
at inference time we do not know whether the gold query has ORDER BY, so using that flag would
leak information from the gold query. The selected query is then scored exactly like greedy output.
"""
from __future__ import annotations

from collections import Counter

from src.sql_utils import _norm_rows, db_path, evaluate_completion, execute_sql, extract_sql

K = 8
TEMPERATURE = 0.7


def result_key(rows) -> tuple:
    """Hashable multiset of normalized rows."""
    return tuple(sorted(Counter(_norm_rows(rows)).items(), key=repr))


def vote(texts: list[str], path: str) -> tuple[int, dict]:
    """Index of the selected completion and voting diagnostics."""
    first_seen: dict[tuple, int] = {}
    counts: Counter = Counter()
    n_exec = 0
    for i, text in enumerate(texts):
        sql = extract_sql(text)
        if sql is None:
            continue
        rows, err = execute_sql(path, sql)
        if err is not None:
            continue
        n_exec += 1
        key = result_key(rows)
        counts[key] += 1
        first_seen.setdefault(key, i)
    if not counts:
        return 0, {"n_executable": 0, "n_distinct": 0, "top_votes": 0}
    # Highest count first; ties -> earliest first occurrence.
    best = min(counts, key=lambda k: (-counts[k], first_seen[k]))
    return first_seen[best], {"n_executable": n_exec, "n_distinct": len(counts), "top_votes": counts[best]}


def score_votes(examples: list[dict], samples: list[list[str]]) -> list[dict]:
    records = []
    for e, texts in zip(examples, samples):
        path = str(db_path(e["db_id"]))
        idx, diag = vote(texts, path)
        per = [evaluate_completion(t, e["query"], path) for t in texts]
        chosen = per[idx]
        records.append({
            "id": e["id"], "db_id": e["db_id"], "question": e["question"], "gold": e["query"],
            "chosen_index": idx, "completion": texts[idx], "sql": chosen["sql"],
            "correct": chosen["correct"], "executable": chosen["executable"],
            "empty_match": chosen["empty_match"], "has_block": chosen["has_block"],
            "error": chosen["error"],
            "pass_at_k": any(p["correct"] for p in per),
            "sample_correct": [p["correct"] for p in per],
            "samples": texts, **diag,
        })
    return records


def summarize_votes(records: list[dict]) -> dict:
    n = len(records)
    k = len(records[0]["sample_correct"]) if records else K
    return {
        "n": n, "k": k,
        "vote_accuracy": sum(r["correct"] for r in records) / n,
        "pass_at_k": sum(r["pass_at_k"] for r in records) / n,
        "mean_sample_accuracy": sum(sum(r["sample_correct"]) for r in records) / (n * k),
        "vote_executable": sum(r["executable"] for r in records) / n,
        "vote_empty_match": sum(r["empty_match"] for r in records),
        "none_executable": sum(r["n_executable"] == 0 for r in records),
        "mean_distinct_results": sum(r["n_distinct"] for r in records) / n,
    }
