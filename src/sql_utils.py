"""Schema extraction, prompt, SQL extraction/execution, result comparison and GRPO rewards."""
from __future__ import annotations

import os
import re
import sqlite3
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

# Root with <db_id>/<db_id>.sqlite; overridable so the same code runs locally and on Modal.
DB_ROOT = Path(os.environ.get(
    "SPIDER_DB_ROOT", Path(__file__).resolve().parents[1] / "data" / "spider_data" / "database"))

TIMEOUT_S = 5.0  # wall clock; 2 s made borderline queries machine-dependent
MAX_ROWS = 10_000
FLOAT_DIGITS = 6

SYSTEM_PROMPT = (
    "You are an expert SQL assistant. Given a SQLite database schema and a question, "
    "write a SQLite query that answers the question. Think briefly, then give the final "
    "query in a ```sql code block."
)

SQL_BLOCK_RE = re.compile(r"```sql\s*(.*?)```", re.DOTALL | re.IGNORECASE)
ORDER_BY_RE = re.compile(r"\border\s+by\b", re.IGNORECASE)


# ---------------------------------------------------------------- schema / prompt

def db_path(db_id: str, root: Path | str | None = None) -> Path:
    root = Path(root) if root is not None else DB_ROOT
    return root / db_id / f"{db_id}.sqlite"


@lru_cache(maxsize=None)
def get_schema(path: str) -> str:
    """CREATE TABLE statements as stored in sqlite_master."""
    conn = _connect(path)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
    finally:
        conn.close()
    return "\n\n".join(r[0].strip() + ";" for r in rows)


def build_messages(schema: str, question: str) -> list[dict]:
    """Chat prompt shared by train, val, test and the demo."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}"},
    ]


# ---------------------------------------------------------------- extraction

def completion_text(completion) -> str:
    """TRL passes either a string or a list of chat messages."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        return completion[-1].get("content", "") or ""
    return ""


def extract_sql(text: str) -> str | None:
    """Last ```sql block; None means a format error."""
    blocks = SQL_BLOCK_RE.findall(text or "")
    if not blocks:
        return None
    sql = blocks[-1].strip()
    return sql or None


# ---------------------------------------------------------------- execution

def _connect(path: str) -> sqlite3.Connection:
    # mode=ro: the model can never modify the database.
    conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True, check_same_thread=False)
    # Some Spider databases contain invalid UTF-8.
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return conn


def execute_sql(path: str, sql: str, timeout: float = TIMEOUT_S, max_rows: int = MAX_ROWS):
    """Run a query; returns (rows, error). Exactly one of them is None."""
    conn = _connect(path)
    deadline = time.monotonic() + timeout
    # Called every 1000 VM instructions; non-zero return aborts the query (cartesian JOIN guard).
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            return None, "too_many_rows"
        return rows, None
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            return None, "timeout"
        return None, f"error: {e}"
    except Exception as e:  # sqlite3.Warning (multiple statements), DatabaseError, ...
        return None, f"error: {e}"
    finally:
        conn.close()


def execute_sql_with_columns(path: str, sql: str, timeout: float = TIMEOUT_S, max_rows: int = MAX_ROWS):
    """Like execute_sql, but also returns column names (for display in the demo)."""
    conn = _connect(path)
    deadline = time.monotonic() + timeout
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
    try:
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            return None, None, "too_many_rows"
        return cols, rows, None
    except sqlite3.OperationalError as e:
        return None, None, "timeout" if "interrupted" in str(e) else f"error: {e}"
    except Exception as e:
        return None, None, f"error: {e}"
    finally:
        conn.close()


# ---------------------------------------------------------------- comparison

def _norm_value(v):
    if isinstance(v, float):
        return round(v, FLOAT_DIGITS)
    return v


def _norm_rows(rows):
    return [tuple(_norm_value(v) for v in row) for row in rows]


def results_match(pred_rows, gold_rows, ordered: bool) -> bool:
    """Multiset comparison of rows; list comparison when the gold query has ORDER BY.
    Column order must match."""
    p, g = _norm_rows(pred_rows), _norm_rows(gold_rows)
    if ordered:
        return p == g
    return Counter(p) == Counter(g)


def is_ordered(gold_query: str) -> bool:
    return bool(ORDER_BY_RE.search(gold_query))


@lru_cache(maxsize=20_000)
def gold_result(path: str, gold_query: str):
    rows, err = execute_sql(path, gold_query)
    if err is not None:
        raise RuntimeError(f"gold query failed on {path}: {err}\n{gold_query}")
    return tuple(rows)


def evaluate_completion(text: str, gold_query: str, path: str) -> dict:
    """All per-example metrics used in evaluation and rewards."""
    sql = extract_sql(text)
    out = {"sql": sql, "has_block": sql is not None, "executable": False,
           "correct": False, "empty_match": False, "error": None}
    if sql is None:
        out["error"] = "no_sql_block"
        return out
    rows, err = execute_sql(path, sql)
    if err is not None:
        out["error"] = err
        return out
    out["executable"] = True
    gold = gold_result(path, gold_query)
    out["correct"] = results_match(rows, gold, is_ordered(gold_query))
    # Match on an empty result: a candidate for reward hacking.
    out["empty_match"] = out["correct"] and len(gold) == 0
    return out


# ---------------------------------------------------------------- rewards (trl.GRPOTrainer)

# Cumulative wall time spent in reward functions; read and reset by the training callback.
REWARD_TIME = {"seconds": 0.0, "calls": 0}


def _rewards(completions, gold_query, db_id, score_fn):
    t0 = time.perf_counter()
    scores = []
    for comp, gq, dbi in zip(completions, gold_query, db_id):
        res = evaluate_completion(completion_text(comp), gq, str(db_path(dbi)))
        scores.append(score_fn(res))
    REWARD_TIME["seconds"] += time.perf_counter() - t0
    REWARD_TIME["calls"] += 1
    return scores


def binary_reward(prompts, completions, gold_query, db_id, **kwargs) -> list[float]:
    """1 if the execution result matches the gold result, else 0."""
    return _rewards(completions, gold_query, db_id, lambda r: 1.0 if r["correct"] else 0.0)


def partial_reward(prompts, completions, gold_query, db_id, **kwargs) -> list[float]:
    """1 if matched, 0.2 if the query executed without error, else 0."""
    def score(r):
        if r["correct"]:
            return 1.0
        return 0.2 if r["executable"] else 0.0
    return _rewards(completions, gold_query, db_id, score)


REWARDS = {"binary": binary_reward, "partial": partial_reward}
