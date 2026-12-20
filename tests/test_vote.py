import sqlite3

import pytest

from src import sql_utils as su
from src import vote as v


@pytest.fixture()
def toy(tmp_path, monkeypatch):
    d = tmp_path / "toy"
    d.mkdir()
    conn = sqlite3.connect(d / "toy.sqlite")
    conn.executescript(
        "CREATE TABLE t (id INTEGER, name TEXT, age INTEGER);"
        "INSERT INTO t VALUES (1,'a',30),(2,'b',25),(3,'c',40);"
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(su, "DB_ROOT", tmp_path)
    su.gold_result.cache_clear()
    return str(su.db_path("toy", tmp_path))


def w(sql):
    return f"```sql\n{sql}\n```"


def test_majority_wins(toy):
    texts = [w("SELECT name FROM t WHERE age > 100"),       # result A (empty)
             w("SELECT name FROM t WHERE age > 26"),        # result B
             w("SELECT name FROM t WHERE age >= 30"),       # result B (same rows)
             w("SELECT name FROM t ORDER BY age DESC LIMIT 2")]  # result B as multiset
    idx, diag = v.vote(texts, toy)
    assert idx == 1 and diag["top_votes"] == 3 and diag["n_distinct"] == 2


def test_tie_goes_to_earliest(toy):
    texts = [w("SELECT bad FROM t"),                        # error: does not vote
             w("SELECT name FROM t WHERE id = 2"),          # result X, first seen at 1
             w("SELECT name FROM t WHERE id = 3"),          # result Y, first seen at 2
             w("SELECT name FROM t WHERE age = 40"),        # Y
             w("SELECT name FROM t WHERE age = 25")]        # X
    idx, _ = v.vote(texts, toy)
    assert idx == 1


def test_non_executable_do_not_vote(toy):
    texts = [w("SELECT nope FROM t"), w("SELECT nope FROM t"), "no block", w("SELECT count(*) FROM t")]
    idx, diag = v.vote(texts, toy)
    assert idx == 3 and diag["n_executable"] == 1


def test_all_non_executable_takes_first(toy):
    idx, diag = v.vote(["no sql", w("SELECT x FROM t")], toy)
    assert idx == 0 and diag["n_executable"] == 0


def test_score_votes_and_pass_at_k(toy, monkeypatch):
    ex = [{"id": "q1", "db_id": "toy", "question": "?", "query": "SELECT name FROM t WHERE id = 1"}]
    samples = [[w("SELECT name FROM t WHERE id = 2"), w("SELECT name FROM t WHERE id = 2"),
                w("SELECT name FROM t WHERE id = 1")]]
    rec = v.score_votes(ex, samples)[0]
    assert rec["chosen_index"] == 0 and not rec["correct"] and rec["pass_at_k"]
    s = v.summarize_votes([rec])
    assert s["vote_accuracy"] == 0 and s["pass_at_k"] == 1 and abs(s["mean_sample_accuracy"] - 1 / 3) < 1e-9
