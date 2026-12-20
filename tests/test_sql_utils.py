import sqlite3

import pytest

from src import sql_utils as su


@pytest.fixture()
def toy_root(tmp_path, monkeypatch):
    """Toy database at <root>/toy/toy.sqlite."""
    d = tmp_path / "toy"
    d.mkdir()
    conn = sqlite3.connect(d / "toy.sqlite")
    conn.executescript(
        """
        CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, country TEXT);
        INSERT INTO singer VALUES (1,'Ann',30,'France'),(2,'Bob',25,'USA'),
                                  (3,'Cid',40,'USA'),(4,'Dan',25,'Spain');
        CREATE TABLE concert (id INTEGER PRIMARY KEY, singer_id INTEGER, year INTEGER);
        INSERT INTO concert VALUES (1,1,2014),(2,2,2015),(3,2,2014);
        """
    )
    # Big table for the timeout test: cross joins of it are slow.
    conn.execute("CREATE TABLE big (x INTEGER)")
    conn.executemany("INSERT INTO big VALUES (?)", [(i,) for i in range(3000)])
    conn.commit()
    conn.close()
    monkeypatch.setattr(su, "DB_ROOT", tmp_path)
    su.gold_result.cache_clear()
    return tmp_path


def wrap(sql: str) -> str:
    return f"Some reasoning.\n```sql\n{sql}\n```"


def path(root):
    return str(su.db_path("toy", root))


# ---------------------------------------------------------------- extraction

def test_extract_last_block():
    text = "```sql\nSELECT 1\n```\nbetter:\n```SQL\nSELECT 2;\n```"
    assert su.extract_sql(text) == "SELECT 2;"


def test_extract_no_block():
    assert su.extract_sql("SELECT 1") is None
    assert su.extract_sql("```python\nprint(1)\n```") is None
    assert su.extract_sql("```sql\nSELECT 1") is None  # unclosed (truncated) block
    assert su.extract_sql("```sql\n   \n```") is None


def test_completion_text_formats():
    assert su.completion_text("abc") == "abc"
    assert su.completion_text([{"role": "assistant", "content": "abc"}]) == "abc"


# ---------------------------------------------------------------- schema / prompt

def test_schema_and_prompt(toy_root):
    schema = su.get_schema(path(toy_root))
    assert "CREATE TABLE singer" in schema and "CREATE TABLE concert" in schema
    msgs = su.build_messages(schema, "How many singers?")
    assert msgs[0]["role"] == "system" and "```sql" in msgs[0]["content"]
    assert msgs[1]["content"].startswith("Schema:\n") and msgs[1]["content"].endswith("Question: How many singers?")


# ---------------------------------------------------------------- execution

def test_execute_ok(toy_root):
    rows, err = su.execute_sql(path(toy_root), "SELECT count(*) FROM singer")
    assert err is None and rows == [(4,)]


def test_execute_syntax_error(toy_root):
    rows, err = su.execute_sql(path(toy_root), "SELEC * FROM singer")
    assert rows is None and err.startswith("error")


def test_read_only(toy_root):
    rows, err = su.execute_sql(path(toy_root), "DELETE FROM singer")
    assert rows is None and "readonly" in err.replace(" ", "").lower()
    rows, _ = su.execute_sql(path(toy_root), "SELECT count(*) FROM singer")
    assert rows == [(4,)]


def test_multiple_statements_rejected(toy_root):
    rows, err = su.execute_sql(path(toy_root), "SELECT 1; SELECT 2")
    assert rows is None and err is not None


def test_timeout(toy_root):
    rows, err = su.execute_sql(path(toy_root), "SELECT count(*) FROM big a, big b, big c", timeout=0.3)
    assert rows is None and err == "timeout"


def test_too_many_rows(toy_root):
    rows, err = su.execute_sql(path(toy_root), "SELECT * FROM big a, big b", max_rows=100)
    assert rows is None and err == "too_many_rows"


# ---------------------------------------------------------------- comparison

def test_multiset_vs_order():
    a, b = [(1,), (2,)], [(2,), (1,)]
    assert su.results_match(a, b, ordered=False)
    assert not su.results_match(a, b, ordered=True)
    assert not su.results_match([(1,), (1,)], [(1,)], ordered=False)  # multiset, not set
    assert su.results_match([(0.1 + 0.2,)], [(0.3,)], ordered=False)
    assert not su.results_match([(1, 2)], [(2, 1)], ordered=False)  # column order matters


def test_is_ordered():
    assert su.is_ordered("SELECT name FROM singer ORDER  BY age")
    assert not su.is_ordered("SELECT name FROM singer")


# ---------------------------------------------------------------- rewards

GOLD = "SELECT name FROM singer WHERE country = 'USA'"


def call(fn, completions, gold=GOLD):
    n = len(completions)
    return fn(prompts=[None] * n, completions=completions, gold_query=[gold] * n, db_id=["toy"] * n)


def test_binary_reward(toy_root):
    comps = [
        wrap("SELECT name FROM singer WHERE country='USA'"),            # correct
        wrap("SELECT name FROM singer WHERE country='USA' ORDER BY id DESC"),  # correct, order ignored
        wrap("SELECT name FROM singer"),                                 # executes, wrong
        wrap("SELECT nme FROM singer"),                                  # error
        "SELECT name FROM singer WHERE country='USA'",                   # no block
    ]
    assert call(su.binary_reward, comps) == [1.0, 1.0, 0.0, 0.0, 0.0]


def test_partial_reward(toy_root):
    comps = [
        [{"role": "assistant", "content": wrap("SELECT name FROM singer WHERE country='USA'")}],
        [{"role": "assistant", "content": wrap("SELECT name FROM singer")}],
        [{"role": "assistant", "content": wrap("SELECT nme FROM singer")}],
        [{"role": "assistant", "content": "no sql here"}],
    ]
    assert call(su.partial_reward, comps) == [1.0, 0.2, 0.0, 0.0]


def test_order_by_in_gold_requires_order(toy_root):
    gold = "SELECT name FROM singer ORDER BY age, name"
    good = wrap("SELECT name FROM singer ORDER BY age ASC, name")
    bad = wrap("SELECT name FROM singer ORDER BY age DESC")
    assert call(su.binary_reward, [good, bad], gold=gold) == [1.0, 0.0]


def test_empty_match_flag(toy_root):
    gold = "SELECT name FROM singer WHERE age > 100"
    res = su.evaluate_completion(wrap("SELECT name FROM singer WHERE 1=0"), gold, path(toy_root))
    assert res["correct"] and res["empty_match"]
    res = su.evaluate_completion(wrap(GOLD), GOLD, path(toy_root))
    assert res["correct"] and not res["empty_match"]


def test_execute_with_columns(toy_root):
    cols, rows, err = su.execute_sql_with_columns(path(toy_root), "SELECT name, age AS a FROM singer WHERE id = 1")
    assert err is None and cols == ["name", "a"] and rows == [("Ann", 30)]
    cols, rows, err = su.execute_sql_with_columns(path(toy_root), "SELECT nope FROM singer")
    assert cols is None and rows is None and err.startswith("error")
