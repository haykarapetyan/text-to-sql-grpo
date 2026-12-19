import numpy as np

from src.bootstrap import paired_bootstrap


def make(correct_by_db):
    recs = {}
    for db, vals in correct_by_db.items():
        for j, c in enumerate(vals):
            recs[f"{db}:{j}"] = {"id": f"{db}:{j}", "db_id": db, "correct": bool(c)}
    return recs


def test_identical_models_zero_diff():
    rng = np.random.default_rng(1)
    data = {f"db{i}": rng.integers(0, 2, 20).tolist() for i in range(15)}
    r = paired_bootstrap(make(data), make(data), n_boot=2000)
    assert r["diff"] == 0 and r["diff_ci95"] == [0.0, 0.0]


def test_clearly_better_model():
    rng = np.random.default_rng(2)
    base = {f"db{i}": (rng.random(20) < 0.4).tolist() for i in range(15)}
    better = {db: [True if not c and rng.random() < 0.5 else c for c in v] for db, v in base.items()}
    r = paired_bootstrap(make(base), make(better), n_boot=2000)
    assert r["diff"] > 0 and r["diff_ci95"][0] > 0 and r["p_not_better"] < 0.01
    assert r["acc_base_ci95"][0] <= r["acc_base"] <= r["acc_base_ci95"][1]
