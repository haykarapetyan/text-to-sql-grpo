"""Is the GRPO gain different for two model sizes? Paired cluster bootstrap over databases of
(acc_trained_A - acc_base_A) - (acc_trained_B - acc_base_B) on the same test examples.

Usage: python -m src.compare_gains results/test_base.jsonl results/test_binary_checkpoint-300.jsonl \
                                   results/test_base-3b.jsonl results/test_binary_3b_checkpoint-500.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.bootstrap import load


def db_sums(recs: dict, ids: list[str], dbs: list[str]) -> np.ndarray:
    s = {d: 0.0 for d in dbs}
    for i in ids:
        s[recs[i]["db_id"]] += recs[i]["correct"]
    return np.array([s[d] for d in dbs])


def compare(base_a, tr_a, base_b, tr_b, n_boot: int = 10_000, seed: int = 0) -> dict:
    ids = sorted(base_a)
    assert all(set(ids) == set(r) for r in (tr_a, base_b, tr_b)), "files must cover the same examples"
    dbs = sorted({base_a[i]["db_id"] for i in ids})
    cnt = np.array([sum(base_a[i]["db_id"] == d for i in ids) for d in dbs])
    S = [db_sums(r, ids, dbs) for r in (base_a, tr_a, base_b, tr_b)]
    idx = np.random.default_rng(seed).integers(0, len(dbs), size=(n_boot, len(dbs)))
    n = cnt[idx].sum(1)
    acc = [s[idx].sum(1) / n for s in S]
    gain_a, gain_b = acc[1] - acc[0], acc[3] - acc[2]
    point = [s.sum() / cnt.sum() for s in S]
    pa, pb = point[1] - point[0], point[3] - point[2]
    q = lambda x: np.percentile(x, [2.5, 97.5]).tolist()
    return {"gain_a": pa, "gain_a_ci95": q(gain_a), "gain_b": pb, "gain_b_ci95": q(gain_b),
            "gain_diff": pa - pb, "gain_diff_ci95": q(gain_a - gain_b),
            "p_gain_a_not_larger": float((gain_a - gain_b <= 0).mean()), "n_boot": n_boot, "seed": seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_a"); ap.add_argument("trained_a"); ap.add_argument("base_b"); ap.add_argument("trained_b")
    ap.add_argument("--out", default="results/compare_gains.json")
    a = ap.parse_args()
    r = compare(load(a.base_a), load(a.trained_a), load(a.base_b), load(a.trained_b))
    r.update(files=[Path(p).stem for p in (a.base_a, a.trained_a, a.base_b, a.trained_b)])
    Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
    f = lambda v, c: f"{v:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]"
    print(f"gain A {f(r['gain_a'], r['gain_a_ci95'])} | gain B {f(r['gain_b'], r['gain_b_ci95'])} | "
          f"A - B {f(r['gain_diff'], r['gain_diff_ci95'])}  p(A not larger)={r['p_gain_a_not_larger']:.4f}")


if __name__ == "__main__":
    main()
