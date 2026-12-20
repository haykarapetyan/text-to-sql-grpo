"""Paired cluster bootstrap over databases (db_id) for execution accuracy.

Examples within one database are correlated, so we resample whole databases
with replacement and recompute both models' accuracy on the same resample.

Usage:
    python -m src.bootstrap results/test_base.jsonl results/test_binary_checkpoint-300.jsonl [...]
The first file is the reference (baseline); each other file is compared with it.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path: str, metric: str = "correct") -> dict[str, dict]:
    """Records by id; `correct` is replaced by the chosen boolean field (e.g. pass_at_k)."""
    recs = {}
    for r in map(json.loads, open(path, encoding="utf-8")):
        recs[r["id"]] = {"id": r["id"], "db_id": r["db_id"], "correct": bool(r[metric])}
    return recs


def per_db(records: dict[str, dict], ids: list[str]) -> dict[str, np.ndarray]:
    groups = defaultdict(list)
    for i in ids:
        groups[records[i]["db_id"]].append(float(records[i]["correct"]))
    return {db: np.array(v) for db, v in groups.items()}


def paired_bootstrap(base: dict, other: dict, n_boot: int = 10_000, seed: int = 0) -> dict:
    ids = sorted(base)
    assert set(ids) == set(other), "predictions must cover the same examples"
    b, o = per_db(base, ids), per_db(other, ids)
    dbs = sorted(b)
    # Per-database sums and counts make every resample O(#databases).
    b_sum = np.array([b[d].sum() for d in dbs])
    o_sum = np.array([o[d].sum() for d in dbs])
    cnt = np.array([len(b[d]) for d in dbs])

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(dbs), size=(n_boot, len(dbs)))
    n = cnt[idx].sum(1)
    acc_b = b_sum[idx].sum(1) / n
    acc_o = o_sum[idx].sum(1) / n
    diff = acc_o - acc_b

    point_b, point_o = b_sum.sum() / cnt.sum(), o_sum.sum() / cnt.sum()
    return {
        "n_examples": int(cnt.sum()), "n_dbs": len(dbs),
        "acc_base": point_b, "acc_base_ci95": np.percentile(acc_b, [2.5, 97.5]).tolist(),
        "acc_other": point_o, "acc_other_ci95": np.percentile(acc_o, [2.5, 97.5]).tolist(),
        "diff": point_o - point_b, "diff_ci95": np.percentile(diff, [2.5, 97.5]).tolist(),
        # One-sided share of resamples where the model is not better than the baseline.
        "p_not_better": float((diff <= 0).mean()),
        "n_boot": n_boot, "seed": seed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("others", nargs="+")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--metric", default="correct", help="boolean field of the 'others' files")
    ap.add_argument("--base-metric", default="correct", help="boolean field of the base file")
    ap.add_argument("--out", default="results/bootstrap.json")
    args = ap.parse_args()
    base = load(args.base, args.base_metric)
    res = {Path(p).stem: paired_bootstrap(base, load(p, args.metric), args.n_boot) for p in args.others}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"base": Path(args.base).stem, **res}, indent=1), encoding="utf-8")
    for name, r in res.items():
        lo, hi = r["diff_ci95"]
        print(f"{name}: {r['acc_base']:.3f} -> {r['acc_other']:.3f}  "
              f"diff {r['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]  p(not better)={r['p_not_better']:.4f}")


if __name__ == "__main__":
    main()
