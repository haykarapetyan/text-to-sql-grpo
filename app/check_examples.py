"""Check demo candidates locally with the demo's own generation code (transformers, greedy).

Runs every requested model on the given test ids (one model in memory at a time, as in the demo),
records correctness, seconds per answer and peak GPU memory, and writes a JSON report.
    python app/check_examples.py --ids dev:602,dev:714 --models "1.5B base,3B (4-bit) after GRPO"
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import torch  # noqa: E402
from demo import ModelHolder, generate, model_specs  # noqa: E402

from src.evaluate import load_split  # noqa: E402
from src.sql_utils import db_path, evaluate_completion, get_schema  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--models", default="", help="comma-separated demo labels; default: all available")
    ap.add_argument("--out", default=str(ROOT / "app/check_report.json"))
    args = ap.parse_args()
    test = {e["id"]: e for e in load_split(ROOT / "data/splits", "test")}
    exs = [test[i] for i in args.ids.split(",")]
    holder = ModelHolder(model_specs(str(ROOT / "models/base"),
                                     str(ROOT / "models/binary-checkpoint-300-merged"),
                                     str(ROOT / "models/binary_3b_ep2-checkpoint-50-merged")))
    labels = [m.strip() for m in args.models.split(",") if m.strip()] or holder.labels

    report = {"examples": {e["id"]: {"db_id": e["db_id"], "question": e["question"], "gold": e["query"]}
                           for e in exs}, "models": {}}
    for which in labels:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        holder.get(which)
        load_s = time.perf_counter() - t0
        times = []
        for e in exs:
            path = str(db_path(e["db_id"]))
            t0 = time.perf_counter()
            text = generate(holder, which, get_schema(path), e["question"])
            times.append(time.perf_counter() - t0)
            r = evaluate_completion(text, e["query"], path)
            report["examples"][e["id"]][which] = {"correct": r["correct"], "sql": r["sql"],
                                                   "error": r["error"], "seconds": round(times[-1], 2)}
            print(f"{e['id']} {which}: correct={r['correct']} {times[-1]:.1f}s sql={r['sql']!r}", flush=True)
        report["models"][which] = {
            "load_s": round(load_s, 1),
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "seconds_per_answer_mean": round(sum(times) / len(times), 2),
            "seconds_per_answer_max": round(max(times), 2),
            "n_correct": sum(report["examples"][e["id"]][which]["correct"] for e in exs),
        }
        print(which, json.dumps(report["models"][which]), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", args.out)


if __name__ == "__main__":
    main()
