"""Check demo candidates locally with the demo's own generation code (transformers, greedy, fp16).

Keeps the ones where the GRPO model is right and the base model is wrong, and writes app/examples.json.
    python app/check_examples.py --ids dev:984,dev:602,...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

from demo import BASE_LABEL, GRPO_LABEL, ModelHolder, generate  # noqa: E402

from src.evaluate import load_split  # noqa: E402
from src.sql_utils import db_path, evaluate_completion, get_schema  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--base", default=str(ROOT / "models/base"))
    ap.add_argument("--grpo-model", default=str(ROOT / "models/binary-checkpoint-300-merged"))
    ap.add_argument("--keep", type=int, default=4)
    args = ap.parse_args()
    test = {e["id"]: e for e in load_split(ROOT / "data/splits", "test")}
    exs = [test[i] for i in args.ids.split(",")]
    holder = ModelHolder(args.base, args.grpo_model)

    res = {e["id"]: {} for e in exs}
    for which in (BASE_LABEL, GRPO_LABEL):  # one model at a time, as in the demo
        for e in exs:
            path = str(db_path(e["db_id"]))
            text = generate(holder, which, get_schema(path), e["question"])
            r = evaluate_completion(text, e["query"], path)
            res[e["id"]][which] = r
            print(f"{e['id']} {which:12s} correct={r['correct']} err={r['error']} sql={r['sql']!r}", flush=True)

    keep = [e for e in exs if res[e["id"]][GRPO_LABEL]["correct"] and not res[e["id"]][BASE_LABEL]["correct"]]
    out = [{"id": e["id"], "db_id": e["db_id"], "question": e["question"], "gold": e["query"],
            "base_sql": res[e["id"]][BASE_LABEL]["sql"], "base_error": res[e["id"]][BASE_LABEL]["error"],
            "grpo_sql": res[e["id"]][GRPO_LABEL]["sql"]} for e in keep[:args.keep]]
    (ROOT / "app/examples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"kept {len(out)} of {len(exs)} -> app/examples.json")


if __name__ == "__main__":
    main()
