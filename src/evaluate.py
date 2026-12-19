"""Greedy evaluation with vLLM: execution accuracy and auxiliary metrics.

The generation part needs vLLM (runs on Modal); scoring is pure Python and
can be re-run locally on saved predictions:
    python -m src.evaluate --rescore results/<name>.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.sql_utils import build_messages, db_path, evaluate_completion, get_schema

MAX_NEW_TOKENS = 512  # same as max_completion_length in training


def load_split(splits_dir: Path | str, name: str) -> list[dict]:
    return json.loads((Path(splits_dir) / f"{name}.json").read_text(encoding="utf-8"))


def messages_for(example: dict) -> list[dict]:
    schema = get_schema(str(db_path(example["db_id"])))
    return build_messages(schema, example["question"])


def generate(llm, examples: list[dict], lora_request=None) -> tuple[list[str], list[int]]:
    """Greedy decoding through the model's chat template; returns texts and token counts."""
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    convs = [messages_for(e) for e in examples]
    outs = llm.chat(convs, params, lora_request=lora_request, use_tqdm=True)
    return [o.outputs[0].text for o in outs], [len(o.outputs[0].token_ids) for o in outs]


def score(examples: list[dict], completions: list[str], n_tokens: list[int] | None = None) -> list[dict]:
    records = []
    for i, (e, text) in enumerate(zip(examples, completions)):
        res = evaluate_completion(text, e["query"], str(db_path(e["db_id"])))
        records.append({"id": e["id"], "db_id": e["db_id"], "question": e["question"],
                        "gold": e["query"], "completion": text,
                        "n_tokens": n_tokens[i] if n_tokens else None, **res})
    return records


def summarize(records: list[dict]) -> dict:
    n = len(records)
    toks = [r["n_tokens"] for r in records if r.get("n_tokens") is not None]
    return {
        "n": n,
        "execution_accuracy": sum(r["correct"] for r in records) / n,
        "has_sql_block": sum(r["has_block"] for r in records) / n,
        "executable": sum(r["executable"] for r in records) / n,
        "empty_match": sum(r["empty_match"] for r in records),
        "timeouts": sum(r["error"] == "timeout" for r in records),
        "mean_chars": sum(len(r["completion"]) for r in records) / n,
        "mean_tokens": sum(toks) / len(toks) if toks else None,
        "truncated_at_max": sum(t >= MAX_NEW_TOKENS for t in toks),
    }


def save(records: list[dict], summary: dict, out_prefix: Path) -> None:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out_prefix}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(f"{out_prefix}.summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", required=True, help="predictions .jsonl to re-score locally")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.rescore, encoding="utf-8")]
    examples = [{"id": r["id"], "db_id": r["db_id"], "question": r["question"], "query": r["gold"]} for r in rows]
    recs = score(examples, [r["completion"] for r in rows], [r.get("n_tokens") for r in rows])
    print(json.dumps(summarize(recs), indent=1))


if __name__ == "__main__":
    main()
