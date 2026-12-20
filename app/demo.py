"""Gradio demo: question -> SQL -> execution, base model vs GRPO model.

Runs locally on a GPU with transformers (fp16). One model in memory at a time.
    python app/demo.py                       # models/base + models/binary-checkpoint-300-merged
    python app/demo.py --grpo-model <dir>    # another merged model
    python app/demo.py --adapter <dir>       # or base + LoRA adapter merged in memory
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.evaluate import MAX_NEW_TOKENS, load_split  # noqa: E402
from src.sql_utils import (build_messages, db_path, evaluate_completion,  # noqa: E402
                           execute_sql_with_columns, extract_sql, get_schema)

MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MODEL_REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
BASE_LABEL, GRPO_LABEL = "base model", "after GRPO"
MAX_SHOW_ROWS = 50


class ModelHolder:
    """Keeps exactly one model on the GPU; swaps on demand."""

    def __init__(self, base: str, grpo_model: str | None = None, adapter: str | None = None):
        self.base, self.grpo_model, self.adapter = base, grpo_model, adapter
        self.name, self.model, self.tok = None, None, None

    @property
    def has_grpo(self) -> bool:
        return bool(self.grpo_model or self.adapter)

    def get(self, name: str):
        if name == self.name:
            return self.model, self.tok
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model = None
        gc.collect()
        torch.cuda.empty_cache()
        path = self.grpo_model if (name == GRPO_LABEL and self.grpo_model) else self.base
        kw = {"revision": MODEL_REVISION} if path == MODEL_NAME else {}
        self.tok = AutoTokenizer.from_pretrained(path, **kw)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, **kw)
        if name == GRPO_LABEL and not self.grpo_model:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, self.adapter).merge_and_unload()
        self.model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.name = name
        return self.model, self.tok


def generate(holder: ModelHolder, which: str, schema: str, question: str) -> str:
    model, tok = holder.get(which)
    enc = tok.apply_chat_template(build_messages(schema, question), add_generation_prompt=True,
                                  tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def build_app(holder: ModelHolder, examples: list[dict], curated: list[dict]) -> gr.Blocks:
    by_db: dict[str, list[dict]] = {}
    for e in examples:
        by_db.setdefault(e["db_id"], []).append(e)
    dbs = sorted(by_db)
    choices = [BASE_LABEL] + ([GRPO_LABEL] if holder.has_grpo else [])

    def on_db(db):
        qs = [e["question"] for e in by_db.get(db, [])]
        return get_schema(str(db_path(db))), gr.update(choices=qs, value=None)

    def run(db, question, which):
        if not db or not question:
            return "", "", pd.DataFrame(), "Choose a database and enter a question."
        path = str(db_path(db))
        text = generate(holder, which, get_schema(path), question)
        sql = extract_sql(text)
        if sql is None:
            return text, "", pd.DataFrame(), "No ```sql block in the answer (format error)."
        cols, rows, err = execute_sql_with_columns(path, sql)
        if err:
            return text, sql, pd.DataFrame(), f"Execution failed: {err}"
        df = pd.DataFrame(rows[:MAX_SHOW_ROWS], columns=cols)
        status = f"{len(rows)} rows" + (f" (showing {MAX_SHOW_ROWS})" if len(rows) > MAX_SHOW_ROWS else "")
        gold = next((e["query"] for e in by_db[db] if e["question"] == question), None)
        if gold is not None:
            ok = evaluate_completion(text, gold, path)["correct"]
            status += f" | matches gold result: {'YES' if ok else 'NO'}\nGold: {gold}"
        return text, sql, df, status

    with gr.Blocks(title="Text-to-SQL with GRPO") as demo:
        gr.Markdown("## Text-to-SQL: Qwen2.5-Coder-1.5B, base vs GRPO\n"
                    "Databases are from the Spider dev set (never seen in training).")
        with gr.Row():
            db = gr.Dropdown(dbs, label="Database")
            which = gr.Radio(choices, value=choices[-1], label="Model")
        schema = gr.Code(label="Schema", language="sql", lines=10)
        sample = gr.Dropdown([], label="Question from the test set (optional)")
        question = gr.Textbox(label="Question (English)")
        btn = gr.Button("Generate SQL", variant="primary")
        raw = gr.Textbox(label="Model answer", lines=6)
        sql = gr.Code(label="Extracted SQL", language="sql")
        status = gr.Textbox(label="Status")
        table = gr.Dataframe(label="Result")
        if curated:
            gr.Examples([[c["db_id"], c["question"]] for c in curated], inputs=[db, question],
                        label="Checked examples: GRPO model correct, base model wrong")

        db.change(on_db, db, [schema, sample])
        # Resetting the dropdown on database change must not erase a question set by an example.
        sample.change(lambda q: q if q else gr.update(), sample, question)
        btn.click(run, [db, question, which], [raw, sql, table, status], api_name="generate")
    return demo


def main():
    ap = argparse.ArgumentParser()
    local_base = ROOT / "models/base"
    local_grpo = ROOT / "models/binary-checkpoint-300-merged"
    ap.add_argument("--base", default=str(local_base) if local_base.exists() else MODEL_NAME,
                    help="local dir or HF id of the base model")
    ap.add_argument("--grpo-model", default=str(local_grpo) if local_grpo.exists() else None,
                    help="dir of the merged GRPO model")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (alternative to --grpo-model)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    examples = load_split(ROOT / "data/splits", "test")
    cur_f = ROOT / "app/examples.json"
    curated = json.loads(cur_f.read_text(encoding="utf-8")) if cur_f.exists() else []
    holder = ModelHolder(args.base, args.grpo_model, args.adapter)
    print(f"base: {args.base}\nGRPO: {args.grpo_model or args.adapter}", flush=True)
    build_app(holder, examples, curated).launch(server_port=args.port)


if __name__ == "__main__":
    main()
