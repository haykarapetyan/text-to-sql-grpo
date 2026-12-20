"""Gradio demo: question -> SQL -> execution; 1.5B base, 1.5B after GRPO, 3B after GRPO (4-bit).

Runs locally on a GPU with transformers. One model in memory at a time. 1.5B models run in fp16;
the 3B model is loaded in 4 bits (bitsandbytes NF4, fp16 compute) to fit a 6 GB GPU. Reported
numbers in results/ come from bf16 vLLM on Modal, not from this demo.
    python app/demo.py      # models/base, models/binary-checkpoint-300-merged,
                            # models/binary_3b_ep2-checkpoint-50-merged (each optional except base)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# transformers would otherwise fetch Hub kernels (Liger, needs triton) when loading with device_map.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.evaluate import MAX_NEW_TOKENS, load_split  # noqa: E402
from src.sql_utils import (build_messages, db_path, evaluate_completion,  # noqa: E402
                           execute_sql_with_columns, extract_sql, get_schema)

MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MODEL_REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
BASE_LABEL, GRPO_LABEL, GRPO_3B_LABEL = "1.5B base", "1.5B after GRPO", "3B (4-bit) after GRPO"
MAX_SHOW_ROWS = 50


def nf4_config():
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.float16)


class ModelHolder:
    """Keeps exactly one model on the GPU; swaps on demand.
    specs: label -> (local dir or HF id, load in 4 bits)."""

    def __init__(self, specs: dict[str, tuple[str, bool]]):
        self.specs = specs
        self.name, self.model, self.tok = None, None, None

    @property
    def labels(self) -> list[str]:
        return list(self.specs)

    def get(self, name: str):
        if name == self.name:
            return self.model, self.tok
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model = None
        gc.collect()
        torch.cuda.empty_cache()
        path, four_bit = self.specs[name]
        kw = {"revision": MODEL_REVISION} if path == MODEL_NAME else {}
        self.tok = AutoTokenizer.from_pretrained(path, **kw)
        if four_bit:  # bitsandbytes places the quantized weights on the GPU itself
            model = AutoModelForCausalLM.from_pretrained(path, quantization_config=nf4_config(),
                                                         dtype=torch.float16, device_map="cuda", **kw)
        else:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, **kw)
            model = model.to("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.eval()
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


LOCAL_INTRO = ("## Text-to-SQL: Qwen2.5-Coder, base vs GRPO\n"
               "Databases are from the Spider dev set (never seen in training). "
               "1.5B models run in fp16; the 3B model runs in 4 bits (NF4) to fit the GPU, "
               "so its answers can differ from the bf16 results in the report.")


def build_app(choices: list[str], answer, examples: list[dict], curated: list[dict],
              intro: str = LOCAL_INTRO, choice_label: str = "Model", empty_note: str = "") -> gr.Blocks:
    """answer(choice, db_path, schema, question) -> (model text, extra status line or "").
    empty_note: added to the status when the query returns no rows."""
    by_db: dict[str, list[dict]] = {}
    for e in examples:
        by_db.setdefault(e["db_id"], []).append(e)
    dbs = sorted(by_db)

    def on_db(db):
        qs = [e["question"] for e in by_db.get(db, [])]
        return get_schema(str(db_path(db))), gr.update(choices=qs, value=None)

    def run(db, question, which):
        if not db or not question:
            return "", "", pd.DataFrame(), "Choose a database and enter a question."
        path = str(db_path(db))
        text, note = answer(which, path, get_schema(path), question)
        note = f"{note}\n" if note else ""
        sql = extract_sql(text)
        if sql is None:
            return text, "", pd.DataFrame(), note + "No ```sql block in the answer (format error)."
        cols, rows, err = execute_sql_with_columns(path, sql)
        if err:
            return text, sql, pd.DataFrame(), note + f"Execution failed: {err}"
        df = pd.DataFrame(rows[:MAX_SHOW_ROWS], columns=cols)
        status = note + f"{len(rows)} rows" + (f" (showing {MAX_SHOW_ROWS})" if len(rows) > MAX_SHOW_ROWS else "")
        if not rows and empty_note:
            status += f" | {empty_note}"
        gold = next((e["query"] for e in by_db[db] if e["question"] == question), None)
        if gold is not None:
            ok = evaluate_completion(text, gold, path)["correct"]
            status += f" | matches gold result: {'YES' if ok else 'NO'}\nGold: {gold}"
        return text, sql, df, status

    with gr.Blocks(title="Text-to-SQL with GRPO") as demo:
        gr.Markdown(intro)
        with gr.Row():
            db = gr.Dropdown(dbs, label="Database")
            which = gr.Radio(choices, value=choices[-1] if choice_label == "Model" else choices[0],
                             label=choice_label)
        schema = gr.Code(label="Schema", language="sql", lines=10)
        sample = gr.Dropdown([], label="Question from the test set (optional)")
        question = gr.Textbox(label="Question (English)")
        btn = gr.Button("Generate SQL", variant="primary")
        raw = gr.Textbox(label="Model answer", lines=6)
        sql = gr.Code(label="Extracted SQL", language="sql")
        status = gr.Textbox(label="Status")
        table = gr.Dataframe(label="Result")
        groups: dict[str, list] = {}
        for c in curated:
            groups.setdefault(c.get("group", "GRPO 1.5B correct, base 1.5B wrong"), []).append([c["db_id"], c["question"]])
        for label, rows in groups.items():
            gr.Examples(rows, inputs=[db, question], label=f"Checked examples: {label}")

        db.change(on_db, db, [schema, sample])
        # Resetting the dropdown on database change must not erase a question set by an example.
        sample.change(lambda q: q if q else gr.update(), sample, question)
        btn.click(run, [db, question, which], [raw, sql, table, status], api_name="generate")
    return demo


def main():
    ap = argparse.ArgumentParser()
    local_base = ROOT / "models/base"
    ap.add_argument("--base", default=str(local_base) if local_base.exists() else MODEL_NAME,
                    help="local dir or HF id of the 1.5B base model")
    ap.add_argument("--grpo-model", default=str(ROOT / "models/binary-checkpoint-300-merged"),
                    help="dir of the merged 1.5B GRPO model (skipped if missing)")
    ap.add_argument("--grpo-3b", default=str(ROOT / "models/binary_3b_ep2-checkpoint-50-merged"),
                    help="dir of the merged 3B GRPO model, loaded in 4 bits (skipped if missing)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    examples = load_split(ROOT / "data/splits", "test")
    cur_f = ROOT / "app/examples.json"
    curated = json.loads(cur_f.read_text(encoding="utf-8")) if cur_f.exists() else []
    holder = ModelHolder(model_specs(args.base, args.grpo_model, args.grpo_3b))
    for label, (path, four_bit) in holder.specs.items():
        print(f"{label}: {path}{' (4-bit NF4)' if four_bit else ''}", flush=True)
    answer = lambda which, path, schema, q: (generate(holder, which, schema, q), "")
    build_app(holder.labels, answer, examples, curated).launch(server_port=args.port)


def model_specs(base: str, grpo: str, grpo_3b: str) -> dict[str, tuple[str, bool]]:
    specs = {BASE_LABEL: (base, False)}
    if grpo and Path(grpo).exists():
        specs[GRPO_LABEL] = (grpo, False)
    if grpo_3b and Path(grpo_3b).exists():
        specs[GRPO_3B_LABEL] = (grpo_3b, True)
    return specs


if __name__ == "__main__":
    main()
