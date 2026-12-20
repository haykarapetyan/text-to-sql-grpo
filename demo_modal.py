"""Web demo on Modal: Gradio + vLLM on an L4, 3B GRPO binary (2 epochs, global step 550) merged in bf16.

Same prompt, greedy decoding and voting rule as the reported evaluation (src/evaluate.py, src/vote.py).
Password: Modal Secret `text2sql-demo` with key DEMO_PASSWORD (user name: demo).

    modal secret create text2sql-demo DEMO_PASSWORD=<password> [--force]
    modal deploy demo_modal.py          # prints the URL; one container at most, stops after 5 min idle
    modal app stop text2sql-demo        # take the demo down
"""
from __future__ import annotations

import os
import threading
import time

import modal

APP_NAME = "text2sql-demo"
VOL_PATH = "/vol"
# Built by: modal run modal_app.py::merge --run binary_3b_ep2 --checkpoint checkpoint-50 --model 3b
MODEL_DIR = f"{VOL_PATH}/models/binary_3b_ep2-checkpoint-50-merged"
GREEDY, VOTE = "one answer (greedy)", "voting over 8 samples"
# flight_2 has trailing spaces in its city values, so many wrong queries match gold on an empty result.
EXCLUDED_DBS = {"flight_2"}
EMPTY_NOTE = "пустой результат — совпадение может быть случайным"

volume = modal.Volume.from_name("text2sql")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("trl[vllm,peft]==1.20.0", "gradio==6.34.0", "pandas")
    .env({
        "USE_HUB_KERNELS": "0",
        "HF_HOME": f"{VOL_PATH}/hf",
        "HF_HUB_OFFLINE": "1",
        "SPIDER_DB_ROOT": f"{VOL_PATH}/data/database",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir("src", "/root/src")
    .add_local_dir("app", "/root/app")
    .add_local_dir("data/splits", "/root/data/splits")
)
app = modal.App(APP_NAME, image=image)

INTRO = ("## Text-to-SQL with GRPO: Qwen2.5-Coder-3B, execution reward, 2 epochs\n"
         "Spider dev databases (never seen in training). bf16 on vLLM, the same setting as the reported "
         "test numbers: greedy 0.720, voting over 8 samples 0.744. **One answer** = greedy decoding; "
         "**voting** = 8 samples at T = 0.7, every query is executed and the most frequent result wins "
         "(queries that fail do not vote).")


@app.cls(gpu="L4", volumes={VOL_PATH: volume}, secrets=[modal.Secret.from_name("text2sql-demo")],
         max_containers=1, scaledown_window=5 * 60, timeout=60 * 60)
@modal.concurrent(max_inputs=50)  # one container serves all sessions; model calls are serialized
class Demo:
    @modal.enter()
    def load(self):
        from vllm import LLM

        t0 = time.perf_counter()
        self.llm = LLM(model=MODEL_DIR, max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
        self.lock = threading.Lock()
        print(f"model loaded in {time.perf_counter() - t0:.1f} s", flush=True)

    def answer(self, mode: str, path: str, schema: str, question: str) -> tuple[str, str]:
        from vllm import SamplingParams

        from src.evaluate import MAX_NEW_TOKENS
        from src.sql_utils import build_messages
        from src.vote import K, TEMPERATURE, vote

        if mode == GREEDY:
            params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
        else:
            params = SamplingParams(n=K, temperature=TEMPERATURE, max_tokens=MAX_NEW_TOKENS, seed=0)
        t0 = time.perf_counter()
        with self.lock:
            out = self.llm.chat([build_messages(schema, question)], params, use_tqdm=False)[0]
        dt = time.perf_counter() - t0
        texts = [o.text for o in out.outputs]
        if mode == GREEDY:
            return texts[0], f"generated in {dt:.1f} s"
        idx, d = vote(texts, path)
        return texts[idx], (f"generated {K} samples in {dt:.1f} s; {d['n_executable']} executable, "
                            f"{d['n_distinct']} distinct results; selected sample #{idx + 1}, "
                            f"its result got {d['top_votes']} of {K} votes")

    @modal.asgi_app()
    def web(self):
        import hmac
        import json
        import sys
        from pathlib import Path

        import gradio as gr
        from fastapi import FastAPI

        sys.path.insert(0, "/root/app")
        from demo import build_app  # noqa: E402

        from src.evaluate import load_split
        from src.sql_utils import db_path, gold_result

        def shown(e):  # no flight_2 and no question whose gold result is empty
            return e["db_id"] not in EXCLUDED_DBS and len(gold_result(str(db_path(e["db_id"])), e["query"])) > 0

        examples = [e for e in load_split(Path("/root/data/splits"), "test") if shown(e)]
        curated = [c for c in json.loads(Path("/root/app/examples_modal.json").read_text(encoding="utf-8"))
                   if shown({"db_id": c["db_id"], "query": c["gold"]})]
        print(f"questions shown: {len(examples)} of 500; curated: {len(curated)}", flush=True)
        blocks = build_app([GREEDY, VOTE], self.answer, examples, curated, intro=INTRO,
                           choice_label="Decoding", empty_note=EMPTY_NOTE)
        password = os.environ["DEMO_PASSWORD"]
        return gr.mount_gradio_app(
            FastAPI(), blocks, path="/",
            auth=lambda user, pw: user == "demo" and hmac.compare_digest(pw, password),
            auth_message="User name: demo. Password: ask the author.")
