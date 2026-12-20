"""Modal entry points: download_model, evaluate, train, merge (+ freeze for pinned versions).

Examples:
    modal run modal_app.py::download_model
    modal run modal_app.py::evaluate --split test
    modal run modal_app.py::evaluate --split val --run binary --checkpoints all
    modal run --detach modal_app.py::train --config binary
    modal run modal_app.py::merge --run binary --checkpoint checkpoint-300
    modal run modal_app.py::save_freeze
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

APP_NAME = "text2sql-grpo"
VOL_PATH = "/vol"
MODEL_DIR = f"{VOL_PATH}/models/base"
RUNS_DIR = f"{VOL_PATH}/runs"
RESULTS_DIR = f"{VOL_PATH}/results"
GPU = "L40S"

# Pinned model revision; must match configs/*.yaml.
MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MODEL_REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"

volume = modal.Volume.from_name("text2sql", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("trl[vllm,peft]==1.20.0", "pyyaml", "datasets")
    .env({
        # transformers 5.25 enables Hub kernels by default and fetches them on model.train(),
        # which fails offline; with this flag models load with use_kernels=False (plain PyTorch).
        "USE_HUB_KERNELS": "0",
        "HF_HOME": f"{VOL_PATH}/hf",
        "HF_HUB_OFFLINE": "1",           # no network dependency during training/eval
        "SPIDER_DB_ROOT": f"{VOL_PATH}/data/database",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir("src", "/root/src")
    .add_local_dir("configs", "/root/configs")
    .add_local_dir("data/splits", "/root/splits")
)

app = modal.App(APP_NAME, image=image)
common = dict(volumes={VOL_PATH: volume}, retries=modal.Retries(max_retries=2, initial_delay=10.0))


@app.function(timeout=30 * 60, **common)
def download_model():
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODEL_NAME, revision=MODEL_REVISION, local_dir=MODEL_DIR)
    Path(MODEL_DIR, "REVISION").write_text(MODEL_REVISION)
    volume.commit()
    print(f"downloaded {MODEL_NAME}@{MODEL_REVISION} -> {path}")
    print(sorted(os.listdir(MODEL_DIR)))


def _checkpoints(run: str, which: str) -> list[str]:
    run_dir = Path(RUNS_DIR, run)
    if which == "all":
        cks = sorted((p for p in run_dir.glob("checkpoint-*")), key=lambda p: int(p.name.split("-")[1]))
        names = [p.name for p in cks]
        if (run_dir / "final").exists():
            names.append("final")
        return names
    return [c.strip() for c in which.split(",") if c.strip()]


@app.function(gpu=GPU, timeout=2 * 60 * 60, **common)
def evaluate(split: str = "test", run: str = "", checkpoints: str = "final", model_dir: str = "",
             tag_suffix: str = ""):
    """Greedy evaluation of the base model (no --run), LoRA checkpoints of a run, or a merged model dir."""
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    from src.evaluate import generate, load_split, save, score, summarize

    volume.reload()
    examples = load_split("/root/splits", split)
    base = model_dir or MODEL_DIR
    llm = LLM(model=base, enable_lora=bool(run), max_lora_rank=16, max_model_len=8192,
              gpu_memory_utilization=0.85, seed=0)

    targets = [(None, None)] if not run else [
        (ck, LoRARequest(f"{run}-{ck}", i + 1, str(Path(RUNS_DIR, run, ck))))
        for i, ck in enumerate(_checkpoints(run, checkpoints))]
    tag_base = Path(model_dir).name if model_dir else "base"

    summaries = {}
    for ck, lora in targets:
        tag = (f"{split}_{run}_{ck}" if run else f"{split}_{tag_base}") + tag_suffix
        texts, ntoks = generate(llm, examples, lora_request=lora)
        recs = score(examples, texts, ntoks)
        summ = summarize(recs)
        save(recs, summ, Path(RESULTS_DIR, tag))
        volume.commit()
        summaries[tag] = summ
        print(tag, json.dumps(summ), flush=True)
    return summaries


@app.function(gpu=GPU, timeout=30 * 60, **common)
def rescore(tags: str = "test_base,val_base"):
    """Re-score saved predictions with the current sql_utils. Timeouts are wall-clock, so official
    numbers are scored on the same container type as evaluate/train (GPU unused, same host CPU)."""
    from src.evaluate import save, score, summarize

    volume.reload()
    out = {}
    for tag in [t.strip() for t in tags.split(",") if t.strip()]:
        rows = [json.loads(l) for l in open(Path(RESULTS_DIR, f"{tag}.jsonl"), encoding="utf-8")]
        ex = [{"id": r["id"], "db_id": r["db_id"], "question": r["question"], "query": r["gold"]} for r in rows]
        recs = score(ex, [r["completion"] for r in rows], [r.get("n_tokens") for r in rows])
        out[tag] = summarize(recs)
        save(recs, out[tag], Path(RESULTS_DIR, tag))
        print(tag, json.dumps(out[tag]), flush=True)
    volume.commit()
    return out


@app.function(gpu=GPU, timeout=8 * 60 * 60, **common)
def train(config: str = "smoke"):
    from src.train_grpo import load_config, train as run_train

    cfg = load_config(f"/root/configs/{config}.yaml")
    assert cfg["model"]["revision"] == MODEL_REVISION, "config revision differs from downloaded model"
    volume.reload()
    out = run_train(cfg, MODEL_DIR, Path("/root/splits"), Path(RUNS_DIR, cfg["run_name"]),
                    on_save=volume.commit)
    print("done:", out)


@app.function(gpu=GPU, timeout=30 * 60, **common)
def merge(run: str = "binary", checkpoint: str = "final"):
    from src.merge_lora import merge as do_merge

    volume.reload()
    out = f"{VOL_PATH}/models/{run}-{checkpoint}-merged"
    do_merge(MODEL_DIR, str(Path(RUNS_DIR, run, checkpoint)), out)
    volume.commit()
    print("merged ->", out)


@app.function(gpu=GPU, timeout=15 * 60, volumes={VOL_PATH: volume})
def check_train_step():
    """Cheap pre-flight: offline imports and one LoRA forward/backward in train mode."""
    import torch
    import trl  # noqa: F401
    import vllm  # noqa: F401
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16).cuda()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                                             task_type="CAUSAL_LM"))
    model.train()
    batch = tok(["SELECT count(*) FROM singer"], return_tensors="pt").to("cuda")
    loss = model(**batch, labels=batch["input_ids"]).loss
    loss.backward()
    print(f"ok: loss={loss.item():.3f}, trl={trl.__version__}, vllm={vllm.__version__}")


@app.function(timeout=10 * 60)
def freeze() -> dict:
    import dataclasses
    import subprocess

    from trl import GRPOConfig

    return {"pip_freeze": subprocess.run(["pip", "freeze"], capture_output=True, text=True).stdout,
            "grpo_fields": sorted(f.name for f in dataclasses.fields(GRPOConfig))}


@app.local_entrypoint()
def save_freeze():
    info = freeze.remote()
    Path("results").mkdir(exist_ok=True)
    Path("results/pip_freeze.txt").write_text(info["pip_freeze"], encoding="utf-8")
    used = ["use_vllm", "vllm_mode", "vllm_gpu_memory_utilization", "vllm_max_model_length", "num_generations",
            "max_completion_length", "temperature", "beta", "log_completions"]
    missing = [u for u in used if u not in info["grpo_fields"]]
    print("missing GRPOConfig fields:", missing or "none")
