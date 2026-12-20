"""Modal entry points: download_model, evaluate, train, merge (+ freeze for pinned versions).

Examples:
    modal run modal_app.py::download_model [--model 3b]
    modal run modal_app.py::evaluate --split test [--model 3b]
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
RUNS_DIR = f"{VOL_PATH}/runs"
RESULTS_DIR = f"{VOL_PATH}/results"
GPU = "L40S"

# Pinned model revisions; each must match model.name/model.revision in configs/*.yaml.
# key -> (HF name, revision, volume dir, result tag of the untrained model)
MODELS = {
    "1.5b": ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "2e1fd397ee46e1388853d2af2c993145b0f1098a",
             f"{VOL_PATH}/models/base", "base"),
    "3b": ("Qwen/Qwen2.5-Coder-3B-Instruct", "488639f1ff808d1d3d0ba301aef8c11461451ec5",
           f"{VOL_PATH}/models/base-3b", "base-3b"),
}
MODEL_DIR = MODELS["1.5b"][2]


def model_for_config(cfg: dict) -> str:
    """Volume dir of the base model named in a config; fails if name/revision are not pinned here."""
    for name, rev, path, _ in MODELS.values():
        if (name, rev) == (cfg["model"]["name"], cfg["model"]["revision"]):
            return path
    raise ValueError(f"model {cfg['model']} is not in MODELS")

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
def download_model(model: str = "1.5b"):
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download

    name, rev, mdir, _ = MODELS[model]
    path = snapshot_download(name, revision=rev, local_dir=mdir)
    Path(mdir, "REVISION").write_text(rev)
    volume.commit()
    print(f"downloaded {name}@{rev} -> {path}")
    print(sorted(os.listdir(mdir)))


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
             tag_suffix: str = "", model: str = "1.5b"):
    """Greedy evaluation of the base model (no --run), LoRA checkpoints of a run (trained on --model),
    or a merged model dir."""
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    from src.evaluate import generate, load_split, save, score, summarize

    volume.reload()
    examples = load_split("/root/splits", split)
    base = model_dir or MODELS[model][2]
    llm = LLM(model=base, enable_lora=bool(run), max_lora_rank=16, max_model_len=8192,
              gpu_memory_utilization=0.85, seed=0)

    targets = [(None, None)] if not run else [
        (ck, LoRARequest(f"{run}-{ck}", i + 1, str(Path(RUNS_DIR, run, ck))))
        for i, ck in enumerate(_checkpoints(run, checkpoints))]
    tag_base = Path(model_dir).name if model_dir else MODELS[model][3]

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


@app.function(gpu=GPU, timeout=3 * 60 * 60, **common)
def vote(splits: str = "val,test", model: str = "1.5b", run: str = "", checkpoint: str = ""):
    """Execution voting over K samples (temperature 0.7) and pass@K, for the base model (no --run)
    or one LoRA checkpoint. Writes results/<split>_<tag>_vote.{jsonl,summary.json}."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from src.evaluate import MAX_NEW_TOKENS, load_split, messages_for, save
    from src.vote import K, TEMPERATURE, score_votes, summarize_votes

    volume.reload()
    llm = LLM(model=MODELS[model][2], enable_lora=bool(run), max_lora_rank=16, max_model_len=8192,
              gpu_memory_utilization=0.85, seed=0)
    lora = LoRARequest(f"{run}-{checkpoint}", 1, str(Path(RUNS_DIR, run, checkpoint))) if run else None
    tag = f"{run}_{checkpoint}" if run else MODELS[model][3]
    params = SamplingParams(n=K, temperature=TEMPERATURE, max_tokens=MAX_NEW_TOKENS, seed=0)

    out = {}
    for split in [s.strip() for s in splits.split(",") if s.strip()]:
        examples = load_split("/root/splits", split)
        outs = llm.chat([messages_for(e) for e in examples], params, lora_request=lora, use_tqdm=True)
        samples = [[c.text for c in o.outputs] for o in outs]
        recs = score_votes(examples, samples)
        summ = summarize_votes(recs)
        save(recs, summ, Path(RESULTS_DIR, f"{split}_{tag}_vote"))
        volume.commit()
        out[split] = summ
        print(f"{split}_{tag}_vote", json.dumps(summ), flush=True)
    return out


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
    model_dir = model_for_config(cfg)  # also checks that the revision is pinned in MODELS
    volume.reload()
    assert Path(model_dir, "REVISION").read_text() == cfg["model"]["revision"], "volume model differs"
    out = run_train(cfg, model_dir, Path("/root/splits"), Path(RUNS_DIR, cfg["run_name"]),
                    on_save=volume.commit)
    print("done:", out)


@app.function(gpu=GPU, timeout=30 * 60, **common)
def merge(run: str = "binary", checkpoint: str = "final", model: str = "1.5b"):
    from src.merge_lora import merge as do_merge

    volume.reload()
    out = f"{VOL_PATH}/models/{run}-{checkpoint}-merged"
    do_merge(MODELS[model][2], str(Path(RUNS_DIR, run, checkpoint)), out)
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
