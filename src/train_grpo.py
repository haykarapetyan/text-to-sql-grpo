"""GRPO + LoRA training with an execution-based reward (TRL GRPOTrainer, vLLM colocate)."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Callable

import yaml

from src.evaluate import load_split, messages_for
from src.sql_utils import REWARD_TIME, REWARDS


def load_config(path: Path | str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_dataset(splits_dir: Path, cfg: dict):
    from datasets import Dataset

    examples = load_split(splits_dir, cfg["data"]["train_split"])
    n = cfg["data"].get("max_train_examples")
    if n:
        examples = random.Random(cfg["seed"]).sample(examples, n)
    rows = [{"prompt": messages_for(e), "gold_query": e["query"], "db_id": e["db_id"], "id": e["id"]}
            for e in examples]
    return Dataset.from_list(rows)


def load_init_adapter(model, adapter_dir: Path) -> None:
    """Start the LoRA weights from a saved adapter (continued training on new data). Optimizer and
    LR schedule start fresh; on a retry the run's own checkpoint is used instead."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, sd)
    assert not res.unexpected_keys, f"unexpected adapter keys: {res.unexpected_keys[:5]}"
    params = dict(model.named_parameters())
    k = next(iter(sd))
    name = next(n for n in params if n.endswith(k.removesuffix(".weight") + ".default.weight"))
    assert params[name].detach().cpu().float().equal(sd[k].float()), "adapter weights not loaded"
    print(f"init adapter: {adapter_dir} ({len(sd)} tensors)", flush=True)


def train(cfg: dict, model_path: str, splits_dir: Path, output_dir: Path,
          on_save: Callable[[], None] | None = None) -> str:
    import torch
    from peft import LoraConfig
    from transformers import TrainerCallback, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    # Single-process "distributed" env expected by vLLM colocate mode.
    for k, v in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1",
                 "MASTER_ADDR": "localhost", "MASTER_PORT": "12355"}.items():
        os.environ.setdefault(k, v)

    set_seed(cfg["seed"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    g = cfg["grpo"]
    args = GRPOConfig(
        output_dir=str(output_dir),
        run_name=cfg["run_name"],
        seed=cfg["seed"],
        learning_rate=g["learning_rate"],
        per_device_train_batch_size=g["per_device_train_batch_size"],
        gradient_accumulation_steps=g["gradient_accumulation_steps"],
        num_generations=g["num_generations"],
        max_completion_length=g["max_completion_length"],
        temperature=g["temperature"],
        beta=g["beta"],
        num_train_epochs=g["num_train_epochs"],
        max_steps=g["max_steps"],
        save_steps=g["save_steps"],
        save_strategy="steps",
        logging_steps=g["logging_steps"],
        gradient_checkpointing=g["gradient_checkpointing"],
        bf16=True,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=g["vllm_gpu_memory_utilization"],
        vllm_max_model_length=g["vllm_max_model_length"],
        log_completions=True,
        report_to="none",
    )
    lora = LoraConfig(r=cfg["lora"]["r"], lora_alpha=cfg["lora"]["alpha"],
                      lora_dropout=cfg["lora"]["dropout"],
                      target_modules=cfg["lora"]["target_modules"], task_type="CAUSAL_LM")

    class CommitOnSave(TrainerCallback):
        """Persist each checkpoint to the Modal volume immediately."""
        def on_save(self, args, state, control, **kwargs):
            if on_save is not None:
                on_save()

    class RewardTiming(TrainerCallback):
        """Adds reward_time_s (time in reward functions since the previous log) to log_history,
        next to TRL's own step_time, to see what share of a step SQL execution takes."""
        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.log_history:
                state.log_history[-1]["reward_time_s"] = REWARD_TIME["seconds"]
                state.log_history[-1]["reward_calls"] = REWARD_TIME["calls"]
                print(f"step {state.global_step}: reward_time_s={REWARD_TIME['seconds']:.2f} "
                      f"step_time={state.log_history[-1].get('step_time')}", flush=True)
            REWARD_TIME["seconds"], REWARD_TIME["calls"] = 0.0, 0

    trainer = GRPOTrainer(
        model=model_path,
        reward_funcs=REWARDS[cfg["reward"]],
        args=args,
        train_dataset=build_dataset(splits_dir, cfg),
        peft_config=lora,
        callbacks=[CommitOnSave(), RewardTiming()],
    )
    # Retries on Modal resume from the last saved checkpoint instead of restarting.
    last = get_last_checkpoint(str(output_dir)) if output_dir.exists() else None
    print(f"resume_from_checkpoint={last}", flush=True)
    if cfg.get("init_adapter") and last is None:
        load_init_adapter(trainer.model, output_dir.parent / cfg["init_adapter"])
    trainer.train(resume_from_checkpoint=last)
    trainer.save_model(str(output_dir / "final"))
    if on_save is not None:
        on_save()
    return str(output_dir)
