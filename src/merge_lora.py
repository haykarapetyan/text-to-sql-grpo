"""Merge a LoRA adapter into the base model and save a standalone fp16/bf16 model."""
from __future__ import annotations

import argparse


def merge(base_path: str, adapter_path: str, out_path: str) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, adapter_path).merge_and_unload()
    model.save_pretrained(out_path, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_path).save_pretrained(out_path)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(merge(a.base, a.adapter, a.out))
