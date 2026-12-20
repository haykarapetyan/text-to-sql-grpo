"""Merge a LoRA adapter into the base model and save a standalone fp16/bf16 model."""
from __future__ import annotations

import argparse


def merge(base_path: str, adapter_path: str, out_path: str, revision: str | None = None) -> str:
    """base_path: local dir or HF id (then pass the pinned revision)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw = {"revision": revision} if revision else {}
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16, **kw)
    model = PeftModel.from_pretrained(base, adapter_path).merge_and_unload()
    model.save_pretrained(out_path, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_path, **kw).save_pretrained(out_path)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision", default=None, help="HF revision when --base is a hub id")
    a = ap.parse_args()
    print(merge(a.base, a.adapter, a.out, a.revision))
