"""Download the published LoRA adapters from the GitHub Release and verify their sha256.

Needs the GitHub CLI (`gh auth login`; the repository may be private).
    python -m src.download_adapters [--tag adapters-v1] [--out adapters]
Result: adapters/<name>/{adapter_config.json, adapter_model.safetensors, README.md}
    python -m src.download_adapters --completions [--out adapters]
Result: adapters/completions/<run>/completions_<step>.parquet (rollouts logged during training)
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import tempfile
import zipfile
from pathlib import Path

TAG = "adapters-v1"
REPO = "haykarapetyan/text-to-sql-grpo"
NAMES = ["lora-1.5b-binary-step300", "lora-1.5b-binary-seed2-step400", "lora-1.5b-partial-step350",
         "lora-3b-binary-step500", "lora-3b-binary-2ep-step550"]
RUNS = ["smoke", "binary", "partial", "binary_seed2", "smoke_3b", "binary_3b", "smoke_3b_ep2", "binary_3b_ep2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default="adapters")
    ap.add_argument("--only", default="", help="comma-separated subset of " + ", ".join(NAMES + RUNS))
    ap.add_argument("--completions", action="store_true",
                    help="download the training rollouts (completions-<run>.zip) instead of the adapters")
    args = ap.parse_args()
    names = [n.strip() for n in args.only.split(",") if n.strip()] or (RUNS if args.completions else NAMES)
    if args.completions:
        names = [f"completions-{n}" for n in names]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        patterns = sum((["--pattern", f"{n}.zip"] for n in names), ["--pattern", "SHA256SUMS"])
        subprocess.run(["gh", "release", "download", args.tag, "--repo", args.repo, "--dir", tmp,
                        *patterns], check=True)
        sums = dict(reversed(line.split()) for line in Path(tmp, "SHA256SUMS").read_text().splitlines()
                    if line.strip())
        for n in names:
            z = Path(tmp, f"{n}.zip")
            digest = hashlib.sha256(z.read_bytes()).hexdigest()
            if digest != sums[z.name]:
                raise SystemExit(f"sha256 mismatch for {z.name}")
            with zipfile.ZipFile(z) as f:
                f.extractall(out)
            print(f"ok {n} -> {out / (n.replace('-', '/', 1) if args.completions else n)}")


if __name__ == "__main__":
    main()
