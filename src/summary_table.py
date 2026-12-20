"""Final table: models x (greedy, execution voting, pass@8) with 95 % CIs (bootstrap over databases).

Usage: python -m src.summary_table [--split test] [--out results/summary_test.md]
Rows whose files are missing are skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.bootstrap import load, paired_bootstrap

# (label, greedy tag, base tag of the same model size)
MODELS = [
    ("1.5B base", "base", "base"),
    ("1.5B GRPO binary @300", "binary_checkpoint-300", "base"),
    ("1.5B GRPO partial @350", "partial_checkpoint-350", "base"),
    ("1.5B GRPO binary, seed 2", "binary_seed2", "base"),  # None-like keys are filled from CLI args
    ("3B base", "base-3b", "base-3b"),
    ("3B GRPO binary", "binary_3b", "base-3b"),
    ("3B GRPO binary, 2 epochs", "binary_3b_ep2", "base-3b"),
]
FROM_ARGS = {"binary_seed2", "binary_3b", "binary_3b_ep2"}  # greedy tag given on the command line


def ci(r, key):
    lo, hi = r[key]
    return f"[{lo:.3f}, {hi:.3f}]"


def dci(r):
    lo, hi = r["diff_ci95"]
    return f"{r['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--results", default="results")
    ap.add_argument("--binary-3b", default="", help="greedy tag of the selected 3B checkpoint, e.g. binary_3b_checkpoint-300")
    ap.add_argument("--binary-seed2", default="", help="greedy tag of the selected 1.5B seed-2 checkpoint")
    ap.add_argument("--binary-3b-ep2", default="", help="greedy tag of the checkpoint selected over 3B epochs 1-2")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    R = Path(args.results)
    f = lambda tag, suffix="": R / f"{args.split}_{tag}{suffix}.jsonl"

    rows, raw = [], {}
    for label, tag, base_tag in MODELS:
        if tag in FROM_ARGS:
            tag = getattr(args, tag.replace("binary_3b", "binary-3b").replace("-", "_"))
        if not tag or not f(tag).exists():
            continue
        greedy = load(str(f(tag)))
        g = paired_bootstrap(load(str(f(base_tag))), greedy)  # greedy vs base greedy of the same size
        entry = {"label": label, "greedy": g["acc_other"], "greedy_ci": g["acc_other_ci95"],
                 "vs_base": None if tag == base_tag else [g["diff"], *g["diff_ci95"]]}
        cells = [label, f"{g['acc_other']:.3f} {ci(g, 'acc_other_ci95')}",
                 "—" if tag == base_tag else dci(g)]
        if f(tag, "_vote").exists():
            v = paired_bootstrap(greedy, load(str(f(tag, "_vote"))))
            p = paired_bootstrap(greedy, load(str(f(tag, "_vote")), "pass_at_k"))
            cells += [f"{v['acc_other']:.3f} {ci(v, 'acc_other_ci95')}", dci(v),
                      f"{p['acc_other']:.3f} {ci(p, 'acc_other_ci95')}"]
            entry.update(vote=v["acc_other"], vote_ci=v["acc_other_ci95"], vote_vs_greedy=[v["diff"], *v["diff_ci95"]],
                         pass8=p["acc_other"], pass8_ci=p["acc_other_ci95"])
        else:
            cells += ["—", "—", "—"]
        rows.append("| " + " | ".join(cells) + " |")
        raw[label] = entry

    head = (f"| model ({args.split}, n = {g['n_examples']}, {g['n_dbs']} DBs) | greedy EX [95 % CI] | "
            "greedy Δ vs base of same size | voting@8 EX [95 % CI] | voting − greedy | pass@8 [95 % CI] |\n"
            "|---|---|---|---|---|---|")
    table = head + "\n" + "\n".join(rows)
    print(table)
    out = Path(args.out or R / f"summary_{args.split}.md")
    out.write_text(table + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(raw, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
