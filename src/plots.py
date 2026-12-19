"""Training curves from trainer_state.json and val accuracy per checkpoint.

Usage:
    python -m src.plots --runs binary=results/runs/binary/trainer_state.json \
                               partial=results/runs/partial/trainer_state.json \
                        --val-dir results --out results/figures
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Categorical slots in fixed order (validated default palette, light surface).
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# (key in log_history, panel title); the first matching key is used.
METRICS = [
    (["reward"], "Mean reward"),
    (["reward_std"], "Reward std within group"),
    (["frac_reward_zero_std"], "Share of groups with zero reward std"),
    (["completions/mean_length"], "Mean completion length, tokens"),
    (["entropy"], "Token entropy"),
]


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)


def smooth(y: np.ndarray, w: int) -> np.ndarray:
    if len(y) < w:
        return y
    k = np.ones(w) / w
    pad = np.concatenate([np.full(w - 1, y[0]), y])
    return np.convolve(pad, k, mode="valid")


def load_history(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["log_history"]


def series(history: list[dict], keys: list[str]):
    for key in keys:
        pts = [(h["step"], h[key]) for h in history if key in h]
        if pts:
            x, y = map(np.array, zip(*pts))
            return x, y.astype(float)
    return None


def plot_training(runs: dict[str, str], out: Path, window: int = 20):
    hist = {name: load_history(p) for name, p in runs.items()}
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(7, 2.1 * len(METRICS)), sharex=True)
    for ax, (keys, title) in zip(axes, METRICS):
        style(ax)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        for i, (name, h) in enumerate(hist.items()):
            s = series(h, keys)
            if s is None:
                continue
            x, y = s
            ax.plot(x, y, color=SERIES[i], linewidth=1, alpha=0.25)
            ys = smooth(y, window)
            ax.plot(x, ys, color=SERIES[i], linewidth=2, label=name)
            ax.annotate(name, (x[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=8, color=TEXT, va="center")
    axes[-1].set_xlabel("optimizer step", color=TEXT2, fontsize=9)
    if len(hist) > 1:
        axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.002, f"Thin lines: per step; thick: moving average over {window} steps.",
             fontsize=7, color=TEXT2)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "training_curves.png", dpi=200)
    plt.close(fig)


def val_points(val_dir: Path, run: str):
    pts = []
    for f in val_dir.glob(f"val_{run}_checkpoint-*.summary.json"):
        step = int(re.search(r"checkpoint-(\d+)", f.name).group(1))
        pts.append((step, json.loads(f.read_text())["execution_accuracy"]))
    return sorted(pts)


def plot_val(runs: list[str], val_dir: Path, out: Path):
    base_f = val_dir / "val_base.summary.json"
    fig, ax = plt.subplots(figsize=(7, 3.2))
    style(ax)
    if base_f.exists():
        b = json.loads(base_f.read_text())["execution_accuracy"]
        ax.axhline(b, color=TEXT2, linewidth=1, linestyle="--")
        ax.annotate(f"base model {b:.3f}", (0, b), xytext=(2, 4), textcoords="offset points",
                    fontsize=8, color=TEXT2)
    for i, run in enumerate(runs):
        pts = val_points(val_dir, run)
        if not pts:
            continue
        x, y = zip(*pts)
        ax.plot(x, y, color=SERIES[i], linewidth=2, marker="o", markersize=4, label=run)
        best = int(np.argmax(y))
        ax.annotate(f"{run}: best {y[best]:.3f} @ {x[best]}", (x[best], y[best]),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set_title("Val execution accuracy by checkpoint", loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel("optimizer step", color=TEXT2, fontsize=9)
    if len(runs) > 1:
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "val_accuracy.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=path/to/trainer_state.json")
    ap.add_argument("--val-dir", default="results")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--window", type=int, default=20)
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.runs)
    out = Path(args.out)
    plot_training(runs, out, args.window)
    plot_val(list(runs), Path(args.val_dir), out)
    print("saved to", out)


if __name__ == "__main__":
    main()
