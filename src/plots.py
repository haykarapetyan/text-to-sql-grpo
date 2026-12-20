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
# Display names of run directories.
LABELS = {"binary": "1.5B binary", "partial": "1.5B partial", "binary_3b": "3B binary"}

# (key in log_history, panel title); the first matching key is used.
METRICS = [
    (["reward"], "Mean training reward (partial includes 0.2 for executable: not comparable in level)"),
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


def place_end_labels(ax, ends, min_gap_frac: float = 0.09):
    """Direct labels at line ends, pushed apart vertically so they never overlap."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    ends = sorted(ends)
    for k in range(1, len(ends)):
        if ends[k][0] - ends[k - 1][0] < gap:
            ends[k][0] = ends[k - 1][0] + gap
    for y, x, name in ends:
        ax.annotate(name, (x, y), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=TEXT, va="center", annotation_clip=False)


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
        ends = []
        for i, (name, h) in enumerate(hist.items()):
            s = series(h, keys)
            if s is None:
                continue
            x, y = s
            ax.plot(x, y, color=SERIES[i], linewidth=1, alpha=0.25)
            ys = smooth(y, window)
            ax.plot(x, ys, color=SERIES[i], linewidth=2, label=LABELS.get(name, name))
            ends.append([ys[-1], x[-1], LABELS.get(name, name)])
        place_end_labels(ax, ends)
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
    """Only the fixed first evaluation call per checkpoint (repeat files like *_rep2 are excluded)."""
    pts = []
    pat = re.compile(rf"val_{re.escape(run)}_checkpoint-(\d+)\.summary\.json$")
    for f in val_dir.glob(f"val_{run}_checkpoint-*.summary.json"):
        m = pat.match(f.name)
        if m:
            pts.append((int(m.group(1)), json.loads(f.read_text())["execution_accuracy"]))
    return sorted(pts)


def plot_val(runs: list[str], val_dir: Path, out: Path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    style(ax)
    # Untrained baselines of each model size, as dashed reference lines.
    bases = [(lbl, json.loads((val_dir / f"val_{tag}.summary.json").read_text())["execution_accuracy"])
             for tag, lbl in (("base", "base 1.5B"), ("base-3b", "base 3B"))
             if (val_dir / f"val_{tag}.summary.json").exists()]
    for i, run in enumerate(runs):
        pts = val_points(val_dir, run)
        if not pts:
            continue
        x, y = zip(*pts)
        best = int(np.argmax(y))  # first maximum = earliest checkpoint on ties (selection rule)
        ax.plot(x, y, color=SERIES[i], linewidth=2, marker="o", markersize=4,
                label=f"{LABELS.get(run, run)} (selected: step {x[best]}, {y[best]:.3f})")
        ax.plot(x[best], y[best], marker="o", markersize=11, markerfacecolor="none",
                markeredgecolor=SERIES[i], markeredgewidth=2)
    for lbl, b in bases:
        ax.axhline(b, color=TEXT2, linewidth=1, linestyle="--")
        ax.annotate(f"{lbl} {b:.3f}", (ax.get_xlim()[1], b), xytext=(-2, 4),
                    textcoords="offset points", ha="right", fontsize=8, color=TEXT2)
    ax.set_title("Val execution accuracy by checkpoint (n = 200; eval noise ≈ ±1.5 pp)",
                 loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel("optimizer step", color=TEXT2, fontsize=9)
    if len(ax.get_legend_handles_labels()[0]) > 1:
        ax.legend(frameon=False, fontsize=8, loc="upper left")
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
