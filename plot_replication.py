"""Render between-run sensitivity for the cached paths in suite A."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(first, second, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    fig.subplots_adjust(top=0.74, left=0.075, right=0.98, wspace=0.1, bottom=0.24)
    fig.text(
        0.04,
        0.91,
        "Cached latency across two executions",
        weight="bold",
        color="#152d46",
        fontsize=16,
    )
    fig.text(
        0.04,
        0.84,
        "Apple M5  /  MPS  /  FP32  /  5.5M  /  batch 1  /  32 steps  /  median ± MAD, 10 trials per run",
        color="#495d70",
    )
    for ax, mode in zip(axes, ["dynamic", "static", "growing"]):
        for folder, offset, label, color, marker in [
            (first, -0.12, "First run", "#17567b", "o"),
            (second, 0.12, "Replication", "#b64b19", "s"),
        ]:
            with (folder / "A/summary.csv").open() as f:
                data = [r for r in csv.DictReader(f) if r["mode"] == mode]
            xs = np.arange(len(data))
            ax.errorbar(
                xs + offset,
                [float(r["median_ms"]) for r in data],
                yerr=[float(r["mad_ms"]) for r in data],
                color=color,
                fmt=marker,
                label=label,
                capsize=3,
                ms=5,
            )
        ax.set_xticks(xs, [r["prompt"] for r in data], fontsize=9)
        ax.set_title(mode.title(), weight="bold", loc="left")
        ax.set_xlabel("Prompt length (tokens)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("ms / batch step")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix("." + ext), dpi=300)


if __name__ == "__main__":
    render(*(Path(x) for x in sys.argv[1:]))
