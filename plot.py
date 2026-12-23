"""Render measured medians and descriptive spread. No smoothing."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])
out = root / "figures"
out.mkdir(exist_ok=True)
modes = ["none", "dynamic", "static", "growing"]
colors = dict(zip(modes, ["#475569", "#b64b19", "#02766b", "#6646b8"]))
labels = ["Full prefix", "Dynamic", "Static", "Growing"]
styles = ["o", "s", "^", "D"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "pdf.fonttype": 42,
    }
)


def read(name, table="summary"):
    with (root / name / (table + ".csv")).open() as f:
        return [
            {k: v if k == "mode" or not v else float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def pair(title, subtitle):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    fig.subplots_adjust(top=0.76, bottom=0.24, left=0.085, right=0.975, wspace=0.27)
    fig.text(0.04, 0.92, title, fontsize=16, weight="bold", color="#152d46")
    fig.text(0.04, 0.85, subtitle, fontsize=10, color="#495d70")
    for ax in axes:
        ax.grid(axis="y", alpha=0.23)
        ax.set_axisbelow(True)
    return fig, axes


def finish(fig, name):
    handles, leg = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.012),
    )
    for ext in ["png", "pdf"]:
        fig.savefig(out / (name + "." + ext), dpi=300)
    plt.close(fig)


def lines(
    ax, rows, key, title, unit, error=None, factor=1, field="prompt", cached=False
):
    for i, m in enumerate(modes):
        if cached and not i:
            continue
        data = [r for r in rows if r["mode"] == m]
        ticks = [int(r[field]) for r in data]
        x = np.arange(len(data))
        y = np.array([r[key] for r in data]) / factor
        err = [r[error] / factor for r in data] if error else None
        ax.errorbar(
            x,
            y,
            yerr=err,
            label=labels[i],
            color=colors[m],
            marker=styles[i],
            lw=1.6,
            ms=5,
            capsize=3,
            linestyle="-" if i != 2 else "--",
        )
    ax.set_xticks(x, ticks)
    ax.set(
        title=title,
        ylabel=unit,
        xlabel="Batch size" if field == "batch" else "Prompt length (tokens)",
    )
    ax.set_ylim(bottom=0)


a, b = read("A"), read("B")
condition = "Apple M5  /  MPS  /  FP32  /  5.5M parameters  /  batch 1  /  32 steps"
fig, (left, r) = pair(
    "Decode cost across context lengths", condition + "  /  median ± MAD, 10 trials"
)
lines(left, a, "median_ms", "A    Decode latency", "ms / batch step", "mad_ms")
lines(r, a, "tokens_s", "B    Aggregate throughput", "tokens / s", "mad_tokens_s")
finish(fig, "decode")
fig, (left, r) = pair("Speedup and prefill cost", condition + "  /  10 trials")
lines(
    left,
    a,
    "speedup",
    "A    Ratio of median decode times",
    "Speedup over full prefix (×)",
    cached=True,
)
left.axhline(1, color="gray", ls=":")
lines(
    r,
    a,
    "prefill_ms",
    "B    Prefill including allocation",
    "ms, median ± MAD",
    "mad_prefill_ms",
)
# Include the full-prefix legend entry from the second panel.
fig.axes[0].plot([], [], color=colors["none"], marker="o", label="Full prefix (B)")
finish(fig, "speedup")
fig, (left, r) = pair(
    "Storage and data movement", condition + "  /  deterministic counts"
)
lines(left, a, "kv_bytes", "A    Final KV storage", "MiB", factor=2**20, cached=True)
lines(
    r,
    a,
    "history_bytes",
    "B    Cumulative history copied",
    "Logical MiB",
    factor=2**20,
    cached=True,
)
finish(fig, "memory")
fig, (left, r) = pair(
    "Batch scaling",
    "Apple M5  /  MPS  /  FP32  /  5.5M  /  256 prompt tokens  /  32 steps  /  median ± MAD, 10 trials",
)
lines(
    left,
    b,
    "median_ms",
    "A    Decode latency",
    "ms / batch step",
    "mad_ms",
    field="batch",
)
lines(
    r,
    b,
    "tokens_s",
    "B    Aggregate throughput",
    "tokens / s",
    "mad_tokens_s",
    field="batch",
)
finish(fig, "batch")
d = read("D")
fig, (left, r) = pair(
    "Cache-only updates and storage utilization",
    "Apple M5  /  MPS  /  FP32  /  batch 1  /  8 heads × 32  /  10 trials  /  synchronized updates",
)
lengths = [32, 64, 128, 256, 512, 1024]
lines(
    left,
    [x for x in d if x["prompt"] in lengths and x["step"] == 1],
    "median_ms",
    "A    First append at a boundary",
    "ms, median ± MAD",
    "mad_ms",
    cached=True,
)
lines(
    r,
    a,
    "utilization",
    "B    Final utilization after 32 steps (suite A)",
    "Used / allocated (%)",
    factor=0.01,
    cached=True,
)
finish(fig, "updates")
fig, axes = pair(
    "Reallocation at the 512-token boundary",
    "Apple M5  /  MPS  /  FP32  /  batch 1  /  prompt 511  /  median and interquartile range, 10 trials",
)
for ax, name, title in zip(
    axes, ["C", "D"], ["A    Full model (5.5M)", "B    One layer, KV update only"]
):
    ax.axvline(2, ls=":", color="#555")
    for i in (1, 2, 3):
        m = modes[i]
        data = [
            r
            for r in read(name)
            if r["prompt"] == 511 and r["mode"] == m and r["step"] <= 10
        ]
        x = [r["step"] for r in data]
        y, q1, q3 = ([r[k] for r in data] for k in ("median_ms", "q25_ms", "q75_ms"))
        ax.plot(x, y, color=colors[m], marker=styles[i], label=labels[i], ms=4)
        ax.fill_between(x, q1, q3, color=colors[m], alpha=0.13)
    ax.set(
        title=title,
        xlabel="Decode step (growth at step 2)",
        ylabel="Synchronized ms / token",
        xticks=x,
    )
    ax.set_ylim(bottom=0)
finish(fig, "boundary")
