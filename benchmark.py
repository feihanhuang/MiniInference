"""Controlled fixed-token replay, with separate prefill and decode timings."""

import argparse
import csv
import json
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch

from minillm.model import Config, Transformer
from minillm.runtime import describe, select_device, sync

MODES = ["none", "dynamic", "static", "growing"]


@torch.inference_mode()
def run(model, ids, p, mode):
    device = ids.device
    cache = model.new_cache(mode)
    sync(device)
    start = time.perf_counter()
    _first = model(ids[:, :p], cache, last_only=True)
    sync(device)
    middle = time.perf_counter()
    for i in range(p, ids.size(1)):
        if cache is None:
            _out = model(ids[:, : i + 1], last_only=True)
        else:
            _out = model(ids[:, i : i + 1], cache, i, last_only=True)
    sync(device)
    end = time.perf_counter()
    stats = [layer.stats() for layer in cache or []]
    return dict(
        prefill_ms=1000 * (middle - start),
        ms_step=1000 * (end - middle) / (ids.size(1) - p),
        tokens_s=ids.size(0) * (ids.size(1) - p) / (end - middle),
        kv_bytes=sum(s.allocated_bytes for s in stats),
        history_bytes=sum(s.historical_copy_bytes for s in stats),
        allocations=sum(s.reallocations for s in stats),
    )


@torch.inference_mode()
def verify(model, ids, p):
    reference = model(ids)
    for mode in MODES[1:]:
        cache = model.new_cache(mode)
        pieces = [model(ids[:, :p], cache)]
        for i in range(p, ids.size(1)):
            pieces.append(model(ids[:, i : i + 1], cache, i))
        torch.testing.assert_close(
            torch.cat(pieces, 1), reference, atol=1e-4, rtol=1e-4
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 128, 256])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    cfg = Config()
    if (
        min(*a.lengths, a.steps, a.batch, a.repeats, a.warmups) < 1
        or max(a.lengths) + a.steps > cfg.max_seq_len
    ):
        parser.error("Use positive sizes and at most 2048 total tokens")
    device = select_device(a.device)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rng = random.Random(42)
    model = Transformer(cfg).eval().to(device)
    dest = a.out or Path("results") / (device.type + "-local")
    dest.mkdir(parents=True, exist_ok=False)
    meta = dict(
        **describe(device),
        config=asdict(cfg),
        seed=42,
        warmup=a.warmups,
        args=vars(a),
        parameters=sum(t.numel() for t in model.parameters()),
    )
    rows = []
    for p in a.lengths:
        ids = torch.randint(cfg.vocab_size, (a.batch, p + a.steps)).to(device)
        verify(model, ids, p)
        for rep in range(1 - a.warmups, a.repeats + 1):
            for mode in rng.sample(MODES, 4):
                data = run(model, ids, p, mode)
                if rep > 0:
                    rows.append(dict(prompt=p, mode=mode, repeat=rep, **data))
        print("Verified and timed", p, flush=True)
    summary = []
    for p in a.lengths:
        for mode in MODES:
            group = [r for r in rows if r["prompt"] == p and r["mode"] == mode]
            med = {k: statistics.median(r[k] for r in group) for k in data}
            mad = statistics.median(abs(r["ms_step"] - med["ms_step"]) for r in group)
            summary.append(dict(prompt=p, mode=mode, mad_ms=mad, **med))
    for name, records in [("raw", rows), ("summary", summary)]:
        with (dest / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    (dest / "environment.json").write_text(json.dumps(meta, indent=2, default=str))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, key, title in zip(
        axes,
        ["ms_step", "kv_bytes", "history_bytes"],
        [
            "Decode (ms/step, log scale)",
            "Final KV buffers (MiB)",
            "Historical copies (MiB)",
        ],
    ):
        for mode, color in zip(MODES, ["#596778", "#c45628", "#00776c", "#6050bd"]):
            if mode == "none" and key != "ms_step":
                continue
            values = [r[key] for r in summary if r["mode"] == mode]
            ax.plot(
                a.lengths,
                [v / (1 if key == "ms_step" else 2**20) for v in values],
                "o-",
                label=mode,
                color=color,
            )
        ax.set(title=title, xlabel="Prompt tokens")
        ax.grid(alpha=0.2)
    axes[0].set_yscale("log")
    axes[0].legend()
    fig.suptitle(
        f"{device}   /   FP32   /   batch {a.batch}   /   {a.steps} replay steps"
    )
    fig.savefig(dest / "overview.png", dpi=160)


if __name__ == "__main__":
    main()
