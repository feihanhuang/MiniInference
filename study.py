"""Serial replay suite. One CSV per experiment, with independent validation."""

import argparse
import csv
import hashlib
import json
import random
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch

from benchmark import MODES, run
from minillm.cache import KVCache
from minillm.model import Config, Transformer
from minillm.runtime import describe, select_device, sync

LENGTHS = [32, 64, 128, 256, 512, 1024]
BOUNDARIES = [n + i for n in (32, 128, 256, 512) for i in (-1, 0, 1)]
LARGE = Config(d_model=512, n_heads=8, n_layers=6, ffn_dim=1536)
GRID = {
    "A": [(p, 1, 32) for p in LENGTHS],
    "B": [(256, b, 32) for b in (1, 2, 4, 8)],
    "C": [(p, 1, 34) for p in BOUNDARIES],
    "D": [(p, 1, 34) for p in sorted(set(BOUNDARIES + LENGTHS))],
    "E": [(p, 1, 32) for p in (32, 256, 1024)],
    "F": [(p, 1, 32) for p in (32, 256, 512)],
}


def digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def snapshot(device):
    if device.type == "cpu":
        return {}
    return dict(
        live_bytes=torch.mps.current_allocated_memory(),
        driver_bytes=torch.mps.driver_allocated_memory(),
    )


def check(model, ids, p, modes):
    ref = model(ids).cpu()
    errors = {}
    for mode in modes:
        cache = model.new_cache(mode)
        pieces = [model(ids[:, :p], cache)]
        for i in range(p, ids.size(1)):
            if cache:
                pieces.append(model(ids[:, i : i + 1], cache, i))
            else:
                pieces.append(model(ids[:, : i + 1], last_only=True))
        full = torch.cat(pieces, 1).cpu()
        torch.testing.assert_close(full, ref, atol=1e-4, rtol=1e-4)
        cache = model.new_cache(mode)
        last = []
        for i in range(p, ids.size(1) + 1):
            j = i - 1 if cache and i > p else 0
            last.append(model(ids[:, j:i], cache, j, last_only=True))
        y = torch.cat(last, 1).cpu()
        torch.testing.assert_close(y, ref[:, p - 1 :], atol=1e-4, rtol=1e-4)
        errors[mode] = [
            float((full - ref).abs().max()),
            float((y - ref[:, p - 1 :]).abs().max()),
        ]
    return errors


def trace(model, inputs, p, steps, mode, device):
    micro = model is None
    if micro:
        k, v = inputs
        cache = [KVCache(mode, 2048)]
        cache[0].append(k[:, :, :p], v[:, :, :p], 0)
    else:
        cache = model.new_cache(mode)
        model(inputs[:, :p], cache, last_only=True)
    sync(device)
    rows = []
    for i in range(p, p + steps):
        before = cache[0].stats()
        x = (k[:, :, i : i + 1], v[:, :, i : i + 1]) if micro else inputs[:, i : i + 1]
        sync(device)
        start = time.perf_counter_ns()
        if micro:
            cache[0].append(*x, i)
        else:
            model(x, cache, i, last_only=True)
        sync(device)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        after = cache[0].stats()
        rows.append(
            dict(
                step=i - p + 1,
                position=i,
                ms=elapsed,
                old_capacity=before.capacity,
                capacity=after.capacity,
                kv_bytes=len(cache) * after.allocated_bytes,
                used_bytes=(i + 1) * 2048 * len(cache),
                utilization=(i + 1) / after.capacity,
                history_bytes=len(cache)
                * (after.historical_copy_bytes - before.historical_copy_bytes),
                resized=int(after.reallocations > before.reallocations),
            )
        )
    if micro:
        for actual, expected in zip((cache[0].key, cache[0].value), inputs):
            torch.testing.assert_close(
                actual[:, :, : p + steps], expected, rtol=0, atol=0
            )
    return rows


@torch.inference_mode()
def experiment(name, root):
    dest = root / name
    dest.mkdir(parents=True)
    device = select_device("cpu" if name == "F" else "mps")
    cfg = LARGE if name == "E" else Config()
    torch.manual_seed(42)
    micro = name == "D"
    model = None if micro else Transformer(cfg).eval()
    weights = (
        None if micro else digest(torch.cat([t.flatten() for t in model.parameters()]))
    )
    if model is not None:
        model.to(device)
    gen = torch.Generator().manual_seed(43)
    bank = torch.randint(4096, (8, 2048), generator=gen)
    kv = torch.randn(2, 1, 8, 2048, 32, generator=gen)
    modes = MODES[1:] if name in "CD" else MODES
    rng = random.Random(44)
    grid = GRID[name].copy()
    rng.shuffle(grid)
    meta = dict(
        **describe(device),
        config=asdict(cfg) if not micro else None,
        parameters=sum(t.numel() for t in model.parameters()) if not micro else 0,
        weight_sha256=weights,
        precision="float32",
        chip=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        seeds=dict(model=42, inputs=43, order=44),
        warmups=3,
        repeats=10,
        grid=grid,
        cases=[],
    )
    with (dest / "raw.csv").open("x", newline="") as f:
        writer = None
        for p, b, s in grid:
            cpu = (
                kv[:, :, :, : p + s].contiguous()
                if micro
                else bank[:b, : p + s].contiguous()
            )
            inputs = cpu.to(device)
            case = dict(prompt=p, batch=b, steps=s, input_sha256=digest(cpu))
            if not micro:
                case["errors"] = check(model, inputs, p, modes)
            meta["cases"].append(case)
            for rep in range(-2, 11):
                for order, mode in enumerate(rng.sample(modes, len(modes))):
                    if name in "CD":
                        rows = trace(model, inputs, p, s, mode, device)
                    else:
                        rows = [run(model, inputs, p, mode)]
                    if rep <= 0:
                        continue
                    for row in rows:
                        record = dict(
                            prompt=p,
                            batch=b,
                            steps=s,
                            mode=mode,
                            repeat=rep,
                            order=order,
                            **row,
                        )
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=record)
                            writer.writeheader()
                        writer.writerow(record)
            if name not in "CDF":
                case["post_decode"] = {}
                for mode in modes:
                    cache = model.new_cache(mode)
                    model(inputs[:, :p], cache, last_only=True)
                    for i in range(p, p + s):
                        j = i if cache else 0
                        model(inputs[:, j : i + 1], cache, j, last_only=True)
                    sync(device)
                    case["post_decode"][mode] = snapshot(device)
                    del cache
            f.flush()
            (dest / "environment.json").write_text(json.dumps(meta, indent=2))
            print(time.strftime("%T"), name, p, b, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", default="ACDBEF")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name in args.suite:
        experiment(name, args.out)
        time.sleep(3)
