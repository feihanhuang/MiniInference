"""Matched growing-cache counterfactual: reserve the next capacity at prefill."""

import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from analyze import save, stats
from study import Config, KVCache, Transformer, describe, digest, select_device, sync


@torch.inference_mode()
def main(dest):
    dest.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = select_device("mps")
    model = Transformer(Config()).eval()
    meta = dict(
        **describe(device),
        weight_sha256=digest(torch.cat([x.flatten() for x in model.parameters()])),
        config=asdict(model.cfg),
        precision="float32",
        warmups=3,
        repeats=15,
        seeds=dict(model=42, inputs=43, order=45),
        cases=[],
    )
    model.to(device)
    gen = torch.Generator().manual_seed(43)
    ids = torch.randint(4096, (8, 2048), generator=gen)
    kv = torch.randn(2, 1, 8, 2048, 32, generator=gen)
    rng = random.Random(45)
    rows = []
    for p in (512, 1024):
        x = ids[:1, : p + 1].to(device)
        k, v = kv[:, :, :, : p + 1].contiguous().to(device)
        ref = model(x, last_only=True).cpu()
        meta["cases"].append(
            dict(
                prompt=p,
                tokens=digest(ids[:1, : p + 1]),
                kv=digest(kv[:, :, :, : p + 1]),
            )
        )
        for scope in ("layer", "model"):
            layers = 1 if scope == "layer" else 4
            for rep in range(-2, 16):
                for order, policy in enumerate(rng.sample(["resize", "reserve"], 2)):
                    initial = p if policy == "resize" else 2 * p
                    cache = [KVCache("growing", 2048, initial) for _ in range(layers)]
                    if scope == "model":
                        model(x[:, :p], cache, last_only=True)
                        token = x[:, p:]
                    else:
                        cache[0].append(k[:, :, :p], v[:, :, :p], 0)
                        key, value = k[:, :, p:], v[:, :, p:]
                    sync(device)
                    start = time.perf_counter_ns()
                    if scope == "model":
                        y = model(token, cache, p, last_only=True)
                    else:
                        out = cache[0].append(key, value, p)
                    sync(device)
                    ms = (time.perf_counter_ns() - start) / 1e6
                    if scope == "model":
                        torch.testing.assert_close(y.cpu(), ref, atol=1e-4, rtol=1e-4)
                        del y
                    else:
                        for i in range(2):
                            torch.testing.assert_close(
                                out[i], (k, v)[i], atol=0, rtol=0
                            )
                        del out
                    assert all(c.capacity == 2 * p for c in cache)
                    copied = sum(c.historical_copy_bytes for c in cache)
                    assert copied == (p * layers * 2048 if policy == "resize" else 0)
                    del cache
                    if rep > 0:
                        rows.append(
                            dict(
                                prompt=p,
                                scope=scope,
                                repeat=rep,
                                order=order,
                                policy=policy,
                                initial=initial,
                                capacity=2 * p,
                                history_bytes=copied,
                                ms=ms,
                            )
                        )
    save(dest / "raw.csv", rows)
    (dest / "environment.json").write_text(json.dumps(meta, indent=2))
    summarize(dest)


def summarize(dest):
    import csv

    with (dest / "raw.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 120
    output = []
    for p in (512, 1024):
        for scope in ("layer", "model"):
            pairs = []
            for rep in range(1, 16):
                g = [
                    r
                    for r in rows
                    if int(r["prompt"]) == p
                    and r["scope"] == scope
                    and int(r["repeat"]) == rep
                ]
                assert sorted(int(r["order"]) for r in g) == [0, 1]
                t = {r["policy"]: float(r["ms"]) for r in g}
                assert min(t.values()) > 0
                pairs.append((t["resize"], t["reserve"], t["resize"] - t["reserve"]))
            for label, values in zip(
                ("resize", "reserve", "paired_delta"), zip(*pairs)
            ):
                output.append(
                    dict(
                        prompt=p,
                        scope=scope,
                        metric=label,
                        positive=sum(v > 0 for v in values),
                        **stats(values),
                    )
                )
    save(dest / "summary.csv", output)


if __name__ == "__main__":
    main(Path(sys.argv[1]) / "G")
