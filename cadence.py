"""Sensitivity of Growing decode to replay length and synchronization cadence."""

import json
import random
import sys
import time
from pathlib import Path

import torch

from analyze import save, stats
from study import Config, Transformer, check, describe, digest, select_device, sync


@torch.inference_mode()
def main(dest):
    dest.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = select_device("mps")
    model = Transformer(Config()).eval()
    ids = torch.randint(4096, (8, 2048), generator=torch.Generator().manual_seed(43))[
        :1, :1056
    ]
    meta = dict(
        **describe(device),
        weight_sha256=digest(torch.cat([x.flatten() for x in model.parameters()])),
        input_sha256=digest(ids),
        precision="float32",
        warmups=3,
        repeats=15,
        seeds=dict(model=42, inputs=43, order=46),
        prompt=1024,
        mode="growing",
        batch=1,
    )
    model.to(device)
    ids = ids.to(device)
    meta["errors"] = check(model, ids, 1024, ["growing"])
    rng = random.Random(46)
    rows = []
    for rep in range(-2, 16):
        for order, arm in enumerate(rng.sample(["single", "phase", "per_step"], 3)):
            steps = 1 if arm == "single" else 32
            cache = model.new_cache("growing")
            first = model(ids[:, :1024], cache, last_only=True)
            sync(device)
            start = time.perf_counter_ns()
            for i in range(1024, 1024 + steps):
                last = model(ids[:, i : i + 1], cache, i, last_only=True)
                if arm == "per_step" and i < 1055:
                    sync(device)
            sync(device)
            elapsed = time.perf_counter_ns() - start
            del first, last, cache
            if rep > 0:
                rows.append(
                    dict(
                        repeat=rep,
                        arm=arm,
                        order=order,
                        steps=steps,
                        ms_step=elapsed / 1e6 / steps,
                    )
                )
    save(dest / "raw.csv", rows)
    (dest / "environment.json").write_text(json.dumps(meta, indent=2))
    summarize(dest)


def summarize(dest):
    import csv

    with (dest / "raw.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 45
    groups = {"single": [], "phase": [], "per_step": [], "per_step_minus_phase": []}
    for rep in range(1, 16):
        sample = [r for r in rows if int(r["repeat"]) == rep]
        assert sorted(int(r["order"]) for r in sample) == [0, 1, 2]
        t = {r["arm"]: float(r["ms_step"]) for r in sample}
        assert min(t.values()) > 0
        for arm in t:
            groups[arm].append(t[arm])
        groups["per_step_minus_phase"].append(t["per_step"] - t["phase"])
    save(dest / "summary.csv", [dict(arm=k, **stats(v)) for k, v in groups.items()])


if __name__ == "__main__":
    main(Path(sys.argv[1]) / "H")
