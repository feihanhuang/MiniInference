"""Compare complete runs without selecting the faster observation."""

import csv
import json
import sys
from pathlib import Path


def load(folder, name, file):
    with (folder / name / file).open() as f:
        return list(csv.DictReader(f))


def compare(a, b):
    print("# Replication check\n")
    print(
        "The first and second columns follow execution order. Each entry is a median in milliseconds, followed by its unscaled MAD. The comparison uses the same input and weight hashes and replay order. See each run's raw tables for all trials.\n"
    )
    for n in "ABCDEFGH":
        env = [json.loads((d / n / "environment.json").read_text()) for d in (a, b)]
        for key in (
            "weight_sha256",
            "grid",
            "precision",
            "seeds",
            "config",
            "device",
            "warmups",
            "repeats",
            "input_sha256",
        ):
            assert env[0].get(key) == env[1].get(key), (n, key)
        for x, y in zip(env[0].get("cases", []), env[1].get("cases", []), strict=True):
            for key in ("input_sha256", "tokens", "kv"):
                assert x.get(key) == y.get(key)
        for x, y in zip(*(load(d, n, "raw.csv") for d in (a, b)), strict=True):
            for k in x.keys() - {"ms", "ms_step", "tokens_s", "prefill_ms"}:
                assert x[k] == y[k], (n, k)
        trace = n in "CD"
        file = "events.csv" if trace else "summary.csv"
        label = {
            "C": "model event minus neighbors",
            "D": "layer event minus neighbors",
            "G": "first append and paired differences",
            "H": "cadence and paired differences",
        }.get(n, "mean decode time per batch step")
        print(f"## {n} — {label}\n")
        fields = {
            "C": ["prompt", "step", "mode"],
            "D": ["prompt", "step", "mode"],
            "G": ["prompt", "scope", "metric"],
            "H": ["arm"],
        }.get(n, ["prompt", "batch", "mode"])
        headers = fields + ["First (ms)", "Second (ms)"]
        if n in "ABEF":
            headers += ["First speedup", "Second speedup"]
        print("|" + "|".join(headers) + "|")
        print("|" + "---|" * len(headers))
        for x, y in zip(*(load(d, n, file) for d in (a, b)), strict=True):
            assert all(x[k] == y[k] for k in fields)
            values = [x[k] for k in fields]
            values += [
                f"{float(r['median_ms']):.4f} ± {float(r['mad_ms']):.4f}"
                for r in (x, y)
            ]
            if n in "ABEF":
                values += [f"{float(r['speedup']):.2f}×" for r in (x, y)]
            print("|" + "|".join(values) + "|")
        print()


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
