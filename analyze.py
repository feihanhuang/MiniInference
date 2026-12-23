"""Check the full design and reconstruct summary tables from raw trials."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

from study import GRID, MODES


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def stats(values):
    m = median(values)
    q = quantiles(values, n=4, method="inclusive")
    return dict(
        median_ms=m, mad_ms=median(abs(v - m) for v in values), q25_ms=q[0], q75_ms=q[2]
    )


def cap(mode, t):
    return dict(
        none=0, dynamic=t, static=2048, growing=max(16, 1 << (t - 1).bit_length())
    )[mode]


def analyze(root, name, hashes):
    path = root / name
    trace = name in "CD"
    modes = MODES[1:] if trace else MODES
    meta = json.loads((path / "environment.json").read_text())
    assert (
        meta["repeats"] == 10
        and meta["warmups"] == 3
        and meta["precision"] == "float32"
    )
    assert meta["device"] == ("cpu" if name == "F" else "mps")
    assert meta["mps_fallback"] == "0" or name == "F"
    assert sorted(tuple(c) for c in meta["grid"]) == sorted(GRID[name])
    assert len(meta["cases"]) == len(GRID[name])
    for case, g in zip(meta["cases"], meta["grid"]):
        assert [case[k] for k in ("prompt", "batch", "steps")] == g
        if name != "D":
            assert set(case["errors"]) == set(modes)
            assert all(
                math.isfinite(x) for pair in case["errors"].values() for x in pair
            )
            for key, val in [
                (tuple(g), case["input_sha256"]),
                (meta["parameters"], meta["weight_sha256"]),
            ]:
                assert hashes.setdefault(key, val) == val
        if name in "ABE":
            assert all(
                0
                < case["post_decode"][m]["live_bytes"]
                <= case["post_decode"][m]["driver_bytes"]
                for m in modes
            )
    layers = 1 if name == "D" else meta["config"]["n_layers"]
    width = 512 if name == "E" else 256
    groups = defaultdict(dict)
    with (path / "raw.csv").open() as f:
        for row in csv.DictReader(f):
            mode = row.pop("mode")
            r = {k: float(v) for k, v in row.items()}
            assert all(math.isfinite(x) for x in r.values())
            p, b, s, rep = [int(row[k]) for k in ("prompt", "batch", "steps", "repeat")]
            step = int(row.get("step", 0))
            assert (p, b, s) in GRID[name] and mode in modes and 1 <= rep <= 10
            assert 1 <= step <= s if trace else step == 0
            group = groups[p, b, mode, step]
            assert rep not in group
            group[rep] = r
            size = b * layers * width * 8
            end = p + (step or s)
            moves = [
                i
                for i in range(end - 1 if trace else p, end)
                if cap(mode, i + 1) != cap(mode, i)
            ]
            assert r["kv_bytes"] == size * cap(mode, end) and r[
                "history_bytes"
            ] == size * sum(moves)
            if trace:
                assert (
                    r["ms"] > 0
                    and r["position"] == end - 1
                    and r["resized"] == len(moves)
                )
                assert r["old_capacity"] == cap(mode, end - 1) and r["capacity"] == cap(
                    mode, end
                )
                assert r["used_bytes"] == size * end and r["utilization"] == end / cap(
                    mode, end
                )
            else:
                assert r["allocations"] == layers * (len(moves) + int(mode != "none"))
                assert r["prefill_ms"] > 0 and r["ms_step"] > 0
                assert math.isclose(r["tokens_s"] * r["ms_step"], 1000 * b)
    output = []
    for p, b, s in sorted(GRID[name]):
        for j in range(1, s + 1) if trace else [0]:
            by_mode = {m: groups[p, b, m, j] for m in modes}
            for rep in range(1, 11):
                assert sorted(t[rep]["order"] for t in by_mode.values()) == list(
                    range(len(modes))
                )
            for m, t in by_mode.items():
                a = dict(prompt=p, batch=b, steps=s, mode=m)
                a.update(stats([r["ms" if trace else "ms_step"] for r in t.values()]))
                for k in (
                    "kv_bytes",
                    "history_bytes",
                    "capacity",
                    "old_capacity",
                    "step",
                    "position",
                    "resized",
                    "used_bytes",
                    "utilization",
                    "allocations",
                ):
                    if k in t[1]:
                        a[k] = t[1][k]
                if not trace:
                    for k in ("tokens_s", "prefill_ms"):
                        vals = [r[k] for r in t.values()]
                        a[k] = median(vals)
                        a["mad_" + k] = median(abs(x - a[k]) for x in vals)
                    a["speedup"] = (
                        median(r["ms_step"] for r in by_mode["none"].values())
                        / a["median_ms"]
                    )
                    a["utilization"] = (p + s) / cap(m, p + s) if m != "none" else ""
                output.append(a)
    save(path / "summary.csv", output)
    print(name, len(output) * 10, "validated")
    if trace:
        events = []
        for r in output:
            if r["mode"] != "growing" or not r["resized"]:
                continue
            p, j = int(r["prompt"]), int(r["step"])
            for m in modes:
                # Compare with nearby ordinary steps, excluding other geometric growth events.
                neighbors = [
                    k
                    for k in range(max(1, j - 3), min(j + 3, 34) + 1)
                    if cap("growing", p + k) == cap("growing", p + k - 1)
                ]
                diffs = []
                for rep in range(1, 11):
                    base = median(groups[p, 1, m, k][rep]["ms"] for k in neighbors)
                    diffs.append(groups[p, 1, m, j][rep]["ms"] - base)
                events.append(
                    dict(
                        prompt=p,
                        step=j,
                        mode=m,
                        position=p + j - 1,
                        positive=sum(d > 0 for d in diffs),
                        **stats(diffs),
                    )
                )
        save(path / "events.csv", events)


if __name__ == "__main__":
    hashes = {}
    for name in sys.argv[2] if len(sys.argv) > 2 else GRID:
        analyze(Path(sys.argv[1]), name, hashes)
