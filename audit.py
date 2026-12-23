"""Recompute derived tables in a temporary directory and check the shipped files."""

import csv
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

import cadence
import control
from analyze import analyze
from study import GRID, digest


def audit(root):
    hashes = {}
    gen = torch.Generator().manual_seed(43)
    ids = torch.randint(4096, (8, 2048), generator=gen)
    kv = torch.randn(2, 1, 8, 2048, 32, generator=gen)
    total = 0
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        for n in "ABCDEFGH":
            src = root / n
            dest = tmp / n
            dest.mkdir()
            meta = json.loads((src / "environment.json").read_text())
            for f in ["environment.json", "raw.csv"]:
                shutil.copyfile(src / f, dest / f)
            with (src / "raw.csv").open() as f:
                total += sum(1 for _ in csv.DictReader(f))
            if n in GRID:
                analyze(tmp, n, hashes)
                for c in meta["cases"]:
                    end = c["prompt"] + c["steps"]
                    expected = (
                        kv[:, :, :, :end] if n == "D" else ids[: c["batch"], :end]
                    )
                    assert c["input_sha256"] == digest(expected)
            else:
                assert meta["weight_sha256"] == hashes[5507328]
                assert meta["mps_fallback"] == "0" and meta["repeats"] == 15
                if n == "G":
                    for c in meta["cases"]:
                        end = c["prompt"] + 1
                        assert c["tokens"] == digest(ids[:1, :end]) and c[
                            "kv"
                        ] == digest(kv[:, :, :, :end])
                    control.summarize(dest)
                else:
                    assert meta["input_sha256"] == hashes[1024, 1, 32]
                    cadence.summarize(dest)
            for table in dest.glob("*.csv"):
                if table.name != "raw.csv":
                    assert table.read_text() == (src / table.name).read_text(), table
    for name in ("batch", "boundary", "decode", "memory", "speedup", "updates"):
        stem = root / "figures" / name
        with Image.open(stem.with_suffix(".png")) as im:
            assert im.width >= 3000
            im.verify()
        assert stem.with_suffix(".pdf").read_bytes().rstrip().endswith(b"%%EOF")
    print(total, "raw rows. Input hashes, summaries and figure files checked.")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
