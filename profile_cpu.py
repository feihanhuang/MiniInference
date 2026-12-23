"""Collect CPU operator counts for the same 256+32 workload as suite A."""

import argparse
from pathlib import Path

import torch

from minillm.cache import KVCache


@torch.inference_mode()
def profile(dest):
    torch.set_num_threads(1)
    torch.manual_seed(43)
    data = torch.randn(2, 1, 8, 288, 32)
    dest.mkdir(parents=True)
    for mode in ("dynamic", "static", "growing"):

        def prefill():
            cache = KVCache(mode, 2048)
            cache.append(data[0, :, :, :256], data[1, :, :, :256], 0)
            return cache

        def replay(cache):
            for i in range(256, 288):
                cache.append(data[0, :, :, i : i + 1], data[1, :, :, i : i + 1], i)

        for _ in range(3):
            replay(prefill())
        cache = prefill()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            replay(cache)
        (dest / (mode + ".txt")).write_text(
            prof.key_averages().table(sort_by="self_cpu_time_total")
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/profile-local"))
    profile(p.parse_args().out)
