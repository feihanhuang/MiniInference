# MiniInference

A lightweight PyTorch decoder for studying KV cache memory management on Apple Silicon.

[Technical report](REPORT.md) · [Measurement protocol](docs/protocol.md) · [Both runs](docs/replication.md) · [Reproduction](#reproduction)

## Key findings

On an Apple M5, caching sped up decoding by **6.53–7.51×** in the first run and **7.13–8.22×** in the second at a prompt length of 1,024 tokens. Both runs used the 5.5M-parameter decoder, batch size 1 and 32 replay steps.

At 256 tokens, Growing reduced logical history copies from 67.875 MiB to 2 MiB compared with Dynamic. The median latency difference was only 0.0024 ms per step in the first run and reversed direction in the second. **Fewer copies did not consistently predict lower latency.**

![Decode latency and throughput at six prompt lengths](results/study/figures/decode.png)

## Motivation

Reusing keys and values avoids repeated projection and attention work. Maintaining those tensors also consumes space and moves data. A simple decoder lets us change the allocation policy while holding attention, inputs and weights fixed.

## Research questions

1. How does the benefit of caching vary with context, batch and model size?
2. How much capacity and historical copying does each policy require?
3. When does reducing copies translate into lower latency?

## Architecture

Synthetic IDs → embedding → pre-norm decoder blocks → RMSNorm → vocabulary projection. Each block applies causal multi-head attention with adjacent-pair RoPE, then a SwiGLU feed-forward layer. Both sublayers use residual connections. Cached keys are rotated before storage. Each layer sees only its valid prefix. Timed paths project just the last hidden state. The weights are random and untrained.

| Component | Purpose |
|---|---|
| [minillm/model.py](minillm/model.py) | Configurable decoder and absolute position handling |
| [minillm/cache.py](minillm/cache.py) | Layer-local storage, counters and reset |
| [minillm/generate.py](minillm/generate.py) | Greedy ID demo |
| [benchmark.py](benchmark.py), [study.py](study.py) | Single runs and the A–F grid |
| [control.py](control.py), [cadence.py](cadence.py) | Matched capacity and synchronization experiments |
| [profile_cpu.py](profile_cpu.py) | CPU operator counts |
| [analyze.py](analyze.py), [plot.py](plot.py), [audit.py](audit.py) | Rebuild tables, render figures and validate the release |
| [test_model.py](test_model.py), [test_research.py](test_research.py) | Correctness suite |

## KV cache strategies

| CLI name | Update rule | Principal cost |
|---|---|---|
| none | Recompute the entire prefix | Repeated model work |
| dynamic | Concatenate K and V every step | Copy every previous entry |
| static | Reserve 2,048 slots up front | Unused capacity |
| growing | Start at 16 and double to fit | Occasional allocation and history transfer |

## Experimental setup

MacBook Air, Apple M5, 24 GiB unified memory, macOS 26.3.1, Python 3.12.13, PyTorch 2.16.0. Eager FP32, MPS fallback disabled, one PyTorch intra-op thread. The base model has 5,507,328 parameters. The larger variant has 24,648,192. Both have eight attention heads and a vocabulary of 4,096.

Three warmups precede 10 randomized rounds per case in A–F and 15 in G–H. The main timer synchronizes at phase boundaries. Separate traces synchronize every step. Fixed streams remove sampling variability. See the [protocol](docs/protocol.md) for hashes, timing boundaries and memory definitions.

## Decode latency by prompt length

First run on MPS, batch size 1 and 32 steps. Values are median milliseconds per batch step. [Trial data](results/study/A/raw.csv) and [dispersion](results/study/A/summary.csv).

| Prompt | Full prefix | Dynamic | Static | Growing |
|---:|---:|---:|---:|---:|
| 32 | 2.496 | 2.420 | 2.372 | 2.282 |
| 64 | 2.360 | 2.194 | 2.277 | 2.110 |
| 128 | 2.243 | 2.465 | 1.839 | 2.046 |
| 256 | 2.585 | 2.129 | 2.191 | 2.126 |
| 512 | 4.226 | 2.276 | 2.271 | 2.232 |
| 1024 | 14.727 | 2.255 | 2.069 | 1.962 |

At batch 8 and 256 prompt tokens, the three cached modes delivered 3,871–4,113 aggregate tokens/s. See [batch results](results/study/B/summary.csv).

### Replication

The table above preserves the first run. In the second run at 128 tokens Dynamic changed from 0.91× to 1.13×. At 1,024, Growing led in the first run and trailed the other cached paths in the second. [Both runs side by side](docs/replication.md) · [Second dataset](results/replication).

![Trial dispersion across two executions](docs/replication.png)

## Performance analysis

At 256 tokens, Static reserved 16 MiB and copied no history. Growing reserved 4 MiB and Dynamic retained 2.25 MiB. These are final buffer sizes. The copy counter tracks historical tensor payload and excludes new writes, temporary allocations and physical memory traffic. A [matched control](results/study/G/summary.csv) found a clearer cost when timing the expansion step alone. Dispatch, kernel scheduling, allocator reuse and model computation remain plausible contributors. The experiment does not isolate their individual shares.

![Capacity and logical historical copies](results/study/figures/memory.png)

## Reproduction

Run from the repository root. No model downloads, training or credentials are needed. For the measured Apple Silicon environment, use a fresh Python environment with uv.

~~~sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements-macos.txt -e .
python -m unittest -v
python audit.py results/study
./reproduce.sh results/replay
~~~

The script runs the tests, suites A–H, CPU profiling, analysis, plotting and validation serially. It requires MPS and a new output directory. Run it again with a different path to collect a second execution. The [first run](results/study) and [replication](results/replication) are archived separately.

For a CPU-only example, activate a Python environment in the repository root and run

~~~sh
uv pip install -e .
python benchmark.py --device cpu --warmups 3 --repeats 10 --out results/cpu-example
python -m minillm.generate --device cpu --strategy growing
~~~

To validate the archived replication, compare the two runs and regenerate the figures from the summary tables, use the following commands. Plotting replaces derived images only.

~~~sh
python audit.py results/replication
python compare.py results/study results/replication
python plot.py results/study
python plot.py results/replication
python plot_replication.py results/study results/replication docs/replication
~~~

The earlier [Linux CPU pilot](results/reference), [CPU operator profiles](results/profile) and [MPS pilot](results/mps) used eight replay steps. Only suite F provides the same-machine CPU comparison.

## Limitations

One machine, one seeded stream per shape, small models, short replays and no production scheduler. Measurements include Python overhead and device waits. Allocator snapshots cannot establish peak memory or DRAM traffic. No thermal stabilization or clock locking was enforced. Repeated blocks show run-to-run variability.

## Future work

Repeat on separate days with multiple streams. Sweep the static limit and growth factor. Capture Metal traces around expansion, evaluate fused attention, then test mixed request lengths and paged storage.

## References

* [LLaMA](https://arxiv.org/abs/2302.13971) for decoder design.
* [RoFormer](https://arxiv.org/abs/2104.09864) for rotary positions.
* [PagedAttention](https://arxiv.org/abs/2309.06180) for serving-scale memory management. This implementation uses contiguous buffers.
* [PyTorch MPS API](https://docs.pytorch.org/docs/stable/mps.html) for synchronization and memory counters.

## License

[MIT](LICENSE)

## Development note

AI coding tools were used extensively for implementation, experimentation, and documentation.
