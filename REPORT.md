# What does a smaller KV copy budget buy on Apple Silicon?

A local FP32 inference study on a MacBook Air with an Apple M5 and 24 GiB of unified memory.

## Summary

Caching changed the cost of a 1,024-token workload much more than changing the allocation policy did. The 5.5M decoder took 14.727 ms per step with full-prefix recomputation and 1.962–2.255 ms with caching. At 256 tokens, reducing logical copies by a factor of 33.94 between Dynamic and Growing coincided with a median difference of only 0.0024 ms per step. A controlled expansion experiment found a measurable one-step cost in some cases. A short-lived event can have little influence on a 32-step average.

The main tables below retain the first execution. A second complete run in a fresh Python environment is reported separately in [Replication](#replication). Both used the same computer and seed schedule.

## Design and validation

The [protocol](docs/protocol.md) specifies timings and data fields. Each block uses the same seeded weights within a model size and prefixes of the same random streams. We report wall time for eager execution with an evaluation-mode model, inference mode, no MPS CPU fallback and one intra-op thread. The small model has four blocks of width 256 and feed-forward width 768. The larger has six blocks of width 512 and feed-forward width 1,536.

| Suite | Independent settings | Observation per raw row | Rows |
|---|---|---|---:|
| [A](results/study/A/summary.csv) | Six lengths, batch 1 | 32-step trial | 240 |
| [B](results/study/B/summary.csv) | Four batches, prompt 256 | 32-step trial | 160 |
| [C](results/study/C/events.csv) | Twelve prompts near four boundaries | Synchronized model step | 12,240 |
| [D](results/study/D/events.csv) | C plus 64 and 1,024 | Synchronized layer append | 14,280 |
| [E](results/study/E/summary.csv) | Larger model, 32 / 256 / 1,024 | 32-step trial | 120 |
| [F](results/study/F/summary.csv) | M5 CPU, 32 / 256 / 512 | 32-step trial | 120 |
| [G](results/study/G/summary.csv) | Capacity intervention, two scopes and lengths | First append | 120 |
| [H](results/study/H/summary.csv) | Replay length and synchronization | Single step or 32-step mean | 45 |

Eleven tests passed locally, including a direct CPU–MPS comparison. In A, B, C, E and F, the largest recorded absolute error against a same-device full pass was 2.265 × 10⁻⁶. Each of these five suites checks full-position logits and last-only replay against its own reference at absolute and relative tolerances of 10⁻⁴. D checks exact K/V contents. Correctness on these inputs does not establish numerical equivalence for every configuration.

## 1. Workload sensitivity

The [main table](README.md#decode-latency-by-prompt-length) reports absolute medians. Below, speedup is the ratio of medians against full-prefix replay within A. Values below one mean slower decoding.

| Prompt tokens | Dynamic | Static | Growing |
|---:|---:|---:|---:|
| 32 | 1.03× | 1.05× | 1.09× |
| 64 | 1.08× | 1.04× | 1.12× |
| 128 | 0.91× | 1.22× | 1.10× |
| 256 | 1.21× | 1.18× | 1.22× |
| 512 | 1.86× | 1.86× | 1.89× |
| 1024 | 6.53× | 7.12× | 7.51× |

![Speedup and prefill](results/study/figures/speedup.png)

At 128, Dynamic took 2.465 ± 0.355 ms and full-prefix replay took 2.243 ± 0.360 ms (median ± MAD). The difference is small relative to dispersion. At 1,024, prefill still took 14.09–14.78 ms across all modes. Prefill processes the whole prompt in every path. Decode speedup does not apply to the entire request.

Full-prefix attention materializes a square score matrix each step. Cached attention evaluates one query against the valid keys, and avoids recomputing feed-forward activations for earlier tokens. The remaining attention still reads a growing prefix. The observed near-flat cached latency over this range does not imply constant-time decoding.

### Batch size

![Batch scaling](results/study/figures/batch.png)

For Growing in B, aggregate throughput increased from 543 to 4,113 tokens/s from batch 1 to 8. Median batch-step time changed from 1.840 to 1.945 ms. At batch 8 full-prefix replay took 14.028 ms. The larger throughput counts eight sequences per step. It does not represent a single user's generation rate. Growing reserved 4, 8, 16 and 32 MiB as batch doubled. At batch 8 Dynamic retained 18 MiB and Static reserved 128 MiB.

A and B deliberately share a 256-token, batch-one case. Growing measured 2.126 ms in A and 1.840 ms in B despite identical input and weight digests. Both results are retained. This between-block variation is larger than several within-block differences between policies.

### Scale and same-machine CPU

For the 24,648,192-parameter model, speedups ranged from 1.05–1.12× at 32, 2.34–2.51× at 256 and 15.26–15.76× at 1,024. At the latter length, recomputation took 34.465 ms and caching took 2.186–2.258 ms. Width, depth, head dimension and KV bytes change together. This is a model comparison and cannot isolate parameter count alone.

Single-thread M5 CPU results in F, ms per step, use the same small weights and FP32 inputs as A.

| Prompt | Full prefix | Dynamic | Static | Growing |
|---:|---:|---:|---:|---:|
| 32 | 1.305 | 0.521 | 0.519 | 0.509 |
| 256 | 7.104 | 0.612 | 0.565 | 0.566 |
| 512 | 20.505 | 0.709 | 0.646 | 0.637 |

At 512, CPU Growing took 0.637 ms versus MPS 2.232 ms, while full prefix took 20.505 versus 4.226 ms. The relative ordering depends on workload. A CPU advantage for tiny cached steps is compatible with accelerator submission overhead, but these timings do not measure submission directly. The v1 Linux pilot has no role in this comparison.

## 2. Space, copying and append costs

The base decoder retains 8,192 bytes per batch-one position. At P = 256 and S = 32 the final prefix has 288 positions, or 2.25 MiB active.

| Policy | Final MiB | Used fraction | History MiB | Median ± MAD, ms |
|---|---:|---:|---:|---:|
| Dynamic | 2.25 | 100% | 67.875 | 2.129 ± 0.105 |
| Static | 16 | 14.06% | 0 | 2.191 ± 0.128 |
| Growing | 4 | 56.25% | 2 | 2.126 ± 0.193 |

Dynamic copies 256 through 287 positions in succession. Growing moves 256 positions once, leaving 224 spare slots. At 1,024, doubling immediately reserves all 2,048 slots, matching Static. Growing offers no final capacity saving there.

In the separate [A snapshots](results/study/A/environment.json) at 1,024, subtracting the 22,299,904-byte no-cache live counter leaves 14,057,472 bytes for Dynamic and 16,777,216 for each other cached policy. The logical Dynamic buffer is only 8,650,752 bytes. The live counter cannot be treated as a direct KV size measurement. Driver allocation was 1,200,291,840 bytes in all four snapshots. This cannot reveal transient peaks during expansion.

![Layer appends and model utilization](results/study/figures/updates.png)

At 1,024, D measured first-append medians of 0.254 ms Dynamic, 0.201 ms Static and 0.237 ms Growing. One step later Growing took 0.205 ms. These durations include synchronization. In the [CPU trace](results/study/profile), 32 one-layer appends issued 64 cat calls for Dynamic, 64 copy_ calls for Static and 66 copy_ calls for Growing. The extra pair matches one history move. CPU operator counts cannot identify MPS kernel counts or actual memory bandwidth.

## 3. Expansion events and the latency question

The 34-step C window reaches two expansions for P = 31 and 32. At P = 31, steps 2 and 34 grow 32 → 64 → 128, copying 0.25 and 0.5 MiB across four layers. At P = 32 those events occur at steps 1 and 33. P = 33 reaches its first expansion at step 32. For each larger boundary N, N−1 grows at step 2, N at step 1, and N+1 has no expansion within the window.

![Synchronized boundary traces](results/study/figures/boundary.png)

Ten of eleven Growing event positions in C had a positive median difference versus nearby ordinary steps. At P = 255 the difference was −0.049 ms. At P = 256 it was +0.415 ms, positive in 10/10 trials. At P = 512, Growing rose by 0.228 ms and Static also rose by 0.206 ms at the same first step. The largest Growing difference, +0.832 ms at the final step for P = 31, had MAD 1.130 ms. Treating every first-step or endpoint fluctuation as a growth penalty would overstate the evidence.

### Matched reserve control

G changes the initial capacity of Growing while keeping the final capacity, inputs and update code fixed. Entries are paired differences (resize minus reserve) with the inclusive interquartile interval in milliseconds.

| Prompt | Scope | Median [Q1, Q3] | Positive pairs |
|---:|---|---:|---:|
| 512 | One layer | 0.020 [0.009, 0.032] | 12/15 |
| 512 | Full model | 0.051 [−0.036, 0.074] | 10/15 |
| 1024 | One layer | 0.028 [0.015, 0.043] | 15/15 |
| 1024 | Full model | 0.098 [0.047, 0.169] | 13/15 |

The 1,024-token comparison supports a local cost of expanding on demand. It combines allocation, copying and effects of the prior layout. If a 0.098 ms event occurred only once and every other step were identical, it would contribute roughly 0.003 ms to a 32-step average. That arithmetic illustrates dilution. It is not an estimate of the causal contribution in A.

### Timing sensitivity

G's 1,024-token resize arm took 1.015 ms for one model step, well below A's 1.962 ms Growing average. H probed this discrepancy. In H, a single step took 1.953 ms, the 32-step phase mean was 2.017 ms and the per-step synchronized mean was 2.071 ms. The median paired synchronization difference was +0.138 ms (quartiles +0.016 to +0.243). The one-step result did not reproduce G's absolute timing. Synchronization cadence alone does not explain the discrepancy. Differences in process state, input layout, allocator reuse or device frequency remain unresolved.

## Replication

A clean installation and the one-command pipeline reproduced all eight suites. Each run has 27,325 raw records. The [side-by-side tables](docs/replication.md) compare all shared cases. Input and parameter digests and every non-timing raw field matched. The same logit error bound held in both runs. The replication used the same ordering and data, so it checks execution variability rather than generalization to new streams.

![Comparison across runs](docs/replication.png)

* At 1,024, A gave 7.13–8.22× in the second run. Growing went from the lowest cached median to the highest. Static and Dynamic were separated by only about 0.0011 ms in the second run. At 128, Dynamic changed from 0.91× to 1.13×.
* At 256, Dynamic and Growing took 1.811 and 1.846 ms in the second run. Their copy counts were unchanged. The difference changed sign. At batch 8, all cached modes reached at least 6.9× the full-prefix decode speed in the replication.
* The second run of E measured 13.12–14.37× at 1,024. The larger model again benefited more from caching than the base model at this length.
* C recorded positive median event differences at all 11 Growing expansion positions in the replication. G's paired full-model difference at 1,024 remained positive (+0.044 ms), but the 512 result reversed (−0.023 ms). At 1,024 the layer-only paired median fell from +0.028 to +0.008 ms. These changes limit claims about the magnitude of an expansion penalty.
* H's paired synchronization difference was +0.168 ms. The gap between the single-step arms of G and H persisted (0.963 versus 2.059 ms). The two protocols differ in setup and process history. The current data cannot identify the cause.

## Interpretation and limits

Avoiding recomputation produces the clearest benefit at long contexts. Memory policy changes how much history moves and when. The common work includes Python dispatch, kernel launches, projections, attention reads and feed-forward computation. None of the measurements separately time those components on MPS. The cache microbenchmark also pays a barrier per operation. Dividing D by A would give a misleading overhead fraction.

This is a single-device, single-stream-per-shape experiment with ten or fifteen trials, no frequency control, synthetic inputs and no serving scheduler. No peak or P99 claims are made. The next discriminating experiment would interleave several independent processes over multiple sessions and collect Metal traces, separating allocation, submission and execution around matched expansion steps.

See the [references](README.md#references) for background.
