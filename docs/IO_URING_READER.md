# io_uring batched reader for the file tier (experiment, off by default)

`STRATA_IO_URING=1` makes the expert prefetch worker and `copy_from_files` read an expert's uncached role
ranges in one io_uring batch (per-thread ring, depth 64, 1 MiB pieces; `STRATA_IO_URING_CHUNK_KB`) instead of one
blocking `pread` per range. Any failure falls back to the `pread` path. Code: `src/platform/ring_reader.cpp`.

The idea comes from InferSSD (Apache-2.0, github.com/wici-ai/inferssd), which reads experts in large batches
through io_uring.

## Result: no measurable benefit as shipped

Swift-Qwen3.8-Flash-Next RCO IQ3_XXS, RTX 4060 Ti 16 GB, Samsung 980 PRO, cgroup `MemoryMax=20G`, swap off, model
files evicted from the page cache before each run, `--mmap-experts` without `--resident-cpu-experts`, same binary
with and without the flag (greedy, 256 tokens, cold = first request).

| | no ring | ring |
|---|---|---|
| cold decode, 71-token prompt | 15.4 tok/s | 15.2 |
| cold decode, 1648-token prompt | 25.1 | 23.4 |
| cold average read | 186 KiB | 187 KiB |
| cold NVMe throughput | 1.02 GiB/s | 1.02 GiB/s |
| request 1 major faults | 29717 | 29329 |

`STRATA_COLD_OVERLAP=0` (CPU waits for explicit reads) was 30-40% slower than the default, with or without the ring.

## Why

- Of the 41 GB read in request 1, about 10 GB come from the prefetch workers; the rest are major page faults taken
  by the compute threads (about 29k), which this change does not touch.
- During a capped decode the gate is closed (`decode gate: cache room 0.42 of the experts`), so the explicit-read
  path, where the ring runs, is skipped. `STRATA_IO_PF_GATE=0` has not been tried.
- 228 of 273 experts read ahead in request 1 were never used; reading them faster does not help.

## Open questions

- `STRATA_IO_PF_GATE=0` with the ring, to force batched explicit reads during decode.
- Per-rank use statistics for the router look-ahead (InferSSD keeps predicted/novel/issued per rank), to narrow the
  read-ahead to ranks that pay.
- Not touched: the n-gram/PLE table reader (`direct_file.cpp`, O_DIRECT thread pool).

## Related changes on this branch

- Per-rank read-ahead accounting (log line `read-ahead used/read by rank`), from InferSSD's per-rank prefetch statistics.
- Equal-size prefill chunks on by default (`STRATA_PREFILL_EQUAL=0` turns it off), from Avalon's equal `-b/-ub`
  batches: +11% prefill on ~18k-token prompts (951/941 -> 1053/1059 tok/s, 2 runs each), decode unchanged.
  The chunk geometry changes the rounding, so the logits can differ in the last bits.
