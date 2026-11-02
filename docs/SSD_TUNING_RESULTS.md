# SSD / expert-cache tuning results (Swift-Qwen3.8-Flash-Next RCO IQ3_XXS, RTX 4060 Ti 16 GB, 60 GB RAM)

Measured 2026-10-31 .. 2026-11-01 while evaluating InferSSD (wici-ai/inferssd), Avalon and LMCache against Strata.
Method: production config on port 8090 (or a copy on 8092 under `systemd-run -p MemoryMax=20G` for the SSD-bound
runs), four distinct 400-token prompts per setting, decode tok/s and expert-cache hit rate from the server log.
Run-to-run noise is about +-3 tok/s; only trends that repeat across settings are listed as findings.

## What shipped

| Change | Result |
|---|---|
| `--conversation-cache-mib 4096 --conversation-cache-slots 4` | returning ~18k-token prompt: first token 18.6 s -> 0.3-0.5 s (restore 45-53 ms, ~650 MB parked per conversation). Verified with two alternating conversations only. |
| Equal-size prefill chunks (see the row below: now off while the prompt cache is on) | cold ~18k prompts 1.5-1.8 s (8-10 %) faster |
| `--adapt-every 32` -> `1` | decode 38.1 -> 46.4 tok/s, expert hit 70 % -> 90 % (see sweep) |
| Equal-size prefill chunks **off** when the prompt cache is active (`STRATA_PREFILL_EQUAL=1` forces on) | they moved the 16,384-token periodic checkpoint: a request sharing an 18k prefix but ending differently found 0 cached tokens (17 s) instead of 16,384 (5.5 s). Cost: ~1.5 s on a cold 18k prompt. With a system prompt (root checkpoint) the shared part hits fully: 18 s -> 0.5 s. |
| `STRATA_PREFILL_STREAM_MIN=2048` (default 1024), config `env` | coding-agent session switch (2 sessions, shared 18k system prompt, ~1.4k new tokens/turn): 5.6 s -> 3.1 s per turn; 4096/8192 same. Not measured for tails of 3-4k tokens. |
| `expert_profile_save` (opt-in, learns from real requests) | enabled; gain not yet measured |

`--adapt-every` sweep (average of four prompts): 96 -> 32.7 tok/s / 60 %; 32 -> 38.1 / 70 %; 16 -> 40.8 / 77 %;
8 -> 41.0 / 83 %; 4 -> 43.1 / 87 %; 2 -> 44.2 / 90 %; 1 -> 46.4 / 90 %. A ~90k-token prompt still decodes at
39 tok/s (83.7 % hit) with `--adapt-every 1`, free RAM unchanged.

## What did not help (left at defaults)

- **io_uring batched reads** (`STRATA_IO_URING=1`, `docs/IO_URING_READER.md`): no gain, off by default. It covers only the
  prefetch reads (~25 % of reads); demand page faults dominate and the decode gate is closed under a memory cap.
- **`STRATA_IO_PF_GATE=0`** under the 20 GiB cap: 2-3x more NVMe bytes per token (22 vs 9 MiB) and ~30 % slower decode
  (43 vs 64 tok/s on the third short-prompt rep). With the ring reader as well: worse still. Keep the gate.
- `--expert-cache-per-layer`, `--vram-reserve-mib 400`, `--kv-resident 16384`: within noise.
- MTP depth `--spec` 3/5/6 and `--spec-min-p` 0.3/0.7 against 4/0.5: within noise (41-44 tok/s).

## Not adopted from the comparison

- **InferSSD** as an engine for this model: CPU-only experts, no prefetch hint for the 4-expert layout, unaligned rows,
  no MTP. Its io_uring reader and aligned expert pack ideas were ported/measured (above); its scheduler needs systemd/cgroup v2.
- **LMCache**: a KV daemon for vLLM/Dynamo; Strata's native conversation cache covers the same need in-process.
- **Avalon**: Strata already has its techniques; the equal-size prefill chunks were the one item missing.

## Open

- Per-rank prefetch hit rates under the cap (counters are in the branch, not yet read out).
- Rebuild the expert profile from real traffic (learned file: `expert-profile-learned.bin`), then compare the start-up hit rate.
- Conversation cache with more than two interleaved conversations and under memory pressure.
- `--slot-save-path` session files.
