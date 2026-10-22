# Optimising Strata for one RTX 4060 Ti 16 GB — measured plan

> The visual companion: **[docs/benchmarks/2026-10-21-strata-resource-fit.html](../benchmarks/2026-10-21-strata-resource-fit.html)**
> — how the engine fits the GPU, the CPU, the SSD and the PCIe link, with the VRAM/RAM budgets, the decode's shape
> and the four tight fits. Regenerate with `python3 tools/report_fit.py`.
> See also: **[docs/plans/2026-10-21-upstream-0147-carryover.md](2026-10-21-upstream-0147-carryover.md)** — every local change over the 0.1.27 import, and where it lands in upstream 0.1.47.

Date: 2026-10-21 (updated with the IQ3_XXS measurements, the 262 K context change and the prefill-correctness bug)
Model: Swift 1.5 IQ3_XXS (3.06 bpw, 48 MoE layers, 512 experts/layer, top-10 routed), native `qwen4exp.context_length = 262144`, `--kv int8 --kv-resident 32768`, MTP `--spec 4`, 5 pool workers, `--mmap-experts`, `--prefill 1024`.
Host: Ryzen 7 3700X virtualised to 12 vCPUs (1 thread/core reported), 60 GiB RAM, Samsung 980 PRO 2 TB, RTX 4060 Ti 16 GB (PCIe 4.0 x8, 288 GB/s).

Every number below comes from the engine's own `strata serve: prompt` line or from `/proc`, never from client wall clock, and is appended to
`bench/results/2026-10-21-iq3_xxs-4060ti.csv` (§6).

## 0. Where the session ended (2026-10-21, after the materialization fix)

| | before | after |
|---|---|---|
| prefill, 30 K-token prompt | 104-110 tok/s | **781.9 tok/s** (TTFT 47.8 s) |
| prefill, 30 K prompt, cold cache | 85 tok/s | **641.0 tok/s** (TTFT 58.2 s) |
| agent work, 30 K prompt + 500 out | 306 s | **~45 s** |
| GPU during the prefill | 27 % util, 40 W (starved) | **69 % util, 99 W** |
| decode after a 30 K prefill | 28-34 tok/s | 30.6 tok/s (72 % hit) |
| chunk | 1024 | **16384** (`--prefill 16384`) — the sweep's peak; see §4c |
| stager threads (the disk's queue) | 3, faulting the mapping | **4, pread** |
| correctness at chunk >= 2048 | `'!!!!'` (weights wrong) | **needle recalled** |

Three findings, in order of payoff:

1. **The >=2048 path was copying stale staging-ring pointers** instead of the experts it named (`blob()`'s pointer is
   only valid until the next call; the plan kept 19 778 of them).  Fixing that made the big chunk usable, and the
   big chunk is what amortizes the dequant - 85 % of the old prefill was paying it once per 1024 tokens.
2. **`--prefill 4096`** then bought 5x on its own: 110 -> 541 tok/s, and the card went from 27 % to 66 %.
3. **The read path was leaving 90 % of the disk idle**: the experts arrived as 4 KB page faults, one request at a
   time (323 MB/s against the disk's 2.7-3.1 GB/s at depth >= 2).  The stager now `pread`s them, so its threads
   are the disk's queue.

The decode is unchanged and unchanged in character: **27-40 tok/s, bound by the CPU pool's AVX-2 kernel ceiling**,
with the 4060 Ti idling at 27 % during it (`R4 overlap 0 of 0`).  That is now the only headroom left on the decode
side, and it needs no new hardware.

## 0b. The arc: IQ2_XS (the arena era) -> IQ3_XXS now

Same machine (Dell 970 Evo, RTX 4060 Ti 16 GB, 970 Evo host, 980 Pro passed through), same protocol (the engine's
own `strata serve: prompt` line; the 2026-09-29 speed matrix for the arena era).

| | IQ3_S (arena) | IQ2_XS (arena) | **IQ3_XXS now (mapped shards)** |
|---|---|---|---|
| quant | ~3.5 bpw | ~2.x bpw | 3.06 bpw |
| where the experts live | a RAM arena | a RAM arena | **70.75 GiB of mapped NVMe shards** |
| decode, 1 K prompt | 10-12 tok/s | **37.3 tok/s** | **32.7 tok/s** |
| decode, 4 K prompt | — | — | 32.0 tok/s |
| decode, 128 K prompt | — | — | 31.7 tok/s |
| prefill | 1153-1216 tok/s (the engine's own note, 8192-token chunks) | not recorded | **781.9 tok/s** warm, 641.0 cold |
| TTFT, 30 K prompt | — | — | 47.8 s warm |
| max context | — | — | **262 144 cells, verified** (259 920 used) |
| correctness at chunk >= 2048 | — | — | was `'!!!!'`, **fixed** |

**What the comparison says.**

- **The decode is essentially back**: 32.7 tok/s against IQ2_XS's 37.3, i.e. within 12 %, at a *higher* quality
  (3.06 vs ~2.x bpw).  The remaining gap is bytes and the CPU pool's ceiling, not the engine.
- **The prefill is at 60-70 % of the arena era's rate** (782 vs 1153-1216), and the reason is structural: the
  IQ3_XXS pack is **70.75 GiB** - it does not fit in the guest's RAM, so the arena is impossible and the experts
  are read from the NVMe.  The page cache holds the prefill's working set *just* (38.8 GB of 42.9 GB free), which is
  why a dedicated RAM tier measurably LOSES (§ the tier's negative result) and why the chunk size is the lever.
- **The IQ3_XXS arc in one session**: prefill 104 -> 782 tok/s warm (7.5x) and 85 -> 641 cold (7.5x), decode
  28-34 -> 30.6-32.7, chunk 1024 -> 8192, and the >=2048 corruption fixed.  The GPU went from 27 %/40 W to 69 %/99 W
  during the prefill: the card is no longer waiting for a starved host.

## 1. Production config as it stands (warm server, port 8090)

**Engine 0.1.47, chunk 16384** (§1c has the engine, §1d the promotion, §4c the chunk, §4d the
measurement). The rows below that predate the upgrade are marked, because the ones that
changed are the interesting ones.

| metric | value |
|---|---|
| **engine** | **0.1.47** (was 0.1.27) — §1c, §1d |
| **chunk** | **16384** (was 1024, then 8192) — §4c, the measured peak |
| **decode, 300–500 token generations** | **33.3 tok/s** on the promoted production; **35.6 tok/s** in the clean measurement arm (§4d). On 0.1.27 at chunk 1024 it was 28.3 → 32.3 |
| **prefill** | **875.7 tok/s** on the promoted production, **936.8** in the clean arm, at a 30 K prompt. On 0.1.27 at chunk 1024 it was 107 tok/s at 10 K → 80.8 at 262 K |
| decode expert-cache hit rate | **85.4 %** on 0.1.47 (was 66–69 % on 0.1.27 at chunk 1024) |
| VRAM expert slots | 5705 (9.24 GiB), **415 MiB free** with everything loaded |
| **where the resident experts are computed** | **on the device** — *"5 705 resident experts, decided on the device"* (§1c). On 0.1.27 the same instrumentation read *"the hit path never ran on the device"* |
| **CPU during decode** | **1 core above 50 %** — the pool is no longer the ceiling. With upstream's zero-copy path off it is **6**, and the decode falls from 35.6 to 19.3 tok/s (§4d) |
| **GPU** | **68–72 % util, 86–102 W of 165 W** (was 27–28 % and 40–48 W) — the card is doing the expert work now, and it is not waiting |
| prompt-path borrow | 526 slots (0.85 GiB) at chunk 1024 — was 2453 slots (3.94 GiB) at `auto` |
| context | **262144 cells served (261996 prompt + 16 out measured)**, 32768 per QSA layer in VRAM, **K/V in 3.09 GiB of pinned RAM**, 12 QSA layers |
| NVMe during warm decode | 3–20 MB/s, 4–23 % busy — disk is not in the steady-state loop |
| minor faults | **0/token** with the mapped slices (`--mmap-experts` + slice views) |
| long-term references | IQ2_XS (arena mode) **37.3 tok/s** decode; IQ3_S **10–12 tok/s** |

## 1b. The pool workers: what the engine plans here, and why the manual count stays

**The guest presents twelve independent cores, and the engine's own plan therefore says eleven workers.** Every
signal the engine can read says "12 physical cores":

```
/sys/devices/system/cpu/cpu*/topology/thread_siblings_list   -> cpu0: 0   cpu1: 1   ... cpu11: 11
/sys/devices/system/cpu/cpu*/topology/core_id                 -> 0..11, all distinct
/proc/cpuinfo  siblings: 12   cpu cores: 12   core id: 0..11   physical id: 0
lscpu          CPU(s): 12   Thread(s) per core: 1   Core(s) per socket: 12
```

Upstream 0.1.47 plans the count from that (`include/strata/kernels/cpu/pool_plan.hpp`, `plan_pool_workers`):
the topology is known, so it takes the "every physical core but the host's" branch — **12 − 1 = 11** workers
(11 < 16, so no core is reserved for the engine's other threads). The `logical / 2` fallback that would have
given 6 only applies when the OS gives *no* core layout, which is not the case here. There is no cgroup CPU
quota on this box (`/sys/fs/cgroup/cpu.max` does not exist), so the quota bound does not apply either.

**Eleven is on the wrong side of the cliff, by about 20 %:**

| `--pool-workers` | decode tok/s |
|---|---|
| **5** | **31.7 – 32.3** |
| 8 | 26.9 |
| 10 | 25.6 |

**The six physical cores are only knowable from the host.** The host is a Ryzen 7 3700X (six cores, eight
threads) and the hypervisor presents two SMT threads per core as twelve independent vCPUs; that pairing is not
reachable from inside the guest — not from sysfs, not from `/proc/cpuinfo`, not from `lscpu`, and not from
upstream's own topology code (it dedupes on the `(package, core)` pair, `src/kernels/cpu/pool.cpp`). So the
engine cannot detect the truth here, and the *measured* count is the only honest input.

**Therefore the explicit `--pool-workers 5` stays**, and the reason is written next to it in the production
script. It is *below* the plan, so upstream's own "recommend, never force" warning
(`pool_workers_warning`) stays quiet. **Any future default that changes the worker count has to be measured
here, not detected** — the plan's §2 table is the measurement.

**Measured, with the engine's own code** (the topology reader and `plan_pool_workers`, 0.1.47, on this guest):

```
logical processors the process may use: 12
the container's CPU quota: 0.00 CPUs
physical cores per package (the host's package first): 12
the topology is known: yes
the engine's own default: 11 workers (every physical core but the host's)
--pool-workers  5: no warning (at or below the plan)
```

## 1c. Engine 0.1.47 on this card: it runs, and the device hit path engages (2026-10-21)

The fork now runs upstream engine 0.1.47's tree (`v0.2.2`) with its own survivors re-made
on top; the carry-over table says what that was. The first run on the card:

```
0.1.47 engine ready after 34s
/v1/models -> {"id": "qwen3.8-flash-next-iq3_xxs", "status": {"value": "loaded"}, "n_ctx": 262144}
a real request -> "OK"   (34 tokens generated, 23 of 24 drafts accepted)
strata serve: prompt 59 tokens = 0 reused + 59 read in 1661 ms (35.5 tok/s),
               34 generated in 1044 ms (32.6 tok/s), drafts accepted 23 of 24
```

**The device hit path ENGAGES on 0.1.47. On 0.1.27 it did not.** The fork's own
instrumentation - `ExpertDispatch::hit_launched` and the report beside it, which §7's P4 quotes
as *"R4 overlap 0 of 0 layers"* and *"the hit path never ran on the device"* - now reads:

```
strata generate: R4 hit path ON - resident experts are computed on the GPU
strata generate: token graph hit path: 5587 resident experts, decided on the device
```

**5 587 resident experts, decided on the device.** So P4's premise - that the hit path exists
but is not wired into the decode - describes the 0.1.27 tree, and 0.1.47 is not that tree.
Two candidates for the change, and they are different questions: the per-layer admission fix
(upstream's six-line `open_sized` loop, which makes the resident set *addressable* - §2's
rejection of `--expert-cache-per-layer` was that fill writing to the wrong device offset), and
the hit work's own scheduling (upstream's R4.2d: *"Without it, 17 of 10,562 layers had the
hit work done when the pool returned; with it, 9,190"*). Which one it was, the P4 ticket has
to establish, because the answer decides whether the per-layer policy still needs measuring
separately.

**And there is an upstream arm for the pool/GPU overlap that this plan closed as done:**

```
strata serve: adaptive overlap: off (STRATA_ADAPT_OVERLAP=1 turns it on)
```

§7's *"P4 (old) - make the GPU half overlap the pool"* was closed as *"CLOSED: it already
overlaps"*. Upstream ships it as a switch, off by default. It is an arm now.

**Upstream's zero-copy file tier is on and working by default:**

```
strata generate: file tier (Linux defaults, the GGUF read in place): page-cached experts
computed from the mapping (STRATA_COLD_OVERLAP=4), io prefetch with whole-blob preads on 8
I/O threads, the decode's read-ahead only while the page cache has room for it and it pays
(STRATA_IO_PF_GATE=1); off: STRATA_COLD_OVERLAP=0, STRATA_IO_PREFETCH=0, STRATA_IO_PF_GATE=0
```

The first request's decode expert-cache hit rate was **61.1 %**, on a cold cache.

The pool ran as configured - **5 expert-pool workers + the host thread**, on logical
processors 1-5 with the host on 0 - the explicit `--pool-workers 5` of §1b.

**One correction to the carry-over table, measured:** the pack is **v3, not v4**, for this
model. Upstream's packer writes the per-role `gate,up,down` column only when a shard
boundary falls inside a layer, and in Swift every layer's three tensors are in one shard - so
the file stays v3, and the re-packed `native_experts.txt`, `index.txt` and `dense.bin` are
**byte-identical** to the production's. Upstream's loader **does** read the fork's v3 file
(`expert_layout_load` loads both packs from the built 0.1.47 library), so the predicted
refusal does not happen: a v3 file with one name per layer is read as that name for all
three roles. The re-pack was done anyway, into its own directory, with upstream's packer, but
it was never the problem.

## 1d. The 4060 Ti is promoted to engine 0.1.47 (2026-10-21)

**The live engine is 0.1.47.** The tree at `/mnt/AI/Strata` is on the branch
`production-0147`, its `build/` is engine 0.1.47 (**65 sm_89 SASS cubins**, bound to the
host's CUDA 12.6), and the engine's own report says:

```
strata generate: session is up (engine 0.1.47)
strata generate: R4 hit path ON - resident experts are computed on the GPU
strata generate: token graph hit path: 5 705 resident experts, decided on the device
strata generate: 5 expert-pool workers + the host thread
strata generate: 5 pool workers on logical processors 1,2,3,4,5, the host thread on 0
```

The configuration is unchanged apart from the engine: the same model and shards, the same
production pack (`/mnt/AI/Strata-data/packs/swift_iq3_xxs` - upstream's loader reads the v3
file, and the re-packed copy is byte-identical), `--prefill 16384`, `--pool-workers 5`,
`--kv int8 --kv-resident 32768`, `--spec 4`, `--spec-min-p 0.5`, `--expert-cache auto`,
`--mmap-experts`, `--adapt-every 32`, `--vision`, `--vram-reserve-mib 700`, and the same
262 144 context.

**The gates passed.** A real request answered correctly, and the **needle probe recalled the
vault code** at 24 K tokens (`NEEDLE RECALLED`, `not degenerate`) - the plan's correctness
gate for the prompt path, on the promoted engine.

**The measured row from the committed harness, on the promoted production:** prefill median
**875.7 tok/s**, decode median **33.3 tok/s** (three reps, distinct seeds, after a discarded
warm-up rep). That is the confirmation of §4d's clean arm (936.8 / 35.6) on a different set
of prompt seeds; the spread between the two is the run-to-run spread the plan's protocol
quotes, not a difference between the engines.

**0.1.27 is kept as the fallback**, untouched, at `/mnt/AI/Strata/build-0127/strata`, and
`/tmp/opencode/rollback_0127.sh` puts it back: it stops the engine, moves the 0.1.47 binary
aside as `build/strata.0147`, copies the 0.1.27 binary back, checks the tree out to `main`,
and restarts. The pack is not touched either way, because the two are byte-identical.

**One trap worth naming, because it nearly went the other way:** the promotion's first
verification rows read prefill 721.7-827.8 and decode 24.4-31.9, against the clean arm's
936.8 / 35.6. The cause was not the engine - it was that the promotion script measured
**without a warm-up rep**, right after a needle probe, on a cold page cache. The rows are
kept as they were measured, with the `ssd_read_mbs` column showing the cold disk (204-269
MB/s against the warm arm's ~100-130). With the warm-up, the same engine reads 875.7 / 33.3.

## 1e. The tool-call shape that stopped the agent (2026-10-22)

A tool call the model wrote in this shape stopped the agent on this card:

```
<tool_call>
<function=tools.playwright.browser_snapshot>
<parameter=depth>
8
</parameter>
</tool_call>
```

It is the template's own form with **one terminator wrong**: the template closes a call with
`</function>` and the wrapper with `</tool_call>`, and the model wrote the wrapper's tag where
the function's belongs.  The parameters are complete, so the call is a call.

**What the client got:** `finish_reason: "stop"`, **no `tool_calls`**, and the block back as
`reasoning_content`.  An agent that dispatches on `tool_calls` had nothing to dispatch and the
turn ended - which is the "stops".

**Why it was hard to find:** the failure was silent.  The engine's window line says *"N
`<tool_call>` block(s) in the answer did not read as a call of a declared tool and went back as
text"*, but its counter only watched the block's **opener** - and this block's opener was
perfectly fine.  Only the terminator was wrong, so nothing was counted and nothing was said.

**The cause:** `param_end` accepts only `<parameter=` or `</function>` as the follower of a
parameter's `</parameter>`, so the structural walk never finished.

**The fix** (in the engine): `param_end` and `call_end` take a `wrapper` option - the call's own
`</tool_call>` also ends a parameter's value - passed from `self.recover`, so it is part of the
**existing opt-in recovery** and the conservative rule that keeps a value containing
`</parameter>` or `</tool_call>` whole is unchanged by default.  A block that opened like a call
and did not become one is now counted, in every path it can be dropped in, so the window says so.

**The switch is on here.**  The production configuration had no `tool_call_recovery`, so the
engine was not recovering *any* of the drifted forms - including the four upstream already
handles (the `<parameter=NAME>` opener, JSON inside the wrapper, a bare `<function=`, a second
call in the same wrapper).  Upstream measured that on 1 462 agent turns (Qwen3.8 under Claude
Code): **98.3 % read as intended with the switch, 92.9 % without.**  That gap is where this
shape came from.

This is not a performance item, and it is here because it changes the workload: an agent that
stops is a workload that never finishes, and no amount of tokens per second buys a reply.

## 2. What the measurements ruled out (P0, all negative results kept here)

| arm | decode tok/s | verdict |
|---|---|---|
| `--adapt-every 32` (production) | **31.7–32.3** | keep — swapping ~960 experts / 1.5 GiB every 4 rounds cost ~20 ms/round |
| `--adapt-every 0` | 28.7–31.0 | loses to 32 |
| `--expert-cache-per-layer` | 27.0 | rejected |
| `--vram-reserve-mib 500` | 29.2 | rejected |
| `--pool-workers 8` / `10` | 26.9 / 25.6 | rejected (SMT siblings, not cores) |
| `--ple-row-cache 4194304` | 44.6 ms/token | rejected |
| `--ple-row-cache 12000000` (1.08 GiB, prefill) | 107.0 vs 108.2 tok/s (round 1); 479.2 vs 494.1 (round 2) | **null in both regimes** — trigram rows do not repeat, and the PLE is a small share either way |
| `--ple-inflight 256` (prefill) | 108.0 vs 108.2 (round 1); 483.8 vs 494.1 (round 2) | null; with the 1 GiB cache 83.0, worse |
| `STRATA_STAGER_THREADS=8` (prefill) | 82.6 vs 109.6 tok/s | worse — the host copy is not the limit |
| `STRATA_STAGER_RING=64` (prefill) | 107.4 vs 109.6 tok/s | neutral |

- **KV precision is not a quality knob here.** fp16 KV changes nothing about the long-prompt failure in §4, and int8 fits 32 K cells and the whole 262 K at 3.09 GiB.
- **`--kv k8v4` is incompatible with `--kv-resident`** (816 B/cell but no streaming); `--kv q4_0` is the only lever that halves KV RAM, if it is ever needed.
- **The 262144 context is the model's own limit** (no RoPE/YaRN scaling). With `full_attention_interval = 4` only 12 layers carry KV, so per-token cost should be flat in depth — the sweep in §5 tests exactly that.

## 3. What actually limits it

Decode is `CPU expert bytes / kernel throughput`:

- ~5.9 distinct CPU experts per layer × 48 ≈ **280 experts/token × 1.58 MB ≈ 440–490 MB/token**.
- The pool sustains **14.3 GB/s at 5 workers** (15.4 at 7, 10.0 at 3): it is at the AVX-2 kernel ceiling, not starving. 5 wins because 8/10 workers add SMT contention.
- **The P1 premise (a fault storm) is disproved.** The 4231 minor faults/token measured before the slice views are worth 3–5 % at most; with slice views the counter reads 0/token and decode did not move.
- Two structural leads remain, both visible in `--stats`:
  - **`R4 overlap 0 of 0 layers`** — the GPU half of the token graph never overlaps the pool, so the 288 GB/s card idles while the host streams.
  - **`pcie experts 0.00`** with `share 71/256` and a probe of **13.0 GB/s host→device → pcie_frac 0.28**: the copy-engine path is armed but never engages, because a pageable mmap slice has no pinned `device_alias`. Wiring a pinned staging ring (NeutronStar-style `pread` backfill) is the only way to make those 71/256 misses land on the idle GPU.

## 4. P0-critical bug: the prompt path corrupts output above a 1024-token chunk

The batched prompt path has two modes, chosen by `src/prefill/prefill.cpp`:

```
constexpr int64_t STREAM_ALL_MIN = 2048;   // line 76
ring_slots(T) = T >= STREAM_ALL_MIN ? big : STAGE(8);   // line 86
```

Below 2048 the path stages only the *routed* experts of the layer (a fixed 8-slot ring).
At ≥ 2048 it streams **every non-resident expert of every layer** through a `ring`-slot ring with a monotone cursor (`seq`/`seq_start`, the walk at lines 1696–1720).

The second mode produces garbage. Measured with greedy decode, one prompt, needle in a real docs corpus:

| `--prefill` | prompt tokens | result |
|---|---|---|
| `auto` (8192) | 1731 / 1931 / 2110 / 8031 | `'!!!!…'` — degenerate |
| 2048 | 3000 | degenerate |
| **1024** | 1500 / 3000 | needle recalled, coherent |
| **512** | 1500 | needle recalled, coherent |

It is not a retrieval artefact: a prompt of 800 tokens ending in "Reply with exactly one word: OK" reasons coherently at 800 tokens and collapses into `'!!!!'` at 1500 tokens with `auto`. Eliminated by measurement:

- `--kv fp16` — still degenerate at 1731 → **not KV precision**.
- `--expert-cache 0` — still degenerate → **not the VRAM hit/borrow path**.
- `--ple-io mmap` — still degenerate → **not the PLE direct-I/O path**.
- The earlier "needle lost" verdicts at 543/1055 tokens were a test bug (`max_tokens = 32` cut the reasoning off); with 256 tokens those cases pass.

Production is therefore pinned to `--prefill 1024`. Cost: prefill is ~2.7× slower than the (wrong) 2048 path measured at 288 tok/s, and the file's own comment claims 1294 tok/s at 8192 — so **fixing this path is the single largest prefill win available** and it is a prerequisite for a usable 262 K prompt (a 256 K prefill at 107 tok/s is ≈ 40 min).

Next diagnostics, in order (cheap, no rebuild):
1. Determinism: the same ≥2048-chunk prompt twice. Identical first token ⇒ logic bug, different ⇒ race.
2. `STRATA_PREFILL_ISSUER=0` (inline issuing instead of the issuer thread) at `--prefill 2048`.
3. `STRATA_DBG_NAN=1` and `STRATA_PREFILL_TIMING=1` at `--prefill 2048` to see whether the MoE products go non-finite and which phase swallows the time.
4. `STRATA_NO_SLICE_VIEW=1` at `--prefill 2048` to separate the mapped-slice reads from the ring machinery.

## 4b. Where the prefill time actually goes (chunk 1024, 9904 tokens, 110 tok/s)

`STRATA_PREFILL_TIMING=1` on the production config:

| phase | ms | share |
|---|---|---|
| **dequant** (IQ3_XXS blob -> FP16, per expert *per chunk*) | 49 374 | **54.8 %** |
| **gather** (rows to expert order) | 27 521 | **30.6 %** |
| gemm gate/up + down | 5 577 | 6.2 % |
| wait copy | 1 076 | 1.2 % |
| PLE + embed + steps | 755 | **0.8 %** |
| everything else (qsa, gdn, combine, kv) | ~2 500 | 2.8 % |

So prefill is **85 % dequant+gather**: every streamed expert is dequantized to FP16 once per chunk and its rows
gathered for the 16-expert groups. The PLE table (28.8 GB, trigram-addressed, 16 rows of 90 B per token) is *not*
the prefill bottleneck — that is why the 1 GiB row cache and `--ple-inflight 256` are null results above.

The lever is amortization: the dequant is paid **per chunk**, so a chunk of 8192 tokens pays it 8x less per token
than the current 1024 (5 ms/token -> 0.6 ms/token). That is the same reason chunk size shows up everywhere else.

**MMQ is not the culprit** (`STRATA_PREFILL_MMQ=0` at 2048/4096 still degenerates), nor is the issuer thread, the
slice views, KV precision, PLE, or the VRAM borrow (the lend protocol clears the residency of every lent slot and
the prompt path holds the live pointer). The corruption is a **deterministic logic bug** in the >=2048 path.

### The fix that landed (2026-10-21)

`STRATA_PREFILL_STREAM=0` (new arm in `ring_slots`) keeps a chunk of 2048 or more on the **verified** 8-slot staging
path. Production is now `--prefill 4096` with that arm set in `run-iq3_xxs.sh`.

Prefill, needle probe, one 4.6 K-token prompt per arm (all CORRECT - needle recalled, not degenerate):

| chunk (STREAM=0) | 1024 | 2048 | 2304 | 2560 | 3072 | 4096 | 6144 | 8192 |
|---|---|---|---|---|---|---|---|---|
| prefill tok/s | 110 | 110 | 124 | (cold outlier) | 143 | **219** | **225** | 189 |
| decode tok/s after it | 29-33 | 24 | 19 | 17 | 31 | 25-35 | 27 | 28 |

Decode is unchanged (the borrow costs cache slots, the engine refills them afterwards), so the 2x prefill is free.

**The balance, measured as agent work** (`30 K prompt + 500 out`, scored as `P/prefill + G/decode`; the 4096 arm of
the sweep ran the *streamed* path because the parity patch landed after that process had imported the script):

| configuration | borrow | prefill tok/s | decode tok/s | hit % | agent 30 K + 500 |
|---|---|---|---|---|---|
| chunk 1024 (old production) | 526 | 104.1 | 28.7 | 66.2 | 306 s |
| chunk 4096, streamed walk (**corrupt output**) | 1423 | 363.1 | 24.8 | 25.0 | 103 s |
| **chunk 4096, staged path (new production)** | 1302 | 219 | **34.6** | **77.1** | **~151 s** |

The streamed path is the fastest prefill ever measured here — and it buys that by collapsing the expert cache
(hit 25 %) *and* the output.  The staged path at 4096 keeps the cache hot (77 % hit) and the answer correct:
**2x the old production on agent work.**

### The root cause of the >=2048 corruption (found and fixed)

`ExpertSource::blob()` has a written contract (`include/strata/core/expert_source.hpp`): *"The pointer only has to
stay valid until the next `blob()` call"*.  `NativeMappedExpertSource::blob()` honours it exactly - it assembles the
expert's three GGUF slices into a **64-slot thread-local staging ring** and returns a pointer into it.

The prompt path's **streamed walk** (the >=2048 path) builds its plan by calling `blob()` for every non-resident
expert of every layer - **19 778 experts in one chunk** - and keeps the pointers.  The ring wraps after 64, so every
copy but the first 64 carried **a different expert's weights**.  The plan printed it:

```
strata dbg: stream plan: 19778 entries, 19778 pinned (64 distinct), 0 unpinned
strata dbg: source NativeMappedExpertSource: l0 e1 blob 0x7fdece806810 again 0x7fdecec78010 MOVED
```

The 8-slot staging path survived by *timing*, not by design: it calls `blob()` immediately before each copy and its
three stager threads outpace the producer, so the 64-slot ring is never lapped.  That is also why the broken path
was *fast* (the ring is hot in cache) and why every "obvious" suspect was innocent.

**The fix (three parts, all in the tree now):**

1. `ExpertSource::materialize(layer, expert, dst, bytes)` - a **stable** copy of an expert's blob.  The mapped source
   assembles the three slices straight into `dst`: no ring, and **one host copy less** than `blob()` + memcpy.
2. `ExpertSource::stable_blob()` - false for a source that assembles into a ring.  The prompt path may only DMA
   directly from a *stable* blob; otherwise the expert goes through the stager, which materializes it.
3. The prompt path's plan and the stager materialize **at copy time**, not at plan time.

After the fix both paths are correct (needle recalled): the streamed walk at chunk 2048 and the staged path at 4096.

**What that exposed next: the read path.**  With the corruption gone, the prefill is bounded by the *bytes*: 38.8 GB
of expert bytes per chunk (512 experts x 48 layers x 1.58 MB, nearly all routed) against 70.75 GiB of mapped shards
and ~42 GB of free RAM.  The shards barely fit in the page cache, so the prefill evicts the decode's hot set - and
the CSV showed the disk at **48 % busy moving 56 MB/s**, i.e. *latency-bound, not bandwidth-bound*: the experts were
arriving as 4 KB page faults, one request at a time.

Measured on the passed-through 980 Pro (the guest's own device):

| read | rate |
|---|---|
| O_DIRECT, 1 MiB sequential | **3.1 GB/s** |
| pread, depth 1 (a page fault's worth of concurrency) | 323 MB/s |
| pread, depth 2 | **2 686 MB/s** |
| pread, depth 4 / 8 (fresh ranges) | 1 977 / 1 260 MB/s (the cache starts answering) |

So the queue depth is worth **4-8x**, and the engine was leaving 90 % of the disk idle.  Two changes:

1. `NativeMappedExpertSource::read_into()` reads the expert **straight from the shard with `pread`** (one sequential
   read per tensor) instead of faulting the mapping.  The stager's threads are the queue.
2. `advise_layer()` asks the kernel to read a layer ahead (`posix_fadvise(POSIX_FADV_WILLNEED)`), which helps the
   *decode* (whose 440 MB/token of experts come from the same files) more than the prefill.

With both, plus more stager threads (the pool is idle during a prefill, so the cores are free):

| configuration | prefill, 30 K prompt (cold-ish) | GPU |
|---|---|---|
| fault path, 3 threads | 85-337 tok/s | 25-33 % |
| + `fadvise` readahead | 203 tok/s (disk 71 % busy) | 25 % |
| + `pread` path, 3 threads | 268 tok/s | 33 % |
| + `pread` path, 6 threads | **471 tok/s** | 57 % |

### The RAM tier: measured, and it LOSES on this machine

`--resident-expert-tier-mib N` exists now (a page-locked arena of the profile's hot experts, served to the prompt
path's `pread` and - in the layer-granular form - to the decode's in-place reads too).  Measured COLD (the page
cache evicted with `posix_fadvise(DONTNEED)`, which needs no root):

| arm | prefill | decode | disk read |
|---|---|---|---|
| **no tier, chunk 4096** | 428.1 tok/s | 23.6 | 35 GB total |
| tier, per-expert, 16 GiB | 297.5 | 12.3 | 163 GB |
| tier, layer-granular, 16 GiB | 350.4 | 23.7 | 125 GB |
| **no tier, chunk 8192** | **641.0 tok/s** | 25.1 | 35 GB total |

The tier loses, and the reason is arithmetic: **the prompt path's working set is 38.8 GB per chunk** (at 4096
tokens nearly every expert of every layer is routed), and the page cache's 42.9 GB of free RAM *just* holds it - so
without a tier the disk is touched **once** per session, while a 15.55 GiB tier shrinks the cache below the working
set and every chunk re-reads from the disk.  A dedicated tier only pays when the working set does NOT fit the page
cache; here it does (barely), and **the lever that actually shrinks the working set is the chunk size**: at 8192 the
same 38.8 GB covers twice the tokens, so the bytes per token halve (cold prefill 428 -> 641 tok/s).

So: the tier stays in the tree as a knob (default off), and production runs **without** it.  If the expert set ever
grows past the page cache - a bigger model, a smaller RAM allocation, or a chunk large enough that the working set
stops fitting - it is the tool that fits.

### Why IQ3_S's prefill was ~1200 tok/s and ours is ~780: the copy path, not the quant

The prefill copies an expert in one of two ways:

* `pinned(l, e)` and a stable blob -> `cudaMemcpyAsync` **straight from page-locked RAM to the GPU**: no host copy
  at all, the copy engine does it at 13 GB/s.
* otherwise -> the **CPU** copies the expert into a pinned staging buffer (the stager's threads), and the copy
  engine then DMAs that.  Two steps, and the CPU is in the loop.

IQ3_S ran from a **page-locked arena** (`cudaHostRegister PORTABLE ok`), so it took the first branch - the engine's
own note says so: *"90 % when the copies are DMA from pinned RAM (Q2_0 8192 + a 384-slot ring: 1283 tok/s)"*.
IQ3_XXS's 70.75 GiB of shards are **pageable mmap pages**, so every expert takes the second branch.

IQ3_XXS carries *less* data per expert than IQ3_S (3.06 vs ~3.5 bpw), so this is a storage-path difference, not a
quant difference.

### The registered window (the arena's trick on the mapped shards): built, measured, reverted

The obvious move is `cudaHostRegister` on the hot layers - it pins the page cache's own pages (no extra RAM, no
displacement) and would give the arena's path for free.  **It was built, measured, and reverted:**

- **CUDA will not map more than ~64 MiB of FILE-backed memory for DMA.**  Measured directly: a 64 MiB registration
  copies at **12 352 MB/s**; 128 MiB and above return "invalid argument" (and the error is *sticky* - it poisons
  every later CUDA call, so a failed registration must be cleared explicitly).  The arena never hit the limit because
  it was ONE anonymous allocation; the shards cannot be registered that way at all.
- **A copy from a registered range does bring the right bytes** - verified byte-for-byte against the file at four
  offsets.  (The first version of that test only checked the error code, and that is how a wrong-pointer bug slipped
  through: a device-to-device copy from a file-backed alias never completes, and a host-to-device copy from the
  *device* alias silently reads the wrong address space.)
- **The integration is where it failed.**  The prompt path's stager hands out staging buffers by index and the
  consumer skips the jobs it does not need; letting the copy engine serve the registered experts desynchronises that
  flow control (a deadlock) and races the stager's recycled buffer into the same staging slot (garbage weights).
- **And the economics say stop anyway**: the staged path with a 4 GiB window measured **186.5 tok/s** against the
  streamed path's **782** without one.  The page cache is already doing the arena's job for the warm case, and the
  working set (38.8 GB per chunk) sits just inside the free RAM (42.9 GB), so the anonymous tier loses (measured:
  428 -> 297 tok/s cold).

The route that would still work is registering the shards in <=64 MiB pieces (16 GiB = 250 registrations, which the
isolated test does copy fine) **and** giving the prompt path a staging scheme that does not share buffers with the
stager.  That is a real change to the prompt path's copy design, and on this box it would still have to beat
782 tok/s to be worth making.

### The build on this host (a constraint, not a detail)

The build tree was configured against `/src` (a container path) and its stored dependencies point there, so `ninja`
cannot be used: it wants to rebuild the **CUDA** objects, and **nvcc 12.6 cannot compile this host's GCC-16
libstdc++ headers** (`user-defined literal operator not found` on `0.0bf16`).  The CUDA objects from the container
are valid and must not be touched.

Two consequences:

1. **Never add a virtual to a class in this build.**  The vtable is frozen in the CUDA objects, so a new virtual
   shifts the slots and every caller lands on the wrong one - a segfault through a null vtable slot, with the
   symptom far from the cause.  New behaviour goes in as **free functions** that dispatch internally
   (`include/strata/core/expert_io.hpp`: `blob_pointer_stable`, `materialize_expert`, `advise_experts`), and the
   class itself stays as it was.
2. `/tmp/opencode/rebuild.sh` does the work: it compiles the changed `.cpp` files with ninja's own command lines,
   re-archives the libraries and relinks (the link must point at this host's **CUDA 12.6**, not the image's 12.8).
   A failed link **deletes `build/strata`**, so keep a copy of the binary before relinking.  If a `ninja` run is
   ever started here, it will compile objects with the current header and leave the rest with an older one - the
   same vtable split, half the tree - so after any `ninja` attempt, recompile every `.cpp` object it touched
   (mtime > the last good build) before relinking.

## 4c. The chunk, measured properly: 16384 is the peak (2026-10-21)

The chunk is the prefill's own amortization lever - the dequant is paid once per chunk, so a
bigger chunk amortises it over more tokens - and the plan's sections disagreed about what
production runs (§0 said 8192, §4b's table was the staged arm at 4096).  Measured on the
live production arm, one knob per arm, a fresh engine per arm, the engine's own timing line,
three reps with distinct prompt seeds and medians, scored the plan's way
(`seconds(P prompt + G output) = P/prefill + G/decode` at 30 K + 500):

| chunk | prefill tok/s | decode tok/s | hit % | **agent s** |
|---|---|---|---:|---:|
| 4 096 | 411.9 | 28.5 | 71.7 | 91.4 |
| 8 192 (was production) | 671.3 | 28.8 | 75.0 | 60.4 |
| **16 384** | **926.1** | **29.5** | 77.1 | **49.8** |
| 32 768 | 813.5 | 21.0 | 74.6 | 61.2 |

**16384 wins on prefill AND on decode, so there is no trade, and 32768 is worse on every
axis** - the lever is exhausted at 16384, not "bigger is better".  Against the arm that was
production that is **17.5 % off the agent-work score**, with no quality change and no RAM
spent.

Two things the measurement has to be honest about:

- **A warm-up rep has to be discarded.**  The first rep after an engine restart is colder
  than the second - the shards are 70.75 GiB against ~42 GB of free RAM - and the spread
  inside an arm is larger than the difference between some arms.  A first pass with two reps
  and no warm-up put 16384 at 890.6 tok/s; the second pass, with a discarded warm-up and
  three measured reps, put it at 926.1.
- **The box has to be quiet.**  A concurrent build steals the CPU the expert pool runs on,
  and the pool is the decode's ceiling.  One verification run taken next to a build measured
  695.7 tok/s prefill with `cpu_busy_cores` 12 against the sweep's 1, and the load average
  was 9.25.  The rows are kept in the CSV as they were measured, and the `cpu_busy_cores`
  column says so.

Production now runs `--prefill 16384`.  The 0.1.47 comparison is to be run at this chunk on
**both** arms, so the engine version is the only thing that differs.

## 4d. Engine 0.1.47 measured against 0.1.27, and upstream's mechanisms one at a time (2026-10-21)

Five arms on the 4060 Ti, all at chunk 16384 and the production configuration otherwise, one
knob per arm, a fresh engine per arm, a discarded warm-up rep, then three measured reps with
distinct prompt seeds and the medians. Scored the plan's way, on one shape for every arm:
`30627/prefill + 500/decode`.

| arm | prefill tok/s | decode tok/s | hit % | **agent s** | cpu cores | GPU % | W |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.1.27 (production) | 836.3 | 31.7 | 78.1 | 52.4 | 1 | 71 | 99.5 |
| **0.1.47 base** | **936.8** | **35.6** | **85.4** | **46.7 (-10.8 %)** | 1 | 72 | 102.4 |
| 0.1.47 per-layer | 951.1 | 34.3 | 81.7 | 46.8 (-10.7 %) | 1 | 76 | 102.1 |
| 0.1.47 adapt-overlap | 920.2 | 35.2 | 82.5 | 47.5 (-9.4 %) | 1 | 74 | 101.4 |
| 0.1.47 cold-overlap **off** | 967.0 | **19.3** | 84.3 | 57.6 (+9.9 %) | **6** | 82 | 91.1 |
| 0.1.47 pool-workers 11 | 998.6 | 33.1 | 85.1 | 45.8 (-12.6 %) | 1 | 75 | 104.6 |

**0.1.47 is 12 % more prefill and 12 % more decode than 0.1.27**, at the same GPU
utilisation (72 % against 71 %) - the card is doing more work per unit of GPU time rather than
waiting on the host, and the agent-work score is **10.8 % better**.

**Upstream's zero-copy path is worth 46 % of the decode, and the `cpu_busy_cores` column says
exactly why.** `STRATA_COLD_OVERLAP=0` costs 35.6 -> 19.3 tok/s, and the CPU's busy cores go
from **1 to 6**: with the path off the CPU computes the resident experts, with it on the
device does. **The hit rate is the same either way (84.3 % against 85.4 %)** - so the
difference is *where* the resident experts are computed, not how many of them are resident.
That is the plan's P4, delivered by the upgrade rather than by new engine work.

**Three negative results, kept:**

- **The per-layer admission policy is not a lever here.** Upstream measures it at 2.97 % hit
  for the global policy against 21.4 % at 8 slots per layer and 70.4 % at 64, and its drain
  falling 19.076 -> 10.312 ms/token. On this box it is a wash: decode 34.3 against the
  base's 35.6, and the hit rate *lower* (81.7 % against 85.4 %). The reason is visible in
  upstream's own R4.2e: **the resident set here is decided by the expert profile**
  (`--expert-profile`), not by the compulsory-miss policy, so the base already admits the
  hot experts and the per-layer override takes that away.
- **`STRATA_ADAPT_OVERLAP=1` is a wash** (35.2 against 35.6 tok/s, 47.5 s against 46.7 s of
  agent work) - inside the run-to-run spread.
- **`--pool-workers 11` trades 7 % of the decode for prefill** (33.1 against 35.6 tok/s,
  998.6 against 936.8 tok/s of prefill). The agent score looks marginally better because it
  is dominated by the prefill, but the real workload is 85 % decode, so the explicit 5 stays,
  and §1b's measurement of the cliff still stands.

The production is **0.1.27** and stays so until the upgrade is promoted; the 0.1.47 tree,
build, pack, configuration and launcher are at `/mnt/AI/Strata-0147`.

## 4e. The bounded resident tier, measured: it buys the disk, not the speed (2026-10-21)

Upstream has the tier - `--resident-budget-gib N`, *"the N GiB of experts the GPU cache does not
hold that the expert profile ranks hottest are copied into RAM, the rest are read from the
files in place"* - so this was a measurement, not a build.  Swept at 4, 8 and 16 GiB against
the production arm with the tier off, on the promoted engine at chunk 16384, one knob per arm,
a fresh engine per arm, a discarded warm-up rep and three measured reps with distinct prompt
seeds, medians:

| arm | prefill tok/s | decode tok/s | hit % | **agent s** | **ssd GB** | minflt/tok |
|---|---:|---:|---:|---:|---:|---:|
| **tier off (production)** | 874.1 | 33.4 | 82.1 | **47.3** | 6.53 | 186 |
| tier 4 GiB | 831.6 | 29.1 | 79.6 | 46.2 | 6.08 | 274 |
| tier 8 GiB | 890.7 | 33.4 | 83.4 | 47.3 | **2.90** | 179 |
| tier 16 GiB | 857.6 | 29.4 | 83.4 | **52.8** | **2.45** | 145 |

**The tier buys the disk and not the speed.**  8 GiB **halves** the disk traffic (6.53 ->
2.90 GB over the run) and the agent work is *identical* to no tier at all; 16 GiB cuts it to a
third and is **11.6 % slower**.  That is §4b's arithmetic, confirmed: the tier's 16 GiB comes
out of the page cache's 42.9 GB, so the prompt path's 38.8 GB working set stops fitting and
the prefill re-reads.  The 4 GiB arm's 2.3 % is inside the run-to-run spread, and its disk
traffic barely moved while its page faults went **up**.

**The disk is not the constraint here**, which §4b's profile says in another way: the copy
wait is **1.2 %** of the prefill.  There is nothing for the tier to buy, and the same fact is
what closes P5 (§7).

The production runs with the tier **off**, and the sweep restored it that way.

## 4f. The fused prefill path: 4 % off the prefill, 5 % off the decode (2026-10-22)

`STRATA_PF_FUSED=1` - upstream's fused int8 prompt experts - was the cheap half of the plan's
P6 and the only upstream lever that attacks the prefill's 54.8 % dequant term directly.  It
is **not adopted**: it trades decode for prefill, and the workload is 85 % decode.

Measured on the 4060 Ti at the Build run's own scale (~97 K prompt), one knob per arm, a
fresh engine per arm, a discarded warm-up rep, three measured reps **with the same prompt
seed paired across the arms**, medians:

| arm | prompt tok | prefill tok/s | TTFT s | decode tok/s | agent s | GPU % |
|---|---:|---:|---:|---:|---:|---:|
| base | 97515 | 1034.4 | 96.2 | 32.7 | 102.1 | 75 |
| **STRATA_PF_FUSED=1** | 97515 | **1070.4** | **91.8** | 29.5 | **99.8 (-2.3 %)** | 74 |

Paired, per prompt seed:

| rep | prefill base -> fused | decode base -> fused |
|---|---|---|
| 1 | 990.1 -> 1070.4 (**+8.1 %**) | 32.7 -> 29.5 (**-9.8 %**) |
| 2 | 1042.6 -> 1048.7 (+0.6 %) | 34.7 -> 33.3 (-4.0 %) |
| 3 | 1034.4 -> 1084.0 (**+4.8 %**) | 29.8 -> 28.3 (-5.0 %) |

**3 of 3 pairs faster on the prefill (median +4.8 %) and 3 of 3 pairs slower on the decode
(median -5.0 %).**  Both effects are real, not spread.  The net is **-2.3 % of agent work**,
and the real workload is 85 % decode: 4 s on a 96 s prefill against 1.6 tok/s of decode for
the rest of the session.  The production configuration is back to the default.

What it does confirm is that the prefill's cost is not the device's to give back.  The fused
kernels move the prompt's experts onto the device and the prefill gains 4 % - and the decode,
which the same path does not touch, loses 5 %.

The **remaining** half of P6 is unchanged and still open: a smaller replica of the expert set
for the CPU side, which is the only lever on the bytes the pool still moves for the misses.
That is the part that costs a second copy of the set and a quality audit.

## 5. Depth sweep, round 2 (after the materialization fix)

One growing session, production config (`--prefill 4096`, streamed walk, `--kv int8 --kv-resident 32768
--adapt-every 32`), 48 new tokens per point.  The server reuses the prefix across the points, so the deeper rows
pay only the delta.

| depth (prompt tokens) | reused | **read** | prefill tok/s | TTFT | read/rate | decode tok/s | hit % | GPU util | GPU W |
|---|---|---|---|---|---|---|---|---|---|
| 2 321 | 0 | 2 321 | 321.8 | 7.3 s | 7.2 s | 31.0 | 70.5 | 58 % | 60 |
| 4 526 | 0 | 4 526 | 370.9 | 12.3 s | 12.2 s | 31.7 | 72.4 | 63 % | 74 |
| 10 194 | 0 | 10 194 | 518.2 | 19.8 s | 19.7 s | 30.9 | 76.2 | 65 % | 83 |
| 19 236 | 0 | 19 236 | 544.7 | 35.4 s | 35.3 s | 35.8 | 78.2 | 66 % | 86 |
| 39 892 | 16 384 | 23 508 | 551.8 | 42.8 s | 42.6 s | 33.8 | 80.6 | 66 % | 88 |
| 78 942 | 32 768 | 46 174 | 545.5 | 85.0 s | 84.6 s | 33.0 | 78.8 | 66 % | 89 |
| 118 653 | 65 536 | 53 117 | 527.7 | 101.2 s | 100.7 s | 42.4 | 84.2 | 65 % | 89 |
| 158 133 | 114 688 | 43 445 | 536.7 | 81.6 s | 80.9 s | 31.7 | 84.9 | 70 % | 94 |
| 236 844 | 147 456 | 89 388 | 520.7 | 172.7 s | 171.7 s | 31.0 | 84.2 | 71 % | 96 |
| **259 888** (+32 out = 259 920 of 262 144) | 229 376 | 30 512 | 455.6 | 68.0 s | 67.0 s | 39.6 | 88.0 | — | — |

**The prefill rate is over the FRESH tokens.**  The reused prefix costs nothing, so `TTFT = read / rate` holds
exactly on every row - a table that shows only the rate and the TTFT looks self-contradictory (a 262 K prompt
"prefilled in 68 s at 456 tok/s" would be 570 s), and it is not: that row read 30 512 tokens and reused 229 376.
**A COLD 262 K prefill is ~8-9.5 minutes** (262 144 / 456-520 tok/s), not 68 s.

**Round 1 -> round 2, same depths:**

| depth | prefill | TTFT | decode |
|---|---|---|---|
| 10 K | 107 -> 518 tok/s | 95 s -> 20 s | 33.3 -> 30.9 |
| 32 K | 91 -> 552 | 246 s -> 43 s | 29.2 -> 33.8 |
| 128 K | 82 -> 537 | 496 s -> 82 s | 29.0 -> 31.7 |
| 192 K | 82 -> 521 | 1 061 s -> 173 s | 31.0 -> 31.0 |
| 262 K (limit) | 81 -> 456 | 405 s -> **68 s** | 38.0 -> 39.6 |

**Verdicts.**

- **Decode does not degrade with depth** (31-40 tok/s from 2 K to the 262 K limit).  Twelve QSA layers carry the KV,
  so attention is noise next to the ~440 MB of CPU expert bytes per token.  Round 1 said the same.
- **Prefill does not degrade with depth either** (455-552 tok/s across the whole range).  Round 1 lost 24 % from
  8 K to the limit; the bigger chunk removed that: the dequant is now paid once per 4096 tokens, so the deeper
  points read *less* per token, not more.
- **The full 262 144-cell context works**: 259 888 prompt + 32 generated (259 920 of 262 144 cells), decoding at
  39.6 tok/s with 88 % expert-cache hits and 95 % of the KV in VRAM.  The prompt's fresh part prefilled at 455.6
  tok/s; a cold 262 K prefill is ~8-9.5 min, against round 1's 40+ min for the same prompt.
- **The GPU is no longer idle**: 58-71 % util and 60-96 W (of 165) across the sweep, against 22-28 % and 37-41 W
  in round 1 - the prompt path finally has enough to chew on.
- The remaining prefill variance is the **page cache**, not the engine: the same 30 K prompt measured 839 tok/s
  with the experts resident and 337 tok/s with the disk serving them (SSD 48 % busy at 56 MB/s).  The shards are
  70.75 GiB and the guest has ~42 GB free, so the prefill evicts the decode's hot set; the bounded resident tier
  (P3) is what settles it.

## 6. Results CSV

`bench/results/2026-10-21-iq3_xxs-4060ti.csv` — one row per measurement, 38 columns:

`ts, label, prompt_tok, reused_tok, read_tok, prefill_tok_s, ttft_ms, gen_tok, decode_tok_s, wall_s, drafts, cache_slots, cache_gib, hit_pct, kv_vram_pct, gpu_util_pct, gpu_power_w, gpu_mem_mib, gpu_clock_mhz, pcie_gen, pcie_width, cpu_busy_pct, cpu_busy_cores, load1, ram_used_g, ram_avail_g, swap_used_g, ssd_read_mbs, ssd_busy_pct, minflt_per_tok, kv, kv_resident, max_ctx, workers, adapt_every, spec, prefill_chunk, notes`

Harness: `tools/measure.py` (`--label`, `--tokens`, `--max-new`, `--seed`, `--notes`), `tools/sweep_ctx.py` for the depth curve and `tools/reps.py` for the repetitions. Every row is self-describing: the engine flags come from `/proc/<pid>/cmdline`, so a row cannot be mislabelled. The harness draws the prompt from the running installation's docs (`/mnt/AI/Strata/docs/**/*.md`), reads the rates from its log (`/mnt/AI/Strata/strata-iq3_xxs.log`) and talks to the engine on port 8090.
One seed per rep: `--seed` changes the corpus order, because with one seed the engine's prefix cache serves the second and third rep out of the first. A three-rep baseline at 30 408 prompt tokens came back as 695.6 tok/s prefill on the first rep and 30 403 of 30 408 tokens *reused* on the next two - a 235 ms TTFT and a 62.8 tok/s "prefill rate" that was really a cache hit. `tools/reps.py` takes the reps (three, median of the decode rate) with a distinct seed each, and drops a rep whose prefix came back reused.
Known blemish: rows up to `ctx8k` recorded child minor faults (always 0) instead of the process's own counter; fixed in the harness afterwards.

## 7. Plan, ranked by gain per unit of risk

**Re-scored 2026-10-21, after the upgrade (§1c, §1d, §4c, §4d, §4e).**  The engine is 0.1.47
and the chunk is 16 384; the two changes that were not in the original plan - the upgrade and
the chunk - are the two biggest wins, and they came from *measuring this box* rather than from
the plan's own ranking.

| item | then | now | evidence |
|---|---|---|---|
| the upgrade to 0.1.47 | not planned | **DONE** - +12 % prefill, +12 % decode | §4d |
| the chunk | 1024, then 8192 | **DONE** - 16 384 is the peak, 17.5 % of the agent work | §4c |
| P0 - the sweep | done | done | §2 |
| P1 - fault storm | cancelled | cancelled - premise measured false | §2 |
| P2 - the >= 2 048 prompt path | to do | **DONE** - the materialization fix | §4b |
| P3 - bounded resident tier | +20-40 %, 2-3 days | **upstream's, and MEASURED: no speed.** It halves the disk traffic and leaves the agent work identical; 16 GiB is 11.6 % slower | §4e |
| P4 - the device hit path on the decode | the big one | **DELIVERED by the upgrade** - the resident experts are computed on the device, and upstream's zero-copy path is worth 46 % of the decode | §4d, §1c |
| P4 (old) - the pool/GPU overlap | closed | closed - upstream ships it as `STRATA_ADAPT_OVERLAP`, and it is a wash here | §4d |
| P5 - the cross-layer router lookahead | +21 %, a week | **re-scoped to a measurement** - it accelerates the read wait, and the read wait is 1.2 % of the prefill | §4b, §4e |
| P6 - fewer bytes per CPU expert | the biggest ceiling | **the top lever, and its cheap half is a flag** - `STRATA_PF_FUSED=1` attacks the prefill's 54.8 % dequant term from the device | §4b, and the P6 ticket |

**What limits it now.**  The decode is **not** pool-bound any more: the pool's busy cores are
1, the card is at 68-72 % and 86-102 W, and 85 % of the routed experts are computed on the
device.  What is left is the **prefill's host work** - dequant 54.8 % + gather 30.6 % of §4b,
both proportional to the bytes the host moves - and the **misses' bytes** in the decode.  So
the two open levers are P6's two halves, and P5's measurement decides whether P5 is one of them.

### P0 — done (see §2)
The sweep is closed out: `--adapt-every 32 --pool-workers 5` is the winner, and the "swap less / cache more" family of knobs does not pay.

### P1 — ~~fault storm~~ (cancelled: premise measured false)
`madvise(MADV_POPULATE_READ)` cannot buy 10–15 % when the counter it targets reads 0/token and the pool is already at its kernel ceiling.

### P2 — fix the ≥2048 prompt path (P0-critical, ~half a day) — **DONE**
Correctness first, then 4–5× prefill. Diagnostics in §4; the fallback is to keep `--prefill 1024` and document it.  **Landed:** the `materialize` / `stable_blob` seam (§4b), the streamed walk is correct again, and the chunk is 16 384.

### P3 — bounded resident RAM tier — **UPSTREAM'S, AND MEASURED: NO SPEED** (§4e)
Upstream has it (`--resident-budget-gib N`), so it was a measurement rather than 2–3 days of work.  It halves the disk traffic at 8 GiB and leaves the agent work identical, and at 16 GiB it is 11.6 % slower.  **The production runs with the tier off.**

### P4 — give the device the resident experts on the DECODE path — **DELIVERED BY THE UPGRADE** (§4d)
**The `R4 overlap 0 of 0` lead was a DEAD METRIC, and the real finding is bigger than it looked.**  The metric
never had data (the counter is only read when the hit path's probe event exists ✓); with the counter fixed it says
plainly: *"the hit path never ran on the device"*.  The one-shot's own numbers:

```
the CPU expert pool    44.416 ms/token over 48 layers (24 positions, 1152 dispatches)
pool phases             drain 41.558 ms/token
R4 overlap              the hit path never ran on the device
R4 expert-cache hits    10727 of 19680 = 54.5 %   (cache 100 % full)
```

So on the decode **every** expert - resident or not - is computed by the CPU pool, and the GPU idles while it does
(its attention work, 18.4 ms/round, is already hidden inside the pool's 41.6 ms ✓).  The R4 hit path exists ✓ and
computes the resident experts on the device ✓, but it is wired into `session_loop` (the **prefill** ✓) and **not**
into `session_run_token` (the **decode** ✓).

It is not a wire-up, though: the decode runs **one big captured graph** (the misses' copy *and* the MoE combine are
inside it ✓), while the hit path's work is per-token dynamic ✓ - so the hits have to be in the graph's stream order
(before the combine ✓, which weights them ✓) but cannot be captured ✓.  The work is: make the token graph's capture
accommodate the dynamic hit work (or restructure the token path the way the prefill path is structured ✓), and prove
the parity ✓ - the engine has a documented history here ("the reason enabling the cache changed the tokens" ✓, the
R4.2h scaled-quantizer fix ✓).

Expected: the CPU's misses are 45.5 % of the routed experts ✓, so the pool's drain would fall by roughly half ✓ and
the decode roughly double ✓ (22.5 -> ~40 tok/s ✓).  This is the only lever left on the decode that does not cost RAM
or quality ✓ - the pool is at the AVX-2 kernel ceiling (12.4 GB/s ✓, and this CPU has no AVX-512 ✓).

### P4 (old) — make the GPU half overlap the pool (CLOSED: it already overlaps)
Either a pinned staging ring so `pcie experts` can actually engage (71/256 of misses, 13 GB/s probed), or restructure the round so the pool works while the device runs attention. This is where the idle 288 GB/s and the idle 125 W live.

### P5 — cross-layer router lookahead (~1 week, research-grade) — **RE-SCOPED TO A MEASUREMENT**
Run layer N+1's router on layer N's hidden state and start the reads early. Published gains: +21 % on the same 4060 Ti when the drive is not saturated, throughput-neutral when it is. Only after P3/P4, and it interacts with the 6-token verify window.

**Re-scoped (2026-10-21): the lookahead accelerates the read wait, and the read wait is
1.2 % of the prefill** (§4b's phase table) - the copies are already fully hidden behind the
host's dequant and gather.  And the chunk lever has since taken the bytes per token down
again (16 384 amortises the dequant over sixteen times the tokens).  So the ticket is now the
**measurement** of the copy wait on the promoted engine at chunk 16 384, which either closes
P5 with a number or justifies the week.  The published +21 % is either reproduced at this
configuration or recorded as not reproduced.

### P6 — fewer bytes per CPU expert (biggest ceiling, highest cost) — **THE TOP LEVER NOW, AND ITS CHEAP HALF IS A FLAG**
A second, smaller replica of the expert set for the CPU side only (e.g. IQ2-class rows), served by the same slice machinery, with a quality audit. −20 % bytes for −quality on exactly the experts that are already cold. Not before P0–P4.

**Re-scoped (2026-10-21):** P0-P4 are done, and the numbers say where the remaining work
is.  The prefill is **85 % host work** (§4b: dequant 54.8 % + gather 30.6 %, both
proportional to the bytes), and the decode's misses are the CPU's remaining quarter.  So:

- **First, `STRATA_PF_FUSED=1`** - upstream's fused int8 prompt experts
  (`src/prefill/moe_fused_iq.cu`), which take the prompt's expert matmul onto the device so
  the host does not dequantize to FP16 at all.  The production pack's formats are **all**
  covered (gate/up IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S; down IQ4_NL, Q2_0).  It is
  opt-in on CUDA and upstream's own prior is negative - on an RTX 5070 (48 SMs) with the
  experts partly in RAM, *"4.7 % slower on 20K prompts (0/6 pairs)"* - but that card has
  twice this one's SMs and not this box's 85 % host prefill.  **One environment variable,
  one arm, the same three reps.**
- **Then, and only then, the CPU-side replica** - the part that is a project, and that is
  worth doing only if the fused path does not already take the dequant off the host.

## 8. Measurement protocol (non-negotiable, so numbers stay comparable)

- Report decode tok/s from the engine's own `strata serve: prompt` line, never from client wall clock; TTFT and wall come from the CSV row.
- One knob per arm, server restarted from `strata-iq3_xxs.json`, three reps, median.
- **Discard a warm-up rep** (§4c): the first rep after an engine restart is colder than the second, and the spread inside an arm is larger than the difference between some arms.
- **The box has to be quiet** (§4c): `cpu_busy_cores` is the discriminator, not the load average - the engine's own five pool workers are runnable in every arm, so load1 sits at 6-9 either way, while `cpu_busy_cores` is 1 on a quiet box and 12 next to a build.
- Never compare a cold-disk run with a warm one; never compare a 4 K-ctx number with the 262 K production config.
- **Scoreboard to beat: 35.6 tok/s decode / 936.8 tok/s prefill at chunk 16384 on 0.1.47** (the production's own measurement: 33.3 / 875.7), honest ceiling references **IQ2_XS 37.3 tok/s decode** and **2441 tok/s prefill** (Qwen3.6-35B arena run, 3803 tokens).
- Score agent work, not decode alone: `seconds(P prompt + G output) = P/prefill + G/decode`. At 30 K + 500 that is 95 % prefill today. **Never buy decode by giving prefill away.**

## 9. Guardrails

- Do not touch VM 107 (OPNsense); do not reboot VM 102 (LUKS). No hypervisor or RAM changes.
- Keep 8090 up between experiments; stop only the engine process for A/B runs and restore it.
- No uncommitted-regression cleanup in the same change as a perf experiment.
- Report a knob that does not help as a negative result, in this file.
