# The carry-over table: the fork's local delta against upstream 0.1.47

Date: 2026-10-21
Fork: `Sterl/strata`, engine **0.1.27** import (`a790805`) plus the local delta (`6a51aee`, `3fc1c90`, `609d249`,
`14d0b7a2`, `d086e834`, `ff48b951`).
Upstream reference: `Niko1221/Strata` tag `v0.2.2` = app 0.2.2, **engine 0.1.47**
(`CMakeLists.txt:11: project(strata VERSION 0.1.47 LANGUAGES CXX)`), extracted at `/tmp/opencode/s022/Strata-0.2.2`.

The local delta at the integration tip (`ff48b951`) is +2 857 / −114 lines over 27 files: **23 source and tool
files** (+2 026 / −113) plus the plan, the README, the fit report and the results CSV
(`git diff --stat a790805..ff48b951`). This file is the inventory of that delta against upstream 0.1.47: what each
local change does, where it lands upstream, and what has to happen to the fork's tree to reach 0.1.47 without
losing a local fix.

## How to read this

One row per local change. The columns are:

- **Local file : symbol** — where the change is in the fork today.
- **What it does** — one line.
- **Verdict** — one of three:
  - **already upstream** — upstream 0.1.47 has the same mechanism; the fork's copy is dropped and upstream's is used.
  - **superseded** — upstream has a *different* mechanism that reaches the same end; the fork's copy is dropped in
    favour of upstream's, and the row says how upstream's differs.
  - **still needed** — upstream 0.1.47 has nothing that covers it; the fork's change is carried forward.
- **Upstream file : symbol** — the upstream code that decides the row. Every verdict was read in that file, not
  inferred from a listing.
- **Upstream differs how** — the one-line difference, or "-" when there is none.

A row that could not be settled by reading upstream is marked **undetermined**, with what would be needed, in the
last section. There are none.

Upstream's line numbers are from the extracted `v0.2.2` tree; the fork's are from `ticket/02-carryover-inventory`.

## Summary table

| # | Local file : symbol | What it does | Verdict | Upstream file : symbol | Upstream differs how |
|---|---|---|---|---|---|
| 1 | `include/strata/core/expert_io.hpp` : `blob_pointer_stable`, `materialize_expert`, `advise_experts` | free functions over `ExpertSource` (the plan's rule for this build: the vtable must not move) | superseded | `include/strata/core/expert_source.hpp:190` `blob_stable`, `:195` `blob_parts`, `:228` `transient`; `src/core/expert_source.cpp:3335` `copy_blob`, `:3361` `copy_blobs` | upstream puts all three behaviours **in the class**: `transient()` says whether a blob may be kept, `blob_stable()` is the stable pointer, `copy_blob()`/`copy_blobs()` is the stable copy |
| 2 | `include/strata/core/expert_source.hpp:93` : `ExpertSource::slices()` | a virtual that hands out an expert's gate/up/down pointers where the source keeps them | superseded | `include/strata/core/expert_source.hpp:195` `blob_parts()`; `src/core/expert_source.cpp:4542` `FileExpertSource::blob_parts` | same contract, a per-part `{p, n, at}` shape, and upstream's is also used for the VRAM cache refill (`src/program/generate.cpp:13115`) |
| 3 | `include/strata/core/expert_source.hpp:393` : `NativeMappedExpertSource` | a whole `ExpertSource` that maps the GGUF shards and assembles each expert into a 64-slot thread-local ring | superseded | `src/core/expert_source.cpp:1657` `FileExpertSource::open_gguf` (CS-T); `src/program/generate.cpp:5617` `src.set_gguf(o.native_preset)` | upstream's `FileExpertSource` in GGUF mode is the same object: the shards mapped, the blob assembled on demand into a pool of stage buffers with `kStageAge = 3` |
| 4 | `include/strata/core/expert_source.hpp:434` : `NativeMappedExpertSource::read_into` | reads an expert straight from the shard with `pread` instead of faulting the mapping | already upstream | `src/core/expert_source.cpp:1757` `FileExpertSource::copy_from_files` | upstream preads the same three role spans into the destination at the blob offsets and falls back to the mapping when the page cache already holds them; **on by default** on Linux |
| 5 | `include/strata/core/expert_source.hpp:429` : `NativeMappedExpertSource::advise_layer` | `posix_fadvise(POSIX_FADV_WILLNEED)` over a whole layer | superseded | `src/core/expert_source.cpp:2318` `advise_pairs`; `:2956` `warm`; `src/platform/memory.cpp:213` `advise_willneed` | upstream advises **per expert** (`madvise(MADV_WILLNEED)` on the mapping, `posix_fadvise` on the fd) and warms the *predicted* experts of the next layers on I/O threads |
| 6 | `include/strata/core/expert_source.hpp:417` `build_tier` + `src/program/generate.cpp:186,1082,2202` `--resident-expert-tier-mib N` | a page-locked RAM tier of the hottest CPU-side experts, whole layers | superseded | `include/strata/core/expert_source.hpp:745` `pin_cache_complement(budget_bytes=…)`; `src/program/generate.cpp:2740` `--resident-budget-gib` | upstream's budget is **per expert in the profile's rank order**, inside the compact copy; the fork's tier is layer-granular and measured as a loss here anyway (plan §4b) |
| 7 | `include/strata/kernels/cpu/iq_avx2.hpp` `iq256_gu_rows_at`, `iq_avx512.hpp` `iq512_gu_rows_at` | the gate and up rows read from two separate bases | superseded | `src/core/expert_source.cpp:5111-5116` (the `up_off`/`down_off` patch) | upstream reaches the same place **without a kernel change**: the job's own `NativeFmt` carries the pointer distance, so `blob + up_off` lands on the up rows |
| 8 | `include/strata/kernels/cpu/native_expert.hpp` : `native_gu_rows_at`, `native_down_rows_at` | the same, for the native (IQ) kernels | superseded | same | same |
| 9 | `include/strata/kernels/cpu/pool.hpp:61` `ExpertJobMulti::nslice[3]` + `src/kernels/cpu/pool.cpp:367-369` `ExpertPool::drain` | the pool reads a mapped expert's three tensors in place | superseded | `src/core/expert_source.cpp:5096` (`zc_roles` + the per-job `fmt`); `src/kernels/cpu/pool.cpp:1226` `ExpertPool::drain` | upstream's pool still reads `mjobs_[e].blob`, but that blob is the **gate rows of the mapping** and the offsets reach the other two tensors — the same in-place read, reached through the layout instead of through the pool |
| 10 | `src/prefill/prefill.cpp:223` : the stager's materializing job | the stager materializes the expert at copy time instead of keeping a blob pointer | already upstream | `src/prefill/prefill.cpp:542` `Stager::Job{from,l,e}`, `:644` `from->copy_blobs(...)` | identical mechanism; upstream's stager copies through `ExpertSource::copy_blobs`, the fork's through the free `materialize_expert` |
| 11 | `src/prefill/prefill.cpp:88` : `STRATA_PREFILL_STREAM=0` | keeps a chunk of ≥ 2048 on the verified 8-slot staging path | superseded | `src/prefill/prefill.cpp:325` `ring_slots` (`STRATA_PREFILL_RING=8` → `STAGE` for every chunk) | upstream's knob is the ring itself, and upstream's streamed walk is correct (row 10), so the arm is no longer a correctness guard |
| 12 | `src/prefill/prefill.cpp:1143,1653` : `advise_experts` | the prompt path asks the OS for the layer's experts ahead of the copy | superseded | upstream's io-prefetch workers + `warm`/`advise_pairs` | upstream does it on I/O threads **with a queue**, not with a hint |
| 13 | `src/prefill/prefill.cpp:1145,1784` : `STRATA_PREFILL_DBG` + the extended timing line | diagnostics for the streamed plan and the materialization | still needed | absent upstream | keep |
| 14 | `src/core/expert_source.cpp:636,999` : `STRATA_DBG_BLOB`, the hit-path debug print | diagnostics | still needed | absent upstream | keep |
| 15 | `include/strata/core/expert_source.hpp:227` + `src/program/generate.cpp:5108` : `ExpertDispatch::hit_launched`, "R4 overlap" | "0 of 0" meant the counter never ran; the report now says so | still needed | `src/program/generate.cpp:16642` still prints `hit_ready of hit_late` | upstream has no launch counter |
| 16 | `src/core/expert_source.cpp:941` : `STRATA_NO_SLICE_VIEW` | the A/B arm that reassembles a blob per token | superseded | upstream's own off switch is `STRATA_COLD_OVERLAP=0` | upstream has its own on/off for the zero-copy path |
| 17 | `include/strata/kernels/cpu/expert_layout.hpp` : `gguf_file_up`, `gguf_file_down` + `src/kernels/cpu/expert_layout.cpp` | `native_experts.txt` v3: a shard name per tensor | superseded | `include/strata/kernels/cpu/expert_layout.hpp:30` `gguf_file` (3 × n_layers, per role); `src/kernels/cpu/expert_layout.cpp:453-479` (v4's `gate,up,down` column) | upstream's file format is **v4**, one comma-separated column; the fork's three vectors do not exist upstream |
| 18 | `tools/iq_pack.py:317-324` | writes the per-tensor shard names | superseded | `tools/iq_pack.py:467-468` | upstream's packer writes the v4 `gate,up,down` column itself |
| 19 | `src/program/generate.cpp:1773,1777-1790` : the `NativeMappedExpertSource` wiring for `--mmap-experts` | a native pack without `experts.bin` maps the GGUF shards | already upstream | `src/program/generate.cpp:5610-5625` | upstream's `FileExpertSource` does it with `src.set_gguf(o.native_preset)`; no second source class |
| 20 | `src/program/generate.cpp:3550` : the `arena_mib` report | the arena's bytes are 0 for a mapped source | superseded | `src/program/generate.cpp:10947` | upstream reports `src.resident_bytes()` under `--mmap-experts` (the RAM copy) and the layout total otherwise — more informative and already right |
| 21 | `src/program/generate.cpp:444` : `--host-register-mib N` (usage text only) | advertises a flag | drop | upstream has no such flag | the fork's line advertises a flag **no parser implements** (`grep -rn host-register src/` → one hit, the usage line) |
| 22 | `setup.py` : `offline()`, `--offline`, `STRATA_OFFLINE`, `PREBUILT_URL = ""` | the installer never reaches the network | still needed | upstream's `setup.py` has no offline mode (`grep -n offline setup.py` → prose only) | keep; upstream's `setup.py` is 9 133 lines against the fork's 2 079, so this is a re-apply, not a merge |
| 23 | `serve/telemetry.py` (+179) | NVML throttle reasons and clocks, PSI/steal/swap, BAR1, the power-policy violation time | still needed | upstream's `serve/telemetry.py` (657 lines) has none of it | keep; re-apply on top of upstream's file, which also has the AMD and Metal backends |
| 24 | `serve/server.py` : `_telemetry_extra` | the decode's expert-cache hit rate and the draft acceptance in the metrics | still needed | upstream's `serve/server.py:4341` `start_telemetry` passes `tok_s`, `tok_s_mean`, `prefill_tok_s_mean` only | keep |
| 25 | `tools/report_fit.py` (new, +392) | the fit report: the VRAM/RAM/PCIe budgets and the decode's shape | still needed | upstream has no `tools/report_fit.py` | keep |
| 26 | `data/draft_vocab.bin` + `tools/draft_vocab.py` | the CJK draft vocabulary | already upstream | upstream's `data/draft_vocab.bin` is **byte-identical** (md5 `4135aad364e18d71caec866dc37d34e7`); upstream's `tools/draft_vocab.py` is 146 lines against the fork's 94 and adds `--corpus` and the Cyrillic group | nothing to carry; upstream's tool is newer |
| 27 | `tools/measure.py`, `tools/reps.py`, `tools/sweep_ctx.py` (new, #11) | the measurement harness: one self-describing CSV row per measurement, three reps with a distinct prompt seed each, the depth curve | still needed | upstream's `tools/strata_bench.py` and `bench/bench_vs_llama.py` | upstream's suite writes a shareable report (`README.md` + `results.json` under `bench/results/`), not the fork's 38-column CSV row per arm; the reused-prefix guard (a rep whose prefix came back cached is dropped) has no upstream counterpart |

## The evidence, area by area

### 1. The no-blob-assembly CPU kernel path (rows 7, 8, 9, 16)

**Upstream 0.1.47 has the outcome, by a different mechanism, and it is the default on Linux.**

Upstream's decode dispatch asks the source for the expert's three tensors where they lie, and hands the pool a
per-job layout whose offsets are the *pointer distances* (`src/core/expert_source.cpp:5096`):

```cpp
const bool zc = d.cold_mode >= 3 && native && d.src->zc_roles(d.layers, e, zp);
const uint8_t* b = zc ? zp[0] : d.src->blob(d.layers, e);
...
if (zc) {   // 149-cold mode 3: the gate rows are the blob; up and down at their distance in the mapping
    strata::kernels::cpu::NativeFmt& f = d.zc_fmt[(size_t) jo];
    f = lay.fmt[(size_t) d.layers];
    f.up_off = (size_t) ((uintptr_t) zp[1] - (uintptr_t) zp[0]);     // modular: the tensors' order
    f.down_off = (size_t) ((uintptr_t) zp[2] - (uintptr_t) zp[0]);   // in the file does not matter
    nj.fmt = &f;
```

The pool is unchanged (`src/kernels/cpu/pool.cpp:1226` `ExpertPool::drain` still reads `mjobs_[e].blob` and
`+ nfmt->up_off`), because the arithmetic it already does lands on the mapped slices. The fork instead gave the
pool three base pointers (`nslice[3]`) and added `_at` kernel entry points so the kernels could take them. Both
end at "the CPU pool reads the gate, up and down rows where they lie"; upstream's needs no kernel change and no
new field in `ExpertJobMulti`.

**It is on by default here.** `src/core/expert_source.cpp:2206`:

```cpp
const int mode = mode_env >= 0 ? mode_env : (linux_file_defaults() ? 4 : 0);
```

`linux_file_defaults()` is true for the GGUF read in place (`include/strata/core/expert_source.hpp:1012`), so the
unset default is mode 4 — zero-copy. The start-up line says so (`src/program/generate.cpp:5673`):
*"page-cached experts computed from the mapping (STRATA_COLD_OVERLAP=4)"*.

**The scope is narrower than the fork's.** Upstream's zero-copy needs the expert's pages **whole** in the page
cache (`resident_sampled_n`, `src/core/expert_source.cpp:956`); the rest is read into a stage buffer. The fork's
`slices()` hands out the mapped pointers whatever the page cache holds. Upstream also restricts the zero-copy
decode path to `native` packs and to the GGUF-in-place tier; the fork's `slices()` is per-source, so it covers
whatever source it is asked of.

**Verdict: superseded.** Drop `iq256_gu_rows_at`, `iq512_gu_rows_at`, `native_gu_rows_at`, `native_down_rows_at`,
`ExpertJobMulti::nslice` and the `ExpertPool::drain` change; keep upstream's `zc_roles` path and its
`STRATA_COLD_OVERLAP` off switch (which replaces the fork's `STRATA_NO_SLICE_VIEW`).

### 2. The `materialize` / `stable_blob` expert-I/O seam (rows 1, 2, 3, 10)

**Upstream's blob-pointer contract is the fork's contract, plus a per-expert answer to "may I keep this?".**

`include/strata/core/expert_source.hpp:182-195`:

```cpp
/// The pointer only has to stay valid until the next `blob()` call: with `h = 0` every expert is computed
/// immediately and nothing is retained.  A CACHING source must return pointers into the cache, not into a
/// reused staging buffer - otherwise the pool would read the next expert's bytes while computing this one.
virtual const uint8_t* blob(int64_t layer, int64_t expert) = 0;
/// A blob pointer that stays valid (not recycled) for as long as the source is open ...
virtual const uint8_t* blob_stable(int64_t layer, int64_t expert) { return blob(layer, expert); }
/// The pieces (up to 3) a blob consists of when the source can hand them out where they already are ...
virtual int blob_parts(int64_t layer, int64_t expert, BlobPart* out) { ...; return 0; }
```

and `:224-228`:

```cpp
/// CS-T: whether `blob(layer, expert)` would be assembled into a short-lived buffer ... Such a pointer
/// stays valid for the layer it was asked in and the next one or two; a consumer that keeps a blob longer (the
/// prompt path's stager queues a whole chunk) copies it with `copy_blob` instead.
virtual bool transient(int64_t layer, int64_t expert) const { ...; return false; }
```

So upstream has the fork's three ideas under upstream's names:

| the fork | upstream |
|---|---|
| `blob_pointer_stable(src)` — a class-level "may I keep this pointer?" | `transient(layer, expert)` — a **per-expert** answer, false when the expert is in the RAM copy |
| `materialize_expert(src, layer, expert, dst, bytes)` | `copy_blob(layer, expert, dst)` / `copy_blobs(layers, experts, dst, n)` |
| `ExpertSource::slices()` | `ExpertSource::blob_parts()` |

`FileExpertSource::transient` (`src/core/expert_source.cpp:3294`) is false for the experts that the RAM copy holds
and true for the file-tier ones — finer than the fork's class-level flag, which was false for the whole mapped
source.

**Does upstream's prompt path hold blob pointers across a plan? Yes — but only pointers that are stable by
contract.** `src/prefill/prefill.cpp:2933`, the streamed walk:

```cpp
if (m.src->transient(l, e)) {   // CS-T: copied by the source into the stager's buffer
    job = (int) js.size();
    js.push_back({nullptr, (size_t) lay0.blob_bytes(l), m.src, (int32_t) l, e});
} else {
    b = m.src->blob_stable(l, e);
    ...
```

and the stager materializes at copy time (`src/prefill/prefill.cpp:542` and `:644`):

```cpp
struct Job { const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = 0, e = 0; };
...
if (nr > 0 && !from->copy_blobs(rl, re, rd, nr)) {
```

**The fork's bug shape is not present upstream.** The fork's streamed walk called `blob()` for 19 778 experts in
one chunk and kept the pointers; upstream's keeps a pointer only for a source that says the blob is stable
(`blob_stable`), and for a transient source it keeps the *(layer, expert)* pair and copies at copy time. The
staged path is the same (`src/prefill/prefill.cpp:4396`).

**Verdict: the fork's fix is no longer needed in its own shape, and the fork's free functions are redundant.**
Take upstream's `transient` / `blob_stable` / `copy_blob(s)` / `blob_parts` and delete
`include/strata/core/expert_io.hpp` and the three free functions.

One consequence worth writing down: upstream puts these **in the class**, as virtuals. The fork's plan forbids that
for *this* build (§"The build on this host": *"Never add a virtual to a class in this build. The vtable is frozen
in the CUDA objects, so a new virtual shifts the slots and every caller lands on the wrong one ... New behaviour
goes in as free functions that dispatch internally ... and the class itself stays as it was"*) — which is exactly
why the fork's seam is free functions and not virtuals. The fork's own delta nevertheless adds
`ExpertSource::slices()` (row 2), a virtual on the same class, so the delta already breaks the rule the plan
states. Landing on upstream rebuilds every object, so the hazard goes away — but it means the fork's delta is
**not** a safe patch set to apply on top of 0.1.47. It has to be re-made against upstream's classes.

### 3. The ≥ 2048 chunk prompt-path corruption (rows 10, 11)

**The corruption is not reproducible upstream, and upstream's fix is equivalent to the fork's.**

The fork's corruption was a deterministic logic bug: the streamed walk kept 19 778 `blob()` pointers, the mapped
source's 64-slot staging ring wrapped after 64, and every copy but the first 64 carried a different expert's
weights (plan §4b: *"strata dbg: stream plan: 19778 entries, 19778 pinned (64 distinct)"*).

Upstream's streamed walk cannot hold such a pointer: a transient source is copied by the source into the stager's
buffer at copy time (quoted above), and a non-transient source returns a pointer that is stable for as long as the
source is open. So the class of bug is gone, not just its symptom.

**Upstream's thresholds are different, and the fork's arm is not needed.**

- Upstream's `stream_all_min()` default is **1024**, not 2048 (`src/prefill/prefill.cpp:179`:
  `constexpr int64_t kStreamAllMinDefault = 1024;`). Upstream streams from 1024 tokens on, where the fork streamed
  from 2048.
- Upstream's knob for "keep every chunk on the routed-only staging path" is the ring itself
  (`src/prefill/prefill.cpp:325`): `if (v && r == STAGE) return STAGE;  // Explicit opt-in to routed-only staging,
  including large chunks.` — i.e. `STRATA_PREFILL_RING=8`). `STRATA_PREFILL_STREAM_MIN` moves the threshold.

So the fork's `STRATA_PREFILL_STREAM=0` arm is superseded by `STRATA_PREFILL_RING=8`, and it stops being a
correctness guard: upstream's streamed walk is correct.

**Verdict: superseded.** Carry `STRATA_PREFILL_RING=8` (or the threshold knob) into the production script; drop
`STRATA_PREFILL_STREAM=0`. Re-measure the chunk sweep afterwards: upstream's streamed walk is a different path
from the fork's staged one, and the fork's numbers (219 tok/s at chunk 4096 staged) were measured on the fork's
own code.

### 4. The `pread` read path and the readahead advice (rows 4, 5, 12)

**Upstream has both, and upstream's is on by default on Linux.**

Upstream's `copy_from_files` (`src/core/expert_source.cpp:1757`) preads the expert's role spans straight into the
destination at the blob offsets, and falls back to the mapping when the page cache already holds the pages:

```cpp
if (io_pf_ && res < sp[i].n && sp[i].fd >= 0 && !(dec && !gate_open())) {
    const bool ok = pread_full(sp[i].fd, dst + sp[i].at, sp[i].n, sp[i].off);
```

That is the fork's `read_into()`, plus the residency probe (`mincore`), plus the gate.

Upstream's I/O prefetch gate is `STRATA_IO_PF_GATE` (`src/core/expert_source.cpp:1151-1155`,
`include/strata/core/expert_source.hpp:995-1000`): the decode's read-ahead runs only while the page cache can hold
enough of the file tier, checked every 16 decode windows, closing below 0.55 and opening above 0.65. The prompt
path is not gated.

The readahead advice is `advise_pairs` (`src/core/expert_source.cpp:2318`), which uses
`strata::platform::advise_willneed` → `madvise(MADV_WILLNEED)` on the mapping and `posix_fadvise(POSIX_FADV_WILLNEED)`
on the fd (`src/platform/memory.cpp:213-228`) — the same kernel hint as the fork's `advise_layer`, at expert
granularity. With the router lookahead on, `warm()` (`:2956`) warms the *predicted* experts of the next layers.

**Defaults on this box** (`src/program/generate.cpp:5657-5690`): with the GGUF read in place, `STRATA_IO_PREFETCH`
is on by default (`linux_io_defaults()` is true for that tier), `STRATA_COLD_OVERLAP` defaults to 4, and the gate
is on unless `STRATA_IO_PF_GATE=0`.

**Verdict: row 4 already upstream; rows 5 and 12 superseded.** Delete `read_into`, `advise_layer` and the
`advise_experts` calls; keep upstream's io prefetch, its gate and its `warm`.

### 5. The RAM/SSD-aware prompt chunk (no local row; upstream only)

**The fork has nothing equivalent, and there is no conflict.**

Upstream 0.2.0's `STRATA_PREFILL_HOST_PLAN` prices the prompt chunk against the host: the page cache's room, the
RAM copy, the drive's read rate and the PCIe rate (`src/program/generate.cpp:7641-7720`, the plan in
`include/strata/program/prefill_plan.hpp`). The release note (`docs/release-notes-0.2.0.md:61`): *"Where today's
chunk would make the file set bigger than the page cache, the engine picks a smaller one."*

It is **advisory and it does not fight an explicit `--prefill`**: the plan's own guard is
`if (!o.prefill_auto || chunk <= 0 || ...) return chunk;` (`src/program/generate.cpp:7653`), and `o.prefill_auto` is
true only for `--prefill auto` (`src/program/generate.cpp:2559`). So the fork's production `--prefill 4096` keeps
its chunk and the host plan stays out of the way; `--prefill auto` on 0.1.47 would price the chunk against the
70.75 GiB of shards and ~42 GB of free RAM — which is the same arithmetic as the fork's own §4b conclusion, done by
the engine.

**Verdict: nothing to carry, nothing to conflict with.** One thing to decide: whether production should move to
`--prefill auto` (letting the engine price it) or keep the explicit `--prefill 4096`.

### 6. The pool worker count (no local row; the fork's `--pool-workers 5`)

**Upstream 0.1.47 implements the 0.2.0 rule, and on this guest it still over-counts. `--pool-workers 5` stays.**

Upstream's plan is `include/strata/kernels/cpu/pool_plan.hpp:76` `plan_pool_workers`: every physical core of the
host's socket, less the host's own core, less one more on a CPU of 16 cores or more, capped at 32, bounded by a
container's CPU quota. Upstream 0.2.0's release note (`docs/release-notes-0.2.0.md:62`): *"CPU worker counts follow
the physical cores (host socket, container quota, cap 32) ... with as many workers as logical threads decode fell to
0.65-0.73 of the default on a 6-core and a 32-core box."*

**What this guest reports.** Twelve vCPUs, and the guest's sysfs gives each of them its own `core_id` and a
`thread_siblings_list` that names only itself:

```
cpu0: siblings=0 core_id=0 pkg=0     ...     cpu11: siblings=11 core_id=11 pkg=0
```

Upstream's Linux topology code dedupes on the (package, core) pair
(`src/kernels/cpu/pool.cpp:473-490`: `const std::pair<long, long> key{cl.pkg, cl.core};`), so it counts **12
physical cores**, not 6 — the guest does not expose its SMT siblings to anybody, upstream included. There is no
cgroup CPU quota on this box (`/sys/fs/cgroup/cpu.max` does not exist), so the quota bound does not apply either.

The plan therefore computes `cores_per_package = [12]` → `n = 12 − 1 = 11` (11 < 16, so no reserve) → **11 workers**,
and `pick_workers` (`src/kernels/cpu/pool.cpp:802-816`) returns `min(11, worker_cores.size() = 11) = 11`. The fork's
0.1.27 engine does the same thing by a shorter road (the fork's `src/kernels/cpu/pool.cpp:179-180`:
`n_ = n_workers > 0 ? n_workers : (int) cores.size();`), which is why the box needs `--pool-workers 5` today.

So the upstream 0.2.0 release-note claim does **not** rescue this guest: it fixes the "logical threads" count on
machines whose sysfs tells the truth, and this one does not. Upstream also warns rather than forces
(`pool_workers_warning`, `pool_plan.hpp:126`), and `--pool-workers 5` is *below* the plan here, so it runs
silently.

**Verdict: still needed.** `--pool-workers 5` stays in the production script after the upgrade, and the reason is
now documented rather than folklore: the guest's sysfs reports 12 cores.

### 7. The CJK draft vocabulary (row 26)

**Upstream 0.1.47 already carries it, byte for byte.**

`data/draft_vocab.bin` is identical in the fork and in upstream 0.2.2 (md5 `4135aad364e18d71caec866dc37d34e7`,
425 196 B). Upstream's `tools/draft_vocab.py` is 146 lines against the fork's 94 and adds the `--corpus` mode and
the `cyrillic` group (upstream also ships `draft_vocab_en.bin`, `_fr.bin`, `_cyrillic.bin`).

**Verdict: already upstream.** Nothing to carry; take upstream's tool.

### 8. The telemetry, the fit report and the measurement harness (rows 23, 24, 25, 27)

**All three are fork-only artifacts, and all three stay.**

`serve/telemetry.py`: the fork adds the NVML clock-throttle reasons (with the driver's two past `0x100` decoded),
the SM/memory clocks, the memory temperature, the power-policy violation time, BAR1, the PCIe replay counter, and
a `_Linux` reader for the pressure-stall times, the CPU steal, the swap rates and the major-fault rate. Upstream's
`serve/telemetry.py` (657 lines against the fork's 438) has none of that — it has the AMD and Metal backends
instead. Upstream's `serve/server.py:4341` `start_telemetry` passes `tok_s`, `tok_s_mean` and
`prefill_tok_s_mean`; the fork's `_telemetry_extra` adds the decode's expert-cache hit rate and the draft
acceptance, which upstream does not report.

`tools/report_fit.py` (new, 392 lines) has no upstream counterpart at all: upstream's `tools/` has no
`report_fit.py`.

The measurement harness (`tools/measure.py`, `tools/reps.py`, `tools/sweep_ctx.py`, from #11) is likewise
fork-only. Upstream's `tools/strata_bench.py` and `bench/bench_vs_llama.py` measure the same engine but write a
**shareable report** — a `README.md` and a `results.json` under `bench/results/` — not the fork's 38-column CSV
row per arm, and they have no reused-prefix guard: the fork's `tools/reps.py` drops a repetition whose prefix came
back cached, which is the difference between a prefill number and a cache hit (measured at 30 408 prompt tokens:
695.6 tok/s on the first rep, then 30 403 of 30 408 tokens *reused*). That guard is the plan's protocol, and it
survives the upgrade unchanged: the harness talks to the engine over HTTP and reads its own `strata serve:` line,
so it does not care which engine version is behind the port.

**Verdict: all still needed.** They are re-applies, not merges: upstream's telemetry and server files are
substantially larger and are rewritten upstream.

### 9. The remaining local edits (rows 16-21)

- `STRATA_NO_SLICE_VIEW` (row 16): upstream's own off switch is `STRATA_COLD_OVERLAP=0`. Drop.
- `expert_layout.hpp` / `expert_layout.cpp` (row 17): upstream's `native_experts.txt` is **v4** with one
  comma-separated `gate,up,down` shard column (`src/kernels/cpu/expert_layout.cpp:453-479`,
  `include/strata/kernels/cpu/expert_layout.hpp:30` — *"Per role because a shard boundary can fall inside a
  layer"*). The fork's v3 (three vectors) is superseded. The pack that produced the fork's `native_experts.txt` has
  to be **re-packed** with upstream's `tools/iq_pack.py` (row 18) so the file is v4.
- `--resident-expert-tier-mib` (row 6): superseded by `--resident-budget-gib`.
- The `arena_mib` report (row 20): superseded by upstream's `src.resident_bytes()`.
- `--host-register-mib` (row 21): the fork's usage text advertises a flag that **no parser implements** — one hit
  in the whole tree, the usage line itself. Drop the line; upstream has no such flag.

## What the upgrade therefore looks like

In order. The tree changes here; the measurements come later (the plan's own protocol: three reps, medians, the
engine's own `strata serve: prompt` line).

1. **Take upstream 0.1.47's engine tree as the base**, not the other way round. The fork's delta touches 23 source
   and tool files against upstream files that are 2-5x larger (`src/prefill/prefill.cpp` 1 993 → 5 117 lines,
   `src/core/expert_source.cpp` 1 760 → 6 388, `src/program/generate.cpp` 5 166 → 16 697,
   `include/strata/core/expert_source.hpp` 550 → 1 351). Cherry-picking the fork's commits onto upstream would
   fight every one of those files; starting from upstream and re-applying the few survivors is the smaller job.
2. **Delete** the fork's `include/strata/core/expert_io.hpp` and its three free functions; take upstream's
   `transient` / `blob_stable` / `copy_blob` / `copy_blobs` / `blob_parts` instead. Delete the fork's
   `NativeMappedExpertSource` (the class and its `open`/`close`/`blob`/`slices`/`read_into`/`advise_layer`/
   `build_tier`/`read_expert_bytes`); take upstream's `FileExpertSource` in GGUF mode.
3. **Delete** the fork's CPU-kernel in-place path: `iq256_gu_rows_at`, `iq512_gu_rows_at`, `native_gu_rows_at`,
   `native_down_rows_at`, `ExpertJobMulti::nslice`, and the `ExpertPool::drain` change. Take upstream's `zc_roles`
   path with `STRATA_COLD_OVERLAP` (default 4 on Linux). The fork's `_at` entry points are **not** needed: upstream
   reaches the mapped slices by patching the job's `up_off`/`down_off`.
4. **Delete** the fork's `STRATA_PREFILL_STREAM=0` arm and its `advise_experts` calls; take upstream's
   `STRATA_PREFILL_RING` / `STRATA_PREFILL_STREAM_MIN` and upstream's io prefetch, gate and `warm`.
5. **Re-pack** the model's `native_experts.txt` with upstream's `tools/iq_pack.py` (v4's `gate,up,down` column).
   The fork's v3 file will be **refused** by upstream's loader, loudly ("*the shard column is one name or
   gate,up,down, not: ...*").
6. **Re-apply the fork-only pieces**, each on top of upstream's file:
   - `serve/telemetry.py`: the NVML throttle reasons and clocks, the `_Linux` reader (PSI, steal, swap, major
     faults), BAR1, the violation time, and the new history keys.
   - `serve/server.py`: `_telemetry_extra` (the expert hit rate and the draft acceptance).
   - `setup.py`: `offline()`, `--offline`, `STRATA_OFFLINE`, and the empty `PREBUILT_URL`.
   - `tools/report_fit.py`: unchanged; it is standalone.
   - `tools/measure.py`, `tools/reps.py`, `tools/sweep_ctx.py`: unchanged; they talk to the engine over HTTP and
     read its own timing line, so they are engine-version independent.
   - `src/program/generate.cpp`: `ExpertDispatch::hit_launched` and the "R4 overlap" report that says the hit path
     never ran.
   - `src/prefill/prefill.cpp` and `src/core/expert_source.cpp`: the three diagnostic arms
     (`STRATA_PREFILL_DBG`, `STRATA_DBG_BLOB`, the hit-path debug print).
7. **Keep** `--pool-workers 5` in the production script, and keep `STRATA_PREFILL_RING=8` (or
   `STRATA_PREFILL_STREAM_MIN`) until the chunk sweep is re-measured on 0.1.47.
8. **Re-measure** the chunk sweep (the fork's 110 → 219 → 225 tok/s at chunk 1024 → 4096 → 8192 was measured on
   the fork's own staged path) and the decode (the fork's 27-40 tok/s, the pool at its AVX-2 ceiling). Upstream
   changes the decode's read path, the pool's worker count and the expert tier, so the old numbers do not carry.

### Risks

- **The vtable hazard is the big one, and it cuts both ways.** The fork's delta adds a virtual to `ExpertSource`
  (`slices()`), which the plan's own rule for this build forbids (§"The build on this host"), and the free-function
  seam (`expert_io.hpp`) exists only because of that rule. Landing on upstream rebuilds every object, so the
  hazard goes away — but it means the fork's local delta cannot be applied as a patch set on top of 0.1.47. It has
  to be re-made against upstream's classes, and anything re-made has to be re-measured. (`ExpertDispatch` is a
  plain host-side struct — no `.cu` in the tree includes it — so `hit_launched` is a field, not a vtable slot.)
- **The build tree.** The tree was configured against `/src` (a container path); `ninja` cannot be used and
  `nvcc 12.6` cannot compile this host's GCC-16 libstdc++ headers. A 0.1.47 upgrade is a **full rebuild**, so the
  container's CUDA objects cannot be reused as they are — the constraint that forced the free-function seam is
  gone, but the rebuild has to be planned (and the binary copied before every relink: a failed link deletes
  `build/strata`).
- **The zero-copy decode path is new behaviour on this box.** Upstream's default `STRATA_COLD_OVERLAP=4` computes
  the page-cached experts from the mapping. On the fork's 70.75 GiB of shards with ~42 GB of free RAM, that is a
  different page-cache behaviour than the fork measured. The fork's `STRATA_NO_SLICE_VIEW` arm is the A/B that
  upstream's `STRATA_COLD_OVERLAP=0` replaces; keep the ability to turn it off in the production script for the
  first run.
- **The chunk sweep has to be redone.** Upstream's streamed walk (correct) is a different path from the fork's
  staged one, upstream's default `stream_all_min()` is 1024 rather than 2048, and upstream's ring is a byte budget
  (`ring_bytes()`) rather than the fork's slot count. The fork's "8192 is the best chunk" conclusion was measured
  on the fork's own path.
- **The pack format.** `native_experts.txt` v3 → v4 is a re-pack, and the re-packed file must land beside the
  model shards with the right per-role shard names (Swift's shards split the layers 13-47 into shard 2). A wrong
  name is a loud refusal, not a silent misread — but it does mean the model's pack directory changes.
- **The worker count does not improve.** Upstream's plan picks 11 workers on this guest, because the guest's sysfs
  reports 12 distinct cores. `--pool-workers 5` stays; the only thing the upgrade buys is the warning text and
  `--pool-cores`, which would let the operator pin the workers to one vCPU per physical core **by hand** — the
  engine cannot see the pairing.
- **The telemetry and the server are rewrites upstream.** `serve/server.py` is 1 798 lines in the fork and 8 486
  upstream; `serve/telemetry.py` 438 against 657. The fork's additions are small and additive, but they have to be
  re-applied by hand onto files that have moved a long way.

## What the execution found (2026-10-21, ticket #3)

The table above was the map; this is what the execution found, and it corrects two of its claims.

### Correction 1: the pack is **not** v4 for this model, and upstream's loader **does** read the fork's v3 file

Rows 17, 18 and step 5 say the fork's `native_experts.txt` is a v3 file that upstream's loader refuses, and that
upstream's packer writes a v4 file with a per-role `gate,up,down` shard column. **For this model that is not what
happens**, and the reason is in upstream's own packer (`tools/iq_pack.py`, `expert_layout`):

```python
files = ["" if w[3] == src else w[3].name for w in ws]
column = files[0] if len(set(files)) == 1 else ",".join(files)
n_split += len(set(files)) != 1
...
if n_split: head = "... v4 ..." else: head = "... v3 ..."
```

The v4 column is written **only when a shard boundary falls inside a layer** — one of a layer's three tensors is in
another shard than the other two (Unsloth's UD-Q4_K_XL: layer 11's down in shard 2, its gate and up in shard 3). In
Swift, every layer's gate, up and down are in the same shard (layers 0–11 in shard 1, 12–47 in shard 2), so
`n_split` is 0 and **the file stays v3**. Re-packed with upstream's packer, from the same two shards:

```
$ python3 tools/iq_pack.py --gguf .../Swift-...-00001-of-00002.gguf --out .../swift_iq3_xxs_0147
model shards: Swift-...-00001-of-00002.gguf, Swift-...-00002-of-00002.gguf
index.txt: 1079 tensors, 302 served natively, 0 in extra.bin, arena 1.43 GiB
conversions.json: 96 tensors converted to the engine's form (96 exact, 0 rounded; max |err| 0)
```

The new `native_experts.txt` is **byte-identical to the production's**, and so are `index.txt` and `dense.bin`:

```
$ diff swift_iq3_xxs/native_experts.txt swift_iq3_xxs_0147/native_experts.txt   # no output
$ cmp  swift_iq3_xxs/dense.bin          swift_iq3_xxs_0147/dense.bin             # no output
```

And upstream 0.1.47's own loader reads **both** (the loader is `expert_layout_load`, the function the engine calls
at start-up; the check is `src/kernels/cpu/expert_layout.cpp:453-479`):

```
/mnt/AI/Strata-data/packs/swift_iq3_xxs_0147
  LOADED: version v3, native 1, 48 layers x 512 experts, total 42912972800 B, largest blob 2329600 B
    layer 12: gate=Swift-...-00002-of-00002.gguf up=Swift-...-00002-of-00002.gguf down=Swift-...-00002-of-00002.gguf
/mnt/AI/Strata-data/packs/swift_iq3_xxs
  LOADED: version v3, native 1, 48 layers x 512 experts, total 42912972800 B, largest blob 2329600 B
```

The loader's own words: *"One name covers all three roles. When a shard boundary falls inside a layer the packer
writes `gate,up,down` instead (v4), an empty field meaning the --native shard."* — so a v3 file with one name per
layer is read as that name for all three roles, exactly as the fork's reader read it. The fork's file was never the
problem; the **re-pack is still worth doing** (it is upstream's packer that wrote the pack, and the pack directory
changes with it), but the refusal the table predicted does not happen, and the v4 column does not appear.

**So the pack's re-pack is "re-made as-is": the same bytes, from upstream's packer, in a new directory.**

### Correction 2: the worker count, measured with the engine's own code

The table's §6 is right, and the number is now measured rather than derived (§1b of the optimization plan):
the engine's own topology reader and `plan_pool_workers` say **11 workers** on this guest ("every physical core but
the host's"), and `--pool-workers 5` is below the plan, so the engine's own warning stays quiet.

### The build, exactly

The tree is upstream 0.1.47's, so it is a **full rebuild**, in the CUDA container (the host's nvcc 12.6 cannot
compile this host's GCC-16 libstdc++ headers — "user-defined literal operator not found" on `0.0bf16`):

```sh
podman build -t localhost/strata-build:12.8 - <<'EOF'
FROM docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build git ca-certificates python3 \
    && rm -rf /var/lib/apt/lists/*
EOF

podman run --rm --security-opt label=disable \
  -v /tmp/opencode/wt/t03:/src:rw -v /mnt/AI/build-0147:/build:rw \
  localhost/strata-build:12.8 bash -c '
    cd /build && cmake /src -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON \
      -DSTRATA_PREFILL_MMQ=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_WERROR=OFF \
    && ninja -j 8'
```

`--security-opt label=disable` is needed because this box has SELinux on and the container could not write to the
bind-mounted build directory otherwise. The **relink** rewrites the link line's `/usr/local/cuda-12.8` to
`/usr/local/cuda` (the host's 12.6), so the shipped binary binds the host's CUDA:

```sh
cmd=$(ninja -t commands strata | grep -F -- " -o strata " | tail -1)
cmd=${cmd//\/usr\/local\/cuda-12.8/\/usr\/local\/cuda}
eval "$cmd"
```

and the result is checked with `readelf -d` (RUNPATH `/usr/local/cuda/targets/x86_64-linux/lib`) and with
`/usr/local/cuda/bin/cuobjdump -lelf build/strata | grep -oE "sm_[0-9]+" | sort | uniq -c` → **65 sm_89, nothing
else** (the same for `-lptx`).

### The run: a separate tree, a separate port, and the GPU that is not there

The 0.1.47 engine runs from its own tree, **`/mnt/AI/Strata-0147`** (the live production stays at
`/mnt/AI/Strata`, untouched, and its 8 090 server keeps serving 0.1.27):

```
/mnt/AI/Strata-0147/build/strata          the engine (plus strata.known-good, the copy kept before every relink)
/mnt/AI/Strata-0147/serve/                 the 0.1.47 server (upstream 0.2.2's, with the fork's _telemetry_extra)
/mnt/AI/Strata-0147/strata_control/        the app's helpers the server imports
/mnt/AI/Strata-0147/tools/                the tokenizer module the server imports
/mnt/AI/Strata-0147/strata-iq3_xxs.json   the production configuration, on the new pack and the new binary
/mnt/AI/Strata-0147/run-iq3_xxs.sh         the launcher: --pool-workers 5 and its reason, STRATA_COLD_OVERLAP
```

The configuration is the production's, unchanged: the same model and the same two shards, `--expert-cache auto`,
`--prefill 8192`, `--spec 4 --spec-min-p 0.5`, `--mtp`, `--max-context 262144`, `--kv int8 --kv-resident 32768`,
`--pool-workers 5`, `--vision`, `--vram-reserve-mib 700`, `--mmap-experts`, `--adapt-every 32` — with the pack
pointing at the **re-packed** directory and the port at **8 091** (the live server keeps 8 090).

**The engine cannot serve on this box while the live production holds the card.** The 0.1.47 engine was started
with exactly that configuration and it got as far as the pack and the first VRAM allocation:

```
strata generate: native pack: /mnt/AI/Strata-data/packs/swift_iq3_xxs_0147 experts (largest blob 2.33 MB),
                 token embedding IQ3_S in mapped host memory (260 MiB, 0.2 s)
strata generate: cudaMalloc(1538035200) for the weight arena failed (out of memory): 200 MiB of 16024 MiB
                 VRAM free on this GPU. The arena is allocated first, before the KV and expert caches: another
                 program (or an engine that is still exiting) holds the rest
```

The card has 16 024 MiB; the live 0.1.27 engine holds **15 600 MiB** of it (its own log: *"9.12 GiB of VRAM"*
of expert cache, 1.78 GiB of projections, 1.43 GiB of dense weights, 835 MiB of MTP), so **200–400 MiB** are
free — the weight arena alone is 1.43 GiB. The 0.1.47 engine needs the same ~15.5 GiB the 0.1.27 one holds, so
the two cannot share the card. The production stayed up and served through the attempt (a live completion on 8 090
right after it). **The engine run therefore needs the live production stopped** — which this ticket does not do.


