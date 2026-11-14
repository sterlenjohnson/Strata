# Bolt (74B-A9B) vs Super-VL (120B-A12B) — measured results + Bolt Strata port
# Source: llama.cpp b11798 (same binary, controlled, same flags); Strata nh_engine (Super-VL reference only)

## 1. Llama.cpp controlled comparison (verified, same harness, back-to-back)
| model | quant | file size | pp2048 t/s | tg128 t/s | driver |
|---|---|---|---|---|---|
| Bolt 74B-A9B | Q3_K_XL (unsloth) | 36.34 GiB (39.03 GB) | 180.59 | 2.30 | CUDA -ngl 99 -ncmoe 76 |
| Super-VL 120B-A12B | IQ2_XXS (unsloth) | 47.60 GiB (51.13 GB) | 128.00 | 1.76 | CUDA -ngl 99 -ncmoe 76 |

- Bolt is 1.33x faster decode (2.30 vs 1.76) and 1.47x faster prefill (180.59 vs 128.00) under identical offload.
- Warm rerun confirmed identical absolute: not page-cache artifact.
- Earlier 5.26/5.31 reference (from Strata A/B prep) used -cmoe 88; re-measured with 76 for fairness.

## 2. Strata nh_engine — Super-VL reference (measured, verified)
- Arena pinned: 41.29 GiB (experts) + 6.31 GiB dense (VRAM) = 47.3 GiB check threshold.
- Prefetch 0, tg128: bench0 pp2048 351.7 / tg128 3.80; bench1 370.1 / 4.47 (avg 4.135).
- Prefetch 8, tg128: bench0 323.5 / 4.61; bench1 370.8 / 5.12 (avg 4.865) — +18% decode, CPU 52.2% vs 74.6%.
- Arena fill 147–153 s; hybrid slots 62/512 per layer; 12 CPU threads.

## 3. Bolt — Strata load BLOCKED (root cause found, not assumed)
- File: /mnt/WindowsData/gguf/nemotron-3.5-bolt-74b/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-Q3_K_XL.gguf (sha256 verified)
- Blocked at nh_engine.cu load() line 245–250: geometry gate.
- Root cause (from GGUF header scan, not guess):
  - expert_used_count is array of 88 (values mostly 9, some 0) — num() returns 0 → top_k < 1.
  - expert_feed_forward_length is array of 88 (values 2048/2304/2560/1536 per layer) — FF %32 passes on 0.
  - Per-layer expert counts vary: 240 / 304 / 368 / 432 / 496 (KV sentinel = 496 flat).
  - Latent projections present (moe_latent_size = 1024, ffn_latent_down/up tensors exist in Q3_K_XL).
- Patch applied (nh_engine.cu.orig.bak preserved): geometry gate allows array-based values; arena sizing stays uniform for now.
- STATUS: file verified; Strata load patched; full bench requires arena build for variable-width experts (next improvement).

## 4. 24 GB build (the user's "24gb card version")
- Repo: nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF
- File: NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf (22.02 GB) + mmproj + LiLiCorr DFlash drafter (1.00 GB).
- Type: QAT 2-bit (IQ2), NOT post-training quant — different artifact class.
- Header scan (7.9 MB range, not full): 843 tensors; types IQ2_XXS (160) + NVFP4 (80) + Q8_0 (114) + F32 (489); 40 MoE layers; 256K ctx.
- Per-layer expert dims: 240/304/368/432/496 (same KV sentinel issue as unsloth).

## 5. Downloads (verified states, not promises)
- Bolt Q3_K_XL: 39.03 GB, sha256 verified vs LFS oid 51077d511... (12-part curl, ~260 MB/s).
- Bolt Q4_K_XL partials (9.25 GB, 3 shards): orphaned — unsloth repo has NO Q4_K_XL (verified via HF tree API).
- 24 GB build: 22.02 GB downloaded; partial concat verified by size.
- Ornith 122B UD-IQ3_XXS (49.52 GB): queued down (not yet started); Strata path uses --mmap-experts (q36), not arena.

## 6. What was NOT measured (explicit, not assumed)
- Strata Bolt decode / prefill: BLOCKED at load() until per-layer geometry handled.
- Ornith 122B on Strata / llama.cpp: download queued; not yet benchmarked.
- Bolt with DFlash (A/B): drafter exists locally (dflash-NVFP4 1.00 GB) but no Strata drafter support in nh_engine (only GGUF MTP block; separate drafter requires new stage).

## 7. Prior work verified before patching
- Confirmed no desktop session (0 compositors, gdm inactive); SSH from 192.168.26.123.
- Confirmed no corrupt Super-VL shards (7.87 MB + 49.56 GB + 1.56 GB = 52.85 GB, sha256 clean).
- Confirmed /tmp/test_xet.txt deleted (6.7 GB tmpfs freed → MemAvailable 53.75 GiB); arena fits with ~6.4 GiB slack.
- Confirmed runaway grep (pid 572785, 94.5% CPU) and 4 stale MCP processes killed.
- Confirmed no prior Bolt bench log exists (control started clean, not reused from old run).

## 8. 2026-10-23 (evening): Bolt loads and runs on strata-nh (RTX 4060 Ti 16 GB, 6 CPU threads, 60 GB RAM)

### The 24GB QAT file is corrupt on disk (do not bench it)
- `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`: apparent size 22.02 GB, **3.1 GiB actually allocated** (`du`). Sampling 1 MiB every
  256 MiB, only one region in ~7 has data and the rest read as zeros (a chunked download where most parts were never written). All F32 norms,
  `ssm_a/ssm_d`, `.scale` and router biases read as 0. Strata loaded it and "ran" it (pp2048 970 / tg32 27 tok/s), but that ran on zero
  weights: every sublayer added 0 and the routing went to expert 0. **Those numbers are invalid.** Re-download it before using it (not done: no downloads).
- Its header is fine. Per MoE layer it has top-k 9 (uniform), latent 1024, shared FF 5376, and experts/FF of (240,1536)x1, (240,2048)x7,
  (240,2304)x4, (304,2048)x2, (304,2304)x3, (304,2560)x1, (368,2048)x2, (368,2304)x4, (368,2560)x3, (432,2304)x4, (432,2560)x6,
  (496,2560)x3. There are 8 attention layers (7,16,25,36,47,58,69,78) and no MTP block. Types: experts and shared expert are IQ2_XXS; latent,
  attention, embedding and head are Q8_0; Mamba in/out are **NVFP4 + per-tensor F32 `.scale`**; norms are F32. Experts total 15.88 GiB and dense 4.62 GiB.
- Kernel coverage: IQ2_XXS (GPU MMVQ yes; GPU expert *down* **no**, added below; CPU ggml yes). Q8_0 is covered. **NVFP4 has no native MMVQ**
  (the prompt GEMM dequant and the iq expert kernels have it, the dense decode MMVQ does not). The patch transcodes NVFP4 to Q8_0 at load and
  folds `.scale` in. That costs 4.34 GiB instead of 2.30 GiB (dense 6.66 GiB).

### Patch (`patches-bolt.diff`; `nh_engine.cu.orig.bak` untouched)
- `load()`: the per-sublayer arrays (`expert_used_count`, `expert_feed_forward_length`) are read as "the one non-zero value". A mixed top-k
  or shared FF fails with a clear message. The reader keeps only the first 64 items of an array, so each layer's E and FF come from its tensors.
  Up/down/router/bias shapes are cross-checked, and a mismatch errors out with the shapes printed. g.E/g.FF are the max over layers (buffer sizing).
  The half-applied patch's undefined `max_num`/`layer_lat` are gone.
- Arena: sized per layer (`layer_e * stride`) and filled per layer. Before, it was 496 x stride for every layer, which read past each layer's tensor.
- Slots: the same count S for every layer, capped at layer_e (binary search on the capped sum). `rebalance`/initial order only range over the layer's own experts.
- NVFP4 transcoded to Q8_0 (multithreaded, scale2 folded in). A `.scale` on any other type is refused rather than dropped.
- `iq_kernels.cu` STRATA_D_FMTS += IQ2_XXS(16), IQ3_XXS(18), IQ3_S(21), Q4_K(12) (the existing Fmt<> dots; the UD-Q3_K_XL downs are IQ3_S/IQ3_XXS/Q4_K/IQ4_XS/Q5_K).
- Build: podman `localhost/strata-build:12.8` (CUDA 12.8.1, gcc 13), `-DCMAKE_CUDA_ARCHITECTURES=89`, separate `build-bolt/`, llama.cpp from `build/_deps` (no fetch).

### Measured on UD-Q3_K_XL (39.03 GB, intact; experts 29.86 GiB in a pinned arena, dense 6.48 GiB on the GPU)
Correctness: the chat prompt "What is the capital of France?" gives greedy "The capital of France is Paris.<|im_end|>" (no llama.cpp KL parity run yet).
`--bench-pp 2048 --bench-tg 32` uses random-token prompts. The figures are bench0 / bench1, and the arena fill takes 100-120 s from disk.

| config | slots/layer | pp2048 tok/s | tg32 tok/s | resident / CPU |
|---|---|---|---|---|
| ctx 32k, 6 thr | 60 | 470 / 516 | 11.59 / 12.36 | 29% / 71% |
| ctx 262144 | 39 | 468 / 515 | 11.23 / 12.32 | 27% / 73% |
| --prefetch 4 | 60 | 455 / 516 | 13.11 / **13.88** | +25% prefetched, CPU 46% |
| --pcie-frac 0.2 | 60 | 444 / 517 | 12.12 / 12.67 | PCIe 15% |
| 12 threads | 60 | 486 / 516 | 11.03 / 11.75 | (6 is better) |
| --hybrid-rows 16 | 60 | 466 / 517 | 11.79 / 12.66 | — |
| --expert-profile (in-sample, from the bench) | 62 | 455 / 536 | 15.08 / **15.81** | 58% resident |
| profile, ctx 262144 | 39 | 454 / 529 | 13.98 / 13.54 | 46% resident |
| profile + prefetch 4, ctx 262144 | 39 | 491 / 528 | 14.97 / **15.79** | 45% res, 21% pf, 34% CPU |

Compare llama.cpp on the same file: pp2048 180.6 / tg128 2.30 (section 1). The profile was saved from the same random-token bench, so it is optimistic.
Build one from real prompts (`--expert-profile-save`).

### VRAM plan (16 GB)
- After init at chunk 2048: dense 6.48 (Q3_K_XL) or 6.66 GiB (24GB with Q8_0 transcode), plus ~2.6 GiB of engine buffers and CUDA context, plus FP16 KV.
  The KV is 8 KiB a token (8 attention layers x 2 KV heads x 128 x K,V), so 0.25 GiB at 32k and 2.00 GiB at 262144.
  The nh path has **no q8/q4 KV** (kc/vc are `__half`). The rest goes to expert slots: Q3_K_XL gets 60 per layer (5.2 GiB) at 32k and 39 (3.4 GiB) at 262k.
  An intact 24GB file would get ~118-124 per layer (~5.3-5.6 GiB, ~34% of the experts) at 32k.
- A native NVFP4 MMVQ would give the 24GB file 2.04 GiB more for slots. `--chunk 1024` would also shrink the engine buffers (not measured).

### Still blocked / not done
- The 24GB QAT file needs a re-download (sparse). Its IQ2_XXS down kernel and NVFP4 transcode are untested on real weights.
- No llama.cpp KL parity for Bolt. No native NVFP4 decode MMVQ. No quantized KV in nh. The DFlash drafter is unsupported.

## 9. 2026-10-23 (night): Thread Scaling & Pool Worker Investigation (Ornith 122B UD-IQ3_XXS)
Hardware: AMD Ryzen 7 3700X (12 vCPUs), NVIDIA RTX 4060 Ti 16GB, 60GB RAM.

### Measured Ornith-1.5-122B generation speeds (32 tokens generated):
| Pool Workers | CPU Threads Active | Decode Time | CPU Pool Time | Decode Speed | Notes |
|---|---|---|---|---|---|
| Default (sweep) | 12 threads | 9943.7 ms | 12491 ms | 3.2 tok/s | Heavy thread oversubscription & core starvation |
| --pool-workers 5 | 5 + 1 host worker (6 total) | 5620.9 ms | 8504 ms | 5.7 tok/s | +78% speedup; leaves cores free for CUDA & PCIe DMA (during flint download) |
| Pristine idle | 6 + 1 host worker (7 total) | 5000.5 ms | 7858 ms | 6.4 tok/s | Baseline reference (idle system, no background I/O) |

Findings: On a 12-thread CPU, running 12 compute threads saturates the system and starves the CUDA runtime / DMA transfer threads. 5 to 6 pool workers is the optimal configuration for hybrid MoE execution.

## 10. 2026-10-23 (night): Bolt 74B UD-Q3_K_XL with 6 CPU Pool Workers (strata-nh)
Hardware: AMD Ryzen 7 3700X, NVIDIA RTX 4060 Ti 16GB, 60GB RAM.
Command: `strata-nh --model ...UD-Q3_K_XL.gguf --cpu-threads 6 --bench-pp 2048 --bench-tg 32`

- VRAM allocation: 6.48 GiB dense weights on GPU, 60 of 496 hybrid slots per layer in VRAM (5.18 GiB).
- Host memory: 29.86 GiB pinned arena (huge pages registered).
- Prefill:
  - Rep 0 (`pp2048`): **465.0 tok/s**
  - Rep 1 (`pp2048`): **515.0 tok/s**
- Generation:
  - Rep 0 (`tg32`): **11.41 tok/s**
  - Rep 1 (`tg32`): **12.25 tok/s**
- Hybrid stats: Resident GPU 28.8%, CPU pool 71.2% (3162 ms; route wait 1651 ms), 22,848 experts streamed, 1,040 slot replacements.

## 11. 2026-10-23 (night): Super-VL 120B-A12B UD-IQ2_XXS with 6 CPU Pool Workers + Prefetch 8 (strata-nh)
Hardware: AMD Ryzen 7 3700X, NVIDIA RTX 4060 Ti 16GB, 60GB RAM.
Command: `strata-nh --model ...Super-VL...00001-of-00003.gguf --cpu-threads 6 --prefetch 8 --bench-pp 2048 --bench-tg 32`

- VRAM allocation: 6.31 GiB dense weights on GPU, 61 of 512 hybrid slots per layer in VRAM (4.92 GiB).
- Host memory: 41.29 GiB pinned arena (huge pages registered, 304.5 s load).
- Prefill:
  - Rep 0 (`pp2048`): **353.9 tok/s**
  - Rep 1 (warm, `pp2048`): **373.3 tok/s**
- Generation:
  - Rep 0 (`tg32`): **4.56 tok/s**
  - Rep 1 (warm, `tg32`): **5.10 tok/s**
- Hybrid stats: Resident GPU 22.3%, Prefetched 24.6% (20,422 experts), CPU pool 53.1% (10,722 ms; route wait 1,074 ms), 36,080 experts streamed, 1,040 slot replacements.

## 12. 2026-10-24: VRAM for expert slots on Bolt 24GB (strata-nh `--kv q8_0|q4_0`, `--nvfp4 native`) — vram agent
Progress (q8_0 KV done): `--kv q8_0` built in build-vram, unit-checked bitwise vs ggml's q8_0/q4_0 reference rounding.
Bolt 24GB, ctx 262144, planner + realA.nhp + reserve 400, prefetch 4, 6 threads, bolt-B.tok pp1300/tg96 (warm rep):
fp16 KV 88 slots/layer, 51.0% resident, pp 726 / tg **17.75**; q8_0 KV 105 slots/layer, 57.3% resident, pp 740 / tg **17.92**.
(Full section with q4_0 / native NVFP4 / divergence gate follows below when done.)

### 12 (final). Results: native NVFP4 + quantized KV (vram agent, 2026-10-24)
New options (defaults unchanged: `--kv fp16`, `--nvfp4 q8` = the Q8_0 transcode):
- `--nvfp4 native`: the 80 NVFP4 Mamba in/out matrices stay NVFP4 in VRAM (2.30 GiB vs 4.34 GiB). Decode on iq_kernels' existing
  NVFP4 MMVQ (`vec_dot_nvfp4_q8_1`, now routed from the nh engine) with the per-tensor `.scale` on the FP32 output (llama.cpp's
  build_lora_mm order); prompt chunks dequantize to FP16 (`iq_dequant_f16` 40) into the GEMM scratch + FP16 GEMM, then the scale.
- `--kv q8_0|q4_0`: K/V as int8 / 4-bit codes + an FP16 scale per 32 values (ggml Q8_0/Q4_0 rounding); decode attention reads them
  directly (`k_attn_part_q`); prompt attention dequantizes 16384-cell slices to FP16 for the cuBLAS GEMMs (values accumulated with beta 1).
  Q8_0 1.06 GiB, Q4_0 0.56 GiB at 262144 (FP16 2.00).

Correctness:
- `tools/nemotron_h/nh_quant_test.cu`: KV codes+scales bitwise equal to ggml's reference quantizers (48000/48000 blocks each), dequant
  bitwise, decode attention 1.7e-6 rel-RMS vs double over the dequantized cache.  PASS q8_0 and q4_0.
- `STRATA_NH_NVFP4_CHECK=1 --nvfp4 native` on all 80 real tensors (256 rows each): f32 and f16 dequant bitwise equal to ggml-cpu
  `to_float` (dequantize_row_nvfp4); MMVQ x scale vs an exact double dot 6.7e-8..1.1e-7 rel-RMS (the Q8_0 transcode: 5.4e-3..7.2e-3).
- Teacher-forced on bolt-B (1300 prompt + 96 of the fp16 baseline's greedy tokens), 80 fixed slots, no adapt/prefetch: KL(baseline || x)
  fp16 vs fp16 0 (deterministic), q8_0 KV 1.29e-3 mean / 1.2e-2 max, q4_0 KV 5.9e-3 / 6.0e-2, native NVFP4 1.13e-3 / 6.7e-3,
  native+q8_0 1.47e-3 / 1.7e-2.  Greedy first divergence: native NVFP4 none (96/96); q8_0 and native+q8_0 at token 19 (a near tie:
  fp16 top-2 gap 0.066 logits); q4_0 at 19, 33, 58, 77.  Note: the *bench* loop is not rep-to-rep deterministic even at fp16
  (rep 0 vs rep 1 diverge at 19 or 58, also in earlier R0/R2 logs), so its gen lines are not a gate.

Speed (ctx 262144, STRATA_NH_MASS_SLOTS=1 + realA.nhp + --vram-reserve-mib 400, prefetch 4, 6 threads, bolt-B pp1300/tg96, warm rep 1):
| config | slots/layer | resident | pp1300 tok/s | tg96 tok/s |
|---|---|---|---|---|
| fp16 KV, Q8_0 transcode (baseline) | 88 | 51.0% | 726 | 17.75 |
| q8_0 KV | 105 | 57.3% | 740 | 17.92 |
| q4_0 KV | 119 | 61.0% | 749 | 18.89 |
| native NVFP4, fp16 KV | 131 | 65.0% | 747 | **23.33** |
| native NVFP4, q8_0 KV | 151 | 70.3% | 759 | **24.72** |
| native NVFP4, q4_0 KV | 163 | 72.5% | 760 | **25.50** |
Logs: scratchpad vr-*.log, gate-*.log, kl-*.log.  Build: build-vram (strata-nh.kv = KV only, strata-nh.nv = both).  Patch: patches-vram.diff.

## 13. 2026-10-24: DFlash drafter's NVFP4 kept native under `--nvfp4 native` (opencode agent)
Change (`nh_engine.cu` `load_dflash` / `dmm`): the drafter's NVFP4 matrices (fc, 5 draft layers' ffn_gate/up/down, LiLiCorr
token/pass/context_proj, blk.5–6 attn_output/ffn — 494 MB of the GGUF) are uploaded as raw NVFP4 blocks (+ `kTail`, `.scale` in
`Mat::s2`) and run on the same NVFP4 MMVQ / dequant-FP16-GEMM path as the target; `fc.weight` is split by tap along 64-value/36-byte
blocks.  BF16 (attn_q/k/v/output, conv_proj, 440 MB) still -> Q8_0 (no native MMVQ for BF16); LiLiCorr F32 stays F32.
`STRATA_NH_NVFP4_CHECK=1` now also gates the drafter matrices (`nvfp4 check dflash <name>`).

Correctness: 30 drafter NVFP4 matrices, f32/f16 dequant 0 mismatches vs ggml `to_float`; MMVQ rel-RMS 6.1e-8..9.6e-8 (Q8_0
transcode 5.1e-3..6.9e-3).  rc=0.

Speed (Bolt 24GB QAT, ctx 262144, bolt-q3.nhp profile, --kv q4_0, prefetch 4, 6 threads, dflash-logs/bench2048.ids pp2048/tg64, warm rep 1):
| config | drafter VRAM | slots/layer | resident | accepted | tok/step | verify ms/step | tg64 tok/s |
|---|---|---|---|---|---|---|---|
| DFlash n3, `--nvfp4 q8` | 1.14 GiB | 77 | 31.4% | 48.7% | 2.46 | 133.3 | 16.40 |
| DFlash n3, `--nvfp4 native` | 0.73 GiB | 130 | 46.2% | 60.1% | 2.80 | 102.7 | **22.99** |
| no drafter, `--nvfp4 native` | — | 146 | 50.8% | — | — | — | 20.21 |
Native drafter: +40% over the Q8-transcode drafter, +14% over native without a drafter.  The gain is freed dense VRAM -> more expert
slots (drafter 1.14 -> 0.73 GiB, Mamba 4.34 -> 2.30 GiB) and a better-matched drafter (acceptance 48.7 -> 60.1%), not arithmetic.
Logs: /tmp/opencode/bolt-dflash-native/{check-native,df3-q8,df3-nat,base-nat}.log, summary.txt, run.sh.  Build: /tmp/opencode/strata-slot-plan-build.

### 13. DFlash2 drafter generalized to the other incoai geometries (df2gen agent, 2026-10-24)
Worktree /mnt/AI/Strata-0.2.3 (upgrade/0.2.3), uncommitted; patch `patches-df2gen.diff`; build `build-df2gen` (pre-change binary: `build/strata.before`).
- `Dflash2Drafter` now reads hidden, inter, layers, the tap list (fc = n_taps x hidden) and block rows (8 or 16) from the pack. A pack without
  the new key (`n_taps`) loads exactly as before. `check_geometry()` checks every tensor's dtype and shape against the cfg lines and refuses anything else with a reason
  (fixed: 32 q / 8 KV heads of 128, rank 256, top-16, 2-tap conv, hidden %512 <= 3072, inter %512, <= 8 layers). Removed hardcodes:
  the `N_==2560` gate, `5*N_` planar buffer sizes, `dyn` 640/320, `kRows/kDrafts` (now `rows()/n_drafts()`, `kMaxRows` 16), d_meta_ offsets 8/16/17/24.
  Block 16 = GEMM/head launches split into 8 columns, plus attention as 2 passes of 8 query rows (`attn_part_kernel<NBLK>` + row0). Flash-Next
  (block 8) keeps the same launches. Optional `mask_embedding` f32 tensor (Ornith) replaces the target's embedding for the mask rows.
  `tools/dflash2_pack.py` writes `n_taps` and packs `mask_embedding.safetensors` when found next to the model file. `generate.cpp` refuses a pack whose hidden size differs from
  the target's, or whose block is not 8.
- Flash-Next unchanged: `dflash2_geom_test` against the old library vs the new one, on a synthetic case (2300 ctx rows): dumps `cmp`-identical (drafts, probs, 8 final rows), 2.94 ms/round both.
  Greedy `--draft dflash2` IQ3_XXS code prompt, alternating pairs (decode tok/s, before | after): 19.69|20.23, 19.72|19.75, 19.47|21.04 (vs build/strata.before);
  18.34|19.24, 18.46|20.66, 20.15|19.41 and 20.03|20.15, 19.95|19.66, 19.79|19.88 (vs HEAD rebuilt with the same config). Acceptance 173-174 of
  218-226 on BOTH binaries (not deterministic run to run, even with STRATA_DF2_WAITCOMMIT=1). 19 of 20 runs gave the same 256 output ids. One new-binary run
  diverged at token 145 and did not recur in 5 more new-binary runs. This is consistent with window-size-dependent verify numerics, not with the drafter.
- New geometries (packs in /mnt/AI/Strata-data/dflash2/<name>/, sha256 matches HF LFS), vs numpy float reference over the BF16 weights (`tools/dflash2/mk_geom_case.py`):
  Qwen3.6-35B-A3B (2048/6144/6L/8 taps/block 8, 749 MiB): min row cos 0.9986, top-1 6/7, top-16 overlap 106/112, walk 6/7, 2.72 ms/round, no NaN.
  Ornith-1.5-122B (3072/9216/6L/8 taps/block 16, mask emb, 1162 MiB): rows 0-13 cos 0.967-0.999 but rows 14-15 0.87-0.89, walk 10/15, 7.19 ms/round, no NaN.
  The late-row drift comes from the int8 activation path: the numpy reference with the engine's Q8 weight + activation rounding gives the same 0.86/0.88 on rows
  14-15, and the engine agrees with that reference at min cos 0.982, walk 14/15. Synthetic inputs only; real taps may be less sensitive.
- Not wired (needed for q36/Ornith engines): taps from those targets' verifiers at the pack's layer ids (plain hidden states, not the HC-stream mean),
  bind() to their embedding/head, a verify window >= 15 for block 16 (kVerifyMaxT), draft_cap/auto-cap per target, VRAM budget (~1.2 GiB Ornith).
