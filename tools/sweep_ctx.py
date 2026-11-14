#!/usr/bin/env python3
"""Decode/prefill degradation curve, one CSV row per depth, in one growing session (prefix reuse).

    python3 tools/sweep_ctx.py [--depths 2000,4000,...] [--out FILE]

One growing session: every depth is asked in the same session, with the same seed, so the corpus order stays the
same and the engine reuses the previous prefix - the deeper rows pay only the delta.  That reuse is the point of
the sweep, so the harness's reused-prefix warning is off here; measure.py's --seed guard is for repeated
INDEPENDENT measurements, not for a growing session.

Dependencies (the running installation's paths; measure.py's flags move them):
  - corpus: /mnt/AI/Strata/docs, the .md files under it (the prompt's text)
  - engine log: /mnt/AI/Strata/strata-iq3_xxs.log, where the rates come from
  - port 8090, the running engine's OpenAI-compatible endpoint
  - CSV: bench/results/2026-10-21-iq3_xxs-4060ti.csv, the row per depth

Standard library only.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure as M  # noqa: E402

# the last depth is the model's own limit: build_prompt asks for ~1.22x the requested tokens, so 215000
# lands at ~262 K tokens - the 256144-cell budget
DEPTHS = [2000, 4000, 8000, 16000, 32000, 64000, 96000, 128000, 192000, 215000]
KEYS = ("label", "prompt_tok", "reused_tok", "prefill_tok_s", "ttft_ms", "decode_tok_s", "hit_pct",
        "kv_vram_pct", "gpu_util_pct", "gpu_power_w", "cpu_busy_cores", "ssd_read_mbs", "ram_avail_g")


def main():
    ap = argparse.ArgumentParser(description="The depth curve: one row per depth, in one growing session.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depths", default=",".join(str(d) for d in DEPTHS),
                    help="comma-separated prompt token counts")
    ap.add_argument("--out", default=M.OUT, help="the CSV to append to")
    a = ap.parse_args()
    depths = [int(x) for x in a.depths.split(",") if x.strip()]

    print("  ".join(f"{k[:11]:>11}" for k in KEYS))
    for d in depths:
        try:
            row = M.measure(f"ctx{d // 1000}k", d, max_new=48, notes="degradation sweep, prefix reuse",
                            out=a.out, warn=False)
        except Exception as e:  # noqa: BLE001
            print(f"ctx{d // 1000}k FAILED: {type(e).__name__}: {e}")
            break
        print("  ".join(f"{str(row.get(k, ''))[:11]:>11}" for k in KEYS))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
