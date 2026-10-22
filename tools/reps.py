#!/usr/bin/env python3
"""N repetitions, N distinct prompt seeds, one median - the plan's "three reps, median" as a single command.

    python3 tools/reps.py --label "decode-baseline" [--tokens 300] [--max-new 300] [--reps 3] [--seed-base 11]

Every repetition is a full harness measurement (tools/measure.py), so it appends the same self-describing row to
the same CSV; only the prompt seed differs.  The median reported is the decode rate from the engine's own
"strata serve:" line, never from the client.

Why the seeds differ: with one seed the engine's prefix cache serves the second and third repetition out of the
first, and a prefill number computed over a reused prefix is not a prefill number.  Measured on this box: a
three-rep baseline at 30 408 prompt tokens came back as 695.6 tok/s prefill on the first rep, then 30 403 of 30 408
tokens REUSED on each of the next two, with a 235 ms TTFT and a 62.8 tok/s "prefill rate" that was really the cache
hit.  A repetition whose prefix came back reused is dropped from the median, and the drop is reported.

Dependencies (the running installation's paths; measure.py's flags move them):
  - corpus: /mnt/AI/Strata/docs, the .md files under it (the prompt's text)
  - engine log: /mnt/AI/Strata/strata-iq3_xxs.log, where the rates come from
  - port 8090, the running engine's OpenAI-compatible endpoint
  - CSV: bench/results/2026-10-21-iq3_xxs-4060ti.csv, one row per repetition

Standard library only.
"""
import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="N repetitions with N distinct seeds, and the median of the decode rate.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="what this arm measures; each row gets '<label> r<n>'")
    ap.add_argument("--tokens", type=int, default=300, help="prompt size in tokens")
    ap.add_argument("--max-new", type=int, default=300, help="tokens to generate per repetition")
    ap.add_argument("--reps", type=int, default=3, help="how many repetitions (the plan's rule is three)")
    ap.add_argument("--seed-base", type=int, default=11,
                    help="the first prompt seed; repetition n uses seed-base + n - 1, so the seeds are distinct")
    ap.add_argument("--out", default=M.OUT, help="the CSV to append to")
    ap.add_argument("--log", default=M.LOG, help="the engine's log (the rates come from it)")
    ap.add_argument("--corpus", default=M.CORPUS, help="the directory the prompt's corpus is drawn from")
    ap.add_argument("--port", type=int, default=M.PORT, help="the engine's port")
    a = ap.parse_args()
    if a.reps < 1:
        ap.error("--reps must be at least 1")
    if a.seed_base <= 0:
        ap.error("--seed-base must be positive, so every repetition gets its own reproducible seed")

    rates, prefills, ttfts, dropped = [], [], [], []
    for i in range(a.reps):
        seed = a.seed_base + i
        label = f"{a.label} r{i + 1}"
        row = M.measure(label, a.tokens, a.max_new, notes=f"rep {i + 1}/{a.reps}", seed=seed,
                        out=a.out, log=a.log, corpus=a.corpus, port=a.port, warn=False)
        reused = int(row.get("reused_tok") or 0)
        if reused > M.REUSE_WARN_TOK:
            dropped.append((i + 1, seed, reused, int(row.get("prompt_tok") or 0), int(row.get("read_tok") or 0)))
            print(f"rep {i + 1}: DROPPED - the prefix cache served {reused} of {row['prompt_tok']} prompt tokens "
                  f"(only {row['read_tok']} were read), so its prefill number is a cache hit, not a prefill",
                  file=sys.stderr)
            continue
        rates.append(float(row["decode_tok_s"]))
        prefills.append(float(row["prefill_tok_s"]))
        if row.get("ttft_ms") != "":
            ttfts.append(float(row["ttft_ms"]))
        print(f"rep {i + 1}: seed {seed}, decode {row['decode_tok_s']} tok/s, prefill {row['prefill_tok_s']} tok/s, "
              f"ttft {row['ttft_ms']} ms, {row['gen_tok']} tok")

    if not rates:
        raise SystemExit("every repetition came back with a reused prefix: there is no median to report")
    print(f"MEDIAN decode {statistics.median(rates):.1f} tok/s over {len(rates)} reps "
          f"(min {min(rates)}, max {max(rates)})")
    print(f"MEDIAN prefill {statistics.median(prefills):.1f} tok/s over {len(prefills)} reps")
    if ttfts:
        print(f"MEDIAN ttft {statistics.median(ttfts):.0f} ms over {len(ttfts)} reps")
    if dropped:
        print(f"  ({len(dropped)} rep(s) dropped for a reused prefix: "
              + ", ".join(f"r{n} seed {s} reused {r} of {p} ({rd} read)" for n, s, r, p, rd in dropped)
              + " - the median above is over the rest)", file=sys.stderr)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
