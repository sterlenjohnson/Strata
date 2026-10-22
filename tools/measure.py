#!/usr/bin/env python3
"""One row of every counter that matters, appended to a CSV.

    python3 tools/measure.py --label "ctx24k kv-int8" --tokens 24000 [--max-new 48] [--seed 11] [--out FILE]

Records: decode/prefill/TTFT from the engine's own log line, GPU (util, power, VRAM, clocks, PCIe link), CPU (busy %,
busy core count, load), RAM (used/available/swap), SSD (MB/s, busy %), minor faults/token, expert-cache slots/hit
rate, KV-streaming hit rate, and the static engine flags read from /proc/<pid>/cmdline so every row is self-describing.

Standard library only: nothing to install, runnable from a fresh checkout.

Where it reads and writes - the first three are the RUNNING INSTALLATION's paths, the last is this repository's:

  --corpus  /mnt/AI/Strata/docs           the prompt is drawn from the .md files under it (the engine's own
                                           installation, not the source tree); a checkout's own docs/ is a fine corpus
  --log     /mnt/AI/Strata/strata-iq3_xxs.log   the engine's log; the rates come from its "strata serve:" line,
                                           never from the client
  --port    8090                          the running engine's OpenAI-compatible endpoint
                                           (http://127.0.0.1:8090/v1/chat/completions)
  --out     bench/results/2026-10-21-iq3_xxs-4060ti.csv   the results CSV; the running installation's copy of the
                                           same file is /mnt/AI/Strata/bench/results/2026-10-21-iq3_xxs-4060ti.csv

The engine is found by its own command line ("build/strata" and "--serve"), so the row cannot be mislabelled.

The prompt seed (--seed) picks the corpus order and it MUST differ between repetitions: the engine's prefix cache
serves a repeated prompt out of the first repetition, so the second and third rows would record a cache hit instead
of a prefill.  Measured on this box: a three-rep baseline at 30 408 prompt tokens came back as 695.6 tok/s prefill on
the first rep, then 30 403 of 30 408 tokens REUSED on each of the next two, with a 235 ms TTFT and a "prefill rate" of
62.8 tok/s that was really the cache hit.  A prefill number computed over a reused prefix is not a prefill number, so
this script says so on stderr when it sees one.
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = "build/strata"
CORPUS = "/mnt/AI/Strata/docs"
LOG = "/mnt/AI/Strata/strata-iq3_xxs.log"
PORT = 8090
OUT = os.path.join(ROOT, "bench", "results", "2026-10-21-iq3_xxs-4060ti.csv")

# more than this many reused prompt tokens and the prefill column is a cache hit, not a measurement
REUSE_WARN_TOK = 64

COLS = [
    "ts", "label", "prompt_tok", "reused_tok", "read_tok", "prefill_tok_s", "ttft_ms", "gen_tok", "decode_tok_s",
    "wall_s", "drafts", "cache_slots", "cache_gib", "hit_pct", "kv_vram_pct",
    "gpu_util_pct", "gpu_power_w", "gpu_mem_mib", "gpu_clock_mhz", "pcie_gen", "pcie_width",
    "cpu_busy_pct", "cpu_busy_cores", "load1", "ram_used_g", "ram_avail_g", "swap_used_g",
    "ssd_read_mbs", "ssd_busy_pct", "minflt_per_tok",
    "kv", "kv_resident", "max_ctx", "workers", "adapt_every", "spec", "prefill_chunk", "notes",
]


def engine_pid():
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            cmd = open(f"/proc/{d}/cmdline", "rb").read().decode(errors="ignore")
        except OSError:
            continue
        if ENGINE in cmd and "--serve" in cmd:
            return int(d)
    return None


def flags(pid):
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore").split("\0")
    except OSError:
        return {}
    out = {}
    for i, a in enumerate(cmd):
        if a.startswith("--") and i + 1 < len(cmd):
            out[a] = cmd[i + 1]
    return out


def cpu_totals():
    per = {}
    for line in open("/proc/stat"):
        if not line.startswith("cpu"):
            continue
        f = line.split()
        name = f[0]
        vals = [int(x) for x in f[1:9]]
        idle = vals[3] + vals[4]
        per[name] = (sum(vals), idle)
    return per


def proc_stat(pid, field):
    try:
        return int(open(f"/proc/{pid}/stat").read().split()[field])
    except (OSError, IndexError):
        return 0


def meminfo():
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        m[k] = int(v.split()[0])
    return m


def diskstats():
    for line in open("/proc/diskstats"):
        f = line.split()
        if len(f) > 13 and f[2] == "nvme0n1":
            return {"sectors": int(f[5]), "io_ticks": int(f[12])}
    return {"sectors": 0, "io_ticks": 0}


def gpu():
    try:
        out = os.popen(
            "nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used,clocks.sm,pcie.link.gen.current,"
            "pcie.link.width.current --format=csv,noheader,nounits").read().strip()
        u, p, mem, clk, gen, wid = [x.strip() for x in out.split(",")]
        return {"util": float(u), "power": float(p), "mem": float(mem), "clock": float(clk),
                "gen": int(gen), "width": int(wid)}
    except Exception:
        return {"util": 0.0, "power": 0.0, "mem": 0.0, "clock": 0.0, "gen": 0, "width": 0}


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop = threading.Event()
        self.gpu = []
        self.cpu = []
        self.mem = []
        self.disk = []

    def run(self):
        while not self.stop.is_set():
            self.gpu.append(gpu())
            self.cpu.append(cpu_totals())
            self.mem.append(meminfo())
            self.disk.append(diskstats())
            time.sleep(0.5)

    def summary(self):
        g = self.gpu or [gpu()]
        avg = lambda k: sum(x[k] for x in g) / len(g)  # noqa: E731
        busy = []
        if len(self.cpu) >= 2:
            a, b = self.cpu[0], self.cpu[-1]
            for name in a:
                if name == "cpu":
                    continue
                dt = b[name][0] - a[name][0]
                di = b[name][1] - a[name][1]
                if dt > 0:
                    busy.append(100.0 * (1 - di / dt))
        m = self.mem[-1] if self.mem else meminfo()
        d0, d1 = (self.disk[0], self.disk[-1]) if len(self.disk) >= 2 else (diskstats(), diskstats())
        secs = max(1e-6, 0.5 * (len(self.disk) - 1))
        return {
            "gpu_util_pct": round(avg("util"), 0), "gpu_power_w": round(avg("power"), 1),
            "gpu_mem_mib": round(avg("mem"), 0), "gpu_clock_mhz": round(avg("clock"), 0),
            "pcie_gen": g[-1]["gen"], "pcie_width": g[-1]["width"],
            "cpu_busy_pct": round(sum(busy) / len(busy), 1) if busy else 0,
            "cpu_busy_cores": round(sum(1 for x in busy if x > 50), 1),
            "load1": round(os.getloadavg()[0], 2),
            "ram_used_g": round((m["MemTotal"] - m["MemAvailable"]) / 1e6, 1),
            "ram_avail_g": round(m["MemAvailable"] / 1e6, 1),
            "swap_used_g": round((m["SwapTotal"] - m["SwapFree"]) / 1e6, 1),
            "ssd_read_mbs": round((d1["sectors"] - d0["sectors"]) * 512 / 1e6 / secs, 1),
            "ssd_busy_pct": round(min(100.0, (d1["io_ticks"] - d0["io_ticks"]) / (secs * 1000) * 100), 0),
        }


def build_prompt(tokens, seed=11, corpus=CORPUS):
    """The prompt: the corpus in a seeded order, cut to length.

    The seed only moves the order of the corpus, so two seeds give two different prompts of the same size - enough
    to keep the engine's prefix cache from serving the second run out of the first.
    """
    if seed <= 0:
        seed = int(time.time() * 1000) % 100000
    files = sorted(glob.glob(os.path.join(corpus, "**", "*.md"), recursive=True))
    random.seed(seed)
    texts = [open(f, errors="ignore").read() for f in files if os.path.getsize(f) > 500]
    random.shuffle(texts)
    corpus_text = "\n\n".join(texts)
    while len(corpus_text) < tokens * 4 + 8000:
        corpus_text += "\n\n" + corpus_text[:300000]
    return corpus_text[: tokens * 4] + "\n\nQuestion: summarise the single most important claim above in one sentence."


def chat(prompt, max_new, port=PORT, want_ttft=True):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_new, "stream": want_ttft}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    with urllib.request.urlopen(req, timeout=10800) as r:
        for line in r:
            if ttft is None and line.startswith(b"data: ") and b"[DONE]" not in line:
                try:
                    j = json.loads(line[6:])
                    d = j["choices"][0]["delta"]
                    if d.get("content") or d.get("reasoning_content"):
                        ttft = (time.time() - t0) * 1000
                except Exception:
                    pass
    return time.time() - t0, ttft


def last(pattern, text, group=1):
    m = re.findall(pattern, text)
    return m[-1] if m else None


def note_text(notes, seed):
    """The notes column: what the operator wrote, and the seed that made the prompt."""
    return f"{notes}; seed={seed}" if notes else f"seed={seed}"


def warn_reuse(row, threshold=REUSE_WARN_TOK):
    """Say loudly, on stderr, when the prefix cache served the prompt.

    Returns True when it warned, so a caller can drop the row.
    """
    reused = int(row.get("reused_tok") or 0)
    if reused <= threshold:
        return False
    print(f"WARNING: the engine's prefix cache served this prompt: {reused} of {row['prompt_tok']} prompt tokens "
          f"were REUSED and {row['read_tok']} were READ, so prefill_tok_s={row['prefill_tok_s']} is a cache hit, "
          f"not a prefill rate.  Use a different --seed for this repetition.", file=sys.stderr)
    return True


def measure(label, tokens, max_new=48, notes="", seed=11, out=OUT, log=LOG, corpus=CORPUS, port=PORT, warn=True):
    """One measurement; returns the CSV row dict and appends it.

    The seed goes into the notes, so the row says which prompt produced it.
    """
    pid = engine_pid()
    if pid is None:
        raise RuntimeError("engine not running")
    fl = flags(pid)
    mf0 = proc_stat(pid, 9)
    s = Sampler(pid)
    s.start()
    prompt = build_prompt(tokens, seed, corpus)
    wall, ttft = chat(prompt, max_new, port)
    s.stop.set()
    s.join(timeout=2)
    mf1 = proc_stat(pid, 9)
    txt = open(log, errors="ignore").read()
    serve = last(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
                 r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)[^\n]*", txt, 0)
    hit = last(r"decode expert cache hit rate: ([\d.]+)%", txt, 0)
    kvh = last(r"KV streaming: ([\d.]+)% of \d+ block reads hit VRAM", txt, 0)
    slots = last(r"expert cache (\d+) slots, ([\d.]+) GiB", txt, 0)
    gen_tok = int(serve[5]) if serve else 0
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": label,
        "prompt_tok": int(serve[0]) if serve else 0,
        "reused_tok": int(serve[1]) if serve else 0,
        "read_tok": int(serve[2]) if serve else 0,
        "prefill_tok_s": float(serve[4]) if serve else 0,
        "ttft_ms": round(ttft) if ttft else "",
        "gen_tok": gen_tok,
        "decode_tok_s": float(serve[7]) if serve else 0,
        "wall_s": round(wall, 1),
        "drafts": (last(r"drafts accepted \d+ of \d+", txt, 0) or "").replace("drafts accepted ", ""),
        "cache_slots": int(slots[0]) if slots else 0, "cache_gib": float(slots[1]) if slots else 0,
        "hit_pct": float(hit) if hit else "", "kv_vram_pct": float(kvh) if kvh else "",
        "minflt_per_tok": round((mf1 - mf0) / gen_tok) if gen_tok else 0,
        "kv": fl.get("--kv", ""), "kv_resident": fl.get("--kv-resident", ""),
        "max_ctx": fl.get("--max-context", ""), "workers": fl.get("--pool-workers", ""),
        "adapt_every": fl.get("--adapt-every", ""), "spec": fl.get("--spec", ""),
        "prefill_chunk": fl.get("--prefill", ""),
        "notes": note_text(notes, seed),
    }
    row.update(s.summary())
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLS})
    if warn:
        warn_reuse(row)
    return row


def main():
    ap = argparse.ArgumentParser(description="One measured row, appended to the results CSV.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="what this row measures (ctx24k kv-int8, decode-baseline, ...)")
    ap.add_argument("--tokens", type=int, default=225, help="prompt size in tokens")
    ap.add_argument("--max-new", type=int, default=48, help="tokens to generate")
    ap.add_argument("--out", default=OUT, help="the CSV to append to")
    ap.add_argument("--notes", default="", help="free text for the notes column")
    ap.add_argument("--seed", type=int, default=11,
                    help="corpus seed for the prompt; use a different one per repetition, or the engine's prefix cache "
                         "serves the second and third repetition out of the first and the prefill number is not a "
                         "prefill number.  Measured: a three-rep baseline at 30 408 prompt tokens came back as "
                         "695.6 tok/s prefill on the first rep and 30 403 of 30 408 tokens reused on each of the next "
                         "two, with a 235 ms TTFT and a 62.8 tok/s 'prefill rate' that was really a cache hit.")
    ap.add_argument("--log", default=LOG, help="the engine's log (the rates come from it)")
    ap.add_argument("--corpus", default=CORPUS, help="the directory the prompt's corpus is drawn from")
    ap.add_argument("--port", type=int, default=PORT, help="the engine's port")
    a = ap.parse_args()

    row = measure(a.label, a.tokens, a.max_new, a.notes, a.seed, a.out, a.log, a.corpus, a.port)
    print(" | ".join(f"{k}={row[k]}" for k in
                     ("label", "prompt_tok", "reused_tok", "prefill_tok_s", "ttft_ms", "decode_tok_s", "hit_pct",
                      "gpu_util_pct", "gpu_power_w", "cpu_busy_cores", "ssd_read_mbs", "ssd_busy_pct",
                      "ram_avail_g", "minflt_per_tok")))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
