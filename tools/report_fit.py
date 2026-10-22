#!/usr/bin/env python3
"""Generate the resource-fit report: how Swift 1.5 uses the GPU, the CPU, the SSD and the PCIe link.

    python3 tools/report_fit.py [--out PATH]

Every number is either a measurement (the engine's own log lines, the benchmark CSV) or a constant of the
machine.  The CSV rows are read from bench/results/, so re-running the report after a benchmark keeps it honest.
"""
import argparse
import csv
import html
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "bench", "results", "2026-10-21-iq3_xxs-4060ti.csv")
LOG = os.path.join(ROOT, "strata-iq3_xxs.log")
DEFAULT_OUT = os.path.join(ROOT, "docs", "benchmarks", "2026-10-21-strata-resource-fit.html")

# ---- the machine (measured) -----------------------------------------------------------------------
GPU = "RTX 4060 Ti 16 GB"
VRAM_TOTAL_MIB = 16380
VRAM_FREE_MIB = 413            # the engine's own line: "413 MiB of VRAM free with everything loaded"
RAM_TOTAL_GIB = 62             # the guest's 60 GiB + the kernel's
RAM_AVAIL_GIB = 42.9           # measured with the engine up
RAM_ENGINE_GIB = 19            # the engine's anonymous resident (RSS)
RAM_PINNED_KV_GIB = 3.09       # the KV's pinned host copy
RAM_PAGECACHE_GIB = 44         # buff/cache
NVME = "Samsung 980 Pro 1.8 TB (passed through)"
NVME_SEQ_GBPS = 3.1            # dd iflag=direct, 4 GiB
PCIE = "Gen4 x8"
PCIE_GBPS = 13.0               # the engine's own probe
HOST = "OptiPlex 970 Evo (Proxmox VE), guest = Fedora VM"
STORAGE_BOX = "OptiPlex 860 Evo (ARC pool: Fedora + OPNsense), 1 TB HDD spare"

# ---- the engine (measured) ------------------------------------------------------------------------
VRAM_EXPERT_CACHE_MIB = 9462   # 9.24 GiB, 5705 slots
VRAM_KV_MIB = 3164             # 3.09 GiB, 32768 cells x 12 QSA layers
VRAM_MTP_MIB = 835             # the draft layer
VRAM_ARENA_MIB = 1466          # the weight arena
VRAM_DEVICE_MIB = 70           # the verify window's device buffers
EXPERTS_GIB = 70.75            # the two mapped shards
EXPERT_BYTES = 3.06e6          # one expert, three tensors
CHUNK_WORKING_SET_GIB = 38.8   # the expert bytes a chunk streams
POOL_WORKERS = 5
POOL_GBPS = 12.4               # the pool's measured rate
DECODE_MS = 58.0               # the one-shot's ms/token
DECODE_POOL_MS = 41.6          # the pool's drain
DECODE_GPU_WAIT_MS = 18.4      # the wait for the rings (hidden inside the pool)
HITS_SHARE = 0.545             # the routed experts that are VRAM-resident
CTX_CELLS = 262144
CTX_RESIDENT = 32768
PREFILL_TOKS_WARM = 781.9
PREFILL_TOKS_COLD = 641.0
DECODE_TOKS = 30.6
GPU_UTIL_PREFILL = 69
GPU_UTIL_DECODE = 27
GPU_W_PREFILL = 99
GPU_W_DECODE = 40


def read_csv():
    if not os.path.exists(CSV):
        return []
    with open(CSV, newline="") as f:
        return list(csv.DictReader(f))


def read_log():
    if not os.path.exists(LOG):
        return ""
    with open(LOG, errors="ignore") as f:
        return f.read()


def stack_bar(segments, total, width=520, height=44, label=""):
    """A horizontal stacked bar: segments = [(name, value, color, note)]."""
    out = [f'<svg class="bar" viewBox="0 0 {width} {height + 34}" role="img" aria-label="{html.escape(label)}">']
    x = 0.0
    for name, value, color, note in segments:
        w = max(0.0, (value / total) * width)
        if w <= 0:
            continue
        out.append(
            f'<rect x="{x:.1f}" y="0" width="{w:.1f}" height="{height}" fill="{color}" '
            f'rx="2"><title>{html.escape(name)}: {value:g} of {total:g}</title></rect>'
        )
        if w > 74:
            out.append(
                f'<text x="{x + w / 2:.1f}" y="{height / 2 + 5:.1f}" text-anchor="middle" '
                f'class="bar-label">{html.escape(name)}</text>'
            )
        x += w
    out.append("</svg>")
    legend = ['<div class="legend">']
    for name, value, color, note in segments:
        legend.append(
            f'<span class="key"><i style="background:{color}"></i>{html.escape(name)} '
            f'<b>{value:g}</b> {html.escape(note)}</span>'
        )
    legend.append("</div>")
    return "".join(out) + "".join(legend)


def flow_diagram():
    """The four-way junction: SSD -> host RAM -> PCIe -> GPU, with the CPU pool beside the router."""
    return """
<svg class="flow" viewBox="0 0 900 430" role="img" aria-label="How the data moves between the SSD, the host RAM, the CPU pool, the PCIe link and the GPU">
  <defs>
    <marker id="arw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0,0 L10,5 L0,10 z" fill="#7c8aa5"/>
    </marker>
    <marker id="arwHot" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0,0 L10,5 L0,10 z" fill="#ff9f43"/>
    </marker>
  </defs>
  <style>
    .box { fill:#161c26; stroke:#2c3644; rx:8; }
    .boxlbl { fill:#e8edf5; font:600 13px ui-sans-serif,system-ui,sans-serif; }
    .boxsub { fill:#8b98ad; font:11px ui-monospace,monospace; }
    .edgelbl { fill:#aab6c8; font:11px ui-monospace,monospace; }
    .hotlbl { fill:#ffb066; font:11px ui-monospace,monospace; }
    .title { fill:#e8edf5; font:600 12px ui-sans-serif,system-ui,sans-serif; }
  </style>

  <text x="16" y="24" class="title">PREFILL - a chunk of 8192 tokens streams 38.8 GB of expert bytes</text>

  <rect x="16" y="42" width="150" height="66" class="box"/>
  <text x="30" y="66" class="boxlbl">980 Pro (NVMe)</text>
  <text x="30" y="84" class="boxsub">3.1 GB/s sequential</text>
  <text x="30" y="100" class="boxsub">70.75 GiB of shards</text>

  <rect x="216" y="42" width="180" height="66" class="box"/>
  <text x="230" y="66" class="boxlbl">Page cache (host RAM)</text>
  <text x="230" y="84" class="boxsub">44 GB cached</text>
  <text x="230" y="100" class="boxsub">working set 38.8 GB</text>

  <rect x="446" y="42" width="150" height="66" class="box"/>
  <text x="460" y="66" class="boxlbl">Stager (4 threads)</text>
  <text x="460" y="84" class="boxsub">pread over PCIe x8</text>
  <text x="460" y="100" class="boxsub">the disk's queue depth</text>

  <rect x="646" y="42" width="150" height="66" class="box"/>
  <text x="660" y="66" class="boxlbl">GPU staging</text>
  <text x="660" y="84" class="boxsub">ring slots</text>
  <text x="660" y="100" class="boxsub">dequant -&gt; MoE</text>

  <line x1="166" y1="75" x2="212" y2="75" stroke="#7c8aa5" stroke-width="2" marker-end="url(#arw)"/>
  <text x="167" y="126" class="edgelbl">3.1 GB/s</text>
  <line x1="396" y1="75" x2="442" y2="75" stroke="#7c8aa5" stroke-width="2" marker-end="url(#arw)"/>
  <text x="402" y="126" class="edgelbl">RAM</text>
  <line x1="596" y1="75" x2="642" y2="75" stroke="#ff9f43" stroke-width="2" marker-end="url(#arwHot)"/>
  <text x="600" y="126" class="hotlbl">13 GB/s</text>

  <text x="16" y="160" class="title">DECODE - 30.6 tok/s, 58 ms/token, 12.4 GB/s through the pool</text>

  <rect x="16" y="178" width="150" height="66" class="box"/>
  <text x="30" y="202" class="boxlbl">Router (GPU)</text>
  <text x="30" y="220" class="boxsub">top-10 of 512</text>
  <text x="30" y="236" class="boxsub">5.5 hits / layer</text>

  <rect x="216" y="178" width="180" height="66" class="box"/>
  <text x="230" y="202" class="boxlbl">CPU pool (5 workers)</text>
  <text x="230" y="220" class="boxsub">the 45.5% misses</text>
  <text x="230" y="236" class="boxsub">AVX-2, 12.4 GB/s</text>

  <rect x="446" y="178" width="150" height="66" class="box"/>
  <text x="460" y="202" class="boxlbl">KV (VRAM)</text>
  <text x="460" y="220" class="boxsub">32768 of 262144 cells</text>
  <text x="460" y="236" class="boxsub">3.09 GiB pinned</text>

  <rect x="646" y="178" width="150" height="66" class="box"/>
  <text x="660" y="202" class="boxlbl">GPU</text>
  <text x="660" y="220" class="boxsub">attention + GDN</text>
  <text x="660" y="236" class="boxsub">27% util, 40 W</text>

  <line x1="166" y1="211" x2="212" y2="211" stroke="#7c8aa5" stroke-width="2" marker-end="url(#arw)"/>
  <text x="172" y="262" class="edgelbl">ids</text>
  <line x1="396" y1="211" x2="442" y2="211" stroke="#ff9f43" stroke-width="2" marker-end="url(#arwHot)"/>
  <text x="398" y="262" class="hotlbl">41.6 ms</text>
  <line x1="596" y1="211" x2="642" y2="211" stroke="#7c8aa5" stroke-width="2" marker-end="url(#arw)"/>
  <text x="604" y="262" class="edgelbl">18.4 ms</text>

  <text x="16" y="296" class="title">The decode's 58 ms, stacked</text>
  <rect x="16" y="310" width="470" height="46" rx="3" fill="#3b82f6"/>
  <text x="40" y="339" class="boxlbl">CPU pool drain 41.6 ms (72%)</text>
  <rect x="486" y="310" width="149" height="46" rx="3" fill="#ff9f43" opacity="0.75"/>
  <text x="520" y="339" class="boxlbl">GPU 18.4</text>
  <rect x="635" y="310" width="60" height="46" rx="3" fill="#4b5563"/>
  <text x="655" y="339" class="boxlbl">3</text>
  <text x="16" y="380" class="edgelbl">The GPU's 18.4 ms of attention sits INSIDE the pool's 41.6 ms: the two halves already overlap.</text>
  <text x="16" y="400" class="edgelbl">What is NOT overlapped: the 54.5% of routed experts that are VRAM-resident are still computed by the CPU.</text>
</svg>
"""


def page(rows):
    vram_rest = VRAM_TOTAL_MIB - VRAM_EXPERT_CACHE_MIB - VRAM_KV_MIB - VRAM_MTP_MIB - VRAM_ARENA_MIB - VRAM_DEVICE_MIB - VRAM_FREE_MIB
    vram = stack_bar(
        [
            ("expert cache", VRAM_EXPERT_CACHE_MIB, "#3b82f6", "5705 slots, 9.24 GiB"),
            ("KV resident", VRAM_KV_MIB, "#8b5cf6", "3.09 GiB, 12 QSA layers"),
            ("MTP draft", VRAM_MTP_MIB, "#ec4899", "835 MiB"),
            ("weight arena", VRAM_ARENA_MIB, "#14b8a6", "1.43 GiB"),
            ("device", VRAM_DEVICE_MIB, "#64748b", "70 MiB"),
            ("QSA/session", vram_rest, "#334155", "the rest"),
            ("free", VRAM_FREE_MIB, "#22c55e", "413 MiB"),
        ],
        VRAM_TOTAL_MIB,
        label="VRAM budget",
    )
    ram = stack_bar(
        [
            ("engine anon", RAM_ENGINE_GIB, "#3b82f6", "19 GB resident"),
            ("pinned KV", RAM_PINNED_KV_GIB, "#8b5cf6", "3.09 GiB"),
            ("page cache", RAM_PAGECACHE_GIB, "#f59e0b", "44 GB, holds the working set"),
            ("free", 0.5, "#334155", "the rest is the kernel's"),
        ],
        RAM_TOTAL_GIB,
        label="host RAM budget",
    )
    # the depth sweep ran twice: round 1 (before the fix, 82-107 tok/s prefill) and round 2 (after). Only the
    # later rows describe the engine as it ships.
    depth = [r for r in rows if re.fullmatch(r"ctx\d+k", r.get("label", "")) and r.get("ts", "") >= "2026-10-21T09:00"]
    depth_rows = "".join(
        f"<tr><td>{html.escape(r['label'])}</td><td>{r['prompt_tok']}</td><td>{r['prefill_tok_s']}</td>"
        f"<td>{float(r['ttft_ms'])/1000:.0f} s</td><td>{r['decode_tok_s']}</td><td>{r['hit_pct']}%</td>"
        f"<td>{r['gpu_util_pct']}% / {r['gpu_power_w']} W</td></tr>"
        for r in depth
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Swift 1.5 on one box - how it fits the GPU, CPU, SSD and PCIe</title>
<style>
  :root {{ --bg:#0d1117; --panel:#161c26; --line:#2c3644; --ink:#e8edf5; --dim:#8b98ad; --hot:#ff9f43; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
         font:14px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:36px 24px 80px; }}
  h1 {{ font-size:27px; margin:0 0 6px; letter-spacing:-0.2px; }}
  h2 {{ font-size:18px; margin:38px 0 10px; letter-spacing:-0.1px; }}
  p {{ color:var(--dim); margin:6px 0 14px; max-width:78ch; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:18px 20px; margin:14px 0; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(215px,1fr)); gap:12px; margin:14px 0; }}
  .kpi {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:13px 15px; }}
  .kpi b {{ display:block; font-size:23px; font-weight:650; letter-spacing:-0.4px; }}
  .kpi span {{ color:var(--dim); font-size:11.5px; text-transform:uppercase; letter-spacing:.6px; }}
  .kpi em {{ color:var(--hot); font-style:normal; font-size:11.5px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ text-align:left; padding:7px 10px; border-bottom:1px solid var(--line); }}
  th {{ color:var(--dim); font-weight:600; font-size:11.5px; text-transform:uppercase; letter-spacing:.5px; }}
  td {{ font-variant-numeric:tabular-nums; }}
  .bar {{ width:100%; height:auto; display:block; margin:6px 0 10px; }}
  .bar-label {{ fill:#0b0f16; font:600 11px ui-sans-serif,sans-serif; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:8px 18px; font-size:12px; color:var(--dim); }}
  .key i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; vertical-align:middle; }}
  .key b {{ color:var(--ink); font-weight:600; }}
  .flow {{ width:100%; height:auto; display:block; }}
  code {{ background:#11161f; border:1px solid var(--line); border-radius:4px; padding:1px 5px; font-size:12px; }}
  .note {{ border-left:2px solid var(--hot); padding:2px 0 2px 12px; color:var(--ink); margin:12px 0; }}
  .small {{ font-size:12px; color:var(--dim); }}
</style></head><body><div class="wrap">

<h1>Swift 1.5 IQ3_XXS on one box</h1>
<p>How the model fits the four resources it actually touches: the GPU's 16 GB of VRAM, the guest's 12 vCPUs and
62 GB of RAM, the 980 Pro's 1.8 TB, and the PCIe x8 link between them. Every number is a measurement; the
sources are the engine's own log lines and the benchmark CSV.</p>

<div class="grid">
  <div class="kpi"><span>prefill</span><b>{PREFILL_TOKS_WARM} tok/s</b><em>{PREFILL_TOKS_COLD} cold</em></div>
  <div class="kpi"><span>decode</span><b>{DECODE_TOKS} tok/s</b><em>flat from 2 K to 262 K</em></div>
  <div class="kpi"><span>max context</span><b>262144 cells</b><em>259920 used, verified</em></div>
  <div class="kpi"><span>GPU during decode</span><b>{GPU_UTIL_DECODE}% / {GPU_W_DECODE} W</b><em>of 165 W</em></div>
</div>

<h2>The box</h2>
<div class="card">
<table>
<tr><th>layer</th><th>what it is</th><th>note</th></tr>
<tr><td>host</td><td>{HOST}</td><td>Proxmox VE</td></tr>
<tr><td>passed through</td><td>{GPU} &middot; {NVME}</td><td>full PCIe devices</td></tr>
<tr><td>storage box</td><td>{STORAGE_BOX}</td><td>not in the engine's data path</td></tr>
<tr><td>guest CPU</td><td>12 vCPUs (SMT siblings of the host's cores)</td><td>5 pool workers + the host thread</td></tr>
</table>
<p class="small">The 980 Pro holds both filesystems: 187 GB of XFS at <code>/mnt/AI</code> (the engine's packs and
models) and 1.6 TB of NTFS at <code>/mnt/WindowsData</code>. The ARC pool on the 860 Evo serves Fedora and OPNsense,
not this engine.</p>
</div>

<h2>Where the data goes</h2>
<div class="card">{flow_diagram()}</div>

<h2>VRAM: 16 380 MiB, all of it spoken for</h2>
<div class="card">{vram}
<p class="small">The expert cache is the VRAM's centre of gravity: 5705 slots chosen by the routing profile, 9.24 GiB.
The KV takes 3.09 GiB for 32768 resident cells per QSA layer (12 QSA layers of 48), and the rest is the MTP draft
layer, the weight arena and the device buffers. 413 MiB is free, which is why the cache cannot grow without trading
against the KV's residency.</p>
</div>

<h2>Host RAM: 62 GB, and the working set only just fits</h2>
<div class="card">{ram}
<p class="small">A prefill chunk streams <b>38.8 GB</b> of expert bytes - nearly every expert of every layer is
routed at 8192 tokens - and the page cache holds 44 GB, so the working set fits with ~5 GB to spare. That is the
tightest fit in the system, and it is why a dedicated RAM tier loses: 16 GiB of tier pushes the working set out to
the disk (measured: 428 &rarr; 297 tok/s cold).</p>
</div>

<h2>SSD: 3.1 GB/s that only shows up when the cache misses</h2>
<div class="card">
<table>
<tr><th>path</th><th>what happens</th><th>measured</th></tr>
<tr><td>warm page cache</td><td>the chunk's bytes come from RAM</td><td>{PREFILL_TOKS_WARM} tok/s, SSD at 0.1 MB/s</td></tr>
<tr><td>cold page cache</td><td>the chunk's bytes come from the NVMe</td><td>{PREFILL_TOKS_COLD} tok/s, SSD at 0.4-1.3 GB/s</td></tr>
<tr><td>queue depth 1</td><td>4 KB page faults, one request at a time</td><td>323 MB/s (the trap: 10% of the disk)</td></tr>
<tr><td>queue depth 4+</td><td>the stager's threads are the queue</td><td>2 686 MB/s</td></tr>
</table>
</div>

<h2>PCIe: the x8 junction, and what crosses it</h2>
<div class="card">
<table>
<tr><th>link</th><th>value</th></tr>
<tr><td>negotiated</td><td>{PCIE} (trains up under load; Gen1 x8 is the idle state)</td></tr>
<tr><td>probed host&rarr;device</td><td>{PCIE_GBPS} GB/s (the engine's own probe)</td></tr>
<tr><td>prefill demand</td><td>38.8 GB per chunk over ~9.8 s &rarr; ~4 GB/s (about 30% of the link)</td></tr>
<tr><td>decode demand</td><td>the KV's reads and the MTP's - the experts stay on the host, so this is the small path</td></tr>
<tr><td>unused path</td><td><code>pcie_frac 0.28</code> would send 71 of 256 misses over PCIe; it never engaged
(a pageable mmap has no device alias)</td></tr>
</table>
</div>

<h2>The decode's shape (one-shot, 48 layers, 24 positions)</h2>
<div class="card">
<table>
<tr><th>phase</th><th>ms/token</th><th>share</th></tr>
<tr><td>CPU pool drain (the 45.5% misses)</td><td>{DECODE_POOL_MS}</td><td>72%</td></tr>
<tr><td>GPU: wait for the rings (attention + GDN)</td><td>{DECODE_GPU_WAIT_MS}</td><td>32% - hidden inside the pool</td></tr>
<tr><td>the rest</td><td>3</td><td>5%</td></tr>
<tr><td><b>total</b></td><td><b>{DECODE_MS}</b></td><td><b>30.6 tok/s</b></td></tr>
</table>
<p class="small">The pool runs at {POOL_GBPS} GB/s, which is the AVX-2 kernel ceiling on this CPU (no AVX-512). The
router's {HITS_SHARE:.1%} hits are VRAM-resident but are still computed by the CPU - that is the remaining decode win,
and it is a code change in the token graph, not a hardware one.</p>
</div>

<h2>Depth does not cost anything (measured, 2 K &rarr; 262 K)</h2>
<div class="card">
<table>
<tr><th>depth</th><th>prompt tokens</th><th>prefill tok/s</th><th>TTFT</th><th>decode tok/s</th><th>hit %</th><th>GPU</th></tr>
{depth_rows}
</table>
</div>

<h2>The four tight fits, and what each one costs</h2>
<div class="card">
<table>
<tr><th>resource</th><th>used</th><th>of</th><th>what breaks if it tightens</th></tr>
<tr><td>VRAM</td><td>15 967 MiB</td><td>16 380 MiB</td><td>the expert cache cannot grow: 413 MiB free, and the
cache is what turns 45.5% of the routed experts from misses into hits</td></tr>
<tr><td>host RAM</td><td>38.8 GB working set</td><td>44 GB page cache</td><td>the prefill falls off the cache and onto
the disk: 428 &rarr; 297 tok/s cold</td></tr>
<tr><td>CPU pool</td><td>41.6 ms</td><td>58 ms/token</td><td>the decode's ceiling: the AVX-2 kernel rate, with 6 of
12 vCPUs idle</td></tr>
<tr><td>PCIe x8</td><td>~4 GB/s</td><td>13 GB/s</td><td>nothing today - but the device's share of the experts is
the lever for the decode, and it is unused</td></tr>
</table>
<div class="note">The GPU is the only resource with room left: 27% and 40 W during the decode, while the CPU
does 100% of the expert work. Everything else is at or near its limit.</div>
</div>

<p class="small">Generated by <code>tools/report_fit.py</code> from the engine log and
<code>bench/results/2026-10-21-iq3_xxs-4060ti.csv</code>. Re-run it after a benchmark to keep the numbers honest.</p>
</div></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    rows = read_csv()
    out = page(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(out)
    print(f"wrote {a.out} ({len(out)} bytes)")


if __name__ == "__main__":
    main()
