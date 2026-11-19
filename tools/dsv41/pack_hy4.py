#!/usr/bin/env python3
"""tools/dsv41/pack_hy4.py - the engine's pack for a Tencent Hy4-flash GGUF (general.architecture hy_v4_flash: AngelSlim's
Hy4-flash-GGUF and the like), beside nothing: no weights copied, the pack points into the GGUF shards.

    python tools/dsv41/pack_hy4.py --model /mnt/AI/gguf/hy4-flash [--out DIR]

writes (default <model>/strata-hy4/):
  ds4.txt          `key value` lines: arch hy_v4_flash, the geometry under config.json's names, per-layer arrays as comma
                   lists (head counts, sliding-window pattern, indexer layers), the Engram hash (multipliers / primes /
                   GLOBAL row offsets into the one concatenated table, exactly as the GGUF stores them), model_dir,
                   format gguf.  Integers are written exactly (the hash multipliers are 47-bit).
  tensors.txt      pack_gguf.py's format: `file <i> <name>` then `t <name> <dtype> <file> <offset> <bytes> <dims...>`
                   (dims outermost first), under the GGUF's own names (blk.N.*)
  engram_map.bin   int32[vocab]: the Engram token map (token id -> compressed id)
  tokenizer/       vocab / merges / token types; pre "deepseek3" (llama.cpp's hy_v4 pre-tokenizer is the same regex set:
                   llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_HY_V4 shares DEEPSEEK3_LLM's case); the GGUF's chat template

The DeepSeek pack (pack_gguf.py) is untouched; the engine tells the two apart by the `arch` line.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pack_gguf import TYPES as _DS_TYPES, Gguf, write_tokenizer  # noqa: E402

ARCH = "hy_v4_flash"
# ggml-org llama.cpp's id 43 is GGML_TYPE_F8_E4M3 (one OCP E4M3 byte a value, no scales: the Engram table of AngelSlim's
# GGUFs - shard 2 is exactly 660,006,416 x 96 bytes); pack_gguf.py's 43 -> MXFP8 is the DeepSeek GGUFs' meaning
TYPES = dict(_DS_TYPES)
TYPES[43] = ("F8E4M3", 1, 1)
TYPES[2] = ("Q4_0", 32, 18)   # AtomicChat's Engram table (its own shard: 660M rows of 96, 3 blocks a row)


def shards(model: pathlib.Path, explicit: list[str] | None) -> list[pathlib.Path]:
    if explicit:
        return [pathlib.Path(p) for p in explicit]
    fs = sorted(p for p in model.glob("*.gguf") if not p.name.startswith("mmproj"))
    if not fs:
        raise SystemExit("%s: no GGUF shards" % model)
    return fs


def geometry(kv: dict) -> dict:
    a = kv.get("general.architecture")
    if a != ARCH:
        raise SystemExit("general.architecture is %r, not %s" % (a, ARCH))

    def g(k, d=None, req=True):
        v = kv.get("%s.%s" % (a, k), d)
        if v is None and req:
            raise SystemExit("GGUF key %s.%s missing" % (a, k))
        return v

    n_all = int(g("block_count"))
    n_next = int(g("nextn_predict_layers", 0))
    nl = n_all - n_next
    heads = g("attention.head_count")
    heads = list(heads) if isinstance(heads, list) else [int(heads)] * n_all
    swa = [int(bool(x)) for x in g("attention.sliding_window_pattern")]
    ix = g("attention.indexer.types", [], req=False) or []
    clamp = g("swiglu_clamp_exp", 0.0, req=False)
    clamp = float(clamp[0]) if isinstance(clamp, list) else float(clamp)
    geo = {
        "arch": ARCH,
        "vocab_size": int(g("vocab_size", len(kv["tokenizer.ggml.tokens"]), req=False)),
        "hidden_size": int(g("embedding_length")),
        "num_hidden_layers": nl,
        "num_nextn_layers": n_next,
        "intermediate_size": int(g("feed_forward_length")),
        "first_k_dense_replace": int(g("leading_dense_block_count", 0, req=False)),
        "head_counts": ",".join(str(int(h)) for h in heads[:n_all]),
        "kv_lora_rank": int(g("attention.kv_lora_rank")),
        "q_lora_rank": int(g("attention.q_lora_rank")),
        "qk_head_dim": int(g("attention.key_length_mla")),
        "v_head_dim": int(g("attention.value_length_mla")),
        "qk_rope_head_dim": int(g("rope.dimension_count")),
        "rope_theta": float(g("rope.freq_base")),
        "rope_theta_swa": float(g("rope.freq_base_swa")),
        "sliding_window": int(g("attention.sliding_window")),
        "swa_pattern": ",".join(map(str, swa[:n_all])),
        "rms_norm_eps": float(g("attention.layer_norm_rms_epsilon")),
        "n_routed_experts": int(g("expert_count")),
        "num_experts_per_tok": int(g("expert_used_count")),
        "moe_intermediate_size": int(g("expert_feed_forward_length")),
        "expert_latent_size": int(g("expert_latent_length", 0, req=False)),
        "n_shared_experts": int(g("expert_shared_count")),
        "routed_scaling_factor": float(g("expert_weights_scale", 1.0, req=False)),
        "norm_topk_prob": int(bool(g("expert_weights_norm", False, req=False))),
        "expert_gating_func": int(g("expert_gating_func", 2, req=False)),   # 2: sigmoid
        "swiglu_limit": clamp,
        "hc_mult": int(g("hyper_connection.count")),
        "hc_eps": float(g("hyper_connection.epsilon")),
        "hc_magnitude": float(g("hyper_connection.magnitude")),
        "index_topk": int(g("attention.indexer.top_k", 0, req=False)),
        "index_n_heads": int(g("attention.indexer.head_count", 0, req=False)),
        "index_head_dim": int(g("attention.indexer.key_length", 0, req=False)),
        "index_kpool": int(g("attention.indexer.kpool", 0, req=False)),
        "index_select_tail": int(bool(g("attention.indexer.kpool_select_tail", False, req=False))),
        "index_layers": ",".join(str(int(bool(x))) for x in ix),
        "bos_token_id": int(kv.get("tokenizer.ggml.bos_token_id", 0)),
        "eos_token_id": int(kv.get("tokenizer.ggml.eos_token_id", 1)),
        "pad_token_id": int(kv.get("tokenizer.ggml.padding_token_id", 0)),
    }
    if len(swa) < nl or len(heads) < nl:
        raise SystemExit("per-layer arrays shorter than the %d layers" % nl)
    e_layers = g("ple.layers", [], req=False) or []
    if e_layers:
        ngram, hpn = int(g("ple.ngram_size")), int(g("ple.heads_per_ngram"))
        cols = (ngram - 1) * hpn
        mult = [int(x) for x in g("ple.layer_multipliers")]
        offs = [int(x) for x in g("ple.head_offsets")]
        primes = [int(x) for x in g("ple.head_vocab_sizes")]
        ne = len(e_layers)
        if len(mult) != ne * ngram or len(offs) != ne * cols or len(primes) != ne * cols:
            raise SystemExit("ple metadata inconsistent: %d layers, %d mult, %d offs, %d primes" %
                             (ne, len(mult), len(offs), len(primes)))
        geo.update({
            "engram_layers": ",".join(str(int(x)) for x in e_layers),
            "engram_ngram": ngram,
            "engram_heads_per_ngram": hpn,
            "engram_head_dim": int(g("embedding_length_per_layer_input")),
            "engram_multipliers": ",".join(map(str, mult)),
            "engram_offsets": ",".join(map(str, offs)),
            "engram_primes": ",".join(map(str, primes)),
            "engram_pad_token_id": int(g("engram.pad_token_id")),
            "engram_rows": max(o + p for o, p in zip(offs, primes)),
        })
    return geo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="folder with the Hy4-flash GGUF shards")
    ap.add_argument("--shards", nargs="*", help="the shard files (default: every *.gguf in --model but mmproj)")
    ap.add_argument("--model-dir", help="the folder ds4.txt names (default: --model)")
    ap.add_argument("--out", help="the pack folder (default: <model>/strata-hy4)")
    a = ap.parse_args()
    model = pathlib.Path(a.model)
    out = pathlib.Path(a.out) if a.out else model / "strata-hy4"
    gs = [Gguf(p) for p in shards(model, a.shards)]
    kv = {}
    for g in gs:
        for k, v in g.kv.items():
            kv.setdefault(k, v)
    geo = geometry(kv)
    out.mkdir(parents=True, exist_ok=True)

    files, lines, unknown, seen = [], [], [], set()
    for fi, g in enumerate(gs):
        files.append(g.path.name)
        for name, typ, dims, off in g.tensors:
            if typ not in TYPES:
                unknown.append("%s (type %d)" % (name, typ))
                continue
            dt, blk, bb = TYPES[typ]
            n = 1
            for d in dims:
                n *= int(d)
            if int(dims[0]) % blk:
                raise SystemExit("%s: row of %d values is not whole %s blocks" % (name, dims[0], dt))
            nb = n // blk * bb
            if name in seen:
                raise SystemExit("tensor %s twice" % name)
            seen.add(name)
            lines.append("t %s %s %d %d %d %s" % (name, dt, fi, g.data_start + off, nb,
                                                  " ".join(str(int(d)) for d in reversed(dims))))
    if unknown:
        raise SystemExit("tensors of a type the pack does not know: " + ", ".join(unknown[:8]))
    for fi, g in enumerate(gs):   # every tensor inside its shard (a wrong block size shows here; a partial file is skipped)
        end = max([int(ln.split()[4]) + int(ln.split()[5]) for ln in lines if int(ln.split()[3]) == fi] or [0])
        size = g.path.stat().st_size
        if size >= g.data_start + (1 << 30) and end != size:
            raise SystemExit("%s: tensors end at %d, the file is %d bytes" % (g.path.name, end, size))
    # the trunk's tensors the engine needs: refuse a set that leaves any out (a shard missing)
    need = ["token_embd.weight", "output.weight", "output_norm.weight", "output_hc_fn.weight"]
    for il in range(geo["num_hidden_layers"]):
        need += ["blk.%d.%s.weight" % (il, x) for x in ("attn_norm", "attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_k_b",
                                                         "attn_v_b", "attn_gate", "attn_output", "post_attention_norm",
                                                         "ffn_norm", "post_ffw_norm", "hc_attn_fn", "hc_ffn_fn")]
    if "engram_layers" in geo:
        need.append("per_layer_token_embd.weight")
    missing = [n for n in need if n not in seen]
    if missing:
        raise SystemExit("the shards lack %d tensors the engine needs, first: %s" % (len(missing), missing[:4]))

    with (out / "tensors.txt").open("w") as f:
        for i, nm in enumerate(files):
            f.write("file %d %s\n" % (i, nm))
        for ln in lines:
            f.write(ln + "\n")
    geo["model_dir"] = str(pathlib.Path(a.model_dir) if a.model_dir else model.resolve())
    geo["format"] = "gguf"
    with (out / "ds4.txt").open("w") as f:
        for k, v in geo.items():
            f.write("%s %s\n" % (k, v))
    tm = kv.get("%s.engram.token_map" % ARCH)
    if tm is not None:
        vocab = geo["vocab_size"]
        full = [int(x) for x in tm] + list(range(len(tm), vocab))
        (out / "engram_map.bin").write_bytes(struct.pack("<%di" % vocab, *full[:vocab]))
    write_tokenizer(out / "tokenizer", kv, kv.get("tokenizer.chat_template"))
    tj = out / "tokenizer" / "tokenizer.json"
    t = json.loads(tj.read_text())
    t["model"] = ARCH   # (the server's arch hint; "pre" stays deepseek3: the same regexes)
    tj.write_text(json.dumps(t, indent=1))
    print("pack: %s: %d tensors in %d files, %d layers (+%d nextn), engram %s" %
          (out, len(lines), len(files), geo["num_hidden_layers"], geo["num_nextn_layers"],
           geo.get("engram_layers", "none")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
