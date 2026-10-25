"""The input of src/core/dflash2_geom_test.cpp and, given the drafter's safetensors, an independent CPU float reference of one block.

    python mk_geom_case.py out.bin --hidden H --taps T --rows B                          (inputs only: old-vs-new engine comparisons)
    python mk_geom_case.py out.bin --model model.safetensors --config config.json [--mask mask_embedding.safetensors]

    common options: [--n-ctx 2300] [--vp 20000] [--seed 1] [--emb-std 1.0] [--q8-weights]

The case: n_ctx random tap rows (positions 0 .. n_ctx-1), an anchor token at position n_ctx, a head of `vp` random rows (Q8_0, the draft
vocabulary subset path: dvocab maps a row to a token id) and the embedding rows of the anchor and the mask token (random).  The reference is
z-lab's DFlash2DraftModel forward (as tools/dflash2/dflash2_ref.py ports it) in numpy float32 over the BF16 weights widened exactly (no Q8):
the final normalized block rows, each draft row's top-16 head rows and logits, and the selector's walk.  With --mask the mask rows are the
drafter's own mask embedding (what the engine does when the pack carries one).

File (little endian): i32 magic 'DF2C', version 2, n_ctx, anchor, vp, hidden, n_taps, rows, has_ref, 0; f32 taps [n_ctx][n_taps*hidden];
f32 emb [2][hidden] (anchor, mask); i32 dvocab [vp]; the head as Q8_0 blocks [vp][hidden/32][34]; when has_ref: i32 tokens [rows-1],
f32 probs [rows-1], f32 final rows [rows][hidden], i32 top-16 token ids [rows-1][16] (value-descending), f32 their logits [rows-1][16].
"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dflash2_pack import SafeTensors, quant_q8_0  # noqa: E402

MAGIC = 0x43324644   # "DF2C"


def dequant_q8_0(blob, rows, cols):
    b = np.frombuffer(blob, np.uint8).reshape(rows, cols // 32, 34)
    d = b[..., :2].copy().view(np.float16).astype(np.float32)          # [rows][nb][1]
    q = b[..., 2:].copy().view(np.int8).astype(np.float32)
    return (q * d).reshape(rows, cols)


def rms(x, w, eps):
    x = x.astype(np.float32)
    return (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w


def rope(x, pos, theta, hd):
    """neox rotate_half over the whole head dim; x [n, heads, hd], pos [n] (angles in float64, then float32)"""
    inv = 1.0 / (float(theta) ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    ang = pos.astype(np.float64)[:, None] * inv[None, :]
    ang = np.concatenate([ang, ang], -1)
    c, s = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
    h = hd // 2
    rot = np.concatenate([-x[..., h:], x[..., :h]], -1)
    return x * c + rot * s


class Ref:
    def __init__(self, st_path, cfg_path, q8_weights=False, act_q8=False):
        self.f = SafeTensors(st_path)
        self.act_q8 = act_q8
        self.q8 = q8_weights
        cfg = json.load(open(cfg_path))
        dc = cfg["dflash_config"]
        self.H, self.L, self.NH, self.NKV, self.HD = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.win, self.theta, self.eps = cfg["sliding_window"], cfg["rope_parameters"]["rope_theta"], cfg["rms_norm_eps"]
        self.gs, self.ks, self.block, self.taps = dc["conv_group_size"], dc["conv_kernel_size"], dc["block_size"], dc["target_layer_ids"]
        self.cache = {}

    def w(self, name):
        if name not in self.cache:
            w = self.f.get_float32(name)
            if self.q8 and w.ndim == 2 and "codebook" not in name:   # what the pack stores: ggml Q8_0 of the widened BF16 matrix
                w = dequant_q8_0(quant_q8_0(w), w.shape[0], w.shape[1])
            self.cache[name] = w
        return self.cache[name]

    def mm(self, x, name):
        """x @ W.T; with act_q8 the input rows are first rounded as the engine's planar activations are (int8 per 32 values, d = amax / 127)"""
        if self.act_q8:
            b = x.reshape(x.shape[0], -1, 32)
            d = np.abs(b).max(-1, keepdims=True) / 127.0
            x = (np.rint(b / np.where(d == 0, 1, d)) * d).reshape(x.shape).astype(np.float32)
        return x @ self.w(name).T

    def conv(self, x, dyn, base):
        """grouped dynamic 2-tap conv over the block rows: x [b, H], dyn [b, ks, groups], base [ks, H]"""
        b, H = x.shape
        g = H // self.gs
        out = np.zeros_like(x)
        for o in range(base.shape[0]):
            vals = x if o == 0 else np.concatenate([np.zeros((o, H), np.float32), x[:-o]], 0)
            k = base[o][None, :] + np.repeat(dyn[:, o, :], self.gs, axis=1)
            out += k * vals
        return out

    def forward(self, taps, s, emb_rows):
        """taps [n_ctx][n_taps*H] (positions 0..), the block at s (anchor + masks), emb_rows [b][H] -> the final normalized rows [b][H]"""
        H, NH, NKV, HD, b = self.H, self.NH, self.NKV, self.HD, emb_rows.shape[0]
        lo = max(0, s - self.win + 1)
        hc = rms(self.mm(taps[lo:s], "fc.weight"), self.w("hidden_norm.weight"), self.eps)    # only the rows the window sees
        cpos = np.arange(lo, s)
        pos = np.arange(s, s + b)
        groups = H // self.gs
        h = emb_rows.astype(np.float32)
        for l in range(self.L):
            p = "layers.%d." % l
            kc = rms((self.mm(hc, p + "self_attn.k_proj.weight")).reshape(-1, NKV, HD), self.w(p + "self_attn.k_norm.weight"), self.eps)
            kc = rope(kc, cpos, self.theta, HD)
            vc = (self.mm(hc, p + "self_attn.v_proj.weight")).reshape(-1, NKV, HD)
            x = rms(h, self.w(p + "input_layernorm.weight"), self.eps)
            ab = self.w(p + "attention_conv.base_kernel")                    # [2, ks, H]
            adyn = (self.mm(x, p + "attention_conv.kernel_projection.weight")).reshape(b, 2, self.ks, groups)
            x = self.conv(x, adyn[:, 0], ab[0])
            q = rope(rms((self.mm(x, p + "self_attn.q_proj.weight")).reshape(b, NH, HD), self.w(p + "self_attn.q_norm.weight"), self.eps), pos, self.theta, HD)
            kb = rope(rms((self.mm(x, p + "self_attn.k_proj.weight")).reshape(b, NKV, HD), self.w(p + "self_attn.k_norm.weight"), self.eps), pos, self.theta, HD)
            vb = (self.mm(x, p + "self_attn.v_proj.weight")).reshape(b, NKV, HD)
            K = np.concatenate([kc, kb], 0)                                     # [c+b, NKV, HD]
            V = np.concatenate([vc, vb], 0)
            kpos = np.concatenate([cpos, pos])
            vis = np.abs(pos[:, None] - kpos[None, :]) < self.win               # [b, c+b]
            rep = NH // NKV
            Kx = np.repeat(K, rep, axis=1)                                      # [c+b, NH, HD]
            Vx = np.repeat(V, rep, axis=1)
            sc = np.einsum("bhd,khd->hbk", q, Kx) * (HD ** -0.5)
            sc = np.where(vis[None], sc, -np.inf)
            sc = sc - sc.max(-1, keepdims=True)
            att = np.exp(sc)
            att /= att.sum(-1, keepdims=True)
            o = np.einsum("hbk,khd->bhd", att, Vx).reshape(b, NH * HD).astype(np.float32)
            o = self.mm(o, p + "self_attn.o_proj.weight")
            h = h + self.conv(o, adyn[:, 1], ab[1])
            x = rms(h, self.w(p + "post_attention_layernorm.weight"), self.eps)
            mb = self.w(p + "mlp_conv.base_kernel")
            mdyn = (self.mm(x, p + "mlp_conv.kernel_projection.weight")).reshape(b, 2, self.ks, groups)
            x = self.conv(x, mdyn[:, 0], mb[0])
            g = self.mm(x, p + "mlp.gate_proj.weight")
            u = self.mm(x, p + "mlp.up_proj.weight")
            m = self.mm((g / (1.0 + np.exp(-g))) * u, p + "mlp.down_proj.weight")
            h = h + self.conv(m.astype(np.float32), mdyn[:, 1], mb[1])
        return rms(h, self.w("norm.weight"), self.eps).astype(np.float32)

    def select(self, rows, head, dvocab, anchor, top_k=16):
        out = rows[1:]
        logits = out @ head.T                                                   # [b-1, vp]
        idx = np.argsort(-logits, axis=1, kind="stable")[:, :top_k]
        unary = np.take_along_axis(logits, idx, 1)
        cand = dvocab[idx]
        hp = self.mm(out, "candidate_selector.hidden_projection.weight")
        _, _, A = self.f.raw("candidate_selector.predecessor_codebook")
        _, shp, B = self.f.raw("candidate_selector.successor_codebook")
        rank = shp[1]
        cb = lambda raw, t: (np.frombuffer(raw[t * rank * 2:(t + 1) * rank * 2], np.uint16).astype(np.uint32) << 16).view(np.float32)
        pred, toks, probs = anchor, [], []
        for i in range(out.shape[0]):
            succ = np.stack([cb(B, int(t)) for t in cand[i]])
            sc = unary[i] + succ @ (cb(A, pred) * hp[i])
            j = int(np.argmax(sc))
            e = np.exp(sc - sc.max())
            probs.append(float(e[j] / e.sum()))
            pred = int(cand[i][j])
            toks.append(pred)
        return toks, probs, cand.astype(np.int32), unary.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model")
    ap.add_argument("--config")
    ap.add_argument("--mask")
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--taps", type=int)
    ap.add_argument("--rows", type=int)
    ap.add_argument("--n-ctx", type=int, default=2300)
    ap.add_argument("--vp", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--emb-std", type=float, default=1.0, help="the std of the random anchor / mask embedding rows")
    ap.add_argument("--q8-weights", action="store_true", help="the reference's matrices as the pack's Q8_0 (isolates the activation path)")
    ap.add_argument("--act-q8", action="store_true", help="round every matrix input as the engine's int8 activations (a sensitivity probe, not a reference)")
    a = ap.parse_args()
    ref = None
    if a.model:
        ref = Ref(a.model, a.config, a.q8_weights, a.act_q8)
        H, nt, B = ref.H, len(ref.taps), ref.block
    else:
        H, nt, B = a.hidden, a.taps, a.rows
    V = 248320
    rng = np.random.default_rng(a.seed)
    anchor = int(rng.integers(1000, 200000))
    taps = rng.standard_normal((a.n_ctx, nt * H), dtype=np.float32)
    emb = (rng.standard_normal((2, H), dtype=np.float32) * a.emb_std).astype(np.float32)
    dvocab = np.sort(rng.choice(V, size=a.vp, replace=False)).astype(np.int32)
    head = (rng.standard_normal((a.vp, H), dtype=np.float32) * 0.05).astype(np.float32)
    head_blob = quant_q8_0(head)
    head_dq = dequant_q8_0(head_blob, a.vp, H)
    with open(a.out, "wb") as f:
        f.write(struct.pack("<10i", MAGIC, 2, a.n_ctx, anchor, a.vp, H, nt, B, 1 if ref else 0, 0))
        f.write(taps.tobytes())
        f.write(emb.tobytes())
        f.write(dvocab.tobytes())
        f.write(head_blob)
        if ref:
            mask_row = emb[1]
            if a.mask:
                m = SafeTensors(a.mask)
                mask_row = m.get_float32(next(iter(m.header))).reshape(-1)
            t0 = time.time()
            rows = ref.forward(taps, a.n_ctx, np.stack([emb[0]] + [mask_row] * (B - 1)))
            toks, probs, top, topv = ref.select(rows, head_dq, dvocab, anchor)
            assert np.isfinite(rows).all()
            f.write(struct.pack("<%di" % (B - 1), *toks))
            f.write(struct.pack("<%df" % (B - 1), *probs))
            f.write(rows.tobytes())
            f.write(top.tobytes())
            f.write(topv.tobytes())
            print("reference %.1f s: tokens %s probs %s" % (time.time() - t0, toks, [round(p, 3) for p in probs]))
    print("case written:", a.out, "hidden", H, "taps", nt, "rows", B, "n_ctx", a.n_ctx, "anchor", anchor)


if __name__ == "__main__":
    main()
