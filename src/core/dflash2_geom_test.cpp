// src/core/dflash2_geom_test.cpp - Dflash2Drafter::load + one draft round of any pack geometry on a synthetic case (GPU, no target model).
//
//     dflash2_geom_test <pack> <case.bin> [--dump out.bin] [--rounds N]
//
// case.bin comes from tools/dflash2/mk_geom_case.py: random tap rows, an anchor, a random Q8_0 head over a draft-vocabulary subset, the anchor
// and mask embedding rows and, when it was given the drafter's safetensors, an independent CPU float reference of the block (numpy over the
// BF16 weights).  The engine reads Q8_0 weights and quantizes its activations, so the rows agree to quantization noise: the test checks every
// final row for NaN / Inf, the rows' cosine similarity, each draft row's top-16 (the CPU logits of the engine's rows against the reference's)
// and the walk's tokens.  --dump writes the engine's tokens, probabilities and final rows (old-vs-new engine comparisons: cmp the dumps).
// Built with -DDF2_OLD_API it compiles against the pre-geometry header (a fixed block of 8).
#include "strata/core/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using strata::core::Dflash2Drafter;

namespace {
float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else { int ee = -1; uint32_t mm = m; do { ++ee; mm <<= 1; } while ((mm & 0x400) == 0); bits = s | ((uint32_t) (127 - 15 - ee) << 23) | ((mm & 0x3ff) << 13); }
    } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: dflash2_geom_test <pack> <case.bin> [--dump out.bin] [--rounds N]\n"); return 2; }
    std::string dump;
    int rounds = 20;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--dump")) dump = argv[i + 1];
        else if (!std::strcmp(argv[i], "--rounds")) rounds = std::atoi(argv[i + 1]);
    }
    std::FILE* f = std::fopen(argv[2], "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
    int32_t hdr[10];
    if (std::fread(hdr, 4, 10, f) != 10 || hdr[0] != 0x43324644 || hdr[1] != 2) { std::fprintf(stderr, "not a DF2C v2 case\n"); return 2; }
    const int n_ctx = hdr[2], anchor = hdr[3], vp = hdr[4], H = hdr[5], nt = hdr[6], B = hdr[7], has_ref = hdr[8], D = B - 1;
    const size_t tapn = (size_t) nt * H;
    std::vector<float> taps((size_t) n_ctx * tapn), emb(2 * (size_t) H);
    std::vector<int32_t> dvocab(vp);
    const size_t row_bytes = (size_t) (H / 32) * 34;
    std::vector<uint8_t> head((size_t) vp * row_bytes);
    bool ok = std::fread(taps.data(), 4, taps.size(), f) == taps.size() && std::fread(emb.data(), 4, emb.size(), f) == emb.size() &&
              std::fread(dvocab.data(), 4, dvocab.size(), f) == dvocab.size() && std::fread(head.data(), 1, head.size(), f) == head.size();
    std::vector<int32_t> tok_ref(D), top_ref((size_t) D * 16);
    std::vector<float> prob_ref(D), fn_ref((size_t) B * H), topv_ref((size_t) D * 16);
    if (ok && has_ref)
        ok = std::fread(tok_ref.data(), 4, D, f) == (size_t) D && std::fread(prob_ref.data(), 4, D, f) == (size_t) D &&
             std::fread(fn_ref.data(), 4, fn_ref.size(), f) == fn_ref.size() && std::fread(top_ref.data(), 4, top_ref.size(), f) == top_ref.size() &&
             std::fread(topv_ref.data(), 4, topv_ref.size(), f) == topv_ref.size();
    std::fclose(f);
    if (!ok) { std::fprintf(stderr, "case file is cut short\n"); return 2; }

    std::string err;
    Dflash2Drafter d;
    if (!d.load(argv[1], 0, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
#if defined(DF2_OLD_API)
    const int drows = 8;
#else
    const int drows = d.rows();
    std::printf("pack: hidden %d, inter %d, %d layers, %zu taps, block %d\n", d.n_embd(), d.n_inter(), d.n_layers(), d.tap_layers().size(), d.rows());
#endif
    if (d.n_embd() != H || (int) d.tap_layers().size() != nt || drows != B) {
        std::fprintf(stderr, "the case (hidden %d, %d taps, block %d) is not this pack's geometry (hidden %d, %zu taps, block %d)\n", H, nt, B, d.n_embd(),
                     d.tap_layers().size(), drows);
        return 1;
    }
    float *d_taps = nullptr, *d_emb = nullptr;
    uint8_t* d_head = nullptr;
    cudaMalloc((void**) &d_taps, taps.size() * 4);
    cudaMalloc((void**) &d_emb, emb.size() * 4);
    cudaMalloc((void**) &d_head, head.size());
    cudaMemcpy(d_taps, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_emb, emb.data(), emb.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_head, head.data(), head.size(), cudaMemcpyHostToDevice);
    auto embed = [&](const int32_t*, int n, float* out, cudaStream_t cs) {   // row 0 the anchor, the rest the mask token
        cudaMemcpyAsync(out, d_emb, (size_t) H * 4, cudaMemcpyDeviceToDevice, cs);
        for (int i = 1; i < n; ++i) cudaMemcpyAsync(out + (size_t) i * H, d_emb + H, (size_t) H * 4, cudaMemcpyDeviceToDevice, cs);
    };
    if (!d.bind_raw(embed, d_head, 8, vp, dvocab, err)) { std::fprintf(stderr, "bind: %s\n", err.c_str()); return 1; }
    std::printf("drafter VRAM %.0f MiB\n", (double) d.vram_bytes() / 1048576.0);

    // the context but the last row, then one draft round that adds the last row (the anchor at position n_ctx)
    if (!d.context(d_taps, n_ctx - 1, 0, err)) { std::fprintf(stderr, "context: %s\n", err.c_str()); return 1; }
    std::vector<int32_t> drafts(16, -1);
    std::vector<float> probs(16, 0.0f);
    const float* last = d_taps + (size_t) (n_ctx - 1) * tapn;
    if (!d.draft(last, 1, n_ctx - 1, anchor, drafts.data(), probs.data(), err)) { std::fprintf(stderr, "draft: %s\n", err.c_str()); return 1; }
    std::vector<float> rows;
    if (!d.debug_rows(rows, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    int bad = 0;
    size_t nonfinite = 0;
    for (float v : rows) nonfinite += !std::isfinite(v);
    for (int i = 0; i < D; ++i) nonfinite += !std::isfinite(probs[i]);
    std::printf("non-finite values in the final rows and probabilities: %zu\n", nonfinite);
    if (nonfinite) ++bad;
    if (!dump.empty()) {
        std::FILE* o = std::fopen(dump.c_str(), "wb");
        if (!o) { std::fprintf(stderr, "cannot write %s\n", dump.c_str()); return 1; }
        std::fwrite(drafts.data(), 4, D, o);
        std::fwrite(probs.data(), 4, D, o);
        std::fwrite(rows.data(), 4, rows.size(), o);
        std::fclose(o);
    }
    std::printf("engine drafts:");
    for (int i = 0; i < D; ++i) std::printf(" %d", drafts[i]);
    std::printf("\n");
    if (has_ref) {
        double min_cos = 1.0;
        for (int r = 0; r < B; ++r) {
            double dot = 0, na = 0, nb = 0;
            for (int c = 0; c < H; ++c) {
                const double a = rows[(size_t) r * H + c], b = fn_ref[(size_t) r * H + c];
                dot += a * b; na += a * a; nb += b * b;
            }
            const double cs = dot / std::sqrt(na * nb + 1e-30);
            min_cos = std::min(min_cos, cs);
            std::printf("row %2d: cos %.5f  norm ratio %.4f\n", r, cs, std::sqrt(na / (nb + 1e-30)));
        }
        // the head on the CPU over the engine's rows (the dequantized Q8_0 rows the reference used), top-16 against the reference's
        std::vector<float> hd((size_t) vp * H);
        for (int v = 0; v < vp; ++v)
            for (int b = 0; b < H / 32; ++b) {
                const uint8_t* blk = head.data() + (size_t) v * row_bytes + (size_t) b * 34;
                const float dd = half_to_float((uint16_t) (blk[0] | (blk[1] << 8)));
                for (int j = 0; j < 32; ++j) hd[(size_t) v * H + b * 32 + j] = dd * (float) (int8_t) blk[2 + j];
            }
        int top1_same = 0, overlap = 0, same = 0;
        double max_dlogit = 0;
        for (int i = 0; i < D; ++i) {
            const float* x = rows.data() + (size_t) (i + 1) * H;
            std::vector<float> lg(vp);
            for (int v = 0; v < vp; ++v) { double s = 0; for (int c = 0; c < H; ++c) s += (double) x[c] * hd[(size_t) v * H + c]; lg[v] = (float) s; }
            std::vector<int> idx(vp);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
            int ov = 0;
            for (int k = 0; k < 16; ++k) {
                const int t = dvocab[idx[k]];
                for (int j = 0; j < 16; ++j) if (top_ref[(size_t) i * 16 + j] == t) { ++ov; max_dlogit = std::max(max_dlogit, (double) std::fabs(lg[idx[k]] - topv_ref[(size_t) i * 16 + j])); }
            }
            overlap += ov;
            top1_same += dvocab[idx[0]] == top_ref[(size_t) i * 16];
            same += drafts[i] == tok_ref[i];
            std::printf("draft %2d: engine %6d (p %.3f)  ref %6d (p %.3f)  top-1 engine %6d ref %6d (logit %.3f vs %.3f)  top-16 overlap %d\n", i, drafts[i], probs[i],
                        tok_ref[i], prob_ref[i], dvocab[idx[0]], top_ref[(size_t) i * 16], lg[idx[0]], topv_ref[(size_t) i * 16], ov);
        }
        std::printf("summary: min row cos %.5f, top-1 equal %d of %d, top-16 overlap %d of %d (max |dlogit| on shared %.4f), walk tokens equal %d of %d\n", min_cos,
                    top1_same, D, overlap, 16 * D, max_dlogit, same, D);
        if (min_cos < 0.98) { std::printf("FAIL: a final row's cosine similarity %.4f is below 0.98\n", min_cos); ++bad; }
        if (overlap < 12 * D) { std::printf("FAIL: the top-16 sets overlap in %d of %d\n", overlap, 16 * D); ++bad; }
    }
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; ++i)
        if (!d.draft(last, 1, n_ctx - 1, anchor, drafts.data(), probs.data(), err)) { std::fprintf(stderr, "draft: %s\n", err.c_str()); return 1; }
    const double ms = rounds > 0 ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / rounds : 0.0;
    std::printf("%.3f ms per round (1 context row + the block of %d)\n", ms, B);
    std::printf(bad ? "dflash2_geom_test: FAIL\n" : "dflash2_geom_test: ok\n");
    return bad ? 1 : 0;
}
