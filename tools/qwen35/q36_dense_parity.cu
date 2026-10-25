// tools/qwen35/q36_dense_parity.cu - the q36 engine's dense products on a real model file's tensors against ggml's own
// dequantizer (to_float) and a double-precision product: the decode MMVQ (q8_1 activations, plain and packed Q8_0), the
// prompt GEMM (FP16, prefill::Gemm::native) and the token embedding rows.  Written for Ornith-1.5-122B (qwen35moe, n_embd
// 3072, Q5_K / Q6_K / Q8_0 dense), whose dense types the Qwen3.6-35B files do not all carry.
//
//   q36_dense_parity GGUF [tensor ...]        (default: one tensor of each dense type and shape of the file)
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/gemm.hpp"

#include "ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

#define CK(x)                                                                                                 \
    do {                                                                                                      \
        cudaError_t e_ = (x);                                                                                 \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } \
    } while (0)

static double rel_l1(const std::vector<float>& a, const std::vector<double>& ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num += std::fabs((double) a[i] - ref[i]); den += std::fabs(ref[i]); }
    return num / (den > 0 ? den : 1);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: q36_dense_parity GGUF [tensor ...]\n"); return 2; }
    const strata::GgufModel gm(strata::gguf_split_paths(argv[1]));
    std::vector<std::string> names;
    for (int i = 2; i < argc; ++i) names.push_back(argv[i]);
    if (names.empty())
        names = {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight", "blk.1.ssm_out.weight",
                 "blk.29.ssm_out.weight", "blk.33.attn_qkv.weight", "blk.3.attn_q.weight", "blk.3.attn_k.weight",
                 "blk.3.attn_output.weight", "blk.23.attn_q.weight", "blk.23.attn_output.weight",
                 "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_down_shexp.weight", "blk.5.ffn_down_shexp.weight",
                 "blk.48.nextn.eh_proj.weight", "output.weight"};
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    strata::prefill::Gemm gemm;
    std::string gerr;
    if (!gemm.init(st, (int64_t) 3072 * 248320, gerr)) { std::fprintf(stderr, "gemm: %s\n", gerr.c_str()); return 1; }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0;
    for (const std::string& name : names) {
        size_t s = 0;
        const strata::TensorInfo* t = gm.find(name, &s);
        if (!t) { std::printf("%s: missing\n", name.c_str()); continue; }
        const int type = (int) t->type, n_in = (int) t->shape[0], n_out = (int) t->shape[1];
        const uint8_t* w = gm.shard(s).tensor_data(*t);
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        const auto* tr = ggml_get_type_traits((ggml_type) type);
        const size_t rb = ggml_row_size((ggml_type) type, n_in);
        // rows checked: all of them up to 8192, else an even sample (the head)
        const int stride = n_out > 8192 ? n_out / 4096 : 1;
        const int T = 9;   // 9 columns: the decode MMVQ in launches of <= 8, the GEMM path above kGemmT
        std::vector<float> x((size_t) T * n_in);
        for (float& v : x) v = nd(rng);
        std::vector<float> wrow(n_in);
        std::vector<double> ref((size_t) T * n_out, 0.0);
        std::vector<char> used(n_out, 0);
        for (int r = 0; r < n_out; r += stride) {
            used[r] = 1;
            tr->to_float(w + (size_t) r * rb, wrow.data(), n_in);
            for (int c = 0; c < T; ++c) {
                double a = 0;
                for (int i = 0; i < n_in; ++i) a += (double) wrow[i] * x[(size_t) c * n_in + i];
                ref[(size_t) c * n_out + r] = a;
            }
        }
        uint8_t* dw = nullptr;
        CK(cudaMalloc(&dw, nb));
        CK(cudaMemcpy(dw, w, nb, cudaMemcpyHostToDevice));
        float *dx = nullptr, *dy = nullptr;
        void* dq = nullptr;
        __half* dx16 = nullptr;
        CK(cudaMalloc(&dx, x.size() * 4));
        CK(cudaMalloc(&dy, (size_t) T * n_out * 4));
        CK(cudaMalloc(&dq, K::native_q8_1_bytes(n_in, 1) * T));
        CK(cudaMalloc(&dx16, x.size() * 2));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        std::vector<__half> xh(x.size());
        for (size_t i = 0; i < x.size(); ++i) xh[i] = __float2half(x[i]);
        CK(cudaMemcpy(dx16, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
        auto pick = [&](const std::vector<float>& y, std::vector<float>& ys, std::vector<double>& rs) {
            ys.clear(); rs.clear();
            for (int c = 0; c < T; ++c)
                for (int r = 0; r < n_out; ++r)
                    if (used[r]) { ys.push_back(y[(size_t) c * n_out + r]); rs.push_back(ref[(size_t) c * n_out + r]); }
        };
        std::vector<float> y((size_t) T * n_out), ys;
        std::vector<double> rs;
        // decode MMVQ: the engine's image of 8 + 1 columns (one long vector), launches of <= 8 columns
        K::native_quantize_q8_1(dx, dq, n_in * T, 1, st);
        const size_t qb = K::native_q8_1_bytes(n_in, 1);
        auto mmvq = [&]() {
            for (int c0 = 0; c0 < T; c0 += 8) {
                const int nc = std::min(8, T - c0);
                K::native_mmvq(type, dw, (const char*) dq + (size_t) c0 * qb, dy + (size_t) c0 * n_out, n_in, n_out, nc, st);
            }
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            pick(y, ys, rs);
            return rel_l1(ys, rs);
        };
        const double e_mmvq = K::native_mmvq_supported(type) ? mmvq() : -1;
        double e_pack = -1;
        if (type == 8 && K::native_q8_0_packed_eligible(n_in, n_out)) {
            std::vector<uint8_t> packed(nb);
            K::native_q8_0_pack_host(w, packed.data(), n_in, n_out);
            uint8_t* pd = nullptr;
            CK(cudaMalloc(&pd, nb));
            CK(cudaMemcpy(pd, packed.data(), nb, cudaMemcpyHostToDevice));
            K::native_q8_0_packed_register(dw, pd, n_in, n_out);
            e_pack = mmvq();
            K::native_q8_0_packed_unregister(dw);
            CK(cudaFree(pd));
        }
        gemm.native((const uint16_t*) dx16, type, dw, dy, T, n_out, n_in);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        pick(y, ys, rs);
        const double e_gemm = rel_l1(ys, rs);
        const bool ok = e_mmvq < 3e-2 && e_gemm < 5e-3 && e_pack < 3e-2;
        bad += ok ? 0 : 1;
        std::printf("%-30s %-5s [%6d x %6d]  mmvq rel %.2e  packed %.2e  gemm(fp16) rel %.2e  %s\n", name.c_str(), t->type_name(),
                    n_in, n_out, e_mmvq, e_pack, e_gemm, ok ? "ok" : "BAD");
        CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dy)); CK(cudaFree(dq)); CK(cudaFree(dx16));
    }
    {   // the token embedding: rows of a few ids through iq_embed_rows against to_float
        size_t s = 0;
        const strata::TensorInfo* t = gm.find("token_embd.weight", &s);
        if (t) {
            const int type = (int) t->type, n = (int) t->shape[0];
            const size_t rb = ggml_row_size((ggml_type) type, n);
            const uint8_t* w = gm.shard(s).tensor_data(*t);
            const uint64_t nb = strata::tensor_payload_bytes(*t);
            uint8_t* dw = nullptr;
            CK(cudaMalloc(&dw, nb));
            CK(cudaMemcpy(dw, w, nb, cudaMemcpyHostToDevice));
            const std::vector<int32_t> ids = {2, 271, 760, 7734, 248045, 248319};
            int32_t* dids = nullptr;
            float* dy = nullptr;
            CK(cudaMalloc(&dids, ids.size() * 4));
            CK(cudaMalloc(&dy, ids.size() * n * 4));
            CK(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
            K::iq_embed_rows(type, dw, rb, dids, (int64_t) ids.size(), n, dy, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> got(ids.size() * n), want(n);
            CK(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost));
            double mx = 0;
            for (size_t k = 0; k < ids.size(); ++k) {
                ggml_get_type_traits((ggml_type) type)->to_float(w + (size_t) ids[k] * rb, want.data(), n);
                for (int i = 0; i < n; ++i) mx = std::max(mx, (double) std::fabs(got[k * n + i] - want[i]));
            }
            std::printf("token_embd %s rows: max |gpu - to_float| %.3e %s\n", t->type_name(), mx, mx < 1e-5 ? "ok" : "BAD");
            bad += mx < 1e-5 ? 0 : 1;
        }
    }
    std::printf("q36_dense_parity: %d bad\n", bad);
    return bad ? 1 : 0;
}
