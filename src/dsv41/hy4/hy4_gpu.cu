// src/dsv41/hy4/hy4_gpu.cu - Tencent Hy4-flash (hy_v4_flash) on the GPU: the dsv41 engine's Hy4 path (strata-hy4,
// CMake STRATA_BUILD_HY4; nothing of the DeepSeek engine is touched).
//
// On the GPU: every dense weight (Q8_0 / BF16 / F32 as the pack has them, uploaded once), the hyper-connections, the
// norms, the gated MLA (latent F16 cache, 576-wide keys = latent 512 | rope 64, 512-wide values, sinks, sliding
// window 512 or the whole context - exact to the compressed indexer's 2048 keys, which is not run), the Engram
// arithmetic, the router logits, the shared expert, the latent projections around the routed experts, the head.
// On the CPU lane: the routed experts - 16 of 512 a token, read in place from the GGUF (mmap: the page cache is the
// RAM tier) with ggml-cpu's dot products, while the GPU runs the shared expert.  The Engram rows are read from the
// table's shard with pread (the SSD path; a few KB a token), all four modules at the start of a window.
// The graph is llama.cpp's src/models/hy-v4-flash.cpp (PR #32517); strata-hy4-ref is the per-op oracle (--dump-sums
// prints the same names).
//
//   strata-hy4 --pack DIR --ids 1,2,3 [--n 50] [--teacher K] [--threads N] [--ctx 4096] [--dump-sums] [--bench]

#include "hy4_common.hpp"

#include <chrono>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CK(x)                                                                                                           \
    do {                                                                                                                \
        cudaError_t e_ = (x);                                                                                           \
        if (e_ != cudaSuccess) hy4::die(std::string("CUDA: ") + cudaGetErrorString(e_) + " at " #x);                   \
    } while (0)

namespace hy4 {

constexpr int kMaxT = 16;   // tokens a pass (prompt windows; decode: 1)

// ------------------------------------------------------------------ kernels
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

enum { kF32 = 0, kBF16 = 1, kQ80 = 2 };

// y[b][t][r] = W[b][r] . x[b][t] for r < rows, t < nt: a warp a row, every token of the pass against the row
// (the weight read once).  Batches (blockIdx.y): per-head matrices (w_bs bytes apart) or none.
struct Gemv {
    const uint8_t* w;
    size_t rb, w_bs;
    int rows, cols, nt;
    const float* x;
    long long x_ts, x_bs;   // floats between tokens, batches
    float* y;
    long long y_ts, y_bs;
    int accumulate;         // y += instead of y =
};

template <int FMT>
__global__ void __launch_bounds__(256) gemv_k(Gemv g) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp, b = blockIdx.y;
    if (r >= g.rows) return;
    const uint8_t* wr = g.w + (size_t) b * g.w_bs + (size_t) r * g.rb;
    const float* xb = g.x + (long long) b * g.x_bs;
    float acc[kMaxT];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) acc[t] = 0.0f;
    if (FMT == kQ80) {
        const int nb = g.cols / 32;
        for (int blk = lane; blk < nb; blk += 32) {
            const uint8_t* p = wr + (size_t) blk * 34;
            const float d = __half2float(*(const __half*) p);
            const int8_t* q = (const int8_t*) (p + 2);
            float wv[32];
#pragma unroll
            for (int j = 0; j < 32; ++j) wv[j] = (float) q[j] * d;
#pragma unroll
            for (int t = 0; t < kMaxT; ++t) {
                if (t >= g.nt) break;
                const float4* xv = (const float4*) (xb + (long long) t * g.x_ts + blk * 32);
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 v = xv[j];
                    s += wv[4 * j] * v.x + wv[4 * j + 1] * v.y + wv[4 * j + 2] * v.z + wv[4 * j + 3] * v.w;
                }
                acc[t] += s;
            }
        }
    } else if (FMT == kBF16) {
        const uint32_t* w2 = (const uint32_t*) wr;
        for (int i = lane; i < g.cols / 2; i += 32) {
            const uint32_t u = w2[i];
            const float w0 = bf16f((uint16_t) (u & 0xffff)), w1 = bf16f((uint16_t) (u >> 16));
#pragma unroll
            for (int t = 0; t < kMaxT; ++t) {
                if (t >= g.nt) break;
                const float2 v = *(const float2*) (xb + (long long) t * g.x_ts + 2 * i);
                acc[t] += w0 * v.x + w1 * v.y;
            }
        }
    } else {
        const float* wf = (const float*) wr;
        for (int i = lane; i < g.cols; i += 32) {
            const float w0 = wf[i];
#pragma unroll
            for (int t = 0; t < kMaxT; ++t) {
                if (t >= g.nt) break;
                acc[t] += w0 * xb[(long long) t * g.x_ts + i];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        if (t >= g.nt) break;
        const float s = warp_sum(acc[t]);
        if (lane == 0) {
            float* yp = g.y + (long long) b * g.y_bs + (long long) t * g.y_ts + r;
            *yp = g.accumulate ? *yp + s : s;
        }
    }
}

// x[t] = x[t] / rms(x[t]) * w (w null: none); the first n of rows `stride` apart, out may be x
__global__ void rmsnorm_k(const float* x, float* out, int n, long long stride, float eps, const float* w) {
    const float* xr = x + (size_t) blockIdx.x * stride;
    float* o = out + (size_t) blockIdx.x * stride;
    __shared__ float red[32];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float r = rsqrtf(red[0] / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = xr[i] * r * (w ? w[i] : 1.0f);
}

// hyper-connections: from the mixes (mix [t][2hc] or [t][hc] for the head) the pre weights, the post gates, and
// cur[t] = sum_k pre[k] h[t][k]
__global__ void hc_pre_k(const float* h, const float* mix, const float* sc, const float* base, int hc, int dim,
                         float eps, float mag, int head, float* cur, float* post) {
    const int t = blockIdx.x;
    __shared__ float pre[8];
    if (threadIdx.x < hc) {
        const int k = threadIdx.x;
        const int nm = head ? hc : 2 * hc;
        pre[k] = 1.0f / (1.0f + __expf(-(mix[t * nm + k] * sc[0] + base[k]))) + eps;
        if (!head)
            post[t * hc + k] = 1.0f / (1.0f + __expf(-(mix[t * nm + hc + k] * sc[1] + base[hc + k]))) * mag + eps;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float s = 0.0f;
        for (int k = 0; k < hc; ++k) s += h[((size_t) t * hc + k) * dim + i] * pre[k];
        cur[(size_t) t * dim + i] = s;
    }
}
__global__ void hc_post_k(float* h, const float* y, const float* post, int hc, int dim) {
    const int t = blockIdx.y, k = blockIdx.x;
    const float p = post[t * hc + k];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) h[((size_t) t * hc + k) * dim + i] += y[(size_t) t * dim + i] * p;
}
__global__ void broadcast_k(float* h, const float* e, int hc, int dim) {   // the embedding into every stream
    const int t = blockIdx.y, k = blockIdx.x;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) h[((size_t) t * hc + k) * dim + i] = e[(size_t) t * dim + i];
}

// rope NORM (consecutive pairs) on rows: x[t][h] at col off, rd dims, position pos0 + t
__global__ void rope_k(float* x, int heads, int stride_h, long long stride_t, int off, int rd, int pos0, float base) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x * 2;
    if (i >= rd) return;
    float* p = x + (long long) t * stride_t + (long long) h * stride_h + off;
    const float th = (float) (pos0 + t) * powf(base, -(float) i / (float) rd);
    float s, c;
    sincosf(th, &s, &c);
    const float a = p[i], b = p[i + 1];
    p[i] = a * c - b * s;
    p[i + 1] = a * s + b * c;
}

// q_pe (after rope) next to the absorbed nope: qa[t][h][kvr + i] = q[t][h][nope + i]
__global__ void qpe_k(const float* q, float* qa, int H, int qkd, int nope, int kvr, int rd) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    if (i < rd) qa[((size_t) t * H + h) * (kvr + rd) + kvr + i] = q[((size_t) t * H + h) * qkd + nope + i];
}

// the new rows into the F16 latent cache: kv[t] (normed latent | roped k_pe) at position pos0 + t
__global__ void kv_store_k(const float* kv, __half* cache, int kd, int pos0) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < kd; i += blockDim.x)
        cache[(size_t) (pos0 + t) * kd + i] = __float2half(kv[(size_t) t * kd + i]);
}

// attention of query (head h, token t at position pos0 + t) over cache positions [k0, p]: scores (Q and K in F16, as
// llama.cpp's CPU flash attention), the sink, the value sum over the latent (the first kvr of each row)
__global__ void __launch_bounds__(256) attn_k(const float* qa, const __half* cache, const float* sinks, int H, int kd,
                                              int kvr, int pos0, int win, float scale, float* out) {
    extern __shared__ float sm[];
    const int h = blockIdx.x, t = blockIdx.y;
    const int p = pos0 + t;
    const int k0 = win > 0 ? max(0, p - win + 1) : 0, nk = p - k0 + 1;
    float* qs = sm;            // [kd]
    float* sc = sm + kd;       // [nk]
    __shared__ float red[32];
    const float* q = qa + ((size_t) t * H + h) * kd;
    for (int i = threadIdx.x; i < kd; i += blockDim.x) qs[i] = __half2float(__float2half(q[i]));
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int j = warp; j < nk; j += nw) {
        const __half* kr = cache + (size_t) (k0 + j) * kd;
        float s = 0.0f;
        for (int i = lane; i < kd; i += 32) s += qs[i] * __half2float(kr[i]);
        s = warp_sum(s);
        if (lane == 0) sc[j] = s * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) m = fmaxf(m, sc[j]);
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = sinks[h];
        for (int w = 0; w < nw; ++w) v = fmaxf(v, red[w]);
        red[0] = v;
    }
    __syncthreads();
    m = red[0];
    __syncthreads();
    float s = 0.0f;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        const float e = __expf(sc[j] - m);
        sc[j] = e;
        s += e;
    }
    s = warp_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = __expf(sinks[h] - m);
        for (int w = 0; w < nw; ++w) v += red[w];
        red[0] = v;
    }
    __syncthreads();
    const float inv = 1.0f / red[0];
    float* o = out + ((size_t) t * H + h) * kvr;
    for (int i = threadIdx.x; i < kvr; i += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j < nk; ++j) a += sc[j] * __half2float(cache[(size_t) (k0 + j) * kd + i]);
        o[i] = a * inv;
    }
}

__global__ void sigmoid_mul_k(float* o, const float* g, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] *= 1.0f / (1.0f + __expf(-g[i]));
}
__global__ void swiglu_k(float* g, const float* u, size_t n, float lim) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = g[i], b = u[i];
    if (lim > 0.0f) {
        a = fminf(a, lim);
        b = fminf(fmaxf(b, -lim), lim);
    }
    g[i] = a / (1.0f + __expf(-a)) * b;
}
__global__ void add_k(float* y, const float* x, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}
__global__ void add_bias_k(float* y, const float* b, size_t per, size_t n) {   // y[t][i] += b[i]
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += b[i % per];
}

// Engram: kv[t] = (hc keys | value) after the projection + bias; for stream k:
//   gate = sigmoid(signed sqrt(rms(h_k) . rms(key_k) . egate_k / sqrt(dim))), h_k += rms(value) * gamma * (gate + hc_scale_k)
__device__ float block_sum256(float v, float* red) {
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) s += red[w];
    return s;
}
__global__ void __launch_bounds__(256) engram_k(float* h, const float* kv, const float* egate, const float* gamma,
                                                const float* hcs, const float* valid, int hc, int dim, float eps) {
    const int k = blockIdx.x, t = blockIdx.y;
    __shared__ float red[32];
    if (valid[t] == 0.0f) return;
    float* hk = h + ((size_t) t * hc + k) * dim;
    const float* key = kv + ((size_t) t * (hc + 1) + k) * dim;
    const float* val = kv + ((size_t) t * (hc + 1) + hc) * dim;
    float sh = 0.0f, sk = 0.0f, sd = 0.0f, sv = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        sh += hk[i] * hk[i];
        sk += key[i] * key[i];
        sd += hk[i] * key[i] * egate[(size_t) k * dim + i];
        sv += val[i] * val[i];
    }
    sh = block_sum256(sh, red);
    sk = block_sum256(sk, red);
    sd = block_sum256(sd, red);
    sv = block_sum256(sv, red);
    const float rh = rsqrtf(sh / dim + eps), rk = rsqrtf(sk / dim + eps), rv = rsqrtf(sv / dim + eps);
    const float dot = sd * rh * rk * rsqrtf((float) dim);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float g = 1.0f / (1.0f + __expf(-(dot < 0.0f ? -mag : mag)));
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        hk[i] += val[i] * rv * gamma[i] * (g + hcs[(size_t) k * dim + i]);
}

// ------------------------------------------------------------------ device weights
struct DMat {
    uint8_t* d = nullptr;
    int fmt = kF32;
    int rows = 0, cols = 0;
    size_t rb = 0;
};
struct DVec {
    float* d = nullptr;
    int n = 0;
};

static size_t g_vram = 0;
static void* dalloc(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n));
    g_vram += n;
    return p;
}

static DMat upload(const Tensor& x, int64_t heads = -1) {   // a matrix (or the [heads][rows][cols] stack) as stored
    DMat m;
    const size_t nd = x.dims.size();
    m.cols = (int) x.dims[nd - 1];
    m.rows = (int) x.dims[nd - 2];
    (void) heads;
    if (x.dtype == "Q8_0") m.fmt = kQ80, m.rb = (size_t) m.cols / 32 * 34;
    else if (x.dtype == "BF16") m.fmt = kBF16, m.rb = (size_t) m.cols * 2;
    else if (x.dtype == "F32") m.fmt = kF32, m.rb = (size_t) m.cols * 4;
    else die("the GPU path has no kernel for " + x.dtype + " weights");
    if (m.cols % 32) die("a row of " + std::to_string(m.cols) + " values");
    m.d = (uint8_t*) dalloc(x.bytes);
    CK(cudaMemcpy(m.d, x.data, x.bytes, cudaMemcpyHostToDevice));
    return m;
}
static DVec upvec(const std::vector<float>& v) {
    DVec d;
    d.n = (int) v.size();
    d.d = (float*) dalloc(v.size() * 4);
    CK(cudaMemcpy(d.d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

// y = W x for nt tokens (x rows x_ts apart, y rows y_ts apart); batches: heads of a [b][rows][cols] stack
static void gemv(const DMat& m, const float* x, long long x_ts, float* y, long long y_ts, int nt, cudaStream_t s,
                 int batches = 1, long long x_bs = 0, long long y_bs = 0, int rows = -1, bool acc = false) {
    Gemv g;
    g.w = m.d;
    g.rb = m.rb;
    g.rows = rows > 0 ? rows : m.rows;
    g.w_bs = (size_t) g.rows * m.rb;
    g.cols = m.cols;
    g.x_ts = x_ts;
    g.x_bs = x_bs;
    g.y_ts = y_ts;
    g.y_bs = y_bs;
    g.accumulate = acc ? 1 : 0;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        g.nt = std::min(kMaxT, nt - t0);
        g.x = x + (long long) t0 * x_ts;
        g.y = y + (long long) t0 * y_ts;
        dim3 grid((unsigned) ((g.rows + 7) / 8), (unsigned) batches);
        if (m.fmt == kQ80) gemv_k<kQ80><<<grid, 256, 0, s>>>(g);
        else if (m.fmt == kBF16) gemv_k<kBF16><<<grid, 256, 0, s>>>(g);
        else gemv_k<kF32><<<grid, 256, 0, s>>>(g);
    }
    CK(cudaGetLastError());
}

static unsigned blocks(size_t n) { return (unsigned) ((n + 255) / 256); }

// ------------------------------------------------------------------ the model
struct GLayer {
    int H = 0;
    bool swa = false, dense = false;
    int eg = -1;
    DMat q_a, q_b, kv_a, k_b, v_b, gate, wo;
    DVec attn_norm, q_a_norm, kv_a_norm, sinks, post_attn, ffn_norm, post_ffn;
    DMat hca_fn, hcf_fn;
    DVec hca_base, hca_scale, hcf_base, hcf_scale;
    DMat ffn_gate, ffn_up, ffn_down;
    DMat router, routed_down, routed_up, sh_gate, sh_up, sh_down;
    std::vector<float> router_b;
    const Tensor *gexp = nullptr, *uexp = nullptr, *dexp = nullptr;
    DMat eg_kv;
    DVec eg_kv_b, eg_gate, eg_gamma, eg_hc;
    std::vector<float> eg_lookup;
    __half* cache = nullptr;
};

struct Engine {
    Pack pk;
    int dim = 0, nl = 0, hc = 0, nexp = 0, kexp = 0, ff = 0, lat = 0, kvr = 0, rd = 0, qkd = 0, vd = 0, qlora = 0,
        win = 0, vocab = 0, dense_ff = 0, ctx = 4096, maxH = 0;
    float eps = 1e-5f, hc_eps = 1e-6f, hc_mag = 2.0f, scale = 1.0f, lim = 0.0f;
    double theta = 1e7, theta_swa = 1e4;
    std::vector<GLayer> L;
    Mat embd;   // host (mmap): a row a token
    DMat out, hch_fn;
    DVec out_norm, hch_base, hch_scale;
    // Engram
    int eg_ngram = 0, eg_hpn = 0, eg_hd = 0, eg_cols = 0, eg_fd = -1, eg_type = -1;
    bool eg_f8 = true;
    size_t eg_rb = 0;
    uint64_t eg_base = 0;   // the table's offset in its shard
    std::vector<uint64_t> eg_mult, eg_off, eg_prime;
    std::vector<int32_t> eg_map;
    int64_t eg_pad = 0;
    std::vector<int> eg_layers;
    std::vector<int32_t> toks;
    bool dump = false;
    cudaStream_t st = nullptr;
    cudaEvent_t ev_route = nullptr;
    Pool* P = nullptr;
    // scratch (device)
    float *h = nullptr, *flat = nullptr, *mix = nullptr, *post = nullptr, *cur = nullptr, *y = nullptr, *qr = nullptr,
          *q = nullptr, *qa = nullptr, *kv = nullptr, *att = nullptr, *o = nullptr, *g = nullptr, *u = nullptr,
          *xin = nullptr, *acc = nullptr, *sh = nullptr, *logits = nullptr, *e = nullptr, *eg_r = nullptr,
          *eg_kv = nullptr, *eg_valid = nullptr, *rlog = nullptr;
    // pinned host
    float *h_rlog = nullptr, *h_xin = nullptr, *h_acc = nullptr, *h_e = nullptr, *h_eg = nullptr, *h_logits = nullptr,
          *h_valid = nullptr;
    double t_cpu = 0, t_wait = 0;
    // HY4_CACHE_BONUS=b (opt-in, default 0: off): b added to the selection score (not the weight) of an expert whose
    // gate / up / down rows are in the page cache - the 14th-16th picks have ~1e-4 margins, so a resident expert wins
    // a near-tie instead of a cold read.  Residency from mincore over each layer's expert tensors, every 16 forwards.
    float cache_bonus = 0.0f;
    std::vector<std::vector<uint8_t>> resident;   // [layer][expert]
    int64_t forwards = 0, bonus_flips = 0, picks_total = 0, picks_resident = 0;

    static void resident_of(const Tensor& t, int nexp, std::vector<uint8_t>& out) {   // out[e] &= every page of e in
        const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
        const uintptr_t a0 = (uintptr_t) t.data & ~(uintptr_t) (pg - 1);
        const uintptr_t a1 = ((uintptr_t) t.data + t.bytes + pg - 1) & ~(uintptr_t) (pg - 1);
        std::vector<unsigned char> v((a1 - a0) / pg);
        if (mincore((void*) a0, a1 - a0, v.data()) != 0) return;
        const size_t per = t.bytes / (size_t) nexp;
        for (int e = 0; e < nexp; ++e) {
            const uintptr_t b0 = (uintptr_t) t.data + (size_t) e * per, b1 = b0 + per;
            bool in = true;
            for (uintptr_t q2 = b0 & ~(uintptr_t) (pg - 1); q2 < b1 && in; q2 += pg) in = (v[(q2 - a0) / pg] & 1) != 0;
            out[(size_t) e] &= in ? 1 : 0;
        }
    }
    void refresh_resident() {
        resident.assign((size_t) nl, std::vector<uint8_t>((size_t) nexp, 1));
        for (int il = 0; il < nl; ++il) {
            GLayer& l = L[(size_t) il];
            if (l.dense) continue;
            resident_of(*l.gexp, nexp, resident[(size_t) il]);
            resident_of(*l.uexp, nexp, resident[(size_t) il]);
            resident_of(*l.dexp, nexp, resident[(size_t) il]);
        }
    }

    void load(const std::string& dir, int c, int threads) {
        pk.kv["pack_dir"] = dir;
        pk.load(dir);
        dim = (int) pk.num("hidden_size");
        nl = (int) pk.num("num_hidden_layers");
        hc = (int) pk.num("hc_mult");
        nexp = (int) pk.num("n_routed_experts");
        kexp = (int) pk.num("num_experts_per_tok");
        ff = (int) pk.num("moe_intermediate_size");
        lat = (int) pk.num("expert_latent_size", dim);
        kvr = (int) pk.num("kv_lora_rank");
        rd = (int) pk.num("qk_rope_head_dim");
        qkd = (int) pk.num("qk_head_dim");
        vd = (int) pk.num("v_head_dim");
        qlora = (int) pk.num("q_lora_rank");
        win = (int) pk.num("sliding_window");
        vocab = (int) pk.num("vocab_size");
        dense_ff = (int) pk.num("intermediate_size");
        eps = (float) pk.num("rms_norm_eps");
        hc_eps = (float) pk.num("hc_eps");
        hc_mag = (float) pk.num("hc_magnitude", 2.0);
        scale = (float) pk.num("routed_scaling_factor", 1.0);
        lim = (float) pk.num("swiglu_limit", 0.0);
        theta = pk.num("rope_theta");
        theta_swa = pk.num("rope_theta_swa");
        ctx = c;
        if (hc > 8 || kexp > 64) die("geometry out of this engine's range");
        const auto heads = pk.ints("head_counts"), swa = pk.ints("swa_pattern");
        for (auto x : pk.ints("engram_layers")) eg_layers.push_back((int) x);
        const int dense_n = (int) pk.num("first_k_dense_replace", 1);
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev_route, cudaEventDisableTiming));
        embd = mat(pk.need("token_embd.weight"));
        out = upload(pk.need("output.weight"));
        out_norm = upvec(vec(pk.need("output_norm.weight")));
        hch_fn = upload(pk.need("output_hc_fn.weight"));
        hch_base = upvec(vec(pk.need("output_hc_base.weight")));
        hch_scale = upvec(vec(pk.need("output_hc_scale.weight")));
        L.resize((size_t) nl);
        const int KD = kvr + rd;
        for (int il = 0; il < nl; ++il) {
            GLayer& l = L[(size_t) il];
            auto T = [&](const char* nm) -> const Tensor& { return pk.need("blk." + std::to_string(il) + "." + nm); };
            l.H = (int) heads[(size_t) il];
            maxH = std::max(maxH, l.H);
            l.swa = swa[(size_t) il] != 0;
            l.dense = il < dense_n;
            l.q_a = upload(T("attn_q_a.weight"));
            l.q_b = upload(T("attn_q_b.weight"));
            l.kv_a = upload(T("attn_kv_a_mqa.weight"));
            l.k_b = upload(T("attn_k_b.weight"));   // [H][512][192]: rows 512 a head
            l.v_b = upload(T("attn_v_b.weight"));   // [H][256][512]
            l.gate = upload(T("attn_gate.weight"));
            l.wo = upload(T("attn_output.weight"));
            l.attn_norm = upvec(vec(T("attn_norm.weight")));
            l.q_a_norm = upvec(vec(T("attn_q_a_norm.weight")));
            l.kv_a_norm = upvec(vec(T("attn_kv_a_norm.weight")));
            l.sinks = upvec(vec(T("attn_sinks.weight")));
            l.post_attn = upvec(vec(T("post_attention_norm.weight")));
            l.ffn_norm = upvec(vec(T("ffn_norm.weight")));
            l.post_ffn = upvec(vec(T("post_ffw_norm.weight")));
            l.hca_fn = upload(T("hc_attn_fn.weight"));
            l.hcf_fn = upload(T("hc_ffn_fn.weight"));
            l.hca_base = upvec(vec(T("hc_attn_base.weight")));
            l.hca_scale = upvec(vec(T("hc_attn_scale.weight")));
            l.hcf_base = upvec(vec(T("hc_ffn_base.weight")));
            l.hcf_scale = upvec(vec(T("hc_ffn_scale.weight")));
            if (l.k_b.rows != kvr || l.k_b.cols != qkd - rd || l.v_b.rows != vd || l.v_b.cols != kvr) die("k_b / v_b shape");
            if (l.dense) {
                l.ffn_gate = upload(T("ffn_gate.weight"));
                l.ffn_up = upload(T("ffn_up.weight"));
                l.ffn_down = upload(T("ffn_down.weight"));
            } else {
                l.router = upload(T("ffn_gate_inp.weight"));
                const Tensor* b = pk.get("blk." + std::to_string(il) + ".exp_probs_b.bias");
                l.router_b = b ? vec(*b) : std::vector<float>((size_t) nexp, 0.0f);
                l.routed_down = upload(T("ffn_routed_down.weight"));
                l.routed_up = upload(T("ffn_routed_up.weight"));
                l.sh_gate = upload(T("ffn_gate_shexp.weight"));
                l.sh_up = upload(T("ffn_up_shexp.weight"));
                l.sh_down = upload(T("ffn_down_shexp.weight"));
                l.gexp = &T("ffn_gate_exps.weight");
                l.uexp = &T("ffn_up_exps.weight");
                l.dexp = &T("ffn_down_exps.weight");
            }
            for (size_t e2 = 0; e2 < eg_layers.size(); ++e2)
                if (eg_layers[e2] == il) l.eg = (int) e2;
            if (l.eg >= 0) {
                l.eg_kv = upload(T("engram_kv.weight"));
                l.eg_kv_b = upvec(vec(T("engram_kv_b.weight")));
                l.eg_gate = upvec(vec(T("engram_gate.weight")));
                l.eg_gamma = upvec(vec(T("engram_pre_gamma.weight")));
                l.eg_hc = upvec(vec(T("engram_hc_scale.weight")));
                l.eg_lookup = vec(T("engram_lookup_norm.weight"));
            }
            l.cache = (__half*) dalloc((size_t) ctx * KD * sizeof(__half));
        }
        if (!eg_layers.empty()) {
            eg_ngram = (int) pk.num("engram_ngram");
            eg_hpn = (int) pk.num("engram_heads_per_ngram");
            eg_hd = (int) pk.num("engram_head_dim");
            eg_cols = (eg_ngram - 1) * eg_hpn;
            eg_mult = pk.ints("engram_multipliers");
            eg_off = pk.ints("engram_offsets");
            eg_prime = pk.ints("engram_primes");
            const Tensor& tb = pk.need("per_layer_token_embd.weight");
            eg_f8 = tb.dtype == "F8E4M3";
            if (!eg_f8) eg_type = ggml_type_of(tb.dtype);
            eg_rb = eg_f8 ? (size_t) eg_hd : ggml_row_size((ggml_type) eg_type, eg_hd);
            eg_base = tb.off;
            // the table's own shard, read with pread (not the mmap): the SSD path
            std::ifstream tf(dir + "/tensors.txt");
            std::string shard;
            for (std::string ln; std::getline(tf, ln);) {
                std::istringstream s(ln);
                std::string w;
                int i;
                s >> w >> i;
                if (w == "file" && i == tb.file) s >> shard;
            }
            const std::string path = pk.str("model_dir") + "/" + shard;
            eg_fd = ::open(path.c_str(), O_RDONLY);
            if (eg_fd < 0) die("cannot open the Engram shard " + path);
            std::ifstream f(dir + "/engram_map.bin", std::ios::binary);
            eg_map.resize((size_t) vocab);
            if (!f.read((char*) eg_map.data(), (std::streamsize) eg_map.size() * 4)) die("engram_map.bin");
            eg_pad = eg_map[(size_t) pk.num("engram_pad_token_id")];
        }
        // scratch for kMaxT tokens
        const size_t T = kMaxT;
        auto F = [&](size_t n) { return (float*) dalloc(n * 4); };
        h = F(T * hc * dim);
        flat = F(T * hc * dim);
        mix = F(T * 2 * hc);
        post = F(T * hc);
        cur = F(T * dim);
        y = F(T * dim);
        qr = F(T * qlora);
        q = F(T * maxH * qkd);
        qa = F(T * maxH * KD);
        kv = F(T * KD);
        att = F(T * maxH * kvr);
        o = F(T * maxH * vd);
        g = F(T * std::max(maxH * vd, dense_ff));
        u = F(T * std::max(ff, dense_ff));
        xin = F(T * lat);
        acc = F(T * lat);
        sh = F(T * dim);
        logits = F((size_t) vocab);
        e = F(T * dim);
        eg_r = F(T * eg_cols * std::max(eg_hd, 1) * std::max<size_t>(eg_layers.size(), 1));
        eg_kv = F(T * (hc + 1) * dim);
        eg_valid = F(T);
        rlog = F(T * nexp);
        CK(cudaMallocHost(&h_rlog, T * nexp * 4));
        CK(cudaMallocHost(&h_xin, T * lat * 4));
        CK(cudaMallocHost(&h_acc, T * lat * 4));
        CK(cudaMallocHost(&h_e, T * dim * 4));
        CK(cudaMallocHost(&h_eg, T * eg_cols * std::max(eg_hd, 1) * std::max<size_t>(eg_layers.size(), 1) * 4));
        CK(cudaMallocHost(&h_logits, (size_t) vocab * 4));
        CK(cudaMallocHost(&h_valid, T * 4));
        CK(cudaFuncSetAttribute(attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        if ((size_t) (KD + ctx) * 4 > 96 * 1024) die("--ctx too large for the attention kernel's shared memory (at most ~24k)");
        P = new Pool(threads);
        if (const char* cb = std::getenv("HY4_CACHE_BONUS")) cache_bonus = std::max(0.0f, (float) std::atof(cb));
    }

    void dumps(const char* nm, int il, const float* d, size_t per, int nt) {
        if (!dump) return;
        CK(cudaStreamSynchronize(st));
        std::vector<float> hv(per * (size_t) nt);
        CK(cudaMemcpy(hv.data(), d, hv.size() * 4, cudaMemcpyDeviceToHost));
        const char* dd = std::getenv("HY4_DUMP_DIR");
        for (int t = 0; t < nt; ++t) {
            double s = 0;
            for (size_t i = 0; i < per; ++i) s += hv[(size_t) t * per + i];
            std::printf("SUM %s-%d %.6f\n", nm, il, s);
            if (dd) {   // the whole tensor, a file a token: <dir>/<name>-<il>.<pos> (strata-hy4-ref's layout)
                const std::string f = std::string(dd) + "/" + nm + "-" + std::to_string(il) + "." +
                                      std::to_string(toks.size() - (size_t) nt + (size_t) t);
                if (FILE* fp = std::fopen(f.c_str(), "wb")) { std::fwrite(hv.data() + (size_t) t * per, 4, per, fp); std::fclose(fp); }
            }
        }
    }

    // ---- the Engram rows of every module for the window's tokens (positions p0 ..), normed per head, on the host
    void engram_rows(int64_t p0, int nt) {
        const int cols = eg_cols, hd = eg_hd, ne = (int) eg_layers.size();
        auto cid = [&](int64_t t) -> uint64_t {
            return (uint64_t) (t < 0 || t >= (int64_t) eg_map.size() ? eg_pad : eg_map[(size_t) t]);
        };
        struct Job { int t, e, c; uint64_t id; };
        std::vector<Job> jobs;
        for (int t = 0; t < nt; ++t) {
            const int64_t p = p0 + t;
            h_valid[t] = 1.0f;
            for (int e2 = 0; e2 < ne; ++e2) {
                const uint64_t* mult = eg_mult.data() + (size_t) e2 * eg_ngram;
                const uint64_t* prime = eg_prime.data() + (size_t) e2 * cols;
                const uint64_t* offs = eg_off.data() + (size_t) e2 * cols;
                std::vector<uint64_t> tk((size_t) eg_ngram);
                tk[0] = cid(toks[(size_t) p]);
                for (int s = 1; s < eg_ngram; ++s) tk[(size_t) s] = p - s < 0 ? (uint64_t) eg_pad : cid(toks[(size_t) (p - s)]);
                uint64_t roll = tk[0] * mult[0];
                for (int o2 = 1; o2 < eg_ngram; ++o2) {
                    roll ^= tk[(size_t) o2] * mult[o2];
                    for (int hh = 0; hh < eg_hpn; ++hh) {
                        const int c = (o2 - 1) * eg_hpn + hh;
                        jobs.push_back({t, e2, c, roll % prime[c] + offs[c]});
                    }
                }
            }
        }
        P->parallel_for((int64_t) jobs.size(), [&](int64_t a, int64_t b) {
            std::vector<uint8_t> raw(eg_rb);
            for (int64_t j = a; j < b; ++j) {
                const Job& J = jobs[(size_t) j];
                const off_t at = (off_t) (eg_base + J.id * (uint64_t) eg_rb);
                if (pread(eg_fd, raw.data(), eg_rb, at) != (ssize_t) eg_rb) die("Engram row read failed");
                float* d = h_eg + (((size_t) J.e * kMaxT + J.t) * cols + J.c) * hd;
                if (eg_f8)
                    for (int i = 0; i < hd; ++i) d[i] = e4m3(raw[(size_t) i]);
                else
                    ggml_get_type_traits((ggml_type) eg_type)->to_float(raw.data(), d, hd);
                rms_norm(d, hd, 1.1920929e-07f, L[(size_t) eg_layers[(size_t) J.e]].eg_lookup.data() + (size_t) J.c * hd);
            }
        });
        CK(cudaMemcpyAsync(eg_r, h_eg, (size_t) ne * kMaxT * cols * hd * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(eg_valid, h_valid, (size_t) nt * 4, cudaMemcpyHostToDevice, st));
    }

    // ---- the routed experts of the window on the CPU lane: picks from the router logits, latent inputs from xin
    void experts(GLayer& l, int nt) {
        const auto t0 = std::chrono::steady_clock::now();
        struct Pick { int t, e; float w; };
        std::vector<Pick> picks;
        for (int t = 0; t < nt; ++t) {
            const float* lg = h_rlog + (size_t) t * nexp;
            std::vector<float> pr((size_t) nexp), sel((size_t) nexp);
            const int il_ = (int) (&l - L.data());
            for (int e2 = 0; e2 < nexp; ++e2) {
                pr[(size_t) e2] = 1.0f / (1.0f + std::exp(-lg[e2]));
                sel[(size_t) e2] = pr[(size_t) e2] + l.router_b[(size_t) e2];
            }
            std::vector<int> plain;
            if (cache_bonus > 0.0f && !resident.empty()) {   // (the picks without the bonus, to count the changes)
                std::vector<int> ix((size_t) nexp);
                for (int e2 = 0; e2 < nexp; ++e2) ix[(size_t) e2] = e2;
                std::partial_sort(ix.begin(), ix.begin() + kexp, ix.end(), [&](int a, int b) { return sel[(size_t) a] > sel[(size_t) b]; });
                plain.assign(ix.begin(), ix.begin() + kexp);
                for (int e2 = 0; e2 < nexp; ++e2)
                    if (resident[(size_t) il_][(size_t) e2]) sel[(size_t) e2] += cache_bonus;
            }
            std::vector<int> idx((size_t) nexp);
            for (int e2 = 0; e2 < nexp; ++e2) idx[(size_t) e2] = e2;
            std::partial_sort(idx.begin(), idx.begin() + kexp, idx.end(),
                              [&](int a, int b) { return sel[(size_t) a] > sel[(size_t) b]; });
            float ws = 0;
            for (int k = 0; k < kexp; ++k) ws += pr[(size_t) idx[(size_t) k]];
            ws = std::max(ws, 6.103515625e-5f);
            for (int k = 0; k < kexp; ++k) picks.push_back({t, idx[(size_t) k], pr[(size_t) idx[(size_t) k]] / ws * scale});
            if (!resident.empty())
                for (int k = 0; k < kexp; ++k) {
                    ++picks_total;
                    picks_resident += resident[(size_t) il_][(size_t) idx[(size_t) k]];
                    if (!plain.empty() && std::find(plain.begin(), plain.end(), idx[(size_t) k]) == plain.end()) ++bonus_flips;
                }
            if (dump) {
                std::printf("TOPK %d", (int) (&l - L.data()));
                for (int k = 0; k < kexp; ++k) std::printf(" %d:%.4f", picks[picks.size() - (size_t) kexp + (size_t) k].e, picks[picks.size() - (size_t) kexp + (size_t) k].w);
                std::printf("\n");
            }
        }
        const Mat g0 = mat(*l.gexp, 0), d0 = mat(*l.dexp, 0);
        const auto* tg = ggml_get_type_traits_cpu((ggml_type) g0.type);
        const auto* td = ggml_get_type_traits_cpu((ggml_type) d0.type);
        // the activations in the experts' vec_dot types, a token's once
        const size_t xq_b = ggml_row_size(tg->vec_dot_type, lat);
        std::vector<uint8_t> xq((size_t) nt * xq_b);
        for (int t = 0; t < nt; ++t)
            ggml_get_type_traits_cpu(tg->vec_dot_type)->from_float(h_xin + (size_t) t * lat, xq.data() + (size_t) t * xq_b, lat);
        const size_t np = picks.size();
        // the window's picks grouped by expert: each expert's rows read once for all its tokens
        std::vector<size_t> ord(np);
        for (size_t i = 0; i < np; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](size_t a2, size_t b2) { return picks[a2].e < picks[b2].e; });
        std::vector<size_t> gs;   // group starts in ord
        for (size_t i = 0; i < np; ++i)
            if (i == 0 || picks[ord[i]].e != picks[ord[i - 1]].e) gs.push_back(i);
        gs.push_back(np);
        const size_t ng = gs.size() - 1;
        std::vector<float> gu(np * 2 * (size_t) ff);
        P->parallel_for((int64_t) (ng * 2 * (size_t) ff), [&](int64_t a2, int64_t b2) {
            for (int64_t i = a2; i < b2; ++i) {
                const size_t gi = (size_t) i / (2 * (size_t) ff), r = (size_t) i % (2 * (size_t) ff);
                const Mat m = mat(r < (size_t) ff ? *l.gexp : *l.uexp, picks[ord[gs[gi]]].e);
                const uint8_t* wr = m.w + (r % (size_t) ff) * m.rb;
                for (size_t k = gs[gi]; k < gs[gi + 1]; ++k) {
                    const size_t pi = ord[k];
                    tg->vec_dot(lat, &gu[pi * 2 * (size_t) ff + r], 0, wr, 0, xq.data() + (size_t) picks[pi].t * xq_b, 0, 1);
                }
            }
        });
        const size_t hq_b = ggml_row_size(td->vec_dot_type, ff);
        std::vector<uint8_t> hq(np * hq_b);
        P->parallel_for((int64_t) np, [&](int64_t a2, int64_t b2) {
            std::vector<float> act((size_t) ff);
            for (int64_t pi = a2; pi < b2; ++pi) {
                const float* gp = &gu[(size_t) pi * 2 * (size_t) ff];
                for (int i = 0; i < ff; ++i) {
                    float gv = gp[i], uv = gp[(size_t) ff + i];
                    if (lim > 1e-6f) {
                        gv = std::min(gv, lim);
                        uv = std::clamp(uv, -lim, lim);
                    }
                    act[(size_t) i] = gv / (1.0f + std::exp(-gv)) * uv;
                }
                ggml_get_type_traits_cpu(td->vec_dot_type)->from_float(act.data(), hq.data() + (size_t) pi * hq_b, ff);
            }
        });
        std::vector<float> dn(np * (size_t) lat);
        P->parallel_for((int64_t) (ng * (size_t) lat), [&](int64_t a2, int64_t b2) {
            for (int64_t i = a2; i < b2; ++i) {
                const size_t gi = (size_t) i / (size_t) lat, r = (size_t) i % (size_t) lat;
                const Mat m = mat(*l.dexp, picks[ord[gs[gi]]].e);
                const uint8_t* wr = m.w + r * m.rb;
                for (size_t k = gs[gi]; k < gs[gi + 1]; ++k) {
                    const size_t pi = ord[k];
                    td->vec_dot(ff, &dn[pi * (size_t) lat + r], 0, wr, 0, hq.data() + pi * hq_b, 0, 1);
                }
            }
        });
        std::fill(h_acc, h_acc + (size_t) nt * lat, 0.0f);
        for (size_t pi = 0; pi < np; ++pi)
            for (int i = 0; i < lat; ++i) h_acc[(size_t) picks[pi].t * lat + i] += picks[pi].w * dn[pi * (size_t) lat + i];
        t_cpu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // ---- nt tokens (positions p0 ..) through the model; logits of the last
    void forward(const int* tk, int nt, bool want_logits) {
        const int64_t p0 = (int64_t) toks.size();
        if (p0 + nt > ctx) die("context full");
        if (std::getenv("HY4_RESIDENCY") != nullptr || cache_bonus > 0.0f)
            if (forwards++ % 16 == 0) refresh_resident();
        for (int t = 0; t < nt; ++t) toks.push_back(tk[t]);
        const int KD = kvr + rd;
        // embeddings (host rows, Q8_0 / BF16 dequantized)
        for (int t = 0; t < nt; ++t)
            ggml_get_type_traits((ggml_type) embd.type)->to_float(embd.w + (size_t) tk[t] * embd.rb, h_e + (size_t) t * dim, dim);
        CK(cudaMemcpyAsync(e, h_e, (size_t) nt * dim * 4, cudaMemcpyHostToDevice, st));
        broadcast_k<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, st>>>(h, e, hc, dim);
        if (!eg_layers.empty()) engram_rows(p0, nt);
        const size_t HD = (size_t) hc * dim;
        for (int il = 0; il < nl; ++il) {
            GLayer& l = L[(size_t) il];
            if (l.eg >= 0) {
                const float* rows = eg_r + (size_t) l.eg * kMaxT * eg_cols * eg_hd;
                gemv(l.eg_kv, rows, (long long) eg_cols * eg_hd, eg_kv, (long long) (hc + 1) * dim, nt, st);
                add_bias_k<<<blocks((size_t) nt * (hc + 1) * dim), 256, 0, st>>>(eg_kv, l.eg_kv_b.d, (size_t) (hc + 1) * dim,
                                                                                (size_t) nt * (hc + 1) * dim);
                engram_k<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, st>>>(h, eg_kv, l.eg_gate.d, l.eg_gamma.d, l.eg_hc.d,
                                                                              eg_valid, hc, dim, 1.1920929e-07f);
                dumps("engram_out", il, h, HD, nt);
            }
            // attention
            rmsnorm_k<<<(unsigned) nt, 256, 0, st>>>(h, flat, (int) HD, (long long) ((int) HD), eps, nullptr);
            gemv(l.hca_fn, flat, (long long) HD, mix, 2 * hc, nt, st);
            hc_pre_k<<<(unsigned) nt, 256, 0, st>>>(h, mix, l.hca_scale.d, l.hca_base.d, hc, dim, hc_eps, hc_mag, 0, cur, post);
            rmsnorm_k<<<(unsigned) nt, 256, 0, st>>>(cur, cur, dim, (long long) (dim), eps, l.attn_norm.d);
            dumps("attn_norm", il, cur, (size_t) dim, nt);
            attention(l, il, p0, nt);
            dumps("attn_out", il, y, (size_t) dim, nt);
            hc_post_k<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, st>>>(h, y, post, hc, dim);
            dumps("hc_attn_out", il, h, HD, nt);
            // FFN
            rmsnorm_k<<<(unsigned) nt, 256, 0, st>>>(h, flat, (int) HD, (long long) ((int) HD), eps, nullptr);
            gemv(l.hcf_fn, flat, (long long) HD, mix, 2 * hc, nt, st);
            hc_pre_k<<<(unsigned) nt, 256, 0, st>>>(h, mix, l.hcf_scale.d, l.hcf_base.d, hc, dim, hc_eps, hc_mag, 0, cur, post);
            rmsnorm_k<<<(unsigned) nt, 256, 0, st>>>(cur, cur, dim, (long long) (dim), eps, l.ffn_norm.d);
            dumps("ffn_norm", il, cur, (size_t) dim, nt);
            ffn(l, il, nt);
            rmsnorm_k<<<(unsigned) nt, 256, 0, st>>>(y, y, dim, (long long) (dim), eps, l.post_ffn.d);
            dumps("ffn_out", il, y, (size_t) dim, nt);
            hc_post_k<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, st>>>(h, y, post, hc, dim);
            dumps("l_out", il, h, HD, nt);
        }
        if (!want_logits) {
            CK(cudaStreamSynchronize(st));
            return;
        }
        // the head on the last token
        const float* hl = h + (size_t) (nt - 1) * HD;
        rmsnorm_k<<<1, 256, 0, st>>>(hl, flat, (int) HD, (long long) ((int) HD), eps, nullptr);
        gemv(hch_fn, flat, (long long) HD, mix, hc, 1, st);
        hc_pre_k<<<1, 256, 0, st>>>(hl, mix, hch_scale.d, hch_base.d, hc, dim, hc_eps, hc_mag, 1, cur, post);
        rmsnorm_k<<<1, 256, 0, st>>>(cur, cur, dim, (long long) (dim), eps, out_norm.d);
        gemv(out, cur, dim, logits, vocab, 1, st);
        CK(cudaMemcpyAsync(h_logits, logits, (size_t) vocab * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (dump) {
            double s = 0;
            for (int i = 0; i < vocab; ++i) s += h_logits[i];
            std::printf("SUM result_output--1 %.6f\n", s);
        }
    }

    void attention(GLayer& l, int il, int64_t p0, int nt) {
        const int H = l.H, nope = qkd - rd, KD = kvr + rd;
        const float base = (float) (l.swa ? theta_swa : theta);
        gemv(l.q_a, cur, dim, qr, qlora, nt, st);
        rmsnorm_k<<<(unsigned) nt, 256, 0, st>>>(qr, qr, qlora, (long long) (qlora), eps, l.q_a_norm.d);
        gemv(l.q_b, qr, qlora, q, (long long) H * qkd, nt, st);
        gemv(l.kv_a, cur, dim, kv, KD, nt, st);
        rmsnorm_k<<<(unsigned) nt, 256, 0, st>>>(kv, kv, kvr, KD, eps, l.kv_a_norm.d);   // (the latent of rows KD apart)
        rope_k<<<dim3(1, (unsigned) nt), 32, 0, st>>>(kv, 1, 0, KD, kvr, rd, (int) p0, base);
        kv_store_k<<<(unsigned) nt, 256, 0, st>>>(kv, l.cache, KD, (int) p0);
        // q: rope the pe part, absorb the nope part through wk_b (heads as batches), the pe after it
        rope_k<<<dim3((unsigned) H, (unsigned) nt), 32, 0, st>>>(q, H, qkd, (long long) H * qkd, nope, rd, (int) p0, base);
        gemv(l.k_b, q, (long long) H * qkd, qa, (long long) H * KD, nt, st, H, qkd, KD);
        qpe_k<<<dim3((unsigned) H, (unsigned) nt), 64, 0, st>>>(q, qa, H, qkd, nope, kvr, rd);
        const int maxk = (int) (l.swa ? std::min<int64_t>(win, p0 + nt) : p0 + nt);
        const size_t smem = (size_t) (KD + maxk) * 4;
        attn_k<<<dim3((unsigned) H, (unsigned) nt), 256, smem, st>>>(qa, l.cache, l.sinks.d, H, KD, kvr, (int) p0,
                                                                     l.swa ? win : 0, 1.0f / std::sqrt((float) qkd), att);
        CK(cudaGetLastError());
        gemv(l.v_b, att, (long long) H * kvr, o, (long long) H * vd, nt, st, H, kvr, vd);
        dumps("attn_kqv", il, o, (size_t) H * vd, nt);
        gemv(l.gate, cur, dim, g, (long long) H * vd, nt, st);
        sigmoid_mul_k<<<blocks((size_t) nt * H * vd), 256, 0, st>>>(o, g, (size_t) nt * H * vd);
        gemv(l.wo, o, (long long) H * vd, y, dim, nt, st);
        rmsnorm_k<<<(unsigned) nt, 256, 0, st>>>(y, y, dim, (long long) (dim), eps, l.post_attn.d);
    }

    void ffn(GLayer& l, int il, int nt) {
        if (l.dense) {
            gemv(l.ffn_gate, cur, dim, g, dense_ff, nt, st);
            gemv(l.ffn_up, cur, dim, u, dense_ff, nt, st);
            swiglu_k<<<blocks((size_t) nt * dense_ff), 256, 0, st>>>(g, u, (size_t) nt * dense_ff, 0.0f);
            gemv(l.ffn_down, g, dense_ff, y, dim, nt, st);
            return;
        }
        // the router and the experts' latent input first, to the host; the shared expert runs while the CPU lane works
        gemv(l.router, cur, dim, rlog, nexp, nt, st);
        gemv(l.routed_down, cur, dim, xin, lat, nt, st);
        CK(cudaMemcpyAsync(h_rlog, rlog, (size_t) nt * nexp * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_xin, xin, (size_t) nt * lat * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaEventRecord(ev_route, st));
        const int sff = l.sh_gate.rows;
        gemv(l.sh_gate, cur, dim, g, sff, nt, st);
        gemv(l.sh_up, cur, dim, u, sff, nt, st);
        swiglu_k<<<blocks((size_t) nt * sff), 256, 0, st>>>(g, u, (size_t) nt * sff, 0.0f);
        gemv(l.sh_down, g, sff, sh, dim, nt, st);
        const auto w0 = std::chrono::steady_clock::now();
        CK(cudaEventSynchronize(ev_route));
        t_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        experts(l, nt);
        CK(cudaMemcpyAsync(acc, h_acc, (size_t) nt * lat * 4, cudaMemcpyHostToDevice, st));
        dumps("ffn_moe_out", il, acc, (size_t) lat, nt);
        dumps("ffn_shexp", il, sh, (size_t) dim, nt);
        gemv(l.routed_up, acc, lat, y, dim, nt, st);
        add_k<<<blocks((size_t) nt * dim), 256, 0, st>>>(y, sh, (size_t) nt * dim);
    }

    int argmax() const { return (int) (std::max_element(h_logits, h_logits + vocab) - h_logits); }
};

}  // namespace hy4

int main(int argc, char** argv) {
    std::string pack, ids;
    int n = 16, threads = 8, ctx = 4096, teacher = -1;
    bool dump = false, bench = false;
    int repeats = 1;   // --repeats R: decode R times from the prompt's end (each rewinds to it)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) hy4::die(a + " needs a value"); return argv[++i]; };
        if (a == "--pack") pack = next();
        else if (a == "--ids") ids = next();
        else if (a == "--n") n = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--ctx") ctx = std::stoi(next());
        else if (a == "--teacher") teacher = std::stoi(next());
        else if (a == "--dump-sums") dump = true;
        else if (a == "--bench") bench = true;
        else if (a == "--repeats") repeats = std::stoi(next());
        else hy4::die("unknown option " + a);
    }
    if (pack.empty() || ids.empty()) hy4::die("usage: strata-hy4 --pack DIR --ids 1,2,3 [--n 16] [--teacher K] [--threads N] [--ctx N] [--dump-sums] [--bench]");
    ggml_cpu_init();
    std::vector<int> prompt;
    {
        std::stringstream s(ids);
        for (std::string w; std::getline(s, w, ',');)
            if (!w.empty()) prompt.push_back(std::stoi(w));
    }
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t_load = now();
    hy4::Engine E;
    E.dump = dump;
    E.load(pack, ctx, threads);
    std::fprintf(stderr, "strata-hy4: loaded in %.1f s, %.2f GB of VRAM\n", ms(t_load, now()) / 1000.0, (double) hy4::g_vram / 1e9);
    if (teacher > 0) {   // one token at a time, the argmax against the next given id
        int agree = 0, total = 0;
        for (size_t i = 0; i < prompt.size(); ++i) {
            E.forward(&prompt[i], 1, true);
            if ((int) i + 1 < teacher || i + 1 >= prompt.size()) continue;
            const int want = prompt[i + 1], best = E.argmax();
            ++total;
            agree += best == want;
            std::printf("TF %zu want %d (%.3f) argmax %d (%.3f)%s\n", i, want, E.h_logits[want], best, E.h_logits[best],
                        best == want ? "" : "  <-- differs");
            std::fflush(stdout);
        }
        std::printf("TF agreement %d / %d\n", agree, total);
        if (E.picks_total)
            std::printf("TF cache bonus %.3f: picks resident %.1f%%, changed by the bonus %.2f%%\n", E.cache_bonus,
                        100.0 * E.picks_resident / E.picks_total, 100.0 * E.bonus_flips / E.picks_total);
        return 0;
    }
    // the prompt in windows of kMaxT (dump: one at a time, the oracle's order of sums)
    const auto t_pp = now();
    const int unit = dump ? 1 : hy4::kMaxT;
    for (size_t i = 0; i < prompt.size(); i += (size_t) unit) {
        const int k = (int) std::min<size_t>((size_t) unit, prompt.size() - i);
        E.forward(&prompt[i], k, i + (size_t) k == prompt.size());
    }
    const double pp_ms = ms(t_pp, now());
    std::fprintf(stderr, "strata-hy4: prompt %zu tokens in %.1f s: %.2f tok/s\n", prompt.size(), pp_ms / 1000.0,
                 prompt.size() / (pp_ms / 1000.0));
    const size_t depth = E.toks.size();
    std::vector<float> first(E.h_logits, E.h_logits + E.vocab);
    for (int rep = 0; rep < repeats; ++rep) {
        E.toks.resize(depth);   // (the cache rows past it are overwritten as the decode goes)
        std::copy(first.begin(), first.end(), E.h_logits);
        E.t_cpu = E.t_wait = 0;
        std::printf("OUT");
        const auto t_tg = now();
        int made = 0;
        for (int k = 0; k < n; ++k) {
            const int best = E.argmax();
            std::printf(" %d", best);
            std::fflush(stdout);
            ++made;
            if (best == (int) E.pk.num("eos_token_id", -1)) break;
            if (k + 1 < n) E.forward(&best, 1, true);
        }
        std::printf("\n");
        const double tg_ms = ms(t_tg, now());
        if (E.picks_total)
            std::fprintf(stderr, "strata-hy4: cache bonus %.3f: picks resident %.1f%%, changed by the bonus %.2f%%\n", E.cache_bonus,
                         100.0 * E.picks_resident / E.picks_total, 100.0 * E.bonus_flips / E.picks_total);
        E.picks_total = E.picks_resident = E.bonus_flips = 0;
        std::fprintf(stderr, "strata-hy4: depth %zu decode %d tokens %.2f tok/s (CPU lane %.1f ms/token, router wait %.1f ms/token)\n",
                     depth, made - 1, (made - 1) / std::max(1e-9, tg_ms / 1000.0), E.t_cpu / std::max(1, made - 1),
                     E.t_wait / std::max(1, made - 1));
    }
    (void) bench;
    return 0;
}
