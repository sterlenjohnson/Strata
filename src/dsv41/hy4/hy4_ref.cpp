// src/dsv41/hy4/hy4_ref.cpp - Tencent Hy4-flash (hy_v4_flash) on the CPU: the reference forward of the dsv41 engine's
// Hy4 port (tools/dsv41/pack_hy4.py's pack, the GGUF shards read in place through mmap).  A separate executable
// (strata-hy4-ref, CMake STRATA_BUILD_HY4): nothing of the DeepSeek engine is touched, so DeepSeek runs as before.
//
// The graph follows llama.cpp's src/models/hy-v4-flash.cpp (ggml-org PR #32517) step for step:
//   Engram (4 modules: hashed n-gram rows, per-head RMSNorm, fused kv projection + bias, gated per-stream delta)
//   -> hyper-connections (4 streams, sigmoid pre / post, no cross-stream comb) -> RMSNorm
//   -> gated MLA (q / kv LoRA, per-head wk_b absorb, 576-wide keys = latent 512 | rope 64, values = the latent, sinks,
//      per-head wv_b, sigmoid output gate, wo, post-norm); sliding-window layers attend their last 512 positions,
//      the sparse layers all of theirs (exact up to the indexer's 2048 keys: the compressed indexer is not run)
//   -> hyper-connections -> RMSNorm -> dense FFN (layer 0) or latent MoE (router on the full width, 16 of 512 sigmoid
//      experts with bias at 1536 wide, clamped SwiGLU, routed_up back, + the shared expert) -> post-norm
//   -> after the last layer: the hc head, output_norm, lm head.
// Matrix products use ggml-cpu's dot products (each weight type's own vec_dot, the activation converted to its
// vec_dot_type), the same arithmetic as llama.cpp's CPU backend.  F32 everywhere else.
//
//   strata-hy4-ref --pack DIR --ids 1,2,3 [--n 50] [--threads N] [--dump-sums] [--ctx 2048]
// prints the greedy continuation's ids; --dump-sums prints each layer's tensor sums (llama-eval-callback's names).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ggml-cpu.h"
#include "ggml.h"

namespace hy4 {

[[noreturn]] static void die(const std::string& m) {
    std::fprintf(stderr, "strata-hy4-ref: %s\n", m.c_str());
    std::exit(1);
}

// ------------------------------------------------------------------ a small thread pool (parallel_for over rows)
class Pool {
public:
    explicit Pool(int n) {
        for (int i = 1; i < n; ++i) th_.emplace_back([this, i] { run(i); });
        n_ = n;
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> l(m_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return n_; }
    // fn(begin, end) over [0, n) in n_ slices
    void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)>& fn) {
        if (n_ == 1 || n < 2) {
            fn(0, n);
            return;
        }
        {
            std::lock_guard<std::mutex> l(m_);
            fn_ = &fn;
            total_ = n;
            left_ = n_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        slice(0);
        std::unique_lock<std::mutex> l(m_);
        done_.wait(l, [this] { return left_ == 0; });
    }

private:
    void slice(int i) {
        const int64_t a = total_ * i / n_, b = total_ * (i + 1) / n_;
        if (a < b) (*fn_)(a, b);
    }
    void run(int i) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
            }
            slice(i);
            {
                std::lock_guard<std::mutex> l(m_);
                if (--left_ == 0) done_.notify_one();
            }
        }
    }
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    const std::function<void(int64_t, int64_t)>* fn_ = nullptr;
    int64_t total_ = 0;
    int left_ = 0, n_ = 1;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

// ------------------------------------------------------------------ the pack
struct Tensor {
    std::string dtype;
    int file = 0;
    uint64_t off = 0, bytes = 0;
    std::vector<int64_t> dims;   // outermost first
    const uint8_t* data = nullptr;
};

static int ggml_type_of(const std::string& d) {
    if (d == "F32") return GGML_TYPE_F32;
    if (d == "F16") return GGML_TYPE_F16;
    if (d == "BF16") return GGML_TYPE_BF16;
    if (d == "Q8_0") return GGML_TYPE_Q8_0;
    if (d == "Q4_K") return GGML_TYPE_Q4_K;
    if (d == "Q5_K") return GGML_TYPE_Q5_K;
    if (d == "Q6_K") return GGML_TYPE_Q6_K;
    if (d == "Q3_K") return GGML_TYPE_Q3_K;
    if (d == "Q2_K") return GGML_TYPE_Q2_K;
    if (d == "IQ2_XXS") return GGML_TYPE_IQ2_XXS;
    if (d == "IQ2_XS") return GGML_TYPE_IQ2_XS;
    if (d == "IQ2_S") return GGML_TYPE_IQ2_S;
    if (d == "IQ3_XXS") return GGML_TYPE_IQ3_XXS;
    if (d == "IQ3_S") return GGML_TYPE_IQ3_S;
    if (d == "IQ4_XS") return GGML_TYPE_IQ4_XS;
    if (d == "IQ4_NL") return GGML_TYPE_IQ4_NL;
    if (d == "IQ1_S") return GGML_TYPE_IQ1_S;
    if (d == "IQ1_M") return GGML_TYPE_IQ1_M;
    return -1;
}

struct Pack {
    std::map<std::string, std::string> kv;
    std::map<std::string, Tensor> t;
    std::vector<std::pair<const uint8_t*, size_t>> maps;

    void load(const std::string& dir) {
        std::ifstream c(dir + "/ds4.txt");
        if (!c) die("no " + dir + "/ds4.txt");
        for (std::string ln; std::getline(c, ln);) {
            const size_t sp = ln.find(' ');
            if (sp != std::string::npos) kv[ln.substr(0, sp)] = ln.substr(sp + 1);
        }
        if (str("arch") != "hy_v4_flash") die("the pack's arch is '" + str("arch") + "', not hy_v4_flash");
        std::ifstream f(dir + "/tensors.txt");
        if (!f) die("no tensors.txt");
        std::vector<std::string> files;
        for (std::string ln; std::getline(f, ln);) {
            std::istringstream s(ln);
            std::string w;
            s >> w;
            if (w == "file") {
                int i;
                std::string nm;
                s >> i >> nm;
                files.resize(std::max<size_t>(files.size(), (size_t) i + 1));
                files[(size_t) i] = nm;
            } else if (w == "t") {
                Tensor x;
                std::string nm;
                s >> nm >> x.dtype >> x.file >> x.off >> x.bytes;
                for (int64_t d; s >> d;) x.dims.push_back(d);
                t[nm] = x;
            }
        }
        const std::string md = str("model_dir");
        for (const auto& nm : files) {
            const std::string p = md + "/" + nm;
            const int fd = ::open(p.c_str(), O_RDONLY);
            if (fd < 0) die("cannot open " + p);
            struct stat st {};
            fstat(fd, &st);
            void* m = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
            ::close(fd);
            if (m == MAP_FAILED) die("mmap " + p);
            madvise(m, (size_t) st.st_size, MADV_RANDOM);
            maps.emplace_back((const uint8_t*) m, (size_t) st.st_size);
        }
        for (auto& [nm, x] : t) {
            if (x.file < 0 || (size_t) x.file >= maps.size() || x.off + x.bytes > maps[(size_t) x.file].second)
                die("tensor " + nm + " lies outside its file (a shard still downloading?)");
            x.data = maps[(size_t) x.file].first + x.off;
        }
    }
    std::string str(const std::string& k, const std::string& d = "") const {
        auto it = kv.find(k);
        return it == kv.end() ? d : it->second;
    }
    double num(const std::string& k, double d = 0) const {
        auto it = kv.find(k);
        return it == kv.end() ? d : std::stod(it->second);
    }
    std::vector<uint64_t> ints(const std::string& k) const {
        std::vector<uint64_t> v;
        std::stringstream s(str(k));
        for (std::string w; std::getline(s, w, ',');)
            if (!w.empty()) v.push_back(std::stoull(w));
        return v;
    }
    const Tensor* get(const std::string& nm) const {
        auto it = t.find(nm);
        return it == t.end() ? nullptr : &it->second;
    }
    const Tensor& need(const std::string& nm) const {
        const Tensor* x = get(nm);
        if (!x) die("tensor " + nm + " missing from the pack");
        return *x;
    }
};

// a weight matrix [rows][cols] (one expert's slice for a 3-D tensor)
struct Mat {
    const uint8_t* w = nullptr;
    int type = -1;
    int64_t rows = 0, cols = 0;
    size_t rb = 0;   // bytes a row
};

static Mat mat(const Tensor& x, int64_t e = -1) {
    Mat m;
    m.type = ggml_type_of(x.dtype);
    if (m.type < 0) die("weight type " + x.dtype + " not handled");
    const size_t nd = x.dims.size();
    m.cols = x.dims[nd - 1];
    m.rows = x.dims[nd - 2];
    m.rb = ggml_row_size((ggml_type) m.type, m.cols);
    m.w = x.data;
    if (e >= 0) m.w += (size_t) e * (size_t) m.rows * m.rb;
    return m;
}

static std::vector<float> vec(const Tensor& x) {   // a small F32 / BF16 tensor as floats
    size_t n = 1;
    for (auto d : x.dims) n *= (size_t) d;
    std::vector<float> v(n);
    const int ty = ggml_type_of(x.dtype);
    if (ty == GGML_TYPE_F32) std::memcpy(v.data(), x.data, n * 4);
    else {
        const auto* tr = ggml_get_type_traits((ggml_type) ty);
        if (!tr->to_float) die("no to_float for " + x.dtype);
        tr->to_float(x.data, v.data(), (int64_t) n);
    }
    return v;
}

// y[r] = W[r] . x for r in [0, rows): x converted once to the weight's vec_dot_type
static void matvec(Pool& P, const Mat& m, const float* x, float* y) {
    const auto* tc = ggml_get_type_traits_cpu((ggml_type) m.type);
    const ggml_type vt = tc->vec_dot_type;
    std::vector<uint8_t> xq(ggml_row_size(vt, m.cols));
    if (vt == GGML_TYPE_F32) std::memcpy(xq.data(), x, (size_t) m.cols * 4);
    else {
        const auto* tv = ggml_get_type_traits_cpu(vt);
        tv->from_float(x, xq.data(), m.cols);
    }
    P.parallel_for(m.rows, [&](int64_t a, int64_t b) {
        for (int64_t r = a; r < b; ++r) tc->vec_dot((int) m.cols, y + r, 0, m.w + (size_t) r * m.rb, 0, xq.data(), 0, 1);
    });
}

// the same product on the calling thread (inside a parallel region: one head's small matrices)
static void matvec1(const Mat& m, const float* x, float* y) {
    const auto* tc = ggml_get_type_traits_cpu((ggml_type) m.type);
    const ggml_type vt = tc->vec_dot_type;
    thread_local std::vector<uint8_t> xq;
    xq.resize(ggml_row_size(vt, m.cols));
    if (vt == GGML_TYPE_F32) std::memcpy(xq.data(), x, (size_t) m.cols * 4);
    else ggml_get_type_traits_cpu(vt)->from_float(x, xq.data(), m.cols);
    for (int64_t r = 0; r < m.rows; ++r) tc->vec_dot((int) m.cols, y + r, 0, m.w + (size_t) r * m.rb, 0, xq.data(), 0, 1);
}

static void rms_norm(float* x, int n, float eps, const float* w = nullptr) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += (double) x[i] * x[i];
    const float r = 1.0f / std::sqrt((float) (s / n) + eps);
    for (int i = 0; i < n; ++i) x[i] = x[i] * r * (w ? w[i] : 1.0f);
}
static float sigmoidf(float v) { return 1.0f / (1.0f + std::exp(-v)); }
static float siluf(float v) { return v / (1.0f + std::exp(-v)); }

static float e4m3(uint8_t x) {   // OCP FP8 E4M3 (ggml's GGML_TYPE_F8_E4M3)
    const uint8_t ax = x & 0x7F;
    if (ax == 0x7F) return NAN;
    const uint32_t ex = (ax >> 3) & 0xF, man = ax & 0x7;
    float v = ex == 0 ? (float) man * (1.0f / 512.0f) : std::ldexp(1.0f + (float) man / 8.0f, (int) ex - 7);
    return (x & 0x80) ? -v : v;
}

// rope NORM: consecutive pairs, theta_i = pos * base^(-2i/n)
static void rope(float* x, int n, int64_t pos, double base) {
    for (int i = 0; i < n; i += 2) {
        const float th = (float) pos * std::pow((float) base, -(float) i / (float) n);
        const float c = std::cos(th), s = std::sin(th), a = x[i], b = x[i + 1];
        x[i] = a * c - b * s;
        x[i + 1] = a * s + b * c;
    }
}

static double sum(const float* x, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += x[i];
    return s;
}

// ------------------------------------------------------------------ the model
struct Layer {
    int H = 0;
    bool swa = false, dense = false;
    int eg = -1;   // Engram module
    Mat q_a, q_b, kv_a, gate, wo;
    std::vector<float> attn_norm, q_a_norm, kv_a_norm, sinks, post_attn, ffn_norm, post_ffn;
    std::vector<float> hca_fn, hca_base, hca_scale, hcf_fn, hcf_base, hcf_scale;
    const Tensor *k_b = nullptr, *v_b = nullptr;
    std::vector<Mat> wkb, wvb;   // per head: [512][192], [256][512]
    Mat ffn_gate, ffn_up, ffn_down;                          // dense
    std::vector<float> router, router_b;                     // [512][3072] F32, [512]
    Mat routed_down, routed_up, sh_gate, sh_up, sh_down;     // latent MoE
    const Tensor *gexp = nullptr, *uexp = nullptr, *dexp = nullptr;
    // Engram
    Mat eg_kv;
    std::vector<float> eg_kv_b, eg_gate, eg_lookup, eg_gamma, eg_hc;
    std::vector<float> kv;   // the cache: [pos][576] (latent normed | k_pe roped)
};

struct Model {
    Pack pk;
    int dim = 0, nl = 0, hc = 0, nexp = 0, kexp = 0, ff = 0, lat = 0, kvr = 0, rd = 0, qkd = 0, vd = 0, qlora = 0,
        win = 0, vocab = 0, dense_ff = 0, ctx = 2048;
    float eps = 1e-5f, hc_eps = 1e-6f, hc_mag = 2.0f, scale = 1.0f, lim = 0.0f;
    double theta = 1e7, theta_swa = 1e4;
    std::vector<Layer> L;
    Mat embd, out;
    std::vector<float> out_norm, hch_fn, hch_base, hch_scale;
    // Engram
    int eg_ngram = 0, eg_hpn = 0, eg_hd = 0, eg_cols = 0;
    std::vector<uint64_t> eg_mult, eg_off, eg_prime;
    std::vector<int32_t> eg_map;
    int64_t eg_pad = 0;
    const Tensor* eg_table = nullptr;
    std::vector<int32_t> toks;   // consumed
    bool dump = false;
    bool dump_vals = std::getenv("HY4_DUMP_VALS") != nullptr;
    // the K cache and the attention's Q in F16 (llama.cpp's default cache type; its CPU flash attention converts Q
    // to the cache's type); HY4_KV_F32=1 keeps both in F32
    bool kv_f16 = !(std::getenv("HY4_KV_F32") != nullptr && std::atoi(std::getenv("HY4_KV_F32")) != 0);

    void load(const std::string& dir) {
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
        if ((int) pk.num("expert_gating_func", 2) != 2) die("only the sigmoid router is implemented");
        if (kexp > 64) die("more than 64 experts a token");
        const auto heads = pk.ints("head_counts"), swa = pk.ints("swa_pattern");
        const auto egl = pk.ints("engram_layers");
        const int dense_n = (int) pk.num("first_k_dense_replace", 1);
        embd = mat(pk.need("token_embd.weight"));
        out = mat(pk.need("output.weight"));
        out_norm = vec(pk.need("output_norm.weight"));
        hch_fn = vec(pk.need("output_hc_fn.weight"));
        hch_base = vec(pk.need("output_hc_base.weight"));
        hch_scale = vec(pk.need("output_hc_scale.weight"));
        L.resize((size_t) nl);
        for (int il = 0; il < nl; ++il) {
            Layer& l = L[(size_t) il];
            auto T = [&](const char* nm) -> const Tensor& { return pk.need("blk." + std::to_string(il) + "." + nm); };
            l.H = (int) heads[(size_t) il];
            l.swa = swa[(size_t) il] != 0;
            l.dense = il < dense_n;
            l.q_a = mat(T("attn_q_a.weight"));
            l.q_b = mat(T("attn_q_b.weight"));
            l.kv_a = mat(T("attn_kv_a_mqa.weight"));
            l.gate = mat(T("attn_gate.weight"));
            l.wo = mat(T("attn_output.weight"));
            l.attn_norm = vec(T("attn_norm.weight"));
            l.q_a_norm = vec(T("attn_q_a_norm.weight"));
            l.kv_a_norm = vec(T("attn_kv_a_norm.weight"));
            l.sinks = vec(T("attn_sinks.weight"));
            l.post_attn = vec(T("post_attention_norm.weight"));
            l.ffn_norm = vec(T("ffn_norm.weight"));
            l.post_ffn = vec(T("post_ffw_norm.weight"));
            l.hca_fn = vec(T("hc_attn_fn.weight"));
            l.hca_base = vec(T("hc_attn_base.weight"));
            l.hca_scale = vec(T("hc_attn_scale.weight"));
            l.hcf_fn = vec(T("hc_ffn_fn.weight"));
            l.hcf_base = vec(T("hc_ffn_base.weight"));
            l.hcf_scale = vec(T("hc_ffn_scale.weight"));
            l.k_b = &T("attn_k_b.weight");
            l.v_b = &T("attn_v_b.weight");
            if (l.k_b->dims[0] != l.H || l.k_b->dims[1] != kvr || l.k_b->dims[2] != qkd - rd) die("attn_k_b shape");
            if (l.v_b->dims[0] != l.H || l.v_b->dims[1] != vd || l.v_b->dims[2] != kvr) die("attn_v_b shape");
            for (int h = 0; h < l.H; ++h) {
                l.wkb.push_back(mat(*l.k_b, h));
                l.wvb.push_back(mat(*l.v_b, h));
            }
            if (l.q_b.rows != (int64_t) l.H * qkd || l.wo.cols != (int64_t) l.H * vd) die("q_b / wo shape");
            if (l.dense) {
                l.ffn_gate = mat(T("ffn_gate.weight"));
                l.ffn_up = mat(T("ffn_up.weight"));
                l.ffn_down = mat(T("ffn_down.weight"));
            } else {
                l.router = vec(T("ffn_gate_inp.weight"));
                const Tensor* b = pk.get("blk." + std::to_string(il) + ".exp_probs_b.bias");
                l.router_b = b ? vec(*b) : std::vector<float>((size_t) nexp, 0.0f);
                l.routed_down = mat(T("ffn_routed_down.weight"));
                l.routed_up = mat(T("ffn_routed_up.weight"));
                l.sh_gate = mat(T("ffn_gate_shexp.weight"));
                l.sh_up = mat(T("ffn_up_shexp.weight"));
                l.sh_down = mat(T("ffn_down_shexp.weight"));
                l.gexp = &T("ffn_gate_exps.weight");
                l.uexp = &T("ffn_up_exps.weight");
                l.dexp = &T("ffn_down_exps.weight");
                if (l.gexp->dims[0] != nexp || l.gexp->dims[1] != ff || l.gexp->dims[2] != lat) die("ffn_gate_exps shape");
            }
            for (size_t e = 0; e < egl.size(); ++e)
                if ((int) egl[e] == il) l.eg = (int) e;
            if (l.eg >= 0) {
                l.eg_kv = mat(T("engram_kv.weight"));
                l.eg_kv_b = vec(T("engram_kv_b.weight"));
                l.eg_gate = vec(T("engram_gate.weight"));
                l.eg_lookup = vec(T("engram_lookup_norm.weight"));
                l.eg_gamma = vec(T("engram_pre_gamma.weight"));
                l.eg_hc = vec(T("engram_hc_scale.weight"));
            }
        }
        if (!egl.empty()) {
            eg_ngram = (int) pk.num("engram_ngram");
            eg_hpn = (int) pk.num("engram_heads_per_ngram");
            eg_hd = (int) pk.num("engram_head_dim");
            eg_cols = (eg_ngram - 1) * eg_hpn;
            eg_mult = pk.ints("engram_multipliers");
            eg_off = pk.ints("engram_offsets");
            eg_prime = pk.ints("engram_primes");
            eg_table = &pk.need("per_layer_token_embd.weight");
            if (eg_table->dtype != "F8E4M3" || eg_table->dims[1] != eg_hd) die("the Engram table is not F8E4M3 rows of the head dim");
            std::ifstream f(pk.str("pack_dir") + "/engram_map.bin", std::ios::binary);
            eg_map.resize((size_t) vocab);
            if (!f.read((char*) eg_map.data(), (std::streamsize) eg_map.size() * 4)) die("engram_map.bin");
            eg_pad = eg_map[(size_t) pk.num("engram_pad_token_id")];
        }
    }

    void reset_cache(int c) {
        ctx = c;
        for (auto& l : L) l.kv.assign((size_t) ctx * (kvr + rd), 0.0f);
        toks.clear();
    }

    void dumps(const char* nm, int il, const float* x, size_t n) const {
        if (!dump) return;
        std::printf("SUM %s-%d %.6f\n", nm, il, sum(x, n));
        if (dump_vals && n % 3072 != 0 && n >= 6)   // (one row: the whole tensor's first and last three)
            std::printf("VALS %s-%d 0 %.4f %.4f %.4f %.4f %.4f %.4f\n", nm, il, x[0], x[1], x[2], x[n - 3], x[n - 2], x[n - 1]);
        if (dump_vals && n % 3072 == 0 && n >= 6)   // eval-callback's view: each 3072-row's first and last three
            for (size_t r = 0; r < n / 3072; ++r) {
                const float* v = x + r * 3072;
                std::printf("VALS %s-%d %zu %.4f %.4f %.4f %.4f %.4f %.4f\n", nm, il, r, v[0], v[1], v[2], v[3069], v[3070], v[3071]);
            }
    }

    // ---- Engram: the n-gram rows of module e for the token at position p (toks has it at [p])
    void engram(Pool& P, const Layer& l, int64_t p, std::vector<float>& h) {
        const int e = l.eg, cols = eg_cols, hd = eg_hd;
        const uint64_t* mult = eg_mult.data() + (size_t) e * eg_ngram;
        const uint64_t* prime = eg_prime.data() + (size_t) e * cols;
        const uint64_t* offs = eg_off.data() + (size_t) e * cols;
        auto cid = [&](int64_t t) -> uint64_t { return (uint64_t) (t < 0 || t >= (int64_t) eg_map.size() ? eg_pad : eg_map[(size_t) t]); };
        std::vector<uint64_t> tk((size_t) eg_ngram);
        tk[0] = cid(toks[(size_t) p]);
        for (int s = 1; s < eg_ngram; ++s) tk[(size_t) s] = p - s < 0 ? (uint64_t) eg_pad : cid(toks[(size_t) (p - s)]);
        std::vector<float> r((size_t) cols * hd);
        uint64_t roll = tk[0] * mult[0];
        for (int o = 1; o < eg_ngram; ++o) {
            roll ^= tk[(size_t) o] * mult[o];
            for (int hh = 0; hh < eg_hpn; ++hh) {
                const int c = (o - 1) * eg_hpn + hh;
                const uint64_t id = roll % prime[c] + offs[c];
                const uint8_t* row = eg_table->data + id * (uint64_t) hd;
                float* d = r.data() + (size_t) c * hd;
                for (int i = 0; i < hd; ++i) d[i] = e4m3(row[i]);
                rms_norm(d, hd, 1.1920929e-07f, l.eg_lookup.data() + (size_t) c * hd);
            }
        }
        dumps("engram_rows_normed", 0, r.data(), r.size());
        std::vector<float> kv((size_t) (hc + 1) * dim);
        matvec(P, l.eg_kv, r.data(), kv.data());
        for (size_t i = 0; i < kv.size(); ++i) kv[i] += l.eg_kv_b[i];
        const float E = 1.1920929e-07f;
        std::vector<float> val(kv.begin() + (size_t) hc * dim, kv.end());
        rms_norm(val.data(), dim, E, l.eg_gamma.data());
        for (int k = 0; k < hc; ++k) {
            std::vector<float> xs(h.begin() + (size_t) k * dim, h.begin() + (size_t) (k + 1) * dim);
            std::vector<float> key(kv.begin() + (size_t) k * dim, kv.begin() + (size_t) (k + 1) * dim);
            rms_norm(xs.data(), dim, E);
            rms_norm(key.data(), dim, E);
            double d = 0;
            for (int i = 0; i < dim; ++i) d += (double) xs[(size_t) i] * key[(size_t) i] * l.eg_gate[(size_t) k * dim + i];
            const float dot = (float) d / std::sqrt((float) dim);
            const float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
            const float g = sigmoidf(dot < 0 ? -mag : mag);
            float* hk = h.data() + (size_t) k * dim;
            for (int i = 0; i < dim; ++i) hk[i] += val[(size_t) i] * (g + l.eg_hc[(size_t) k * dim + i]);
        }
    }

    // ---- hyper-connections: pre weights and post gates from the streams; returns the reduced input
    void hc_pre(Pool& P, const std::vector<float>& h, const std::vector<float>& fn, const std::vector<float>& base,
                const std::vector<float>& sc, std::vector<float>& cur, std::vector<float>& post, bool head = false) {
        std::vector<float> flat(h);
        rms_norm(flat.data(), hc * dim, eps);
        const int nm = head ? hc : 2 * hc;
        std::vector<float> mix((size_t) nm);
        Mat m;
        m.w = (const uint8_t*) fn.data();
        m.type = GGML_TYPE_F32;
        m.rows = nm;
        m.cols = (int64_t) hc * dim;
        m.rb = (size_t) m.cols * 4;
        matvec(P, m, flat.data(), mix.data());
        std::vector<float> pre((size_t) hc);
        for (int k = 0; k < hc; ++k) pre[(size_t) k] = sigmoidf(mix[(size_t) k] * sc[0] + base[(size_t) k]) + hc_eps;
        if (!head) {
            post.resize((size_t) hc);
            for (int k = 0; k < hc; ++k)
                post[(size_t) k] = sigmoidf(mix[(size_t) (hc + k)] * sc[1] + base[(size_t) (hc + k)]) * hc_mag + hc_eps;
        }
        cur.assign((size_t) dim, 0.0f);
        for (int k = 0; k < hc; ++k)
            for (int i = 0; i < dim; ++i) cur[(size_t) i] += h[(size_t) k * dim + i] * pre[(size_t) k];
    }
    void hc_post(std::vector<float>& h, const std::vector<float>& y, const std::vector<float>& post) const {
        for (int k = 0; k < hc; ++k)
            for (int i = 0; i < dim; ++i) h[(size_t) k * dim + i] += y[(size_t) i] * post[(size_t) k];
    }

    // ---- gated MLA at position p
    void attention(Pool& P, Layer& l, int il, int64_t p, const std::vector<float>& x, std::vector<float>& out) {
        const int H = l.H, nope = qkd - rd, KD = kvr + rd;
        const double base = l.swa ? theta_swa : theta;
        std::vector<float> qr((size_t) qlora), q((size_t) H * qkd), kv((size_t) KD);
        matvec(P, l.q_a, x.data(), qr.data());
        rms_norm(qr.data(), qlora, eps, l.q_a_norm.data());
        matvec(P, l.q_b, qr.data(), q.data());
        matvec(P, l.kv_a, x.data(), kv.data());
        rms_norm(kv.data(), kvr, eps, l.kv_a_norm.data());
        rope(kv.data() + kvr, rd, p, base);
        if (kv_f16)   // (the cache rounded as llama.cpp's F16 K cache holds it)
            for (auto& v : kv) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
        std::memcpy(l.kv.data() + (size_t) p * KD, kv.data(), (size_t) KD * 4);
        const int64_t k0 = l.swa ? std::max<int64_t>(0, p - win + 1) : 0, nk = p - k0 + 1;
        const float ks = 1.0f / std::sqrt((float) qkd);
        std::vector<float> o((size_t) H * vd);
        P.parallel_for(H, [&](int64_t a, int64_t b) {
            std::vector<float> qa((size_t) KD), att((size_t) kvr), sc((size_t) nk);
            for (int64_t h = a; h < b; ++h) {
                float* qh = q.data() + (size_t) h * qkd;
                rope(qh + nope, rd, p, base);
                // absorb: qa[j] = wk_b[h][j] . q_nope (wk_b [512][192]; ggml's dot, the activation in the weight's
                // vec_dot_type, as llama.cpp's mul_mat)
                matvec1(l.wkb[(size_t) h], qh, qa.data());
                std::memcpy(qa.data() + kvr, qh + nope, (size_t) rd * 4);
                if (kv_f16)
                    for (auto& v : qa) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
                float mx = l.sinks[(size_t) h];
                for (int64_t t = 0; t < nk; ++t) {
                    const float* kr = l.kv.data() + (size_t) (k0 + t) * KD;
                    double s = 0;
                    for (int i = 0; i < KD; ++i) s += (double) qa[(size_t) i] * kr[i];
                    sc[(size_t) t] = (float) s * ks;
                    mx = std::max(mx, sc[(size_t) t]);
                }
                double den = std::exp((double) l.sinks[(size_t) h] - mx);
                for (int64_t t = 0; t < nk; ++t) {
                    sc[(size_t) t] = std::exp(sc[(size_t) t] - mx);
                    den += sc[(size_t) t];
                }
                std::fill(att.begin(), att.end(), 0.0f);
                for (int64_t t = 0; t < nk; ++t) {
                    const float w = (float) (sc[(size_t) t] / den);
                    const float* kr = l.kv.data() + (size_t) (k0 + t) * KD;
                    for (int i = 0; i < kvr; ++i) att[(size_t) i] += w * kr[i];
                }
                // expand: o[h][c] = wv_b[h][c] . att (wv_b [256][512])
                matvec1(l.wvb[(size_t) h], att.data(), o.data() + (size_t) h * vd);
            }
        });
        dumps("attn_kqv", il, o.data(), o.size());
        std::vector<float> g((size_t) H * vd);
        matvec(P, l.gate, x.data(), g.data());
        for (size_t i = 0; i < g.size(); ++i) o[i] *= sigmoidf(g[i]);
        out.assign((size_t) dim, 0.0f);
        matvec(P, l.wo, o.data(), out.data());
        rms_norm(out.data(), dim, eps, l.post_attn.data());
    }

    void ffn(Pool& P, Layer& l, int il, const std::vector<float>& x, std::vector<float>& out) {
        out.assign((size_t) dim, 0.0f);
        if (l.dense) {
            std::vector<float> g((size_t) dense_ff), u((size_t) dense_ff);
            matvec(P, l.ffn_gate, x.data(), g.data());
            matvec(P, l.ffn_up, x.data(), u.data());
            for (int i = 0; i < dense_ff; ++i) g[(size_t) i] = siluf(g[(size_t) i]) * u[(size_t) i];
            matvec(P, l.ffn_down, g.data(), out.data());
            return;
        }
        // router on the full width: sigmoid scores, the bias only for the choice
        std::vector<float> lg((size_t) nexp), pr((size_t) nexp), sel((size_t) nexp);
        Mat rm;
        rm.w = (const uint8_t*) l.router.data();
        rm.type = GGML_TYPE_F32;
        rm.rows = nexp;
        rm.cols = dim;
        rm.rb = (size_t) dim * 4;
        matvec(P, rm, x.data(), lg.data());
        for (int e = 0; e < nexp; ++e) {
            pr[(size_t) e] = sigmoidf(lg[(size_t) e]);
            sel[(size_t) e] = pr[(size_t) e] + l.router_b[(size_t) e];
        }
        std::vector<int> idx((size_t) nexp);
        for (int e = 0; e < nexp; ++e) idx[(size_t) e] = e;
        std::partial_sort(idx.begin(), idx.begin() + kexp, idx.end(),
                          [&](int a, int b) { return sel[(size_t) a] > sel[(size_t) b]; });
        std::vector<float> w((size_t) kexp);
        float ws = 0;
        for (int k = 0; k < kexp; ++k) ws += (w[(size_t) k] = pr[(size_t) idx[(size_t) k]]);
        ws = std::max(ws, 6.103515625e-5f);
        for (auto& v : w) v = v / ws * scale;
        if (dump) {
            float next = -1e30f;   // the best score left out (rank kexp + 1)
            for (auto it = idx.begin() + kexp; it != idx.end(); ++it) next = std::max(next, sel[(size_t) *it]);
            std::printf("TOPK %d margin %.3e", il, sel[(size_t) idx[(size_t) kexp - 1]] - next);
            for (int k = 0; k < kexp; ++k) std::printf(" %d:%.4f", idx[(size_t) k], w[(size_t) k]);
            std::printf("\n");
        }
        std::vector<float> xin((size_t) lat), acc((size_t) lat, 0.0f);
        matvec(P, l.routed_down, x.data(), xin.data());
        std::vector<float> g((size_t) ff), u((size_t) ff), y((size_t) lat);
        for (int k = 0; k < kexp; ++k) {
            const int e = idx[(size_t) k];
            matvec(P, mat(*l.gexp, e), xin.data(), g.data());
            matvec(P, mat(*l.uexp, e), xin.data(), u.data());
            for (int i = 0; i < ff; ++i) {
                float gv = g[(size_t) i], uv = u[(size_t) i];
                if (lim > 1e-6f) {
                    gv = std::min(gv, lim);
                    uv = std::clamp(uv, -lim, lim);
                }
                g[(size_t) i] = siluf(gv) * uv;
            }
            matvec(P, mat(*l.dexp, e), g.data(), y.data());
            for (int i = 0; i < lat; ++i) acc[(size_t) i] += w[(size_t) k] * y[(size_t) i];
        }
        dumps("ffn_moe_out", il, acc.data(), acc.size());
        matvec(P, l.routed_up, acc.data(), out.data());
        const int sff = (int) l.sh_gate.rows;
        std::vector<float> sg((size_t) sff), su((size_t) sff), so((size_t) dim);
        matvec(P, l.sh_gate, x.data(), sg.data());
        matvec(P, l.sh_up, x.data(), su.data());
        for (int i = 0; i < sff; ++i) sg[(size_t) i] = siluf(sg[(size_t) i]) * su[(size_t) i];
        matvec(P, l.sh_down, sg.data(), so.data());
        dumps("ffn_shexp", il, so.data(), so.size());
        for (int i = 0; i < dim; ++i) out[(size_t) i] += so[(size_t) i];
    }

    // one token at the next position; logits of it
    void step(Pool& P, int token, std::vector<float>& logits, int stop_after = -1) {
        const int64_t p = (int64_t) toks.size();
        if (p >= ctx) die("context full");
        toks.push_back(token);
        std::vector<float> e((size_t) dim);
        ggml_get_type_traits((ggml_type) embd.type)->to_float(embd.w + (size_t) token * embd.rb, e.data(), dim);
        std::vector<float> h((size_t) hc * dim);
        for (int k = 0; k < hc; ++k) std::memcpy(h.data() + (size_t) k * dim, e.data(), (size_t) dim * 4);
        std::vector<float> cur, post, y;
        for (int il = 0; il < nl; ++il) {
            Layer& l = L[(size_t) il];
            if (l.eg >= 0) {
                engram(P, l, p, h);
                dumps("engram_out", il, h.data(), h.size());
            }
            hc_pre(P, h, l.hca_fn, l.hca_base, l.hca_scale, cur, post);
            rms_norm(cur.data(), dim, eps, l.attn_norm.data());
            dumps("attn_norm", il, cur.data(), cur.size());
            attention(P, l, il, p, cur, y);
            dumps("attn_out", il, y.data(), y.size());
            hc_post(h, y, post);
            dumps("hc_attn_out", il, h.data(), h.size());
            hc_pre(P, h, l.hcf_fn, l.hcf_base, l.hcf_scale, cur, post);
            rms_norm(cur.data(), dim, eps, l.ffn_norm.data());
            dumps("ffn_norm", il, cur.data(), cur.size());
            ffn(P, l, il, cur, y);
            rms_norm(y.data(), dim, eps, l.post_ffn.data());
            dumps("ffn_out", il, y.data(), y.size());
            hc_post(h, y, post);
            dumps("l_out", il, h.data(), h.size());
            if (il == stop_after) {
                logits.clear();
                return;
            }
        }
        std::vector<float> dummy;
        hc_pre(P, h, hch_fn, hch_base, hch_scale, cur, dummy, true);
        rms_norm(cur.data(), dim, eps, out_norm.data());
        dumps("result_norm", -1, cur.data(), cur.size());
        logits.resize((size_t) vocab);
        matvec(P, out, cur.data(), logits.data());
        dumps("result_output", -1, logits.data(), logits.size());
        if (dump) {
            const size_t V = logits.size();
            std::printf("LOGITS %.4f %.4f %.4f ... %.4f %.4f %.4f | top", logits[0], logits[1], logits[2], logits[V - 3],
                        logits[V - 2], logits[V - 1]);
            std::vector<int> ix(V);
            for (size_t i = 0; i < V; ++i) ix[i] = (int) i;
            std::partial_sort(ix.begin(), ix.begin() + 5, ix.end(), [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
            for (int k = 0; k < 5; ++k) std::printf(" %d:%.3f", ix[(size_t) k], logits[(size_t) ix[(size_t) k]]);
            std::printf("\n");
        }
    }
};

}  // namespace hy4

int main(int argc, char** argv) {
    std::string pack, ids;
    int n = 16, threads = (int) std::thread::hardware_concurrency(), ctx = 2048, stop_after = -1;
    bool dump = false;
    int teacher = -1;   // --teacher K: feed every id; from position K-1 on print the argmax against the next given id
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) hy4::die(a + " needs a value"); return argv[++i]; };
        if (a == "--pack") pack = next();
        else if (a == "--ids") ids = next();
        else if (a == "--n") n = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--ctx") ctx = std::stoi(next());
        else if (a == "--dump-sums") dump = true;
        else if (a == "--teacher") teacher = std::stoi(next());
        else if (a == "--stop-after-layer") stop_after = std::stoi(next());
        else hy4::die("unknown option " + a);
    }
    if (pack.empty() || ids.empty()) hy4::die("usage: strata-hy4-ref --pack DIR --ids 1,2,3 [--n 16] [--threads N] [--dump-sums]");
    if (ctx > 2048) std::fprintf(stderr, "strata-hy4-ref: past 2048 positions the sparse layers attend everything (no indexer): not exact\n");
    ggml_cpu_init();
    hy4::Model m;
    m.pk.kv["pack_dir"] = pack;
    m.load(pack);
    m.pk.kv["pack_dir"] = pack;
    m.dump = dump;
    m.reset_cache(ctx);
    hy4::Pool P(std::max(1, threads));
    std::vector<int> prompt;
    {
        std::stringstream s(ids);
        for (std::string w; std::getline(s, w, ',');)
            if (!w.empty()) prompt.push_back(std::stoi(w));
    }
    std::vector<float> lg;
    if (teacher > 0) {   // teacher-forced: agreement of the argmax with the given continuation
        int agree = 0, total = 0;
        for (size_t i = 0; i < prompt.size(); ++i) {
            m.step(P, prompt[i], lg);
            if ((int) i + 1 < teacher || i + 1 >= prompt.size()) continue;
            const int want = prompt[i + 1];
            const int best = (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
            ++total;
            agree += best == want;
            std::printf("TF %zu want %d (%.3f) argmax %d (%.3f)%s\n", i, want, lg[(size_t) want], best, lg[(size_t) best],
                        best == want ? "" : "  <-- differs");
            std::fflush(stdout);
        }
        std::printf("TF agreement %d / %d\n", agree, total);
        return 0;
    }
    for (size_t i = 0; i < prompt.size(); ++i) {
        m.step(P, prompt[i], lg, stop_after);
        if (stop_after >= 0) {
            continue;
        }
    }
    if (stop_after >= 0) return 0;
    std::printf("OUT");
    for (int k = 0; k < n; ++k) {
        int best = (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
        std::printf(" %d", best);
        std::fflush(stdout);
        if (best == (int) m.pk.num("eos_token_id", -1)) break;
        if (k + 1 < n) m.step(P, best, lg);
    }
    std::printf("\n");
    return 0;
}
