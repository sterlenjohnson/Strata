// src/dsv41/hy4/hy4_common.hpp - what the Hy4-flash engines share: the pack (tools/dsv41/pack_hy4.py's ds4.txt /
// tensors.txt, the GGUF shards mmapped), ggml type names, a thread pool, the CPU dot products (ggml-cpu, llama.cpp's
// arithmetic) and the small numerics.  strata-hy4-ref (the CPU oracle) and strata-hy4 (the GPU engine) both include it.
#pragma once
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

[[noreturn]] inline void die(const std::string& m) {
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

inline int ggml_type_of(const std::string& d) {
    if (d == "F32") return GGML_TYPE_F32;
    if (d == "F16") return GGML_TYPE_F16;
    if (d == "BF16") return GGML_TYPE_BF16;
    if (d == "Q8_0") return GGML_TYPE_Q8_0;
    if (d == "Q4_K") return GGML_TYPE_Q4_K;
    if (d == "Q4_0") return GGML_TYPE_Q4_0;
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

inline Mat mat(const Tensor& x, int64_t e = -1) {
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

inline std::vector<float> vec(const Tensor& x) {   // a small F32 / BF16 tensor as floats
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
inline void matvec(Pool& P, const Mat& m, const float* x, float* y) {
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
inline void matvec1(const Mat& m, const float* x, float* y) {
    const auto* tc = ggml_get_type_traits_cpu((ggml_type) m.type);
    const ggml_type vt = tc->vec_dot_type;
    thread_local std::vector<uint8_t> xq;
    xq.resize(ggml_row_size(vt, m.cols));
    if (vt == GGML_TYPE_F32) std::memcpy(xq.data(), x, (size_t) m.cols * 4);
    else ggml_get_type_traits_cpu(vt)->from_float(x, xq.data(), m.cols);
    for (int64_t r = 0; r < m.rows; ++r) tc->vec_dot((int) m.cols, y + r, 0, m.w + (size_t) r * m.rb, 0, xq.data(), 0, 1);
}

inline void rms_norm(float* x, int n, float eps, const float* w = nullptr) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += (double) x[i] * x[i];
    const float r = 1.0f / std::sqrt((float) (s / n) + eps);
    for (int i = 0; i < n; ++i) x[i] = x[i] * r * (w ? w[i] : 1.0f);
}
inline float sigmoidf(float v) { return 1.0f / (1.0f + std::exp(-v)); }
inline float siluf(float v) { return v / (1.0f + std::exp(-v)); }

inline float e4m3(uint8_t x) {   // OCP FP8 E4M3 (ggml's GGML_TYPE_F8_E4M3)
    const uint8_t ax = x & 0x7F;
    if (ax == 0x7F) return NAN;
    const uint32_t ex = (ax >> 3) & 0xF, man = ax & 0x7;
    float v = ex == 0 ? (float) man * (1.0f / 512.0f) : std::ldexp(1.0f + (float) man / 8.0f, (int) ex - 7);
    return (x & 0x80) ? -v : v;
}

// rope NORM: consecutive pairs, theta_i = pos * base^(-2i/n)
inline void rope(float* x, int n, int64_t pos, double base) {
    for (int i = 0; i < n; i += 2) {
        const float th = (float) pos * std::pow((float) base, -(float) i / (float) n);
        const float c = std::cos(th), s = std::sin(th), a = x[i], b = x[i + 1];
        x[i] = a * c - b * s;
        x[i + 1] = a * s + b * c;
    }
}

inline double sum(const float* x, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += x[i];
    return s;
}

}  // namespace hy4
