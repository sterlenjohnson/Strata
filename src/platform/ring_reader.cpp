// src/platform/ring_reader.cpp - see include/strata/platform/ring_reader.hpp
#include "strata/platform/ring_reader.hpp"

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <memory>
#include <vector>

#if defined(__linux__) && defined(STRATA_HAVE_URING)
#include <liburing.h>
#endif

namespace strata::platform {

namespace {
std::atomic<uint64_t> g_reads{0}, g_bytes{0}, g_batches{0}, g_failures{0};

bool env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_IO_URING");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

#if defined(__linux__) && defined(STRATA_HAVE_URING)
// A request is cut into pieces of at most this many bytes so one large range also fills the queue.
uint64_t chunk_bytes() {
    static const uint64_t c = [] {
        const char* v = std::getenv("STRATA_IO_URING_CHUNK_KB");
        const long kb = v != nullptr ? std::atol(v) : 1024;
        return (uint64_t) (kb >= 64 ? kb : 1024) * 1024;
    }();
    return c;
}

constexpr unsigned kDepth = 64;

struct Piece {
    int fd;
    uint64_t off, len;
    uint8_t* dst;
};

struct Ring {
    io_uring ring{};
    bool ok = false;
    Ring() { ok = io_uring_queue_init(kDepth, &ring, 0) == 0; }
    ~Ring() {
        if (ok) io_uring_queue_exit(&ring);
    }
};

thread_local std::unique_ptr<Ring> t_ring;
thread_local bool t_failed = false;

Ring* thread_ring() {
    if (t_failed) return nullptr;
    if (!t_ring) {
        t_ring.reset(new Ring());
        if (!t_ring->ok) {
            t_ring.reset();
            t_failed = true;
            return nullptr;
        }
    }
    return t_ring.get();
}
#endif
}  // namespace

bool ring_enabled() {
#if defined(__linux__) && defined(STRATA_HAVE_URING)
    return env_on() && !t_failed;
#else
    return false;
#endif
}

bool ring_read_batch(const RingRead* reqs, size_t n) {
#if defined(__linux__) && defined(STRATA_HAVE_URING)
    if (!env_on() || n == 0) return false;
    Ring* r = thread_ring();
    if (r == nullptr) return false;

    thread_local std::vector<Piece> pieces;
    pieces.clear();
    const uint64_t chunk = chunk_bytes();
    for (size_t i = 0; i < n; ++i) {
        if (reqs[i].fd < 0 || reqs[i].dst == nullptr) return false;
        for (uint64_t at = 0; at < reqs[i].len; at += chunk) {
            const uint64_t len = reqs[i].len - at < chunk ? reqs[i].len - at : chunk;
            pieces.push_back({reqs[i].fd, reqs[i].off + at, len, reqs[i].dst + at});
        }
    }

    size_t next = 0;          // the first piece not yet submitted
    unsigned inflight = 0;
    uint64_t bytes = 0;
    bool failed = false;
    while ((next < pieces.size() && !failed) || inflight > 0) {
        // fill the submission queue
        unsigned queued = 0;
        while (!failed && next < pieces.size() && inflight + queued < kDepth) {
            io_uring_sqe* sqe = io_uring_get_sqe(&r->ring);
            if (sqe == nullptr) break;
            Piece& p = pieces[next];
            io_uring_prep_read(sqe, p.fd, p.dst, (unsigned) p.len, p.off);
            io_uring_sqe_set_data64(sqe, (uint64_t) next);
            ++next;
            ++queued;
        }
        if (queued > 0) {
            const int s = io_uring_submit(&r->ring);
            if (s < 0) {
                failed = true;
            } else {
                inflight += (unsigned) s;
            }
        }
        if (inflight == 0) break;
        io_uring_cqe* cqe = nullptr;
        if (io_uring_wait_cqe(&r->ring, &cqe) < 0) {
            failed = true;
            break;
        }
        const size_t idx = (size_t) io_uring_cqe_get_data64(cqe);
        const int res = cqe->res;
        io_uring_cqe_seen(&r->ring, cqe);
        --inflight;
        if (res < 0 && res != -EINTR) {
            failed = true;
            continue;
        }
        Piece& p = pieces[idx];
        const uint64_t got = res > 0 ? (uint64_t) res : 0;
        if (res == 0) {   // end of file before the range ended
            failed = true;
            continue;
        }
        bytes += got;
        if (got < p.len) {   // short read: queue the remainder as a new piece
            pieces.push_back({p.fd, p.off + got, p.len - got, p.dst + got});
        }
    }
    g_batches.fetch_add(1, std::memory_order_relaxed);
    if (failed) {
        g_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    g_reads.fetch_add(pieces.size(), std::memory_order_relaxed);
    g_bytes.fetch_add(bytes, std::memory_order_relaxed);
    return true;
#else
    (void) reqs;
    (void) n;
    return false;
#endif
}

RingStats ring_stats() {
    return {g_reads.load(std::memory_order_relaxed), g_bytes.load(std::memory_order_relaxed),
            g_batches.load(std::memory_order_relaxed), g_failures.load(std::memory_order_relaxed)};
}

}  // namespace strata::platform
