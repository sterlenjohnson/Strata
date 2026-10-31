// include/strata/platform/ring_reader.hpp - batched buffered reads on an io_uring (Linux).
//
// The file tier's workers used to read an expert's role ranges with one blocking pread each, so a thread kept one
// request in flight and the kernel chunked a miss by its read-ahead window.  A batch here submits every range at
// once and waits for all of them: the queue depth is the number of ranges the callers hand over, not the thread
// count.  The reads stay buffered (the pages remain in the page cache for the kernels that compute from the
// mapping).  Off unless STRATA_IO_URING=1; when the ring cannot be built or a read fails the caller keeps its
// pread path, so enabling it can only change speed.
//
// The submit-all-then-drain shape follows the reader InferSSD (Apache-2.0, github.com/wici-ai/inferssd) measured on
// the same file: 374 KiB average reads at 2.85 GiB/s where the mmap fault path read 170-250 KiB at 1.0-1.3 GiB/s.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::platform {

struct RingRead {
    int fd = -1;
    uint64_t off = 0;
    uint64_t len = 0;
    uint8_t* dst = nullptr;
};

/// True when STRATA_IO_URING=1 and this thread's ring has not failed to build.
bool ring_enabled();

/// Reads every request in full (resubmitting short reads).  Returns false when any read failed or the ring is
/// unavailable; the destination of a failed batch is unspecified and the caller must read it another way.
bool ring_read_batch(const RingRead* reqs, size_t n);

/// Totals since start (all threads): reads submitted, bytes read, batches.
struct RingStats {
    uint64_t reads = 0, bytes = 0, batches = 0, failures = 0;
};
RingStats ring_stats();

}  // namespace strata::platform
