// The source-agnostic expert IO helpers.
//
// They are free functions, not virtuals: the CUDA objects of this build cannot be recompiled here (nvcc 12.6
// against GCC 16's libstdc++), so `ExpertSource`'s vtable must not move.  The dispatch inside is a dynamic_cast
// per call - nanoseconds next to the megabytes of expert bytes involved.
#ifndef STRATA_CORE_EXPERT_IO_HPP
#define STRATA_CORE_EXPERT_IO_HPP

#include "strata/core/expert_source.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::core {

/// Whether `src.blob()`'s pointer may be KEPT and copied later.  False for a source that assembles the expert into
/// a staging ring (the pointer moves with the next `blob()` call): a caller that copies many experts must copy
/// them one at a time instead of keeping the pointers.  The prompt path's streamed plan asks for ~20 000 experts
/// at once, and keeping those pointers is what made it copy the wrong expert's weights.
bool blob_pointer_stable(const ExpertSource& src);

/// Copy the expert's blob into `dst` (`bytes` of it) - STABLE, unlike `blob()`'s pointer.  The mapped source
/// assembles the expert's three slices straight into `dst`: one host copy, no staging ring.  False means "could
/// not produce the expert".
bool materialize_expert(ExpertSource& src, int64_t layer, int64_t expert, uint8_t* dst, size_t bytes);

/// Ask the OS to start reading this layer's experts into the page cache.  The prompt path streams ~38.8 GB per
/// chunk out of 70.75 GiB of mapped shards and the page cache cannot hold that, so without a readahead the kernel
/// serves the experts as 4 KB faults at queue depth 1 (~130 MB/s) instead of the disk's 3.8-5.3 GB/s.  Best effort.
void advise_experts(ExpertSource& src, int64_t layer);

}  // namespace strata::core

#endif  // STRATA_CORE_EXPERT_IO_HPP
