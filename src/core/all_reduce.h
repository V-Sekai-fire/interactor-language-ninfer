// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "core/device.h"

#include <cstddef>
#include <vector>

namespace ninfer {

// Sums `count` float32 values of every rank's buffer across all ranks of `context`, leaving the full
// sum in each rank's buffer. The reduce lands on rank 0 and is broadcast back, so each exchange is a
// one-way StageLink transfer and no GPU peer access is required (GeForce has none): the substrate is
// the same pinned-host-staged path the pipeline uses.
//
// `rank_buffers[r]` is a device pointer on rank r's device (context.rank(r).device). This is the
// eager (not graph-captured) form, summing in rank order; it is the correctness reference the Lean
// oracle Ninfer.Ops.TensorParallel.allreduce_correct fixes, and the first gate of the tensor-parallel
// forward. `force_staged` runs the real host-staged protocol even when ranks share one physical
// device, which is how the single-card test exercises it.
void all_reduce_sum(DeviceContext& context, const std::vector<void*>& rank_buffers,
                    std::size_t count, bool force_staged = false);

} // namespace ninfer
