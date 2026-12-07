// SPDX-License-Identifier: Apache-2.0
#include "core/all_reduce.h"

#include "core/stage_link.h"

#include <cuda_runtime.h>

#include <stdexcept>

namespace ninfer {

namespace {

__global__ void add_inplace(float* accumulator, const float* addend, std::size_t count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) { accumulator[index] += addend[index]; }
}

// A device scratch buffer on the current device, freed with the object.
class Scratch {
public:
    explicit Scratch(std::size_t bytes) { CUDA_CHECK(cudaMalloc(&data_, bytes)); }
    ~Scratch() {
        if (data_ != nullptr) { (void)cudaFree(data_); }
    }
    Scratch(const Scratch&)            = delete;
    Scratch& operator=(const Scratch&) = delete;
    [[nodiscard]] float* get() const noexcept { return static_cast<float*>(data_); }

private:
    void* data_ = nullptr;
};

} // namespace

void all_reduce_sum(DeviceContext& context, const std::vector<void*>& rank_buffers,
                    std::size_t count, bool force_staged) {
    const std::size_t ranks = context.size();
    if (rank_buffers.size() != ranks) {
        throw std::invalid_argument("all_reduce_sum: one buffer per rank is required");
    }
    if (ranks == 0 || count == 0) { return; }

    const std::size_t bytes = count * sizeof(float);
    const StageLinkOptions options{.slot_bytes = bytes, .slots = 2, .force_staged = force_staged};
    const unsigned int threads = 256;
    const unsigned int blocks =
        static_cast<unsigned int>((count + threads - 1) / threads);

    if (ranks == 1) { return; }

    // Reduce onto rank 0. Each other rank writes its own scratch on rank 0 (per-source, not one
    // shared buffer), so the G-1 incoming transfers are pairwise hazard-free and a captured graph
    // may issue them in one batch -- the AVBD colouring applied, proved by
    // Ninfer.Ops.TensorParallel.Schedule. This eager form still settles each transfer and adds
    // sequentially; the graph-captured form (RFD/the design) reuses the same per-source scratch.
    {
        RankBinding bind(context, 0);
        std::vector<Scratch> scratch;
        scratch.reserve(ranks - 1);
        for (std::size_t source = 1; source < ranks; ++source) { scratch.emplace_back(bytes); }
        for (std::size_t source = 1; source < ranks; ++source) {
            StageLink link(context, source, 0, options);
            link.send(rank_buffers[source], bytes, 0, context.rank(source).stream);
            link.recv(scratch[source - 1].get(), bytes, 0, context.rank(0).stream);
            context.synchronize_rank(source);
            context.synchronize_rank(0);
        }
        for (std::size_t source = 1; source < ranks; ++source) {
            add_inplace<<<blocks, threads, 0, context.rank(0).stream>>>(
                static_cast<float*>(rank_buffers[0]), scratch[source - 1].get(), count);
            CUDA_CHECK(cudaGetLastError());
        }
        context.synchronize_rank(0);
    }

    // Broadcast rank 0's sum back to every other rank.
    for (std::size_t target = 1; target < ranks; ++target) {
        StageLink link(context, 0, target, options);
        link.send(rank_buffers[0], bytes, 0, context.rank(0).stream);
        link.recv(rank_buffers[target], bytes, 0, context.rank(target).stream);
        context.synchronize_rank(0);
        context.synchronize_rank(target);
    }
}

} // namespace ninfer
