// Gate 1 of tensor parallel: the host-staged all-reduce returns the exact sum on every rank.
// Three ranks on device 0 with force_staged run the real pinned-host protocol (the cross-card
// transport) without needing two cards; a wrong-device pointer is caught on real hardware. The
// exact-sum check is the empirical witness of Ninfer.Ops.TensorParallel.allreduce_correct.
#include "core/all_reduce.h"
#include "core/device.h"
#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <iostream>
#include <vector>

namespace {
using ninfer::test::cuda_unavailable;

int expect(bool condition, const char* label) {
    if (condition) { return 0; }
    std::cerr << "expectation failed: " << label << '\n';
    return 1;
}
} // namespace

int main() {
    int device_count = 0;
    const cudaError_t probe = cudaGetDeviceCount(&device_count);
    if (cuda_unavailable(probe) || device_count == 0) { return 77; }

    const int device_ids[3] = {0, 0, 0};
    ninfer::DeviceContext ctx(std::span<const int>(device_ids, 3));

    const std::size_t count = 4096;
    const std::size_t bytes = count * sizeof(float);
    std::vector<void*> buffers(ctx.size(), nullptr);

    // Rank r holds the constant (r + 1); the all-reduce must leave 1 + 2 + 3 = 6 on every rank.
    for (std::size_t rank = 0; rank < ctx.size(); ++rank) {
        ninfer::RankBinding bind(ctx, rank);
        CUDA_CHECK(cudaMalloc(&buffers[rank], bytes));
        std::vector<float> host(count, static_cast<float>(rank + 1));
        CUDA_CHECK(cudaMemcpy(buffers[rank], host.data(), bytes, cudaMemcpyHostToDevice));
    }

    ninfer::all_reduce_sum(ctx, buffers, count, /*force_staged=*/true);

    int failures = 0;
    const float expected = 6.0f;
    for (std::size_t rank = 0; rank < ctx.size(); ++rank) {
        ninfer::RankBinding bind(ctx, rank);
        std::vector<float> host(count, 0.0f);
        CUDA_CHECK(cudaMemcpy(host.data(), buffers[rank], bytes, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (float v : host) {
            if (v != expected) { ok = false; break; }
        }
        failures += expect(ok, "every element of a rank's buffer holds the all-reduced sum");
        CUDA_CHECK(cudaFree(buffers[rank]));
    }

    if (failures == 0) { std::cerr << "all_reduce: exact sum on every rank\n"; }
    return failures == 0 ? 0 : 1;
}
