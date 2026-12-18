// A small, model-free launch from the shipping DLL. The probe uses the same
// architecture list as ordinary Seppia kernels, independent of model files.
#include "splash_export.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstddef>

namespace {
constexpr int kLanes = 32;

__global__ void probe(int* dst) {
#ifdef __CUDA_ARCH__
    dst[threadIdx.x] = __CUDA_ARCH__ + static_cast<int>(threadIdx.x);
#endif
}

int failure(char* msg, std::size_t cap, const char* op, cudaError_t rc) noexcept {
    std::snprintf(msg, cap, "%s failed (%s). Build targets: %s",
                  op, cudaGetErrorString(rc), SPLASH_CUDA_IMAGES);
    return 1;
}
}  // namespace

SPLASH_EXPORT int splash_gpu_probe(char* msg, std::size_t cap) noexcept {
    if (!msg || cap < 2) return 1;
    int device = 0;
    auto rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return failure(msg, cap, "cudaGetDevice", rc);
    cudaDeviceProp prop{};
    rc = cudaGetDeviceProperties(&prop, device);
    if (rc != cudaSuccess) return failure(msg, cap, "cudaGetDeviceProperties", rc);
    int host[kLanes]{};
    int* gpu = nullptr;
    rc = cudaMalloc(&gpu, sizeof(host));
    if (rc != cudaSuccess) return failure(msg, cap, "cudaMalloc", rc);
    probe<<<1, kLanes>>>(gpu);
    rc = cudaGetLastError();
    if (rc == cudaSuccess) rc = cudaMemcpy(host, gpu, sizeof(host), cudaMemcpyDeviceToHost);
    const auto release = cudaFree(gpu);
    if (rc != cudaSuccess) return failure(msg, cap, "GPU kernel or copy", rc);
    if (release != cudaSuccess) return failure(msg, cap, "cudaFree", release);
    for (int i = 0; i < kLanes; ++i) {
        if (host[0] <= 0 || host[i] != host[0] + i) {
            std::snprintf(msg, cap, "Unexpected GPU result at lane %d", i);
            return 1;
        }
    }
    std::snprintf(msg, cap,
                  "CUDA device %d: %s (compute %d.%d, %zu MiB total)\n"
                  "Build targets: %s\n"
                  "CUDA self-test passed: %d values, kernel compiled for compute %d.%d",
                  device, prop.name, prop.major, prop.minor, prop.totalGlobalMem >> 20,
                  SPLASH_CUDA_IMAGES, kLanes, host[0] / 100, (host[0] / 10) % 10);
    return 0;
}
