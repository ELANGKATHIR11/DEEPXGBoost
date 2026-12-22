// Optional CUDA histogram accumulation kernel for DEEPXGBoost (1M+ row datasets).
// Build on Windows:
//   nvcc -O3 -shared src/deepxgboost/_core_cuda.cu -o src/deepxgboost/_core_cuda.dll
// Build on Linux:
//   nvcc -O3 -shared -Xcompiler -fPIC src/deepxgboost/_core_cuda.cu -o src/deepxgboost/_core_cuda.so

#include <cstdint>
#include <cuda_runtime.h>

#ifdef _WIN32
#define DXGB_CUDA_API extern "C" __declspec(dllexport)
#else
#define DXGB_CUDA_API extern "C" __attribute__((visibility("default")))
#endif

constexpr uint8_t NAN_BIN = 255;

__global__ void build_hist_kernel(
    const uint8_t* __restrict__ X_q,
    const int32_t* __restrict__ row_idx,
    const float* __restrict__ grad,
    const float* __restrict__ hess,
    const int32_t* __restrict__ hist_offsets,
    int32_t n_sub,
    int32_t n_features,
    int32_t total_bins,
    double* __restrict__ out_G,
    double* __restrict__ out_H,
    double* __restrict__ out_G_nan,
    double* __restrict__ out_H_nan
) {
    int32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_sub) return;
    int32_t row = row_idx[p];
    double g = static_cast<double>(grad[row]);
    double h = static_cast<double>(hess[row]);
    const uint8_t* x_row = X_q + static_cast<size_t>(row) * n_features;

    for (int32_t f = 0; f < n_features; ++f) {
        int32_t off = hist_offsets[f];
        if (hist_offsets[f + 1] == off) continue;
        uint8_t b = x_row[f];
        if (b == NAN_BIN) {
            atomicAdd(&out_G_nan[f], g);
            atomicAdd(&out_H_nan[f], h);
        } else {
            atomicAdd(&out_G[off + b], g);
            atomicAdd(&out_H[off + b], h);
        }
    }
}

DXGB_CUDA_API int32_t cuda_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}
