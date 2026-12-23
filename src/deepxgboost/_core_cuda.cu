// CUDA 12/13 GPU Histogram Engine for DEEPXGBoost (1M+ row datasets).
// Build on Linux/WSL:
//   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC src/deepxgboost/_core_cuda.cu -o src/deepxgboost/_core_cuda.so
// Build on Windows (requires MSVC cl.exe):
//   nvcc -O3 -arch=sm_75 -shared src/deepxgboost/_core_cuda.cu -o src/deepxgboost/_core_cuda.dll

#include <cstdint>
#ifndef __INTELLISENSE__
#include <cuda_runtime.h>
#else
// IDE IntelliSense stubs only (never seen by nvcc).
#define __global__
#define __shared__
#define __restrict__
struct dim3 { int x, y, z; };
extern dim3 blockIdx, blockDim, threadIdx, gridDim;
inline void __syncthreads() {}
inline double atomicAdd(double* addr, double val) { return *addr += val; }
enum cudaError_t { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
inline cudaError_t cudaGetDeviceCount(int*) { return cudaSuccess; }
template <typename T> inline cudaError_t cudaMalloc(T**, size_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { return cudaSuccess; }
inline cudaError_t cudaMemset(void*, int, size_t) { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
#endif

#ifdef _WIN32
#define DXGB_CUDA_API extern "C" __declspec(dllexport)
#else
#define DXGB_CUDA_API extern "C" __attribute__((visibility("default")))
#endif

constexpr uint8_t NAN_BIN = 255;

struct CudaHistCtx {
    uint8_t* d_X_q = nullptr;
    int32_t* d_row_idx = nullptr;
    float* d_grad = nullptr;
    float* d_hess = nullptr;
    int32_t* d_hist_offsets = nullptr;
    double* d_G = nullptr;
    double* d_H = nullptr;
    double* d_G_nan = nullptr;
    double* d_H_nan = nullptr;
    int32_t n_samples = 0;
    int32_t n_features = 0;
    int32_t total_bins = 0;
};

__global__ void build_hist_kernel_shared(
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
    extern __shared__ double smem[];
    double* s_G = smem;
    double* s_H = s_G + total_bins;
    double* s_G_nan = s_H + total_bins;
    double* s_H_nan = s_G_nan + n_features;

    for (int32_t i = threadIdx.x; i < total_bins; i += blockDim.x) {
        s_G[i] = 0.0;
        s_H[i] = 0.0;
    }
    for (int32_t f = threadIdx.x; f < n_features; f += blockDim.x) {
        s_G_nan[f] = 0.0;
        s_H_nan[f] = 0.0;
    }
    __syncthreads();

    int32_t stride = gridDim.x * blockDim.x;
    for (int32_t p = blockIdx.x * blockDim.x + threadIdx.x; p < n_sub; p += stride) {
        int32_t row = row_idx[p];
        double g = static_cast<double>(grad[row]);
        double h = static_cast<double>(hess[row]);
        const uint8_t* x_row = X_q + static_cast<size_t>(row) * n_features;
        for (int32_t f = 0; f < n_features; ++f) {
            int32_t off = hist_offsets[f];
            if (hist_offsets[f + 1] == off) continue;
            uint8_t b = x_row[f];
            if (b == NAN_BIN) {
                atomicAdd(&s_G_nan[f], g);
                atomicAdd(&s_H_nan[f], h);
            } else {
                atomicAdd(&s_G[off + b], g);
                atomicAdd(&s_H[off + b], h);
            }
        }
    }
    __syncthreads();

    for (int32_t i = threadIdx.x; i < total_bins; i += blockDim.x) {
        if (s_G[i] != 0.0) atomicAdd(&out_G[i], s_G[i]);
        if (s_H[i] != 0.0) atomicAdd(&out_H[i], s_H[i]);
    }
    for (int32_t f = threadIdx.x; f < n_features; f += blockDim.x) {
        if (s_G_nan[f] != 0.0) atomicAdd(&out_G_nan[f], s_G_nan[f]);
        if (s_H_nan[f] != 0.0) atomicAdd(&out_H_nan[f], s_H_nan[f]);
    }
}

__global__ void build_hist_kernel(
    const uint8_t* __restrict__ X_q,
    const int32_t* __restrict__ row_idx,
    const float* __restrict__ grad,
    const float* __restrict__ hess,
    const int32_t* __restrict__ hist_offsets,
    int32_t n_sub,
    int32_t n_features,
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

DXGB_CUDA_API void* cuda_create_ctx(
    const uint8_t* h_X_q,
    int32_t n_samples,
    int32_t n_features,
    const int32_t* h_hist_offsets,
    int32_t total_bins
) {
    if (cuda_device_count() <= 0) return nullptr;
    auto* ctx = new CudaHistCtx();
    ctx->n_samples = n_samples;
    ctx->n_features = n_features;
    ctx->total_bins = total_bins;

    size_t x_bytes = static_cast<size_t>(n_samples) * n_features * sizeof(uint8_t);
    if (cudaMalloc(&ctx->d_X_q, x_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_row_idx, static_cast<size_t>(n_samples) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_grad, static_cast<size_t>(n_samples) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_hess, static_cast<size_t>(n_samples) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_hist_offsets, static_cast<size_t>(n_features + 1) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_G, static_cast<size_t>(total_bins) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&ctx->d_H, static_cast<size_t>(total_bins) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&ctx->d_G_nan, static_cast<size_t>(n_features) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&ctx->d_H_nan, static_cast<size_t>(n_features) * sizeof(double)) != cudaSuccess) {
        cudaFree(ctx->d_X_q);
        cudaFree(ctx->d_row_idx);
        cudaFree(ctx->d_grad);
        cudaFree(ctx->d_hess);
        cudaFree(ctx->d_hist_offsets);
        cudaFree(ctx->d_G);
        cudaFree(ctx->d_H);
        cudaFree(ctx->d_G_nan);
        cudaFree(ctx->d_H_nan);
        delete ctx;
        return nullptr;
    }

    cudaMemcpy(ctx->d_X_q, h_X_q, x_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_hist_offsets, h_hist_offsets, static_cast<size_t>(n_features + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    return ctx;
}

DXGB_CUDA_API int32_t cuda_update_grad_hess(
    void* handle,
    const float* h_grad,
    const float* h_hess
) {
    if (handle == nullptr || h_grad == nullptr || h_hess == nullptr) return -1;
    auto* ctx = static_cast<CudaHistCtx*>(handle);
    if (cudaMemcpy(ctx->d_grad, h_grad, static_cast<size_t>(ctx->n_samples) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ctx->d_hess, h_hess, static_cast<size_t>(ctx->n_samples) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return -2;
    }
    return 0;
}

DXGB_CUDA_API int32_t cuda_build_hist(
    void* handle,
    const int32_t* h_row_idx,
    int32_t n_sub,
    const float* h_grad,   // nullable: if nullptr, reuses device grad/hess from cuda_update_grad_hess
    const float* h_hess,   // nullable
    double* h_out_G,
    double* h_out_H,
    double* h_out_G_nan,
    double* h_out_H_nan
) {
    if (handle == nullptr) return -1;
    auto* ctx = static_cast<CudaHistCtx*>(handle);

    cudaMemcpy(ctx->d_row_idx, h_row_idx, static_cast<size_t>(n_sub) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (h_grad != nullptr && h_hess != nullptr) {
        cudaMemcpy(ctx->d_grad, h_grad, static_cast<size_t>(ctx->n_samples) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(ctx->d_hess, h_hess, static_cast<size_t>(ctx->n_samples) * sizeof(float), cudaMemcpyHostToDevice);
    }

    cudaMemset(ctx->d_G, 0, static_cast<size_t>(ctx->total_bins) * sizeof(double));
    cudaMemset(ctx->d_H, 0, static_cast<size_t>(ctx->total_bins) * sizeof(double));
    cudaMemset(ctx->d_G_nan, 0, static_cast<size_t>(ctx->n_features) * sizeof(double));
    cudaMemset(ctx->d_H_nan, 0, static_cast<size_t>(ctx->n_features) * sizeof(double));

    constexpr int32_t BLOCK = 256;
    size_t shmem_bytes = static_cast<size_t>(2 * ctx->total_bins + 2 * ctx->n_features) * sizeof(double);
#ifndef __INTELLISENSE__
    if (shmem_bytes <= 40960) {
        int32_t grid = (n_sub + BLOCK - 1) / BLOCK;
        if (grid > 128) grid = 128;
        build_hist_kernel_shared<<<grid, BLOCK, shmem_bytes>>>(
            ctx->d_X_q, ctx->d_row_idx, ctx->d_grad, ctx->d_hess, ctx->d_hist_offsets,
            n_sub, ctx->n_features, ctx->total_bins, ctx->d_G, ctx->d_H, ctx->d_G_nan, ctx->d_H_nan
        );
    } else {
        int32_t grid = (n_sub + BLOCK - 1) / BLOCK;
        build_hist_kernel<<<grid, BLOCK>>>(
            ctx->d_X_q, ctx->d_row_idx, ctx->d_grad, ctx->d_hess, ctx->d_hist_offsets,
            n_sub, ctx->n_features, ctx->d_G, ctx->d_H, ctx->d_G_nan, ctx->d_H_nan
        );
    }
#else
    (void)BLOCK;
    (void)shmem_bytes;
#endif
    if (cudaDeviceSynchronize() != cudaSuccess) return -2;

    cudaMemcpy(h_out_G, ctx->d_G, static_cast<size_t>(ctx->total_bins) * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_H, ctx->d_H, static_cast<size_t>(ctx->total_bins) * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_G_nan, ctx->d_G_nan, static_cast<size_t>(ctx->n_features) * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_H_nan, ctx->d_H_nan, static_cast<size_t>(ctx->n_features) * sizeof(double), cudaMemcpyDeviceToHost);
    return 0;
}

DXGB_CUDA_API void cuda_destroy_ctx(void* handle) {
    if (handle == nullptr) return;
    auto* ctx = static_cast<CudaHistCtx*>(handle);
    cudaFree(ctx->d_X_q);
    cudaFree(ctx->d_row_idx);
    cudaFree(ctx->d_grad);
    cudaFree(ctx->d_hess);
    cudaFree(ctx->d_hist_offsets);
    cudaFree(ctx->d_G);
    cudaFree(ctx->d_H);
    cudaFree(ctx->d_G_nan);
    cudaFree(ctx->d_H_nan);
    delete ctx;
}
