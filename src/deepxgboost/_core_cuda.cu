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
#define __device__
#define __shared__
#define __restrict__
struct dim3 { int x, y, z; };
extern dim3 blockIdx, blockDim, threadIdx, gridDim;
inline void __syncthreads() {}
inline double atomicAdd(double* addr, double val) { return *addr += val; }
inline int32_t atomicAdd(int32_t* addr, int32_t val) { int32_t old = *addr; *addr += val; return old; }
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
    int32_t* d_row_idx_tmp = nullptr;
    float* d_grad = nullptr;
    float* d_hess = nullptr;
    int32_t* d_hist_offsets = nullptr;
    double* d_G = nullptr;
    double* d_H = nullptr;
    double* d_G_nan = nullptr;
    double* d_H_nan = nullptr;
    double* d_feat_gain = nullptr;
    int32_t* d_feat_bin = nullptr;
    uint8_t* d_feat_dl = nullptr;
    int32_t* d_part_cnt = nullptr;  // [2]: left_cnt, right_cnt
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
        cudaMalloc(&ctx->d_row_idx_tmp, static_cast<size_t>(n_samples) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_grad, static_cast<size_t>(n_samples) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_hess, static_cast<size_t>(n_samples) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_hist_offsets, static_cast<size_t>(n_features + 1) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_G, static_cast<size_t>(total_bins) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&ctx->d_H, static_cast<size_t>(total_bins) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&ctx->d_G_nan, static_cast<size_t>(n_features) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&ctx->d_H_nan, static_cast<size_t>(n_features) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&ctx->d_feat_gain, static_cast<size_t>(n_features) * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&ctx->d_feat_bin, static_cast<size_t>(n_features) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_feat_dl, static_cast<size_t>(n_features) * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_part_cnt, 2 * sizeof(int32_t)) != cudaSuccess) {
        cudaFree(ctx->d_X_q);
        cudaFree(ctx->d_row_idx);
        cudaFree(ctx->d_row_idx_tmp);
        cudaFree(ctx->d_grad);
        cudaFree(ctx->d_hess);
        cudaFree(ctx->d_hist_offsets);
        cudaFree(ctx->d_G);
        cudaFree(ctx->d_H);
        cudaFree(ctx->d_G_nan);
        cudaFree(ctx->d_H_nan);
        cudaFree(ctx->d_feat_gain);
        cudaFree(ctx->d_feat_bin);
        cudaFree(ctx->d_feat_dl);
        cudaFree(ctx->d_part_cnt);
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
    cudaFree(ctx->d_row_idx_tmp);
    cudaFree(ctx->d_grad);
    cudaFree(ctx->d_hess);
    cudaFree(ctx->d_hist_offsets);
    cudaFree(ctx->d_G);
    cudaFree(ctx->d_H);
    cudaFree(ctx->d_G_nan);
    cudaFree(ctx->d_H_nan);
    cudaFree(ctx->d_feat_gain);
    cudaFree(ctx->d_feat_bin);
    cudaFree(ctx->d_feat_dl);
    cudaFree(ctx->d_part_cnt);
    delete ctx;
}

// ============================================================================
// GPU-Side Split Search + GPU-Side Node Partitioning (Zero CPU Round-Trips)
// ============================================================================
__device__ inline double d_calc_score(double G, double H, double reg_lambda, double reg_alpha) {
    double a = (G >= 0.0) ? G : -G;
    if (a <= reg_alpha) return 0.0;
    double sg = a - reg_alpha;
    return (sg * sg) / (H + reg_lambda);
}

__global__ void find_best_split_kernel(
    const double* __restrict__ G,
    const double* __restrict__ H,
    const double* __restrict__ G_nan,
    const double* __restrict__ H_nan,
    const int32_t* __restrict__ hist_offsets,
    int32_t n_features,
    double G_tot,
    double H_tot,
    double min_child_weight,
    double reg_lambda,
    double reg_alpha,
    double gamma,
    double* __restrict__ out_gain,
    int32_t* __restrict__ out_bin,
    uint8_t* __restrict__ out_dl
) {
    int32_t f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= n_features) return;

    int32_t off = hist_offsets[f];
    int32_t n_bins = hist_offsets[f + 1] - off;
    double best_gain = gamma;
    int32_t best_bin = -1;
    uint8_t best_dl = 1;

    if (n_bins >= 2) {
        double base_s = d_calc_score(G_tot, H_tot, reg_lambda, reg_alpha);
        double gn = G_nan[f], hn = H_nan[f];
        bool has_nan = hn > 0.0;
        double GL = 0.0, HL = 0.0;
        for (int32_t b = 0; b < n_bins - 1; ++b) {
            GL += G[off + b];
            HL += H[off + b];
            double hr_r = H_tot - HL;
            if (HL >= min_child_weight && hr_r >= min_child_weight) {
                double gr_r = G_tot - GL;
                double gain_r = 0.5 * (d_calc_score(GL, HL, reg_lambda, reg_alpha) +
                                       d_calc_score(gr_r, hr_r, reg_lambda, reg_alpha) - base_s);
                if (gain_r > best_gain) {
                    best_gain = gain_r; best_bin = b; best_dl = 0;
                }
            }
            if (has_nan) {
                double hl_l = HL + hn, hr_l = H_tot - hl_l;
                if (hl_l >= min_child_weight && hr_l >= min_child_weight) {
                    double gl_l = GL + gn, gr_l = G_tot - gl_l;
                    double gain_l = 0.5 * (d_calc_score(gl_l, hl_l, reg_lambda, reg_alpha) +
                                           d_calc_score(gr_l, hr_l, reg_lambda, reg_alpha) - base_s);
                    if (gain_l > best_gain) {
                        best_gain = gain_l; best_bin = b; best_dl = 1;
                    }
                }
            }
        }
    }
    out_gain[f] = best_gain;
    out_bin[f] = best_bin;
    out_dl[f] = best_dl;
}

__global__ void partition_node_kernel(
    const uint8_t* __restrict__ X_q,
    const int32_t* __restrict__ row_idx_in,
    int32_t count,
    int32_t n_features,
    int32_t best_feat,
    int32_t best_bin,
    uint8_t best_dl,
    int32_t* __restrict__ row_idx_out,
    int32_t* __restrict__ part_cnt
) {
    int32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count) return;
    int32_t row = row_idx_in[p];
    uint8_t b = X_q[static_cast<size_t>(row) * n_features + best_feat];
    bool go_left = (b == NAN_BIN) ? (best_dl != 0) : (static_cast<int32_t>(b) <= best_bin);
    if (go_left) {
        int32_t pos = atomicAdd(&part_cnt[0], 1);
        row_idx_out[pos] = row;
    } else {
        int32_t pos = atomicAdd(&part_cnt[1], 1);
        row_idx_out[count - 1 - pos] = row;
    }
}

DXGB_CUDA_API int32_t cuda_find_split_and_partition(
    void* handle,
    int32_t count,
    double G_tot,
    double H_tot,
    double min_child_weight,
    double reg_lambda,
    double reg_alpha,
    double gamma,
    int32_t* out_best_feat,
    int32_t* out_best_bin,
    uint8_t* out_best_dl,
    double* out_best_gain,
    int32_t* out_left_cnt
) {
    if (handle == nullptr || count < 2) return -1;
    auto* ctx = static_cast<CudaHistCtx*>(handle);
#ifndef __INTELLISENSE__
    int32_t f_block = 64;
    int32_t f_grid = (ctx->n_features + f_block - 1) / f_block;
    find_best_split_kernel<<<f_grid, f_block>>>(
        ctx->d_G, ctx->d_H, ctx->d_G_nan, ctx->d_H_nan, ctx->d_hist_offsets,
        ctx->n_features, G_tot, H_tot, min_child_weight, reg_lambda, reg_alpha, gamma,
        ctx->d_feat_gain, ctx->d_feat_bin, ctx->d_feat_dl
    );
    if (cudaDeviceSynchronize() != cudaSuccess) return -2;
#endif
    double h_gain[1024];
    int32_t h_bin[1024];
    uint8_t h_dl[1024];
    int32_t nf = (ctx->n_features < 1024) ? ctx->n_features : 1024;
    cudaMemcpy(h_gain, ctx->d_feat_gain, static_cast<size_t>(nf) * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bin, ctx->d_feat_bin, static_cast<size_t>(nf) * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dl, ctx->d_feat_dl, static_cast<size_t>(nf) * sizeof(uint8_t), cudaMemcpyDeviceToHost);

    double best_g = gamma;
    int32_t best_f = -1, best_b = -1;
    uint8_t best_d = 1;
    for (int32_t f = 0; f < nf; ++f) {
        if (h_bin[f] >= 0 && h_gain[f] > best_g) {
            best_g = h_gain[f]; best_f = f; best_b = h_bin[f]; best_d = h_dl[f];
        }
    }
    *out_best_feat = best_f;
    *out_best_bin = best_b;
    *out_best_dl = best_d;
    *out_best_gain = best_g;
    *out_left_cnt = 0;
    if (best_f < 0) return 0;

    cudaMemset(ctx->d_part_cnt, 0, 2 * sizeof(int32_t));
#ifndef __INTELLISENSE__
    constexpr int32_t PBLOCK = 256;
    int32_t pgrid = (count + PBLOCK - 1) / PBLOCK;
    partition_node_kernel<<<pgrid, PBLOCK>>>(
        ctx->d_X_q, ctx->d_row_idx, count, ctx->n_features,
        best_f, best_b, best_d, ctx->d_row_idx_tmp, ctx->d_part_cnt
    );
    if (cudaDeviceSynchronize() != cudaSuccess) return -3;
#endif
    int32_t h_cnt[2] = {0, 0};
    cudaMemcpy(h_cnt, ctx->d_part_cnt, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    *out_left_cnt = h_cnt[0];
    // Swap device row_idx buffers for next depth
    int32_t* tmp = ctx->d_row_idx;
    ctx->d_row_idx = ctx->d_row_idx_tmp;
    ctx->d_row_idx_tmp = tmp;
    return 0;
}
