// Full C++17 DEEPXGBoost Engine:
//   - Feature quantization (quantize_features_cpp)
//   - Built-in 2nd-order objectives (HybridQuadLogCosh, MSE, BinaryLogLoss)
//   - Full boosting loop with subsampling, early stopping, histogram subtraction (fit_ensemble_cpp)
//   - Single-tree fit & predict (fit_hist_tree_cpp, predict_tree_cpp)
//   - Full ensemble batch inference (predict_ensemble_cpp)
// Zero external dependencies; exposes a flat extern "C" ABI for ctypes.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define DXGB_API extern "C" __declspec(dllexport)
// Minimal stub so setuptools/MSVC can link _core.*.pyd without Python.h; loaded via ctypes.CDLL
DXGB_API void* PyInit__core(void) { return nullptr; }
#else
#include <dlfcn.h>
#define DXGB_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr uint8_t NAN_BIN = 255;

thread_local int32_t g_grow_policy = 0;  // 0=depthwise, 1=symmetric, 2=lossguide
thread_local int32_t g_max_leaves = 31;

// Dynamic CUDA histogram runtime loader (zero compile-time CUDA dependency).
struct CudaRuntime {
    using FnCount = int32_t (*)();
    using FnCreate = void* (*)(const uint8_t*, int32_t, int32_t, const int32_t*, int32_t);
    using FnUpdateGH = int32_t (*)(void*, const float*, const float*);
    using FnBuild = int32_t (*)(void*, const int32_t*, int32_t, const float*, const float*, double*, double*, double*, double*);
    using FnDestroy = void (*)(void*);

    FnCount device_count = nullptr;
    FnCreate create_ctx = nullptr;
    FnUpdateGH update_grad_hess = nullptr;
    FnBuild build_hist = nullptr;
    FnDestroy destroy_ctx = nullptr;
    bool ready = false;

    CudaRuntime() {
#ifdef _WIN32
        HMODULE h = LoadLibraryA("_core_cuda.dll");
        if (h) {
            device_count = reinterpret_cast<FnCount>(GetProcAddress(h, "cuda_device_count"));
            create_ctx = reinterpret_cast<FnCreate>(GetProcAddress(h, "cuda_create_ctx"));
            update_grad_hess = reinterpret_cast<FnUpdateGH>(GetProcAddress(h, "cuda_update_grad_hess"));
            build_hist = reinterpret_cast<FnBuild>(GetProcAddress(h, "cuda_build_hist"));
            destroy_ctx = reinterpret_cast<FnDestroy>(GetProcAddress(h, "cuda_destroy_ctx"));
        }
#else
        void* h = dlopen("_core_cuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("./src/deepxgboost/_core_cuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            device_count = reinterpret_cast<FnCount>(dlsym(h, "cuda_device_count"));
            create_ctx = reinterpret_cast<FnCreate>(dlsym(h, "cuda_create_ctx"));
            update_grad_hess = reinterpret_cast<FnUpdateGH>(dlsym(h, "cuda_update_grad_hess"));
            build_hist = reinterpret_cast<FnBuild>(dlsym(h, "cuda_build_hist"));
            destroy_ctx = reinterpret_cast<FnDestroy>(dlsym(h, "cuda_destroy_ctx"));
        }
#endif
        ready = (device_count && create_ctx && build_hist && destroy_ctx && device_count() > 0);
    }

    bool available() const { return ready; }
};

CudaRuntime& global_cuda() {
    static CudaRuntime rt;
    return rt;
}

// Lightweight persistent C++17 ThreadPool (zero per-call thread spawn overhead)
class ThreadPool {
public:
    explicit ThreadPool(int32_t n_threads) {
        int32_t hw = static_cast<int32_t>(std::thread::hardware_concurrency());
        if (hw <= 0) hw = 4;
        n_threads_ = (n_threads > 0) ? std::min(n_threads, hw) : hw;
        if (n_threads_ < 1) n_threads_ = 1;
        workers_.reserve(n_threads_ - 1);
        for (int32_t t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    int32_t num_threads() const { return n_threads_; }

    void parallel_for(int32_t n_tasks, const std::function<void(int32_t)>& fn) {
        if (n_threads_ <= 1 || n_tasks <= 1) {
            for (int32_t i = 0; i < n_tasks; ++i) fn(i);
            return;
        }
        int32_t active = std::min(n_threads_, n_tasks);
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_fn_ = &fn;
            n_tasks_ = n_tasks;
            next_task_.store(0, std::memory_order_relaxed);
            active_workers_ = active - 1;
            remaining_ = active - 1;
            ++gen_;
        }
        cv_start_.notify_all();

        // Main thread participates as worker 0
        run_tasks();

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return remaining_ == 0; });
    }

private:
    void run_tasks() {
        while (true) {
            int32_t idx = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_tasks_) break;
            (*task_fn_)(idx);
        }
    }

    void worker_loop(int32_t tid) {
        uint64_t my_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, my_gen]() { return gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                if (tid > active_workers_) continue;
            }
            run_tasks();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int32_t n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    const std::function<void(int32_t)>* task_fn_ = nullptr;
    int32_t n_tasks_ = 0;
    std::atomic<int32_t> next_task_{0};
    int32_t active_workers_ = 0;
    int32_t remaining_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
};

inline ThreadPool& global_pool() {
    static ThreadPool pool(0);
    return pool;
}

inline double soft_threshold(double g, double reg_alpha) {
    if (reg_alpha <= 0.0) return g;
    if (g > reg_alpha) return g - reg_alpha;
    if (g < -reg_alpha) return g + reg_alpha;
    return 0.0;
}

inline double calc_score(double g, double h, double reg_lambda, double reg_alpha) {
    double ge = soft_threshold(g, reg_alpha);
    return (ge * ge) / (h + reg_lambda);
}

inline float calc_leaf_weight(double g, double h, double reg_lambda, double reg_alpha) {
    double ge = soft_threshold(g, reg_alpha);
    if (ge == 0.0) return 0.0f;
    return static_cast<float>(-ge / (h + reg_lambda));
}

inline void compute_grad_hess(
    int32_t obj_type,  // 0=quad_logcosh, 1=mse, 2=binary_logloss
    float alpha,
    float gamma_lc,
    const float* y,
    const float* preds,
    const float* sw,
    int32_t n_samples,
    float* grad,
    float* hess
) {
    if (obj_type == 1) {  // MSE
        for (int32_t i = 0; i < n_samples; ++i) {
            float g = preds[i] - y[i];
            float h = 1.0f;
            if (sw != nullptr) {
                float w = sw[i];
                g *= w;
                h *= w;
            }
            grad[i] = g;
            hess[i] = h;
        }
    } else if (obj_type == 2) {  // BinaryLogLoss
        for (int32_t i = 0; i < n_samples; ++i) {
            float z = std::max(-30.0f, std::min(30.0f, preds[i]));
            float p = 1.0f / (1.0f + std::exp(-z));
            float g = p - y[i];
            float h = std::max(p * (1.0f - p), 1e-6f);
            if (sw != nullptr) {
                float w = sw[i];
                g *= w;
                h *= w;
            }
            grad[i] = g;
            hess[i] = h;
        }
    } else {  // HybridQuadLogCosh
        float inv_g = 1.0f / gamma_lc;
        float oma = 1.0f - alpha;
        float oma_g = oma * gamma_lc;
        for (int32_t i = 0; i < n_samples; ++i) {
            float r = preds[i] - y[i];
            float th = std::tanh(r * inv_g);
            float g = alpha * r + oma_g * th;
            float h = alpha + oma * (1.0f - th * th);
            if (sw != nullptr) {
                float w = sw[i];
                g *= w;
                h *= w;
            }
            grad[i] = g;
            hess[i] = h;
        }
    }
}

inline double compute_eval_loss(const float* y, const float* raw_pred, int32_t n, int32_t is_binary) {
    double acc = 0.0;
    if (is_binary) {
        for (int32_t i = 0; i < n; ++i) {
            double z = std::max(-30.0, std::min(30.0, static_cast<double>(raw_pred[i])));
            double p = 1.0 / (1.0 + std::exp(-z));
            p = std::max(1e-7, std::min(1.0 - 1e-7, p));
            double yi = static_cast<double>(y[i]);
            acc += -(yi * std::log(p) + (1.0 - yi) * std::log(1.0 - p));
        }
        return acc / static_cast<double>(n);
    } else {
        for (int32_t i = 0; i < n; ++i) {
            double d = static_cast<double>(y[i]) - static_cast<double>(raw_pred[i]);
            acc += d * d;
        }
        return std::sqrt(acc / static_cast<double>(n));
    }
}

struct HistBuffer {
    std::vector<double> G;
    std::vector<double> H;
    std::vector<double> G_nan;
    std::vector<double> H_nan;
};

struct TreeBuilder {
    const uint8_t* X_q;
    const uint8_t* X_q_T = nullptr;  // optional feature-major [n_features, n_samples]
    int32_t n_samples;
    int32_t n_features;
    const float* grad;
    const float* hess;
    const float* bin_edges;
    const int32_t* bin_offsets;
    const int32_t* feat_indices;
    int32_t n_cand_feats;
    int32_t max_depth;
    double min_child_weight;
    double reg_lambda;
    double reg_alpha;
    double gamma;
    const int32_t* monotone_constraints = nullptr;  // nullable; size n_features (-1, 0, +1)
    int32_t split_mode = 0;  // 0 = exact histogram, 1 = ACOB pilot-accelerated large nodes
    void* cuda_ctx = nullptr;  // optional CudaHistCtx* from _core_cuda.so/.dll

    std::vector<int32_t> hist_offsets;
    int32_t total_bins = 0;
    std::vector<int32_t> idx;
    std::vector<int32_t> idx_tmp;

    int32_t* out_feature;
    float* out_threshold;
    int32_t* out_left;
    int32_t* out_right;
    float* out_value;
    uint8_t* out_default_left;
    float* out_gain;
    float* train_leaf_out;
    int32_t n_nodes = 0;

    void init_hist_layout() {
        hist_offsets.resize(n_cand_feats + 1);
        hist_offsets[0] = 0;
        for (int32_t cf = 0; cf < n_cand_feats; ++cf) {
            int32_t f = feat_indices[cf];
            int32_t n_e = bin_offsets[f + 1] - bin_offsets[f];
            int32_t n_bins = (n_e > 0) ? (n_e + 1) : 0;
            hist_offsets[cf + 1] = hist_offsets[cf] + n_bins;
        }
        total_bins = hist_offsets[n_cand_feats];
    }

    void build_hist(int32_t start, int32_t end, HistBuffer& hb) const {
        hb.G.assign(total_bins, 0.0);
        hb.H.assign(total_bins, 0.0);
        hb.G_nan.assign(n_cand_feats, 0.0);
        hb.H_nan.assign(n_cand_feats, 0.0);

        int32_t count = end - start;
        if (cuda_ctx != nullptr && count >= 16384 && n_cand_feats == n_features) {
            const float* g_ptr = (global_cuda().update_grad_hess != nullptr) ? nullptr : grad;
            const float* h_ptr = (global_cuda().update_grad_hess != nullptr) ? nullptr : hess;
            if (global_cuda().build_hist(
                    cuda_ctx, idx.data() + start, count, g_ptr, h_ptr,
                    hb.G.data(), hb.H.data(), hb.G_nan.data(), hb.H_nan.data()) == 0) {
                return;
            }
        }
        ThreadPool& pool = global_pool();
        int32_t n_thr = pool.num_threads();

        // Phase 1 fast path A: Feature-major parallel-over-features (zero thread-local merge!)
        if (X_q_T != nullptr && n_thr > 1 && n_cand_feats >= 8 && count >= 512) {
            pool.parallel_for(n_cand_feats, [&](int32_t cf) {
                int32_t off = hist_offsets[cf];
                if (hist_offsets[cf + 1] == off) return;
                const uint8_t* col = X_q_T + static_cast<size_t>(feat_indices[cf]) * n_samples;
                double* g_dst = hb.G.data() + off;
                double* h_dst = hb.H.data() + off;
                double gn = 0.0, hn = 0.0;
                for (int32_t p = start; p < end; ++p) {
                    int32_t row = idx[p];
                    double g = static_cast<double>(grad[row]);
                    double h = static_cast<double>(hess[row]);
                    uint8_t b = col[row];
                    if (b == NAN_BIN) {
                        gn += g;
                        hn += h;
                    } else {
                        g_dst[b] += g;
                        h_dst[b] += h;
                    }
                }
                hb.G_nan[cf] = gn;
                hb.H_nan[cf] = hn;
            });
            return;
        }

        // Phase 1 fast path B: Row-chunked parallel with compact float32 thread-local histograms
        if (n_thr > 1 && count >= 4096) {
            int32_t n_chunks = std::min(n_thr, (count + 2047) / 2048);
            std::vector<std::vector<float>> lG(n_chunks), lH(n_chunks), lGn(n_chunks), lHn(n_chunks);
            int32_t chunk_sz = (count + n_chunks - 1) / n_chunks;

            pool.parallel_for(n_chunks, [&](int32_t c) {
                int32_t cs = start + c * chunk_sz;
                int32_t ce = std::min(end, cs + chunk_sz);
                lG[c].assign(total_bins, 0.0f);
                lH[c].assign(total_bins, 0.0f);
                lGn[c].assign(n_cand_feats, 0.0f);
                lHn[c].assign(n_cand_feats, 0.0f);
                float* g_loc = lG[c].data();
                float* h_loc = lH[c].data();
                if (X_q_T != nullptr) {
                    for (int32_t cf = 0; cf < n_cand_feats; ++cf) {
                        int32_t off = hist_offsets[cf];
                        if (hist_offsets[cf + 1] == off) continue;
                        const uint8_t* col = X_q_T + static_cast<size_t>(feat_indices[cf]) * n_samples;
                        float* gd = g_loc + off;
                        float* hd = h_loc + off;
                        float gn = 0.0f, hn = 0.0f;
                        for (int32_t p = cs; p < ce; ++p) {
                            int32_t row = idx[p];
                            uint8_t b = col[row];
                            if (b == NAN_BIN) {
                                gn += grad[row];
                                hn += hess[row];
                            } else {
                                gd[b] += grad[row];
                                hd[b] += hess[row];
                            }
                        }
                        lGn[c][cf] = gn;
                        lHn[c][cf] = hn;
                    }
                } else {
                    for (int32_t p = cs; p < ce; ++p) {
                        int32_t row = idx[p];
                        float g = grad[row];
                        float h = hess[row];
                        const uint8_t* x_row = X_q + static_cast<size_t>(row) * n_features;
                        for (int32_t cf = 0; cf < n_cand_feats; ++cf) {
                            int32_t off = hist_offsets[cf];
                            if (hist_offsets[cf + 1] == off) continue;
                            uint8_t b = x_row[feat_indices[cf]];
                            if (b == NAN_BIN) {
                                lGn[c][cf] += g;
                                lHn[c][cf] += h;
                            } else {
                                g_loc[off + b] += g;
                                h_loc[off + b] += h;
                            }
                        }
                    }
                }
            });

            for (int32_t c = 0; c < n_chunks; ++c) {
                for (int32_t i = 0; i < total_bins; ++i) {
                    hb.G[i] += static_cast<double>(lG[c][i]);
                    hb.H[i] += static_cast<double>(lH[c][i]);
                }
                for (int32_t cf = 0; cf < n_cand_feats; ++cf) {
                    hb.G_nan[cf] += static_cast<double>(lGn[c][cf]);
                    hb.H_nan[cf] += static_cast<double>(lHn[c][cf]);
                }
            }
            return;
        }

        for (int32_t p = start; p < end; ++p) {
            int32_t row = idx[p];
            double g = static_cast<double>(grad[row]);
            double h = static_cast<double>(hess[row]);
            const uint8_t* x_row = X_q + static_cast<size_t>(row) * n_features;
            for (int32_t cf = 0; cf < n_cand_feats; ++cf) {
                int32_t off = hist_offsets[cf];
                if (hist_offsets[cf + 1] == off) continue;
                uint8_t b = x_row[feat_indices[cf]];
                if (b == NAN_BIN) {
                    hb.G_nan[cf] += g;
                    hb.H_nan[cf] += h;
                } else {
                    hb.G[off + b] += g;
                    hb.H[off + b] += h;
                }
            }
        }
    }

    void build_hist_pilot(int32_t start, int32_t end, int32_t stride, HistBuffer& hb) const {
        hb.G.assign(total_bins, 0.0);
        hb.H.assign(total_bins, 0.0);
        hb.G_nan.assign(n_cand_feats, 0.0);
        hb.H_nan.assign(n_cand_feats, 0.0);
        const double scale = static_cast<double>(stride);
        for (int32_t p = start; p < end; p += stride) {
            int32_t row = idx[p];
            double g = static_cast<double>(grad[row]) * scale;
            double h = static_cast<double>(hess[row]) * scale;
            const uint8_t* x_row = X_q + static_cast<size_t>(row) * n_features;
            for (int32_t cf = 0; cf < n_cand_feats; ++cf) {
                int32_t off = hist_offsets[cf];
                if (hist_offsets[cf + 1] == off) continue;
                uint8_t b = x_row[feat_indices[cf]];
                if (b == NAN_BIN) {
                    hb.G_nan[cf] += g;
                    hb.H_nan[cf] += h;
                } else {
                    hb.G[off + b] += g;
                    hb.H[off + b] += h;
                }
            }
        }
    }

    void subtract_hist(const HistBuffer& parent, const HistBuffer& child, HistBuffer& out) const {
        out.G.resize(total_bins);
        out.H.resize(total_bins);
        out.G_nan.resize(n_cand_feats);
        out.H_nan.resize(n_cand_feats);
        for (int32_t i = 0; i < total_bins; ++i) {
            out.G[i] = parent.G[i] - child.G[i];
            out.H[i] = parent.H[i] - child.H[i];
        }
        for (int32_t cf = 0; cf < n_cand_feats; ++cf) {
            out.G_nan[cf] = parent.G_nan[cf] - child.G_nan[cf];
            out.H_nan[cf] = parent.H_nan[cf] - child.H_nan[cf];
        }
    }

    int32_t build_node(
        int32_t start,
        int32_t end,
        int32_t depth,
        HistBuffer* hists,
        double G_tot,
        double H_tot,
        float lower_bound = -std::numeric_limits<float>::infinity(),
        float upper_bound = std::numeric_limits<float>::infinity()
    ) {
        int32_t node_id = n_nodes++;
        out_feature[node_id] = -1;
        out_threshold[node_id] = 0.0f;
        out_left[node_id] = -1;
        out_right[node_id] = -1;
        out_default_left[node_id] = 1;
        out_gain[node_id] = 0.0f;

        float leaf_val = calc_leaf_weight(G_tot, H_tot, reg_lambda, reg_alpha);
        if (leaf_val < lower_bound) leaf_val = lower_bound;
        if (leaf_val > upper_bound) leaf_val = upper_bound;
        out_value[node_id] = leaf_val;

        int32_t count = end - start;
        if (depth >= max_depth || count < 2 || H_tot < 2.0 * min_child_weight) {
            if (train_leaf_out != nullptr) {
                for (int32_t p = start; p < end; ++p) {
                    train_leaf_out[idx[p]] = leaf_val;
                }
            }
            return node_id;
        }

        HistBuffer local_hist;
        if (hists == nullptr) {
            if (split_mode == 1 && count >= 8192) {
                int32_t stride = std::max(2, count / 4096);
                build_hist_pilot(start, end, stride, local_hist);
            } else {
                build_hist(start, end, local_hist);
            }
            hists = &local_hist;
        }

        double base_score = calc_score(G_tot, H_tot, reg_lambda, reg_alpha);
        double best_gain = gamma;
        int32_t best_feat = -1;
        int32_t best_bin = -1;
        uint8_t best_def_left = 1;
        double best_G_l = 0.0, best_H_l = 0.0, best_G_r = 0.0, best_H_r = 0.0;

        for (int32_t cf = 0; cf < n_cand_feats; ++cf) {
            int32_t off = hist_offsets[cf];
            int32_t n_bins = hist_offsets[cf + 1] - off;
            if (n_bins < 2) continue;

            double G_nan = hists->G_nan[cf];
            double H_nan = hists->H_nan[cf];
            bool has_nan = H_nan > 0.0;
            double G_fin_tot = G_tot - G_nan;
            double H_fin_tot = H_tot - H_nan;

            double GL_fin = 0.0;
            double HL_fin = 0.0;
            int32_t f = feat_indices[cf];
            int32_t mc = (monotone_constraints != nullptr) ? monotone_constraints[f] : 0;

            for (int32_t b = 0; b < n_bins - 1; ++b) {
                GL_fin += hists->G[off + b];
                HL_fin += hists->H[off + b];
                double GR_fin = G_fin_tot - GL_fin;
                double HR_fin = H_fin_tot - HL_fin;

                double HL_r = HL_fin;
                double HR_r = HR_fin + H_nan;
                if (HL_r >= min_child_weight && HR_r >= min_child_weight) {
                    double gl_r = GL_fin;
                    double gr_r = GR_fin + G_nan;
                    bool ok_mc = true;
                    if (mc != 0) {
                        float wl = calc_leaf_weight(gl_r, HL_r, reg_lambda, reg_alpha);
                        float wr = calc_leaf_weight(gr_r, HR_r, reg_lambda, reg_alpha);
                        if ((mc > 0 && wl > wr) || (mc < 0 && wl < wr)) ok_mc = false;
                    }
                    if (ok_mc) {
                        double gain_r = 0.5 * (calc_score(gl_r, HL_r, reg_lambda, reg_alpha) +
                                               calc_score(gr_r, HR_r, reg_lambda, reg_alpha) - base_score);
                        if (gain_r > best_gain) {
                            best_gain = gain_r;
                            best_feat = f;
                            best_bin = b;
                            best_def_left = 0;
                            best_G_l = gl_r; best_H_l = HL_r;
                            best_G_r = gr_r; best_H_r = HR_r;
                        }
                    }
                }

                if (has_nan) {
                    double HL_l = HL_fin + H_nan;
                    double HR_l = HR_fin;
                    if (HL_l >= min_child_weight && HR_l >= min_child_weight) {
                        double gl_l = GL_fin + G_nan;
                        double gr_l = GR_fin;
                        bool ok_mc = true;
                        if (mc != 0) {
                            float wl = calc_leaf_weight(gl_l, HL_l, reg_lambda, reg_alpha);
                            float wr = calc_leaf_weight(gr_l, HR_l, reg_lambda, reg_alpha);
                            if ((mc > 0 && wl > wr) || (mc < 0 && wl < wr)) ok_mc = false;
                        }
                        if (ok_mc) {
                            double gain_l = 0.5 * (calc_score(gl_l, HL_l, reg_lambda, reg_alpha) +
                                                   calc_score(gr_l, HR_l, reg_lambda, reg_alpha) - base_score);
                            if (gain_l > best_gain) {
                                best_gain = gain_l;
                                best_feat = f;
                                best_bin = b;
                                best_def_left = 1;
                                best_G_l = gl_l; best_H_l = HL_l;
                                best_G_r = gr_l; best_H_r = HR_l;
                            }
                        }
                    }
                }
            }
        }

        if (best_feat == -1) {
            if (train_leaf_out != nullptr) {
                for (int32_t p = start; p < end; ++p) {
                    train_leaf_out[idx[p]] = leaf_val;
                }
            }
            return node_id;
        }

        int32_t mid = start;
        ThreadPool& pool = global_pool();
        if (pool.num_threads() > 1 && count >= 16384) {
            if (static_cast<int32_t>(idx_tmp.size()) < n_samples) idx_tmp.resize(n_samples);
            int32_t n_chunks = std::min(pool.num_threads(), (count + 4095) / 4096);
            int32_t chunk_sz = (count + n_chunks - 1) / n_chunks;
            std::vector<int32_t> l_counts(n_chunks, 0);
            std::vector<int32_t> r_counts(n_chunks, 0);

            pool.parallel_for(n_chunks, [&](int32_t c) {
                int32_t cs = start + c * chunk_sz;
                int32_t ce = std::min(end, cs + chunk_sz);
                int32_t lc = 0;
                for (int32_t p = cs; p < ce; ++p) {
                    uint8_t b = X_q[static_cast<size_t>(idx[p]) * n_features + best_feat];
                    bool go_left = (b == NAN_BIN) ? (best_def_left == 1) : (b <= best_bin);
                    lc += go_left ? 1 : 0;
                }
                l_counts[c] = lc;
                r_counts[c] = (ce - cs) - lc;
            });

            std::vector<int32_t> l_off(n_chunks), r_off(n_chunks);
            int32_t cur_l = start;
            for (int32_t c = 0; c < n_chunks; ++c) {
                l_off[c] = cur_l;
                cur_l += l_counts[c];
            }
            mid = cur_l;
            int32_t cur_r = mid;
            for (int32_t c = 0; c < n_chunks; ++c) {
                r_off[c] = cur_r;
                cur_r += r_counts[c];
            }

            pool.parallel_for(n_chunks, [&](int32_t c) {
                int32_t cs = start + c * chunk_sz;
                int32_t ce = std::min(end, cs + chunk_sz);
                int32_t lp = l_off[c];
                int32_t rp = r_off[c];
                for (int32_t p = cs; p < ce; ++p) {
                    int32_t row = idx[p];
                    uint8_t b = X_q[static_cast<size_t>(row) * n_features + best_feat];
                    bool go_left = (b == NAN_BIN) ? (best_def_left == 1) : (b <= best_bin);
                    if (go_left) idx_tmp[lp++] = row;
                    else idx_tmp[rp++] = row;
                }
            });
            std::memcpy(idx.data() + start, idx_tmp.data() + start, static_cast<size_t>(count) * sizeof(int32_t));
        } else {
            for (int32_t p = start; p < end; ++p) {
                int32_t row = idx[p];
                uint8_t b = X_q[static_cast<size_t>(row) * n_features + best_feat];
                bool go_left = (b == NAN_BIN) ? (best_def_left == 1) : (b <= best_bin);
                if (go_left) {
                    std::swap(idx[mid], idx[p]);
                    ++mid;
                }
            }
        }

        if (mid == start || mid == end) {
            if (train_leaf_out != nullptr) {
                for (int32_t p = start; p < end; ++p) {
                    train_leaf_out[idx[p]] = leaf_val;
                }
            }
            return node_id;
        }

        out_feature[node_id] = best_feat;
        out_threshold[node_id] = bin_edges[bin_offsets[best_feat] + best_bin];
        out_default_left[node_id] = best_def_left;
        out_gain[node_id] = static_cast<float>(best_gain);

        int32_t next_depth = depth + 1;
        int32_t n_left = mid - start;
        int32_t n_right = end - mid;

        double G_l = 0.0, H_l = 0.0, G_r = 0.0, H_r = 0.0;
        if (n_left <= n_right) {
            for (int32_t p = start; p < mid; ++p) {
                G_l += static_cast<double>(grad[idx[p]]);
                H_l += static_cast<double>(hess[idx[p]]);
            }
            G_r = G_tot - G_l;
            H_r = H_tot - H_l;
        } else {
            for (int32_t p = mid; p < end; ++p) {
                G_r += static_cast<double>(grad[idx[p]]);
                H_r += static_cast<double>(hess[idx[p]]);
            }
            G_l = G_tot - G_r;
            H_l = H_tot - H_r;
        }

        int32_t best_mc = (monotone_constraints != nullptr) ? monotone_constraints[best_feat] : 0;
        float l_lo = lower_bound, l_hi = upper_bound;
        float r_lo = lower_bound, r_hi = upper_bound;
        if (best_mc != 0) {
            float mid_w = 0.5f * (calc_leaf_weight(best_G_l, best_H_l, reg_lambda, reg_alpha) +
                                  calc_leaf_weight(best_G_r, best_H_r, reg_lambda, reg_alpha));
            if (best_mc > 0) {
                l_hi = std::min(upper_bound, mid_w);
                r_lo = std::max(lower_bound, mid_w);
            } else {
                l_lo = std::max(lower_bound, mid_w);
                r_hi = std::min(upper_bound, mid_w);
            }
        }

        if (next_depth < max_depth) {
            HistBuffer h_small, h_large;
            if (n_left <= n_right) {
                build_hist(start, mid, h_small);
                subtract_hist(*hists, h_small, h_large);
                out_left[node_id] = build_node(start, mid, next_depth, &h_small, G_l, H_l, l_lo, l_hi);
                out_right[node_id] = build_node(mid, end, next_depth, &h_large, G_r, H_r, r_lo, r_hi);
            } else {
                build_hist(mid, end, h_small);
                subtract_hist(*hists, h_small, h_large);
                out_left[node_id] = build_node(start, mid, next_depth, &h_large, G_l, H_l, l_lo, l_hi);
                out_right[node_id] = build_node(mid, end, next_depth, &h_small, G_r, H_r, r_lo, r_hi);
            }
        } else {
            out_left[node_id] = build_node(start, mid, next_depth, nullptr, G_l, H_l, l_lo, l_hi);
            out_right[node_id] = build_node(mid, end, next_depth, nullptr, G_r, H_r, r_lo, r_hi);
        }

        return node_id;
    }

    // Phase 2A: CatBoost-style Symmetric (Oblivious) Tree Builder
    // Picks one shared (feature, bin, default_left) split across all active nodes at each depth.
    void build_symmetric_tree(int32_t n_round_sub, double G_root, double H_root) {
        struct LevelNode {
            int32_t node_id;
            int32_t start;
            int32_t end;
            double G;
            double H;
            HistBuffer hb;
        };

        auto init_leaf = [&](double G, double H) -> int32_t {
            int32_t id = n_nodes++;
            out_feature[id] = -1;
            out_threshold[id] = 0.0f;
            out_left[id] = -1;
            out_right[id] = -1;
            out_default_left[id] = 1;
            out_gain[id] = 0.0f;
            out_value[id] = calc_leaf_weight(G, H, reg_lambda, reg_alpha);
            return id;
        };

        std::vector<LevelNode> level;
        level.reserve(1 << std::min(max_depth, 10));
        LevelNode root;
        root.node_id = init_leaf(G_root, H_root);
        root.start = 0;
        root.end = n_round_sub;
        root.G = G_root;
        root.H = H_root;
        build_hist(0, n_round_sub, root.hb);
        level.push_back(std::move(root));

        for (int32_t d = 0; d < max_depth; ++d) {
            double best_total_gain = gamma * static_cast<double>(level.size());
            int32_t best_feat = -1;
            int32_t best_bin = -1;
            uint8_t best_def_left = 1;

            for (int32_t cf = 0; cf < n_cand_feats; ++cf) {
                int32_t off = hist_offsets[cf];
                int32_t n_bins = hist_offsets[cf + 1] - off;
                if (n_bins < 2) continue;
                int32_t f = feat_indices[cf];

                std::vector<double> GL_fin(level.size(), 0.0), HL_fin(level.size(), 0.0);
                std::vector<double> base_s(level.size(), 0.0);
                for (size_t k = 0; k < level.size(); ++k) {
                    base_s[k] = calc_score(level[k].G, level[k].H, reg_lambda, reg_alpha);
                }

                for (int32_t b = 0; b < n_bins - 1; ++b) {
                    double gain_r = 0.0;
                    double gain_l = 0.0;
                    bool any_nan = false;
                    for (size_t k = 0; k < level.size(); ++k) {
                        GL_fin[k] += level[k].hb.G[off + b];
                        HL_fin[k] += level[k].hb.H[off + b];
                        double G_nan = level[k].hb.G_nan[cf];
                        double H_nan = level[k].hb.H_nan[cf];
                        if (H_nan > 0.0) any_nan = true;

                        double gl_r = GL_fin[k], hl_r = HL_fin[k];
                        double gr_r = level[k].G - gl_r, hr_r = level[k].H - hl_r;
                        if (hl_r >= min_child_weight && hr_r >= min_child_weight) {
                            gain_r += 0.5 * (calc_score(gl_r, hl_r, reg_lambda, reg_alpha) +
                                             calc_score(gr_r, hr_r, reg_lambda, reg_alpha) - base_s[k]);
                        }
                        if (any_nan) {
                            double gl_l = GL_fin[k] + G_nan, hl_l = HL_fin[k] + H_nan;
                            double gr_l = level[k].G - gl_l, hr_l = level[k].H - hl_l;
                            if (hl_l >= min_child_weight && hr_l >= min_child_weight) {
                                gain_l += 0.5 * (calc_score(gl_l, hl_l, reg_lambda, reg_alpha) +
                                                 calc_score(gr_l, hr_l, reg_lambda, reg_alpha) - base_s[k]);
                            }
                        }
                    }
                    if (gain_r > best_total_gain) {
                        best_total_gain = gain_r;
                        best_feat = f;
                        best_bin = b;
                        best_def_left = 0;
                    }
                    if (any_nan && gain_l > best_total_gain) {
                        best_total_gain = gain_l;
                        best_feat = f;
                        best_bin = b;
                        best_def_left = 1;
                    }
                }
            }

            if (best_feat == -1) break;
            float thresh = bin_edges[bin_offsets[best_feat] + best_bin];
            std::vector<LevelNode> next_level;
            next_level.reserve(level.size() * 2);

            for (auto& ln : level) {
                int32_t count = ln.end - ln.start;
                if (count < 2) {
                    if (train_leaf_out != nullptr) {
                        for (int32_t p = ln.start; p < ln.end; ++p) train_leaf_out[idx[p]] = out_value[ln.node_id];
                    }
                    continue;
                }
                if (static_cast<int32_t>(idx_tmp.size()) < count) idx_tmp.resize(count);
                int32_t l_cnt = 0, r_cnt = 0;
                double G_l = 0.0, H_l = 0.0, G_r = 0.0, H_r = 0.0;
                for (int32_t p = ln.start; p < ln.end; ++p) {
                    int32_t row = idx[p];
                    uint8_t b = (X_q_T != nullptr)
                                    ? X_q_T[static_cast<size_t>(best_feat) * n_samples + row]
                                    : X_q[static_cast<size_t>(row) * n_features + best_feat];
                    bool go_left = (b == NAN_BIN) ? (best_def_left != 0) : (static_cast<int32_t>(b) <= best_bin);
                    if (go_left) {
                        idx_tmp[l_cnt++] = row;
                        G_l += static_cast<double>(grad[row]);
                        H_l += static_cast<double>(hess[row]);
                    } else {
                        idx_tmp[count - 1 - (r_cnt++)] = row;
                        G_r += static_cast<double>(grad[row]);
                        H_r += static_cast<double>(hess[row]);
                    }
                }
                if (l_cnt == 0 || r_cnt == 0) {
                    if (train_leaf_out != nullptr) {
                        for (int32_t p = ln.start; p < ln.end; ++p) train_leaf_out[idx[p]] = out_value[ln.node_id];
                    }
                    continue;
                }
                for (int32_t k = 0; k < l_cnt; ++k) idx[ln.start + k] = idx_tmp[k];
                for (int32_t k = 0; k < r_cnt; ++k) idx[ln.start + l_cnt + k] = idx_tmp[count - 1 - k];
                int32_t mid = ln.start + l_cnt;

                out_feature[ln.node_id] = best_feat;
                out_threshold[ln.node_id] = thresh;
                out_default_left[ln.node_id] = best_def_left;
                out_gain[ln.node_id] = static_cast<float>(best_total_gain / static_cast<double>(level.size()));

                LevelNode left_n, right_n;
                left_n.node_id = init_leaf(G_l, H_l);
                left_n.start = ln.start; left_n.end = mid; left_n.G = G_l; left_n.H = H_l;
                right_n.node_id = init_leaf(G_r, H_r);
                right_n.start = mid; right_n.end = ln.end; right_n.G = G_r; right_n.H = H_r;
                out_left[ln.node_id] = left_n.node_id;
                out_right[ln.node_id] = right_n.node_id;

                if (d + 1 < max_depth) {
                    if (l_cnt <= r_cnt) {
                        build_hist(ln.start, mid, left_n.hb);
                        subtract_hist(ln.hb, left_n.hb, right_n.hb);
                    } else {
                        build_hist(mid, ln.end, right_n.hb);
                        subtract_hist(ln.hb, right_n.hb, left_n.hb);
                    }
                }
                next_level.push_back(std::move(left_n));
                next_level.push_back(std::move(right_n));
            }
            level = std::move(next_level);
            if (level.empty()) break;
        }

        if (train_leaf_out != nullptr) {
            for (const auto& ln : level) {
                float w = out_value[ln.node_id];
                for (int32_t p = ln.start; p < ln.end; ++p) train_leaf_out[idx[p]] = w;
            }
        }
    }

    // Phase 2B: LightGBM-style Leaf-Wise (Lossguide) Tree Builder
    // Expands the highest-gain leaf first via a max-heap up to max_leaves.
    void build_lossguide_tree(int32_t n_round_sub, double G_root, double H_root, int32_t max_leaves) {
        struct CandLeaf {
            double gain;
            int32_t node_id;
            int32_t start;
            int32_t end;
            int32_t depth;
            int32_t best_feat;
            int32_t best_bin;
            uint8_t best_def_left;
            double G_tot;
            double H_tot;
            HistBuffer hb;
        };
        struct CandCmp {
            bool operator()(const std::shared_ptr<CandLeaf>& a, const std::shared_ptr<CandLeaf>& b) const {
                return a->gain < b->gain;
            }
        };

        auto eval_leaf = [&](int32_t node_id, int32_t start, int32_t end, int32_t depth,
                             double G_tot, double H_tot, HistBuffer&& hb) -> std::shared_ptr<CandLeaf> {
            auto c = std::make_shared<CandLeaf>();
            c->node_id = node_id;
            c->start = start;
            c->end = end;
            c->depth = depth;
            c->G_tot = G_tot;
            c->H_tot = H_tot;
            c->hb = std::move(hb);
            c->gain = gamma;
            c->best_feat = -1;
            c->best_bin = -1;
            c->best_def_left = 1;
            if (depth >= max_depth || (end - start) < 2 || H_tot < 2.0 * min_child_weight || c->hb.G.empty()) return c;

            double base_score = calc_score(G_tot, H_tot, reg_lambda, reg_alpha);
            for (int32_t cf = 0; cf < n_cand_feats; ++cf) {
                int32_t off = hist_offsets[cf];
                int32_t n_bins = hist_offsets[cf + 1] - off;
                if (n_bins < 2) continue;
                double G_nan = c->hb.G_nan[cf], H_nan = c->hb.H_nan[cf];
                bool has_nan = H_nan > 0.0;
                double GL_fin = 0.0, HL_fin = 0.0;
                int32_t f = feat_indices[cf];
                for (int32_t b = 0; b < n_bins - 1; ++b) {
                    GL_fin += c->hb.G[off + b];
                    HL_fin += c->hb.H[off + b];
                    double hl_r = HL_fin, hr_r = H_tot - hl_r;
                    if (hl_r >= min_child_weight && hr_r >= min_child_weight) {
                        double gl_r = GL_fin, gr_r = G_tot - gl_r;
                        double g_r = 0.5 * (calc_score(gl_r, hl_r, reg_lambda, reg_alpha) +
                                            calc_score(gr_r, hr_r, reg_lambda, reg_alpha) - base_score);
                        if (g_r > c->gain) {
                            c->gain = g_r; c->best_feat = f; c->best_bin = b; c->best_def_left = 0;
                        }
                    }
                    if (has_nan) {
                        double hl_l = HL_fin + H_nan, hr_l = H_tot - hl_l;
                        if (hl_l >= min_child_weight && hr_l >= min_child_weight) {
                            double gl_l = GL_fin + G_nan, gr_l = G_tot - gl_l;
                            double g_l = 0.5 * (calc_score(gl_l, hl_l, reg_lambda, reg_alpha) +
                                                calc_score(gr_l, hr_l, reg_lambda, reg_alpha) - base_score);
                            if (g_l > c->gain) {
                                c->gain = g_l; c->best_feat = f; c->best_bin = b; c->best_def_left = 1;
                            }
                        }
                    }
                }
            }
            return c;
        };

        auto init_leaf = [&](double G, double H) -> int32_t {
            int32_t id = n_nodes++;
            out_feature[id] = -1;
            out_threshold[id] = 0.0f;
            out_left[id] = -1;
            out_right[id] = -1;
            out_default_left[id] = 1;
            out_gain[id] = 0.0f;
            out_value[id] = calc_leaf_weight(G, H, reg_lambda, reg_alpha);
            return id;
        };

        std::priority_queue<std::shared_ptr<CandLeaf>, std::vector<std::shared_ptr<CandLeaf>>, CandCmp> pq;
        std::vector<std::shared_ptr<CandLeaf>> final_leaves;

        int32_t root_id = init_leaf(G_root, H_root);
        HistBuffer root_hb;
        build_hist(0, n_round_sub, root_hb);
        auto rc = eval_leaf(root_id, 0, n_round_sub, 0, G_root, H_root, std::move(root_hb));
        if (rc->best_feat != -1) pq.push(rc);
        else final_leaves.push_back(rc);

        int32_t n_leaves = 1;
        while (!pq.empty() && n_leaves < max_leaves) {
            auto top = pq.top();
            pq.pop();
            int32_t count = top->end - top->start;
            if (static_cast<int32_t>(idx_tmp.size()) < count) idx_tmp.resize(count);
            int32_t l_cnt = 0, r_cnt = 0;
            double G_l = 0.0, H_l = 0.0, G_r = 0.0, H_r = 0.0;
            for (int32_t p = top->start; p < top->end; ++p) {
                int32_t row = idx[p];
                uint8_t b = (X_q_T != nullptr)
                                ? X_q_T[static_cast<size_t>(top->best_feat) * n_samples + row]
                                : X_q[static_cast<size_t>(row) * n_features + top->best_feat];
                bool go_left = (b == NAN_BIN) ? (top->best_def_left != 0) : (static_cast<int32_t>(b) <= top->best_bin);
                if (go_left) {
                    idx_tmp[l_cnt++] = row;
                    G_l += static_cast<double>(grad[row]);
                    H_l += static_cast<double>(hess[row]);
                } else {
                    idx_tmp[count - 1 - (r_cnt++)] = row;
                    G_r += static_cast<double>(grad[row]);
                    H_r += static_cast<double>(hess[row]);
                }
            }
            if (l_cnt == 0 || r_cnt == 0) {
                final_leaves.push_back(top);
                continue;
            }
            for (int32_t k = 0; k < l_cnt; ++k) idx[top->start + k] = idx_tmp[k];
            for (int32_t k = 0; k < r_cnt; ++k) idx[top->start + l_cnt + k] = idx_tmp[count - 1 - k];
            int32_t mid = top->start + l_cnt;

            out_feature[top->node_id] = top->best_feat;
            out_threshold[top->node_id] = bin_edges[bin_offsets[top->best_feat] + top->best_bin];
            out_default_left[top->node_id] = top->best_def_left;
            out_gain[top->node_id] = static_cast<float>(top->gain);

            int32_t lid = init_leaf(G_l, H_l);
            int32_t rid = init_leaf(G_r, H_r);
            out_left[top->node_id] = lid;
            out_right[top->node_id] = rid;
            ++n_leaves;

            HistBuffer h_l, h_r;
            if (top->depth + 1 < max_depth && n_leaves < max_leaves) {
                if (l_cnt <= r_cnt) {
                    build_hist(top->start, mid, h_l);
                    subtract_hist(top->hb, h_l, h_r);
                } else {
                    build_hist(mid, top->end, h_r);
                    subtract_hist(top->hb, h_r, h_l);
                }
            }
            auto lc = eval_leaf(lid, top->start, mid, top->depth + 1, G_l, H_l, std::move(h_l));
            auto rch = eval_leaf(rid, mid, top->end, top->depth + 1, G_r, H_r, std::move(h_r));
            if (lc->best_feat != -1) pq.push(lc); else final_leaves.push_back(lc);
            if (rch->best_feat != -1) pq.push(rch); else final_leaves.push_back(rch);
        }

        while (!pq.empty()) {
            final_leaves.push_back(pq.top());
            pq.pop();
        }
        if (train_leaf_out != nullptr) {
            for (const auto& lf : final_leaves) {
                float w = out_value[lf->node_id];
                for (int32_t p = lf->start; p < lf->end; ++p) train_leaf_out[idx[p]] = w;
            }
        }
    }
};

inline void predict_single_row_add(
    const float* x_row,
    const int32_t* feature,
    const float* threshold,
    const int32_t* left,
    const int32_t* right,
    const float* value,
    const uint8_t* default_left,
    int32_t n_nodes,
    float scale,
    float& out_val
) {
    int32_t node = 0;
    for (int32_t step = 0; step < n_nodes; ++step) {
        int32_t f = feature[node];
        if (f < 0) break;
        float v = x_row[f];
        bool go_left = std::isnan(v) ? (default_left[node] == 1) : (v <= threshold[node]);
        node = go_left ? left[node] : right[node];
    }
    out_val += scale * value[node];
}

}  // namespace

DXGB_API int32_t compute_bin_edges_cpp(
    const float* X,
    int32_t n_samples,
    int32_t n_features,
    int32_t max_bin,
    float* out_edges,      // capacity: n_features * (max_bin - 1)
    int32_t* out_offsets   // size: n_features + 1
) {
    int32_t n_q = max_bin - 1;
    // Deterministic sketch cap (65,536 rows) for massive datasets (matches XGBoost/LightGBM hist)
    int32_t stride = (n_samples > 65536) ? (n_samples / 65536) : 1;
    std::vector<std::vector<float>> per_feat(n_features);

    ThreadPool& pool = global_pool();
    pool.parallel_for(n_features, [&](int32_t j) {
        std::vector<float> col;
        col.reserve((n_samples + stride - 1) / stride);
        for (int32_t i = 0; i < n_samples; i += stride) {
            float v = X[static_cast<size_t>(i) * n_features + j];
            if (std::isfinite(v)) col.push_back(v);
        }
        if (col.empty()) return;
        std::sort(col.begin(), col.end());
        size_t m = col.size();
        auto& dst = per_feat[j];
        dst.reserve(n_q);
        for (int32_t q = 1; q <= n_q; ++q) {
            double pos = (static_cast<double>(q) / static_cast<double>(max_bin)) * static_cast<double>(m - 1);
            size_t lo = static_cast<size_t>(pos);
            size_t hi = std::min(m - 1, lo + 1);
            float frac = static_cast<float>(pos - static_cast<double>(lo));
            float val = col[lo] + frac * (col[hi] - col[lo]);
            if (dst.empty() || val > dst.back()) {
                dst.push_back(val);
            }
        }
    });

    out_offsets[0] = 0;
    int32_t cursor = 0;
    for (int32_t j = 0; j < n_features; ++j) {
        const auto& v = per_feat[j];
        if (!v.empty()) {
            std::memcpy(out_edges + cursor, v.data(), v.size() * sizeof(float));
            cursor += static_cast<int32_t>(v.size());
        }
        out_offsets[j + 1] = cursor;
    }
    return cursor;
}

DXGB_API void quantize_features_cpp(
    const float* X,
    int32_t n_samples,
    int32_t n_features,
    const float* bin_edges,
    const int32_t* bin_offsets,
    uint8_t* X_q
) {
    auto work = [&](int32_t rs, int32_t re) {
        for (int32_t i = rs; i < re; ++i) {
            const float* x_row = X + static_cast<size_t>(i) * n_features;
            uint8_t* q_row = X_q + static_cast<size_t>(i) * n_features;
            for (int32_t j = 0; j < n_features; ++j) {
                float v = x_row[j];
                if (std::isnan(v)) {
                    q_row[j] = NAN_BIN;
                    continue;
                }
                int32_t s = bin_offsets[j];
                int32_t e = bin_offsets[j + 1];
                if (s == e) {
                    q_row[j] = 0;
                    continue;
                }
                const float* it = std::lower_bound(bin_edges + s, bin_edges + e, v);
                q_row[j] = static_cast<uint8_t>(it - (bin_edges + s));
            }
        }
    };

    ThreadPool& pool = global_pool();
    if (pool.num_threads() > 1 && n_samples >= 4096) {
        int32_t n_chunks = std::min(pool.num_threads() * 2, (n_samples + 1023) / 1024);
        int32_t chunk_sz = (n_samples + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [&](int32_t c) {
            int32_t rs = c * chunk_sz;
            int32_t re = std::min(n_samples, rs + chunk_sz);
            if (rs < re) work(rs, re);
        });
    } else {
        work(0, n_samples);
    }
}



DXGB_API int32_t fit_hist_tree_cpp(
    const uint8_t* X_q,
    int32_t n_samples,
    int32_t n_features,
    const float* grad,
    const float* hess,
    const float* bin_edges,
    const int32_t* bin_offsets,
    const int32_t* sample_indices,
    int32_t n_sub,
    const int32_t* feat_indices,
    int32_t n_cand_feats,
    int32_t max_depth,
    double min_child_weight,
    double reg_lambda,
    double reg_alpha,
    double gamma,
    int32_t* out_feature,
    float* out_threshold,
    int32_t* out_left,
    int32_t* out_right,
    float* out_value,
    uint8_t* out_default_left,
    float* out_gain,
    float* train_leaf_out
) {
    TreeBuilder tb;
    tb.X_q = X_q;
    tb.n_samples = n_samples;
    tb.n_features = n_features;
    tb.grad = grad;
    tb.hess = hess;
    tb.bin_edges = bin_edges;
    tb.bin_offsets = bin_offsets;
    tb.feat_indices = feat_indices;
    tb.n_cand_feats = n_cand_feats;
    tb.max_depth = max_depth;
    tb.min_child_weight = min_child_weight;
    tb.reg_lambda = reg_lambda;
    tb.reg_alpha = reg_alpha;
    tb.gamma = gamma;
    tb.out_feature = out_feature;
    tb.out_threshold = out_threshold;
    tb.out_left = out_left;
    tb.out_right = out_right;
    tb.out_value = out_value;
    tb.out_default_left = out_default_left;
    tb.out_gain = out_gain;
    tb.train_leaf_out = train_leaf_out;

    tb.init_hist_layout();
    tb.idx.assign(sample_indices, sample_indices + n_sub);

    double G_root = 0.0, H_root = 0.0;
    for (int32_t i = 0; i < n_sub; ++i) {
        G_root += static_cast<double>(grad[tb.idx[i]]);
        H_root += static_cast<double>(hess[tb.idx[i]]);
    }

    tb.build_node(0, n_sub, 0, nullptr, G_root, H_root);
    return tb.n_nodes;
}

DXGB_API void predict_tree_cpp(
    const float* X,
    int32_t n_samples,
    int32_t n_features,
    const int32_t* feature,
    const float* threshold,
    const int32_t* left,
    const int32_t* right,
    const float* value,
    const uint8_t* default_left,
    int32_t n_nodes,
    float scale,
    float* out
) {
    for (int32_t i = 0; i < n_samples; ++i) {
        const float* x_row = X + static_cast<size_t>(i) * n_features;
        predict_single_row_add(x_row, feature, threshold, left, right, value, default_left, n_nodes, scale, out[i]);
    }
}

DXGB_API void predict_ensemble_cpp(
    const float* X,
    int32_t n_samples,
    int32_t n_features,
    const int32_t* offsets,
    int32_t n_trees,
    const int32_t* feature,
    const float* threshold,
    const int32_t* left,
    const int32_t* right,
    const float* value,
    const uint8_t* default_left,
    float lr,
    float* out
) {
    // Cache-blocked traversal: process 256-row blocks tree-by-tree so each tree stays hot in L1 cache
    constexpr int32_t BLOCK = 256;
    auto run_block = [&](int32_t rs, int32_t re) {
        for (int32_t t = 0; t < n_trees; ++t) {
            int32_t s = offsets[t];
            int32_t n_nodes = offsets[t + 1] - s;
            const int32_t* tf = feature + s;
            const float* tth = threshold + s;
            const int32_t* tl = left + s;
            const int32_t* tr = right + s;
            const float* tv = value + s;
            const uint8_t* tdl = default_left + s;
            for (int32_t i = rs; i < re; ++i) {
                const float* x_row = X + static_cast<size_t>(i) * n_features;
                predict_single_row_add(x_row, tf, tth, tl, tr, tv, tdl, n_nodes, lr, out[i]);
            }
        }
    };

    ThreadPool& pool = global_pool();
    if (pool.num_threads() > 1 && n_samples >= 2048) {
        int32_t n_blocks = (n_samples + BLOCK - 1) / BLOCK;
        pool.parallel_for(n_blocks, [&](int32_t b) {
            int32_t rs = b * BLOCK;
            int32_t re = std::min(n_samples, rs + BLOCK);
            run_block(rs, re);
        });
    } else {
        for (int32_t rs = 0; rs < n_samples; rs += BLOCK) {
            run_block(rs, std::min(n_samples, rs + BLOCK));
        }
    }
}

DXGB_API void set_grow_policy_cpp(int32_t policy, int32_t max_leaves) {
    g_grow_policy = policy;
    g_max_leaves = (max_leaves >= 2) ? max_leaves : 31;
}

DXGB_API int32_t fit_ensemble_cpp(
    const float* X,
    const uint8_t* X_q,
    const float* y,
    const float* sample_weight,  // nullable
    int32_t n_samples,
    int32_t n_features,
    const float* bin_edges,
    const int32_t* bin_offsets,
    int32_t n_estimators,
    float lr,
    int32_t max_depth,
    double min_child_weight,
    double subsample,
    double colsample_bytree,
    double reg_lambda,
    double reg_alpha,
    double gamma,
    int32_t obj_type,  // 0=quad_logcosh, 1=mse, 2=binary_logloss
    float alpha,
    float logcosh_gamma,
    uint64_t seed,
    float* preds,          // initialized with base_score or base_margin
    const float* X_val,    // nullable
    const float* y_val,    // nullable
    int32_t n_val,
    int32_t early_stopping_rounds,  // <= 0 disables
    int32_t is_binary,
    float base_score,
    int32_t use_goss,               // 1 enables GOSS on n_samples >= 4096
    float goss_top_rate,
    float goss_other_rate,
    const int32_t* monotone_constraints,  // nullable; size n_features (-1, 0, +1)
    // Pre-allocated flat output buffers (capacity = n_estimators * ((1 << (max_depth+1)) - 1))
    int32_t* out_offsets,  // size n_estimators + 1
    int32_t* out_feature,
    float* out_threshold,
    int32_t* out_left,
    int32_t* out_right,
    float* out_value,
    uint8_t* out_default_left,
    float* out_gain,
    double* out_eval_losses,  // size n_estimators (nullable if X_val==nullptr)
    int32_t* out_n_evals,
    int32_t* out_best_iter
) {
    std::mt19937_64 rng(seed);
    int32_t n_sub = (subsample < 1.0) ? std::max(1, static_cast<int32_t>(std::llround(subsample * n_samples))) : n_samples;
    int32_t n_col = (colsample_bytree < 1.0) ? std::max(1, static_cast<int32_t>(std::llround(colsample_bytree * n_features))) : n_features;

    std::vector<int32_t> row_pool(n_samples);
    for (int32_t i = 0; i < n_samples; ++i) row_pool[i] = i;
    std::vector<int32_t> col_pool(n_features);
    for (int32_t j = 0; j < n_features; ++j) col_pool[j] = j;

    std::vector<float> grad(n_samples);
    std::vector<float> hess(n_samples);
    std::vector<float> leaf_buf(n_samples);
    std::vector<uint8_t> in_bag(n_samples);
    std::vector<float> abs_g;
    if (use_goss && n_samples >= 4096) abs_g.resize(n_samples);

    std::vector<float> val_preds;
    if (X_val != nullptr && n_val > 0) {
        val_preds.assign(n_val, base_score);
    }

    double best_val_loss = std::numeric_limits<double>::infinity();
    int32_t best_iter = 0;
    int32_t rounds_no_improve = 0;
    int32_t n_evals = 0;

    out_offsets[0] = 0;
    int32_t cursor = 0;
    int32_t n_trees_built = 0;

    // Phase 1: Build feature-major transpose X_q_T [n_features, n_samples] once per fit()
    std::vector<uint8_t> X_q_T(static_cast<size_t>(n_features) * n_samples);
    {
        ThreadPool& pool = global_pool();
        if (pool.num_threads() > 1 && n_features >= 4 && n_samples >= 2048) {
            pool.parallel_for(n_features, [&](int32_t f) {
                uint8_t* dst = X_q_T.data() + static_cast<size_t>(f) * n_samples;
                for (int32_t i = 0; i < n_samples; ++i) {
                    dst[i] = X_q[static_cast<size_t>(i) * n_features + f];
                }
            });
        } else {
            for (int32_t i = 0; i < n_samples; ++i) {
                const uint8_t* src = X_q + static_cast<size_t>(i) * n_features;
                for (int32_t f = 0; f < n_features; ++f) {
                    X_q_T[static_cast<size_t>(f) * n_samples + i] = src[f];
                }
            }
        }
    }

    // Optional GPU histogram context (uploaded once per fit() when _core_cuda.so/.dll is loaded)
    void* cuda_ctx = nullptr;
    if (n_samples >= 16384 && global_cuda().available()) {
        std::vector<int32_t> full_hist_offsets(n_features + 1, 0);
        for (int32_t f = 0; f < n_features; ++f) {
            int32_t n_e = bin_offsets[f + 1] - bin_offsets[f];
            full_hist_offsets[f + 1] = full_hist_offsets[f] + ((n_e > 0) ? (n_e + 1) : 0);
        }
        cuda_ctx = global_cuda().create_ctx(
            X_q, n_samples, n_features, full_hist_offsets.data(), full_hist_offsets[n_features]
        );
    }

    for (int32_t t = 0; t < n_estimators; ++t) {
        compute_grad_hess(obj_type, alpha, logcosh_gamma, y, preds, sample_weight, n_samples, grad.data(), hess.data());
        if (cuda_ctx != nullptr && global_cuda().update_grad_hess != nullptr) {
            global_cuda().update_grad_hess(cuda_ctx, grad.data(), hess.data());
        }

        // Fast xorshift64* partial Fisher-Yates shuffle for row & column subsampling
        auto fast_next = [&rng]() -> uint64_t {
            return rng();
        };
        // Row subsampling: GOSS (Gradient-based One-Side Sampling) or uniform random
        int32_t n_round_sub = n_sub;
        if (use_goss && n_samples >= 4096) {
            int32_t n_top = std::max(1, static_cast<int32_t>(std::llround(goss_top_rate * n_samples)));
            int32_t n_other = std::max(1, static_cast<int32_t>(std::llround(goss_other_rate * n_samples)));
            if (n_top + n_other < n_samples) {
                for (int32_t i = 0; i < n_samples; ++i) {
                    row_pool[i] = i;
                    abs_g[i] = std::fabs(grad[i]);
                }
                std::nth_element(
                    row_pool.begin(),
                    row_pool.begin() + n_top,
                    row_pool.end(),
                    [&abs_g](int32_t a, int32_t b) { return abs_g[a] > abs_g[b]; }
                );
                // Sample n_other rows from the small-gradient tail and rescale
                int32_t rem = n_samples - n_top;
                float fact = static_cast<float>(rem) / static_cast<float>(n_other);
                for (int32_t i = 0; i < n_other; ++i) {
                    int32_t j = n_top + i + static_cast<int32_t>(fast_next() % static_cast<uint64_t>(rem - i));
                    std::swap(row_pool[n_top + i], row_pool[j]);
                    int32_t r_idx = row_pool[n_top + i];
                    grad[r_idx] *= fact;
                    hess[r_idx] *= fact;
                }
                n_round_sub = n_top + n_other;
            }
        } else if (n_sub < n_samples) {
            for (int32_t i = 0; i < n_sub; ++i) {
                uint64_t range = static_cast<uint64_t>(n_samples - i);
                int32_t j = i + static_cast<int32_t>(fast_next() % range);
                std::swap(row_pool[i], row_pool[j]);
            }
        }
        if (n_col < n_features) {
            for (int32_t i = 0; i < n_col; ++i) {
                uint64_t range = static_cast<uint64_t>(n_features - i);
                int32_t j = i + static_cast<int32_t>(fast_next() % range);
                std::swap(col_pool[i], col_pool[j]);
            }
        }

        TreeBuilder tb;
        tb.X_q = X_q;
        tb.X_q_T = X_q_T.data();
        tb.n_samples = n_samples;
        tb.n_features = n_features;
        tb.grad = grad.data();
        tb.hess = hess.data();
        tb.bin_edges = bin_edges;
        tb.bin_offsets = bin_offsets;
        tb.feat_indices = col_pool.data();
        tb.n_cand_feats = n_col;
        tb.max_depth = max_depth;
        tb.min_child_weight = min_child_weight;
        tb.reg_lambda = reg_lambda;
        tb.reg_alpha = reg_alpha;
        tb.gamma = gamma;
        tb.monotone_constraints = monotone_constraints;
        tb.cuda_ctx = cuda_ctx;
        tb.out_feature = out_feature + cursor;
        tb.out_threshold = out_threshold + cursor;
        tb.out_left = out_left + cursor;
        tb.out_right = out_right + cursor;
        tb.out_value = out_value + cursor;
        tb.out_default_left = out_default_left + cursor;
        tb.out_gain = out_gain + cursor;
        tb.train_leaf_out = leaf_buf.data();

        tb.init_hist_layout();
        tb.idx.assign(row_pool.begin(), row_pool.begin() + n_round_sub);

        double G_root = 0.0, H_root = 0.0;
        for (int32_t i = 0; i < n_round_sub; ++i) {
            G_root += static_cast<double>(grad[tb.idx[i]]);
            H_root += static_cast<double>(hess[tb.idx[i]]);
        }
        if (g_grow_policy == 1) {
            tb.build_symmetric_tree(n_round_sub, G_root, H_root);
        } else if (g_grow_policy == 2) {
            tb.build_lossguide_tree(n_round_sub, G_root, H_root, g_max_leaves);
        } else {
            tb.build_node(0, n_round_sub, 0, nullptr, G_root, H_root);
        }
        int32_t n_nodes = tb.n_nodes;

        // Predict out-of-bag rows only
        if (n_round_sub < n_samples) {
            in_bag.assign(n_samples, 0);
            for (int32_t i = 0; i < n_round_sub; ++i) in_bag[row_pool[i]] = 1;
            for (int32_t i = 0; i < n_samples; ++i) {
                if (!in_bag[i]) {
                    float v = 0.0f;
                    predict_single_row_add(
                        X + static_cast<size_t>(i) * n_features,
                        out_feature + cursor,
                        out_threshold + cursor,
                        out_left + cursor,
                        out_right + cursor,
                        out_value + cursor,
                        out_default_left + cursor,
                        n_nodes,
                        1.0f,
                        v
                    );
                    leaf_buf[i] = v;
                }
            }
        }

        for (int32_t i = 0; i < n_samples; ++i) {
            preds[i] += lr * leaf_buf[i];
        }

        cursor += n_nodes;
        n_trees_built = t + 1;
        out_offsets[n_trees_built] = cursor;

        if (X_val != nullptr && y_val != nullptr && n_val > 0) {
            predict_tree_cpp(
                X_val,
                n_val,
                n_features,
                out_feature + (cursor - n_nodes),
                out_threshold + (cursor - n_nodes),
                out_left + (cursor - n_nodes),
                out_right + (cursor - n_nodes),
                out_value + (cursor - n_nodes),
                out_default_left + (cursor - n_nodes),
                n_nodes,
                lr,
                val_preds.data()
            );
            double v_loss = compute_eval_loss(y_val, val_preds.data(), n_val, is_binary);
            if (out_eval_losses != nullptr) {
                out_eval_losses[n_evals] = v_loss;
            }
            ++n_evals;
            if (v_loss < best_val_loss - 1e-7) {
                best_val_loss = v_loss;
                best_iter = t;
                rounds_no_improve = 0;
            } else {
                ++rounds_no_improve;
                if (early_stopping_rounds > 0 && rounds_no_improve >= early_stopping_rounds) {
                    n_trees_built = best_iter + 1;
                    break;
                }
            }
        } else {
            best_iter = t;
        }
    }

    if (cuda_ctx != nullptr) {
        global_cuda().destroy_ctx(cuda_ctx);
    }
    if (out_n_evals != nullptr) *out_n_evals = n_evals;
    if (out_best_iter != nullptr) *out_best_iter = best_iter;
    return n_trees_built;
}

// ============================================================================
// High-Speed C++17 Residual Tabular Neural Network (2-Layer SiLU MLP + AdamW)
// ============================================================================

DXGB_API void fit_mlp_cpp(
    const float* X,
    const float* target,       // residuals (regression) or binary labels (classification)
    const float* base_pred,    // GBDT raw predictions (for binary log-loss joint refinement)
    int32_t n_samples,
    int32_t n_features,
    int32_t hidden_dim,
    int32_t epochs,
    float lr,
    float weight_decay,
    int32_t is_binary,
    uint64_t seed,
    // Output standardized stats + MLP weights
    float* out_mean,    // [n_features]
    float* out_inv_std, // [n_features]
    float* out_W1,      // [n_features * hidden_dim]
    float* out_b1,      // [hidden_dim]
    float* out_W2,      // [hidden_dim]
    float* out_b2       // [1]
) {
    // 1. Compute per-feature mean & inv_std ignoring NaNs
    for (int32_t j = 0; j < n_features; ++j) {
        double sum = 0.0, sq = 0.0;
        int32_t cnt = 0;
        for (int32_t i = 0; i < n_samples; ++i) {
            float v = X[static_cast<size_t>(i) * n_features + j];
            if (!std::isnan(v) && std::isfinite(v)) {
                sum += static_cast<double>(v);
                sq += static_cast<double>(v) * static_cast<double>(v);
                ++cnt;
            }
        }
        double mean = (cnt > 0) ? (sum / cnt) : 0.0;
        double var = (cnt > 1) ? std::max(0.0, (sq / cnt) - mean * mean) : 1.0;
        double std_v = std::sqrt(var);
        out_mean[j] = static_cast<float>(mean);
        out_inv_std[j] = (std_v > 1e-6) ? static_cast<float>(1.0 / std_v) : 1.0f;
    }

    // Standardize X into compact buffer (NaN -> 0.0)
    std::vector<float> Xs(static_cast<size_t>(n_samples) * n_features);
    for (int32_t i = 0; i < n_samples; ++i) {
        const float* xr = X + static_cast<size_t>(i) * n_features;
        float* sr = Xs.data() + static_cast<size_t>(i) * n_features;
        for (int32_t j = 0; j < n_features; ++j) {
            float v = xr[j];
            if (std::isnan(v) || !std::isfinite(v)) {
                sr[j] = 0.0f;
            } else {
                float z = (v - out_mean[j]) * out_inv_std[j];
                sr[j] = std::max(-6.0f, std::min(6.0f, z));
            }
        }
    }

    // 2. He/Xavier initialization
    std::mt19937_64 rng(seed);
    float scale1 = std::sqrt(2.0f / static_cast<float>(n_features + hidden_dim));
    float scale2 = std::sqrt(1.0f / static_cast<float>(hidden_dim)) * 0.1f;
    std::normal_distribution<float> nd1(0.0f, scale1);
    std::normal_distribution<float> nd2(0.0f, scale2);

    int32_t n_w1 = n_features * hidden_dim;
    for (int32_t k = 0; k < n_w1; ++k) out_W1[k] = nd1(rng);
    for (int32_t h = 0; h < hidden_dim; ++h) {
        out_b1[h] = 0.0f;
        out_W2[h] = nd2(rng);
    }
    out_b2[0] = 0.0f;

    // AdamW state
    std::vector<float> mW1(n_w1, 0.0f), vW1(n_w1, 0.0f), gW1(n_w1, 0.0f);
    std::vector<float> mb1(hidden_dim, 0.0f), vb1(hidden_dim, 0.0f), gb1(hidden_dim, 0.0f);
    std::vector<float> mW2(hidden_dim, 0.0f), vW2(hidden_dim, 0.0f), gW2(hidden_dim, 0.0f);
    float mb2 = 0.0f, vb2 = 0.0f;

    std::vector<int32_t> order(n_samples);
    for (int32_t i = 0; i < n_samples; ++i) order[i] = i;

    int32_t batch_size = std::min(n_samples, 128);
    std::vector<float> h_pre(hidden_dim);
    std::vector<float> h_act(hidden_dim);
    std::vector<float> h_sig(hidden_dim);

    int32_t step = 0;
    constexpr float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;

    for (int32_t ep = 0; ep < epochs; ++ep) {
        std::shuffle(order.begin(), order.end(), rng);
        // Cosine learning rate decay
        float cos_mul = 0.5f * (1.0f + std::cos(3.14159265f * static_cast<float>(ep) / static_cast<float>(std::max(1, epochs))));
        float cur_lr = lr * (0.1f + 0.9f * cos_mul);

        for (int32_t b_start = 0; b_start < n_samples; b_start += batch_size) {
            int32_t b_end = std::min(n_samples, b_start + batch_size);
            int32_t bs = b_end - b_start;
            float inv_bs = 1.0f / static_cast<float>(bs);

            std::fill(gW1.begin(), gW1.end(), 0.0f);
            std::fill(gb1.begin(), gb1.end(), 0.0f);
            std::fill(gW2.begin(), gW2.end(), 0.0f);
            float gb2 = 0.0f;

            for (int32_t bi = b_start; bi < b_end; ++bi) {
                int32_t row = order[bi];
                const float* xr = Xs.data() + static_cast<size_t>(row) * n_features;

                // Cache-friendly contiguous forward: j-outer, h-inner (skips zero/NaN entries)
                std::memcpy(h_pre.data(), out_b1, static_cast<size_t>(hidden_dim) * sizeof(float));
                for (int32_t j = 0; j < n_features; ++j) {
                    float xj = xr[j];
                    if (xj == 0.0f) continue;
                    const float* w1_row = out_W1 + j * hidden_dim;
                    for (int32_t h = 0; h < hidden_dim; ++h) {
                        h_pre[h] += xj * w1_row[h];
                    }
                }
                float out = out_b2[0];
                for (int32_t h = 0; h < hidden_dim; ++h) {
                    float z = h_pre[h];
                    float sig = 1.0f / (1.0f + std::exp(-std::max(-20.0f, std::min(20.0f, z))));
                    float act = z * sig;
                    h_sig[h] = sig;
                    h_act[h] = act;
                    out += act * out_W2[h];
                }

                // Loss gradient dL/dout
                float d_out = 0.0f;
                if (is_binary) {
                    float total_z = std::max(-30.0f, std::min(30.0f, base_pred[row] + out));
                    float p = 1.0f / (1.0f + std::exp(-total_z));
                    d_out = (p - target[row]) * inv_bs;
                } else {
                    float r = out - target[row];
                    // Smooth Log-Cosh gradient (bounded in [-gamma, gamma] for outlier immunity)
                    constexpr float g_lc = 0.5f;
                    d_out = g_lc * std::tanh(r / g_lc) * inv_bs;
                }

                gb2 += d_out;
                std::vector<float>& dh_buf = h_pre;  // reuse buffer (zero extra allocation)
                for (int32_t h = 0; h < hidden_dim; ++h) {
                    gW2[h] += d_out * h_act[h];
                    float d_silu = h_sig[h] * (1.0f + h_pre[h] * (1.0f - h_sig[h]));
                    float dh = d_out * out_W2[h] * d_silu;
                    gb1[h] += dh;
                    dh_buf[h] = dh;
                }
                // Cache-friendly contiguous backward: j-outer, h-inner (skips zero/NaN entries)
                for (int32_t j = 0; j < n_features; ++j) {
                    float xj = xr[j];
                    if (xj == 0.0f) continue;
                    float* gw1_row = gW1.data() + j * hidden_dim;
                    for (int32_t h = 0; h < hidden_dim; ++h) {
                        gw1_row[h] += xj * dh_buf[h];
                    }
                }
            }

            // AdamW update
            ++step;
            float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
            float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
            float step_lr = cur_lr * std::sqrt(bc2) / bc1;

            for (int32_t k = 0; k < n_w1; ++k) {
                mW1[k] = beta1 * mW1[k] + (1.0f - beta1) * gW1[k];
                vW1[k] = beta2 * vW1[k] + (1.0f - beta2) * gW1[k] * gW1[k];
                out_W1[k] = out_W1[k] * (1.0f - cur_lr * weight_decay) - step_lr * mW1[k] / (std::sqrt(vW1[k]) + eps);
            }
            for (int32_t h = 0; h < hidden_dim; ++h) {
                mb1[h] = beta1 * mb1[h] + (1.0f - beta1) * gb1[h];
                vb1[h] = beta2 * vb1[h] + (1.0f - beta2) * gb1[h] * gb1[h];
                out_b1[h] -= step_lr * mb1[h] / (std::sqrt(vb1[h]) + eps);

                mW2[h] = beta1 * mW2[h] + (1.0f - beta1) * gW2[h];
                vW2[h] = beta2 * vW2[h] + (1.0f - beta2) * gW2[h] * gW2[h];
                out_W2[h] = out_W2[h] * (1.0f - cur_lr * weight_decay) - step_lr * mW2[h] / (std::sqrt(vW2[h]) + eps);
            }
            mb2 = beta1 * mb2 + (1.0f - beta1) * gb2;
            vb2 = beta2 * vb2 + (1.0f - beta2) * gb2 * gb2;
            out_b2[0] -= step_lr * mb2 / (std::sqrt(vb2) + eps);
        }
    }
}

DXGB_API void predict_mlp_cpp(
    const float* X,
    int32_t n_samples,
    int32_t n_features,
    int32_t hidden_dim,
    const float* mean,
    const float* inv_std,
    const float* W1,
    const float* b1,
    const float* W2,
    const float* b2,
    float scale,
    float* out
) {
    auto work = [&](int32_t rs, int32_t re) {
        std::vector<float> h_buf(hidden_dim);
        for (int32_t i = rs; i < re; ++i) {
            const float* xr = X + static_cast<size_t>(i) * n_features;
            std::memcpy(h_buf.data(), b1, static_cast<size_t>(hidden_dim) * sizeof(float));
            for (int32_t j = 0; j < n_features; ++j) {
                float v = xr[j];
                if (std::isnan(v) || !std::isfinite(v)) continue;
                float z = std::max(-6.0f, std::min(6.0f, (v - mean[j]) * inv_std[j]));
                if (z == 0.0f) continue;
                const float* w1_row = W1 + j * hidden_dim;
                for (int32_t h = 0; h < hidden_dim; ++h) {
                    h_buf[h] += z * w1_row[h];
                }
            }
            float acc = b2[0];
            for (int32_t h = 0; h < hidden_dim; ++h) {
                float z = h_buf[h];
                float sig = 1.0f / (1.0f + std::exp(-std::max(-20.0f, std::min(20.0f, z))));
                acc += (z * sig) * W2[h];
            }
            out[i] += scale * acc;
        }
    };
    ThreadPool& pool = global_pool();
    if (pool.num_threads() > 1 && n_samples >= 2048) {
        int32_t n_chunks = std::min(pool.num_threads() * 2, (n_samples + 511) / 512);
        int32_t chunk_sz = (n_samples + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [&](int32_t c) {
            int32_t rs = c * chunk_sz;
            int32_t re = std::min(n_samples, rs + chunk_sz);
            if (rs < re) work(rs, re);
        });
    } else {
        work(0, n_samples);
    }
}



DXGB_API void predict_contributions_cpp(
    const float* X,
    int32_t n_samples,
    int32_t n_features,
    const int32_t* offsets,
    int32_t n_trees,
    const int32_t* feature,
    const float* threshold,
    const int32_t* left,
    const int32_t* right,
    const float* value,
    const uint8_t* default_left,
    float lr,
    float base_score,
    float* out  // [n_samples * (n_features + 1)]
) {
    int32_t stride = n_features + 1;
    auto work = [&](int32_t rs, int32_t re) {
        for (int32_t i = rs; i < re; ++i) {
            const float* x_row = X + static_cast<size_t>(i) * n_features;
            float* o_row = out + static_cast<size_t>(i) * stride;
            std::memset(o_row, 0, static_cast<size_t>(stride) * sizeof(float));
            o_row[n_features] = base_score;
            for (int32_t t = 0; t < n_trees; ++t) {
                int32_t s = offsets[t];
                int32_t n_nodes = offsets[t + 1] - s;
                const int32_t* tf = feature + s;
                const float* tth = threshold + s;
                const int32_t* tl = left + s;
                const int32_t* tr = right + s;
                const float* tv = value + s;
                const uint8_t* tdl = default_left + s;
                int32_t node = 0;
                o_row[n_features] += lr * tv[0];
                for (int32_t step = 0; step < n_nodes; ++step) {
                    int32_t f = tf[node];
                    if (f < 0) break;
                    float v = x_row[f];
                    bool go_left = std::isnan(v) ? (tdl[node] == 1) : (v <= tth[node]);
                    int32_t nxt = go_left ? tl[node] : tr[node];
                    o_row[f] += lr * (tv[nxt] - tv[node]);
                    node = nxt;
                }
            }
        }
    };
    ThreadPool& pool = global_pool();
    if (pool.num_threads() > 1 && n_samples >= 2048) {
        int32_t n_chunks = std::min(pool.num_threads() * 2, (n_samples + 511) / 512);
        int32_t chunk_sz = (n_samples + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [&](int32_t c) {
            int32_t rs = c * chunk_sz;
            int32_t re = std::min(n_samples, rs + chunk_sz);
            if (rs < re) work(rs, re);
        });
    } else {
        work(0, n_samples);
    }
}



// ============================================================================
// Joint K-Class C++17 Softmax Gradient Boosting (scales to 50-100+ classes)
// ============================================================================

DXGB_API int32_t fit_multiclass_cpp(
    const float* X,
    const uint8_t* X_q,
    const int32_t* y_cls,        // integer class labels in [0, n_classes)
    const float* sample_weight,  // nullable
    int32_t n_samples,
    int32_t n_features,
    int32_t n_classes,
    const float* bin_edges,
    const int32_t* bin_offsets,
    int32_t n_estimators,
    float lr,
    int32_t max_depth,
    double min_child_weight,
    double subsample,
    double colsample_bytree,
    double reg_lambda,
    double reg_alpha,
    double gamma,
    uint64_t seed,
    // Pre-allocated flat output buffers (capacity = n_estimators * n_classes * ((1<<(max_depth+1))-1))
    int32_t* out_offsets,  // size n_estimators * n_classes + 1
    int32_t* out_feature,
    float* out_threshold,
    int32_t* out_left,
    int32_t* out_right,
    float* out_value,
    uint8_t* out_default_left,
    float* out_gain
) {
    std::mt19937_64 rng(seed);
    int32_t n_sub = (subsample < 1.0) ? std::max(1, static_cast<int32_t>(std::llround(subsample * n_samples))) : n_samples;
    int32_t n_col = (colsample_bytree < 1.0) ? std::max(1, static_cast<int32_t>(std::llround(colsample_bytree * n_features))) : n_features;

    std::vector<int32_t> row_pool(n_samples);
    for (int32_t i = 0; i < n_samples; ++i) row_pool[i] = i;
    std::vector<int32_t> col_pool(n_features);
    for (int32_t j = 0; j < n_features; ++j) col_pool[j] = j;

    // Joint logits matrix [n_samples * n_classes]
    std::vector<float> logits(static_cast<size_t>(n_samples) * n_classes, 0.0f);
    std::vector<float> probs(static_cast<size_t>(n_samples) * n_classes, 0.0f);
    std::vector<float> grad(n_samples);
    std::vector<float> hess(n_samples);
    std::vector<float> leaf_buf(n_samples);
    std::vector<uint8_t> in_bag(n_samples);

    out_offsets[0] = 0;
    int32_t cursor = 0;
    int32_t tree_idx = 0;

    for (int32_t t = 0; t < n_estimators; ++t) {
        // Compute joint softmax probabilities across all K classes per row
        for (int32_t i = 0; i < n_samples; ++i) {
            const float* lr_row = logits.data() + static_cast<size_t>(i) * n_classes;
            float* pr_row = probs.data() + static_cast<size_t>(i) * n_classes;
            float max_z = lr_row[0];
            for (int32_t k = 1; k < n_classes; ++k) {
                if (lr_row[k] > max_z) max_z = lr_row[k];
            }
            float sum_e = 0.0f;
            for (int32_t k = 0; k < n_classes; ++k) {
                float e = std::exp(std::max(-30.0f, lr_row[k] - max_z));
                pr_row[k] = e;
                sum_e += e;
            }
            float inv_s = 1.0f / std::max(sum_e, 1e-12f);
            for (int32_t k = 0; k < n_classes; ++k) pr_row[k] *= inv_s;
        }

        // Row subsampling shared across classes in this round
        if (n_sub < n_samples) {
            for (int32_t i = 0; i < n_sub; ++i) {
                int32_t j = i + static_cast<int32_t>(rng() % static_cast<uint64_t>(n_samples - i));
                std::swap(row_pool[i], row_pool[j]);
            }
            in_bag.assign(n_samples, 0);
            for (int32_t i = 0; i < n_sub; ++i) in_bag[row_pool[i]] = 1;
        }

        for (int32_t k = 0; k < n_classes; ++k) {
            if (n_col < n_features) {
                for (int32_t i = 0; i < n_col; ++i) {
                    int32_t j = i + static_cast<int32_t>(rng() % static_cast<uint64_t>(n_features - i));
                    std::swap(col_pool[i], col_pool[j]);
                }
            }

            // Exact 2nd-order softmax gradient & diagonal Hessian: h = 2 * p * (1 - p)
            for (int32_t i = 0; i < n_samples; ++i) {
                float p = probs[static_cast<size_t>(i) * n_classes + k];
                float g = p - ((y_cls[i] == k) ? 1.0f : 0.0f);
                float h = std::max(2.0f * p * (1.0f - p), 1e-6f);
                if (sample_weight != nullptr) {
                    float w = sample_weight[i];
                    g *= w;
                    h *= w;
                }
                grad[i] = g;
                hess[i] = h;
            }

            TreeBuilder tb;
            tb.X_q = X_q;
            tb.n_samples = n_samples;
            tb.n_features = n_features;
            tb.grad = grad.data();
            tb.hess = hess.data();
            tb.bin_edges = bin_edges;
            tb.bin_offsets = bin_offsets;
            tb.feat_indices = col_pool.data();
            tb.n_cand_feats = n_col;
            tb.max_depth = max_depth;
            tb.min_child_weight = min_child_weight;
            tb.reg_lambda = reg_lambda;
            tb.reg_alpha = reg_alpha;
            tb.gamma = gamma;
            tb.out_feature = out_feature + cursor;
            tb.out_threshold = out_threshold + cursor;
            tb.out_left = out_left + cursor;
            tb.out_right = out_right + cursor;
            tb.out_value = out_value + cursor;
            tb.out_default_left = out_default_left + cursor;
            tb.out_gain = out_gain + cursor;
            tb.train_leaf_out = leaf_buf.data();

            tb.init_hist_layout();
            tb.idx.assign(row_pool.begin(), row_pool.begin() + n_sub);

            double G_root = 0.0, H_root = 0.0;
            for (int32_t i = 0; i < n_sub; ++i) {
                G_root += static_cast<double>(grad[tb.idx[i]]);
                H_root += static_cast<double>(hess[tb.idx[i]]);
            }
            tb.build_node(0, n_sub, 0, nullptr, G_root, H_root);
            int32_t n_nodes = tb.n_nodes;

            if (n_sub < n_samples) {
                for (int32_t i = 0; i < n_samples; ++i) {
                    if (!in_bag[i]) {
                        float v = 0.0f;
                        predict_single_row_add(
                            X + static_cast<size_t>(i) * n_features,
                            out_feature + cursor,
                            out_threshold + cursor,
                            out_left + cursor,
                            out_right + cursor,
                            out_value + cursor,
                            out_default_left + cursor,
                            n_nodes,
                            1.0f,
                            v
                        );
                        leaf_buf[i] = v;
                    }
                }
            }

            for (int32_t i = 0; i < n_samples; ++i) {
                logits[static_cast<size_t>(i) * n_classes + k] += lr * leaf_buf[i];
            }

            cursor += n_nodes;
            ++tree_idx;
            out_offsets[tree_idx] = cursor;
        }
    }
    return tree_idx;
}

DXGB_API void predict_multiclass_cpp(
    const float* X,
    int32_t n_samples,
    int32_t n_features,
    int32_t n_classes,
    const int32_t* offsets,
    int32_t n_trees,
    const int32_t* feature,
    const float* threshold,
    const int32_t* left,
    const int32_t* right,
    const float* value,
    const uint8_t* default_left,
    float lr,
    float* out_proba  // [n_samples * n_classes]
) {
    auto work = [&](int32_t rs, int32_t re) {
        std::vector<float> row_logits(n_classes);
        for (int32_t i = rs; i < re; ++i) {
            const float* x_row = X + static_cast<size_t>(i) * n_features;
            std::fill(row_logits.begin(), row_logits.end(), 0.0f);
            for (int32_t t = 0; t < n_trees; ++t) {
                int32_t k = t % n_classes;
                int32_t s = offsets[t];
                int32_t n_nodes = offsets[t + 1] - s;
                predict_single_row_add(
                    x_row,
                    feature + s,
                    threshold + s,
                    left + s,
                    right + s,
                    value + s,
                    default_left + s,
                    n_nodes,
                    lr,
                    row_logits[k]
                );
            }
            float max_z = row_logits[0];
            for (int32_t k = 1; k < n_classes; ++k) {
                if (row_logits[k] > max_z) max_z = row_logits[k];
            }
            float sum_e = 0.0f;
            float* dst = out_proba + static_cast<size_t>(i) * n_classes;
            for (int32_t k = 0; k < n_classes; ++k) {
                float e = std::exp(std::max(-30.0f, row_logits[k] - max_z));
                dst[k] = e;
                sum_e += e;
            }
            float inv_s = 1.0f / std::max(sum_e, 1e-12f);
            for (int32_t k = 0; k < n_classes; ++k) dst[k] *= inv_s;
        }
    };
    ThreadPool& pool = global_pool();
    if (pool.num_threads() > 1 && n_samples >= 2048) {
        int32_t n_chunks = std::min(pool.num_threads() * 2, (n_samples + 511) / 512);
        int32_t chunk_sz = (n_samples + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [&](int32_t c) {
            int32_t rs = c * chunk_sz;
            int32_t re = std::min(n_samples, rs + chunk_sz);
            if (rs < re) work(rs, re);
        });
    } else {
        work(0, n_samples);
    }
}

// ============================================================================
// ACOB v2.1: 6-Moment Histogram Covariance & Confidence-Guided Split Selection
// ============================================================================
// Quantities per bin: count, sum(g), sum(h), sum(g^2), sum(h^2), sum(g*h)
// Reconstructs exact 4x4 sample covariance C_s of z_i = [1_L g, 1_L h, 1_R g, 1_R h]
// in O(1) per candidate split with finite-population correction (n^2 / m) * (1 - m / n).

DXGB_API void acob_pilot_eval_cpp(
    const uint8_t* X_q,
    const int32_t* sample_indices,
    int32_t n_node,
    int32_t n_features,
    const float* grad,
    const float* hess,
    const int32_t* bin_offsets,
    int32_t pilot_m,
    double reg_lambda,
    double reg_alpha,
    double gamma_split,
    double z_crit,               // e.g. z_{1 - delta/M}
    uint64_t seed,
    // Output: best certified split & stats
    int32_t* out_best_feat,
    int32_t* out_best_bin,
    int32_t* out_certified,      // 1 if LCB(s1) > 0 && LCB(s1) > max_{s != s1} UCB(s)
    double* out_best_gain,
    double* out_best_var
) {
    *out_best_feat = -1;
    *out_best_bin = -1;
    *out_certified = 0;
    *out_best_gain = -1e30;
    *out_best_var = 0.0;

    if (n_node < 4 || pilot_m < 4) return;
    int32_t m = std::min(pilot_m, n_node);

    // Simple random sample without replacement via partial Fisher-Yates
    std::vector<int32_t> pool(sample_indices, sample_indices + n_node);
    if (m < n_node) {
        std::mt19937_64 rng(seed);
        for (int32_t i = 0; i < m; ++i) {
            int32_t j = i + static_cast<int32_t>(rng() % static_cast<uint64_t>(n_node - i));
            std::swap(pool[i], pool[j]);
        }
    }

    // Build 6-moment histograms per feature: G, H, G2, H2, GH (ignoring NAN_BIN for finite split eval)
    std::vector<int32_t> h_off(n_features + 1, 0);
    for (int32_t f = 0; f < n_features; ++f) {
        int32_t n_e = bin_offsets[f + 1] - bin_offsets[f];
        h_off[f + 1] = h_off[f] + ((n_e > 0) ? (n_e + 1) : 0);
    }
    int32_t total_bins = h_off[n_features];
    if (total_bins < 2) return;

    std::vector<double> mG(total_bins, 0.0), mH(total_bins, 0.0);
    std::vector<double> mG2(total_bins, 0.0), mH2(total_bins, 0.0), mGH(total_bins, 0.0);

    for (int32_t p = 0; p < m; ++p) {
        int32_t row = pool[p];
        double g = static_cast<double>(grad[row]);
        double h = static_cast<double>(hess[row]);
        double g2 = g * g, h2 = h * h, gh = g * h;
        const uint8_t* x_row = X_q + static_cast<size_t>(row) * n_features;
        for (int32_t f = 0; f < n_features; ++f) {
            int32_t off = h_off[f];
            if (h_off[f + 1] == off) continue;
            uint8_t b = x_row[f];
            if (b == NAN_BIN) continue;
            mG[off + b] += g;
            mH[off + b] += h;
            mG2[off + b] += g2;
            mH2[off + b] += h2;
            mGH[off + b] += gh;
        }
    }

    double scale = static_cast<double>(n_node) / static_cast<double>(m);
    double fpc = (m < n_node) ? (static_cast<double>(n_node) * static_cast<double>(n_node) / static_cast<double>(m)) * (1.0 - static_cast<double>(m) / static_cast<double>(n_node)) : 0.0;
    double inv_m = 1.0 / static_cast<double>(m);
    double inv_m1 = (m > 1) ? (1.0 / static_cast<double>(m - 1)) : 0.0;

    double best_gain = -1e30, best_lcb = -1e30, best_var = 0.0;
    double second_ucb = -1e30;
    int32_t best_f = -1, best_b = -1;

    for (int32_t f = 0; f < n_features; ++f) {
        int32_t off = h_off[f];
        int32_t n_bins = h_off[f + 1] - off;
        if (n_bins < 2) continue;

        double tG = 0.0, tH = 0.0, tG2 = 0.0, tH2 = 0.0, tGH = 0.0;
        for (int32_t b = 0; b < n_bins; ++b) {
            tG += mG[off + b]; tH += mH[off + b];
            tG2 += mG2[off + b]; tH2 += mH2[off + b]; tGH += mGH[off + b];
        }

        double lG = 0.0, lH = 0.0, lG2 = 0.0, lH2 = 0.0, lGH = 0.0;
        for (int32_t b = 0; b < n_bins - 1; ++b) {
            lG += mG[off + b]; lH += mH[off + b];
            lG2 += mG2[off + b]; lH2 += mH2[off + b]; lGH += mGH[off + b];

            double rG = tG - lG, rH = tH - lH;
            double rG2 = tG2 - lG2, rH2 = tH2 - lH2, rGH = tGH - lGH;

            // Estimated full-node totals
            double GL = scale * lG, HL = scale * lH;
            double GR = scale * rG, HR = scale * rH;
            double GP = GL + GR, HP = HL + HR;

            double UL = soft_threshold(GL, reg_alpha);
            double UR = soft_threshold(GR, reg_alpha);
            double UP = soft_threshold(GP, reg_alpha);
            double AL = HL + reg_lambda, AR = HR + reg_lambda, AP = HP + reg_lambda;

            double gain = 0.5 * ((UL * UL) / AL + (UR * UR) / AR - (UP * UP) / AP) - gamma_split;

            // Exact C^1 gradient wrt theta = [GL, HL, GR, HR]
            double d0 = (UL / AL) - (UP / AP);
            double d1 = -(UL * UL) / (2.0 * AL * AL) + (UP * UP) / (2.0 * AP * AP);
            double d2 = (UR / AR) - (UP / AP);
            double d3 = -(UR * UR) / (2.0 * AR * AR) + (UP * UP) / (2.0 * AP * AP);

            // O(1) variance reconstruction using disjoint L/R moments:
            // d^T C d = (1/(m-1)) * (sum_L (d0 g + d1 h)^2 + sum_R (d2 g + d3 h)^2 - m * (mean(d^T z))^2)
            double quad_L = d0 * d0 * lG2 + 2.0 * d0 * d1 * lGH + d1 * d1 * lH2;
            double quad_R = d2 * d2 * rG2 + 2.0 * d2 * d3 * rGH + d3 * d3 * rH2;
            double sum_dz = d0 * lG + d1 * lH + d2 * rG + d3 * rH;
            double c_quad = std::max(0.0, (quad_L + quad_R - inv_m * sum_dz * sum_dz) * inv_m1);
            double var = fpc * c_quad;
            double half_w = z_crit * std::sqrt(var);
            double lcb = gain - half_w;
            double ucb = gain + half_w;

            if (gain > best_gain) {
                if (best_f != -1) {
                    double prev_ucb = best_gain + z_crit * std::sqrt(best_var);
                    if (prev_ucb > second_ucb) second_ucb = prev_ucb;
                }
                best_gain = gain;
                best_lcb = lcb;
                best_var = var;
                best_f = f;
                best_b = b;
            } else if (ucb > second_ucb) {
                second_ucb = ucb;
            }
        }
    }

    *out_best_feat = best_f;
    *out_best_bin = best_b;
    *out_best_gain = best_gain;
    *out_best_var = best_var;
    if (best_f != -1 && best_lcb > 0.0 && (second_ucb == -1e30 || best_lcb > second_ucb)) {
        *out_certified = 1;
    }
}

// ============================================================================
// Phase 3: CatBoost-style Ordered Target Statistics (OTS) in O(N) C++17
// ============================================================================
// Computes leak-free prefix target encoding over a random permutation sigma:
//   OTS[i] = (sum_{k: sigma(k) < sigma(i), cat(k)==cat(i)} y_k + a0 * prior) / (cnt + a0)
// Also writes full-data posterior statistics into out_cat_enc[n_cats] for inference.

DXGB_API void ordered_target_encode_cpp(
    const int32_t* cat_ids,  // [n_samples], values in [0, n_cats - 1] or < 0 for missing
    const float* y,          // [n_samples]
    int32_t n_samples,
    int32_t n_cats,
    float prior,
    float a0,
    uint64_t seed,
    float* out_train_enc,    // [n_samples]
    float* out_cat_enc       // [n_cats] (nullable)
) {
    if (n_samples <= 0) return;
    const double d_prior = static_cast<double>(prior);
    const double d_a0 = static_cast<double>(a0);

    std::vector<int32_t> perm(n_samples);
    for (int32_t i = 0; i < n_samples; ++i) perm[i] = i;
    std::mt19937_64 rng(seed);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<double> sum_y(static_cast<size_t>(std::max(1, n_cats)), 0.0);
    std::vector<int32_t> cnt_y(static_cast<size_t>(std::max(1, n_cats)), 0);

    for (int32_t step = 0; step < n_samples; ++step) {
        int32_t row = perm[step];
        int32_t c = cat_ids[row];
        if (c >= 0 && c < n_cats) {
            out_train_enc[row] = static_cast<float>(
                (sum_y[c] + d_a0 * d_prior) / (static_cast<double>(cnt_y[c]) + d_a0)
            );
            sum_y[c] += static_cast<double>(y[row]);
            cnt_y[c] += 1;
        } else {
            out_train_enc[row] = prior;
        }
    }

    if (out_cat_enc != nullptr && n_cats > 0) {
        for (int32_t c = 0; c < n_cats; ++c) {
            out_cat_enc[c] = static_cast<float>(
                (sum_y[c] + d_a0 * d_prior) / (static_cast<double>(cnt_y[c]) + d_a0)
            );
        }
    }
}
