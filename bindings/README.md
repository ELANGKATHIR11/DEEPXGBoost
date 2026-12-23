# D-Boost Multi-Language Bindings

D-Boost uses **one high-performance C++17 + CUDA core engine** (`src/deepxgboost/_core.cpp` and `_core_cuda.cu`) with a stable `extern "C"` ABI — the same architecture used by XGBoost and LightGBM. Every language binding below calls the exact same compiled core so math, speed, and model format stay identical across languages.

```text
                    +----------------------------------+
                    |  C++17 / CUDA Core Engine        |
                    |  (_core.cpp / _core_cuda.cu)     |
                    +----------------+-----------------+
                                     | C ABI (extern "C")
        +-------------+--------------+--------------+-------------+
        |             |              |              |             |
     Python         Rust           Java             R         C++ direct
  src/deepxgboost  bindings/rust  bindings/java  bindings/r   _core.dll/.so
```

## Languages
| Language | Location | Status |
|---|---|---|
| **C++17 / CUDA** | `src/deepxgboost/_core.cpp`, `_core_cuda.cu` | Production core (compiled via `scripts/build_cpp.py` / `nvcc`) |
| **Python** | `src/deepxgboost/` | Production (`ctypes` to `_core.{dll,so,dylib}`) |
| **Rust** | `bindings/rust/` | FFI crate scaffold (`DBoostModel::predict`) |
| **Java** | `bindings/java/DBoost.java` | JNI/Panama native interface scaffold |
| **R** | `bindings/r/dboost.R` | `dyn.load` + `.C` wrapper scaffold |
