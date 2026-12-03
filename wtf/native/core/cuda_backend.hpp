#pragma once
#include "value.hpp"
#include <memory>
namespace wtfcore {
// Views never own or share learner parameters. Every call checks complete bits.
struct CudaLayerView {
    const std::vector<float> *weights;
    const std::vector<float> *bias;
};
using CudaBatch = std::vector<std::vector<double>>;
struct CudaGradient {
    std::vector<double> w, b;
};
using CudaGradients = std::vector<CudaGradient>;
class CudaBackend {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    // library: absolute .so path; precision: fp64(default)/fp32; workspace_mb:
    // bounded LRU budget.
    explicit CudaBackend(const Value &options);
    ~CudaBackend();
    CudaBackend(const CudaBackend &) = delete;
    CudaBackend &operator=(const CudaBackend &) = delete;
    CudaBatch forward(const std::vector<CudaLayerView> &layers,
                      const CudaBatch &inputs);
    // Reduced SUM in original sample order; CPU owns objective/scaling/Adam/KL
    // gates.
    CudaGradients backward(const std::vector<CudaLayerView> &layers,
                           const CudaBatch &inputs,
                           const CudaBatch &output_deltas);
    Value stats() const;
    static CudaBackend *current() noexcept;
};
class ScopedCudaBackend {
    CudaBackend *previous_;

  public:
    explicit ScopedCudaBackend(CudaBackend *backend) noexcept;
    ~ScopedCudaBackend();
    ScopedCudaBackend(const ScopedCudaBackend &) = delete;
    ScopedCudaBackend &operator=(const ScopedCudaBackend &) = delete;
};
} // namespace wtfcore
