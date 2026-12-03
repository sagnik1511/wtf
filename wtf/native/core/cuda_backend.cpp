#include "cuda_backend.hpp"
#include <array>
#include <chrono>
#include <cstring>
#include <list>
#include <mutex>
#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif
namespace wtfcore {
namespace {
thread_local CudaBackend *active_backend = nullptr;
constexpr std::size_t stat_count = 12;
using Clock = std::chrono::steady_clock;
struct Library {
    void *handle = nullptr;
    ~Library() {
#if defined(__linux__) || defined(__APPLE__)
        if (handle)
            dlclose(handle);
#endif
    }
    template <class T> T symbol(const char *name) const {
#if defined(__linux__) || defined(__APPLE__)
        auto found = dlsym(handle, name);
        if (found)
            return reinterpret_cast<T>(found);
#endif
        throw std::runtime_error(std::string("Missing native CUDA symbol ") +
                                 name +
                                 "; rebuild python -m wtf.native.cuda_build");
    }
};
std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::runtime_error("Native CUDA workspace size overflow");
    return a * b;
}
std::vector<int> architecture(const std::vector<CudaLayerView> &layers) {
    if (layers.empty() || layers.size() > 16)
        throw std::runtime_error("Native CUDA dense layer count must be 1..16");
    std::vector<int> sizes;
    for (const auto &layer : layers) {
        if (!layer.weights || !layer.bias || layer.bias->empty() ||
            layer.bias->size() > 4096 || layer.weights->empty() ||
            layer.weights->size() % layer.bias->size())
            throw std::runtime_error("Invalid native CUDA dense layer shape");
        auto inputs = layer.weights->size() / layer.bias->size();
        if (!inputs || inputs > 4096 ||
            (!sizes.empty() && sizes.back() != static_cast<int>(inputs)))
            throw std::runtime_error("Disconnected native CUDA dense layers");
        if (sizes.empty())
            sizes.push_back(static_cast<int>(inputs));
        sizes.push_back(static_cast<int>(layer.bias->size()));
    }
    return sizes;
}
void flatten(const CudaBatch &rows, std::size_t width,
             std::vector<double> &out) {
    out.resize(product(rows.size(), width));
    std::size_t offset = 0;
    for (const auto &row : rows) {
        if (row.size() != width)
            throw std::runtime_error("Native CUDA batch width mismatch");
        for (double value : row) {
            if (!std::isfinite(value))
                throw std::runtime_error("Nonfinite native CUDA input/delta");
            out[offset++] = value;
        }
    }
}
} // namespace
struct CudaBackend::Impl {
    using Create = void *(*)(const int *, int, int, int, int);
    using Destroy = void (*)(void *);
    using Forward = int (*)(void *, const float *, const double *, double *);
    using Backward = int (*)(void *, const float *, const double *,
                             const double *, double *);
    using Statistics = int (*)(void *, double *);
    using Bytes = std::size_t (*)(void *);
    Library library;
    mutable std::mutex mutex;
    Create create = nullptr;
    Destroy destroy = nullptr;
    Forward forward = nullptr;
    Backward backward = nullptr;
    Statistics statistics = nullptr;
    Bytes bytes = nullptr, pinned_bytes = nullptr;
    int dense_abi = 1;
    const char *(*error)() = nullptr;
    bool fp32 = false, profile = false, actual_cuda = false;
    std::string device_name;
    std::size_t budget = 0, live = 0, peak = 0, live_pinned = 0,
                peak_pinned = 0;
    std::uint64_t creations = 0, hits = 0, evictions = 0;
    double forward_wall = 0, backward_wall = 0;
    std::array<double, stat_count> retired{};
    struct Entry {
        std::vector<int> sizes;
        int batch = 0;
        void *workspace = nullptr;
        Destroy destroy = nullptr;
        std::size_t resident = 0, device = 0, pinned = 0;
        bool packed = false;
        std::vector<float> parameters;
        std::vector<double> inputs, deltas, output, gradient;
        ~Entry() {
            if (workspace)
                destroy(workspace);
        }
    };
    // Declared after Library: workspaces are destroyed before unloading their
    // ABI.
    std::list<Entry> entries;
    explicit Impl(const Value &options) {
        const auto precision = options.text("precision", "fp64");
        if (precision != "fp64" && precision != "fp32")
            throw std::runtime_error(
                "Native CUDA precision must be fp64 or fp32");
        fp32 = precision == "fp32";
        profile = options.flag("profile");
        const double mb = options.num("workspace_mb", 32);
        if (!std::isfinite(mb) || mb < 1 || mb > 4096)
            throw std::runtime_error(
                "Native CUDA workspace_mb must be 1..4096");
        budget = static_cast<std::size_t>(mb * 1024 * 1024);
        const auto path = options.text("library");
        if (path.empty())
            throw std::runtime_error(
                "Native CUDA requires an explicit kernel library path");
#if defined(__linux__) || defined(__APPLE__)
        library.handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!library.handle)
            throw std::runtime_error(
                std::string("Cannot load native CUDA library: ") + dlerror());
#else
        throw std::runtime_error(
            "Native CUDA requires Linux with an NVIDIA runtime");
#endif
        dense_abi = library.symbol<int (*)()>("wtf_cuda_dense_api_version")();
        if (dense_abi != 1 && dense_abi != 2)
            throw std::runtime_error(
                "Native CUDA dense ABI 1 or 2 required; rebuild kernels");
        int kind = library.symbol<int (*)()>("wtf_cuda_dense_backend_kind")();
        if (kind != 0 && kind != 1)
            throw std::runtime_error("Unknown native CUDA backend kind");
        actual_cuda = kind == 1;
#if !defined(__linux__)
        if (actual_cuda)
            throw std::runtime_error(
                "CUDA execution requires Linux/NVIDIA; this platform supports "
                "only explicit test oracles");
#endif
        error = library.symbol<const char *(*)()>("wtf_cuda_error");
        char name[256] = {};
        if (library.symbol<int (*)(char *, int)>("wtf_cuda_probe")(
                name, sizeof(name)))
            fail("probe");
        device_name = name;
        create = library.symbol<Create>("wtf_cuda_dense_create");
        destroy = library.symbol<Destroy>("wtf_cuda_dense_destroy");
        forward = library.symbol<Forward>("wtf_cuda_dense_forward");
        backward = library.symbol<Backward>("wtf_cuda_dense_backward");
        statistics = library.symbol<Statistics>("wtf_cuda_dense_stats");
        bytes = library.symbol<Bytes>("wtf_cuda_dense_bytes");
        if (dense_abi >= 2)
            pinned_bytes = library.symbol<Bytes>("wtf_cuda_dense_pinned_bytes");
    }
    [[noreturn]] void fail(const char *stage) const {
        const char *detail = error ? error() : "unknown kernel error";
        throw std::runtime_error(std::string("Native CUDA ") + stage +
                                 " failed: " + detail);
    }
    void retire() {
        auto &entry = entries.back();
        std::array<double, stat_count> values{};
        if (statistics(entry.workspace, values.data()))
            fail("statistics");
        for (std::size_t i = 0; i < stat_count; ++i)
            retired[i] += values[i];
        live -= entry.resident;
        live_pinned -= entry.pinned;
        entries.pop_back();
        ++evictions;
    }
    Entry &workspace(const std::vector<int> &sizes, std::size_t batch) {
        if (!batch || batch > 4096)
            throw std::runtime_error("Native CUDA batch size must be 1..4096");
        for (auto it = entries.begin(); it != entries.end(); ++it)
            if (it->sizes == sizes && it->batch == static_cast<int>(batch)) {
                ++hits;
                entries.splice(entries.begin(), entries, it);
                return entries.front();
            }
        std::size_t parameters = 0, activations = 0;
        for (std::size_t i = 0; i + 1 < sizes.size(); ++i) {
            parameters +=
                product(static_cast<std::size_t>(sizes[i]) + 1, sizes[i + 1]);
            activations += sizes[i + 1];
        }
        const std::size_t real = fp32 ? sizeof(float) : sizeof(double);
        const std::size_t device =
            product(parameters, sizeof(float) + real) +
            product(batch, product(sizes.front() +
                                       (dense_abi >= 2 ? 2 : 1) * sizes.back() +
                                       2 * activations,
                                   real));
        const std::size_t input_bytes =
            product(batch, product(sizes.front(), real));
        const std::size_t output_bytes =
            product(batch, product(sizes.back(), real));
        const std::size_t pinned =
            dense_abi >= 2
                ? std::max(product(parameters, sizeof(float)),
                           std::max(input_bytes, output_bytes)) +
                      std::max(product(parameters, real), output_bytes)
                : 0;
        // Includes native packing buffers and the ABI's exact weight/input
        // caches.
        const std::size_t host =
            pinned +
            product(parameters, 2 * sizeof(float) + 2 * sizeof(double)) +
            product(batch, product(3 * sizes.front() + 3 * sizes.back(),
                                   sizeof(double)));
        if (device > budget || host > budget - device)
            throw std::runtime_error(
                "Native CUDA dense workspace exceeds --cuda-workspace-mb; "
                "increase budget or reduce minibatch/brain size");
        const std::size_t resident = device + host;
        while (!entries.empty() &&
               (live > budget - resident || entries.size() >= 64))
            retire();
        entries.emplace_front();
        auto &entry = entries.front();
        entry.destroy = destroy;
        try {
            entry.sizes = sizes;
            entry.batch = static_cast<int>(batch);
            entry.resident = resident;
            entry.parameters.resize(parameters);
            entry.inputs.resize(product(batch, sizes.front()));
            entry.deltas.resize(product(batch, sizes.back()));
            entry.output.resize(product(batch, sizes.back()));
            entry.gradient.resize(parameters);
            entry.workspace =
                create(sizes.data(), static_cast<int>(sizes.size() - 1),
                       static_cast<int>(batch), fp32, profile);
            if (!entry.workspace)
                fail("workspace creation");
            entry.device = bytes(entry.workspace);
            entry.pinned = pinned_bytes ? pinned_bytes(entry.workspace) : 0;
            if (entry.device > device || entry.pinned != pinned)
                throw std::runtime_error(
                    "Native CUDA library workspace exceeds declared allocation "
                    "contract");
        } catch (...) {
            entries.pop_front();
            throw;
        }
        live += resident;
        live_pinned += entry.pinned;
        peak = std::max(peak, live);
        peak_pinned = std::max(peak_pinned, live_pinned);
        ++creations;
        return entry;
    }
    void pack(Entry &entry, const std::vector<CudaLayerView> &layers) {
        std::size_t offset = 0;
        for (const auto &layer : layers)
            for (const auto *values : {layer.weights, layer.bias}) {
                const auto n = values->size() * sizeof(float);
                if (!entry.packed ||
                    std::memcmp(entry.parameters.data() + offset,
                                values->data(), n))
                    std::memcpy(entry.parameters.data() + offset,
                                values->data(), n);
                offset += values->size();
            }
        entry.packed = true;
    }
};
CudaBackend::CudaBackend(const Value &options)
    : impl_(std::make_unique<Impl>(options)) {}
CudaBackend::~CudaBackend() = default;
CudaBackend *CudaBackend::current() noexcept { return active_backend; }
ScopedCudaBackend::ScopedCudaBackend(CudaBackend *backend) noexcept
    : previous_(active_backend) {
    active_backend = backend;
}
ScopedCudaBackend::~ScopedCudaBackend() { active_backend = previous_; }
CudaBatch CudaBackend::forward(const std::vector<CudaLayerView> &layers,
                               const CudaBatch &inputs) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto started = Clock::now();
    auto sizes = architecture(layers);
    auto &entry = impl_->workspace(sizes, inputs.size());
    impl_->pack(entry, layers);
    flatten(inputs, sizes.front(), entry.inputs);
    if (impl_->forward(entry.workspace, entry.parameters.data(),
                       entry.inputs.data(), entry.output.data()))
        impl_->fail("forward");
    CudaBatch output(inputs.size(), std::vector<double>(sizes.back()));
    for (std::size_t i = 0; i < output.size(); ++i)
        std::copy_n(entry.output.begin() + i * sizes.back(), sizes.back(),
                    output[i].begin());
    impl_->forward_wall +=
        std::chrono::duration<double>(Clock::now() - started).count();
    return output;
}
CudaGradients CudaBackend::backward(const std::vector<CudaLayerView> &layers,
                                    const CudaBatch &inputs,
                                    const CudaBatch &deltas) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto started = Clock::now();
    auto sizes = architecture(layers);
    if (deltas.size() != inputs.size())
        throw std::runtime_error("Native CUDA delta batch mismatch");
    auto &entry = impl_->workspace(sizes, inputs.size());
    impl_->pack(entry, layers);
    flatten(inputs, sizes.front(), entry.inputs);
    flatten(deltas, sizes.back(), entry.deltas);
    if (impl_->backward(entry.workspace, entry.parameters.data(),
                        entry.inputs.data(), entry.deltas.data(),
                        entry.gradient.data()))
        impl_->fail("backward");
    CudaGradients gradients;
    std::size_t offset = 0;
    for (const auto &layer : layers) {
        CudaGradient gradient;
        gradient.w.assign(entry.gradient.begin() + offset,
                          entry.gradient.begin() + offset +
                              layer.weights->size());
        offset += layer.weights->size();
        gradient.b.assign(entry.gradient.begin() + offset,
                          entry.gradient.begin() + offset + layer.bias->size());
        offset += layer.bias->size();
        gradients.push_back(std::move(gradient));
    }
    impl_->backward_wall +=
        std::chrono::duration<double>(Clock::now() - started).count();
    return gradients;
}
Value CudaBackend::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto &state = *impl_;
    std::array<double, stat_count> totals = state.retired;
    std::size_t device = 0;
    for (const auto &entry : state.entries) {
        std::array<double, stat_count> values{};
        if (state.statistics(entry.workspace, values.data()))
            state.fail("statistics");
        for (std::size_t i = 0; i < stat_count; ++i)
            totals[i] += values[i];
        device += entry.device;
    }
    Value out = object(
        {{"backend", state.actual_cuda ? "cuda" : "cpu_oracle"},
         {"actual_cuda", state.actual_cuda},
         {"device_name", state.device_name},
         {"dense_abi_version", state.dense_abi},
         {"contiguous_outputs", state.dense_abi >= 2},
         {"pinned_staging", state.dense_abi >= 2},
         {"pinned_staging_bytes",
          static_cast<std::uint64_t>(state.live_pinned)},
         {"peak_pinned_staging_bytes",
          static_cast<std::uint64_t>(state.peak_pinned)},
         {"precision", state.fp32 ? "fp32" : "fp64"},
         {"profiled", state.profile},
         {"workspace_budget_bytes", static_cast<std::uint64_t>(state.budget)},
         {"workspace_bytes", static_cast<std::uint64_t>(state.live)},
         {"peak_workspace_bytes", static_cast<std::uint64_t>(state.peak)},
         {"device_bytes", static_cast<std::uint64_t>(device)},
         {"workspaces_cached",
          static_cast<std::uint64_t>(state.entries.size())},
         {"workspace_creations", state.creations},
         {"workspace_hits", state.hits},
         {"workspace_evictions", state.evictions},
         {"forward_wall_seconds", state.forward_wall},
         {"backward_wall_seconds", state.backward_wall}});
    const char *names[stat_count] = {"forward_calls",
                                     "backward_calls",
                                     "forward_samples",
                                     "backward_samples",
                                     "upload_bytes",
                                     "download_bytes",
                                     "weight_uploads",
                                     "weight_cache_hits",
                                     "tape_cache_hits",
                                     "forward_compute_seconds",
                                     "backward_compute_seconds",
                                     "recomputed_forwards"};
    for (std::size_t i = 0; i < stat_count; ++i)
        out[names[i]] = totals[i];
    return out;
}
} // namespace wtfcore
