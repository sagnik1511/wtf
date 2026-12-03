#include "cuda_backend.hpp"
#include "dense.hpp"
#include <atomic>
#include <cassert>
#include <cstring>
#include <iostream>
#include <thread>
#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif
using namespace wtfcore;
std::vector<CudaLayerView> views(const DenseNetwork &network) {
    std::vector<CudaLayerView> out;
    for (const auto &layer : network.layers)
        out.push_back({&layer.weights, &layer.bias});
    return out;
}
void compare(const CudaBatch &left, const CudaBatch &right) {
    assert(left.size() == right.size());
    for (std::size_t i = 0; i < left.size(); ++i) {
        assert(left[i].size() == right[i].size());
        assert(!std::memcmp(left[i].data(), right[i].data(),
                            left[i].size() * sizeof(double)));
    }
}
int main(int argc, char **argv) {
    assert(argc == 2);
    Value options = object({{"library", argv[1]},
                            {"precision", "fp64"},
                            {"workspace_mb", 1},
                            {"profile", false}});
    CudaBackend backend(options);
    assert(!backend.stats().flag("actual_cuda"));
    assert(backend.stats().text("backend") == "cpu_oracle");
    assert(!CudaBackend::current());
    {
        ScopedCudaBackend outer(&backend);
        assert(CudaBackend::current() == &backend);
        {
            ScopedCudaBackend inner(nullptr);
            assert(!CudaBackend::current());
        }
        assert(CudaBackend::current() == &backend);
    }
    assert(!CudaBackend::current());
    DenseNetwork network;
    network.layers.push_back(
        {{.1f, -.2f, .3f, -.1f, .4f, .5f, -.3f, .2f, .1f, .6f, -.4f, .2f},
         {.1f, -.1f, .2f, .3f},
         3,
         false});
    network.layers.push_back(
        {{.3f, -.4f, .5f, -.2f, .2f, .6f, -.1f, .4f}, {.1f, -.3f}, 4, false});
    CudaBatch inputs{{.2, -.1, .7}, {-.3, .8, .1}, {.4, .5, -.2}},
        deltas{{.1, -.2}, {-.3, .4}, {.7, .2}};
    CudaBatch expected;
    for (const auto &row : inputs)
        expected.push_back(network.predict(row));
    compare(expected, backend.forward(views(network), inputs));
    auto reference = network.zeros();
    for (std::size_t i = 0; i < inputs.size(); ++i)
        network.accumulate_gradient(network.forward(inputs[i]), deltas[i],
                                    reference);
    auto actual = backend.backward(views(network), inputs, deltas);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        assert(actual[i].w == reference[i].w);
        assert(actual[i].b == reference[i].b);
    }
    assert(backend.stats().num("tape_cache_hits") >= 1);
    auto uploads = backend.stats().num("weight_uploads");
    network.layers[0].weights[0] = std::nextafter(
        network.layers[0].weights[0], std::numeric_limits<float>::infinity());
    expected.clear();
    for (const auto &row : inputs)
        expected.push_back(network.predict(row));
    compare(expected, backend.forward(views(network), inputs));
    assert(backend.stats().num("weight_uploads") == uploads + 1);
    DenseNetwork replacement = network;
    replacement.layers[0].bias[0] += .25f;
    expected.clear();
    for (const auto &row : inputs)
        expected.push_back(replacement.predict(row));
    compare(expected, backend.forward(views(replacement), inputs));
    expected.clear();
    for (const auto &row : inputs)
        expected.push_back(network.predict(row));
    compare(expected, backend.forward(views(network), inputs));
    bool rejected = false;
    try {
        backend.forward(views(network), {{1.0}});
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    assert(rejected);
    DenseNetwork big;
    big.layers.push_back({std::vector<float>(128 * 128, .01f),
                          std::vector<float>(128, .1f), 128, false});
    big.layers.push_back({std::vector<float>(64 * 128, .01f),
                          std::vector<float>(64, .1f), 128, false});
    backend.forward(views(big), CudaBatch(4, std::vector<double>(128, .1)));
    backend.forward(views(big), CudaBatch(5, std::vector<double>(128, .1)));
    assert(backend.stats().num("workspace_evictions") >= 1);
    assert(backend.stats().num("peak_workspace_bytes") <= 1024 * 1024);
    auto before = backend.stats().num("forward_calls");
    backend.forward(views(network), inputs);
    assert(backend.stats().num("forward_calls") == before + 1);
#if defined(__linux__) || defined(__APPLE__)
    auto library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(library);
    auto fail_next =
        reinterpret_cast<void (*)(int)>(dlsym(library, "wtf_oracle_fail_next"));
    assert(fail_next);
    fail_next(2);
    rejected = false;
    try {
        backend.backward(views(network), inputs, deltas);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    assert(rejected);
    backend.backward(views(network), inputs, deltas);
    auto version =
        reinterpret_cast<void (*)(int)>(dlsym(library, "wtf_oracle_version"));
    assert(version);
    version(99);
    rejected = false;
    try {
        CudaBackend old(options);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    assert(rejected);
    version(2);
    {
        CudaBackend tight(options);
        rejected = false;
        try {
            tight.forward(views(big),
                          CudaBatch(4, std::vector<double>(128, .1)));
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        assert(rejected); // ABI 1 fits here; ABI 2 must include pinned bytes.
        assert(tight.stats().num("workspace_creations") == 0);
        assert(tight.stats().num("pinned_staging_bytes") == 0);
        auto staged_options = options;
        staged_options["workspace_mb"] = 2;
        CudaBackend staged(staged_options);
        assert(staged.stats().integer("dense_abi_version") == 2);
        assert(staged.stats().flag("pinned_staging"));
        compare(expected, staged.forward(views(network), inputs));
        assert(staged.stats().num("pinned_staging_bytes") > 0);
        staged.forward(views(big), CudaBatch(4, std::vector<double>(128, .1)));
        staged.forward(views(big), CudaBatch(5, std::vector<double>(128, .1)));
        auto status = staged.stats();
        assert(status.num("workspace_evictions") >= 1);
        assert(status.num("peak_workspace_bytes") <= 2 * 1024 * 1024);
        assert(status.num("pinned_staging_bytes") <=
               status.num("workspace_bytes"));
        assert(status.num("peak_pinned_staging_bytes") >=
               status.num("pinned_staging_bytes"));
    }
    version(1);
    dlclose(library);
#endif
    std::atomic<bool> stop{false};
    std::thread reader([&] {
        while (!stop.load()) {
            auto status = backend.stats();
            assert(status.num("workspace_bytes") <=
                   status.num("workspace_budget_bytes"));
            std::this_thread::yield();
        }
    });
    for (int i = 0; i < 20; ++i) {
        backend.forward(views(network), inputs);
        backend.backward(views(network), inputs, deltas);
    }
    stop = true;
    reader.join();
    std::cout << "PASS CPU oracle: transport, SUM gradients, exact weight "
                 "bits, bounded LRU, TLS and errors\n";
}
