// Host launch emulation of actual CUDA kernel bodies; no NVCC or GPU execution.

#include "dense.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
#define __device__
#define __global__
using std::fabs;
using std::isfinite;
using std::tanh;
struct Index {
    int x = 0;
} blockIdx, blockDim, threadIdx;
using cudaEvent_t = int *;
constexpr int cudaSuccess = 0, cudaMemcpyHostToDevice = 1,
              cudaMemcpyDeviceToHost = 2;
thread_local char last_error[512] = "";
std::map<void *, size_t> device_allocations, pinned_allocations;
int allocation_countdown = -1, pinned_creations = 0, strided_copies = 0;
constexpr unsigned cudaHostAllocDefault = 0;
bool deny_allocation() {
    if (allocation_countdown < 0)
        return false;
    return allocation_countdown-- == 0;
}
int fail(int code) { return code; }
int cudaMalloc(void **p, size_t n) {
    *p = nullptr;
    if (deny_allocation())
        return 1;
    *p = std::malloc(n);
    if (*p)
        device_allocations[*p] = n;
    return !*p;
}
int cudaFree(void *p) {
    if (p)
        assert(device_allocations.erase(p) == 1);
    std::free(p);
    return 0;
}
int cudaHostAlloc(void **p, size_t n, unsigned) {
    *p = nullptr;
    if (deny_allocation())
        return 1;
    *p = std::malloc(n);
    if (*p) {
        pinned_allocations[*p] = n;
        ++pinned_creations;
    }
    return !*p;
}
int cudaFreeHost(void *p) {
    assert(p && pinned_allocations.erase(p) == 1);
    std::free(p);
    return 0;
}
int cudaMemcpy(void *d, const void *s, size_t n, int direction) {
    void *host =
        direction == cudaMemcpyHostToDevice ? const_cast<void *>(s) : d;
    assert(pinned_allocations.count(host) && pinned_allocations.at(host) >= n);
    std::memcpy(d, s, n);
    return 0;
}
int cudaMemcpy2D(void *d, size_t dp, const void *s, size_t sp, size_t w,
                 size_t h, int) {
    ++strided_copies;
    for (size_t i = 0; i < h; ++i)
        std::memcpy((char *)d + i * dp, (const char *)s + i * sp, w);
    return 0;
}
int cudaEventCreate(cudaEvent_t *p) {
    *p = new int;
    return 0;
}
int cudaEventDestroy(cudaEvent_t p) {
    delete p;
    return 0;
}
int cudaEventRecord(cudaEvent_t) { return 0; }
int cudaEventSynchronize(cudaEvent_t) { return 0; }
int cudaEventElapsedTime(float *p, cudaEvent_t, cudaEvent_t) {
    *p = 0;
    return 0;
}
int cudaGetLastError() { return 0; }
bool allocate(void **p, size_t n) { return !cudaMalloc(p, n); }
template <class T> bool allocate(T **p, size_t n) {
    return allocate((void **)p, n * sizeof(T));
}
template <class T> bool finite_output(const void *p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(((const T *)p)[i]))
            return false;
    return true;
}
template <class F, class... A>
void cpu_launch(F function, int grid, int block, A... args) {
    blockDim.x = block;
    for (blockIdx.x = 0; blockIdx.x < grid; ++blockIdx.x)
        for (threadIdx.x = 0; threadIdx.x < block; ++threadIdx.x)
            function(args...);
}

#include WTF_CUDA_EMULATED_HEADER

#include <cassert>
#include <iostream>
int main() {
    assert(wtf_cuda_dense_api_version() == 2);
    // Seven device allocations and both pinned allocations must clean up on
    // failure.
    int failure_sizes[] = {3, 4, 2};
    for (int failure = 0; failure < 9; ++failure) {
        allocation_countdown = failure;
        assert(!wtf_cuda_dense_create(failure_sizes, 2, 3, 0, 0));
        assert(device_allocations.empty() && pinned_allocations.empty());
    }
    allocation_countdown = -1;
    using namespace wtfcore;
    for (int layers : {1, 2, 3})
        for (int batch : {1, 3, 8})
            for (int fp32 : {0, 1}) {
                int sizes[] = {3, 4, 2, 5};
                DenseNetwork network;
                std::vector<float> params;
                for (int l = 0; l < layers; ++l) {
                    DenseLayer layer;
                    layer.inputs = sizes[l];
                    layer.weights.resize(sizes[l] * sizes[l + 1]);
                    layer.bias.resize(sizes[l + 1]);
                    for (size_t i = 0; i < layer.weights.size(); ++i)
                        layer.weights[i] = (int(i % 7) - 3) * .07f;
                    for (size_t i = 0; i < layer.bias.size(); ++i)
                        layer.bias[i] = (int(i) - 2) * .03f;
                    params.insert(params.end(), layer.weights.begin(),
                                  layer.weights.end());
                    params.insert(params.end(), layer.bias.begin(),
                                  layer.bias.end());
                    network.layers.push_back(layer);
                }
                std::vector<double> inputs(batch * sizes[0]),
                    outputs(batch * sizes[layers]), deltas(outputs.size()),
                    gradient(params.size());
                for (size_t i = 0; i < inputs.size(); ++i)
                    inputs[i] = (int(i % 9) - 4) * .13;
                for (size_t i = 0; i < deltas.size(); ++i)
                    deltas[i] = (int(i % 5) - 2) * .11;
                void *w = wtf_cuda_dense_create(sizes, layers, batch, fp32, 0);
                assert(w);
                const int initial_pins = pinned_creations;
                assert(pinned_allocations.size() == 2);
                size_t pinned_bytes = 0;
                for (const auto &allocation : pinned_allocations)
                    pinned_bytes += allocation.second;
                assert(wtf_cuda_dense_pinned_bytes(w) == pinned_bytes);
                size_t allocated_device = 0;
                for (const auto &allocation : device_allocations)
                    allocated_device += allocation.second;
                assert(wtf_cuda_dense_bytes(w) == allocated_device);
                assert(!wtf_cuda_dense_forward(w, params.data(), inputs.data(),
                                               outputs.data()));
                assert(!wtf_cuda_dense_backward(w, params.data(), inputs.data(),
                                                deltas.data(),
                                                gradient.data()));
                auto expected = network.zeros();
                for (int b = 0; b < batch; ++b) {
                    std::vector<double> x(inputs.begin() + b * sizes[0],
                                          inputs.begin() + (b + 1) * sizes[0]);
                    auto tape = network.forward(x);
                    for (int j = 0; j < sizes[layers]; ++j) {
                        double a = outputs[b * sizes[layers] + j],
                               v = tape.back()[j];
                        assert(fp32 ? std::abs(a - v) < 1e-6 : a == v);
                    }
                    network.accumulate_gradient(
                        tape,
                        std::vector<double>(deltas.begin() + b * sizes[layers],
                                            deltas.begin() +
                                                (b + 1) * sizes[layers]),
                        expected);
                }
                size_t offset = 0;
                for (auto &g : expected)
                    for (auto *values : {&g.w, &g.b})
                        for (double value : *values) {
                            double actual = gradient[offset++];
                            assert(fp32 ? std::abs(actual - value) < 1e-6
                                        : actual == value);
                        }
                // Backward overwrites download staging; cached forward must
                // still return the device's original contiguous outputs,
                // without allocation.
                auto original_outputs = outputs;
                std::fill(outputs.begin(), outputs.end(), -999.0);
                assert(!wtf_cuda_dense_forward(w, params.data(), inputs.data(),
                                               outputs.data()));
                assert(!std::memcmp(original_outputs.data(), outputs.data(),
                                    outputs.size() * sizeof(double)));
                assert(pinned_creations == initial_pins);
                params[0] += .1f;
                network.layers.front().weights.front() = params.front();
                assert(!wtf_cuda_dense_backward(w, params.data(), inputs.data(),
                                                deltas.data(),
                                                gradient.data()));
                expected = network.zeros();
                for (int b = 0; b < batch; ++b) {
                    std::vector<double> x(inputs.begin() + b * sizes[0],
                                          inputs.begin() + (b + 1) * sizes[0]);
                    network.accumulate_gradient(
                        network.forward(x),
                        std::vector<double>(deltas.begin() + b * sizes[layers],
                                            deltas.begin() +
                                                (b + 1) * sizes[layers]),
                        expected);
                }
                offset = 0;
                for (const auto &g : expected)
                    for (const auto *values : {&g.w, &g.b})
                        for (double value : *values) {
                            double actual = gradient[offset++];
                            assert(fp32 ? std::abs(actual - value) < 1e-6
                                        : actual == value);
                        }
                double stats[12] = {};
                assert(!wtf_cuda_dense_stats(w, stats));
                assert(stats[8] >= 1 && stats[11] == 1);
                assert(pinned_creations == initial_pins);
                assert(strided_copies == 0);
                wtf_cuda_dense_destroy(w);
                assert(pinned_allocations.empty() &&
                       device_allocations.empty());
            }
    std::cout << "PASS host kernel emulation: 18 shape/batch/precision "
                 "combinations (not NVCC/GPU validation)\n";
}
