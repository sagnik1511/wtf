// Host launch emulation of actual CUDA kernel bodies; no NVCC or GPU execution.

#include "dense.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
int fail(int code) { return code; }
int cudaMalloc(void **p, size_t n) {
    *p = std::malloc(n);
    return !*p;
}
int cudaFree(void *p) {
    std::free(p);
    return 0;
}
int cudaMemcpy(void *d, const void *s, size_t n, int) {
    std::memcpy(d, s, n);
    return 0;
}
int cudaMemcpy2D(void *d, size_t dp, const void *s, size_t sp, size_t w,
                 size_t h, int) {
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
    assert(wtf_cuda_dense_api_version() == 1);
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
                wtf_cuda_dense_destroy(w);
            }
    std::cout << "PASS host kernel emulation: 18 shape/batch/precision "
                 "combinations (not NVCC/GPU validation)\n";
}
