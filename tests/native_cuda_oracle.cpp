// Explicit CPU oracle for transport/learner tests; excluded from package
// artifacts.
#include "../_cuda_dense_abi.h"
#include "cuda_backend.hpp"
#include "dense.hpp"
#include <array>
#include <cstdio>
#include <cstring>
using namespace wtfcore;
namespace {
thread_local char message[256] = "";
thread_local int fail_next = 0, version = 1;
struct Oracle {
    DenseNetwork network;
    int batch = 0;
    bool ready = false;
    std::vector<unsigned char> simulated_pinned;
    std::vector<float> weights;
    std::vector<double> inputs;
    std::vector<DenseNetwork::Tape> tape;
    std::array<double, 12> stats{};
};
bool prepare(Oracle &w, const float *weights, const double *inputs,
             bool backward) {
    std::size_t parameters = 0;
    for (const auto &l : w.network.layers)
        parameters += l.weights.size() + l.bias.size();
    if (w.weights.size() != parameters ||
        std::memcmp(w.weights.data(), weights, parameters * sizeof(float))) {
        w.weights.assign(weights, weights + parameters);
        std::size_t offset = 0;
        for (auto &l : w.network.layers) {
            std::copy_n(weights + offset, l.weights.size(), l.weights.begin());
            offset += l.weights.size();
            std::copy_n(weights + offset, l.bias.size(), l.bias.begin());
            offset += l.bias.size();
        }
        w.ready = false;
        ++w.stats[6];
    } else
        ++w.stats[7];
    auto width = w.network.layers.front().inputs;
    std::size_t count = w.batch * width;
    bool same = w.inputs.size() == count &&
                !std::memcmp(w.inputs.data(), inputs, count * sizeof(double));
    if (w.ready && same) {
        ++w.stats[8];
        return true;
    }
    w.inputs.assign(inputs, inputs + count);
    w.tape.clear();
    for (int i = 0; i < w.batch; ++i)
        w.tape.push_back(w.network.forward(
            std::vector<double>(inputs + i * width, inputs + (i + 1) * width)));
    if (backward)
        ++w.stats[11];
    w.ready = true;
    return true;
}
int failed(int stage) {
    if (fail_next != stage)
        return 0;
    fail_next = 0;
    std::snprintf(message, sizeof(message), "Injected CPU oracle failure");
    return 1;
}
} // namespace
extern "C" {
int wtf_cuda_api_version() { return 3; }
int wtf_cuda_dense_api_version() { return version; }
int wtf_cuda_dense_backend_kind() { return 0; }
const char *wtf_cuda_error() { return message; }
int wtf_cuda_probe(char *name, int capacity) {
    std::snprintf(name, capacity, "CPU oracle (not a GPU benchmark)");
    return 0;
}
void wtf_oracle_fail_next(int stage) { fail_next = stage; }
void wtf_oracle_version(int value) { version = value; }
void *wtf_cuda_dense_create(const int *sizes, int layers, int batch, int fp32,
                            int) {
    if (failed(4))
        return nullptr;
    if (fp32) {
        std::snprintf(message, sizeof(message),
                      "CPU oracle validates FP64 only");
        return nullptr;
    }
    try {
        auto w = std::make_unique<Oracle>();
        w->batch = batch;
        for (int i = 0; i < layers; ++i)
            w->network.layers.push_back(
                {std::vector<float>(sizes[i] * sizes[i + 1]),
                 std::vector<float>(sizes[i + 1]),
                 static_cast<std::size_t>(sizes[i]), false});
        if (version >= 2) {
            size_t parameters = 0;
            for (const auto &layer : w->network.layers)
                parameters += layer.weights.size() + layer.bias.size();
            const size_t input =
                static_cast<size_t>(batch) * sizes[0] * sizeof(double);
            const size_t output =
                static_cast<size_t>(batch) * sizes[layers] * sizeof(double);
            w->simulated_pinned.resize(
                std::max(parameters * sizeof(float), std::max(input, output)) +
                std::max(parameters * sizeof(double), output));
        }
        return w.release();
    } catch (...) {
        std::snprintf(message, sizeof(message), "CPU oracle allocation failed");
        return nullptr;
    }
}
void wtf_cuda_dense_destroy(void *p) { delete static_cast<Oracle *>(p); }
size_t wtf_cuda_dense_bytes(void *) { return 0; }
size_t wtf_cuda_dense_pinned_bytes(void *p) {
    return static_cast<Oracle *>(p)->simulated_pinned.size();
}
int wtf_cuda_dense_stats(void *p, double *out) {
    auto &w = *static_cast<Oracle *>(p);
    std::copy(w.stats.begin(), w.stats.end(), out);
    return 0;
}
int wtf_cuda_dense_forward(void *p, const float *weights, const double *inputs,
                           double *outputs) {
    if (failed(1))
        return 1;
    auto &w = *static_cast<Oracle *>(p);
    prepare(w, weights, inputs, false);
    auto width = w.network.layers.back().bias.size();
    for (int i = 0; i < w.batch; ++i)
        std::copy(w.tape[i].back().begin(), w.tape[i].back().end(),
                  outputs + i * width);
    ++w.stats[0];
    w.stats[2] += w.batch;
    return 0;
}
int wtf_cuda_dense_backward(void *p, const float *weights, const double *inputs,
                            const double *deltas, double *gradient) {
    if (failed(2))
        return 1;
    auto &w = *static_cast<Oracle *>(p);
    prepare(w, weights, inputs, true);
    auto result = w.network.zeros();
    auto width = w.network.layers.back().bias.size();
    for (int i = 0; i < w.batch; ++i)
        w.network.accumulate_gradient(
            w.tape[i],
            std::vector<double>(deltas + i * width, deltas + (i + 1) * width),
            result);
    std::size_t offset = 0;
    for (const auto &layer : result) {
        std::copy(layer.w.begin(), layer.w.end(), gradient + offset);
        offset += layer.w.size();
        std::copy(layer.b.begin(), layer.b.end(), gradient + offset);
        offset += layer.b.size();
    }
    ++w.stats[1];
    w.stats[3] += w.batch;
    return 0;
}
}
