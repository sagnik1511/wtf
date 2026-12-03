// Supplementary generic dense ABI. The original Python CUDA ABI remains 3.
#include "_cuda_dense_abi.h"
#include <limits>
namespace {
struct DenseWorkspace {
    std::vector<int> sizes, po, ao;
    int layers = 0, batch = 0, parameters = 0, activations = 0;
    bool fp32 = false, profile = false, tape_ready = false;
    float *weights = nullptr;
    void *inputs = nullptr, *tape = nullptr, *delta = nullptr,
         *output_delta = nullptr, *gradient = nullptr, *outputs = nullptr;
    void *upload_stage = nullptr, *download_stage = nullptr;
    size_t upload_bytes = 0, download_bytes = 0;
    cudaEvent_t begin = nullptr, end = nullptr;
    std::vector<float> cached_weights;
    std::vector<double> cached_inputs;
    size_t device_bytes = 0;
    double stats[12] = {};
    ~DenseWorkspace() {
        cudaFree(weights);
        cudaFree(inputs);
        cudaFree(tape);
        cudaFree(delta);
        cudaFree(output_delta);
        cudaFree(gradient);
        cudaFree(outputs);
        if (upload_stage)
            cudaFreeHost(upload_stage);
        if (download_stage)
            cudaFreeHost(download_stage);
        if (begin)
            cudaEventDestroy(begin);
        if (end)
            cudaEventDestroy(end);
    }
};
template <class R> struct DenseSum {
    R value = 0, correction = 0;
    __device__ DenseSum() = default;
    __device__ void add(R x) {
        R n = value + x;
        correction +=
            fabs(value) >= fabs(x) ? (value - n) + x : (x - n) + value;
        value = n;
    }
    __device__ R result() const {
        return correction && isfinite(correction) ? value + correction : value;
    }
};
// One thread owns a neuron and follows the CPU's ordered compensated input sum.
// Samples/neurons run independently; neither weights nor gradients are pooled
// across brains.
template <class R>
__global__ void dense_forward_layer(const float *weights, const R *inputs,
                                    R *tape, int batch, int ni, int no, int po,
                                    int previous, int output, int activations,
                                    bool first, bool last, R *outputs) {
    int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= batch * no)
        return;
    int sample = item / no, neuron = item % no;
    const R *x =
        first ? inputs + static_cast<size_t>(sample) * ni
              : tape + static_cast<size_t>(sample) * activations + previous;
    DenseSum<R> sum;
    for (int h = 0; h < ni; ++h)
        sum.add(x[h] * R(weights[po + neuron * ni + h]));
    R value = R(weights[po + ni * no + neuron]) + sum.result();
    const R result = last ? value : tanh(value);
    tape[static_cast<size_t>(sample) * activations + output + neuron] = result;
    if (last)
        outputs[static_cast<size_t>(sample) * no + neuron] = result;
}
template <class R>
__global__ void dense_hidden_delta(const float *weights, const R *tape,
                                   R *delta, const R *output_delta, int batch,
                                   int ni, int no, int po, int previous,
                                   int output, int activations, bool last) {
    int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= batch * ni)
        return;
    int sample = item / ni, h = item % ni;
    const R *current =
        last ? output_delta + static_cast<size_t>(sample) * no
             : delta + static_cast<size_t>(sample) * activations + output;
    R total = 0;
    for (int k = 0; k < no; ++k)
        total += current[k] * R(weights[po + k * ni + h]);
    R x = tape[static_cast<size_t>(sample) * activations + previous + h];
    delta[static_cast<size_t>(sample) * activations + previous + h] =
        total * (R(1) - x * x);
}
// A parameter owns its complete sample-order reduction: no atomics or tree
// reductions.
template <class R>
__global__ void dense_reduce_gradient(const R *inputs, const R *tape,
                                      const R *delta, const R *output_delta,
                                      R *gradient, int batch, int ni, int no,
                                      int po, int previous, int output,
                                      int activations, bool first, bool last) {
    int parameter = blockIdx.x * blockDim.x + threadIdx.x;
    if (parameter >= (ni + 1) * no)
        return;
    bool bias = parameter >= ni * no;
    int neuron = bias ? parameter - ni * no : parameter / ni;
    int h = bias ? 0 : parameter % ni;
    R total = 0;
    for (int sample = 0; sample < batch; ++sample) {
        R derivative =
            last ? output_delta[static_cast<size_t>(sample) * no + neuron]
                 : delta[static_cast<size_t>(sample) * activations + output +
                         neuron];
        if (bias)
            total += derivative;
        else {
            const R *x = first ? inputs + static_cast<size_t>(sample) * ni
                               : tape +
                                     static_cast<size_t>(sample) * activations +
                                     previous;
            total += derivative * x[h];
        }
    }
    gradient[po + parameter] = total;
}
bool dense_upload(DenseWorkspace *w, void *target, const void *source,
                  size_t bytes) {
    if (bytes > w->upload_bytes) {
        std::snprintf(last_error, sizeof(last_error),
                      "Generic CUDA upload exceeds pinned staging capacity");
        return false;
    }
    if (source != w->upload_stage)
        std::memcpy(w->upload_stage, source, bytes);
    if (fail(
            cudaMemcpy(target, w->upload_stage, bytes, cudaMemcpyHostToDevice)))
        return false;
    w->stats[4] += static_cast<double>(bytes);
    return true;
}
bool dense_weights(DenseWorkspace *w, const float *parameters) {
    const size_t count = static_cast<size_t>(w->parameters);
    if (w->cached_weights.size() == count &&
        !std::memcmp(w->cached_weights.data(), parameters,
                     count * sizeof(float))) {
        w->stats[7] += 1;
        return true;
    }
    w->tape_ready = false;
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(parameters[i])) {
            std::snprintf(last_error, sizeof(last_error),
                          "Nonfinite generic CUDA weight");
            return false;
        }
    if (!dense_upload(w, w->weights, parameters, count * sizeof(float))) {
        w->cached_weights.clear();
        return false;
    }
    w->cached_weights.assign(parameters, parameters + count);
    w->stats[6] += 1;
    return true;
}
template <class R>
bool dense_real_upload(DenseWorkspace *w, void *target, const double *source,
                       size_t count) {
    if constexpr (sizeof(R) == sizeof(double))
        return dense_upload(w, target, source, count * sizeof(double));
    else {
        if (count > w->upload_bytes / sizeof(R)) {
            std::snprintf(
                last_error, sizeof(last_error),
                "Generic CUDA conversion exceeds pinned staging capacity");
            return false;
        }
        auto *staging = static_cast<R *>(w->upload_stage);
        for (size_t i = 0; i < count; ++i) {
            staging[i] = static_cast<R>(source[i]);
            if (!std::isfinite(staging[i])) {
                std::snprintf(last_error, sizeof(last_error),
                              "Generic CUDA FP32 conversion overflow");
                return false;
            }
        }
        return dense_upload(w, target, staging, count * sizeof(R));
    }
}
template <class R>
bool dense_inputs(DenseWorkspace *w, const double *inputs, bool &reuse) {
    const size_t count = static_cast<size_t>(w->batch) * w->sizes.front();
    const bool same_inputs =
        w->cached_inputs.size() == count &&
        !std::memcmp(w->cached_inputs.data(), inputs, count * sizeof(double));
    reuse = w->tape_ready && same_inputs;
    if (reuse)
        w->stats[8] += 1;
    if (same_inputs)
        return true;
    w->tape_ready = false;
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(inputs[i])) {
            std::snprintf(last_error, sizeof(last_error),
                          "Nonfinite generic CUDA observation");
            return false;
        }
    if (!dense_real_upload<R>(w, w->inputs, inputs, count)) {
        w->cached_inputs.clear();
        return false;
    }
    w->cached_inputs.assign(inputs, inputs + count);
    return true;
}
bool dense_start(DenseWorkspace *w) {
    return !w->profile || !fail(cudaEventRecord(w->begin));
}
bool dense_stop(DenseWorkspace *w, int counter) {
    if (!w->profile)
        return true;
    float ms = 0;
    if (fail(cudaEventRecord(w->end)) || fail(cudaEventSynchronize(w->end)) ||
        fail(cudaEventElapsedTime(&ms, w->begin, w->end)))
        return false;
    w->stats[counter] += ms * .001;
    return true;
}
template <class R> bool dense_tape(DenseWorkspace *w) {
    for (int layer = 0; layer < w->layers; ++layer) {
        int ni = w->sizes[layer], no = w->sizes[layer + 1];
        dense_forward_layer<R><<<(w->batch * no + 127) / 128, 128>>>(
            w->weights, static_cast<const R *>(w->inputs),
            static_cast<R *>(w->tape), w->batch, ni, no, w->po[layer],
            layer ? w->ao[layer - 1] : 0, w->ao[layer], w->activations,
            layer == 0, layer + 1 == w->layers, static_cast<R *>(w->outputs));
        if (fail(cudaGetLastError()))
            return false;
    }
    return true;
}
// The final layer writes a persistent contiguous output alongside the tape.
// Both downloads reuse one pinned buffer; tape/output caches remain
// device-owned.
template <class R>
bool dense_download(DenseWorkspace *w, const void *source, double *output,
                    size_t count) {
    if (count > w->download_bytes / sizeof(R)) {
        std::snprintf(last_error, sizeof(last_error),
                      "Generic CUDA download exceeds pinned staging capacity");
        return false;
    }
    const size_t bytes = count * sizeof(R);
    if (fail(cudaMemcpy(w->download_stage, source, bytes,
                        cudaMemcpyDeviceToHost)))
        return false;
    w->stats[5] += static_cast<double>(bytes);
    if constexpr (sizeof(R) == sizeof(double))
        std::memcpy(output, w->download_stage, bytes);
    else {
        const auto *staging = static_cast<const R *>(w->download_stage);
        for (size_t i = 0; i < count; ++i)
            output[i] = staging[i];
    }
    return finite_output<double>(output, count);
}
template <class R> bool dense_output(DenseWorkspace *w, double *output) {
    return dense_download<R>(w, w->outputs, output,
                             static_cast<size_t>(w->batch) * w->sizes.back());
}
template <class R>
int dense_run_forward(DenseWorkspace *w, const float *parameters,
                      const double *inputs, double *output) {
    bool reuse = false;
    if (!dense_weights(w, parameters) || !dense_inputs<R>(w, inputs, reuse) ||
        !dense_start(w) || (!reuse && !dense_tape<R>(w)) || !dense_stop(w, 9) ||
        !dense_output<R>(w, output)) {
        w->tape_ready = false;
        return 1;
    }
    w->tape_ready = true;
    w->stats[0] += 1;
    w->stats[2] += w->batch;
    return 0;
}
template <class R>
int dense_run_backward(DenseWorkspace *w, const float *parameters,
                       const double *inputs, const double *output_delta,
                       double *gradient) {
    bool reuse = false;
    const size_t outputs = static_cast<size_t>(w->batch) * w->sizes.back();
    if (!dense_weights(w, parameters) || !dense_inputs<R>(w, inputs, reuse) ||
        !dense_real_upload<R>(w, w->output_delta, output_delta, outputs) ||
        !dense_start(w))
        return 1;
    if (!reuse) {
        if (!dense_tape<R>(w))
            return 1;
        w->stats[11] += 1;
    }
    for (int layer = w->layers - 1; layer > 0; --layer) {
        int ni = w->sizes[layer], no = w->sizes[layer + 1];
        dense_hidden_delta<R><<<(w->batch * ni + 127) / 128, 128>>>(
            w->weights, static_cast<const R *>(w->tape),
            static_cast<R *>(w->delta), static_cast<const R *>(w->output_delta),
            w->batch, ni, no, w->po[layer], w->ao[layer - 1], w->ao[layer],
            w->activations, layer + 1 == w->layers);
        if (fail(cudaGetLastError()))
            return 1;
    }
    for (int layer = 0; layer < w->layers; ++layer) {
        int ni = w->sizes[layer], no = w->sizes[layer + 1];
        dense_reduce_gradient<R><<<((ni + 1) * no + 127) / 128, 128>>>(
            static_cast<const R *>(w->inputs), static_cast<const R *>(w->tape),
            static_cast<const R *>(w->delta),
            static_cast<const R *>(w->output_delta),
            static_cast<R *>(w->gradient), w->batch, ni, no, w->po[layer],
            layer ? w->ao[layer - 1] : 0, w->ao[layer], w->activations,
            layer == 0, layer + 1 == w->layers);
        if (fail(cudaGetLastError()))
            return 1;
    }
    if (!dense_stop(w, 10))
        return 1;
    if (!dense_download<R>(w, w->gradient, gradient, w->parameters))
        return 1;
    w->tape_ready = true;
    w->stats[1] += 1;
    w->stats[3] += w->batch;
    return 0;
}
} // namespace
extern "C" {
int wtf_cuda_dense_api_version() { return 2; }
int wtf_cuda_dense_backend_kind() { return 1; }
void *wtf_cuda_dense_create(const int *sizes, int layers, int batch, int fp32,
                            int profile) {
    if (!sizes || layers < 1 || layers > 16 || batch < 1 || batch > 4096 ||
        (fp32 != 0 && fp32 != 1) || (profile != 0 && profile != 1)) {
        std::snprintf(last_error, sizeof(last_error),
                      "Invalid generic CUDA workspace shape");
        return nullptr;
    }
    auto *w = new (std::nothrow) DenseWorkspace;
    if (!w) {
        std::snprintf(last_error, sizeof(last_error),
                      "Generic CUDA host allocation failed");
        return nullptr;
    }
    try {
        w->layers = layers;
        w->batch = batch;
        w->fp32 = fp32;
        w->profile = profile;
        for (int i = 0; i <= layers; ++i)
            if (sizes[i] < 1 || sizes[i] > 4096) {
                std::snprintf(last_error, sizeof(last_error),
                              "Generic CUDA widths must be 1..4096");
                delete w;
                return nullptr;
            }
        for (int i = 0; i <= layers; ++i) {
            w->sizes.push_back(sizes[i]);
            if (i < layers) {
                w->po.push_back(w->parameters);
                w->parameters += (sizes[i] + 1) * sizes[i + 1];
                w->ao.push_back(w->activations);
                w->activations += sizes[i + 1];
            }
        }
        const size_t real = fp32 ? sizeof(float) : sizeof(double);
        const size_t input_n = static_cast<size_t>(batch) * sizes[0];
        const size_t output_n = static_cast<size_t>(batch) * sizes[layers];
        const size_t activation_n = static_cast<size_t>(batch) * w->activations;
        w->device_bytes =
            static_cast<size_t>(w->parameters) * (sizeof(float) + real) +
            (input_n + 2 * output_n + 2 * activation_n) * real;
        w->upload_bytes =
            std::max(static_cast<size_t>(w->parameters) * sizeof(float),
                     std::max(input_n, output_n) * real);
        w->download_bytes =
            std::max(static_cast<size_t>(w->parameters), output_n) * real;
        bool ok =
            allocate(&w->weights, w->parameters) &&
            allocate(&w->inputs, input_n * real) &&
            allocate(&w->tape, activation_n * real) &&
            allocate(&w->delta, activation_n * real) &&
            allocate(&w->output_delta, output_n * real) &&
            allocate(&w->gradient, static_cast<size_t>(w->parameters) * real) &&
            allocate(&w->outputs, output_n * real) &&
            !fail(cudaHostAlloc(&w->upload_stage, w->upload_bytes,
                                cudaHostAllocDefault)) &&
            !fail(cudaHostAlloc(&w->download_stage, w->download_bytes,
                                cudaHostAllocDefault));
        if (ok && profile)
            ok = !fail(cudaEventCreate(&w->begin)) &&
                 !fail(cudaEventCreate(&w->end));
        if (!ok) {
            delete w;
            return nullptr;
        }
        w->cached_weights.reserve(w->parameters);
        w->cached_inputs.reserve(input_n);
        return w;
    } catch (const std::bad_alloc &) {
        delete w;
        std::snprintf(last_error, sizeof(last_error),
                      "Generic CUDA host allocation failed");
        return nullptr;
    }
}
void wtf_cuda_dense_destroy(void *p) {
    delete static_cast<DenseWorkspace *>(p);
}
int wtf_cuda_dense_stats(void *p, double *out) {
    if (!p || !out)
        return 1;
    std::memcpy(out, static_cast<DenseWorkspace *>(p)->stats,
                12 * sizeof(double));
    return 0;
}
size_t wtf_cuda_dense_bytes(void *p) {
    return p ? static_cast<DenseWorkspace *>(p)->device_bytes : 0;
}
size_t wtf_cuda_dense_pinned_bytes(void *p) {
    auto *w = static_cast<DenseWorkspace *>(p);
    return w ? w->upload_bytes + w->download_bytes : 0;
}
int wtf_cuda_dense_forward(void *p, const float *parameters,
                           const double *inputs, double *outputs) {
    if (!p || !parameters || !inputs || !outputs)
        return 1;
    auto *w = static_cast<DenseWorkspace *>(p);
    try {
        return w->fp32
                   ? dense_run_forward<float>(w, parameters, inputs, outputs)
                   : dense_run_forward<double>(w, parameters, inputs, outputs);
    } catch (const std::bad_alloc &) {
        w->tape_ready = false;
        std::snprintf(last_error, sizeof(last_error),
                      "Generic CUDA host allocation failed");
        return 1;
    }
}
int wtf_cuda_dense_backward(void *p, const float *parameters,
                            const double *inputs, const double *deltas,
                            double *gradients) {
    if (!p || !parameters || !inputs || !deltas || !gradients)
        return 1;
    auto *w = static_cast<DenseWorkspace *>(p);
    try {
        const size_t count = static_cast<size_t>(w->batch) * w->sizes.back();
        for (size_t i = 0; i < count; ++i)
            if (!std::isfinite(deltas[i])) {
                std::snprintf(last_error, sizeof(last_error),
                              "Nonfinite generic CUDA delta");
                return 1;
            }
        int code = w->fp32 ? dense_run_backward<float>(w, parameters, inputs,
                                                       deltas, gradients)
                           : dense_run_backward<double>(w, parameters, inputs,
                                                        deltas, gradients);
        if (code)
            w->tape_ready = false;
        return code;
    } catch (const std::bad_alloc &) {
        w->tape_ready = false;
        std::snprintf(last_error, sizeof(last_error),
                      "Generic CUDA host allocation failed");
        return 1;
    }
}
}
