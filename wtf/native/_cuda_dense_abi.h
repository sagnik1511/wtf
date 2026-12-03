#ifndef WTF_CUDA_DENSE_ABI_H
#define WTF_CUDA_DENSE_ABI_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Supplementary ABI: existing wtf_cuda_api_version() remains 3. Host inputs,
   outputs, deltas and gradients are double in both precision modes. Parameters
   are FP32, layer by layer: row-major weights followed by biases. */
int wtf_cuda_dense_api_version(void);
/* 1 = real CUDA; 0 = explicitly loaded CPU oracle for transport tests. */
int wtf_cuda_dense_backend_kind(void);
void *wtf_cuda_dense_create(const int *sizes, int layers, int batch, int fp32,
                            int profile);
void wtf_cuda_dense_destroy(void *workspace);
int wtf_cuda_dense_forward(void *workspace, const float *parameters,
                           const double *inputs, double *outputs);
int wtf_cuda_dense_backward(void *workspace, const float *parameters,
                            const double *inputs, const double *deltas,
                            double *gradients);
/* Twelve cumulative counters: forward/backward calls, forward/backward samples,
   H2D/D2H bytes, weight uploads/cache hits, tape hits, forward/backward GPU
   seconds, backward-triggered forward recomputations. */
int wtf_cuda_dense_stats(void *workspace, double *out);
size_t wtf_cuda_dense_bytes(void *workspace);
/* Dense ABI 2 adds contiguous device outputs and two reusable pinned buffers.
   Native hosts must budget the device output plus staging before creation.
   ABI 1 libraries do not export this function and remain readable by new hosts.
 */
size_t wtf_cuda_dense_pinned_bytes(void *workspace);
#ifdef __cplusplus
}
#endif
#endif
