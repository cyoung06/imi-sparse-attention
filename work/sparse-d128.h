// Generalized D=128 (head_dim=128) sparse decode attention for llama.cpp:
// Supports IMI, Quest, and IVF for GQA ratios G in {4, 5, 6, 8} and arbitrary H_kv >= 1 KV heads per GPU.
// All pointers are device pointers; calls are stream-ordered and CUDA-graph safe.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Workspace sizing (per (seq, kv_head) unit)
size_t imi128_index_bytes(int n_max);
size_t quest128_index_bytes(int n_max);
size_t ivf128_index_bytes(int n_max, int nc);

// Eager builds (per (seq, kv_head) unit; K_head already offset to this KV head, k_stride in half elements)
void imi128_build(void* ws, const __half* K_head, int k_stride, const __half* mask_row,
                  int base, int n_kv, int iters, cudaStream_t s);
void quest128_build(void* ws, const __half* K_head, int k_stride, const __half* mask_row,
                    int base, int n_kv, cudaStream_t s);
void ivf128_build(void* ws, const __half* K_head, int k_stride, const __half* mask_row,
                  int base, int n_kv, int nc, int iters, cudaStream_t s);

// Batched decode steps across n_seq sequences x h_kv KV heads (total units = n_seq * h_kv <= 64).
// ws_dev: device array of (n_seq * h_kv) workspace pointers, ordered [sq * h_kv + h].
// Q:   [n_seq][h_kv][G][128] f32 contiguous (unit u = sq*h_kv + h at Q + u*G*128).
// K,V: base pointers with row stride k_stride (halfs) and head stride 128 (halfs).
// mask: [n_seq][mstride] f16 (unit u uses row u / h_kv).
// out: [n_seq][h_kv][G][128] f32 contiguous.
void imi128_step_batch(void* const* ws_dev, int n_seq, int h_kv, int G,
                       const float* Q, const __half* K, const __half* V, int k_stride,
                       const __half* mask, size_t mstride, int n_kv,
                       int M, int W, int U, float scale, float* out, cudaStream_t s);

void quest128_step_batch(void* const* ws_dev, int n_seq, int h_kv, int G,
                         const float* Q, const __half* K, const __half* V, int k_stride,
                         const __half* mask, size_t mstride, int n_kv,
                         int pages, int W, int U, float scale, float* out, cudaStream_t s);

void ivf128_step_batch(void* const* ws_dev, int n_seq, int h_kv, int G,
                       const float* Q, const __half* K, const __half* V, int k_stride,
                       const __half* mask, size_t mstride, int n_kv,
                       int rows, int W, int U, float scale, float* out, cudaStream_t s);

#ifdef __cplusplus
}
#endif
