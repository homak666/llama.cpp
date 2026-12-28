#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Extract exact deterministic Top-K (descending by value, ascending by token id on ties; NaN sorts lowest).
// Sets d_overflow[row] = 1 if > 4096 elements fall in the cutoff 11-bit radix bin (caller falls back to full logits).
// Supports 1 <= n_rows <= 64, 1 <= k <= 256.
// d_out_ids:  [n_rows, k]
// d_out_vals: [n_rows, k]
// d_overflow: [n_rows]
void ggml_cuda_logits_topk_f32(
        const float * d_logits,
        int32_t     * d_out_ids,
        float       * d_out_vals,
        uint32_t    * d_overflow,
        int           n_rows,
        int           n_vocab,
        int           k,
        int           device,
        cudaStream_t  stream);

#ifdef __cplusplus
}
#endif
