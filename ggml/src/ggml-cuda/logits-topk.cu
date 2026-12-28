#include "logits-topk.cuh"

#include <cmath>
#include <cstdio>
#include <mutex>

static constexpr int TOPK_BINS     = 2048;  // 11-bit top radix
static constexpr int TOPK_SHIFT    = 21;    // 32 - 11
static constexpr int TOPK_SPLIT    = 16;    // 16 CTAs/row -> 256 CTAs for 16 rows
static constexpr int ARGMAX_SPLIT  = 16;    // 16 CTAs/row for k=1 fast path
static constexpr int TOPK_CAND_CAP = 4096;  // per-row candidate buffer
static constexpr int TOPK_MAX_ROWS = 64;
static constexpr int TOPK_MAX_DEVS = 16;

// Map float -> sortable uint32_t (strict monotonic order; NaN -> 0 lowest; -0.0 == +0.0)
static __device__ __forceinline__ uint32_t float_to_sortable_u32(float v) {
    if (isnan(v)) return 0x00000000u;
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0x00000000u;
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static __device__ __forceinline__ bool cand_better(float av, int32_t ai, float bv, int32_t bi) {
    bool an = isnan(av), bn = isnan(bv);
    if (an != bn) return !an;
    if (an && bn) return ai < bi;
    if (av != bv) return av > bv;
    return ai < bi;
}

// k == 1 fast path: Stage 1 (grid = ARGMAX_SPLIT x n_rows, saturates V100 SMs!)
__global__ void logits_argmax_part_kernel(
        const float * __restrict__ logits,
        float       * __restrict__ part_vals,
        int32_t     * __restrict__ part_ids,
        int n_vocab) {
    const int row   = blockIdx.y;
    const int chunk = blockIdx.x;
    const float * src = logits + (int64_t) row * n_vocab;

    const int chunk_sz = (n_vocab + ARGMAX_SPLIT - 1) / ARGMAX_SPLIT;
    const int beg = chunk * chunk_sz;
    const int end = min(beg + chunk_sz, n_vocab);

    float   best_v = -INFINITY;
    int32_t best_i = 0x7FFFFFFF;

    if ((((uintptr_t) src) & 15) == 0) {
        int a_beg = (beg + 3) & ~3;
        int a_end = end & ~3;
        for (int i = beg + threadIdx.x; i < min(a_beg, end); i += blockDim.x) {
            float v = src[i];
            if (!isnan(v) && (v > best_v || (v == best_v && i < best_i) || best_i == 0x7FFFFFFF)) { best_v = v; best_i = i; }
        }
        const float4 * src4 = reinterpret_cast<const float4 *>(src);
        for (int vi = (a_beg >> 2) + threadIdx.x; vi < (a_end >> 2); vi += blockDim.x) {
            float4 v = src4[vi];
            int base = vi << 2;
            if (!isnan(v.x) && (v.x > best_v || (v.x == best_v && base + 0 < best_i) || best_i == 0x7FFFFFFF)) { best_v = v.x; best_i = base + 0; }
            if (!isnan(v.y) && (v.y > best_v || (v.y == best_v && base + 1 < best_i) || best_i == 0x7FFFFFFF)) { best_v = v.y; best_i = base + 1; }
            if (!isnan(v.z) && (v.z > best_v || (v.z == best_v && base + 2 < best_i) || best_i == 0x7FFFFFFF)) { best_v = v.z; best_i = base + 2; }
            if (!isnan(v.w) && (v.w > best_v || (v.w == best_v && base + 3 < best_i) || best_i == 0x7FFFFFFF)) { best_v = v.w; best_i = base + 3; }
        }
        for (int i = max(a_end, beg) + threadIdx.x; i < end; i += blockDim.x) {
            float v = src[i];
            if (!isnan(v) && (v > best_v || (v == best_v && i < best_i) || best_i == 0x7FFFFFFF)) { best_v = v; best_i = i; }
        }
    } else {
        for (int i = beg + threadIdx.x; i < end; i += blockDim.x) {
            float v = src[i];
            if (!isnan(v) && (v > best_v || (v == best_v && i < best_i) || best_i == 0x7FFFFFFF)) { best_v = v; best_i = i; }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (oi != 0x7FFFFFFF && (best_i == 0x7FFFFFFF || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov; best_i = oi;
        }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();

    if (warp == 0) {
        best_v = (lane < 8) ? s_v[lane] : -INFINITY;
        best_i = (lane < 8) ? s_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (oi != 0x7FFFFFFF && (best_i == 0x7FFFFFFF || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov; best_i = oi;
            }
        }
        if (lane == 0) {
            part_vals[row * ARGMAX_SPLIT + chunk] = best_v;
            part_ids [row * ARGMAX_SPLIT + chunk] = best_i;
        }
    }
}

__global__ void logits_argmax_merge_kernel(
        const float   * __restrict__ part_vals,
        const int32_t * __restrict__ part_ids,
        int32_t       * __restrict__ out_ids,
        float         * __restrict__ out_vals,
        uint32_t      * __restrict__ overflow) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    float   bv = (lane < ARGMAX_SPLIT) ? part_vals[row * ARGMAX_SPLIT + lane] : -INFINITY;
    int32_t bi = (lane < ARGMAX_SPLIT) ? part_ids [row * ARGMAX_SPLIT + lane] : 0x7FFFFFFF;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (oi != 0x7FFFFFFF && (bi == 0x7FFFFFFF || ov > bv || (ov == bv && oi < bi))) {
            bv = ov; bi = oi;
        }
    }
    if (lane == 0) {
        // If all values were NaN, trigger safe fallback
        if (bi == 0x7FFFFFFF) {
            out_ids[row]  = 0;
            out_vals[row] = NAN;
            overflow[row] = 1u;
        } else {
            out_ids[row]  = bi;
            out_vals[row] = bv;
            overflow[row] = 0u;
        }
    }
}

// Pass 1: 11-bit radix histogram
__global__ void logits_topk_hist_kernel(
        const float * __restrict__ logits,
        uint32_t    * __restrict__ hist,
        int n_vocab) {
    const int row   = blockIdx.y;
    const int chunk = blockIdx.x;
    __shared__ uint32_t s_hist[TOPK_BINS];
    for (int b = threadIdx.x; b < TOPK_BINS; b += blockDim.x) {
        s_hist[b] = 0;
    }
    __syncthreads();

    const float * src = logits + (int64_t) row * n_vocab;
    const int chunk_sz = (n_vocab + TOPK_SPLIT - 1) / TOPK_SPLIT;
    const int beg = chunk * chunk_sz;
    const int end = min(beg + chunk_sz, n_vocab);

    if ((((uintptr_t) src) & 15) == 0) {
        int a_beg = (beg + 3) & ~3;
        int a_end = end & ~3;
        for (int i = beg + threadIdx.x; i < min(a_beg, end); i += blockDim.x) {
            atomicAdd(&s_hist[float_to_sortable_u32(src[i]) >> TOPK_SHIFT], 1u);
        }
        const float4 * src4 = reinterpret_cast<const float4 *>(src);
        for (int vi = (a_beg >> 2) + threadIdx.x; vi < (a_end >> 2); vi += blockDim.x) {
            float4 v = src4[vi];
            atomicAdd(&s_hist[float_to_sortable_u32(v.x) >> TOPK_SHIFT], 1u);
            atomicAdd(&s_hist[float_to_sortable_u32(v.y) >> TOPK_SHIFT], 1u);
            atomicAdd(&s_hist[float_to_sortable_u32(v.z) >> TOPK_SHIFT], 1u);
            atomicAdd(&s_hist[float_to_sortable_u32(v.w) >> TOPK_SHIFT], 1u);
        }
        for (int i = max(a_end, beg) + threadIdx.x; i < end; i += blockDim.x) {
            atomicAdd(&s_hist[float_to_sortable_u32(src[i]) >> TOPK_SHIFT], 1u);
        }
    } else {
        for (int i = beg + threadIdx.x; i < end; i += blockDim.x) {
            atomicAdd(&s_hist[float_to_sortable_u32(src[i]) >> TOPK_SHIFT], 1u);
        }
    }
    __syncthreads();

    uint32_t * g_hist = hist + (int64_t) row * TOPK_BINS;
    for (int b = threadIdx.x; b < TOPK_BINS; b += blockDim.x) {
        uint32_t c = s_hist[b];
        if (c > 0) atomicAdd(&g_hist[b], c);
    }
}

// Pass 2: select cutoff bin
__global__ void logits_topk_select_bin_kernel(
        const uint32_t * __restrict__ hist,
        uint32_t       * __restrict__ cut_bin,
        uint32_t       * __restrict__ gt_cnt,
        uint32_t       * __restrict__ eq_cnt,
        uint32_t       * __restrict__ overflow,
        int k) {
    const int row = blockIdx.x;
    const uint32_t * g_hist = hist + (int64_t) row * TOPK_BINS;
    __shared__ uint32_t s_h[TOPK_BINS];
    for (int b = threadIdx.x; b < TOPK_BINS; b += blockDim.x) {
        s_h[b] = g_hist[b];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t acc = 0;
        uint32_t b_cut = 0;
        for (int b = TOPK_BINS - 1; b >= 0; --b) {
            acc += s_h[b];
            if ((int) acc >= k) {
                b_cut = (uint32_t) b;
                break;
            }
        }
        cut_bin[row]  = b_cut;
        gt_cnt[row]   = 0;
        eq_cnt[row]   = 0;
        overflow[row] = 0;
    }
}

// Pass 3: collect elements > b_cut and == b_cut
__global__ void logits_topk_collect_kernel(
        const float    * __restrict__ logits,
        const uint32_t * __restrict__ cut_bin,
        uint32_t       * __restrict__ gt_cnt,
        uint32_t       * __restrict__ eq_cnt,
        uint32_t       * __restrict__ overflow,
        int32_t        * __restrict__ cand_ids,
        float          * __restrict__ cand_vals,
        int n_vocab,
        int k) {
    const int row   = blockIdx.y;
    const int chunk = blockIdx.x;
    const uint32_t b_cut = cut_bin[row];
    const float * src = logits + (int64_t) row * n_vocab;

    int32_t * out_i = cand_ids  + (int64_t) row * TOPK_CAND_CAP;
    float   * out_v = cand_vals + (int64_t) row * TOPK_CAND_CAP;
    const int eq_cap = TOPK_CAND_CAP - k;

    auto emit = [&](int idx, float v) {
        uint32_t b = float_to_sortable_u32(v) >> TOPK_SHIFT;
        if (b > b_cut) {
            uint32_t pos = atomicAdd(&gt_cnt[row], 1u);
            if ((int) pos < k) {
                out_i[pos] = idx;
                out_v[pos] = v;
            } else {
                overflow[row] = 1u;
            }
        } else if (b == b_cut) {
            uint32_t pos = atomicAdd(&eq_cnt[row], 1u);
            if ((int) pos < eq_cap) {
                out_i[k + pos] = idx;
                out_v[k + pos] = v;
            } else {
                overflow[row] = 1u;
            }
        }
    };

    const int chunk_sz = (n_vocab + TOPK_SPLIT - 1) / TOPK_SPLIT;
    const int beg = chunk * chunk_sz;
    const int end = min(beg + chunk_sz, n_vocab);

    if ((((uintptr_t) src) & 15) == 0) {
        int a_beg = (beg + 3) & ~3;
        int a_end = end & ~3;
        for (int i = beg + threadIdx.x; i < min(a_beg, end); i += blockDim.x) {
            emit(i, src[i]);
        }
        const float4 * src4 = reinterpret_cast<const float4 *>(src);
        for (int vi = (a_beg >> 2) + threadIdx.x; vi < (a_end >> 2); vi += blockDim.x) {
            float4 v = src4[vi];
            int base = vi << 2;
            emit(base + 0, v.x);
            emit(base + 1, v.y);
            emit(base + 2, v.z);
            emit(base + 3, v.w);
        }
        for (int i = max(a_end, beg) + threadIdx.x; i < end; i += blockDim.x) {
            emit(i, src[i]);
        }
    } else {
        for (int i = beg + threadIdx.x; i < end; i += blockDim.x) {
            emit(i, src[i]);
        }
    }
}

// Pass 4: deterministic bitonic sort of compact candidate list
__global__ void logits_topk_sort_kernel(
        const int32_t  * __restrict__ cand_ids,
        const float    * __restrict__ cand_vals,
        const uint32_t * __restrict__ gt_cnt,
        const uint32_t * __restrict__ eq_cnt,
        const uint32_t * __restrict__ overflow,
        int32_t        * __restrict__ out_ids,
        float          * __restrict__ out_vals,
        int k) {
    const int row = blockIdx.x;
    if (overflow[row] != 0) return;

    const int n_gt  = min((int) gt_cnt[row], k);
    const int n_eq  = min((int) eq_cnt[row], TOPK_CAND_CAP - k);
    const int n_tot = n_gt + n_eq;

    const int32_t * ci = cand_ids  + (int64_t) row * TOPK_CAND_CAP;
    const float   * cv = cand_vals + (int64_t) row * TOPK_CAND_CAP;

    __shared__ float   s_v[TOPK_CAND_CAP];
    __shared__ int32_t s_i[TOPK_CAND_CAP];

    int n_pow2 = 1;
    while (n_pow2 < n_tot && n_pow2 < TOPK_CAND_CAP) n_pow2 <<= 1;
    if (n_pow2 < k) {
        n_pow2 = 1;
        while (n_pow2 < k) n_pow2 <<= 1;
    }

    for (int t = threadIdx.x; t < n_pow2; t += blockDim.x) {
        if (t < n_gt) {
            s_v[t] = cv[t];
            s_i[t] = ci[t];
        } else if (t < n_tot) {
            s_v[t] = cv[k + (t - n_gt)];
            s_i[t] = ci[k + (t - n_gt)];
        } else {
            s_v[t] = NAN;
            s_i[t] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    for (int size = 2; size <= n_pow2; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int pair = threadIdx.x; pair < (n_pow2 >> 1); pair += blockDim.x) {
                int pos = ((pair / stride) * (stride << 1)) + (pair % stride);
                int ixj = pos ^ stride;
                bool ascending = (pos & size) == 0;
                float va = s_v[pos], vb = s_v[ixj];
                int32_t ia = s_i[pos], ib = s_i[ixj];
                bool a_better = cand_better(va, ia, vb, ib);
                if (ascending ? !a_better : a_better) {
                    s_v[pos] = vb; s_i[pos] = ib;
                    s_v[ixj] = va; s_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    int32_t * oi = out_ids  + (int64_t) row * k;
    float   * ov = out_vals + (int64_t) row * k;
    for (int t = threadIdx.x; t < k; t += blockDim.x) {
        oi[t] = s_i[t];
        ov[t] = s_v[t];
    }
}

struct TopkWorkspace {
    bool       ready     = false;
    uint32_t * hist      = nullptr;
    uint32_t * cut_bin   = nullptr;
    uint32_t * gt_cnt    = nullptr;
    uint32_t * eq_cnt    = nullptr;
    uint32_t * overflow  = nullptr;
    int32_t  * cand_ids  = nullptr;
    float    * cand_vals = nullptr;
    float    * part_vals = nullptr;
    int32_t  * part_ids  = nullptr;

    void ensure(int device) {
        if (ready) return;
        cudaSetDevice(device);
        cudaMalloc(&hist,      (size_t) TOPK_MAX_ROWS * TOPK_BINS * sizeof(uint32_t));
        cudaMalloc(&cut_bin,   (size_t) TOPK_MAX_ROWS * sizeof(uint32_t));
        cudaMalloc(&gt_cnt,    (size_t) TOPK_MAX_ROWS * sizeof(uint32_t));
        cudaMalloc(&eq_cnt,    (size_t) TOPK_MAX_ROWS * sizeof(uint32_t));
        cudaMalloc(&overflow,  (size_t) TOPK_MAX_ROWS * sizeof(uint32_t));
        cudaMalloc(&cand_ids,  (size_t) TOPK_MAX_ROWS * TOPK_CAND_CAP * sizeof(int32_t));
        cudaMalloc(&cand_vals, (size_t) TOPK_MAX_ROWS * TOPK_CAND_CAP * sizeof(float));
        cudaMalloc(&part_vals, (size_t) TOPK_MAX_ROWS * ARGMAX_SPLIT * sizeof(float));
        cudaMalloc(&part_ids,  (size_t) TOPK_MAX_ROWS * ARGMAX_SPLIT * sizeof(int32_t));
        ready = true;
    }
};

static std::mutex g_ws_mtx;
static TopkWorkspace g_ws[TOPK_MAX_DEVS];

void ggml_cuda_logits_topk_f32(
        const float * d_logits,
        int32_t     * d_out_ids,
        float       * d_out_vals,
        uint32_t    * d_overflow,
        int           n_rows,
        int           n_vocab,
        int           k,
        int           device,
        cudaStream_t  stream) {
    if (n_rows <= 0 || n_rows > TOPK_MAX_ROWS || k <= 0 || k > 256 || device < 0 || device >= TOPK_MAX_DEVS) {
        return;
    }
    TopkWorkspace & ws = g_ws[device];
    if (!ws.ready) {
        std::lock_guard<std::mutex> lk(g_ws_mtx);
        ws.ensure(device);
    }

    if (k == 1) {
        dim3 g(ARGMAX_SPLIT, n_rows);
        logits_argmax_part_kernel<<<g, 256, 0, stream>>>(d_logits, ws.part_vals, ws.part_ids, n_vocab);
        logits_argmax_merge_kernel<<<n_rows, 32, 0, stream>>>(ws.part_vals, ws.part_ids, d_out_ids, d_out_vals, d_overflow);
        return;
    }

    cudaMemsetAsync(ws.hist, 0, (size_t) n_rows * TOPK_BINS * sizeof(uint32_t), stream);
    dim3 g(TOPK_SPLIT, n_rows);
    logits_topk_hist_kernel<<<g, 256, 0, stream>>>(d_logits, ws.hist, n_vocab);
    logits_topk_select_bin_kernel<<<n_rows, 256, 0, stream>>>(ws.hist, ws.cut_bin, ws.gt_cnt, ws.eq_cnt, ws.overflow, k);
    logits_topk_collect_kernel<<<g, 256, 0, stream>>>(d_logits, ws.cut_bin, ws.gt_cnt, ws.eq_cnt, ws.overflow, ws.cand_ids, ws.cand_vals, n_vocab, k);
    logits_topk_sort_kernel<<<n_rows, 256, 0, stream>>>(ws.cand_ids, ws.cand_vals, ws.gt_cnt, ws.eq_cnt, ws.overflow, d_out_ids, d_out_vals, k);
    cudaMemcpyAsync(d_overflow, ws.overflow, (size_t) n_rows * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream);
}
