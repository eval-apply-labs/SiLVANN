#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_HYPER_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_HYPER_CUH
/* ══ hyper's DOORS, RUN FASTER — nvidia_cuda12 ════════════════════════════════════════════════════════════════════════
 * nn's hyper-connection doors (`nn/cpu/opcodes/hyper__abi.cuh`), where this family covers them: a site's map's logits, its
 * `pre` and its `post`, over streams of floats and of halves, `pre` at four streams, `post` at one to four and over rows. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ⭐ A SITE'S `pre`, ITS MIX AND ITS COLLAPSE, AT A KNOWN NUMBER OF STREAMS — nn's body sizes its arrays by the streams it
 *   is handed, and one lane works the mix's Sinkhorn iterations out of memory while the rest collapse. Here the count is
 *   the kernel's own, and the first warp works the mix a lane an entry of `comb` (`MULT · MULT` of them): a row's or a
 *   column's sum is read across the lanes by shuffles and added in nn's order by every lane of it, so each entry is nn's
 *   expression in nn's order (▶ nn's `nn__hyper__zzprivate_weights`). Every lane of the warp runs the shuffles; the lanes
 *   past the entries work a copy and write nothing. */
#define NVIDIA_CUDA12__ZZPRIVATE_PRE_BOUNDS __launch_bounds__(NN__SILICON__LANES_MAX)
template <uint32_t MULT>
static __device__ inline void nvidia_cuda12__zzprivate_hyper_weights(float* mix, const float* lg, const float* pre, const uint16_t* base,
                                                                     float s1, float s2, uint64_t iters, float epsilon) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP), l = lane % (MULT * MULT);
    const uint32_t i = l / MULT, j = l % MULT, k = 2u * MULT + l;
    float c = lg[k] * s2 + nn__silicon__half_to_float(base[k]);   /* each row a softmax over its columns, plus epsilon */
    float top = -NN__KERNELS__INFINITY, sum = 0.0f;
#pragma unroll
    for (uint32_t jj = 0u; jj < MULT; ++jj) {
        const float x = __shfl_sync(0xFFFFFFFFu, c, (int)(i * MULT + jj));
        if (x > top) top = x;
    }
    c = nn__silicon__expf(c - top);
#pragma unroll
    for (uint32_t jj = 0u; jj < MULT; ++jj) sum += __shfl_sync(0xFFFFFFFFu, c, (int)(i * MULT + jj));
    c = c / sum + epsilon;
    for (uint64_t it = 0u; it < iters; ++it) {              /* the columns, then — past the first — rows and columns */
        if (it != 0u) {
            float row = 0.0f;
#pragma unroll
            for (uint32_t jj = 0u; jj < MULT; ++jj) row += __shfl_sync(0xFFFFFFFFu, c, (int)(i * MULT + jj));
            c /= row + epsilon;
        }
        float col = 0.0f;
#pragma unroll
        for (uint32_t ii = 0u; ii < MULT; ++ii) col += __shfl_sync(0xFFFFFFFFu, c, (int)(ii * MULT + j));
        c /= col + epsilon;
    }
    if (lane < MULT * MULT) mix[k] = c;
#pragma unroll
    for (uint32_t ii = 0u; ii < MULT; ++ii)
        if (lane == ii) {
            mix[ii] = pre[ii];
            mix[MULT + ii] = 2.0f / (1.0f + nn__silicon__expf(-(lg[MULT + ii] * s1 + nn__silicon__half_to_float(base[MULT + ii]))));
        }
}
template <uint32_t MULT>
static __device__ inline void nvidia_cuda12__zzprivate_hyper_pre_fp32(float* out, float* mix, const float* streams, const uint16_t* base,
                                                                      const uint16_t* scale, uint64_t hidden, uint64_t iters, float epsilon) {
    const float* lg = mix + (2u + MULT) * MULT;
    const float s0 = nn__silicon__half_to_float(scale[0]), s1 = nn__silicon__half_to_float(scale[1]);
    const float s2 = nn__silicon__half_to_float(scale[2]);
    float pre[MULT];
#pragma unroll
    for (uint32_t i = 0u; i < MULT; ++i)
        pre[i] = 1.0f / (1.0f + nn__silicon__expf(-(lg[i] * s0 + nn__silicon__half_to_float(base[i])))) + epsilon;
    const uint64_t first = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane();
    if (first < NVIDIA_CUDA12__ZZPACKAGE_WARP) nvidia_cuda12__zzprivate_hyper_weights<MULT>(mix, lg, pre, base, s1, s2, iters, epsilon);
    for (uint64_t e = first; e < hidden; e += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < MULT; ++i) sum += pre[i] * streams[i * hidden + e];
        out[e] = sum;
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_PRE_BOUNDS void nvidia_cuda12__zzprivate_hyper_pre_fp32_4(float* out, float* mix,
    const float* streams, const uint16_t* base, const uint16_t* scale, uint64_t hidden, uint64_t iters, float epsilon) {
    nvidia_cuda12__zzprivate_hyper_pre_fp32<4u>(out, mix, streams, base, scale, hidden, iters, epsilon);
}

/* A stream's element as a float, read as nn's door for its type reads it: a half (GLM's streams) or a float (DeepSeek's). */
template <typename T>
static __device__ inline float nvidia_cuda12__zzprivate_hyper_value(T vector) {
    if constexpr (sizeof(T) == 2u) return nn__silicon__half_to_float(vector);
    else return vector;
}

/* ⭐ A SITE'S MAP'S LOGITS IN nn's ORDER, A WARP A LOGIT — nn's `nn__matrix__attention_hyper_connection_logits` (and `_fp32`),
 *   row `t`'s logit `r` the streams' squares and the map's row against the streams, each nn's block's reduction to the bit
 *   (▶ `nvidia_cuda12__zzpackage_order_sum`, its spread's fold), then nn's own `dot / √(sq / n + eps)`. Where nn's body gives
 *   a logit a block of which eight lanes read, a warp reads 128 bytes a load and nothing waits for the block. `T` is the
 *   streams' type: halves (units of two) or floats (units of one). One row is the vector door's. */
#define NVIDIA_CUDA12__ZZPRIVATE_LOGITS_WARPS 8u
#define NVIDIA_CUDA12__ZZPRIVATE_LOGITS_BOUNDS __launch_bounds__(256)
template <typename T>
static __device__ inline void nvidia_cuda12__zzprivate_hyper_logits_rows_of(float* lg, const T* streams, const uint16_t* fn, uint64_t hidden,
                                                                            uint64_t mult, float norm_eps, uint64_t rows, uint64_t lg_stride) {
    const uint32_t WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP, WARPS = NVIDIA_CUDA12__ZZPRIVATE_LOGITS_WARPS;
    const uint64_t n = mult * hidden, mix = NN__HYPER__MIX(mult);
    for (uint64_t tr = (uint64_t)blockIdx.x * WARPS + threadIdx.x / WARP; tr < rows * mix; tr += (uint64_t)gridDim.x * WARPS) {
        const uint64_t t = tr / mix, r = tr - t * mix;
        const T* st = streams + t * n;
        float sq, dot;
        if constexpr (sizeof(T) == 2u) {
            sq = nvidia_cuda12__zzpackage_order_sum<NVIDIA_CUDA12__ZZPACKAGE_ORDER_SQUARES, 1u>((const uint16_t*)st, 0, 0, 0, 0.0f, n);
            dot = nvidia_cuda12__zzpackage_order_sum<NVIDIA_CUDA12__ZZPACKAGE_ORDER_DOT, 1u>(fn + r * n, 0, (const uint16_t*)st, 0, 0.0f, n);
        } else {
            sq = nvidia_cuda12__zzpackage_order_sum<NVIDIA_CUDA12__ZZPACKAGE_ORDER_SQUARES_FLOAT, 1u>(0, (const float*)st, 0, 0, 0.0f, n);
            dot = nvidia_cuda12__zzpackage_order_sum<NVIDIA_CUDA12__ZZPACKAGE_ORDER_DOT_FLOAT, 1u>(fn + r * n, 0, 0, (const float*)st, 0.0f, n);
        }
        const float inv = 1.0f / nn__silicon__sqrtf(sq / (float)n + norm_eps);
        const float got = dot * inv;
        if (threadIdx.x % WARP == 0u) lg[t * lg_stride + r] = got;
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_LOGITS_BOUNDS void nvidia_cuda12__zzprivate_hyper_logits_rows(float* lg, const uint16_t* streams, const uint16_t* fn,
                                                                                         uint64_t hidden, uint64_t mult, float norm_eps,
                                                                                         uint64_t rows, uint64_t lg_stride) {
    nvidia_cuda12__zzprivate_hyper_logits_rows_of<uint16_t>(lg, streams, fn, hidden, mult, norm_eps, rows, lg_stride);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_LOGITS_BOUNDS void nvidia_cuda12__zzprivate_hyper_logits_rows_fp32(float* lg, const float* streams, const uint16_t* fn,
                                                                                              uint64_t hidden, uint64_t mult, float norm_eps,
                                                                                              uint64_t rows, uint64_t lg_stride) {
    nvidia_cuda12__zzprivate_hyper_logits_rows_of<float>(lg, streams, fn, hidden, mult, norm_eps, rows, lg_stride);
}
static void nvidia_cuda12__zzprivate_hyper_logits_rows_launch(bool floats, float* lg, const void* streams, const uint16_t* fn, uint64_t hidden,
                                                              uint64_t mult, float norm_eps, uint64_t rows, uint64_t lg_stride) {
    const uint64_t want = (rows * NN__HYPER__MIX(mult) + NVIDIA_CUDA12__ZZPRIVATE_LOGITS_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_LOGITS_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &lg, &streams, &fn, &hidden, &mult, &norm_eps, &rows, &lg_stride };
    const size_t sizes[] = { sizeof lg, sizeof streams, sizeof fn, sizeof hidden, sizeof mult, sizeof norm_eps, sizeof rows, sizeof lg_stride };
    if (floats)
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_hyper_logits_rows_fp32, "nvidia_cuda12__zzprivate_hyper_logits_rows_fp32",
                            blocks, NVIDIA_CUDA12__ZZPRIVATE_LOGITS_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 8u);
    else
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_hyper_logits_rows, "nvidia_cuda12__zzprivate_hyper_logits_rows",
                            blocks, NVIDIA_CUDA12__ZZPRIVATE_LOGITS_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 8u);
}
/* nn's order as P = 64 and no pairs rule it; anything else, or nothing to do, is nn's. */
static bool nvidia_cuda12__zzprivate_hyper_logits_fit(uint64_t hidden, uint64_t mult, uint64_t rows) {
    return NN__REDUCE__PARTIALS == 64ull && !NN__REDUCE__PAIRS && hidden != 0u && NN__HYPER__MIX(mult) != 0u && rows != 0u;
}
static void nn_nvidia_cuda12__matrix__attention_hyper_connection_logits(float* lg, const uint16_t* streams, const uint16_t* fn, uint64_t hidden,
                                                                        uint64_t mult, float norm_eps, uint64_t rows, uint64_t lg_stride) {
    if (!nvidia_cuda12__zzprivate_hyper_logits_fit(hidden, mult, rows)) {
        nn_base__matrix__attention_hyper_connection_logits(lg, streams, fn, hidden, mult, norm_eps, rows, lg_stride);
        return;
    }
    nvidia_cuda12__zzprivate_hyper_logits_rows_launch(false, lg, streams, fn, hidden, mult, norm_eps, rows, lg_stride);
}
static void nn_nvidia_cuda12__matrix__attention_hyper_connection_logits_fp32(float* lg, const float* streams, const uint16_t* fn, uint64_t hidden,
                                                                             uint64_t mult, float norm_eps, uint64_t rows, uint64_t lg_stride) {
    if (!nvidia_cuda12__zzprivate_hyper_logits_fit(hidden, mult, rows)) {
        nn_base__matrix__attention_hyper_connection_logits_fp32(lg, streams, fn, hidden, mult, norm_eps, rows, lg_stride);
        return;
    }
    nvidia_cuda12__zzprivate_hyper_logits_rows_launch(true, lg, streams, fn, hidden, mult, norm_eps, rows, lg_stride);
}

static void nn_nvidia_cuda12__vector__attention_hyper_connection_logits(float* lg, const uint16_t* streams, const uint16_t* fn, uint64_t hidden,
                                                                        uint64_t mult, float norm_eps) {
    if (!nvidia_cuda12__zzprivate_hyper_logits_fit(hidden, mult, 1u)) {
        nn_base__vector__attention_hyper_connection_logits(lg, streams, fn, hidden, mult, norm_eps);
        return;
    }
    nvidia_cuda12__zzprivate_hyper_logits_rows_launch(false, lg, streams, fn, hidden, mult, norm_eps, 1u, 0u);
}
static void nn_nvidia_cuda12__vector__attention_hyper_connection_logits_fp32(float* lg, const float* streams, const uint16_t* fn, uint64_t hidden,
                                                                             uint64_t mult, float norm_eps) {
    if (!nvidia_cuda12__zzprivate_hyper_logits_fit(hidden, mult, 1u)) {
        nn_base__vector__attention_hyper_connection_logits_fp32(lg, streams, fn, hidden, mult, norm_eps);
        return;
    }
    nvidia_cuda12__zzprivate_hyper_logits_rows_launch(true, lg, streams, fn, hidden, mult, norm_eps, 1u, 0u);
}

/* A site's `pre` over streams of halves — GLM's — the same mix, and the collapse nn's sum in nn's order rounded to a half
 *   as nn rounds it, its overflow in the same fault word. */
template <uint32_t MULT>
static __device__ inline void nvidia_cuda12__zzprivate_hyper_pre(uint16_t* out, float* mix, const uint16_t* streams, const uint16_t* base,
                                                                 const uint16_t* scale, uint64_t hidden, uint64_t iters, float epsilon,
                                                                 unsigned int* overflowed) {
    const float* lg = mix + (2u + MULT) * MULT;
    const float s0 = nn__silicon__half_to_float(scale[0]), s1 = nn__silicon__half_to_float(scale[1]);
    const float s2 = nn__silicon__half_to_float(scale[2]);
    float pre[MULT];
#pragma unroll
    for (uint32_t i = 0u; i < MULT; ++i)
        pre[i] = 1.0f / (1.0f + nn__silicon__expf(-(lg[i] * s0 + nn__silicon__half_to_float(base[i])))) + epsilon;
    const uint64_t first = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane();
    if (first < NVIDIA_CUDA12__ZZPACKAGE_WARP) nvidia_cuda12__zzprivate_hyper_weights<MULT>(mix, lg, pre, base, s1, s2, iters, epsilon);
    for (uint64_t e = first; e < hidden; e += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < MULT; ++i) sum += pre[i] * nn__silicon__half_to_float(streams[i * hidden + e]);
        out[e] = nn_base__half__from_float(sum, overflowed);
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_PRE_BOUNDS void nvidia_cuda12__zzprivate_hyper_pre_4(uint16_t* out, float* mix,
    const uint16_t* streams, const uint16_t* base, const uint16_t* scale, uint64_t hidden, uint64_t iters, float epsilon, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_hyper_pre<4u>(out, mix, streams, base, scale, hidden, iters, epsilon, overflowed);
}

/* Four streams — sixteen entries of `comb`, within a warp; anything else is nn's. */
static void nn_nvidia_cuda12__vector__attention_hyper_connection_pre(uint16_t* out, float* mix, const uint16_t* streams, const uint16_t* base,
                                              const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters, float epsilon,
                                              unsigned int* overflowed) {
    if (mult != 4u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_pre(out, mix, streams, base, scale, hidden, mult, iters, epsilon, overflowed);
        return;
    }
    const uint64_t want = (hidden + NN__SILICON__LANES_MAX - 1u) / NN__SILICON__LANES_MAX;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &mix, &streams, &base, &scale, &hidden, &iters, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof mix, sizeof streams, sizeof base, sizeof scale, sizeof hidden, sizeof iters, sizeof epsilon,
                             sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_hyper_pre_4, "nvidia_cuda12__zzprivate_hyper_pre", blocks,
                        NN__SILICON__LANES_MAX, args, sizes, 9u);
}

/* Four streams — sixteen entries of `comb`, within a warp; anything else is nn's. */
static void nn_nvidia_cuda12__vector__attention_hyper_connection_pre_fp32(float* out, float* mix, const float* streams, const uint16_t* base,
                                                   const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters, float epsilon) {
    if (mult != 4u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_pre_fp32(out, mix, streams, base, scale, hidden, mult, iters, epsilon);
        return;
    }
    const uint64_t want = (hidden + NN__SILICON__LANES_MAX - 1u) / NN__SILICON__LANES_MAX;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &mix, &streams, &base, &scale, &hidden, &iters, &epsilon };
    const size_t sizes[] = { sizeof out, sizeof mix, sizeof streams, sizeof base, sizeof scale, sizeof hidden, sizeof iters, sizeof epsilon };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_hyper_pre_fp32_4, "nvidia_cuda12__zzprivate_hyper_pre_fp32", blocks,
                        NN__SILICON__LANES_MAX, args, sizes, 8u);
}

/* ⭐ A SITE'S `post` — nn's `nn__matrix__attention_hyper_connection_post_fp32` and `nn__matrix__attention_hyper_connection_post`,
 *   and their one-row doors as one row of them: stream j of row t becomes `post_j · y + Σ_i comb_ij · stream_i`, each
 *   element nn's expression in nn's order (▶ nn's `nn_base__matrix__attention_hyper_connection_post_fp32_body`), so the
 *   same bits. What is this family's own: a row's elements are one block's lanes, so a block reads its row's post weights
 *   and comb once, at one address in every lane, where nn's body has every lane divide its element by the width to find
 *   its row and read them itself; and the count of streams is the kernel's own, one to four, so the sums unroll. Over
 *   halves (GLM's) the sums rounded to a half as nn rounds them, an overflow in the door's fault word. */
#define NVIDIA_CUDA12__ZZPRIVATE_POST_BOUNDS __launch_bounds__(NN__SILICON__LANES_MAX)
template <typename T, uint32_t MULT>
static __device__ inline void nvidia_cuda12__zzprivate_hyper_post_of(T* out, const T* streams, const uint16_t* y, const float* post,
                                                                     uint64_t post_row, const float* comb, uint64_t comb_row,
                                                                     uint64_t hidden, uint64_t rows, uint64_t per_row,
                                                                     unsigned int* overflowed) {
    const uint64_t lanes = nn__silicon__lanes(), stride = per_row * lanes;
    for (uint64_t b = nn__silicon__block(); b < rows * per_row; b += nn__silicon__blocks()) {
        const uint64_t t = b / per_row;
        const float* pt = post + t * post_row;
        const float* ct = comb + t * comb_row;
        float p[MULT], c[MULT * MULT];
#pragma unroll
        for (uint32_t j = 0u; j < MULT; ++j) p[j] = pt[j];
#pragma unroll
        for (uint32_t k = 0u; k < MULT * MULT; ++k) c[k] = ct[k];
        const T* st = streams + t * MULT * hidden;
        T* ot = out + t * MULT * hidden;
        for (uint64_t e = (b - t * per_row) * lanes + nn__silicon__lane(); e < hidden; e += stride) {
            float s[MULT];
#pragma unroll
            for (uint32_t i = 0u; i < MULT; ++i) s[i] = nvidia_cuda12__zzprivate_hyper_value<T>(st[i * hidden + e]);
            const float ye = nn__silicon__half_to_float(y[t * hidden + e]);
#pragma unroll
            for (uint32_t j = 0u; j < MULT; ++j) {
                float sum = __fmul_rn(p[j], ye);      /* rounded alone, as nn's loop has it: unrolled, nvcc would fuse it into the first add */
#pragma unroll
                for (uint32_t i = 0u; i < MULT; ++i) sum += c[i * MULT + j] * s[i];
                if constexpr (sizeof(T) == 2u) ot[j * hidden + e] = nn_base__half__from_float(sum, overflowed);
                else ot[j * hidden + e] = sum;
            }
        }
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_POST_BOUNDS void nvidia_cuda12__zzprivate_hyper_post_fp32_1(
    float* out, const float* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_hyper_post_of<float, 1u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_POST_BOUNDS void nvidia_cuda12__zzprivate_hyper_post_fp32_2(
    float* out, const float* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_hyper_post_of<float, 2u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_POST_BOUNDS void nvidia_cuda12__zzprivate_hyper_post_fp32_3(
    float* out, const float* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_hyper_post_of<float, 3u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_POST_BOUNDS void nvidia_cuda12__zzprivate_hyper_post_fp32_4(
    float* out, const float* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_hyper_post_of<float, 4u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_POST_BOUNDS void nvidia_cuda12__zzprivate_hyper_post_1(
    uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_hyper_post_of<uint16_t, 1u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_POST_BOUNDS void nvidia_cuda12__zzprivate_hyper_post_2(
    uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_hyper_post_of<uint16_t, 2u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_POST_BOUNDS void nvidia_cuda12__zzprivate_hyper_post_3(
    uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_hyper_post_of<uint16_t, 3u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_POST_BOUNDS void nvidia_cuda12__zzprivate_hyper_post_4(
    uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_hyper_post_of<uint16_t, 4u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}

/* The launch: a row's blocks enough for one element a lane, up to nn's most blocks; false where the streams are not one to
 *   four or there is nothing to do, for the caller's generic door. `halves` picks the kernels over halves. */
static inline bool nvidia_cuda12__zzprivate_hyper_post_launch(bool halves, void* out, const void* streams, const uint16_t* y,
                                                              const float* post, uint64_t post_row, const float* comb,
                                                              uint64_t comb_row, uint64_t hidden, uint64_t mult, uint64_t rows,
                                                              unsigned int* overflowed) {
    if (mult == 0u || mult > NN__HYPER__MULT_MAX || hidden == 0u || rows == 0u) return false;
    static const void* const fp32[4] = { (const void*)nvidia_cuda12__zzprivate_hyper_post_fp32_1,
                                         (const void*)nvidia_cuda12__zzprivate_hyper_post_fp32_2,
                                         (const void*)nvidia_cuda12__zzprivate_hyper_post_fp32_3,
                                         (const void*)nvidia_cuda12__zzprivate_hyper_post_fp32_4 };
    static const void* const half[4] = { (const void*)nvidia_cuda12__zzprivate_hyper_post_1, (const void*)nvidia_cuda12__zzprivate_hyper_post_2,
                                         (const void*)nvidia_cuda12__zzprivate_hyper_post_3, (const void*)nvidia_cuda12__zzprivate_hyper_post_4 };
    static const char* const names[2][4] = {
        { "nvidia_cuda12__zzprivate_hyper_post_fp32_1", "nvidia_cuda12__zzprivate_hyper_post_fp32_2",
          "nvidia_cuda12__zzprivate_hyper_post_fp32_3", "nvidia_cuda12__zzprivate_hyper_post_fp32_4" },
        { "nvidia_cuda12__zzprivate_hyper_post_1", "nvidia_cuda12__zzprivate_hyper_post_2", "nvidia_cuda12__zzprivate_hyper_post_3",
          "nvidia_cuda12__zzprivate_hyper_post_4" } };
    uint64_t per_row = (hidden + NN__SILICON__LANES_MAX - 1u) / NN__SILICON__LANES_MAX;
    const uint64_t want = rows * per_row;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &streams, &y, &post, &post_row, &comb, &comb_row, &hidden, &rows, &per_row, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof streams, sizeof y, sizeof post, sizeof post_row, sizeof comb, sizeof comb_row, sizeof hidden,
                             sizeof rows, sizeof per_row, sizeof overflowed };
    nn__silicon__launch(halves ? half[mult - 1u] : fp32[mult - 1u], names[halves ? 1 : 0][mult - 1u], blocks, NN__SILICON__LANES_MAX, args,
                        sizes, 11u);
    return true;
}

/* Over rows of streams of floats — Qwen 4's, Flash-Next's and DeepSeek's — each row its post weights and its comb. */
static void nn_nvidia_cuda12__matrix__attention_hyper_connection_post_fp32(float* out, const float* streams, const uint16_t* y, const float* post,
                                                                           uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
                                                                           uint64_t mult, uint64_t rows) {
    if (!nvidia_cuda12__zzprivate_hyper_post_launch(false, out, streams, y, post, post_row, comb, comb_row, hidden, mult, rows, 0))
        nn_base__matrix__attention_hyper_connection_post_fp32(out, streams, y, post, post_row, comb, comb_row, hidden, mult, rows);
}
/* One row: its mix's post weights and comb, as nn's one-row door reads them. */
static void nn_nvidia_cuda12__vector__attention_hyper_connection_post_fp32(float* out, const float* streams, const uint16_t* y, const float* mix,
                                                                           uint64_t hidden, uint64_t mult) {
    if (!nvidia_cuda12__zzprivate_hyper_post_launch(false, out, streams, y, mix + mult, 0u, mix + 2u * mult, 0u, hidden, mult, 1u, 0))
        nn_base__vector__attention_hyper_connection_post_fp32(out, streams, y, mix, hidden, mult);
}
/* Over rows of streams of halves — GLM's — each row its own mix, `mix_stride` floats apart. */
static void nn_nvidia_cuda12__matrix__attention_hyper_connection_post(uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* mix,
                                                                      uint64_t hidden, uint64_t mult, uint64_t rows, uint64_t mix_stride,
                                                                      unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_hyper_post_launch(true, out, streams, y, mix + mult, mix_stride, mix + 2u * mult, mix_stride, hidden, mult,
                                                    rows, overflowed))
        nn_base__matrix__attention_hyper_connection_post(out, streams, y, mix, hidden, mult, rows, mix_stride, overflowed);
}
/* One row over halves. */
static void nn_nvidia_cuda12__vector__attention_hyper_connection_post(uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* mix,
                                                                      uint64_t hidden, uint64_t mult, unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_hyper_post_launch(true, out, streams, y, mix + mult, 0u, mix + 2u * mult, 0u, hidden, mult, 1u, overflowed))
        nn_base__vector__attention_hyper_connection_post(out, streams, y, mix, hidden, mult, overflowed);
}

/* ⭐ DEEPSEEK'S ENGRAM GATE IN nn'S ORDER — nn's `nn__vector__engram_gate_fp32` (▶ nn's `nn_base__vector__engram_gate_fp32_body`):
 *   stream j takes the value gated by the dot of the stream with `w_j ⊙ key_j` over both their rms and √hidden. nn's body
 *   runs a block a stream and its three sums one after another, 64 of the block's lanes a partial each; here a warp takes a
 *   stream and its lane i makes partials i and i + 32 of all three sums at once — the stream's squares (element p, p + 64,
 *   …), the key's (units of two halves: 2p, 2p + 1, then 128 on), the weighted stream's terms against the key (p, p + 64,
 *   …), each term nn's fused multiply-add onto its chain in nn's order — then the tree's first step (partial i with
 *   i + 32) and its steps 16 … 1 by the warp's shuffles, lane i with lane i ^ h: for i below h nn's add of partials i and
 *   i + h, above it the same two the other way round, which IEEE's add gives the same, so every lane ends with nn's sum.
 *   The gate and the add are nn's expressions, so the bits are nn's. `MEASURED` before it (nsys on the precision's 5060
 *   Ti, Qwen 4 35B's 20k prompt read as rows, a launch a row): nn's body 58 µs a call, 20,050 calls, 1.16 s of the
 *   prompt's 20.7 s of kernels (/mnt/nvme/precision_v400_nsys/q4_20k_ngram_auto). */
#define NVIDIA_CUDA12__ZZPRIVATE_GATE_BOUNDS __launch_bounds__(128)
template <uint32_t NB>
static __global__ NVIDIA_CUDA12__ZZPRIVATE_GATE_BOUNDS void nvidia_cuda12__zzprivate_engram_gate_fp32(float* streams, const uint16_t* kv,
                                                                                       const uint16_t* weight, uint64_t hidden,
                                                                                       uint64_t mult, float epsilon) {
    /* NB blocks of 512 elements held in registers (hidden at most 512·NB): the stream's values and the value's read in the
     *   sums' pass, so the add after the gate reads nothing; NB 0 any width, the add a pass of its own */
    constexpr uint32_t KEEP = NB > 0u ? NB : 1u;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % 32u;
    const uint64_t j = (uint64_t)nn__silicon__lane() / 32u;
    if (j >= mult) return;
    float* s = streams + j * hidden;
    const uint16_t* key = kv + j * hidden;
    const uint16_t* wj = weight + j * hidden;
    const uint16_t* value = kv + mult * hidden;
    /* a block of 512 elements at a time, every load of the block's terms for both partials issued before any is added —
     *   one wait on memory a block: in a block, partial p takes the stream's and the dot's terms at p + 64u (u below 8)
     *   and the key's squares at units 2p + 128u (u below 4), each chain still in element order */
    float hh[2] = {0.0f, 0.0f}, kk[2] = {0.0f, 0.0f}, dt[2] = {0.0f, 0.0f};
    float held[KEEP][2][8], vals[KEEP][2][8];
    const uint64_t blocks = NB > 0u ? NB : (hidden + 511u) / 512u;
#pragma unroll
    for (uint64_t bk = 0u; bk < blocks; ++bk) {
        const uint64_t e0 = 512u * bk;
        float sv[2][8], wv[2][8], kd[2][8], k0[2][4], k1[2][4];
#pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            const uint64_t p = lane + 32u * q;
#pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u) {
                const uint64_t e = e0 + p + 64u * u;
                const bool in = e < hidden;
                sv[q][u] = in ? s[e] : 0.0f;
                wv[q][u] = in ? nn__silicon__half_to_float(wj[e]) : 0.0f;
                kd[q][u] = in ? nn__silicon__half_to_float(key[e]) : 0.0f;
                if (NB > 0u) {
                    held[NB > 0u ? bk : 0u][q][u] = sv[q][u];
                    vals[NB > 0u ? bk : 0u][q][u] = in ? nn__silicon__half_to_float(value[e]) : 0.0f;
                }
            }
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint64_t e = e0 + 2u * p + 128u * u;
                k0[q][u] = e < hidden ? nn__silicon__half_to_float(key[e]) : 0.0f;
                k1[q][u] = e + 1u < hidden ? nn__silicon__half_to_float(key[e + 1u]) : 0.0f;
            }
        }
#pragma unroll
        for (uint32_t q = 0u; q < 2u; ++q) {
            const uint64_t p = lane + 32u * q;
#pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u)
                if (e0 + p + 64u * u < hidden) {
                    hh[q] = nn_base__float__multiply_add(sv[q][u], sv[q][u], hh[q]);
                    dt[q] = nn_base__float__multiply_add(nn_base__float__multiply(sv[q][u], wv[q][u]), kd[q][u], dt[q]);
                }
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint64_t e = e0 + 2u * p + 128u * u;
                if (e < hidden) kk[q] = nn_base__float__multiply_add(k0[q][u], k0[q][u], kk[q]);
                if (e + 1u < hidden) kk[q] = nn_base__float__multiply_add(k1[q][u], k1[q][u], kk[q]);
            }
        }
    }
    float h2 = hh[0] + hh[1], k2 = kk[0] + kk[1], d2 = dt[0] + dt[1];
#pragma unroll
    for (int h = 16; h >= 1; h /= 2) {
        h2 = h2 + __shfl_xor_sync(0xFFFFFFFFu, h2, h);
        k2 = k2 + __shfl_xor_sync(0xFFFFFFFFu, k2, h);
        d2 = d2 + __shfl_xor_sync(0xFFFFFFFFu, d2, h);
    }
    const float n = (float)(uint32_t)hidden;
    const float d = d2 / nn__silicon__sqrtf(h2 / n + epsilon) / nn__silicon__sqrtf(k2 / n + epsilon) / nn__silicon__sqrtf(n);
    const float a = d < 0.0f ? -d : d;
    const float root = nn__silicon__sqrtf(a > 1e-6f ? a : 1e-6f);
    const float gate = 1.0f / (1.0f + nn__silicon__expf(d < 0.0f ? root : -root));
    if (NB > 0u) {
#pragma unroll
        for (uint32_t bk = 0u; bk < KEEP; ++bk)
#pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q)
#pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) {
                    const uint64_t e = 512u * bk + lane + 32u * q + 64u * u;
                    if (e < hidden) {
                        float x = held[bk][q][u];
                        x += gate * vals[bk][q][u];
                        s[e] = x;
                    }
                }
        return;
    }
#pragma unroll 8
    for (uint64_t c = lane; c < hidden; c += 32u) s[c] += gate * nn__silicon__half_to_float(value[c]);
}
/* A warp a stream, one block: up to four streams (nn's NN__HYPER__MULT_MAX), else nn's body; a stream of at most 2,560
 *   elements held in the warp's registers (Qwen 4's 2,048, Flash-Next's 2,560), a wider one read twice. */
static void nn_nvidia_cuda12__vector__engram_gate_fp32(float* streams, const uint16_t* kv, const uint16_t* weight, uint64_t hidden,
                                                       uint64_t mult, float epsilon) {
    if (mult == 0u || mult > 4u || hidden == 0u) {
        nn_base__vector__engram_gate_fp32(streams, kv, weight, hidden, mult, epsilon);
        return;
    }
    const uint64_t nb = (hidden + 511u) / 512u;
    const void* kernel = nb <= 1u ? (const void*)nvidia_cuda12__zzprivate_engram_gate_fp32<1u>
                       : nb == 2u ? (const void*)nvidia_cuda12__zzprivate_engram_gate_fp32<2u>
                       : nb == 3u ? (const void*)nvidia_cuda12__zzprivate_engram_gate_fp32<3u>
                       : nb == 4u ? (const void*)nvidia_cuda12__zzprivate_engram_gate_fp32<4u>
                       : nb == 5u ? (const void*)nvidia_cuda12__zzprivate_engram_gate_fp32<5u>
                                  : (const void*)nvidia_cuda12__zzprivate_engram_gate_fp32<0u>;
    void* args[] = { &streams, &kv, &weight, &hidden, &mult, &epsilon };
    const size_t sizes[] = { sizeof streams, sizeof kv, sizeof weight, sizeof hidden, sizeof mult, sizeof epsilon };
    nn__silicon__launch(kernel, "nvidia_cuda12__zzprivate_engram_gate_fp32", 1u, (uint32_t)(32u * mult), args, sizes, 6u);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_HYPER_CUH */
