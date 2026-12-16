#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_HYPER_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_HYPER_CUH
/* ══ hyper's DOOR, RUN FASTER — amd_rocm_base ══════════════════════════════════════════════════════════════════════
 * nn's hyper-connection doors (`nn/cpu/opcodes/hyper__abi.cuh`), where this family covers them: a site's map's logits, its
 * `pre` and its `post`, over streams of floats and of halves, `pre` at four streams, `post` at one to four and over rows. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ⭐ A SITE'S `pre`, ITS MIX AND ITS COLLAPSE, AT A KNOWN NUMBER OF STREAMS — nn's body sizes its arrays by the streams it
 *   is handed, and one lane works the mix's Sinkhorn iterations out of memory while the rest collapse: `MEASURED` with
 *   rocprof on DeepSeek's chunk (node03), 83 us a call where the collapse alone is 4. Here the count is the kernel's own,
 *   and the first wave works the mix a lane an entry of `comb` (`MULT · MULT` of them): a row's or a column's sum is read
 *   across the lanes by shuffles and added in nn's order by every lane of it, so each entry is nn's expression in nn's
 *   order (▶ nn's `nn_base__vector__attention_hyper_connection_pre_fp32_body` and its `weights`). Every lane of the wave runs the shuffles; the
 *   lanes past the entries work a copy and write nothing. */
template <uint32_t MULT>
static __device__ inline void amd_rocm_base__zzprivate_hyper_weights(float* mix, const float* lg, const float* pre, const uint16_t* base,
                                                                         float s1, float s2, uint64_t iters, float epsilon) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE), l = lane % (MULT * MULT);
    const uint32_t i = l / MULT, j = l % MULT, k = 2u * MULT + l;
    float c = lg[k] * s2 + nn__silicon__half_to_float(base[k]);   /* each row a softmax over its columns, plus epsilon */
    float top = -NN__KERNELS__INFINITY, sum = 0.0f;
#pragma unroll
    for (uint32_t jj = 0u; jj < MULT; ++jj) {
        const float x = AMD_ROCM_BASE__ZZPACKAGE_SHFL(c, (int)(i * MULT + jj));
        if (x > top) top = x;
    }
    c = nn__silicon__expf(c - top);
#pragma unroll
    for (uint32_t jj = 0u; jj < MULT; ++jj) sum += AMD_ROCM_BASE__ZZPACKAGE_SHFL(c, (int)(i * MULT + jj));
    c = c / sum + epsilon;
    for (uint64_t it = 0u; it < iters; ++it) {              /* the columns, then — past the first — rows and columns */
        if (it != 0u) {
            float row = 0.0f;
#pragma unroll
            for (uint32_t jj = 0u; jj < MULT; ++jj) row += AMD_ROCM_BASE__ZZPACKAGE_SHFL(c, (int)(i * MULT + jj));
            c /= row + epsilon;
        }
        float col = 0.0f;
#pragma unroll
        for (uint32_t ii = 0u; ii < MULT; ++ii) col += AMD_ROCM_BASE__ZZPACKAGE_SHFL(c, (int)(ii * MULT + j));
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
static __device__ inline void amd_rocm_base__zzprivate_hyper_pre_fp32(float* out, float* mix, const float* streams, const uint16_t* base,
                                                                          const uint16_t* scale, uint64_t hidden, uint64_t iters, float epsilon) {
    const float* lg = mix + (2u + MULT) * MULT;
    const float s0 = nn__silicon__half_to_float(scale[0]), s1 = nn__silicon__half_to_float(scale[1]);
    const float s2 = nn__silicon__half_to_float(scale[2]);
    float pre[MULT];
#pragma unroll
    for (uint32_t i = 0u; i < MULT; ++i)
        pre[i] = 1.0f / (1.0f + nn__silicon__expf(-(lg[i] * s0 + nn__silicon__half_to_float(base[i])))) + epsilon;
    const uint64_t first = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane();
    if (first < AMD_ROCM_BASE__ZZPRIVATE_WAVE) amd_rocm_base__zzprivate_hyper_weights<MULT>(mix, lg, pre, base, s1, s2, iters, epsilon);
    for (uint64_t e = first; e < hidden; e += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < MULT; ++i) sum += pre[i] * streams[i * hidden + e];
        out[e] = sum;
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hyper_pre_fp32_4(float* out, float* mix, const float* streams,
    const uint16_t* base, const uint16_t* scale, uint64_t hidden, uint64_t iters, float epsilon) {
    amd_rocm_base__zzprivate_hyper_pre_fp32<4u>(out, mix, streams, base, scale, hidden, iters, epsilon);
}

/* ⭐ A SITE'S MAP'S LOGITS — nn's `nn__vector__attention_hyper_connection_logits`, a block a logit and a lane a stride of the streams, the same sums in the
 *   same order (a lane's squares and products element by element, then the block's fold), so the same bits. What is this
 *   family's own: a lane's elements read RUN at a time, all in flight together, where nn's body waits for each before
 *   the next — `MEASURED` with rocprof on a GLM ring machine (node03): nn's body 29 us a site, 24 blocks of 256 lanes
 *   each walking 64 elements of the streams and of the map a load at a time. The streams are halves (GLM's) or floats
 *   (DeepSeek's, ▶ nn's THE STREAMS AS FLOATS): `T` is the type, read as nn's door for it reads it. */
#define AMD_ROCM_BASE__ZZPRIVATE_HYPER_LANES 256u      /* nn's door's */
#define AMD_ROCM_BASE__ZZPRIVATE_HYPER_RUN   16u
#define AMD_ROCM_BASE__ZZPRIVATE_HYPER_BOUNDS __launch_bounds__(AMD_ROCM_BASE__ZZPRIVATE_HYPER_LANES)
template <typename T>
static __device__ inline float amd_rocm_base__zzprivate_hyper_value(T vector) {
    if constexpr (sizeof(T) == 2u) return nn__silicon__half_to_float(vector);
    else return vector;
}
template <typename T>
static __device__ inline void amd_rocm_base__zzprivate_hyper_logits_of(float* lg, const T* streams, const uint16_t* fn, uint64_t hidden,
                                                                          uint64_t mult, float norm_eps) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), n = mult * hidden, rows = NN__HYPER__MIX(mult);
    const uint32_t RUN = AMD_ROCM_BASE__ZZPRIVATE_HYPER_RUN;
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const uint16_t* row = fn + r * n;
        float sq = 0.0f, dot = 0.0f;
        uint64_t c = lane;
        for (; c + (RUN - 1u) * lanes < n; c += RUN * lanes) {
            float v[AMD_ROCM_BASE__ZZPRIVATE_HYPER_RUN], g[AMD_ROCM_BASE__ZZPRIVATE_HYPER_RUN];
#pragma unroll
            for (uint32_t u = 0u; u < RUN; ++u) {
                v[u] = amd_rocm_base__zzprivate_hyper_value<T>(streams[c + u * lanes]);
                g[u] = nn__silicon__half_to_float(row[c + u * lanes]);
            }
#pragma unroll
            for (uint32_t u = 0u; u < RUN; ++u) {
                sq += v[u] * v[u];
                dot += g[u] * v[u];
            }
        }
        for (; c < n; c += lanes) {
            const float v = amd_rocm_base__zzprivate_hyper_value<T>(streams[c]);
            sq += v * v;
            dot += nn__silicon__half_to_float(row[c]) * v;
        }
        const float inv = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(sq) / (float)n + norm_eps);
        const float got = nn__silicon__lanes_sum(dot) * inv;
        if (lane == 0ull) lg[r] = got;
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_HYPER_BOUNDS void amd_rocm_base__zzprivate_hyper_logits(
    float* lg, const uint16_t* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult, float norm_eps) {
    amd_rocm_base__zzprivate_hyper_logits_of<uint16_t>(lg, streams, fn, hidden, mult, norm_eps);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_HYPER_BOUNDS void amd_rocm_base__zzprivate_hyper_logits_fp32(
    float* lg, const float* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult, float norm_eps) {
    amd_rocm_base__zzprivate_hyper_logits_of<float>(lg, streams, fn, hidden, mult, norm_eps);
}
/* nn's door's blocks and lanes, so a lane's stride and the fold are nn's; any count of streams. */
static void nn_amd_rocm_base__vector__attention_hyper_connection_logits(float* lg, const uint16_t* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult,
                                                    float norm_eps) {
    const uint64_t rows = NN__HYPER__MIX(mult);
    if (rows == 0u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_logits(lg, streams, fn, hidden, mult, norm_eps);
        return;
    }
    const uint32_t blocks = rows < NN__KERNELS__BLOCKS_MAX ? (uint32_t)rows : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &lg, &streams, &fn, &hidden, &mult, &norm_eps };
    const size_t sizes[] = { sizeof lg, sizeof streams, sizeof fn, sizeof hidden, sizeof mult, sizeof norm_eps };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_hyper_logits, "amd_rocm_base__zzprivate_hyper_logits", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_HYPER_LANES, args, sizes, 6u);
}

/* The same over streams of floats. */
static void nn_amd_rocm_base__vector__attention_hyper_connection_logits_fp32(float* lg, const float* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult,
                                                         float norm_eps) {
    const uint64_t rows = NN__HYPER__MIX(mult);
    if (rows == 0u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_logits_fp32(lg, streams, fn, hidden, mult, norm_eps);
        return;
    }
    const uint32_t blocks = rows < NN__KERNELS__BLOCKS_MAX ? (uint32_t)rows : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &lg, &streams, &fn, &hidden, &mult, &norm_eps };
    const size_t sizes[] = { sizeof lg, sizeof streams, sizeof fn, sizeof hidden, sizeof mult, sizeof norm_eps };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_hyper_logits_fp32, "amd_rocm_base__zzprivate_hyper_logits_fp32", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_HYPER_LANES, args, sizes, 6u);
}

/* A site's `pre` over streams of halves — GLM's — the same mix, and the collapse nn's sum in nn's order rounded to a half
 *   as nn rounds it, its overflow in the same fault word (▶ kernels.cuh `amd_rocm_base__zzpackage_to_half`). `MEASURED`
 *   with rocprof on a GLM ring machine (node03): nn's body 84 us a site, the first lane's Sinkhorn iterations out of
 *   memory while the rest wait. */
template <uint32_t MULT>
static __device__ inline void amd_rocm_base__zzprivate_hyper_pre(uint16_t* out, float* mix, const uint16_t* streams, const uint16_t* base,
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
    if (first < AMD_ROCM_BASE__ZZPRIVATE_WAVE) amd_rocm_base__zzprivate_hyper_weights<MULT>(mix, lg, pre, base, s1, s2, iters, epsilon);
    for (uint64_t e = first; e < hidden; e += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < MULT; ++i) sum += pre[i] * nn__silicon__half_to_float(streams[i * hidden + e]);
        out[e] = amd_rocm_base__zzpackage_to_half(sum, overflowed);
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hyper_pre_4(uint16_t* out, float* mix, const uint16_t* streams,
    const uint16_t* base, const uint16_t* scale, uint64_t hidden, uint64_t iters, float epsilon, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hyper_pre<4u>(out, mix, streams, base, scale, hidden, iters, epsilon, overflowed);
}

/* Four streams — sixteen entries of `comb`, within a wave; anything else is nn's. */
static void nn_amd_rocm_base__vector__attention_hyper_connection_pre(uint16_t* out, float* mix, const uint16_t* streams, const uint16_t* base,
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
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_hyper_pre_4, "amd_rocm_base__zzprivate_hyper_pre", blocks,
                        NN__SILICON__LANES_MAX, args, sizes, 9u);
}

/* Four streams — sixteen entries of `comb`, within a wave; anything else is nn's. */
static void nn_amd_rocm_base__vector__attention_hyper_connection_pre_fp32(float* out, float* mix, const float* streams, const uint16_t* base,
                                                      const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters, float epsilon) {
    if (mult != 4u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_pre_fp32(out, mix, streams, base, scale, hidden, mult, iters, epsilon);
        return;
    }
    const uint64_t want = (hidden + NN__SILICON__LANES_MAX - 1u) / NN__SILICON__LANES_MAX;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &mix, &streams, &base, &scale, &hidden, &iters, &epsilon };
    const size_t sizes[] = { sizeof out, sizeof mix, sizeof streams, sizeof base, sizeof scale, sizeof hidden, sizeof iters, sizeof epsilon };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_hyper_pre_fp32_4, "amd_rocm_base__zzprivate_hyper_pre_fp32", blocks,
                        NN__SILICON__LANES_MAX, args, sizes, 8u);
}

/* ⭐ A SITE'S `post` — nn's `nn__matrix__attention_hyper_connection_post_fp32` and `nn__matrix__attention_hyper_connection_post`,
 *   and their one-row doors as one row of them: stream j of row t becomes `post_j · y + Σ_i comb_ij · stream_i`, each
 *   element nn's expression in nn's order (▶ nn's `nn_base__matrix__attention_hyper_connection_post_fp32_body`), so the
 *   same bits. What is this family's own: a row's elements are one block's lanes, so its post weights and its comb are
 *   at one address in every lane — the scalar unit's loads, once a block — where nn's body has every lane divide its
 *   element by the width to find its row and read them itself; and the count of streams is the kernel's own, one to
 *   four. `MEASURED` with the door bench (BENCH_QWEN4_DECODE_ONLY, node03, an MI50): nn's body over Qwen 4's row of four
 *   streams of 2,048 7.4 us a call queued back to back, where an elementwise door of that width is 2.2 – 3.0. Over halves
 *   (GLM's) the sums rounded to a half as nn rounds them, an overflow in the door's fault word. */
template <typename T, uint32_t MULT>
static __device__ inline void amd_rocm_base__zzprivate_hyper_post_of(T* out, const T* streams, const uint16_t* y, const float* post,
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
            for (uint32_t i = 0u; i < MULT; ++i) s[i] = amd_rocm_base__zzprivate_hyper_value<T>(st[i * hidden + e]);
            const float ye = nn__silicon__half_to_float(y[t * hidden + e]);
#pragma unroll
            for (uint32_t j = 0u; j < MULT; ++j) {
                float sum = p[j] * ye;
#pragma unroll
                for (uint32_t i = 0u; i < MULT; ++i) sum += c[i * MULT + j] * s[i];
                if constexpr (sizeof(T) == 2u) ot[j * hidden + e] = nn_base__half__from_float(sum, overflowed);
                else ot[j * hidden + e] = sum;
            }
        }
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hyper_post_fp32_1(
    float* out, const float* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hyper_post_of<float, 1u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hyper_post_fp32_2(
    float* out, const float* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hyper_post_of<float, 2u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hyper_post_fp32_3(
    float* out, const float* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hyper_post_of<float, 3u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hyper_post_fp32_4(
    float* out, const float* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hyper_post_of<float, 4u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hyper_post_1(
    uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hyper_post_of<uint16_t, 1u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hyper_post_2(
    uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hyper_post_of<uint16_t, 2u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hyper_post_3(
    uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hyper_post_of<uint16_t, 3u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hyper_post_4(
    uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
    uint64_t rows, uint64_t per_row, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hyper_post_of<uint16_t, 4u>(out, streams, y, post, post_row, comb, comb_row, hidden, rows, per_row, overflowed);
}

/* The launch: a row's blocks enough for one element a lane, up to nn's most blocks; false where the streams are not one to
 *   four or there is nothing to do, for the caller's generic door. `halves` picks the kernels over halves. */
static inline bool amd_rocm_base__zzprivate_hyper_post_launch(bool halves, void* out, const void* streams, const uint16_t* y,
                                                              const float* post, uint64_t post_row, const float* comb,
                                                              uint64_t comb_row, uint64_t hidden, uint64_t mult, uint64_t rows,
                                                              unsigned int* overflowed) {
    if (mult == 0u || mult > NN__HYPER__MULT_MAX || hidden == 0u || rows == 0u) return false;
    static const void* const fp32[4] = { (const void*)amd_rocm_base__zzprivate_hyper_post_fp32_1,
                                         (const void*)amd_rocm_base__zzprivate_hyper_post_fp32_2,
                                         (const void*)amd_rocm_base__zzprivate_hyper_post_fp32_3,
                                         (const void*)amd_rocm_base__zzprivate_hyper_post_fp32_4 };
    static const void* const half[4] = { (const void*)amd_rocm_base__zzprivate_hyper_post_1, (const void*)amd_rocm_base__zzprivate_hyper_post_2,
                                         (const void*)amd_rocm_base__zzprivate_hyper_post_3, (const void*)amd_rocm_base__zzprivate_hyper_post_4 };
    static const char* const names[2][4] = {
        { "amd_rocm_base__zzprivate_hyper_post_fp32_1", "amd_rocm_base__zzprivate_hyper_post_fp32_2",
          "amd_rocm_base__zzprivate_hyper_post_fp32_3", "amd_rocm_base__zzprivate_hyper_post_fp32_4" },
        { "amd_rocm_base__zzprivate_hyper_post_1", "amd_rocm_base__zzprivate_hyper_post_2", "amd_rocm_base__zzprivate_hyper_post_3",
          "amd_rocm_base__zzprivate_hyper_post_4" } };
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
static void nn_amd_rocm_base__matrix__attention_hyper_connection_post_fp32(float* out, const float* streams, const uint16_t* y, const float* post,
                                                                       uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
                                                                       uint64_t mult, uint64_t rows) {
    if (!amd_rocm_base__zzprivate_hyper_post_launch(false, out, streams, y, post, post_row, comb, comb_row, hidden, mult, rows, 0))
        nn_base__matrix__attention_hyper_connection_post_fp32(out, streams, y, post, post_row, comb, comb_row, hidden, mult, rows);
}
/* One row: its mix's post weights and comb, as nn's one-row door reads them. */
static void nn_amd_rocm_base__vector__attention_hyper_connection_post_fp32(float* out, const float* streams, const uint16_t* y, const float* mix,
                                                                       uint64_t hidden, uint64_t mult) {
    if (!amd_rocm_base__zzprivate_hyper_post_launch(false, out, streams, y, mix + mult, 0u, mix + 2u * mult, 0u, hidden, mult, 1u, 0))
        nn_base__vector__attention_hyper_connection_post_fp32(out, streams, y, mix, hidden, mult);
}
/* Over rows of streams of halves — GLM's — each row its own mix, `mix_stride` floats apart. */
static void nn_amd_rocm_base__matrix__attention_hyper_connection_post(uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* mix,
                                                                  uint64_t hidden, uint64_t mult, uint64_t rows, uint64_t mix_stride,
                                                                  unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_hyper_post_launch(true, out, streams, y, mix + mult, mix_stride, mix + 2u * mult, mix_stride, hidden, mult,
                                                    rows, overflowed))
        nn_base__matrix__attention_hyper_connection_post(out, streams, y, mix, hidden, mult, rows, mix_stride, overflowed);
}
/* One row over halves. */
static void nn_amd_rocm_base__vector__attention_hyper_connection_post(uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* mix,
                                                                  uint64_t hidden, uint64_t mult, unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_hyper_post_launch(true, out, streams, y, mix + mult, 0u, mix + 2u * mult, 0u, hidden, mult, 1u, overflowed))
        nn_base__vector__attention_hyper_connection_post(out, streams, y, mix, hidden, mult, overflowed);
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_HYPER_CUH */
