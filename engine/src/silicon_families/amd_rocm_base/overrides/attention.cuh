#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_ATTENTION_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_ATTENTION_CUH
/* ══ attention's DOORS, RUN FASTER — amd_rocm_base ═════════════════════════════════════════════════════════════════
 * nn's attention doors (`nn/cpu/opcodes/attention__abi.cuh`), where this family covers them: the scores and the mix
 * over heads of 128 or 256, as one call or as the two residual passes, and two residuals' merge; the grouped scores, the
 * mix as halves and the causal mix over heads of 512 too, and those two over rows of keys of their own; MLA's absorb and
 * expand, a row or many; a few queries' mix over a few states as wide as the model. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ⭐ ATTENTION'S TWO RESIDUAL PASSES, SPREAD OVER THE BLOCK — nn's `nn__vector__attention_weights` gives a lane a position and sums
 *   its whole dot product alone, reading a key row with lanes two kilobytes apart; `nn__vector__attention_residual_mix` gives a lane
 *   an element of the head and walks every position in turn. `MEASURED` on the 27B at 1000 positions: 0.41 and 0.21 ms
 *   a layer, 20 ms of a 76 ms token, for 4 MB of keys and values a layer. Here, still a block a query head:
 *   · the scores: sixteen lanes a position, each holding `D / 16` of the head's query, so a wave reads four key rows
 *     whole a step, four steps in flight; the sixteen parts summed by shuffles. The softmax's largest score and sum
 *     are the family's fold, as nn's are, and each score is exponentiated by the lane that wrote it.
 *   · the mix: the block's four waves take every fourth position, each lane `D / 64` elements of the head, so a wave
 *     reads a value row whole; the four waves' sums added in shared memory once.
 *   The products and their fp32 sums are nn's; only the order they are added in differs. Heads of 128 or 256.
 * ⭐ AND THE ONE-CALL PAIR IS THE SAME TWO PASSES: `nn__vector__attention_scores` is the weights divided by their sum, by the lane
 *   that wrote each (`NORM`), and `nn__vector__attention_mix` the mix written as halves rather than into a residual (`HALVES`) —
 *   the 27B's fp16 cache ran nn's bodies, a block a head with a lane a position, and decoded 30 ms a token slower than
 *   the tiered cache over the same positions. */
template <uint32_t D, bool NORM>
static __device__ inline void amd_rocm_base__zzprivate_attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys,
                                                                             uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    const uint32_t PER = D / 16u;                                         /* a lane's halves of a head: 8 or 16 */
    const uint32_t t = (uint32_t)nn__silicon__lane(), sub = t % 16u, slot = t / 16u;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D;
    const float scale = 1.0f / nn__silicon__sqrtf((float)D);
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        const uint16_t* kh = keys + (h / group) * D + sub * PER;
        float* ph = scores + h * length;
        uint32_t qv[PER / 2u];
        const uint32_t* qw = (const uint32_t*)(query + h * D + sub * PER);
#pragma unroll
        for (uint32_t i = 0u; i < PER / 2u; ++i) qv[i] = qw[i];
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t base = slot; base < length; base += 64u) {           /* four positions a lane group in flight */
            uint32_t kv[4][PER / 2u];
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint64_t pos = base + 16u * u < length ? base + 16u * u : base;
                const uint32_t* kw = (const uint32_t*)(kh + pos * row);
#pragma unroll
                for (uint32_t i = 0u; i < PER / 2u; ++i) kv[u][i] = kw[i];
            }
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < PER / 2u; ++i) dot = nn__silicon__dot2(qv[i], kv[u][i], dot);
                for (uint32_t off = 8u; off > 0u; off >>= 1) dot += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(dot, (int)off);
                const uint64_t pos = base + 16u * u;
                if (pos < length) {
                    const float score = dot * scale;
                    if (sub == 0u) ph[pos] = score;
                    top = score > top ? score : top;
                }
            }
        }
        top = nn__silicon__lanes_max(top);
        float part = 0.0f;                     /* each score exponentiated by the lane that wrote it */
        if (sub == 0u)
            for (uint64_t pos = slot; pos < length; pos += 16u) {
                const float e = nn__silicon__expf(ph[pos] - top);
                ph[pos] = e;
                part += e;
            }
        const float sum = nn__silicon__lanes_sum(part);
        if (NORM) {
            const float inv = 1.0f / sum;
            if (sub == 0u)
                for (uint64_t pos = slot; pos < length; pos += 16u) ph[pos] *= inv;
        } else if (t == 0u) {
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D)] = top;
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 1ull] = sum;
        }
    }
}
#ifndef AMD_ROCM_BASE__ZZPRIVATE_MIX_FLIGHT
#define AMD_ROCM_BASE__ZZPRIVATE_MIX_FLIGHT 32u
#endif
template <bool HALVES>
static __device__ inline void amd_rocm_base__zzprivate_attention_mix_slice(float* res_e, uint16_t* o_e, const float* ph,
                                                                          const uint16_t* ve, uint64_t row, uint64_t length,
                                                                          unsigned int* overflowed) {
    const uint32_t FLIGHT = AMD_ROCM_BASE__ZZPRIVATE_MIX_FLIGHT;          /* positions a wave has in flight */
    __shared__ float waves[AMD_ROCM_BASE__ZZPRIVATE_ROWS][AMD_ROCM_BASE__ZZPRIVATE_WAVE];
    const uint32_t t = (uint32_t)nn__silicon__lane();
    const uint32_t lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE, wave = t / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint16_t* vl = ve + lane;
    float acc = 0.0f;
    for (uint64_t base = wave; base < length; base += FLIGHT * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
        uint16_t vv[FLIGHT];
        float wv[FLIGHT];
#pragma unroll
        for (uint32_t u = 0u; u < FLIGHT; ++u) {
            const uint64_t at = base + AMD_ROCM_BASE__ZZPRIVATE_ROWS * u;
            const bool real = at < length;
            const uint64_t pos = real ? at : base;
            vv[u] = vl[pos * row];
            wv[u] = real ? ph[pos] : 0.0f;
        }
#pragma unroll
        for (uint32_t u = 0u; u < FLIGHT; ++u) acc = __builtin_fmaf(wv[u], nn__silicon__half_to_float(vv[u]), acc);
    }
    waves[wave][lane] = acc;
    __syncthreads();
    if (t < AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < AMD_ROCM_BASE__ZZPRIVATE_ROWS; ++w) sum += waves[w][t];
        if (HALVES) o_e[t] = nn_base__half__from_float(sum, overflowed);
        else res_e[t] = sum;
    }
    __syncthreads();
}
/* ⭐ A WHOLE HEAD A BLOCK — the prompt's causal mix, rows mix and rows residual mix, where the rows' heads fill the card many times over. Lane
 *   `l` holds the head's elements `l·PER` to `l·PER + PER − 1` and reads them a 32-bit word at a time, eight positions in
 *   flight: a wave covers the head in one load a position, where the slice function's lane reads one half. Each element's
 *   chain is the slice function's — wave `w` its positions `w`, `w + 4`, …, in order, the four waves' parts added in wave
 *   order — and every multiply-add of both is written fused, so a compiler that pairs a lane's two elements into packed
 *   fp32 (gfx90a, gfx950) cannot split one form's into a multiply and an add (▶ primitives.cuh's squares): a prompt's
 *   rows and its positions a token at a time are the same bits. `MEASURED` node03 2026-12-02 (measurements/2026-12-02_
 *   prompt_mix_heads_node03.md): the 14B's causal mix 2,126 ms a 2k prompt as slices, 1,091 as this kernel. */
template <uint32_t D, bool HALVES>
static __device__ inline void amd_rocm_base__zzprivate_attention_mix_head(float* res_h, uint16_t* o_h, const float* ph, const uint16_t* vh,
                                                                              uint64_t row, uint64_t length, unsigned int* overflowed) {
    const uint32_t PER = D / 64u;                                         /* a lane's elements of a head: 2, 4 or 8 */
    __shared__ float waves[AMD_ROCM_BASE__ZZPRIVATE_ROWS][D];
    const uint32_t t = (uint32_t)nn__silicon__lane();
    const uint32_t lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE, wave = t / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint16_t* vl = vh + lane * PER;
    float acc[PER];
#pragma unroll
    for (uint32_t e = 0u; e < PER; ++e) acc[e] = 0.0f;
    for (uint64_t base = wave; base < length; base += 8u * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {   /* eight positions in flight */
        uint32_t vv[8][PER / 2u];
        float wv[8];
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            const uint64_t at = base + AMD_ROCM_BASE__ZZPRIVATE_ROWS * u;
            const bool real = at < length;
            const uint64_t pos = real ? at : base;
            const uint32_t* vw = (const uint32_t*)(vl + pos * row);
#pragma unroll
            for (uint32_t i = 0u; i < PER / 2u; ++i) vv[u][i] = vw[i];
            wv[u] = real ? ph[pos] : 0.0f;
        }
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u)
#pragma unroll
            for (uint32_t i = 0u; i < PER / 2u; ++i) {
                acc[2u * i] = __builtin_fmaf(wv[u], nn__silicon__half_to_float((uint16_t)(vv[u][i] & 0xFFFFu)), acc[2u * i]);
                acc[2u * i + 1u] = __builtin_fmaf(wv[u], nn__silicon__half_to_float((uint16_t)(vv[u][i] >> 16)), acc[2u * i + 1u]);
            }
    }
#pragma unroll
    for (uint32_t e = 0u; e < PER; ++e) waves[wave][lane * PER + e] = acc[e];
    __syncthreads();
    for (uint32_t e = t; e < D; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < AMD_ROCM_BASE__ZZPRIVATE_ROWS; ++w) sum += waves[w][e];
        if (HALVES) o_h[e] = nn_base__half__from_float(sum, overflowed);
        else res_h[2ull + e] = sum;
    }
    __syncthreads();
}
template <uint32_t D, bool HALVES>
static __device__ inline void amd_rocm_base__zzprivate_attention_mix(float* residual, uint16_t* out, const float* scores, const uint16_t* values,
                                                                         uint64_t query_heads, uint64_t key_value_heads, uint64_t length,
                                                                         unsigned int* overflowed) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D, slices = D / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    for (uint64_t b = nn__silicon__block(); b < query_heads * slices; b += nn__silicon__blocks()) {
        const uint64_t h = b / slices, at = (b - h * slices) * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        amd_rocm_base__zzprivate_attention_mix_slice<HALVES>(HALVES ? 0 : residual + h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 2ull + at,
                                                             HALVES ? out + h * D + at : 0, scores + h * length,
                                                             values + (h / group) * D + at, row, length, overflowed);
    }
}
/* ⭐ THE CAUSAL MIX, A ROW AT A TIME AS THE ONE-QUERY MIX — `nn__matrix__attention_causal_mix`, row `r` position `first + r` over the
 *   cache's first `first + r + 1` positions, its weights `p + (r·q_heads + h)·(first + rows)`: a block a (row, query head),
 *   each the same head's mix as `nn__vector__attention_mix` above, so a prompt's rows and its positions a token at a time add in one
 *   order — nn's causal mix sums a lane's element over every position in turn, which parted from this family's one-query
 *   mix in 5,119 of the 27B's chunk's 1,572,864 halves (`MEASURED` node03 2026-10-12, measurements/2026-10-12_nn66_node03.md
 *   ④, NN-72); as this, 0 halves apart and the 27B's causal mix 2.1x faster (`MEASURED` node03 2026-10-23,
 *   measurements/2026-10-23_nn72_causal_mix_node03.md). Heads of 128, 256 or 512. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_causal_mix(uint16_t* out, const float* scores, const uint16_t* values,
                                                                                uint64_t query_heads, uint64_t key_value_heads, uint64_t first,
                                                                                uint64_t rows, unsigned int* overflowed) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D, span = first + rows;
    for (uint64_t i = nn__silicon__block(); i < rows * query_heads; i += nn__silicon__blocks()) {
        const uint64_t r = i / query_heads, h = i - r * query_heads;
        amd_rocm_base__zzprivate_attention_mix_head<D, true>(0, out + i * D, scores + i * span, values + (h / group) * D, row, first + r + 1ull, overflowed);
    }
}
/* ⭐ A KV HEAD'S QUERY HEADS' SCORES AND NOTHING AFTER — `nn__vector__attention_score`, the softmax left to the caller. nn's
 *   body gives a lane a query head and eight positions and walks the whole head alone: at 64 heads on one kv head of 512
 *   over 640 positions that is 20 blocks and 578 us a call (`MEASURED` with rocprof, DeepSeek's chunk on node03,
 *   measurements/2026-10-21_deepseek_attention_kernels_node03.md). Here, as `nn__vector__attention_weights` above, a block a query
 *   head and sixteen lanes a position, each holding `D / 16` of the query, four positions a lane group in flight; the
 *   score `dot · 1/√D` into `p`. The products are nn's; the sixteen parts are summed by shuffles. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_raw_run(float* ph, const uint16_t* qh, const uint16_t* kg, uint64_t row,
                                                                             uint64_t from, uint64_t length) {
    const uint32_t PER = D / 16u;                                         /* a lane's halves of a head: 8, 16 or 32 */
    const uint32_t t = (uint32_t)nn__silicon__lane(), sub = t % 16u, slot = t / 16u;
    const float scale = 1.0f / nn__silicon__sqrtf((float)D);
    const uint16_t* kh = kg + sub * PER;
    uint32_t qv[PER / 2u];
    const uint32_t* qw = (const uint32_t*)(qh + sub * PER);
#pragma unroll
    for (uint32_t i = 0u; i < PER / 2u; ++i) qv[i] = qw[i];
    for (uint64_t base = from + slot; base < length; base += 64u) {        /* four positions a lane group in flight */
        uint32_t kv[4][PER / 2u];
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint64_t pos = base + 16u * u < length ? base + 16u * u : base;
            const uint32_t* kw = (const uint32_t*)(kh + pos * row);
#pragma unroll
            for (uint32_t i = 0u; i < PER / 2u; ++i) kv[u][i] = kw[i];
        }
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            float dot = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < PER / 2u; ++i) dot = nn__silicon__dot2(qv[i], kv[u][i], dot);
            for (uint32_t off = 8u; off > 0u; off >>= 1) dot += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(dot, (int)off);
            const uint64_t pos = base + 16u * u;
            if (pos < length && sub == 0u) ph[pos] = dot * scale;
        }
    }
}
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_raw_head(float* ph, const uint16_t* qh, const uint16_t* kg, uint64_t row,
                                                                              uint64_t length) {
    amd_rocm_base__zzprivate_attention_raw_run<D>(ph, qh, kg, row, 0u, length);
}
/* ⭐ A DECODED POSITION'S SCORES, A BLOCK A RUN OF A HEAD'S POSITIONS — each score its own dot product, nothing summed across
 *   positions, so a head's positions are runs of `run` (a multiple of 64: four blocks a compute unit, never under 512
 *   positions — `MEASURED` the best of runs from 128 to 4,096 at 1,024, 4,096 and 20,000 positions), a block each, and every score is the whole head's kernel's to the bit: a block a head gave
 *   Inkling 2 Mini's 24 heads 24 of the MI50's 60 CUs, 2.76 ms of a 20,000-position token's 28.2 (`MEASURED` node03
 *   2026-12-02, NN-245). */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_raw(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                                         uint64_t key_value_heads, uint64_t length, uint64_t run) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D, runs = (length + run - 1u) / run;
    for (uint64_t b = nn__silicon__block(); b < query_heads * runs; b += nn__silicon__blocks()) {
        const uint64_t h = b / runs, from = (b - h * runs) * run, to = from + run < length ? from + run : length;
        amd_rocm_base__zzprivate_attention_raw_run<D>(scores + h * length, query + h * D, keys + (h / group) * D, row, from, to);
    }
}
/* ⭐ THE GROUPED SCORES AND THE MIX AS HALVES FOR `rows` QUERIES, EACH OVER KEYS AND VALUES OF ITS OWN (NN-115 ③) — nn's
 *   `scores_grouped_rows` and `mix_rows`: a block a (row, query head), each the one-row kernel's head above, so a
 *   prompt's rows and a position at a time are the same bits; one launch a block of rows, where a launch a row gave the
 *   card a block a head — 64 at GLM's, about one a compute unit. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_raw_rows(float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row,
                                                                              const uint16_t* keys, uint64_t k_row, const uint32_t* lens,
                                                                              uint64_t query_heads, uint64_t key_value_heads, uint64_t rows) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D;
    for (uint64_t b = nn__silicon__block(); b < rows * query_heads; b += nn__silicon__blocks()) {
        const uint64_t u = b / query_heads, h = b - u * query_heads, length = (uint64_t)lens[u];
        amd_rocm_base__zzprivate_attention_raw_head<D>(scores + u * p_row + h * length, query + u * q_row + h * D, keys + u * k_row + (h / group) * D,
                                                          row, length);
    }
}
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_mix_rows(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row,
                                                                              const uint16_t* values, uint64_t v_row, const uint32_t* lens,
                                                                              uint64_t query_heads, uint64_t key_value_heads, uint64_t rows,
                                                                              unsigned int* overflowed) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D;
    for (uint64_t b = nn__silicon__block(); b < rows * query_heads; b += nn__silicon__blocks()) {
        const uint64_t u = b / query_heads, h = b - u * query_heads, length = (uint64_t)lens[u];
        amd_rocm_base__zzprivate_attention_mix_head<D, true>(0, out + u * o_row + h * D, scores + u * p_row + h * length,
                                                                values + u * v_row + (h / group) * D, row, length, overflowed);
    }
}
/* The entry points, written out — a head of 128 and of 256 for each, and of 512 for the grouped scores, the mix as
 * halves and the causal mix — so every kernel name has a definition a reader (and the C-subset gate) can find. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_128(float* scores, const uint16_t* query, const uint16_t* keys,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t run) {
    amd_rocm_base__zzprivate_attention_raw<128u>(scores, query, keys, query_heads, key_value_heads, length, run);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_256(float* scores, const uint16_t* query, const uint16_t* keys,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t run) {
    amd_rocm_base__zzprivate_attention_raw<256u>(scores, query, keys, query_heads, key_value_heads, length, run);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_512(float* scores, const uint16_t* query, const uint16_t* keys,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t run) {
    amd_rocm_base__zzprivate_attention_raw<512u>(scores, query, keys, query_heads, key_value_heads, length, run);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_rows_128(float* scores, uint64_t p_row,
    const uint16_t* query, uint64_t q_row, const uint16_t* keys, uint64_t k_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows) {
    amd_rocm_base__zzprivate_attention_raw_rows<128u>(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, rows);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_rows_256(float* scores, uint64_t p_row,
    const uint16_t* query, uint64_t q_row, const uint16_t* keys, uint64_t k_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows) {
    amd_rocm_base__zzprivate_attention_raw_rows<256u>(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, rows);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_rows_512(float* scores, uint64_t p_row,
    const uint16_t* query, uint64_t q_row, const uint16_t* keys, uint64_t k_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows) {
    amd_rocm_base__zzprivate_attention_raw_rows<512u>(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, rows);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_rows_128(uint16_t* out, uint64_t o_row,
    const float* scores, uint64_t p_row, const uint16_t* values, uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_mix_rows<128u>(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_rows_256(uint16_t* out, uint64_t o_row,
    const float* scores, uint64_t p_row, const uint16_t* values, uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_mix_rows<256u>(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_rows_512(uint16_t* out, uint64_t o_row,
    const float* scores, uint64_t p_row, const uint16_t* values, uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_mix_rows<512u>(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_causal_mix_128(uint16_t* out, const float* scores, const uint16_t* values,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t first, uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_causal_mix<128u>(out, scores, values, query_heads, key_value_heads, first, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_causal_mix_256(uint16_t* out, const float* scores, const uint16_t* values,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t first, uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_causal_mix<256u>(out, scores, values, query_heads, key_value_heads, first, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_causal_mix_512(uint16_t* out, const float* scores, const uint16_t* values,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t first, uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_causal_mix<512u>(out, scores, values, query_heads, key_value_heads, first, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_halves_512(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads,
    uint64_t key_value_heads, uint64_t length, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_mix<512u, true>(0, out, scores, values, query_heads, key_value_heads, length, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_128(float* scores, float* residual, const uint16_t* query, const uint16_t* keys,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights<128u, false>(scores, residual, query, keys, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_scores_128(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
    uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights<128u, true>(scores, 0, query, keys, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_128(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
    uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_mix<128u, false>(residual, 0, scores, values, query_heads, key_value_heads, length, 0);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_halves_128(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads,
    uint64_t key_value_heads, uint64_t length, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_mix<128u, true>(0, out, scores, values, query_heads, key_value_heads, length, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_256(float* scores, float* residual, const uint16_t* query, const uint16_t* keys,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights<256u, false>(scores, residual, query, keys, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_scores_256(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
    uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights<256u, true>(scores, 0, query, keys, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_256(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
    uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_mix<256u, false>(residual, 0, scores, values, query_heads, key_value_heads, length, 0);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_halves_256(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads,
    uint64_t key_value_heads, uint64_t length, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_mix<256u, true>(0, out, scores, values, query_heads, key_value_heads, length, overflowed);
}
/* Heads of 128 or 256, a whole group of query heads a key head, `q` and `k` / `v` on 4 bytes; anything else is nn's. */
static inline bool amd_rocm_base__zzprivate_attention_fit(const void* first, const void* second, uint64_t query_heads, uint64_t key_value_heads,
                                                             uint64_t head_dimension) {
    return (head_dimension == 128u || head_dimension == 256u) && key_value_heads != 0u && query_heads % key_value_heads == 0u && query_heads != 0u
        && ((uint64_t)(uintptr_t)first) % 4u == 0u && ((uint64_t)(uintptr_t)second) % 4u == 0u;
}
/* ...and the grouped scores and the mix as halves, which take heads of 512 as well — a latent attention's 64 query heads
 * on one kv head of 512 (GLM's, DeepSeek's). */
static inline bool amd_rocm_base__zzprivate_attention_fit_wide(const void* first, const void* second, uint64_t query_heads, uint64_t key_value_heads,
                                                                  uint64_t head_dimension) {
    return (head_dimension == 128u || head_dimension == 256u || head_dimension == 512u) && key_value_heads != 0u && query_heads % key_value_heads == 0u && query_heads != 0u
        && ((uint64_t)(uintptr_t)first) % 4u == 0u && ((uint64_t)(uintptr_t)second) % 4u == 0u;
}
static void nn_amd_rocm_base__vector__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                         uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (!amd_rocm_base__zzprivate_attention_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_base__vector__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_weights_128
                                          : (const void*)amd_rocm_base__zzprivate_attention_weights_256;
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &residual, &query, &keys, &query_heads, &key_value_heads, &length };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof length };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_weights", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 7u);
}
static void nn_amd_rocm_base__vector__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                              uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (!amd_rocm_base__zzprivate_attention_fit(values, values, query_heads, key_value_heads, head_dimension)) {
        nn_base__vector__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_mix_128
                                          : (const void*)amd_rocm_base__zzprivate_attention_mix_256;
    const uint64_t slices = query_heads * (head_dimension / AMD_ROCM_BASE__ZZPRIVATE_WAVE);                 /* a block a slice of a head */
    const uint32_t blocks = slices < NN__KERNELS__BLOCKS_MAX ? (uint32_t)slices : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &residual, &scores, &values, &query_heads, &key_value_heads, &length };
    const size_t sizes[] = { sizeof residual, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads, sizeof length };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_mix", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 6u);
}

/* ⭐ A LATENT'S MIX OVER ROWS IN TILES (NN-115 ③) — `nn__matrix__attention_mix` for a kv head of 512 read by 32 or more query
 *   heads (GLM's latent, DeepSeek's): a row's answer the GEMM it is, the heads' weights against its value rows. Each
 *   element is the one-row mix's above to the bit — four chains, a wave's positions `w`, `w + 4` … in order, added as that
 *   kernel adds its four waves' — and the values are read once for every head, where a block a head read them 64 times.
 *   A block 64 heads by 64 elements, the positions 32 at a time staged in shared memory, a lane 4 heads by 4 elements 16
 *   apart. (A query alone keeps the one-row kernel: one row's 8 tiles leave the card idle.) */
#define AMD_ROCM_BASE__ZZPRIVATE_MX_KT 32u
static __device__ inline void amd_rocm_base__zzprivate_mix_tile(uint16_t* o, const float* p, const uint16_t* v, uint64_t q_heads,
                                                                   uint64_t kv_heads, uint64_t length, uint64_t g, uint64_t mi, uint64_t ei,
                                                                   float (*ps)[AMD_ROCM_BASE__ZZPRIVATE_MX_KT + 1u], float (*vs)[65],
                                                                   unsigned int* over) {
    const uint32_t D = 512u, KT = AMD_ROCM_BASE__ZZPRIVATE_MX_KT, W = 64u, J = 4u, R = AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t t = (uint32_t)nn__silicon__lane(), n = (uint32_t)nn__silicon__lanes();
    const uint32_t tr = (t / 16u) * 4u, tp = t % 16u;
    const uint64_t group = q_heads / kv_heads, row = kv_heads * D, m0 = mi * 64u, e0 = ei * W;
    float acc[4][4][AMD_ROCM_BASE__ZZPRIVATE_ROWS];      /* a chain a wave of the one-row kernel: positions ≡ w mod 4 */
#pragma unroll
    for (uint32_t a = 0u; a < 4u; ++a)
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j)
#pragma unroll
            for (uint32_t w = 0u; w < R; ++w) acc[a][j][w] = 0.0f;
    for (uint64_t pos0 = 0u; pos0 < length; pos0 += KT) {
        for (uint32_t i = t; i < 64u * KT; i += n) {               /* the heads' weights: 64 heads by KT positions */
            const uint32_t r = i / KT, c = i % KT;
            const uint64_t m = m0 + r, pos = pos0 + c;
            ps[r][c] = (m < group && pos < length) ? p[(g * group + m) * length + pos] : 0.0f;
        }
        for (uint32_t i = t; i < KT * W; i += n) {                 /* the values: KT positions by 64 elements */
            const uint32_t r = i / W, c = i % W;
            const uint64_t pos = pos0 + r;
            vs[r][c] = pos < length ? nn__silicon__half_to_float(v[pos * row + g * D + e0 + c]) : 0.0f;
        }
        __syncthreads();
        const uint64_t span = length - pos0 < KT ? length - pos0 : KT;
        for (uint32_t c0 = 0u; c0 < (uint32_t)span; c0 += R) {   /* KT a multiple of 4: position pos0 + c is chain c % 4's */
#pragma unroll
            for (uint32_t w = 0u; w < R; ++w) {
                const uint32_t c = c0 + w;
                if (c >= (uint32_t)span) break;
                float pv[4], vv[4];
#pragma unroll
                for (uint32_t a = 0u; a < 4u; ++a) pv[a] = ps[tr + a][c];
#pragma unroll
                for (uint32_t j = 0u; j < J; ++j) vv[j] = vs[c][tp + 16u * j];
#pragma unroll
                for (uint32_t a = 0u; a < 4u; ++a)
#pragma unroll
                    for (uint32_t j = 0u; j < J; ++j) acc[a][j][w] += pv[a] * vv[j];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t a = 0u; a < 4u; ++a) {
        const uint64_t m = m0 + tr + a;
        if (m >= group) continue;
#pragma unroll
        for (uint32_t j = 0u; j < J; ++j) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < R; ++w) sum += acc[a][j][w];
            o[(g * group + m) * D + e0 + tp + 16u * j] = nn_base__half__from_float(sum, over);
        }
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_mix_tile_rows(
        uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* vector, uint64_t v_row, const uint32_t* lens,
        uint64_t query_heads, uint64_t key_value_heads, uint64_t rows, unsigned int* overflowed) {
    __shared__ float ps[64][AMD_ROCM_BASE__ZZPRIVATE_MX_KT + 1u];
    __shared__ float vs[AMD_ROCM_BASE__ZZPRIVATE_MX_KT][65];
    const uint64_t mt = (query_heads / key_value_heads + 63u) / 64u, per = key_value_heads * mt * 8u;
    for (uint64_t b = nn__silicon__block(); b < rows * per; b += nn__silicon__blocks()) {
        const uint64_t u = b / per, rest = b - u * per, g = rest / (mt * 8u), tile = rest % (mt * 8u);
        amd_rocm_base__zzprivate_mix_tile(out + u * o_row, scores + u * p_row, vector + u * v_row, query_heads, key_value_heads, (uint64_t)lens[u], g,
                                             tile / 8u, tile % 8u, ps, vs, overflowed);
    }
}
/* Whether the mix's tile takes the call: a kv head of 512 read by at least 32 query heads, the values on 4 bytes. */
static inline bool amd_rocm_base__zzprivate_mix_tile_fit(const uint16_t* vector, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension) {
    return head_dimension == 512u && key_value_heads != 0u && query_heads % key_value_heads == 0u && query_heads / key_value_heads >= 32u && ((uint64_t)(uintptr_t)vector) % 4u == 0u;
}

static void nn_amd_rocm_base__vector__attention_scores(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                        uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (!amd_rocm_base__zzprivate_attention_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_base__vector__attention_scores(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_scores_128
                                          : (const void*)amd_rocm_base__zzprivate_attention_scores_256;
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &length };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof length };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_scores", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 6u);
}
static void nn_amd_rocm_base__vector__attention_mix(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                     uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_attention_fit_wide(values, values, query_heads, key_value_heads, head_dimension)) {
        nn_base__vector__attention_mix(out, scores, values, query_heads, key_value_heads, head_dimension, length, overflowed);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_mix_halves_128
                       : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_attention_mix_halves_256
                                          : (const void*)amd_rocm_base__zzprivate_attention_mix_halves_512;
    const uint64_t slices = query_heads * (head_dimension / AMD_ROCM_BASE__ZZPRIVATE_WAVE);                 /* a block a slice of a head */
    const uint32_t blocks = slices < NN__KERNELS__BLOCKS_MAX ? (uint32_t)slices : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &scores, &values, &query_heads, &key_value_heads, &length, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads, sizeof length, sizeof overflowed };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_mix", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 7u);
}
static void nn_amd_rocm_base__matrix__attention_causal_mix(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                            uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows,
                                                            unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_attention_fit_wide(values, values, query_heads, key_value_heads, head_dimension)) {
        nn_base__matrix__attention_causal_mix(out, scores, values, query_heads, key_value_heads, head_dimension, first, rows, overflowed);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_causal_mix_128
                       : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_attention_causal_mix_256
                                          : (const void*)amd_rocm_base__zzprivate_attention_causal_mix_512;
    const uint64_t n = rows * query_heads;                                               /* a block a row's head */
    const uint32_t blocks = n < NN__KERNELS__BLOCKS_MAX ? (uint32_t)n : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &scores, &values, &query_heads, &key_value_heads, &first, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads, sizeof first, sizeof rows, sizeof overflowed };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_causal_mix", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 8u);
}
/* ⭐ A PROMPT'S GROUPED CAUSAL SCORES IN TILES (NN-114) — nn's grouped causal scores give a lane 4 query rows by 8 keys
 *   straight from memory; here a kv head's work is the GEMM it is: its rows each query row's heads of the group, its
 *   columns the key positions, summed over the head's width — 64 rows by 64 positions a block, the width 64 columns at a
 *   time staged in shared memory as the expert GEMM's tiles are (▶ expert.cuh), a lane 4 rows by 4 positions 16 apart. A
 *   tile no row of which reaches its first position is not run; inside one, a position past its row's is not written. Each
 *   dot is nn's: one chain of `dot2` over the width's pairs in order, then the scale — so the scores are nn's generic
 *   kernel's to the bit (the bench's case). (The 27B's 2,000-position prompt: 0.43 s of its 10.2 s in nn's.) */
#define AMD_ROCM_BASE__ZZPRIVATE_CS_KT 64u
/* One 64 × 64 tile of the scores — kv head `g`, query rows `mi`, positions `ni` — staged through `qs` and `ks`. */
static __device__ inline void amd_rocm_base__zzprivate_scores_tile(float* p, const uint16_t* q, const uint16_t* k, uint64_t q_heads,
                                                                      uint64_t kv_heads, uint64_t head_dim, uint64_t first, uint64_t rows,
                                                                      uint64_t g, uint64_t mi, uint64_t ni,
                                                                      uint32_t (*qs)[AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u],
                                                                      uint32_t (*ks)[AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u]) {
    const uint32_t t = (uint32_t)nn__silicon__lane(), n = (uint32_t)nn__silicon__lanes();
    const uint32_t tr = (t / 16u) * 4u, tp = t % 16u;
    const uint64_t group = q_heads / kv_heads, span_all = first + rows, krow = kv_heads * head_dim;
    const uint64_t M = rows * group;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dim);
    {
        const uint64_t m0 = mi * 64u, n0 = ni * 64u;
        float sum[4][4];
        for (uint32_t a = 0u; a < 4u; ++a)
            for (uint32_t c = 0u; c < 4u; ++c) sum[a][c] = 0.0f;
        for (uint64_t k0 = 0u; k0 < head_dim; k0 += AMD_ROCM_BASE__ZZPRIVATE_CS_KT) {
            /* a slice: 64 query rows and 64 keys, eight halves an item, two items a lane */
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t i = t + n * h, r = i / 8u, c = (i % 8u) * 4u;
                uint4 qv = make_uint4(0u, 0u, 0u, 0u), kv = make_uint4(0u, 0u, 0u, 0u);
                const uint64_t m = m0 + r, pos = n0 + r;
                if (m < M)
                    qv = *(const uint4*)(const void*)(q + ((m / group) * q_heads + g * group + m % group) * head_dim + k0 + 2u * c);
                if (pos < span_all)
                    kv = *(const uint4*)(const void*)(k + pos * krow + g * head_dim + k0 + 2u * c);
                qs[r][c] = qv.x; qs[r][c + 1u] = qv.y; qs[r][c + 2u] = qv.z; qs[r][c + 3u] = qv.w;
                ks[r][c] = kv.x; ks[r][c + 1u] = kv.y; ks[r][c + 2u] = kv.z; ks[r][c + 3u] = kv.w;
            }
            __syncthreads();
            for (uint32_t c = 0u; c < AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u; ++c) {
                uint32_t qv[4], kv[4];
                for (uint32_t a = 0u; a < 4u; ++a) qv[a] = qs[tr + a][c];
                for (uint32_t j = 0u; j < 4u; ++j) kv[j] = ks[tp + 16u * j][c];
                for (uint32_t a = 0u; a < 4u; ++a)
                    for (uint32_t j = 0u; j < 4u; ++j) sum[a][j] = nn__silicon__dot2(qv[a], kv[j], sum[a][j]);
            }
            __syncthreads();
        }
        for (uint32_t a = 0u; a < 4u; ++a) {
            const uint64_t m = m0 + tr + a;
            if (m >= M) continue;
            const uint64_t r = m / group, h = g * group + m % group;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint64_t pos = n0 + tp + 16u * j;
                if (pos <= first + r) p[(r * q_heads + h) * span_all + pos] = sum[a][j] * scale;
            }
        }
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_causal_scores_tile(
        float* scores, const uint16_t* q, const uint16_t* key, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t first,
        uint64_t rows) {
    __shared__ uint32_t qs[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    __shared__ uint32_t ks[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    const uint64_t group = query_heads / key_value_heads, M = rows * group, mt = (M + 63u) / 64u, nt = (first + rows + 63u) / 64u;
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * mt * nt; b += nn__silicon__blocks()) {
        const uint64_t g = b / (mt * nt), mi = (b / nt) % mt, ni = b % nt;
        const uint64_t last = (mi * 64u + 63u < M ? mi * 64u + 63u : M - 1u) / group;     /* the tile's last query row */
        if (ni * 64u > first + last) continue;                                           /* past every row's reach */
        amd_rocm_base__zzprivate_scores_tile(scores, q, key, query_heads, key_value_heads, head_dimension, first, rows, g, mi, ni, qs, ks);
    }
}
/* ⭐ THE GROUPED SCORES OF `rows` QUERIES, EACH OVER `lens[u]` KEYS OF ITS OWN, IN THE SAME TILES (NN-115 ③): row `u` a
 *   query of the tile above at `first = lens[u] − 1` — every query head of a kv head against every key, a block a 64 × 64
 *   tile — so each score is nn's generic kernel's, and a row's keys are read once for all 64 heads of GLM's latent. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_scores_tile_rows(
        float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row, const uint16_t* key, uint64_t k_row, const uint32_t* lens,
        uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t most, uint64_t rows) {
    __shared__ uint32_t qs[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    __shared__ uint32_t ks[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    const uint64_t mt = (query_heads / key_value_heads + 63u) / 64u, nt = (most + 63u) / 64u, per = key_value_heads * mt * nt;
    for (uint64_t b = nn__silicon__block(); b < rows * per; b += nn__silicon__blocks()) {
        const uint64_t u = b / per, rest = b - u * per, length = (uint64_t)lens[u];
        const uint64_t g = rest / (mt * nt), mi = (rest / nt) % mt, ni = rest % nt;
        if (length == 0u || ni * 64u >= length) continue;
        amd_rocm_base__zzprivate_scores_tile(scores + u * p_row, query + u * q_row, key + u * k_row, query_heads, key_value_heads, head_dimension, length - 1u, 1u,
                                               g, mi, ni, qs, ks);
    }
}
/* Through the tile where every query and key row starts on sixteen bytes and the width is whole slices of 64; else nn's. */
static void nn_amd_rocm_base__matrix__attention_causal_scores_grouped(float* scores, const uint16_t* query, const uint16_t* keys,
                                                                       uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                       uint64_t first, uint64_t rows) {
    if (rows == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension % AMD_ROCM_BASE__ZZPRIVATE_CS_KT != 0u
        || ((uint64_t)(uintptr_t)query) % 16u != 0u || ((uint64_t)(uintptr_t)keys) % 16u != 0u) {
        nn_base__matrix__attention_causal_scores_grouped(scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    const uint64_t tiles = key_value_heads * ((rows * (query_heads / key_value_heads) + 63u) / 64u) * ((first + rows + 63u) / 64u);
    const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &first, &rows };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof first, sizeof rows };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_causal_scores_tile, "amd_rocm_base__zzprivate_causal_scores_tile",
                        blocks, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 8u);
}
/* Whether the tile takes a query's grouped scores: a latent's heads of 512, at least 32 query heads a kv head, every query
 * and key row on sixteen bytes — GLM's and DeepSeek's latent attention, whose 64 heads then read each key once. A query
 * alone takes it from 256 keys: `MEASURED` (test/src_gemv_27b_bench.cpp, BENCH_ATTENTION_ONLY, one MI50) at 2,048 keys 57
 * us against the kernel above's 197, at 640 53 against 72, at 37 52 against 22. */
#define AMD_ROCM_BASE__ZZPRIVATE_SCORES_TILE_FROM 256u
static inline bool amd_rocm_base__zzprivate_scores_tile_fit(const uint16_t* query, const uint16_t* key, uint64_t query_heads, uint64_t key_value_heads,
                                                               uint64_t head_dimension) {
    return head_dimension == 512u && key_value_heads != 0u && query_heads % key_value_heads == 0u && query_heads / key_value_heads >= 32u
        && ((uint64_t)(uintptr_t)query) % 16u == 0u && ((uint64_t)(uintptr_t)key) % 16u == 0u;
}
/* ⭐ THE GROUPED SCORES AT A SMALL HEAD — `nn__vector__attention_score` at heads of 8 to 64 halves: Inkling 2's position bias,
 *   24 query heads of 16 (its rank) on one kv head, over the cache's positions. nn's body gives a lane a query head and
 *   eight positions, so at a group of 24 a wave is a third idle and each lane walks its eight key rows one after another:
 *   `MEASURED` (rocprof on the model, node03's MI50) 21 µs a call at some 46 positions. Here a wave is a block, and 64
 *   positions of one kv head: a lane reads its key row once (`G` reads of 16 bytes) and scores it against each query head
 *   of the group, whose row is the same for the whole wave and is read through the scalar unit, as kernels.cuh's
 *   `scalar_half` reads (the query was written by an earlier launch). Each dot is nn's — `dot2` over the head's pairs in
 *   their order, from zero, then times 1/√D — so the scores are nn's body's to the bit on the same card. `MEASURED` (the
 *   door bench, node03): at 24 heads of 16 over 46 positions 7.2 µs back to back for nn's body's 19.8, over 1,024 7.0 for
 *   20.6; its outputs the bytes of nn's body on the card at every shape it asks; the model's answers the same digits
 *   (measurements/2026-11-24_nn207_inkling2_rates_node03.md ⑪). `G` groups of eight a head: 1, 2, 4 or 8. */
template <uint32_t G>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_scores_small(float* scores, const uint16_t* query, const uint16_t* key,
                                                                                                    uint64_t query_heads, uint64_t key_value_heads,
                                                                                                    uint64_t length) {
    const uint64_t D = 8u * G, group = query_heads / key_value_heads, row = key_value_heads * D;
    const uint64_t waves = (length + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;   /* a kv head's */
    const float scale = 1.0f / nn__silicon__sqrtf((float)D);
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * waves; b += nn__silicon__blocks()) {
        const uint64_t g = b / waves, pos = (b - g * waves) * AMD_ROCM_BASE__ZZPRIVATE_WAVE + nn__silicon__lane();
        const bool in = pos < length;
        const uint4* kr = (const uint4*)(const void*)(key + (in ? pos : 0u) * row + g * D);
        uint4 kv[G];
#pragma unroll
        for (uint32_t j = 0u; j < G; ++j) kv[j] = kr[j];
        for (uint64_t hg = 0u; hg < group; ++hg) {
            const uint64_t h = g * group + hg;
            const __attribute__((address_space(4))) uint32_t* qr = (const __attribute__((address_space(4))) uint32_t*)(const void*)(query + h * D);
            float dot = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < G; ++j) {
                dot = nn__silicon__dot2(qr[4u * j], kv[j].x, dot);
                dot = nn__silicon__dot2(qr[4u * j + 1u], kv[j].y, dot);
                dot = nn__silicon__dot2(qr[4u * j + 2u], kv[j].z, dot);
                dot = nn__silicon__dot2(qr[4u * j + 3u], kv[j].w, dot);
            }
            if (in) scores[h * length + pos] = dot * scale;
        }
    }
}
static void nn_amd_rocm_base__vector__attention_score(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                                uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (length >= AMD_ROCM_BASE__ZZPRIVATE_SCORES_TILE_FROM && amd_rocm_base__zzprivate_scores_tile_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_amd_rocm_base__matrix__attention_causal_scores_grouped(scores, query, keys, query_heads, key_value_heads, head_dimension, length - 1u, 1u);
        return;
    }
    if ((head_dimension == 8u || head_dimension == 16u || head_dimension == 32u || head_dimension == 64u) && key_value_heads != 0u && query_heads != 0u
     && query_heads % key_value_heads == 0u && length != 0u && ((uint64_t)(uintptr_t)query) % 16u == 0u && ((uint64_t)(uintptr_t)keys) % 16u == 0u) {
        const void* kernel = head_dimension == 8u  ? (const void*)amd_rocm_base__zzprivate_scores_small<1u>
                           : head_dimension == 16u ? (const void*)amd_rocm_base__zzprivate_scores_small<2u>
                           : head_dimension == 32u ? (const void*)amd_rocm_base__zzprivate_scores_small<4u>
                           :                   (const void*)amd_rocm_base__zzprivate_scores_small<8u>;
        const uint64_t want = key_value_heads * ((length + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &length };
        const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof length };
        nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_scores_small", blocks, AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 6u);
        return;
    }
    if (!amd_rocm_base__zzprivate_attention_fit_wide(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_base__vector__attention_score(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_raw_128
                       : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_attention_raw_256
                                          : (const void*)amd_rocm_base__zzprivate_attention_raw_512;
    const uint64_t blocks_want = 4u * amd_rocm_base__zzpackage_compute_units();       /* four blocks a CU, runs of 512 or more */
    uint64_t run = ((length * query_heads + blocks_want - 1u) / blocks_want + 63u) / 64u * 64u;
    if (run < 512u) run = 512u;
    const uint64_t runs = query_heads * ((length + run - 1u) / run);
    const uint32_t blocks = runs < NN__KERNELS__BLOCKS_MAX ? (uint32_t)runs : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &length, &run };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof length, sizeof run };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_raw", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 7u);
}
/* The rows forms where the one-row kernels fit, every row's queries, keys and values on 4 bytes as the first's; else nn's. */
static void nn_amd_rocm_base__matrix__attention_score(float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row,
                                                                     const uint16_t* keys, uint64_t k_row, const uint32_t* lens,
                                                                     uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t most,
                                                                     uint64_t rows) {
    if (rows != 0u && most != 0u && q_row % 8u == 0u && k_row % 8u == 0u
        && amd_rocm_base__zzprivate_scores_tile_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        const uint64_t tiles = rows * key_value_heads * ((query_heads / key_value_heads + 63u) / 64u) * ((most + 63u) / 64u);
        const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &scores, &p_row, &query, &q_row, &keys, &k_row, &lens, &query_heads, &key_value_heads, &head_dimension, &most, &rows };
        const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof q_row, sizeof keys, sizeof k_row, sizeof lens, sizeof query_heads,
                                 sizeof key_value_heads, sizeof head_dimension, sizeof most, sizeof rows };
        nn__silicon__launch((const void*)amd_rocm_base__zzprivate_scores_tile_rows, "amd_rocm_base__zzprivate_scores_tile_rows",
                            blocks, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 12u);
        return;
    }
    if (rows == 0u || q_row % 2u != 0u || k_row % 2u != 0u
        || !amd_rocm_base__zzprivate_attention_fit_wide(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_base__matrix__attention_score(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, head_dimension, most, rows);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_raw_rows_128
                       : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_attention_raw_rows_256
                                          : (const void*)amd_rocm_base__zzprivate_attention_raw_rows_512;
    const uint64_t n = rows * query_heads;
    const uint32_t blocks = n < NN__KERNELS__BLOCKS_MAX ? (uint32_t)n : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &p_row, &query, &q_row, &keys, &k_row, &lens, &query_heads, &key_value_heads, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof q_row, sizeof keys, sizeof k_row, sizeof lens, sizeof query_heads,
                             sizeof key_value_heads, sizeof rows };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_raw_rows", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 10u);
}
static void nn_amd_rocm_base__matrix__attention_mix(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                          uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
                                                          uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    if (rows != 0u && v_row % 2u == 0u && amd_rocm_base__zzprivate_mix_tile_fit(values, query_heads, key_value_heads, head_dimension)) {
        const uint64_t tiles = rows * key_value_heads * ((query_heads / key_value_heads + 63u) / 64u) * 8u;
        const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &out, &o_row, &scores, &p_row, &values, &v_row, &lens, &query_heads, &key_value_heads, &rows, &overflowed };
        const size_t sizes[] = { sizeof out, sizeof o_row, sizeof scores, sizeof p_row, sizeof values, sizeof v_row, sizeof lens, sizeof query_heads,
                                 sizeof key_value_heads, sizeof rows, sizeof overflowed };
        nn__silicon__launch((const void*)amd_rocm_base__zzprivate_mix_tile_rows, "amd_rocm_base__zzprivate_mix_tile_rows", blocks,
                            AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 11u);
        return;
    }
    if (rows == 0u || v_row % 2u != 0u || !amd_rocm_base__zzprivate_attention_fit_wide(values, values, query_heads, key_value_heads, head_dimension)) {
        nn_base__matrix__attention_mix(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, head_dimension, rows, overflowed);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_mix_rows_128
                       : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_attention_mix_rows_256
                                          : (const void*)amd_rocm_base__zzprivate_attention_mix_rows_512;
    const uint64_t n = rows * query_heads;                                               /* a block a row's head */
    const uint32_t blocks = n < NN__KERNELS__BLOCKS_MAX ? (uint32_t)n : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &o_row, &scores, &p_row, &values, &v_row, &lens, &query_heads, &key_value_heads, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o_row, sizeof scores, sizeof p_row, sizeof values, sizeof v_row, sizeof lens, sizeof query_heads,
                             sizeof key_value_heads, sizeof rows, sizeof overflowed };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_mix_rows", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 11u);
}

/* ⭐ TWO RESIDUALS INTO ONE, A WAVE A HEAD — what the tiered cache does once a tier is in: nn's `nn__vector__attention_merge` gives a
 *   lane a whole head and walks its `d + 2` floats alone, one lane of a block busy for each of 24 heads. Here a wave takes
 *   a head and each lane every 64th element of it. Every lane reads the head's two `m` and `l` before any writes, and the
 *   first lane writes the merged pair after its elements, so `into` may be `a` or `b` as nn allows; a head is one wave's
 *   alone. Each value is nn's own expression, so the output is nn's generic kernel's to the bit (`MEASURED`
 *   on gfx906; gfx90a unverified). `MEASURED` (rocprof over the bench): 24 heads of 256, 68 -> 4.3 us. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_merge(float* into, const float* first, const float* second,
                                                                                            uint64_t query_heads, uint64_t head_dimension) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t w = NN__ATTENTION__RESIDUAL_FLOATS(head_dimension);
    for (uint64_t h = nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; h < query_heads;
         h += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
        const float ma = first[h * w], la = first[h * w + 1ull], mb = second[h * w], lb = second[h * w + 1ull];
        const float m = ma > mb ? ma : mb;
        const float fa = nn__silicon__expf(ma - m), fb = nn__silicon__expf(mb - m);
        for (uint64_t e = lane; e < head_dimension; e += AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            into[h * w + 2ull + e] = first[h * w + 2ull + e] * fa + second[h * w + 2ull + e] * fb;
        if (lane == 0u) {
            into[h * w] = m;
            into[h * w + 1ull] = la * fa + lb * fb;
        }
    }
}
static void nn_amd_rocm_base__vector__attention_merge(float* into, const float* first, const float* second, uint64_t query_heads, uint64_t head_dimension) {
    if (query_heads == 0u || head_dimension == 0u) {
        nn_base__vector__attention_merge(into, first, second, query_heads, head_dimension);
        return;
    }
    const uint64_t want = (query_heads + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &into, &first, &second, &query_heads, &head_dimension };
    const size_t sizes[] = { sizeof into, sizeof first, sizeof second, sizeof query_heads, sizeof head_dimension };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_merge, "amd_rocm_base__zzprivate_merge", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 5u);
}

/* ⭐ THE TWO RESIDUAL PASSES OVER TURBOQUANT ROWS — the tiered cache's warm keys and values (8 bits) and its cold ones
 *   (4 bits). nn's `nn__vector__attention_weights_tq` gives a lane a position and decodes its whole key row alone, an element at a
 *   time through the level table; `nn__vector__attention_residual_mix_tq` gives a lane an element of the head and walks every
 *   position in turn. `MEASURED` (node03, the 35B at 6,033 positions, 1,681 of them warm, test/src_runtime_bench.py):
 *   decode 26 tokens/s with the tiered cache, 68 with every position whole, and 68 again with the hot ring widened past
 *   the prompt — the warm tier's passes on nn's bodies were 23 ms of a 38 ms token. Here the shapes of the fp16 passes
 *   above, the codes' levels read from the width's table copied into shared memory once a block:
 *   · the weights: sixteen lanes a position, each holding `D / 16` of the query as floats and reading its `D / 16`
 *     codes of a key row as whole words, so a wave reads four key rows whole a step; the row's scale multiplies the
 *     sixteen lanes' sum once.
 *   · the mix: the block's four waves take every fourth position, each lane `D / 64` elements of the head, so a wave
 *     reads a value row whole; a position's weight is multiplied by its row's scale once, and the four waves' sums are
 *     added in shared memory once.
 *   nn multiplies each level by the scale before the query or the weight; here the scale is taken out of the sum, so the
 *   products are added in another order and rounded once less — within the bench's tolerance of nn's host body. Heads
 *   of 128 or 256, codes of 4 or 8 bits. */
template <uint32_t D, uint32_t BITS>
static __device__ inline void amd_rocm_base__zzprivate_attention_weights_tq(float* scores, float* residual, const uint16_t* query,
                                                                                const uint8_t* codes, const uint16_t* scales,
                                                                                uint64_t query_heads, uint64_t key_value_heads,
                                                                                uint64_t length) {
    constexpr uint32_t PER = D / 16u;                                     /* a lane's elements of a head: 8 or 16 */
    constexpr uint32_t WORDS = PER * BITS / 32u;                          /* its codes of a row, as words: 1 to 4 */
    constexpr uint32_t CODES = 32u / BITS, LEVELS = 1u << BITS, ROW = D * BITS / 8u;
    __shared__ float levels[LEVELS];
    const uint32_t t = (uint32_t)nn__silicon__lane(), sub = t % 16u, slot = t / 16u;
    const uint16_t* table = nn_base__turboquant__levels(BITS);
    for (uint32_t i = t; i < LEVELS; i += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        levels[i] = nn__silicon__half_to_float(table[i]);
    __syncthreads();                                                      /* the table, before any lane reads it */
    const uint64_t group = query_heads / key_value_heads;
    const float inv = 1.0f / nn__silicon__sqrtf((float)D);
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        const uint64_t g = h / group;
        float qf[PER];
#pragma unroll
        for (uint32_t i = 0u; i < PER; ++i) qf[i] = nn__silicon__half_to_float(query[h * D + sub * PER + i]);
        float* ph = scores + h * length;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t base = slot; base < length; base += 64u) {           /* four positions a lane group in flight */
            uint32_t kw[4][WORDS];
            float sc[4];
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint64_t pos = base + 16u * u < length ? base + 16u * u : base;
                const uint64_t row = pos * key_value_heads + g;
                const uint32_t* kr = (const uint32_t*)(codes + row * ROW + sub * (PER * BITS / 8u));
#pragma unroll
                for (uint32_t i = 0u; i < WORDS; ++i) kw[u][i] = kr[i];
                sc[u] = nn__silicon__half_to_float(scales[row]);
            }
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < WORDS; ++i)
#pragma unroll
                    for (uint32_t c = 0u; c < CODES; ++c)
                        dot += qf[i * CODES + c] * levels[(kw[u][i] >> (BITS * c)) & (LEVELS - 1u)];
                dot += amd_rocm_base__zzpackage_xor(dot, 8u);
                dot += amd_rocm_base__zzpackage_xor(dot, 4u);
                dot += amd_rocm_base__zzpackage_xor(dot, 2u);
                dot += amd_rocm_base__zzpackage_xor(dot, 1u);
                const uint64_t pos = base + 16u * u;
                if (pos < length) {
                    const float score = dot * sc[u] * inv;
                    if (sub == 0u) ph[pos] = score;
                    top = score > top ? score : top;
                }
            }
        }
        top = nn__silicon__lanes_max(top);
        float part = 0.0f;                     /* each score exponentiated by the lane that wrote it */
        if (sub == 0u)
            for (uint64_t pos = slot; pos < length; pos += 16u) {
                const float e = nn__silicon__expf(ph[pos] - top);
                ph[pos] = e;
                part += e;
            }
        const float sum = nn__silicon__lanes_sum(part);
        if (t == 0u) {
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D)] = top;
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 1ull] = sum;
        }
    }
}
template <uint32_t D, uint32_t BITS>
static __device__ inline void amd_rocm_base__zzprivate_attention_mix_tq(float* residual, const float* scores, const uint8_t* codes,
                                                                            const uint16_t* scales, uint64_t query_heads,
                                                                            uint64_t key_value_heads, uint64_t length) {
    constexpr uint32_t PER = D / 64u;                                     /* a lane's elements of a head: 2 or 4 */
    constexpr uint32_t BYTES = PER * BITS / 8u;                           /* its codes of a row: 1, 2 or 4 bytes */
    constexpr uint32_t LEVELS = 1u << BITS, ROW = D * BITS / 8u;
    __shared__ float levels[LEVELS];
    __shared__ float waves[AMD_ROCM_BASE__ZZPRIVATE_ROWS][D];
    const uint32_t t = (uint32_t)nn__silicon__lane();
    const uint32_t lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE, wave = t / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint16_t* table = nn_base__turboquant__levels(BITS);
    for (uint32_t i = t; i < LEVELS; i += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        levels[i] = nn__silicon__half_to_float(table[i]);
    __syncthreads();                                                      /* the table, before any lane reads it */
    const uint64_t group = query_heads / key_value_heads;
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        const float* ph = scores + h * length;
        const uint64_t g = h / group;
        float acc[PER];
#pragma unroll
        for (uint32_t e = 0u; e < PER; ++e) acc[e] = 0.0f;
        for (uint64_t base = wave; base < length; base += 8u * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {   /* eight positions in flight */
            uint32_t cw[8];
            float wv[8];
#pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u) {
                const uint64_t at = base + AMD_ROCM_BASE__ZZPRIVATE_ROWS * u;
                const bool real = at < length;
                const uint64_t pos = real ? at : base;
                const uint64_t row = pos * key_value_heads + g;
                const uint8_t* vr = codes + row * ROW + lane * BYTES;
                cw[u] = BYTES == 4u ? *(const uint32_t*)vr : BYTES == 2u ? (uint32_t)*(const uint16_t*)vr : (uint32_t)*vr;
                wv[u] = real ? ph[pos] * nn__silicon__half_to_float(scales[row]) : 0.0f;
            }
#pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u)
#pragma unroll
                for (uint32_t e = 0u; e < PER; ++e)
                    acc[e] += wv[u] * levels[(cw[u] >> (BITS * e)) & (LEVELS - 1u)];
        }
#pragma unroll
        for (uint32_t e = 0u; e < PER; ++e) waves[wave][lane * PER + e] = acc[e];
        __syncthreads();
        for (uint32_t e = t; e < D; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < AMD_ROCM_BASE__ZZPRIVATE_ROWS; ++w) sum += waves[w][e];
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 2ull + e] = sum;
        }
        __syncthreads();
    }
}
/* ⭐ THE SAME TWO PASSES OVER A LONG TIER, ITS POSITIONS IN SLICES (NN-118) — a block a query head walks every position
 *   of it, so a tier of 28,000 positions on the 27B's 24 heads keeps 24 of the MI50's 60 units busy: `MEASURED` (node03,
 *   rocprof over the 27B's answer after 32,098 positions) 1.42 ms for the weights and 2.84 ms for the mix of a layer's
 *   7 MB a head, ~10 GB/s. Here a head's positions are cut into `slices` of `length / slices` (the last takes the rest),
 *   a block a head and a slice — the heads of a slice next to each other, so a key head's group reads its rows while
 *   they are in the cache — as many as the card holds at once:
 *   · the weights in three launches: a slice's scores, as the one-block pass computes each, and their largest, kept in
 *     the residual's sums (a head's two numbers a slice there before the mix writes them); then each score exponentiated
 *     against the head's largest — the same bits the one-block pass leaves — and the slice's total kept beside; then the
 *     head's largest and its total, the slices' in their order.
 *   · the mix in two: a slice's sums of its weighted values, as the one-block pass adds a head's, left in the first
 *     `D` weights of the slice once the block has read them all (a slice is `D` positions or more); then each element's
 *     slices added in their order. The weights are the door's after the mix (▶ nn's `nn__vector__attention_residual_mix_tq`).
 *   A tier shorter than two slices of `D` takes the one-block passes. The sums are added in another order than theirs —
 *   within the bench's tolerance of nn's host body — and in the same order every run. */
template <uint32_t D, uint32_t BITS>
static __device__ inline void amd_rocm_base__zzprivate_attention_weights_tq_slice(float* scores, float* residual, const uint16_t* query,
                                                                                      const uint8_t* codes, const uint16_t* scales,
                                                                                      uint64_t query_heads, uint64_t key_value_heads,
                                                                                      uint64_t length, uint64_t slices) {
    constexpr uint32_t PER = D / 16u;
    constexpr uint32_t WORDS = PER * BITS / 32u;
    constexpr uint32_t CODES = 32u / BITS, LEVELS = 1u << BITS, ROW = D * BITS / 8u;
    __shared__ float levels[LEVELS];
    const uint32_t t = (uint32_t)nn__silicon__lane(), sub = t % 16u, slot = t / 16u;
    const uint16_t* table = nn_base__turboquant__levels(BITS);
    for (uint32_t i = t; i < LEVELS; i += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        levels[i] = nn__silicon__half_to_float(table[i]);
    __syncthreads();                                                      /* the table, before any lane reads it */
    const uint64_t group = query_heads / key_value_heads, per = length / slices;
    const float inv = 1.0f / nn__silicon__sqrtf((float)D);
    for (uint64_t b = nn__silicon__block(); b < query_heads * slices; b += nn__silicon__blocks()) {
        const uint64_t h = b % query_heads, s = b / query_heads, g = h / group;
        const uint64_t lo = s * per, hi = s + 1u == slices ? length : lo + per;
        float qf[PER];
#pragma unroll
        for (uint32_t i = 0u; i < PER; ++i) qf[i] = nn__silicon__half_to_float(query[h * D + sub * PER + i]);
        float* ph = scores + h * length;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t base = lo + slot; base < hi; base += 64u) {
            uint32_t kw[4][WORDS];
            float sc[4];
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint64_t pos = base + 16u * u < hi ? base + 16u * u : base;
                const uint64_t row = pos * key_value_heads + g;
                const uint32_t* kr = (const uint32_t*)(codes + row * ROW + sub * (PER * BITS / 8u));
#pragma unroll
                for (uint32_t i = 0u; i < WORDS; ++i) kw[u][i] = kr[i];
                sc[u] = nn__silicon__half_to_float(scales[row]);
            }
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < WORDS; ++i)
#pragma unroll
                    for (uint32_t c = 0u; c < CODES; ++c)
                        dot += qf[i * CODES + c] * levels[(kw[u][i] >> (BITS * c)) & (LEVELS - 1u)];
                dot += amd_rocm_base__zzpackage_xor(dot, 8u);
                dot += amd_rocm_base__zzpackage_xor(dot, 4u);
                dot += amd_rocm_base__zzpackage_xor(dot, 2u);
                dot += amd_rocm_base__zzpackage_xor(dot, 1u);
                const uint64_t pos = base + 16u * u;
                if (pos < hi) {
                    const float score = dot * sc[u] * inv;
                    if (sub == 0u) ph[pos] = score;
                    top = score > top ? score : top;
                }
            }
        }
        top = nn__silicon__lanes_max(top);
        if (t == 0u) residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 2ull + s] = top;
    }
}
/* The second launch: a slice's scores against its head's largest, and the slice's total beside its largest. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_exp_tq_slice(float* scores, float* residual, uint64_t query_heads,
                                                                                  uint64_t length, uint64_t slices) {
    const uint32_t t = (uint32_t)nn__silicon__lane();
    const uint64_t per = length / slices;
    for (uint64_t b = nn__silicon__block(); b < query_heads * slices; b += nn__silicon__blocks()) {
        const uint64_t h = b % query_heads, s = b / query_heads;
        const uint64_t lo = s * per, hi = s + 1u == slices ? length : lo + per;
        const float* kept = residual + h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 2ull;
        float top = kept[0];
        for (uint64_t i = 1u; i < slices; ++i) top = kept[i] > top ? kept[i] : top;
        float* ph = scores + h * length;
        float part = 0.0f;
        for (uint64_t pos = lo + t; pos < hi; pos += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
            const float e = nn__silicon__expf(ph[pos] - top);
            ph[pos] = e;
            part += e;
        }
        const float sum = nn__silicon__lanes_sum(part);
        if (t == 0u) residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 2ull + slices + s] = sum;
    }
}
/* The third: each head's largest and its total, the slices' added in their order — a lane a head. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_total_tq_slice(float* residual, uint64_t query_heads, uint64_t slices) {
    const uint64_t h = (uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE
                     + nn__silicon__lane();
    if (h >= query_heads) return;
    float* r = residual + h * NN__ATTENTION__RESIDUAL_FLOATS(D);
    float top = r[2], sum = 0.0f;
    for (uint64_t s = 1u; s < slices; ++s) top = r[2ull + s] > top ? r[2ull + s] : top;
    for (uint64_t s = 0u; s < slices; ++s) sum += r[2ull + slices + s];
    r[0] = top;
    r[1] = sum;
}
template <uint32_t D, uint32_t BITS>
static __device__ inline void amd_rocm_base__zzprivate_attention_mix_tq_slice(float* scores, const uint8_t* codes,
                                                                                  const uint16_t* scales, uint64_t query_heads,
                                                                                  uint64_t key_value_heads, uint64_t length,
                                                                                  uint64_t slices) {
    constexpr uint32_t PER = D / 64u;
    constexpr uint32_t BYTES = PER * BITS / 8u;
    constexpr uint32_t LEVELS = 1u << BITS, ROW = D * BITS / 8u;
    __shared__ float levels[LEVELS];
    __shared__ float waves[AMD_ROCM_BASE__ZZPRIVATE_ROWS][D];
    const uint32_t t = (uint32_t)nn__silicon__lane();
    const uint32_t lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE, wave = t / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint16_t* table = nn_base__turboquant__levels(BITS);
    for (uint32_t i = t; i < LEVELS; i += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        levels[i] = nn__silicon__half_to_float(table[i]);
    __syncthreads();                                                      /* the table, before any lane reads it */
    const uint64_t group = query_heads / key_value_heads, per = length / slices;
    for (uint64_t b = nn__silicon__block(); b < query_heads * slices; b += nn__silicon__blocks()) {
        const uint64_t h = b % query_heads, s = b / query_heads, g = h / group;
        const uint64_t lo = s * per, hi = s + 1u == slices ? length : lo + per;
        float* ph = scores + h * length;
        float acc[PER];
#pragma unroll
        for (uint32_t e = 0u; e < PER; ++e) acc[e] = 0.0f;
        for (uint64_t base = lo + wave; base < hi; base += 8u * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
            uint32_t cw[8];
            float wv[8];
#pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u) {
                const uint64_t at = base + AMD_ROCM_BASE__ZZPRIVATE_ROWS * u;
                const bool real = at < hi;
                const uint64_t pos = real ? at : base;
                const uint64_t row = pos * key_value_heads + g;
                const uint8_t* vr = codes + row * ROW + lane * BYTES;
                cw[u] = BYTES == 4u ? *(const uint32_t*)vr : BYTES == 2u ? (uint32_t)*(const uint16_t*)vr : (uint32_t)*vr;
                wv[u] = real ? ph[pos] * nn__silicon__half_to_float(scales[row]) : 0.0f;
            }
#pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u)
#pragma unroll
                for (uint32_t e = 0u; e < PER; ++e)
                    acc[e] += wv[u] * levels[(cw[u] >> (BITS * e)) & (LEVELS - 1u)];
        }
#pragma unroll
        for (uint32_t e = 0u; e < PER; ++e) waves[wave][lane * PER + e] = acc[e];
        __syncthreads();                                                  /* every weight of the slice read, its sums in */
        for (uint32_t e = t; e < D; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < AMD_ROCM_BASE__ZZPRIVATE_ROWS; ++w) sum += waves[w][e];
            ph[lo + e] = sum;
        }
        __syncthreads();
    }
}
/* The mix's second launch: an element a lane, its slices' sums added in their order into the head's residual. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_add_tq_slice(float* residual, const float* scores, uint64_t query_heads,
                                                                                  uint64_t length, uint64_t slices) {
    const uint32_t t = (uint32_t)nn__silicon__lane();
    const uint64_t per = length / slices;
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        const float* ph = scores + h * length;
        for (uint32_t e = t; e < D; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
            float sum = 0.0f;
            for (uint64_t s = 0u; s < slices; ++s) sum += ph[s * per + e];
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 2ull + e] = sum;
        }
    }
}

/* The eight entry points, written out — heads of 128 and of 256, codes of 4 and of 8 bits, for each pass. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_128_4(float* scores, float* residual, const uint16_t* query,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights_tq<128u, 4u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_128_8(float* scores, float* residual, const uint16_t* query,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights_tq<128u, 8u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_256_4(float* scores, float* residual, const uint16_t* query,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights_tq<256u, 4u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_256_8(float* scores, float* residual, const uint16_t* query,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights_tq<256u, 8u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_tq_128_4(float* residual, const float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_mix_tq<128u, 4u>(residual, scores, codes, scales, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_tq_128_8(float* residual, const float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_mix_tq<128u, 8u>(residual, scores, codes, scales, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_tq_256_4(float* residual, const float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_mix_tq<256u, 4u>(residual, scores, codes, scales, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_tq_256_8(float* residual, const float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_mix_tq<256u, 8u>(residual, scores, codes, scales, query_heads, key_value_heads, length);
}
/* The sliced passes' entry points, written out: the scores and the mix for each width and bits, then the exponentials,
 * the totals and the mix's sums for each width. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_slice_128_4(float* scores, float* residual,
    const uint16_t* query, const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length,
    uint64_t slices) {
    amd_rocm_base__zzprivate_attention_weights_tq_slice<128u, 4u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_slice_128_8(float* scores, float* residual,
    const uint16_t* query, const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length,
    uint64_t slices) {
    amd_rocm_base__zzprivate_attention_weights_tq_slice<128u, 8u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_slice_256_4(float* scores, float* residual,
    const uint16_t* query, const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length,
    uint64_t slices) {
    amd_rocm_base__zzprivate_attention_weights_tq_slice<256u, 4u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_slice_256_8(float* scores, float* residual,
    const uint16_t* query, const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length,
    uint64_t slices) {
    amd_rocm_base__zzprivate_attention_weights_tq_slice<256u, 8u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_tq_slice_128_4(float* scores,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t slices) {
    amd_rocm_base__zzprivate_attention_mix_tq_slice<128u, 4u>(scores, codes, scales, query_heads, key_value_heads, length, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_tq_slice_128_8(float* scores,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t slices) {
    amd_rocm_base__zzprivate_attention_mix_tq_slice<128u, 8u>(scores, codes, scales, query_heads, key_value_heads, length, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_tq_slice_256_4(float* scores,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t slices) {
    amd_rocm_base__zzprivate_attention_mix_tq_slice<256u, 4u>(scores, codes, scales, query_heads, key_value_heads, length, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_tq_slice_256_8(float* scores,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t slices) {
    amd_rocm_base__zzprivate_attention_mix_tq_slice<256u, 8u>(scores, codes, scales, query_heads, key_value_heads, length, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_exp_tq_slice_128(float* scores, float* residual,
    uint64_t query_heads, uint64_t length, uint64_t slices) {
    amd_rocm_base__zzprivate_attention_exp_tq_slice<128u>(scores, residual, query_heads, length, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_total_tq_slice_128(float* residual, uint64_t query_heads,
    uint64_t slices) {
    amd_rocm_base__zzprivate_attention_total_tq_slice<128u>(residual, query_heads, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_add_tq_slice_128(float* residual, const float* scores,
    uint64_t query_heads, uint64_t length, uint64_t slices) {
    amd_rocm_base__zzprivate_attention_add_tq_slice<128u>(residual, scores, query_heads, length, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_exp_tq_slice_256(float* scores, float* residual,
    uint64_t query_heads, uint64_t length, uint64_t slices) {
    amd_rocm_base__zzprivate_attention_exp_tq_slice<256u>(scores, residual, query_heads, length, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_total_tq_slice_256(float* residual, uint64_t query_heads,
    uint64_t slices) {
    amd_rocm_base__zzprivate_attention_total_tq_slice<256u>(residual, query_heads, slices);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_add_tq_slice_256(float* residual, const float* scores,
    uint64_t query_heads, uint64_t length, uint64_t slices) {
    amd_rocm_base__zzprivate_attention_add_tq_slice<256u>(residual, scores, query_heads, length, slices);
}
/* A tier's slices a head: as many blocks as the card holds of the sliced scores at once, at most a slice `D` positions
 * long — the mix leaves a slice's `D` sums in it — and at most `D / 2` of them, whose two numbers each the weights keep in
 * the residual's sums; fewer than two, and the one-block passes run. */
static inline uint64_t amd_rocm_base__zzprivate_tq_slices(const void* kernel, uint64_t query_heads, uint64_t head_dimension,
                                                             uint64_t length) {
    const uint64_t held = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS
                                                                       * AMD_ROCM_BASE__ZZPRIVATE_WAVE, 0u);
    uint64_t slices = (held + query_heads - 1u) / query_heads;
    if (slices > length / head_dimension) slices = length / head_dimension;
    if (slices > head_dimension / 2u) slices = head_dimension / 2u;
    return slices < 2u ? 1u : slices;
}

/* Heads of 128 or 256, codes of 4 or 8 bits, a whole group of query heads a key head, the codes on 4 bytes; anything
 * else is nn's. */
static inline bool amd_rocm_base__zzprivate_attention_tq_fit(const uint8_t* codes, uint64_t query_heads, uint64_t key_value_heads,
                                                                uint64_t head_dimension, uint64_t d) {
    return (head_dimension == 128u || head_dimension == 256u) && (d == 4u || d == 8u) && key_value_heads != 0u && query_heads != 0u
        && query_heads % key_value_heads == 0u && ((uint64_t)(uintptr_t)codes) % 4u == 0u;
}
static void nn_amd_rocm_base__vector__attention_weights_tq(float* scores, float* residual, const uint16_t* query, const uint8_t* codes,
                                                            const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                            uint64_t head_dimension, uint64_t length, uint64_t d) {
    if (!amd_rocm_base__zzprivate_attention_tq_fit(codes, query_heads, key_value_heads, head_dimension, d)) {
        nn_base__vector__attention_weights_tq(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d);
        return;
    }
    const void* kernel = head_dimension == 128u
        ? (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_128_4
                   : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_128_8)
        : (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_256_4
                   : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_256_8);
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const void* sliced = head_dimension == 128u
        ? (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_128_4
                   : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_128_8)
        : (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_256_4
                   : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_256_8);
    uint64_t slices = amd_rocm_base__zzprivate_tq_slices(sliced, query_heads, head_dimension, length);
    if (slices > 1u) {
        const uint64_t want = query_heads * slices;
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &scores, &residual, &query, &codes, &scales, &query_heads, &key_value_heads, &length, &slices };
        const size_t sizes[] = { sizeof scores, sizeof residual, sizeof query, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads,
                                 sizeof length, sizeof slices };
        nn__silicon__launch(sliced, "amd_rocm_base__zzprivate_attention_weights_tq_slice", blocks, lanes, args, sizes, 9u);
        void* eargs[] = { &scores, &residual, &query_heads, &length, &slices };
        const size_t esizes[] = { sizeof scores, sizeof residual, sizeof query_heads, sizeof length, sizeof slices };
        nn__silicon__launch(head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_exp_tq_slice_128
                                             : (const void*)amd_rocm_base__zzprivate_attention_exp_tq_slice_256,
                            "amd_rocm_base__zzprivate_attention_exp_tq_slice", blocks, lanes, eargs, esizes, 5u);
        void* targs[] = { &residual, &query_heads, &slices };
        const size_t tsizes[] = { sizeof residual, sizeof query_heads, sizeof slices };
        nn__silicon__launch(head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_total_tq_slice_128
                                             : (const void*)amd_rocm_base__zzprivate_attention_total_tq_slice_256,
                            "amd_rocm_base__zzprivate_attention_total_tq_slice", (uint32_t)((query_heads + lanes - 1u) / lanes),
                            lanes, targs, tsizes, 3u);
        return;
    }
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &residual, &query, &codes, &scales, &query_heads, &key_value_heads, &length };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof query, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads,
                             sizeof length };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_weights_tq", blocks, lanes, args, sizes, 8u);
}
static void nn_amd_rocm_base__vector__attention_residual_mix_tq(float* residual, const float* scores, const uint8_t* codes,
                                                                 const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                                 uint64_t head_dimension, uint64_t length, uint64_t d) {
    if (!amd_rocm_base__zzprivate_attention_tq_fit(codes, query_heads, key_value_heads, head_dimension, d)) {
        nn_base__vector__attention_residual_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d);
        return;
    }
    const void* kernel = head_dimension == 128u
        ? (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_mix_tq_128_4
                   : (const void*)amd_rocm_base__zzprivate_attention_mix_tq_128_8)
        : (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_mix_tq_256_4
                   : (const void*)amd_rocm_base__zzprivate_attention_mix_tq_256_8);
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    /* the weights' slices — the same count from the same shapes, so the slices the weights kept their numbers by */
    const void* weighed = head_dimension == 128u
        ? (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_128_4
                   : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_128_8)
        : (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_256_4
                   : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_256_8);
    uint64_t slices = amd_rocm_base__zzprivate_tq_slices(weighed, query_heads, head_dimension, length);
    if (slices > 1u) {
        float* scratch = (float*)scores;                   /* the weights, the door's after it reads them (▶ nn's contract) */
        const void* sliced = head_dimension == 128u
            ? (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_mix_tq_slice_128_4
                       : (const void*)amd_rocm_base__zzprivate_attention_mix_tq_slice_128_8)
            : (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_mix_tq_slice_256_4
                       : (const void*)amd_rocm_base__zzprivate_attention_mix_tq_slice_256_8);
        const uint64_t want = query_heads * slices;
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &scratch, &codes, &scales, &query_heads, &key_value_heads, &length, &slices };
        const size_t sizes[] = { sizeof scratch, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof length,
                                 sizeof slices };
        nn__silicon__launch(sliced, "amd_rocm_base__zzprivate_attention_mix_tq_slice", blocks, lanes, args, sizes, 7u);
        const uint32_t heads = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
        void* aargs[] = { &residual, &scores, &query_heads, &length, &slices };
        const size_t asizes[] = { sizeof residual, sizeof scores, sizeof query_heads, sizeof length, sizeof slices };
        nn__silicon__launch(head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_add_tq_slice_128
                                             : (const void*)amd_rocm_base__zzprivate_attention_add_tq_slice_256,
                            "amd_rocm_base__zzprivate_attention_add_tq_slice", heads, lanes, aargs, asizes, 5u);
        return;
    }
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &residual, &scores, &codes, &scales, &query_heads, &key_value_heads, &length };
    const size_t sizes[] = { sizeof residual, sizeof scores, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof length };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_mix_tq", blocks, lanes, args, sizes, 7u);
}

/* ⭐ ATTENTION OVER A SET — a picture's patches, every row to every row. nn's `nn__matrix__attention_set` gives a block a (row, head)
 *   and its lanes the keys, each lane carrying the head's sums in an array it indexes at run time — on gfx906 an array
 *   in scratch memory — and every block reads every key and value row of its head. `MEASURED` (node03, v0.7.0-rc3, the
 *   27B's tower on an MI50, test/src_runtime_vision_time.py): 1,024 / 4,096 / 16,384 patches in 5.6 / 72 / 1,084 s.
 *   Here a block takes 128 rows of one head, two lanes a row, each lane half the head: its half of the query as half
 *   pairs and of the sums as floats, in registers (the head's width a template argument, so every index is a constant;
 *   a whole head a lane held 144 registers at a width of 72, one wave a SIMD). The block's keys and values come
 *   through shared memory 64 rows at a time: the four waves stage a tile, wait for it, read it, and wait again before
 *   the next (STAGING). A lane scores 16 keys at a time — its half's two-half dots, the pair's two halves added across
 *   the two lanes — folds their largest into its running one and rescales its sums once, and mixes the values two keys
 *   at a time: their weights rounded to halves and paired, the tile's values laid out as pairs of the two keys' same
 *   element, so each element's sum is one more two-half dot. A tile of 64 keys runs without a key's bound in sight.
 *   nn sums its products in another order and keeps its weights as floats — within the bench's tolerance of nn's host
 *   body, as the CUDA family's set attention, which rounds its weights to halves too. Heads of whole products of 8
 *   columns, 128 at most; anything else is nn's. `MEASURED` (the same test, with the 16-bit tiles of expert.cuh and the
 *   ladder of hadamard.cuh): 1,024 / 4,096 / 16,384 patches in 0.27 / 1.15 / 8.3 s, this kernel about 5.7 s of the
 *   last. */
#define AMD_ROCM_BASE__ZZPRIVATE_SET_TILE  64u      /* keys a stage */
#define AMD_ROCM_BASE__ZZPRIVATE_SET_SUB   8u       /* keys a lane scores at once */
#define AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS  128u     /* rows a block, two lanes each */
/* 2 to the `x`: the card's one instruction (`v_exp_f32`). The scores are scaled by log2(e) as well, so the softmax's
 * exponentials are base 2 and every one is of a number at most 0 — where the instruction is exact to a unit or two. */
static __device__ inline float amd_rocm_base__zzprivate_exp2(float values) { return __builtin_amdgcn_exp2f(values); }
/* A staged tile's keys `0 .. n` for one lane's half of the head: `KW` words of the key a key (its half's pairs, padded
 * to whole loads), `HD` elements of the values a pair of keys. `N` the tile's keys when it is whole, else 0 and `n`. */
template <uint32_t D, uint32_t N>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_set_tile(float* acc, float& m, float& l, const uint32_t* query,
                                                                           const uint32_t* keys, const uint32_t* values,
                                                                           uint32_t length, float scale) {
    constexpr uint32_t HP = D / 4u, KW = (HP + 3u) & ~3u, HD = D / 2u, SUB = AMD_ROCM_BASE__ZZPRIVATE_SET_SUB;
    const uint32_t count = N != 0u ? N : length;
#pragma unroll 1
    for (uint32_t s0 = 0u; s0 < count; s0 += SUB) {                     /* a sub-tile's registers at a time */
        float sc[SUB];
        float top = m;
#pragma unroll
        for (uint32_t u = 0u; u < SUB; ++u) {
            float dot = 0.0f;
            const uint32_t* kr = keys + (s0 + u) * 2u * KW;
#pragma unroll
            for (uint32_t w = 0u; w < HP; ++w) dot = nn__silicon__dot2(query[w], kr[w], dot);
            dot += amd_rocm_base__zzpackage_xor(dot, 1u);           /* the other half's, from the pair's other lane */
            sc[u] = N != 0u || s0 + u < count ? dot * scale : -NN__KERNELS__INFINITY;
            top = sc[u] > top ? sc[u] : top;
        }
        const float f = amd_rocm_base__zzprivate_exp2(m - top);      /* the sums so far, at the new largest */
        l *= f;
#pragma unroll
        for (uint32_t d = 0u; d < HD; ++d) acc[d] *= f;
        m = top;
#pragma unroll
        for (uint32_t u = 0u; u < SUB; u += 2u) {
            const float p0 = N != 0u || s0 + u < count ? amd_rocm_base__zzprivate_exp2(sc[u] - m) : 0.0f;
            const float p1 = N != 0u || s0 + u + 1u < count ? amd_rocm_base__zzprivate_exp2(sc[u + 1u] - m) : 0.0f;
            const _Float16 h0 = (_Float16)p0, h1 = (_Float16)p1;
            l += (float)h0 + (float)h1;                                 /* the weights the values are mixed with */
            const uint32_t pw = (uint32_t)__builtin_bit_cast(uint16_t, h0) | ((uint32_t)__builtin_bit_cast(uint16_t, h1) << 16);
            const uint32_t* vr = values + ((s0 + u) / 2u) * D;
#pragma unroll
            for (uint32_t d = 0u; d < HD; ++d) acc[d] = nn__silicon__dot2(pw, vr[d], acc[d]);
        }
    }
}
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_set(uint16_t* o, const uint16_t* qkv, uint64_t rows,
                                                                        uint64_t heads, unsigned int* overflowed) {
    constexpr uint32_t HP = D / 4u, KW = (HP + 3u) & ~3u, HD = D / 2u;  /* a lane's half: pairs, padded words, elements */
    constexpr uint32_t TILE = AMD_ROCM_BASE__ZZPRIVATE_SET_TILE, ROWS = AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS;
    constexpr uint32_t LANES = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    __shared__ uint32_t keys[TILE * 2u * KW];                             /* key j's half h, pair w at (2j + h)·KW + w */
    __shared__ uint32_t values[(TILE / 2u) * D];                          /* keys 2i and 2i+1's element d at i·D + d */
    const uint64_t H = heads * D, stride = 3ull * H, groups = (rows + ROWS - 1u) / ROWS;
    const uint32_t t = (uint32_t)nn__silicon__lane(), h = t & 1u;
    const float scale = 1.4426950408889634f / nn__silicon__sqrtf((float)D);   /* log2(e) / sqrt(D): base-2 scores */
    for (uint64_t item = nn__silicon__block(); item < heads * groups; item += nn__silicon__blocks()) {
        const uint64_t e = item / groups, r = (item - e * groups) * ROWS + t / 2u;
        const bool mine = r < rows;
        uint32_t q[HP];
        const uint32_t* qr = (const uint32_t*)(qkv + (mine ? r : 0ull) * stride + e * D + h * HD);
#pragma unroll
        for (uint32_t w = 0u; w < HP; ++w) q[w] = mine ? qr[w] : 0u;
        float acc[HD];
#pragma unroll
        for (uint32_t d = 0u; d < HD; ++d) acc[d] = 0.0f;
        float m = -NN__KERNELS__INFINITY, l = 0.0f;
        for (uint64_t base = 0ull; base < rows; base += TILE) {
            const uint32_t n = rows - base < TILE ? (uint32_t)(rows - base) : TILE;
            for (uint32_t i = t; i < TILE * 2u * KW; i += LANES) {        /* the tile's keys, each half on whole loads */
                const uint32_t j = i / (2u * KW), rest = i - j * 2u * KW, hh = rest / KW, w = rest - hh * KW;
                keys[i] = j < n && w < HP ? ((const uint32_t*)(qkv + (base + j) * stride + H + e * D + hh * HD))[w] : 0u;
            }
            for (uint32_t i = t; i < (TILE / 2u) * (D / 2u); i += LANES) { /* its values, two keys' same element a word */
                const uint32_t jp = i / (D / 2u), w = i - jp * (D / 2u), j = 2u * jp;
                const uint32_t a = j < n ? ((const uint32_t*)(qkv + (base + j) * stride + 2ull * H + e * D))[w] : 0u;
                const uint32_t b = j + 1u < n ? ((const uint32_t*)(qkv + (base + j + 1u) * stride + 2ull * H + e * D))[w] : 0u;
                values[jp * D + 2u * w] = (a & 0xFFFFu) | (b << 16);
                values[jp * D + 2u * w + 1u] = (a >> 16) | (b & 0xFFFF0000u);
            }
            __syncthreads();                                              /* the tile, before any lane reads it */
            if (n == TILE)
                amd_rocm_base__zzprivate_set_tile<D, TILE>(acc, m, l, q, keys + h * KW, values + h * HD, n, scale);
            else
                amd_rocm_base__zzprivate_set_tile<D, 0u>(acc, m, l, q, keys + h * KW, values + h * HD, n, scale);
            __syncthreads();                                              /* every lane done with the tile */
        }
        if (mine) {
            uint16_t* out = o + r * H + e * D + h * HD;
#pragma unroll
            for (uint32_t d = 0u; d < HD; ++d) out[d] = amd_rocm_base__zzpackage_to_half(acc[d] / l, overflowed);
        }
    }
}
/* The block's bound, and two waves a SIMD: the registers the compiler may take, 128 — the most two waves leave each
 * (left to itself it took 177, one wave a SIMD). `MEASURED` (node03, the 27B's tower at 16,384 patches, 16 keys a step
 * then): two waves 12.4 s, three 16.4 s — 84 registers, a lane's sums partly in scratch. */
#define AMD_ROCM_BASE__ZZPRIVATE_SET_BOUNDS __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2)))
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_SET_BOUNDS void amd_rocm_base__zzprivate_attention_set_head(uint16_t* out, const uint16_t* qkv,
                                                                                                             uint64_t rows, uint64_t heads,
                                                                                                             unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_set<D>(out, qkv, rows, heads, overflowed);
}
/* What it takes: a head of whole products of 8 columns, 128 at most, `qkv` on four bytes (its pairs' loads). */
static void nn_amd_rocm_base__matrix__attention_set(uint16_t* out, const uint16_t* qkv, uint64_t rows, uint64_t heads,
                                                     uint64_t head_dimension, unsigned int* overflowed) {
    static const void* const kernels[16] = {           /* a head's width in 8s, less one */
        (const void*)amd_rocm_base__zzprivate_attention_set_head<8u>,   (const void*)amd_rocm_base__zzprivate_attention_set_head<16u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<24u>,  (const void*)amd_rocm_base__zzprivate_attention_set_head<32u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<40u>,  (const void*)amd_rocm_base__zzprivate_attention_set_head<48u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<56u>,  (const void*)amd_rocm_base__zzprivate_attention_set_head<64u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<72u>,  (const void*)amd_rocm_base__zzprivate_attention_set_head<80u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<88u>,  (const void*)amd_rocm_base__zzprivate_attention_set_head<96u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<104u>, (const void*)amd_rocm_base__zzprivate_attention_set_head<112u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<120u>, (const void*)amd_rocm_base__zzprivate_attention_set_head<128u> };
    if (rows == 0u || heads == 0u || head_dimension == 0u || head_dimension % 8u != 0u || head_dimension > 128u
     || ((uint64_t)(uintptr_t)qkv) % 4u != 0u || ((uint64_t)(uintptr_t)out) % 2u != 0u) {
        nn_base__matrix__attention_set(out, qkv, rows, heads, head_dimension, overflowed);
        return;
    }
    const uint64_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t items = heads * ((rows + AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS);
    const uint32_t blocks = items < NN__KERNELS__BLOCKS_MAX ? (uint32_t)items : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &qkv, &rows, &heads, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof qkv, sizeof rows, sizeof heads, sizeof overflowed };
    nn__silicon__launch(kernels[head_dimension / 8u - 1u], "amd_rocm_base__zzprivate_attention_set", blocks, (uint32_t)lanes,
                        args, sizes, 5u);
}


/* ⭐ ATTENTION WITH A KEY LIMIT A ROW — a diffusion transformer's sequence (nn's `nn__matrix__attention_limits`): the set's kernel
 *   above — a block 128 rows of one head, two lanes a row, the keys and values through shared memory 64 rows at a time
 *   (STAGING), the same tile — with q, k and v apart, each on its own stride, and row r's keys `0 .. limits[r]`. A block
 *   stages the tiles up to the largest limit among its rows — every lane reads them all, so every lane loops alike and
 *   reaches every wait — and a lane scores a tile's keys up to its own row's limit, the whole tile without a bound in
 *   sight where its row reads past it. A row's arithmetic is the same whichever rows share its block: the tiles start at
 *   the same keys, so a later step's rows alone answer what they answer among every row. A row whose limit is 0 answers
 *   zeros, as nn's. Heads of whole products of 8 columns, 128 at most; anything else is nn's. `MEASURED` (node03, a block
 *   of Qwen-Image 2.1's transformer, test/src_qwen_image_time.py, measurements/2026-10-15_qwen_image_block_time_node03.md):
 *   at 4,123 rows 0.41 s, where nn's took ≈ 11.5 s; at 2,331 rows 0.21 s against 3.76 s. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_limits(uint16_t* o, const uint16_t* query, const uint16_t* k,
                                                                           const uint16_t* v, const uint32_t* limits,
                                                                           uint64_t rows, uint64_t heads, uint64_t q_stride,
                                                                           uint64_t kv_stride, unsigned int* overflowed) {
    constexpr uint32_t HP = D / 4u, KW = (HP + 3u) & ~3u, HD = D / 2u;  /* a lane's half: pairs, padded words, elements */
    constexpr uint32_t TILE = AMD_ROCM_BASE__ZZPRIVATE_SET_TILE, ROWS = AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS;
    constexpr uint32_t LANES = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    __shared__ uint32_t keys[TILE * 2u * KW];                             /* key j's half h, pair w at (2j + h)·KW + w */
    __shared__ uint32_t values[(TILE / 2u) * D];                          /* keys 2i and 2i+1's element d at i·D + d */
    const uint64_t H = heads * D, groups = (rows + ROWS - 1u) / ROWS;
    const uint32_t t = (uint32_t)nn__silicon__lane(), h = t & 1u;
    const float scale = 1.4426950408889634f / nn__silicon__sqrtf((float)D);   /* log2(e) / sqrt(D): base-2 scores */
    for (uint64_t item = nn__silicon__block(); item < heads * groups; item += nn__silicon__blocks()) {
        const uint64_t e = item / groups, g0 = (item - e * groups) * ROWS, r = g0 + t / 2u;
        const bool mine = r < rows;
        const uint32_t limit = mine ? limits[r] : 0u;
        const uint64_t here = rows - g0 < ROWS ? rows - g0 : ROWS;
        uint32_t most = 0u;                                               /* the block's largest limit, the same in every lane */
        for (uint64_t i = 0u; i < here; ++i) most = limits[g0 + i] > most ? limits[g0 + i] : most;
        uint32_t qw[HP];
        const uint32_t* qr = (const uint32_t*)(query + (mine ? r : 0ull) * q_stride + e * D + h * HD);
#pragma unroll
        for (uint32_t w = 0u; w < HP; ++w) qw[w] = mine ? qr[w] : 0u;
        float acc[HD];
#pragma unroll
        for (uint32_t d = 0u; d < HD; ++d) acc[d] = 0.0f;
        float m = -NN__KERNELS__INFINITY, l = 0.0f;
        for (uint64_t base = 0ull; base < most; base += TILE) {
            const uint32_t n = most - base < TILE ? (uint32_t)(most - base) : TILE;
            for (uint32_t i = t; i < TILE * 2u * KW; i += LANES) {        /* the tile's keys, each half on whole loads */
                const uint32_t j = i / (2u * KW), rest = i - j * 2u * KW, hh = rest / KW, w = rest - hh * KW;
                keys[i] = j < n && w < HP ? ((const uint32_t*)(k + (base + j) * kv_stride + e * D + hh * HD))[w] : 0u;
            }
            for (uint32_t i = t; i < (TILE / 2u) * (D / 2u); i += LANES) { /* its values, two keys' same element a word */
                const uint32_t jp = i / (D / 2u), w = i - jp * (D / 2u), j = 2u * jp;
                const uint32_t a = j < n ? ((const uint32_t*)(v + (base + j) * kv_stride + e * D))[w] : 0u;
                const uint32_t b = j + 1u < n ? ((const uint32_t*)(v + (base + j + 1u) * kv_stride + e * D))[w] : 0u;
                values[jp * D + 2u * w] = (a & 0xFFFFu) | (b << 16);
                values[jp * D + 2u * w + 1u] = (a >> 16) | (b & 0xFFFF0000u);
            }
            __syncthreads();                                              /* the tile, before any lane reads it */
            const uint32_t c = limit <= base ? 0u : (limit - base < n ? (uint32_t)(limit - base) : n);
            if (c == TILE)
                amd_rocm_base__zzprivate_set_tile<D, TILE>(acc, m, l, qw, keys + h * KW, values + h * HD, c, scale);
            else if (c > 0u)
                amd_rocm_base__zzprivate_set_tile<D, 0u>(acc, m, l, qw, keys + h * KW, values + h * HD, c, scale);
            __syncthreads();                                              /* every lane done with the tile */
        }
        if (mine) {
            uint16_t* out = o + r * H + e * D + h * HD;
#pragma unroll
            for (uint32_t d = 0u; d < HD; ++d) out[d] = l > 0.0f ? amd_rocm_base__zzpackage_to_half(acc[d] / l, overflowed) : 0u;
        }
    }
}
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_SET_BOUNDS void amd_rocm_base__zzprivate_attention_limits_head(
        uint16_t* out, const uint16_t* query, const uint16_t* keys, const uint16_t* values, const uint32_t* limits, uint64_t rows,
        uint64_t heads, uint64_t q_stride, uint64_t kv_stride, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_limits<D>(out, query, keys, values, limits, rows, heads, q_stride, kv_stride, overflowed);
}
/* What it takes: a head of whole products of 8 columns, 128 at most; q, k and v on four bytes and their strides even
 * (their pairs' loads). */
static void nn_amd_rocm_base__matrix__attention_limits(uint16_t* out, const uint16_t* query, const uint16_t* keys, const uint16_t* values,
                                                        const uint32_t* limits, uint64_t rows, uint64_t heads,
                                                        uint64_t head_dimension, uint64_t q_stride, uint64_t kv_stride,
                                                        unsigned int* overflowed) {
    static const void* const kernels[16] = {           /* a head's width in 8s, less one */
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<8u>,   (const void*)amd_rocm_base__zzprivate_attention_limits_head<16u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<24u>,  (const void*)amd_rocm_base__zzprivate_attention_limits_head<32u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<40u>,  (const void*)amd_rocm_base__zzprivate_attention_limits_head<48u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<56u>,  (const void*)amd_rocm_base__zzprivate_attention_limits_head<64u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<72u>,  (const void*)amd_rocm_base__zzprivate_attention_limits_head<80u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<88u>,  (const void*)amd_rocm_base__zzprivate_attention_limits_head<96u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<104u>, (const void*)amd_rocm_base__zzprivate_attention_limits_head<112u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<120u>, (const void*)amd_rocm_base__zzprivate_attention_limits_head<128u> };
    if (rows == 0u || heads == 0u || head_dimension == 0u || head_dimension % 8u != 0u || head_dimension > 128u
     || ((uint64_t)(uintptr_t)query) % 4u != 0u || ((uint64_t)(uintptr_t)keys) % 4u != 0u || ((uint64_t)(uintptr_t)values) % 4u != 0u
     || q_stride % 2u != 0u || kv_stride % 2u != 0u || ((uint64_t)(uintptr_t)out) % 2u != 0u) {
        nn_base__matrix__attention_limits(out, query, keys, values, limits, rows, heads, head_dimension, q_stride, kv_stride, overflowed);
        return;
    }
    const uint64_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t items = heads * ((rows + AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS);
    const uint32_t blocks = items < NN__KERNELS__BLOCKS_MAX ? (uint32_t)items : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &query, &keys, &values, &limits, &rows, &heads, &q_stride, &kv_stride, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof query, sizeof keys, sizeof values, sizeof limits, sizeof rows, sizeof heads, sizeof q_stride,
                             sizeof kv_stride, sizeof overflowed };
    nn__silicon__launch(kernels[head_dimension / 8u - 1u], "amd_rocm_base__zzprivate_attention_limits", blocks, (uint32_t)lanes,
                        args, sizes, 10u);
}
/* ⭐ MLA's ABSORB, A WAVE 64 OF A HEAD'S COLUMNS OVER 8 ROWS — nn's `absorb` and `absorb_rows`: each column's sum the
 *   same products added in the same order as nn's card body (`Σᵢ W[i][c] · q[i]`, `i` rising, a lane a column), so the
 *   two agree to the bit. nn's gives a block a head and walks a column's 256 products one load at a time, 64 blocks on
 *   the card; here a wave takes 64 columns of a head for 8 rows, so every weight it loads serves 8 rows, and the rows'
 *   queries, the same for every lane, are read by the scalar unit. */
#define AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS  8u
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_absorb(
    uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope, uint64_t latent, uint64_t stride,
    float scale, uint64_t rows, unsigned int* overflowed) {
    const uint32_t R = AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS, WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t l = (uint32_t)nn__silicon__lane() % WAVE, wave = (uint32_t)nn__silicon__lane() / WAVE;
    const uint64_t waves = nn__silicon__lanes() / WAVE, groups = latent / WAVE, hg_all = heads * groups;
    const uint64_t items = hg_all * ((rows + R - 1u) / R);
    for (uint64_t x = (uint64_t)nn__silicon__block() * waves + wave; x < items; x += (uint64_t)nn__silicon__blocks() * waves) {
        const uint64_t hg = x % hg_all, t0 = (x / hg_all) * R, h = hg / groups, c = (hg % groups) * WAVE + l;
        const uint16_t* w = weights + h * stride * latent + c;
        const uint16_t* qr[AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS];
        float sum[AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS];
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            const uint64_t t = t0 + r < rows ? t0 + r : rows - 1u;   /* a block's last rows read the last row, unwritten */
            qr[r] = query + t * heads * nope + h * nope;
            sum[r] = 0.0f;
        }
        for (uint64_t i0 = 0u; i0 < nope; i0 += 8u) {
            float wf[8];
#pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u) wf[u] = nn__silicon__half_to_float(w[(i0 + u) * latent]);
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r)
#pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) sum[r] += wf[u] * amd_rocm_base__zzpackage_scalar_half(qr[r], (uint32_t)(i0 + u));
        }
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r)
            if (t0 + r < rows) out[(t0 + r) * heads * latent + h * latent + c] = amd_rocm_base__zzpackage_to_half(sum[r] * scale, overflowed);
    }
}
/* Columns in whole waves, a query in whole groups of 8 on 4 bytes for the scalar reads, and `out` apart from the
 * queries; anything else is nn's. */
static bool amd_rocm_base__zzprivate_absorb_fits(const uint16_t* out, const uint16_t* query, uint64_t heads, uint64_t nope,
                                                    uint64_t latent, uint64_t rows) {
    const uint64_t q0 = (uint64_t)(uintptr_t)query, q1 = q0 + rows * heads * nope * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * heads * latent * 2u;
    return heads != 0u && rows != 0u && nope != 0u && latent != 0u && latent % AMD_ROCM_BASE__ZZPRIVATE_WAVE == 0u
        && nope % 8u == 0u && q0 % 4u == 0u && (o1 <= q0 || q1 <= o0);
}
static void amd_rocm_base__zzprivate_absorb_launch(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                      uint64_t latent, uint64_t stride, float scale, uint64_t rows, unsigned int* overflowed) {
    const uint64_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t items = heads * (latent / AMD_ROCM_BASE__ZZPRIVATE_WAVE)
                         * ((rows + AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS);
    const uint64_t want = (items + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &query, &weights, &heads, &nope, &latent, &stride, &scale, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof query, sizeof weights, sizeof heads, sizeof nope, sizeof latent, sizeof stride, sizeof scale,
                             sizeof rows, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_attention_absorb, "amd_rocm_base__zzprivate_attention_absorb", blocks,
                        (uint32_t)lanes, args, sizes, 10u);
}
static void nn_amd_rocm_base__vector__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                        uint64_t latent, uint64_t stride, float scale, unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_absorb_fits(out, query, heads, nope, latent, 1u)) {
        nn_base__vector__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, overflowed);
        return;
    }
    amd_rocm_base__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, 1u, overflowed);
}
static void nn_amd_rocm_base__matrix__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads,
                                                             uint64_t nope, uint64_t latent, uint64_t stride, float scale, uint64_t rows,
                                                             unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_absorb_fits(out, query, heads, nope, latent, rows)) {
        nn_base__matrix__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed);
        return;
    }
    amd_rocm_base__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed);
}

/* ⭐ MLA's EXPAND AT A LATENT OF 512, A WAVE 4 OF A HEAD'S OUTPUTS OVER 32 ROWS — nn's `expand` and `expand_rows`: nn's
 *   door gives an output a block of 256 lanes, lane `L` adding its columns `L` and `L + 256`, and the family's fold adds
 *   the 256 parts — each wave's by exchanges, then the four waves' sums in pairs. Here one wave holds the four waves'
 *   parts, lane `l` those of lanes `l`, `l + 64`, `l + 128` and `l + 192`, makes each the same way, exchanges each as
 *   its wave would and adds the four sums in the fold's pairs, so every output is nn's to the bit. nn's reads an
 *   output's weight row again for every row and folds through block-shared memory; here a wave's four weight rows stay
 *   in its registers for its 32 rows, and nothing waits for the block. */
#define AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS  4u
#define AMD_ROCM_BASE__ZZPRIVATE_EXPAND_ROWS  32u
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_expand512(
    uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width, uint64_t stride, uint64_t offset,
    uint64_t rows, unsigned int* overflowed) {
    const uint32_t J = AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS, R = AMD_ROCM_BASE__ZZPRIVATE_EXPAND_ROWS;
    const uint32_t WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE, LAT = 512u;
    const uint32_t l = (uint32_t)nn__silicon__lane() % WAVE, wave = (uint32_t)nn__silicon__lane() / WAVE;
    const uint64_t waves = nn__silicon__lanes() / WAVE, per = width / J, outs = heads * per;
    const uint64_t items = outs * ((rows + R - 1u) / R);
    for (uint64_t x = (uint64_t)nn__silicon__block() * waves + wave; x < items; x += (uint64_t)nn__silicon__blocks() * waves) {
        const uint64_t hj = x % outs, t0 = (x / outs) * R, h = hj / per, j0 = (hj % per) * J;
        const uint64_t tn = rows - t0 < R ? rows - t0 : R;
        float wv[AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS][4][2];
#pragma unroll
        for (uint32_t jj = 0u; jj < J; ++jj) {
            const uint16_t* row = weights + (h * stride + offset + j0 + jj) * LAT;
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v)
#pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) wv[jj][v][k] = nn__silicon__half_to_float(row[v * WAVE + l + k * 256u]);
        }
        for (uint64_t r = 0u; r < tn; ++r) {
            const uint16_t* xr = o + (t0 + r) * heads * LAT + h * LAT;
            float ov[4][2];
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v)
#pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) ov[v][k] = nn__silicon__half_to_float(xr[v * WAVE + l + k * 256u]);
#pragma unroll
            for (uint32_t jj = 0u; jj < J; ++jj) {
                float s[4];
#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) {
                    float part = 0.0f;
#pragma unroll
                    for (uint32_t k = 0u; k < 2u; ++k) part += wv[jj][v][k] * ov[v][k];
                    s[v] = part;
                }
#pragma unroll
                for (uint32_t m = 1u; m < WAVE; m <<= 1)
#pragma unroll
                    for (uint32_t v = 0u; v < 4u; ++v) s[v] = s[v] + amd_rocm_base__zzpackage_xor(s[v], m);
                const float sum = (s[0] + s[1]) + (s[2] + s[3]);
                if (l == jj) out[(t0 + r) * heads * width + h * width + j0 + jj] = amd_rocm_base__zzpackage_to_half(sum, overflowed);
            }
        }
    }
}
/* A latent of 512 and outputs in whole fours; anything else is nn's. */
static void amd_rocm_base__zzprivate_expand_launch(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                      uint64_t stride, uint64_t offset, uint64_t rows, unsigned int* overflowed) {
    const uint64_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t items = heads * (width / AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS)
                         * ((rows + AMD_ROCM_BASE__ZZPRIVATE_EXPAND_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_EXPAND_ROWS);
    const uint64_t want = (items + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &o, &weights, &heads, &width, &stride, &offset, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o, sizeof weights, sizeof heads, sizeof width, sizeof stride, sizeof offset, sizeof rows,
                             sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_attention_expand512, "amd_rocm_base__zzprivate_attention_expand512",
                        blocks, (uint32_t)lanes, args, sizes, 9u);
}
static void nn_amd_rocm_base__vector__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                        uint64_t latent, uint64_t stride, uint64_t offset, unsigned int* overflowed) {
    if (latent != 512u || heads == 0u || width == 0u || width % AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS != 0u) {
        nn_base__vector__attention_expand(out, o, weights, heads, width, latent, stride, offset, overflowed);
        return;
    }
    amd_rocm_base__zzprivate_expand_launch(out, o, weights, heads, width, stride, offset, 1u, overflowed);
}
static void nn_amd_rocm_base__matrix__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads,
                                                             uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset,
                                                             uint64_t rows, unsigned int* overflowed) {
    if (latent != 512u || heads == 0u || width == 0u || rows == 0u || width % AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS != 0u) {
        nn_base__matrix__attention_expand(out, o, weights, heads, width, latent, stride, offset, rows, overflowed);
        return;
    }
    amd_rocm_base__zzprivate_expand_launch(out, o, weights, heads, width, stride, offset, rows, overflowed);
}

/* ══ ⭐ A FEW QUERIES' MIX OVER A FEW STATES AS WIDE AS THE MODEL, A WAVE A SLICE ══════════════════════════════════
 * nn's `nn__vector__attention_states` — a learned query's mix: Inkling 2's block states, a loop layer's messages — runs a block a
 * query and gives a lane a slice of the width, read a half at a time: at 2,304 one to four blocks on the card, each lane
 * nine dependent reads a state, and `MEASURED` 38.7 µs a call, 119 calls a token (rocprof on node03's MI50,
 * measurements/2026-11-24_nn207_inkling2_rates_node03.md ⑦). Here, as the norm's slices are (▶ primitives.cuh), a wave
 * takes a query's sums whole itself — eight halves a read, the reads of every group and every state issued before the
 * first is waited on, the lanes' parts through the family's shuffles — so it needs no other wave, no shared memory and no
 * wait for its block; and the query's row is cut across waves (`cuts`), each writing its own groups of eight. Every wave
 * of a query sums the same halves in the same order, so every wave holds the same weights to the bit. `MEASURED` (rocprof
 * on node03's MI50, 300 calls a shape at 2,304, the harness in measurements/2026-11-24_nn207_inkling2_rates_node03_
 * artifacts/states/): one query over four states and the current 8.3 µs, three 8.0–8.5, four over two with no current
 * 5.9, one over one and the current 6.2.
 * The arithmetic is nn's: the current state normed as `rmsnorm` norms it, with no weight, and rounded to a half as a
 * stored state is; the scores over √width; the softmax from the largest; the stored states weighed in their order, then
 * the current, each a fused multiply-add, and the sum over the total rounded once into `o`, its overflow in the fault
 * word. The products are the card's dot (`nn__silicon__dot2`) and summed eight to a lane before the fold, so a score's
 * last bits are this kernel's own.
 * A kernel for each pair of counts a lane holds — groups of eight (`HELD`: rows up to 1,024, 3,072 or 6,144 halves) and
 * stored states (`STATES`: 2, 4 or 8) — so a call reads what its shape uses. A group past the row, or a state past the
 * call's, is read from a row that exists and taken as zeros, so the reads are issued without a branch; a zero added to
 * a sum leaves it as it was, so a call's answer does not depend on which kernel takes it (`REASONED`: x + 0 is x, and a
 * score's sign of zero does not reach its exponential). Widths that are not whole groups of eight or are past 6,144,
 * memory not on 16 bytes, or an output that overlaps what is read take nn's door. */
#define AMD_ROCM_BASE__ZZPRIVATE_STATES_HELD 12u     /* groups of eight a lane holds at most: rows up to 6,144 halves */

/* Eight halves by eight onto `c`: four of the card's dots. */
static __device__ inline float amd_rocm_base__zzprivate_states_dot8(uint4 first, uint4 second, float c) {
    c = nn__silicon__dot2(first.x, second.x, c);
    c = nn__silicon__dot2(first.y, second.y, c);
    c = nn__silicon__dot2(first.z, second.z, c);
    return nn__silicon__dot2(first.w, second.w, c);
}
/* ⭐ A FLOAT AS A HALF BY THE CARD'S OWN CONVERSION (`v_cvt_f16_f32`), FENCED: the empty asm makes the float a value of
 *   its own, so the compiler cannot fold the multiply that made it into the conversion — the `v_fma_mixlo_f16`, one
 *   rounding for nn's two, that keeps the family's `to_half` off this instruction (▶ kernels.cuh). One instruction where
 *   `to_half` is ten and carries nn's conversion for every half it does not take itself: with `to_half`, the current's
 *   48 conversions unrolled made this kernel 46 KB of code, and in a loop of one copy, re-reading its groups, it was
 *   2.4 µs of a call's 12. nn's fault word is raised exactly where a finite float's half is infinite, so `_fault` raises
 *   it there. `MEASURED` on gfx906 (node03, ROCm 6.1.3), the sweep in measurements/2026-11-24_nn207_inkling2_rates_node03_
 *   artifacts/states/: against the family's `to_half` over all 2^32 floats 0 halves differ and the fault rule disagrees
 *   with its fault word at 0, and over 238,245,376 products of a half and a gain formed before the fence 0 halves differ
 *   — the same sweeps against its answer with the low bit flipped, and the rule inverted, find every one; the products'
 *   ISA a `v_mul_f32` then a `v_cvt_f16_f32`, no `v_fma_mix`. */
static __device__ inline uint32_t amd_rocm_base__zzprivate_states_half(float f) {
    __asm__ volatile("" : "+v"(f));
    return (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)f);
}
static __device__ inline uint32_t amd_rocm_base__zzprivate_states_half_fault(float f, unsigned int* overflowed) {
    const uint32_t h = amd_rocm_base__zzprivate_states_half(f);
    if ((h & 0x7FFFu) == 0x7C00u && (__builtin_bit_cast(uint32_t, f) & 0x7FFFFFFFu) < 0x7F800000u) *overflowed = NN__KERNELS__OVERFLOWED;
    return h;
}
/* Eight halves normed: each `x · gain` rounded to a half, as a stored state is. */
static __device__ inline uint4 amd_rocm_base__zzprivate_states_normed8(uint4 values, float gain) {
    const uint32_t xs[4] = { values.x, values.y, values.z, values.w };
    uint32_t out[4];
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k)
        out[k] = amd_rocm_base__zzprivate_states_half(nn__silicon__half_to_float((uint16_t)(xs[k] & 0xFFFFu)) * gain)
               | (amd_rocm_base__zzprivate_states_half(nn__silicon__half_to_float((uint16_t)(xs[k] >> 16)) * gain) << 16);
    return make_uint4(out[0], out[1], out[2], out[3]);
}
/* Eight halves weighed onto eight sums, each a fused multiply-add. */
static __device__ inline void amd_rocm_base__zzprivate_states_weigh8(uint4 values, float weight, float* sum) {
    const uint32_t xs[4] = { values.x, values.y, values.z, values.w };
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        sum[2u * k]      = __builtin_fmaf(weight, nn__silicon__half_to_float((uint16_t)(xs[k] & 0xFFFFu)), sum[2u * k]);
        sum[2u * k + 1u] = __builtin_fmaf(weight, nn__silicon__half_to_float((uint16_t)(xs[k] >> 16)), sum[2u * k + 1u]);
    }
}
template <uint32_t HELD, uint32_t STATES>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_states(uint16_t* o, const uint16_t* q,
        const uint16_t* states, const uint16_t* current, uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current,
        uint64_t cuts, float epsilon, unsigned int* overflowed) {
    const uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t lane = nn__silicon__lane() % W, waves = nn__silicon__lanes() / W;
    const uint32_t groups = (uint32_t)(width / 8u), held = (groups + W - 1u) / W, per = (held + (uint32_t)cuts - 1u) / (uint32_t)cuts;
    const uint32_t stored = (uint32_t)rows;
    const bool has_current = with_current != 0u;
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);
    const float scale = 1.0f / nn__silicon__sqrtf((float)width);
    for (uint64_t task = (uint64_t)nn__silicon__block() * waves + nn__silicon__lane() / W; task < queries * cuts;
         task += (uint64_t)nn__silicon__blocks() * waves) {
        const uint64_t h = task / cuts;
        const uint32_t k0 = (uint32_t)(task % cuts) * per, k1 = k0 + per < held ? k0 + per : held;
        const uint16_t* qh = q + h * width;
        const uint4* qr = (const uint4*)(const void*)qh;
        const uint4* cr = (const uint4*)(const void*)(has_current ? current : qh);    /* a row that exists either way */
        /* ① the query's and the current's groups, held, and every stored state's score and the current's squares summed
         *    as their groups arrive: every read issued before the first is waited on, no branch among them */
        uint4 qk[HELD], ck[HELD];
        float weight[STATES], squares = 0.0f, mine = 0.0f, gain = 0.0f;
#pragma unroll
        for (uint32_t t = 0u; t < STATES; ++t) weight[t] = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < HELD; ++k) {
            const uint32_t g = lane + k * W;
            const bool in = g < groups;
            const uint32_t at = in ? g : 0u;
            const uint4 qv = qr[at], cv = cr[at];
            qk[k] = in ? qv : none;
            ck[k] = in && has_current ? cv : none;
            squares = amd_rocm_base__zzprivate_states_dot8(ck[k], ck[k], squares);
#pragma unroll
            for (uint32_t t = 0u; t < STATES; ++t) {
                const uint4 sv = ((const uint4*)(const void*)(t < stored ? states + (uint64_t)t * width : qh))[at];
                weight[t] = amd_rocm_base__zzprivate_states_dot8(qk[k], in && t < stored ? sv : none, weight[t]);
            }
        }
        /* ② the lanes' parts folded: every lane holds the sums */
#pragma unroll
        for (uint32_t m = 1u; m < W; m <<= 1) {
            squares += amd_rocm_base__zzpackage_xor(squares, m);
#pragma unroll
            for (uint32_t t = 0u; t < STATES; ++t) weight[t] += amd_rocm_base__zzpackage_xor(weight[t], m);
        }
        /* ③ the current normed, a half an element, from the groups ① holds, and its score */
        if (has_current) {
            gain = 1.0f / nn__silicon__sqrtf(squares / (float)width + epsilon);
#pragma unroll
            for (uint32_t k = 0u; k < HELD; ++k)
                mine = amd_rocm_base__zzprivate_states_dot8(qk[k], amd_rocm_base__zzprivate_states_normed8(ck[k], gain), mine);
#pragma unroll
            for (uint32_t m = 1u; m < W; m <<= 1) mine += amd_rocm_base__zzpackage_xor(mine, m);
        }
        /* ④ the softmax, in nn's order: the stored states, then the current */
        float top = -NN__KERNELS__INFINITY, total = 0.0f;
#pragma unroll
        for (uint32_t t = 0u; t < STATES; ++t)
            if (t < stored) {
                weight[t] *= scale;
                if (weight[t] > top) top = weight[t];
            }
        if (has_current) {
            mine *= scale;
            if (mine > top) top = mine;
        }
#pragma unroll
        for (uint32_t t = 0u; t < STATES; ++t)
            if (t < stored) {
                weight[t] = nn__silicon__expf(weight[t] - top);
                total += weight[t];
            }
        if (has_current) {
            mine = nn__silicon__expf(mine - top);
            total += mine;
        }
        /* ⑤ this wave's groups of the query's row: the states weighed in their order, then the current, overflowed the total */
        uint4* orow = (uint4*)(void*)(o + h * width);
#pragma unroll 1
        for (uint32_t k = k0; k < k1; ++k) {
            const uint32_t g = lane + k * W;
            const bool in = g < groups;
            const uint32_t at = in ? g : 0u;
            uint4 sv[STATES];
#pragma unroll
            for (uint32_t t = 0u; t < STATES; ++t) sv[t] = ((const uint4*)(const void*)(t < stored ? states + (uint64_t)t * width : qh))[at];
            const uint4 cv = cr[at];
            if (in) {
                float sum[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                for (uint32_t t = 0u; t < STATES; ++t)
                    if (t < stored) amd_rocm_base__zzprivate_states_weigh8(sv[t], weight[t], sum);
                if (has_current) amd_rocm_base__zzprivate_states_weigh8(amd_rocm_base__zzprivate_states_normed8(cv, gain), mine, sum);
                uint32_t out[4];
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e)
                    out[e] = amd_rocm_base__zzprivate_states_half_fault(sum[2u * e] / total, overflowed)
                           | (amd_rocm_base__zzprivate_states_half_fault(sum[2u * e + 1u] / total, overflowed) << 16);
                orow[g] = make_uint4(out[0], out[1], out[2], out[3]);
            }
        }
    }
}
static inline bool amd_rocm_base__zzprivate_states_apart(const uint16_t* first, uint64_t length, const uint16_t* second, uint64_t m) {
    return first + length <= second || second + m <= first;
}
static void nn_amd_rocm_base__vector__attention_states(uint16_t* out, const uint16_t* q, const uint16_t* states, const uint16_t* current,
                                                        uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current,
                                                        float epsilon, unsigned int* overflowed) {
    static const void* const kernels[3][3] = {          /* by groups a lane holds (2, 6, 12), then stored states (2, 4, 8) */
        { (const void*)amd_rocm_base__zzprivate_attention_states<2u, 2u>,  (const void*)amd_rocm_base__zzprivate_attention_states<2u, 4u>,
          (const void*)amd_rocm_base__zzprivate_attention_states<2u, 8u> },
        { (const void*)amd_rocm_base__zzprivate_attention_states<6u, 2u>,  (const void*)amd_rocm_base__zzprivate_attention_states<6u, 4u>,
          (const void*)amd_rocm_base__zzprivate_attention_states<6u, 8u> },
        { (const void*)amd_rocm_base__zzprivate_attention_states<12u, 2u>, (const void*)amd_rocm_base__zzprivate_attention_states<12u, 4u>,
          (const void*)amd_rocm_base__zzprivate_attention_states<12u, 8u> } };
    const uint64_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE, held = (width / 8u + W - 1u) / W, count = rows + (with_current != 0u ? 1u : 0u);
    const uint64_t span = queries * width;
    if (queries == 0u || width == 0u || width % 8u != 0u || held > AMD_ROCM_BASE__ZZPRIVATE_STATES_HELD || count == 0u
     || count > NN__ATTENTION__STATES_MAX || ((uint64_t)(uintptr_t)out) % 16u != 0u || ((uint64_t)(uintptr_t)q) % 16u != 0u
     || (rows != 0u && ((uint64_t)(uintptr_t)states) % 16u != 0u) || (with_current != 0u && ((uint64_t)(uintptr_t)current) % 16u != 0u)
     || !amd_rocm_base__zzprivate_states_apart(out, span, q, span)
     || (rows != 0u && !amd_rocm_base__zzprivate_states_apart(out, span, states, rows * width))
     || (with_current != 0u && !amd_rocm_base__zzprivate_states_apart(out, span, current, width))) {
        nn_base__vector__attention_states(out, q, states, current, queries, width, rows, with_current, epsilon, overflowed);
        return;
    }
    const void* kernel = kernels[held <= 2u ? 0 : held <= 6u ? 1 : 2][rows <= 2u ? 0 : rows <= 4u ? 1 : 2];
    /* a wave a block (`MEASURED` the same as four a block, within 0.3 µs at each shape above); each query's row cut
     * across as many waves as the card holds at once for this many queries, at most a wave a group of a lane */
    const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    uint64_t cuts = (uint64_t)amd_rocm_base__zzpackage_resident(kernel, threads, 0u) / queries;
    cuts = cuts < 1u ? 1u : cuts > held ? held : cuts;
    cuts = (held + (held + cuts - 1u) / cuts - 1u) / ((held + cuts - 1u) / cuts);     /* no cut left without a group */
    const uint64_t want = queries * cuts;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &q, &states, &current, &queries, &width, &rows, &with_current, &cuts, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof q, sizeof states, sizeof current, sizeof queries, sizeof width, sizeof rows,
                             sizeof with_current, sizeof cuts, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_states", blocks, threads, args, sizes, 11u);
}
/* ⭐ INKLING 2'S WINDOW OVER A CHUNK'S ROWS (NN-236) — nn's `nn__matrix__attention_window_scores` gives a lane a query head and eight
 *   keys straight from memory, and its `nn__matrix__attention_window_mix` a block a (row, query head) whose lanes walk the row's whole
 *   window one key after another: `MEASURED` (the door bench, node03's MI50) a sliding layer's chunk — 256 rows over 1,024
 *   keys each — 8.7 ms for the scores and 3.9 for the mix, a full layer's 38 rows over 20,000 keys 51.6 and 16.3; in Inkling
 *   2's 20k prompt 40.7 s and 17.4 of the card's 150.8 busy (measurements/2026-12-01_inkling_trace_node03.md).
 *   Row `u`'s keys are the cache's rows from `u·k_row` on, so a kv head's rows over the chunk read one run of key rows, the
 *   union of their windows. The scores are the GEMM they are over that run — its rows each chunk row's query heads of the
 *   group, its columns the run's key rows — 64 by 64 a block, staged as the prompt's causal tile above, a lane 4 rows by 4
 *   keys 16 apart; a tile no row's window reaches is not run, and inside one a key outside its row's window is not written.
 *   Each score is nn's: one chain of `dot2` over the width's pairs in order, and the bias's over the rank's pairs, joined as
 *   nn's body compiles them — the bias times 1/√rank rounded, then the dot times 1/√D added in one fused step — the bias
 *   states of the tile's rows and the table's rows they reach staged beside the keys (a table row a distance, so a tile's 64
 *   keys reach at most 64 + 63 of them where `k_row` and `step` move a row's window at most one row a row). The mix gives a
 *   wave `A` rows' answers at a head of 128, a lane two elements, and the block's four waves four runs of rows over one
 *   staging of the run's values, 32 keys at a time: a row's weights are the same for the whole wave, so they come through
 *   the scalar unit, and a key outside a row's window is a branch the wave takes together — each element nn's one chain over
 *   its row's window in order from its first key, a key outside it skipped rather than added as nought. So both are nn's
 *   generic bodies' to the bit on the same card (the bench's BENCH_DUMP, every case) — but for the scores on a card with
 *   matrix cores, whose dots are the matrix cores' (▶ kernels.cuh's `ZZPACKAGE_MATRIX`). The softmax between them stays nn's:
 *   0.76 s of the same prompt. */
#define AMD_ROCM_BASE__ZZPRIVATE_WS_PAIRS 16u      /* the bias's pairs at most: a rank of 32 */
#define AMD_ROCM_BASE__ZZPRIVATE_WS_TABLE 128u     /* the table's rows a tile reaches at most */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_window_scores_tile(
        float* scores, uint64_t p_row, const uint16_t* q, const uint16_t* k, uint64_t kr, const uint16_t* bq, const uint16_t* table,
        uint64_t last, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t rank,
        uint64_t rows) {
    __shared__ uint32_t qs[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    __shared__ uint32_t ks[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    __shared__ uint32_t bs[64][AMD_ROCM_BASE__ZZPRIVATE_WS_PAIRS + 1u];
    __shared__ uint32_t ts[AMD_ROCM_BASE__ZZPRIVATE_WS_TABLE][AMD_ROCM_BASE__ZZPRIVATE_WS_PAIRS + 1u];
    const uint32_t t = (uint32_t)nn__silicon__lane(), n = (uint32_t)nn__silicon__lanes();
    const uint32_t tr = (t / 16u) * 4u, tp = t % 16u;
    const uint64_t group = query_heads / key_value_heads, M = rows * group, row = key_value_heads * head_dimension, pairs = rank / 2u, d = kr + step;
    const uint64_t longest = len0 + (rows - 1u) * step, keys = (rows - 1u) * kr + longest;   /* the run the chunk reads */
    const uint64_t mt = (M + 63u) / 64u, nt = (keys + 63u) / 64u, low = last + 1u - longest;  /* the table's first row read */
    const uint32_t* bq2 = (const uint32_t*)(const void*)bq;
    const uint32_t* table2 = (const uint32_t*)(const void*)table;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension), bias_scale = 1.0f / nn__silicon__sqrtf((float)rank);
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * mt * nt; b += nn__silicon__blocks()) {
        const uint64_t g = b / (mt * nt), mi = (b / nt) % mt, ni = b % nt, m0 = mi * 64u, a0 = ni * 64u;
        const uint64_t u_lo = m0 / group, u_hi = (m0 + 63u < M ? m0 + 63u : M - 1u) / group;
        if (a0 + 64u <= u_lo * kr || a0 >= u_hi * kr + len0 + u_hi * step) continue;   /* no row's window reaches the tile */
        /* the table's rows the tile's keys reach from its rows — key `a` of row `u` reads row `last + 1 − len0 + a − u·d` */
        const int64_t from = (int64_t)last + 1 - (int64_t)len0 + (int64_t)a0;
        int64_t lo = from - (int64_t)(u_hi * d), hi = from + 63 - (int64_t)(u_lo * d);
        if (lo < (int64_t)low) lo = (int64_t)low;
        if (hi > (int64_t)last) hi = (int64_t)last;
        for (uint32_t i = t; i < 64u * (uint32_t)pairs; i += n) {
            const uint32_t r = i / (uint32_t)pairs, e = i % (uint32_t)pairs;
            const uint64_t m = m0 + r;
            bs[r][e] = m < M ? bq2[((m / group) * query_heads + g * group + m % group) * pairs + e] : 0u;
        }
        for (uint32_t i = t; hi >= lo && i < (uint32_t)(hi - lo + 1) * (uint32_t)pairs; i += n) {
            const uint32_t r = i / (uint32_t)pairs, e = i % (uint32_t)pairs;
            ts[r][e] = table2[((uint64_t)lo + r) * pairs + e];
        }
#if AMD_ROCM_BASE__ZZPACKAGE_MATRIX
        /* ⭐ ON THE MATRIX CORES: a wave sixteen of the tile's rows by its 64 keys, sixteen of the head a step — the staging
         *   the same, the dots the matrix cores' (fp16 products summed in fp32 in their own order, so within the bench's
         *   bound of nn's, not its bits); the bias's dot and the join as below. A lane's rows `16 w + 4 (l / 16) ..` at key
         *   `16 c + l % 16` (▶ kernels.cuh's layout). */
        const uint32_t lw = t / 64u, lr = (t % 64u) % 16u, lg = (t % 64u) / 16u;   /* the lane's wave, row and column group */
        amd_rocm_base__matrix_float4 mf[4];
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) mf[c] = amd_rocm_base__matrix_float4{0.0f, 0.0f, 0.0f, 0.0f};
#else
        float sum[4][4];
#pragma unroll
        for (uint32_t a = 0u; a < 4u; ++a)
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) sum[a][j] = 0.0f;
#endif
        for (uint64_t k0 = 0u; k0 < head_dimension; k0 += AMD_ROCM_BASE__ZZPRIVATE_CS_KT) {
            for (uint32_t h = 0u; h < 2u; ++h) {                /* 64 query rows and 64 keys, eight halves an item, two a lane */
                const uint32_t i = t + n * h, r = i / 8u, c = (i % 8u) * 4u;
                uint4 qv = make_uint4(0u, 0u, 0u, 0u), kv = make_uint4(0u, 0u, 0u, 0u);
                const uint64_t m = m0 + r, a = a0 + r;
                if (m < M)
                    qv = *(const uint4*)(const void*)(q + ((m / group) * query_heads + g * group + m % group) * head_dimension + k0 + 2u * c);
                if (a < keys)
                    kv = *(const uint4*)(const void*)(k + a * row + g * head_dimension + k0 + 2u * c);
                qs[r][c] = qv.x; qs[r][c + 1u] = qv.y; qs[r][c + 2u] = qv.z; qs[r][c + 3u] = qv.w;
                ks[r][c] = kv.x; ks[r][c + 1u] = kv.y; ks[r][c + 2u] = kv.z; ks[r][c + 3u] = kv.w;
            }
            __syncthreads();
#if AMD_ROCM_BASE__ZZPACKAGE_MATRIX
#pragma unroll
            for (uint32_t st = 0u; st < AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 16u; ++st) {
                const uint32_t cw = 8u * st + 2u * lg;
                const amd_rocm_base__matrix_half4 a = amd_rocm_base__zzpackage_matrix_halves(qs[16u * lw + lr][cw], qs[16u * lw + lr][cw + 1u]);
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c)
                    mf[c] = amd_rocm_base__zzpackage_matrix(a, amd_rocm_base__zzpackage_matrix_halves(ks[16u * c + lr][cw], ks[16u * c + lr][cw + 1u]),
                                                            mf[c]);
            }
#else
            for (uint32_t c = 0u; c < AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u; ++c) {
                uint32_t qv[4], kv[4];
#pragma unroll
                for (uint32_t a = 0u; a < 4u; ++a) qv[a] = qs[tr + a][c];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) kv[j] = ks[tp + 16u * j][c];
#pragma unroll
                for (uint32_t a = 0u; a < 4u; ++a)
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) sum[a][j] = nn__silicon__dot2(qv[a], kv[j], sum[a][j]);
            }
#endif
            __syncthreads();
        }
#if AMD_ROCM_BASE__ZZPACKAGE_MATRIX
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t rr = 16u * lw + 4u * amd_rocm_base__zzpackage_matrix_rows(lg) + e;   /* the tile's row this lane holds */
            const uint64_t m = m0 + rr;
            if (m >= M) continue;
            const uint64_t u = m / group, h = g * group + m % group, first = u * kr, length = len0 + u * step;
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint64_t key = a0 + 16u * c + lr;
                if (key < first || key >= first + length) continue;
                const uint32_t at = (uint32_t)(from + (int64_t)(16u * c + lr) - (int64_t)(u * d) - lo);
                float bias = 0.0f;
                for (uint32_t q2 = 0u; q2 < (uint32_t)pairs; ++q2) bias = nn__silicon__dot2(bs[rr][q2], ts[at][q2], bias);
                scores[u * p_row + h * length + (key - first)] = __builtin_fmaf(mf[c][e], scale, bias * bias_scale);
            }
        }
#else
#pragma unroll
        for (uint32_t a = 0u; a < 4u; ++a) {
            const uint64_t m = m0 + tr + a;
            if (m >= M) continue;
            const uint64_t u = m / group, h = g * group + m % group, first = u * kr, length = len0 + u * step;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint64_t key = a0 + tp + 16u * j;
                if (key < first || key >= first + length) continue;
                const uint32_t at = (uint32_t)(from + (int64_t)(tp + 16u * j) - (int64_t)(u * d) - lo);
                float bias = 0.0f;
                for (uint32_t e = 0u; e < (uint32_t)pairs; ++e) bias = nn__silicon__dot2(bs[tr + a][e], ts[at][e], bias);
                scores[u * p_row + h * length + (key - first)] = __builtin_fmaf(sum[a][j], scale, bias * bias_scale);   /* as nn's compiles */
            }
        }
#endif
        __syncthreads();                                         /* the states and the table read before the next tile's */
    }
}
#define AMD_ROCM_BASE__ZZPRIVATE_WV_KT    32u      /* the mix's keys a stage */
template <uint32_t A>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_window_mix_waves(
        uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* vector, uint64_t kr, uint64_t len0, uint64_t step,
        uint64_t query_heads, uint64_t key_value_heads, uint64_t rows, unsigned int* overflowed) {
    const uint32_t KT = AMD_ROCM_BASE__ZZPRIVATE_WV_KT, D = 128u, BM = 4u * A;
    __shared__ uint32_t vs[AMD_ROCM_BASE__ZZPRIVATE_WV_KT][64];
    const uint32_t t = (uint32_t)nn__silicon__lane(), l = t % 64u;
    const uint32_t w = __builtin_amdgcn_readfirstlane(t / 64u);
    const uint64_t group = query_heads / key_value_heads, M = rows * group, row = key_value_heads * D, mt = (M + BM - 1u) / BM;
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * mt; b += nn__silicon__blocks()) {
        const uint64_t g = b / mt, m0 = (b % mt) * BM;
        const uint64_t u_lo = m0 / group, u_hi = (m0 + BM - 1u < M ? m0 + BM - 1u : M - 1u) / group;
        const uint64_t start = u_lo * kr, end = u_hi * kr + len0 + u_hi * step;      /* the union of the block's windows */
        const __attribute__((address_space(4))) float* pr[A];
        uint64_t first[A], past[A], most_first = 0u, least_past = ~0ull;
#pragma unroll
        for (uint32_t a = 0u; a < A; ++a) {
            const uint64_t m = m0 + w * A + a, u = (m < M ? m : M - 1u) / group, length = len0 + u * step;
            first[a] = u * kr; past[a] = m < M ? first[a] + length : first[a];
            pr[a] = (const __attribute__((address_space(4))) float*)(const void*)(scores + u * p_row + (g * group + m % group) * length);
            if (m < M) { most_first = first[a] > most_first ? first[a] : most_first; least_past = past[a] < least_past ? past[a] : least_past; }
        }
        const uint16_t* vg = vector + g * D;
        uint4 vn[2];
        auto fetch = [&](uint64_t pos0) {                       /* a stage's values, KT keys by 64 pairs, two loads a lane */
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t i = t + 256u * h, r = i / 16u, c = (i % 16u) * 4u;
                const uint64_t key = pos0 + r;
                vn[h] = key < end ? *(const uint4*)(const void*)(vg + key * row + 2u * c) : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        float acc[A][2];
#pragma unroll
        for (uint32_t a = 0u; a < A; ++a) { acc[a][0] = 0.0f; acc[a][1] = 0.0f; }
        fetch(start);
        for (uint64_t pos0 = start; pos0 < end; pos0 += KT) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t i = t + 256u * h, r = i / 16u, c = (i % 16u) * 4u;
                vs[r][c] = vn[h].x; vs[r][c + 1u] = vn[h].y; vs[r][c + 2u] = vn[h].z; vs[r][c + 3u] = vn[h].w;
            }
            __syncthreads();
            if (pos0 + KT < end) fetch(pos0 + KT);
            const uint64_t span = end - pos0 < KT ? end - pos0 : KT;
            if (span == KT && pos0 >= most_first && pos0 + KT <= least_past) {     /* every row of the wave overflowed every key */
#pragma unroll
                for (uint32_t c = 0u; c < KT; ++c) {
                    const uint32_t x = vs[c][l];
                    const float v0 = nn__silicon__half_to_float((uint16_t)(x & 0xFFFFu)), v1 = nn__silicon__half_to_float((uint16_t)(x >> 16));
#pragma unroll
                    for (uint32_t a = 0u; a < A; ++a) {
                        const float wgt = pr[a][pos0 + c - first[a]];
                        acc[a][0] += wgt * v0;
                        acc[a][1] += wgt * v1;
                    }
                }
            } else {
                for (uint32_t c = 0u; c < (uint32_t)span; ++c) {
                    const uint64_t key = pos0 + c;
                    const uint32_t x = vs[c][l];
                    const float v0 = nn__silicon__half_to_float((uint16_t)(x & 0xFFFFu)), v1 = nn__silicon__half_to_float((uint16_t)(x >> 16));
#pragma unroll
                    for (uint32_t a = 0u; a < A; ++a) {
                        if (key < first[a] || key >= past[a]) continue;
                        const float wgt = pr[a][key - first[a]];
                        acc[a][0] += wgt * v0;
                        acc[a][1] += wgt * v1;
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (uint32_t a = 0u; a < A; ++a) {
            const uint64_t m = m0 + w * A + a;
            if (m >= M) continue;
            const uint64_t u = m / group, h = g * group + m % group;
            out[u * o_row + h * D + 2u * l] = nn_base__half__from_float(acc[a][0], overflowed);
            out[u * o_row + h * D + 2u * l + 1u] = nn_base__half__from_float(acc[a][1], overflowed);
        }
    }
}
/* Through the tiles where a row's window moves at most one key row a row (`k_row` nought or a key row, `step` nought or one,
 * not both one), the width is whole slices of 64, the queries and keys start on sixteen bytes, the bias's rank is even and
 * at most 32 on four, and the table reaches the longest row's furthest key; else nn's. */
static void nn_amd_rocm_base__matrix__attention_window_scores(float* scores, uint64_t p_row, const uint16_t* query, const uint16_t* k, uint64_t k_row,
                                                               const uint16_t* bq, const uint16_t* table, uint64_t last, uint64_t len0,
                                                               uint64_t step, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                               uint64_t rank, uint64_t rows) {
    const uint64_t row = key_value_heads * head_dimension, kr = row != 0u && k_row == row ? 1u : 0u;
    if (rows == 0u || len0 == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension % AMD_ROCM_BASE__ZZPRIVATE_CS_KT != 0u
        || (k_row != 0u && k_row != row) || kr + step > 1u || rank == 0u || rank % 2u != 0u
        || rank / 2u > AMD_ROCM_BASE__ZZPRIVATE_WS_PAIRS || last + 1u < len0 + (rows - 1u) * step
        || ((uint64_t)(uintptr_t)query) % 16u != 0u || ((uint64_t)(uintptr_t)k) % 16u != 0u
        || ((uint64_t)(uintptr_t)bq) % 4u != 0u || ((uint64_t)(uintptr_t)table) % 4u != 0u) {
        nn_base__matrix__attention_window_scores(scores, p_row, query, k, k_row, bq, table, last, len0, step, query_heads, key_value_heads, head_dimension, rank, rows);
        return;
    }
    const uint64_t keys = (rows - 1u) * kr + len0 + (rows - 1u) * step;
    const uint64_t tiles = key_value_heads * ((rows * (query_heads / key_value_heads) + 63u) / 64u) * ((keys + 63u) / 64u);
    const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &p_row, &query, &k, (void*)&kr, &bq, &table, &last, &len0, &step, &query_heads, &key_value_heads, &head_dimension, &rank, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof k, sizeof kr, sizeof bq, sizeof table, sizeof last, sizeof len0,
                             sizeof step, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof rank, sizeof rows };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_window_scores_tile, "amd_rocm_base__zzprivate_window_scores_tile", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 15u);
}
/* Through the waves where `v_row` is nought or a value row, the head 128 and the values on sixteen bytes; else nn's. The most
 * rows a wave whose blocks still fill the blocks the card holds at once: `MEASURED` (the door bench, node03's MI50, the mix
 * alone in µs at 1, 2 and 4 rows a wave) a full layer's 38 rows over 20,000 keys 1,278, 1,417, 1,728; 100 rows over 700 297,
 * 159, 165; a sliding layer's 256 rows over 1,024 1,377, 618, 468; 37 rows over 1,024 116, 148, 120 — the rule takes the best
 * of each but the 100 rows' (4 rows a wave, 4% from it). */
static void nn_amd_rocm_base__matrix__attention_window_mix(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                            uint64_t v_row, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads,
                                                            uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    const uint64_t row = key_value_heads * head_dimension, kr = row != 0u && v_row == row ? 1u : 0u;
    if (rows == 0u || len0 == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension != 128u || (v_row != 0u && v_row != row)
        || ((uint64_t)(uintptr_t)values) % 16u != 0u) {
        nn_base__matrix__attention_window_mix(out, o_row, scores, p_row, values, v_row, len0, step, query_heads, key_value_heads, head_dimension, rows, overflowed);
        return;
    }
    const void* kernels[3] = { (const void*)amd_rocm_base__zzprivate_window_mix_waves<1u>, (const void*)amd_rocm_base__zzprivate_window_mix_waves<2u>,
                               (const void*)amd_rocm_base__zzprivate_window_mix_waves<4u> };
    const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t M = rows * (query_heads / key_value_heads);
    uint32_t which = 0u;
    uint64_t tiles = key_value_heads * ((M + 3u) / 4u);
    for (uint32_t i = 2u; i > 0u; --i) {
        const uint64_t bm = 4u << i, these = key_value_heads * ((M + bm - 1u) / bm);
        if (these >= (uint64_t)amd_rocm_base__zzpackage_resident(kernels[i], threads, 0u)) { which = i; tiles = these; break; }
    }
    const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &o_row, &scores, &p_row, &values, (void*)&kr, &len0, &step, &query_heads, &key_value_heads, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o_row, sizeof scores, sizeof p_row, sizeof values, sizeof kr, sizeof len0, sizeof step, sizeof query_heads,
                             sizeof key_value_heads, sizeof rows, sizeof overflowed };
    nn__silicon__launch(kernels[which], "amd_rocm_base__zzprivate_window_mix_waves", blocks, threads, args, sizes, 12u);
}
/* ⭐ THE MANY-ROW RESIDUALS, EVERY ROW IN ONE LAUNCH (NN-237) — nn defines `nn__matrix__attention_weights`,
 *   `nn__matrix__attention_residual_mix` and their TurboQuant tiers as the family's one-row door run once a row (▶ nn's
 *   `gpu/doors.cuh`), so a chunk's rows past the window were a launch a row of the kernels above, a block a query head:
 *   `MEASURED` (rocprof, node03's MI50) the 35B's 16k prompt 55.2 s of the card's 83.7 (measurements/2026-11-30_a3b_prompt_
 *   node03.md ②), Inkling 2's 20k its tiers' ~16.5 s (measurements/2026-12-01_inkling_trace_node03.md) — 24 or 32 heads a
 *   launch, a fraction of the MI50's 60 units. Here every row of the call is one launch: the grid's second dimension a row
 *   (▶ kernels.cuh's `launch_rows`), each row's blocks the one-row launch's — the same kernels' bodies, the same blocks,
 *   the same tier's slices (their count the one-row door's, from the same heads and length) — so each row's weights and
 *   residual are the one-row door's to the bit, which is nn's contract for these doors. */
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_rows(float* scores, float* residual, const uint16_t* query,
                                                                                                    const uint16_t* keys, uint64_t query_heads,
                                                                                                    uint64_t key_value_heads, uint64_t first,
                                                                                                    uint64_t rows) {
    const uint64_t r = blockIdx.y;
    amd_rocm_base__zzprivate_attention_weights<D, false>(scores + r * query_heads * (first + rows), residual + r * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(D),
                                                         query + r * query_heads * D, keys, query_heads, key_value_heads, first + r + 1u);
}
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_rows_residual(float* res, const float* scores,
                                                                                                         const uint16_t* values, uint64_t query_heads,
                                                                                                         uint64_t key_value_heads, uint64_t first,
                                                                                                         uint64_t rows) {
    /* a head a block, the head kernel as the prompt's other mixes (▶ amd_rocm_base__zzprivate_attention_mix_head): the
     *   one-row door's residual to the bit — each element's chain the slice function's — read a word at a time */
    const uint64_t r = blockIdx.y, group = query_heads / key_value_heads, row = key_value_heads * D, length = first + r + 1u;
    float* rr = res + r * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(D);
    const float* pr = scores + r * query_heads * (first + rows);
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks())
        amd_rocm_base__zzprivate_attention_mix_head<D, false>(rr + h * NN__ATTENTION__RESIDUAL_FLOATS(D), 0, pr + h * length,
                                                              values + (h / group) * D, row, length, 0);
}
template <uint32_t D, uint32_t BITS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_rows(float* scores, float* residual, const uint16_t* query,
                                                                                                       const uint8_t* codes, const uint16_t* scales,
                                                                                                       uint64_t query_heads, uint64_t key_value_heads,
                                                                                                       uint64_t length) {
    const uint64_t r = blockIdx.y;
    amd_rocm_base__zzprivate_attention_weights_tq<D, BITS>(scores + r * query_heads * length, residual + r * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(D),
                                                           query + r * query_heads * D, codes, scales, query_heads, key_value_heads, length);
}
template <uint32_t D, uint32_t BITS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_tq_rows(float* residual, const float* scores, const uint8_t* codes,
                                                                                                   const uint16_t* scales, uint64_t query_heads,
                                                                                                   uint64_t key_value_heads, uint64_t length) {
    const uint64_t r = blockIdx.y;
    amd_rocm_base__zzprivate_attention_mix_tq<D, BITS>(residual + r * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(D), scores + r * query_heads * length, codes,
                                                       scales, query_heads, key_value_heads, length);
}
template <uint32_t D, uint32_t BITS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_slice_rows(float* scores, float* residual, const uint16_t* query,
                                                                                                             const uint8_t* codes,
                                                                                                             const uint16_t* scales, uint64_t query_heads,
                                                                                                             uint64_t key_value_heads, uint64_t length,
                                                                                                             uint64_t slices) {
    const uint64_t r = blockIdx.y;
    amd_rocm_base__zzprivate_attention_weights_tq_slice<D, BITS>(scores + r * query_heads * length, residual + r * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(D),
                                                                 query + r * query_heads * D, codes, scales, query_heads, key_value_heads, length, slices);
}
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_exp_tq_slice_rows(float* scores, float* residual, uint64_t query_heads,
                                                                                                         uint64_t length, uint64_t slices) {
    const uint64_t r = blockIdx.y;
    amd_rocm_base__zzprivate_attention_exp_tq_slice<D>(scores + r * query_heads * length, residual + r * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(D), query_heads,
                                                       length, slices);
}
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_total_tq_slice_rows(float* residual, uint64_t query_heads,
                                                                                                           uint64_t slices) {
    const uint64_t r = blockIdx.y;
    amd_rocm_base__zzprivate_attention_total_tq_slice<D>(residual + r * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(D), query_heads, slices);
}
template <uint32_t D, uint32_t BITS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_tq_slice_rows(float* scores, const uint8_t* codes,
                                                                                                         const uint16_t* scales, uint64_t query_heads,
                                                                                                         uint64_t key_value_heads, uint64_t length,
                                                                                                         uint64_t slices) {
    const uint64_t r = blockIdx.y;
    amd_rocm_base__zzprivate_attention_mix_tq_slice<D, BITS>(scores + r * query_heads * length, codes, scales, query_heads, key_value_heads, length, slices);
}
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_add_tq_slice_rows(float* residual, const float* scores,
                                                                                                         uint64_t query_heads, uint64_t length,
                                                                                                         uint64_t slices) {
    const uint64_t r = blockIdx.y;
    amd_rocm_base__zzprivate_attention_add_tq_slice<D>(residual + r * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(D), scores + r * query_heads * length, query_heads,
                                                       length, slices);
}
/* Where the one-row door's kernel takes the call, every row in one launch of it; else nn's, a row at a time. The rows'
 * queries are a row of heads apart, so each row's is on 4 bytes where the first's is. */
#define AMD_ROCM_BASE__ZZPRIVATE_ROWS_MOST 65535u          /* the grid's second dimension */
static void nn_amd_rocm_base__matrix__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                              uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (rows == 0u || rows > AMD_ROCM_BASE__ZZPRIVATE_ROWS_MOST || !amd_rocm_base__zzprivate_attention_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_base__matrix__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_weights_rows<128u>
                                          : (const void*)amd_rocm_base__zzprivate_attention_weights_rows<256u>;
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &residual, &query, &keys, &query_heads, &key_value_heads, &first, &rows };
    amd_rocm_base__zzpackage_launch_rows(kernel, "amd_rocm_base__zzprivate_attention_weights_rows", blocks, (uint32_t)rows,
                                         AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args);
}
static void nn_amd_rocm_base__matrix__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                                   uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (rows == 0u || rows > AMD_ROCM_BASE__ZZPRIVATE_ROWS_MOST || !amd_rocm_base__zzprivate_attention_fit(values, values, query_heads, key_value_heads, head_dimension)) {
        nn_base__matrix__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_mix_rows_residual<128u>
                                          : (const void*)amd_rocm_base__zzprivate_attention_mix_rows_residual<256u>;
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;   /* a block a head */
    void* args[] = { &residual, &scores, &values, &query_heads, &key_value_heads, &first, &rows };
    amd_rocm_base__zzpackage_launch_rows(kernel, "amd_rocm_base__zzprivate_attention_mix_rows_residual", blocks, (uint32_t)rows,
                                         AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args);
}
static void nn_amd_rocm_base__matrix__attention_weights_tq(float* scores, float* residual, const uint16_t* query, const uint8_t* codes,
                                                                 const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                 uint64_t length, uint64_t d, uint64_t rows) {
    if (rows == 0u || rows > AMD_ROCM_BASE__ZZPRIVATE_ROWS_MOST || !amd_rocm_base__zzprivate_attention_tq_fit(codes, query_heads, key_value_heads, head_dimension, d)) {
        nn_base__matrix__attention_weights_tq(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows);
        return;
    }
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, n = (uint32_t)rows;
    const bool wide = head_dimension == 256u, four = d == 4u;
    /* the one-row door's slices: the same count from the same shapes */
    const void* one_row_sliced = !wide ? (four ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_128_4
                                               : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_128_8)
                                       : (four ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_256_4
                                               : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_256_8);
    uint64_t slices = amd_rocm_base__zzprivate_tq_slices(one_row_sliced, query_heads, head_dimension, length);
    if (slices > 1u) {
        const void* sliced = !wide ? (four ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_rows<128u, 4u>
                                           : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_rows<128u, 8u>)
                                   : (four ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_rows<256u, 4u>
                                           : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_rows<256u, 8u>);
        const uint64_t want = query_heads * slices;
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &scores, &residual, &query, &codes, &scales, &query_heads, &key_value_heads, &length, &slices };
        amd_rocm_base__zzpackage_launch_rows(sliced, "amd_rocm_base__zzprivate_attention_weights_tq_slice_rows", blocks, n, lanes, args);
        void* eargs[] = { &scores, &residual, &query_heads, &length, &slices };
        amd_rocm_base__zzpackage_launch_rows(!wide ? (const void*)amd_rocm_base__zzprivate_attention_exp_tq_slice_rows<128u>
                                                   : (const void*)amd_rocm_base__zzprivate_attention_exp_tq_slice_rows<256u>,
                                             "amd_rocm_base__zzprivate_attention_exp_tq_slice_rows", blocks, n, lanes, eargs);
        void* targs[] = { &residual, &query_heads, &slices };
        amd_rocm_base__zzpackage_launch_rows(!wide ? (const void*)amd_rocm_base__zzprivate_attention_total_tq_slice_rows<128u>
                                                   : (const void*)amd_rocm_base__zzprivate_attention_total_tq_slice_rows<256u>,
                                             "amd_rocm_base__zzprivate_attention_total_tq_slice_rows", (uint32_t)((query_heads + lanes - 1u) / lanes), n,
                                             lanes, targs);
        return;
    }
    const void* kernel = !wide ? (four ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_rows<128u, 4u>
                                       : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_rows<128u, 8u>)
                               : (four ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_rows<256u, 4u>
                                       : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_rows<256u, 8u>);
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &residual, &query, &codes, &scales, &query_heads, &key_value_heads, &length };
    amd_rocm_base__zzpackage_launch_rows(kernel, "amd_rocm_base__zzprivate_attention_weights_tq_rows", blocks, n, lanes, args);
}
static void nn_amd_rocm_base__matrix__attention_residual_mix_tq(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                                      uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                      uint64_t d, uint64_t rows) {
    if (rows == 0u || rows > AMD_ROCM_BASE__ZZPRIVATE_ROWS_MOST || !amd_rocm_base__zzprivate_attention_tq_fit(codes, query_heads, key_value_heads, head_dimension, d)) {
        nn_base__matrix__attention_residual_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows);
        return;
    }
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, n = (uint32_t)rows;
    const bool wide = head_dimension == 256u, four = d == 4u;
    /* the weights' slices — the same count from the same shapes, so the slices the weights kept their numbers by */
    const void* weighed = !wide ? (four ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_128_4
                                        : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_128_8)
                                : (four ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_256_4
                                        : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_slice_256_8);
    uint64_t slices = amd_rocm_base__zzprivate_tq_slices(weighed, query_heads, head_dimension, length);
    if (slices > 1u) {
        float* scratch = (float*)scores;                   /* the weights, the door's after it reads them (▶ nn's contract) */
        const void* sliced = !wide ? (four ? (const void*)amd_rocm_base__zzprivate_attention_mix_tq_slice_rows<128u, 4u>
                                           : (const void*)amd_rocm_base__zzprivate_attention_mix_tq_slice_rows<128u, 8u>)
                                   : (four ? (const void*)amd_rocm_base__zzprivate_attention_mix_tq_slice_rows<256u, 4u>
                                           : (const void*)amd_rocm_base__zzprivate_attention_mix_tq_slice_rows<256u, 8u>);
        const uint64_t want = query_heads * slices;
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &scratch, &codes, &scales, &query_heads, &key_value_heads, &length, &slices };
        amd_rocm_base__zzpackage_launch_rows(sliced, "amd_rocm_base__zzprivate_attention_mix_tq_slice_rows", blocks, n, lanes, args);
        const uint32_t heads = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
        void* aargs[] = { &residual, &scores, &query_heads, &length, &slices };
        amd_rocm_base__zzpackage_launch_rows(!wide ? (const void*)amd_rocm_base__zzprivate_attention_add_tq_slice_rows<128u>
                                                   : (const void*)amd_rocm_base__zzprivate_attention_add_tq_slice_rows<256u>,
                                             "amd_rocm_base__zzprivate_attention_add_tq_slice_rows", heads, n, lanes, aargs);
        return;
    }
    const void* kernel = !wide ? (four ? (const void*)amd_rocm_base__zzprivate_attention_mix_tq_rows<128u, 4u>
                                       : (const void*)amd_rocm_base__zzprivate_attention_mix_tq_rows<128u, 8u>)
                               : (four ? (const void*)amd_rocm_base__zzprivate_attention_mix_tq_rows<256u, 4u>
                                       : (const void*)amd_rocm_base__zzprivate_attention_mix_tq_rows<256u, 8u>);
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &residual, &scores, &codes, &scales, &query_heads, &key_value_heads, &length };
    amd_rocm_base__zzpackage_launch_rows(kernel, "amd_rocm_base__zzprivate_attention_mix_tq_rows", blocks, n, lanes, args);
}
#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_ATTENTION_CUH */
