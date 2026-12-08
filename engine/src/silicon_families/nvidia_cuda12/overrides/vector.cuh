#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_VECTOR_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_VECTOR_CUH
/* ══ vector's DOOR, RUN FASTER — nvidia_cuda12 ════════════════════════════════════════════════════════════════════════
 * nn's vector doors (`nn/cpu/opcodes/vector__abi.cuh`), where this family covers them: a sampler's top k over a vocabulary, a
 * router's few, a scored router's, and the sum of a tensor-parallel group's parts. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ⭐ THE `k` LARGEST OF A LONG VECTOR — a vocabulary's logits, for a sampler — amd_rocm6_wave64's, on this family's lanes.
 *   nn's `k` rounds each read every value: 20 rounds over 248,320 logits are 20 passes over half a megabyte, on one block.
 *   Here two passes do it, each read as `argmax` reads, sixteen bytes a lane with `DEPTH` reads in flight. Every value is
 *   a WORD that orders as nn's rounds pick — its high half the value's order (the two zeros one), its low half the index
 *   taken from all ones, so of equal values the first is the larger word; a NaN is 0 — and the words are distinct.
 *   ① each lane's first largest, as `argmax` finds it — a read's largest is three packed half maxima (`__hmax2`, which
 *     passes over a NaN) and one more; the `k`-th largest of those 256 words is a BAR the `k`-th pick reaches — the `k`
 *     lanes' words at or above it are `k` distinct values' words;
 *   ② every word at or above the bar, into shared memory. Ties do not crowd it: of equal values only the indices up to
 *     the bar's reach it.
 *   Each held word's place is then the count of held words above it, and the first `k` places are nn's `k` rounds'
 *   picks, in its order. Each weight is nn's expression over a sum added in the rounds' order, as nn's is, so the
 *   indices and the weights are nn's to the bit (a zero comes back +0, which the weights read only as a difference).
 *   ⛳ MORE THAN `HELD` WORDS AT THE BAR — fewer than `k` lanes holding any valid value, and many valid values among
 *   them — and the block runs nn's own rounds instead, so the answer never depends on the input, only the time.
 *   ⛳ ONE BLOCK, WAITING FOR ITSELF: the lanes' words, the bar, the held words, the picks' values. No other block. */
#define NVIDIA_CUDA12__ZZPRIVATE_TOP_K_SHORT  1024u    /* up to this many values, one warp's: a router's few */
#define NVIDIA_CUDA12__ZZPRIVATE_TOP_K_HELD   1024u    /* words the block holds at or above the bar */
#define NVIDIA_CUDA12__ZZPRIVATE_TOP_K_DEPTH  16u      /* reads of sixteen bytes a lane has in flight */
#define NVIDIA_CUDA12__ZZPRIVATE_TOP_K_BOUNDS __launch_bounds__(256)
/* A half's word: its order above, the index taken from all ones below; 0 for a NaN, which no round takes. */
static __device__ inline uint64_t nvidia_cuda12__zzprivate_top_k_word(uint32_t h, uint32_t i) {
    const uint32_t z = (h & 0x7FFFu) == 0u ? 0u : h;
    const uint32_t order = (z & 0x8000u) != 0u ? (~z & 0xFFFFu) : (z | 0x8000u);
    return (h & 0x7FFFu) > 0x7C00u ? 0ull : ((uint64_t)order << 32) | (uint64_t)(0xFFFFFFFFu - i);
}
/* A word's value. */
static __device__ inline float nvidia_cuda12__zzprivate_top_k_value(uint64_t word) {
    const uint32_t order = (uint32_t)(word >> 32);
    return nn__silicon__half_to_float((uint16_t)((order & 0x8000u) != 0u ? (order & 0x7FFFu) : (~order & 0xFFFFu)));
}
static __device__ inline __half2 nvidia_cuda12__zzprivate_top_k_h2(uint32_t weight) {
    __half2 h;
    *(uint32_t*)(void*)&h = weight;
    return h;
}
/* The largest of a read's eight halves — a max passes over a NaN and leaves one only when all eight are. */
static __device__ inline float nvidia_cuda12__zzprivate_top_k_most(uint4 query) {
    const __half2 m = __hmax2(__hmax2(nvidia_cuda12__zzprivate_top_k_h2(query.x), nvidia_cuda12__zzprivate_top_k_h2(query.y)),
                              __hmax2(nvidia_cuda12__zzprivate_top_k_h2(query.z), nvidia_cuda12__zzprivate_top_k_h2(query.w)));
    return fmaxf(__low2float(m), __high2float(m));
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_TOP_K_BOUNDS void nvidia_cuda12__zzprivate_top_k_long(uint64_t* values, uint64_t stride,
                                                                                                 uint16_t* weights, const uint16_t* x,
                                                                                                 uint64_t length, uint64_t k) {
    const uint32_t DEPTH = NVIDIA_CUDA12__ZZPRIVATE_TOP_K_DEPTH, HELD = NVIDIA_CUDA12__ZZPRIVATE_TOP_K_HELD;
    __shared__ uint64_t lane_word[NN__SILICON__LANES_MAX];
    __shared__ uint64_t held[NVIDIA_CUDA12__ZZPRIVATE_TOP_K_HELD];
    __shared__ float    picked[NN__VECTOR__TOP_K_MAX];
    __shared__ uint64_t bar;
    __shared__ uint32_t count;
    const uint32_t t = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint32_t groups = (uint32_t)(length / 8u);                          /* length is under 2^24 here */
    const uint4* xg = (const uint4*)(const void*)x;
    /* ① the lane's first largest: its first group holding its largest, as argmax keeps it, then that group's first half */
    uint32_t best_g = groups;
    float best_v = -NN__KERNELS__INFINITY;
    for (uint32_t g0 = t; g0 < groups; g0 += DEPTH * lanes) {
        uint4 q[NVIDIA_CUDA12__ZZPRIVATE_TOP_K_DEPTH];
#pragma unroll
        for (uint32_t d = 0u; d < DEPTH; ++d) { const uint32_t g = g0 + d * lanes; q[d] = xg[g < groups ? g : g0]; }
#pragma unroll
        for (uint32_t d = 0u; d < DEPTH; ++d) {
            const uint32_t g = g0 + d * lanes;
            const float most = nvidia_cuda12__zzprivate_top_k_most(q[d]);
            const bool take = g < groups && ((most > best_v) | ((best_g == groups) & (most == most)));
            best_v = take ? most : best_v;
            best_g = take ? g : best_g;
        }
    }
    uint64_t mine = 0ull;
    if (best_g != groups) {
        const uint4 q = xg[best_g];
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint64_t word = nvidia_cuda12__zzprivate_top_k_word((w[e / 2u] >> (16u * (e % 2u))) & 0xFFFFu, 8u * best_g + e);
            mine = word > mine ? word : mine;
        }
    }
    for (uint32_t i = 8u * groups + t; i < (uint32_t)length; i += lanes) {   /* the last few, past the whole groups */
        const uint64_t word = nvidia_cuda12__zzprivate_top_k_word(x[i], i);
        mine = word > mine ? word : mine;
    }
    lane_word[t] = mine;
    if (t == 0u) { count = 0u; bar = 0ull; }
    __syncthreads();
    /* the bar: the `k`-th largest of the lanes' words — distinct, so exactly one lane has `k - 1` above it — or 0, every
     * valid value, where fewer than `k` lanes hold one */
    uint32_t above = 0u;
    for (uint32_t j = 0u; j < lanes; ++j) above += lane_word[j] > mine ? 1u : 0u;
    if (mine != 0ull && above == (uint32_t)k - 1u) bar = mine;
    __syncthreads();
    const uint64_t floor_word = bar;
    const float floor_v = floor_word != 0ull ? nvidia_cuda12__zzprivate_top_k_value(floor_word) : -NN__KERNELS__INFINITY;
    /* ② every word at or above the bar: a group whose largest is below the bar's value is passed at once; the few others
     *   are read again, from the cache, a half at a time */
    for (uint32_t g0 = t; g0 < groups; g0 += DEPTH * lanes) {
        uint4 q[NVIDIA_CUDA12__ZZPRIVATE_TOP_K_DEPTH];
#pragma unroll
        for (uint32_t d = 0u; d < DEPTH; ++d) { const uint32_t g = g0 + d * lanes; q[d] = xg[g < groups ? g : g0]; }
        uint32_t near = 0u;
#pragma unroll
        for (uint32_t d = 0u; d < DEPTH; ++d)
            near |= (g0 + d * lanes < groups && nvidia_cuda12__zzprivate_top_k_most(q[d]) >= floor_v ? 1u : 0u) << d;
        while (near != 0u) {
            const uint32_t g = g0 + (uint32_t)(__ffs((int)near) - 1) * lanes;
            near &= near - 1u;
            const uint4 r = xg[g];
            const uint32_t w[4] = { r.x, r.y, r.z, r.w };
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint64_t word = nvidia_cuda12__zzprivate_top_k_word((w[e / 2u] >> (16u * (e % 2u))) & 0xFFFFu, 8u * g + e);
                if (word == 0ull || word < floor_word) continue;
                const uint32_t at = atomicAdd(&count, 1u);
                if (at < HELD) held[at] = word;
            }
        }
    }
    for (uint32_t i = 8u * groups + t; i < (uint32_t)length; i += lanes) {
        const uint64_t word = nvidia_cuda12__zzprivate_top_k_word(x[i], i);
        if (word == 0ull || word < floor_word) continue;
        const uint32_t at = atomicAdd(&count, 1u);
        if (at < HELD) held[at] = word;
    }
    __syncthreads();
    const uint32_t c = count;
    if (c > HELD) {                                                      /* the same on every lane: nn's rounds */
        nn_base__vector__top_k_body(values, stride, weights, x, length, k);
        return;
    }
    /* each held word's place among them; the first `k` places are the picks */
    for (uint32_t j = t; j < c; j += lanes) {
        const uint64_t word = held[j];
        uint32_t place = 0u;
        for (uint32_t q = 0u; q < c; ++q) place += held[q] > word ? 1u : 0u;
        if (place < (uint32_t)k) {
            values[place * stride] = (uint64_t)(0xFFFFFFFFu - (uint32_t)word);
            picked[place] = nvidia_cuda12__zzprivate_top_k_value(word);
        }
    }
    for (uint32_t r = c + t; r < (uint32_t)k; r += lanes) {              /* fewer valid values than picks: nn's none */
        values[r * stride] = length;
        picked[r] = -NN__KERNELS__INFINITY;
    }
    __syncthreads();
    if (t < (uint32_t)k) {
        float sum = 0.0f;
        for (uint32_t r = 0u; r < (uint32_t)k; ++r) sum += nn__silicon__expf(picked[r] - picked[0]);
        unsigned int unreported = 0u;                                    /* nn's top_k raises no overflow either */
        weights[t] = nn_base__half__from_float(nn__silicon__expf(picked[t] - picked[0]) / sum, &unreported);
    }
}
/* ⭐ THE SCORED ROUTER IN ONE WARP — nn's `top_k_scored`: the `k` experts whose score + bias is largest (the score the
 *   logit, its sigmoid or its √softplus), weighed by their scores alone, normalised to one (+1e-20) and scaled. nn's body is
 *   `k` rounds of a block's two folds, each round making every score again. Here a lane scores its `HELD` logits once and
 *   keeps each as one word that orders the way nn's rounds pick, as the top k's words above — its high half the float's
 *   order (the two zeros one), its low half all ones less the index, a NaN 0, which no round takes — and a round is one
 *   max over the lane's words and five shuffles: a largest needs no order, so the picks are nn's. Each pick's weight is
 *   nn's expression, on the lane numbered by its round, over a sum added in the rounds' order, so the weights are nn's to
 *   the bit. Up to 32 · 32 experts and `NN__VECTOR__ROUTER_K_MAX` picks (▶ the door). */
static __device__ inline float nvidia_cuda12__zzprivate_score(float values, uint64_t score) {   /* nn's `zzprivate_score` */
    if (score == NN__VECTOR__SCORE_SIGMOID) return 1.0f / (1.0f + nn__silicon__expf(-values));
    if (score == NN__VECTOR__SCORE_SQRT_SOFTPLUS) return nn__silicon__sqrtf(values > 20.0f ? values : nn__silicon__logf(1.0f + nn__silicon__expf(values)));
    return values;
}
template <uint32_t HELD>
static __device__ inline void nvidia_cuda12__zzprivate_top_k_scored_warp(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                          const uint16_t* x, const uint16_t* bias, uint64_t length,
                                                                          uint64_t k, float scale, uint64_t score) {
    const uint32_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP, lane = (uint32_t)nn__silicon__lane();
    uint64_t key[HELD];
#pragma unroll
    for (uint32_t j = 0u; j < HELD; ++j) {
        const uint32_t i = lane + j * W;
        const float v = i < length ? nvidia_cuda12__zzprivate_score(nn__silicon__half_to_float(x[i]), score) + nn__silicon__half_to_float(bias[i])
                              : __int_as_float(0x7FC00000);
        const uint32_t u = v == 0.0f ? 0u : (uint32_t)__float_as_int(v);   /* -0 as +0 */
        const uint32_t order = (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
        key[j] = v != v ? 0ull : ((uint64_t)order << 32) | (uint64_t)(0xFFFFFFFFu - i);
    }
    uint64_t mine_i = length;                                                 /* lane `r` keeps round `r`'s pick */
    for (uint32_t r = 0u; r < (uint32_t)k; ++r) {
        uint64_t best = 0ull;
#pragma unroll
        for (uint32_t j = 0u; j < HELD; ++j) best = key[j] > best ? key[j] : best;
#pragma unroll
        for (uint32_t off = 1u; off < W; off <<= 1) {
            const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, best, (int)off);
            best = other > best ? other : best;
        }
#pragma unroll
        for (uint32_t j = 0u; j < HELD; ++j) key[j] = key[j] == best ? 0ull : key[j];    /* taken: a word names one item */
        if (lane == r) mine_i = best != 0ull ? (uint64_t)(0xFFFFFFFFu - (uint32_t)best) : length;
    }
    const float mine_s = lane < k && mine_i < length ? nvidia_cuda12__zzprivate_score(nn__silicon__half_to_float(x[mine_i]), score) : 0.0f;
    float sum = 0.0f;
    for (uint32_t r = 0u; r < (uint32_t)k; ++r) sum += __shfl_sync(0xFFFFFFFFu, mine_s, (int)r);
    if (lane < k) {
        values[lane * stride] = mine_i;
        unsigned int unreported = 0u;                                    /* nn's scored router raises no overflow either */
        weights[lane] = nn_base__half__from_float(mine_s / (sum + 1e-20f) * scale, &unreported);
    }
}
#define NVIDIA_CUDA12__ZZPRIVATE_SCORED_BOUNDS __launch_bounds__(NVIDIA_CUDA12__ZZPACKAGE_WARP)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_SCORED_BOUNDS void nvidia_cuda12__zzprivate_top_k_scored_8(uint64_t* values, uint64_t stride,
    uint16_t* weights, const uint16_t* x, const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score) {
    nvidia_cuda12__zzprivate_top_k_scored_warp<8u>(values, stride, weights, x, bias, length, k, scale, score);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_SCORED_BOUNDS void nvidia_cuda12__zzprivate_top_k_scored_16(uint64_t* values, uint64_t stride,
    uint16_t* weights, const uint16_t* x, const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score) {
    nvidia_cuda12__zzprivate_top_k_scored_warp<16u>(values, stride, weights, x, bias, length, k, scale, score);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_SCORED_BOUNDS void nvidia_cuda12__zzprivate_top_k_scored_32(uint64_t* values, uint64_t stride,
    uint16_t* weights, const uint16_t* x, const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score) {
    nvidia_cuda12__zzprivate_top_k_scored_warp<32u>(values, stride, weights, x, bias, length, k, scale, score);
}

/* ⭐ THE `k` LARGEST OF A ROUTER'S FEW IN ONE WARP — nn's `top_k` over up to `TOP_K_SHORT` values (a router's logits,
 *   the 35B's 256 a layer at every position) is `k` rounds of a block's two folds. Here one warp holds them all, `HELD` a
 *   lane in registers, each as one word that orders the way nn's rounds pick, as amd_rocm6_wave64's wave does: its high
 *   half the value's order — the two zeros one — and its low half 0xFFFF less its index, so of equal values the first is
 *   the larger word; a NaN is 0, which no round takes. A round is one integer max over the lane's words and five shuffles,
 *   and it picks what nn's round picks: the first index of the largest value left. Each pick's weight is nn's expression,
 *   on the lane numbered by its round, over a sum added in the rounds' order, as nn's is; a pick's value is read back from
 *   its word, so a zero comes back +0, which the weights read only as a difference `v - v0` — so the indices and the
 *   weights are nn's to the bit. Up to 32 picks, one a lane (▶ the door). No barrier: one warp. */
template <uint32_t HELD>
static __device__ inline void nvidia_cuda12__zzprivate_top_k_warp(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                   const uint16_t* x, uint64_t length, uint64_t k) {
    const uint32_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP, lane = (uint32_t)nn__silicon__lane();
    uint32_t key[HELD];
#pragma unroll
    for (uint32_t j = 0u; j < HELD; ++j) {
        const uint32_t i = lane + j * W;
        const uint32_t h = i < length ? (uint32_t)x[i] : 0x7E00u;              /* past `length`, as a NaN */
        const uint32_t z = (h & 0x7FFFu) == 0u ? 0u : h;                  /* -0 as +0 */
        const uint32_t order = (z & 0x8000u) != 0u ? (~z & 0xFFFFu) : (z | 0x8000u);
        key[j] = (h & 0x7FFFu) > 0x7C00u ? 0u : (order << 16) | (0xFFFFu - i);
    }
    float mine_v = -NN__KERNELS__INFINITY, v0 = -NN__KERNELS__INFINITY;  /* lane `r` keeps round `r`'s pick */
    uint64_t mine_i = length;
    for (uint32_t r = 0u; r < (uint32_t)k; ++r) {
        uint32_t best = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < HELD; ++j) best = key[j] > best ? key[j] : best;
#pragma unroll
        for (uint32_t off = 1u; off < W; off <<= 1) {
            const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, best, (int)off);
            best = other > best ? other : best;
        }
#pragma unroll
        for (uint32_t j = 0u; j < HELD; ++j) key[j] = key[j] == best ? 0u : key[j];    /* taken: a word names one item */
        const uint32_t order = best >> 16;
        const uint32_t h = (order & 0x8000u) != 0u ? (order & 0x7FFFu) : (~order & 0xFFFFu);
        const float v = best != 0u ? nn__silicon__half_to_float((uint16_t)h) : -NN__KERNELS__INFINITY;
        if (r == 0u) v0 = v;
        if (lane == r) { mine_v = v; mine_i = best != 0u ? (uint64_t)(0xFFFFu - (best & 0xFFFFu)) : length; }
    }
    const float e = nn__silicon__expf(mine_v - v0);
    float sum = 0.0f;
    for (uint32_t r = 0u; r < (uint32_t)k; ++r) sum += __shfl_sync(0xFFFFFFFFu, e, (int)r);
    if (lane < k) {
        values[lane * stride] = mine_i;
        unsigned int unreported = 0u;                                    /* nn's top_k raises no overflow either */
        weights[lane] = nn_base__half__from_float(e / sum, &unreported);
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_SCORED_BOUNDS void nvidia_cuda12__zzprivate_top_k_8(uint64_t* values, uint64_t stride,
    uint16_t* weights, const uint16_t* x, uint64_t length, uint64_t k) {
    nvidia_cuda12__zzprivate_top_k_warp<8u>(values, stride, weights, x, length, k);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_SCORED_BOUNDS void nvidia_cuda12__zzprivate_top_k_16(uint64_t* values, uint64_t stride,
    uint16_t* weights, const uint16_t* x, uint64_t length, uint64_t k) {
    nvidia_cuda12__zzprivate_top_k_warp<16u>(values, stride, weights, x, length, k);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_SCORED_BOUNDS void nvidia_cuda12__zzprivate_top_k_32(uint64_t* values, uint64_t stride,
    uint16_t* weights, const uint16_t* x, uint64_t length, uint64_t k) {
    nvidia_cuda12__zzprivate_top_k_warp<32u>(values, stride, weights, x, length, k);
}

/* ⭐ A TENSOR-PARALLEL GROUP'S PARTS ADDED — nn's `nn__vector__sum`: `count` vectors of halves, an address possibly another
 *   device's memory, added in the order given in float and rounded once. nn's body reads a half of each part at a time, a
 *   read across the bus waited on before the next. Here a lane takes eight halves, sixteen bytes a read, every part's read
 *   in flight before the first is added: the same additions in the same order, so nn's bits and nn's fault word
 *   (amd_rocm6_wave64's, on this family's lanes). `n` whole groups of eight and every address on sixteen bytes (▶ the
 *   door). */
#define NVIDIA_CUDA12__ZZPRIVATE_SUM_BOUNDS __launch_bounds__(NN__SILICON__LANES_MAX)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_SUM_BOUNDS void nvidia_cuda12__zzprivate_sum(uint16_t* out, nn__vector_parts parts, uint64_t length,
                                                                                            unsigned int* overflowed) {
    const uint64_t groups = length / 8u;
    for (uint64_t g = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); g < groups;
         g += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        uint4 q[NN__VECTOR_PARTS__MAX];
#pragma unroll
        for (uint32_t k = 0u; k < NN__VECTOR_PARTS__MAX; ++k)
            if (k < parts.count) q[k] = ((const uint4*)(uintptr_t)parts.at[k])[g];
        float s[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (uint32_t k = 0u; k < NN__VECTOR_PARTS__MAX; ++k) {
            if (k >= parts.count) continue;
            const uint32_t words[4] = { q[k].x, q[k].y, q[k].z, q[k].w };
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                s[2u * e]      += nn__silicon__half_to_float((uint16_t)(words[e] & 0xFFFFu));
                s[2u * e + 1u] += nn__silicon__half_to_float((uint16_t)(words[e] >> 16));
            }
        }
        uint32_t o[4];
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e)
            o[e] = (uint32_t)nn_base__half__from_float(s[2u * e], overflowed) | ((uint32_t)nn_base__half__from_float(s[2u * e + 1u], overflowed) << 16);
        ((uint4*)(void*)out)[g] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

/* Up to `TOP_K_SHORT` values and one to 32 picks in one warp; more values with `x` on sixteen bytes and one to
 * `NN__VECTOR__TOP_K_MAX` picks in one block; each pick its own word (`stride` not 0); anything else is nn's. */
static void nn_nvidia_cuda12__vector__top_k(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, uint64_t length,
                                                 uint64_t k) {
    const uint64_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    if (length != 0u && length <= NVIDIA_CUDA12__ZZPRIVATE_TOP_K_SHORT && k != 0u && k <= W && stride != 0u) {
        const void* kernel = length <= 8u * W ? (const void*)nvidia_cuda12__zzprivate_top_k_8
                           : length <= 16u * W ? (const void*)nvidia_cuda12__zzprivate_top_k_16 : (const void*)nvidia_cuda12__zzprivate_top_k_32;
        void* args[] = { &values, &stride, &weights, &x, &length, &k };
        const size_t sizes[] = { sizeof values, sizeof stride, sizeof weights, sizeof x, sizeof length, sizeof k };
        nn__silicon__launch(kernel, "nvidia_cuda12__zzprivate_top_k", 1u, NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 6u);
        return;
    }
    if (length <= NVIDIA_CUDA12__ZZPRIVATE_TOP_K_SHORT || length > NN__KERNELS__INDEX_EXACT || k == 0u || k > NN__VECTOR__TOP_K_MAX
     || stride == 0u || ((uint64_t)(uintptr_t)x) % 16u != 0u) {
        nn_base__vector__top_k(values, stride, weights, x, length, k);
        return;
    }
    void* args[] = { &values, &stride, &weights, &x, &length, &k };
    const size_t sizes[] = { sizeof values, sizeof stride, sizeof weights, sizeof x, sizeof length, sizeof k };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_top_k_long, "nvidia_cuda12__zzprivate_top_k_long", 1u,
                        NN__SILICON__LANES_MAX, args, sizes, 6u);
}

/* Up to 32 · 32 experts in one warp, one to `NN__VECTOR__ROUTER_K_MAX` picks, each its own word (`stride` not 0); anything
 * else is nn's. */
static void nn_nvidia_cuda12__vector__top_k_scored(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x,
                                                        const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score) {
    const uint64_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    if (length == 0u || length > 32u * W || k == 0u || k > NN__VECTOR__ROUTER_K_MAX || stride == 0u) {
        nn_base__vector__top_k_scored(values, stride, weights, x, bias, length, k, scale, score);
        return;
    }
    const void* kernel = length <= 8u * W ? (const void*)nvidia_cuda12__zzprivate_top_k_scored_8
                       : length <= 16u * W ? (const void*)nvidia_cuda12__zzprivate_top_k_scored_16 : (const void*)nvidia_cuda12__zzprivate_top_k_scored_32;
    void* args[] = { &values, &stride, &weights, &x, &bias, &length, &k, &scale, &score };
    const size_t sizes[] = { sizeof values, sizeof stride, sizeof weights, sizeof x, sizeof bias, sizeof length, sizeof k, sizeof scale,
                             sizeof score };
    nn__silicon__launch(kernel, "nvidia_cuda12__zzprivate_top_k_scored", 1u, (uint32_t)W, args, sizes, 9u);
}

/* ⭐ THE BIASED ROUTER IS THE SCORED ONE WITH ITS SIGMOID — nn's `top_k_biased` and `top_k_scored` at
 *   `NN__VECTOR__SCORE_SIGMOID` make the same picks and weights (amd_rocm_base answers it so, node03's ecf96bc4); Inkling
 *   2's router was nn's body, 11.8 µs a call (nsys on the 5060 Ti). The scored kernel's fit; anything else is nn's. */
static void nn_nvidia_cuda12__vector__top_k_biased(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x,
                                                        const uint16_t* bias, uint64_t length, uint64_t k, float scale) {
    if (length == 0u || length > 32u * NVIDIA_CUDA12__ZZPACKAGE_WARP || k == 0u || k > NN__VECTOR__ROUTER_K_MAX || stride == 0u) {
        nn_base__vector__top_k_biased(values, stride, weights, x, bias, length, k, scale);
        return;
    }
    nn_nvidia_cuda12__vector__top_k_scored(values, stride, weights, x, bias, length, k, scale, NN__VECTOR__SCORE_SIGMOID);
}

static void nn_nvidia_cuda12__vector__sum(uint16_t* out, nn__vector_parts parts, uint64_t length, unsigned int* overflowed) {
    bool fit = length != 0u && length % 8u == 0u && parts.count != 0u && parts.count <= NN__VECTOR_PARTS__MAX && ((uint64_t)(uintptr_t)out) % 16u == 0u;
    for (uint64_t k = 0u; fit && k < parts.count; ++k) fit = parts.at[k] % 16u == 0u;
    if (!fit) {
        nn_base__vector__sum(out, parts, length, overflowed);
        return;
    }
    const uint64_t want = (length / 8u + NN__SILICON__LANES_MAX - 1u) / NN__SILICON__LANES_MAX;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &parts, &length, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof parts, sizeof length, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_sum, "nvidia_cuda12__zzprivate_sum", blocks, NN__SILICON__LANES_MAX, args, sizes, 4u);
}

/* ⭐ THE REPETITION PENALTY WITH ITS IDS IN SHARED MEMORY — amd_rocm6_wave64's: nn's body asks each id whether an earlier
 *   lane holds it by reading the earlier ids again, and where they are the program's nodes, registered with the card, each
 *   of those reads crosses the bus. Here the block reads each id once, into shared memory, waits, and asks there. The same
 *   ids are penalised, once each, as nn's are. Up to `PENALIZE_HELD` ids, one block; more are nn's.
 * ⛳ THE BARRIER: the one wait after the ids are staged, every lane of the block reaching it — the category of the row
 *   kernels' staging (`penalize`, `scripts/claim_rules/no_rendezvous.py`). */
#define NVIDIA_CUDA12__ZZPRIVATE_PENALIZE_HELD 2048u
#define NVIDIA_CUDA12__ZZPRIVATE_PENALIZE_BOUNDS __launch_bounds__(NN__SILICON__LANES_MAX)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_PENALIZE_BOUNDS void nvidia_cuda12__zzprivate_penalize(uint16_t* values, uint64_t length, const uint64_t* ids,
                                                                                                     uint64_t stride, uint64_t count, float penalty,
                                                                                                     unsigned int* overflowed) {
    __shared__ uint64_t held[NVIDIA_CUDA12__ZZPRIVATE_PENALIZE_HELD];
    const uint32_t t = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    for (uint32_t j = t; j < (uint32_t)count; j += lanes) held[j] = ids[j * stride];
    __syncthreads();
    for (uint32_t j = t; j < (uint32_t)count; j += lanes) {
        const uint64_t id = held[j];
        bool again = id >= length;
        for (uint32_t q = 0u; q < j; ++q) again |= held[q] == id;        /* no early exit: the reads are independent */
        if (again) continue;
        const float v = nn__silicon__half_to_float(values[id]);
        values[id] = nn_base__half__from_float(v > 0.0f ? v / penalty : v * penalty, overflowed);
    }
}
static void nn_nvidia_cuda12__vector__penalize(uint16_t* values, uint64_t length, const uint64_t* ids, uint64_t stride, uint64_t count,
                                                    float penalty, unsigned int* overflowed) {
    if (count == 0u || count > NVIDIA_CUDA12__ZZPRIVATE_PENALIZE_HELD) {
        nn_base__vector__penalize(values, length, ids, stride, count, penalty, overflowed);
        return;
    }
    void* args[] = { &values, &length, &ids, &stride, &count, &penalty, &overflowed };
    const size_t sizes[] = { sizeof values, sizeof length, sizeof ids, sizeof stride, sizeof count, sizeof penalty, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_penalize, "nvidia_cuda12__zzprivate_penalize", 1u,
                        NN__SILICON__LANES_MAX, args, sizes, 7u);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_VECTOR_CUH */
