#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_VECTOR_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_VECTOR_CUH
/* ══ vector's DOOR, RUN FASTER — amd_rocm_base ═════════════════════════════════════════════════════════════════════
 * nn's vector door (`nn/cpu/opcodes/vector__abi.cuh`), where this family covers it: the top k, a router's and a sampler's,
 * a scored router's and a biased one's, the sum of a tensor-parallel group's parts, and a sampler's repetition penalty. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ⭐ THE `k` LARGEST IN ONE WAVE — nn's `top_k` is `k` rounds of a block's two folds, each fold eight waits of 256 lanes,
 *   for 256 router logits. Here one wave holds them all, `HELD` a lane in registers, each as one word that orders the way
 *   nn's rounds pick: its high half the value's order — a zero's two signs made one, as they compare equal — and its low
 *   half 0xFFFF less its index, so of equal values the first is the larger word; a NaN is 0, which no round takes. A round
 *   is then one integer max over the lane's words and six shuffles, and it picks what nn's round picks: the first index of
 *   the largest value left. Each pick's weight is nn's expression, on the lane numbered by its round, over a sum added in
 *   the rounds' order, as nn's is. ⛳ A pick's value is read back from its word, so a zero comes back +0 where nn's fold may
 *   keep -0; the weights read the values only as differences `v - v0`, where a zero's sign changes nothing, so the indices
 *   and the weights are nn's to the bit. `MEASURED` (rocprof over the bench): 256 logits top 8, 29 -> 6.2 us; 512 top 10, 42 -> 7.5 us. Up to 1,024
 *   values, `HELD` a template count so a router of 256 holds four a lane; anything else is nn's. No barrier: one wave. */
#define AMD_ROCM_BASE__ZZPRIVATE_TOP_K_MOST 1024u     /* values a wave holds, sixteen a lane */
template <uint32_t HELD>
static __device__ inline void amd_rocm_base__zzprivate_top_k_wave(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                      const uint16_t* x, uint64_t length, uint64_t k) {
    const uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE, lane = (uint32_t)nn__silicon__lane();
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
        for (uint32_t off = 1u; off < W; off <<= 1) {
            const uint32_t other = (uint32_t)AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR((int)best, (int)off);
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
    for (uint32_t r = 0u; r < (uint32_t)k; ++r) sum += AMD_ROCM_BASE__ZZPACKAGE_SHFL(e, (int)r);
    if (lane < k) {
        values[lane * stride] = mine_i;
        unsigned int unreported = 0u;                                    /* nn's top_k raises no overflow either */
        weights[lane] = nn_base__half__from_float(e / sum, &unreported);
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_top_k_4(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                                              const uint16_t* x, uint64_t length, uint64_t k) {
    amd_rocm_base__zzprivate_top_k_wave<4u>(values, stride, weights, x, length, k);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_top_k_8(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                                              const uint16_t* x, uint64_t length, uint64_t k) {
    amd_rocm_base__zzprivate_top_k_wave<8u>(values, stride, weights, x, length, k);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_top_k_16(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                                               const uint16_t* x, uint64_t length, uint64_t k) {
    amd_rocm_base__zzprivate_top_k_wave<16u>(values, stride, weights, x, length, k);
}
/* ⭐ THE SCORED ROUTER IN ONE WAVE — nn's `top_k_scored`: the `k` experts whose score + bias is largest (the score the
 *   logit, its sigmoid or its √softplus), weighed by their scores alone, normalised to one (+1e-20) and scaled. nn's body
 *   is `k` rounds of a block's two folds, each round taking every score again — an exponential, a logarithm and a root
 *   per logit: `MEASURED` with rocprof on DeepSeek's layers on one card (node03), 28 us a call for 384 experts, top 6.
 *   Here a lane scores its `HELD` logits once and keeps each as one word that orders the way nn's rounds pick, as the
 *   top-k wave above does — its high half the float's order (the two zeros one), its low half all ones less the index, a
 *   NaN 0, which no round takes — and a round is one max over the lane's words and six shuffles. Each pick's weight is
 *   nn's expression, on the lane numbered by its round, over a sum added in the rounds' order, so the indices and the
 *   weights are nn's to the bit. Up to 1,024 experts and `NN__VECTOR__ROUTER_K_MAX` picks; anything else is nn's. */
static __device__ inline float amd_rocm_base__zzprivate_score(float values, uint64_t score) {   /* nn's `zzprivate_score` */
    if (score == NN__VECTOR__SCORE_SIGMOID) return 1.0f / (1.0f + nn__silicon__expf(-values));
    if (score == NN__VECTOR__SCORE_SQRT_SOFTPLUS) return nn__silicon__sqrtf(values > 20.0f ? values : nn__silicon__logf(1.0f + nn__silicon__expf(values)));
    return values;
}
template <uint32_t HELD>
static __device__ inline void amd_rocm_base__zzprivate_top_k_scored_wave(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                             const uint16_t* x, const uint16_t* bias, uint64_t length,
                                                                             uint64_t k, float scale, uint64_t score) {
    const uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE, lane = (uint32_t)nn__silicon__lane();
    uint64_t key[HELD];
#pragma unroll
    for (uint32_t j = 0u; j < HELD; ++j) {
        const uint32_t i = lane + j * W;
        const float v = i < length ? amd_rocm_base__zzprivate_score(nn__silicon__half_to_float(x[i]), score) + nn__silicon__half_to_float(bias[i])
                              : __builtin_nanf("");
        const uint32_t u = v == 0.0f ? 0u : __builtin_bit_cast(uint32_t, v);   /* -0 as +0 */
        const uint32_t order = (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
        key[j] = v != v ? 0ull : ((uint64_t)order << 32) | (uint64_t)(0xFFFFFFFFu - i);
    }
    uint64_t mine_i = length;                                                 /* lane `r` keeps round `r`'s pick */
    for (uint32_t r = 0u; r < (uint32_t)k; ++r) {
        uint64_t best = 0ull;
#pragma unroll
        for (uint32_t j = 0u; j < HELD; ++j) best = key[j] > best ? key[j] : best;
        for (uint32_t off = 1u; off < W; off <<= 1) {
            const uint32_t lo = (uint32_t)AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR((int)(uint32_t)best, (int)off);
            const uint32_t hi = (uint32_t)AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR((int)(uint32_t)(best >> 32), (int)off);
            const uint64_t other = ((uint64_t)hi << 32) | lo;
            best = other > best ? other : best;
        }
#pragma unroll
        for (uint32_t j = 0u; j < HELD; ++j) key[j] = key[j] == best ? 0ull : key[j];    /* taken: a word names one item */
        if (lane == r) mine_i = best != 0ull ? (uint64_t)(0xFFFFFFFFu - (uint32_t)best) : length;
    }
    const float mine_s = lane < k && mine_i < length ? amd_rocm_base__zzprivate_score(nn__silicon__half_to_float(x[mine_i]), score) : 0.0f;
    float sum = 0.0f;
    for (uint32_t r = 0u; r < (uint32_t)k; ++r) sum += AMD_ROCM_BASE__ZZPACKAGE_SHFL(mine_s, (int)r);
    if (lane < k) {
        values[lane * stride] = mine_i;
        unsigned int unreported = 0u;                                    /* nn's scored router raises no overflow either */
        weights[lane] = nn_base__half__from_float(mine_s / (sum + 1e-20f) * scale, &unreported);
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_top_k_scored_4(uint64_t* values, uint64_t stride,
    uint16_t* weights, const uint16_t* x, const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score) {
    amd_rocm_base__zzprivate_top_k_scored_wave<4u>(values, stride, weights, x, bias, length, k, scale, score);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_top_k_scored_8(uint64_t* values, uint64_t stride,
    uint16_t* weights, const uint16_t* x, const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score) {
    amd_rocm_base__zzprivate_top_k_scored_wave<8u>(values, stride, weights, x, bias, length, k, scale, score);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_top_k_scored_16(uint64_t* values, uint64_t stride,
    uint16_t* weights, const uint16_t* x, const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score) {
    amd_rocm_base__zzprivate_top_k_scored_wave<16u>(values, stride, weights, x, bias, length, k, scale, score);
}

/* ⭐ A TENSOR-PARALLEL GROUP'S PARTS ADDED — nn's `nn__vector__sum`: `count` vectors of halves, an address possibly another
 *   device's memory, added in the order given in float and rounded once. nn's body reads a half of each part at a time, a
 *   read across the bus waited on before the next: `MEASURED` with rocprof on DeepSeek's layers over four cards
 *   (node-01), ~20 us a call. Here a lane takes eight halves, sixteen bytes a read, every part's read in flight before
 *   the first is added: the same additions in the same order, so nn's bits and nn's fault word. A block a wave, so the
 *   reads spread over the compute units. `n` whole groups of eight and every address on sixteen bytes; anything else is
 *   nn's. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_sum(uint16_t* out, nn__vector_parts parts, uint64_t length,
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
            o[e] = (uint32_t)amd_rocm_base__zzpackage_to_half(s[2u * e], overflowed)
                 | ((uint32_t)amd_rocm_base__zzpackage_to_half(s[2u * e + 1u], overflowed) << 16);
        ((uint4*)(void*)out)[g] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

/* ⭐ THE `k` LARGEST OF A LONG VECTOR — a vocabulary's logits, for a sampler. nn's `k` rounds each read every value: 20
 *   rounds over 248,320 logits are 20 passes over half a megabyte, on one block. Here two passes do it, each read as
 *   `argmax` reads, sixteen bytes a lane with `DEPTH` reads in flight. Every value is a WORD that orders as nn's rounds
 *   pick — its high half the value's order (the two zeros one), its low half the index taken from all ones, so of equal
 *   values the first is the larger word; a NaN is 0 — and the words are distinct.
 *   ① each lane's first largest, as `argmax` finds it; the `k`-th largest of those 256 words is a BAR the `k`-th pick
 *     reaches — the `k` lanes' words at or above it are `k` distinct values' words;
 *   ② every word at or above the bar, into shared memory. Ties do not crowd it: of equal values only the indices up to
 *     the bar's reach it.
 *   Each held word's place is then the count of held words above it, and the first `k` places are nn's `k` rounds'
 *   picks, in its order. Each weight is nn's expression over a sum added in the rounds' order, as nn's is, so the
 *   indices and the weights are nn's to the bit (a zero comes back +0, which the weights read only as a difference, as
 *   the wave's above).
 *   ⛳ MORE THAN `HELD` WORDS AT THE BAR — fewer than `k` lanes holding any valid value, and many valid values among
 *   them — and the block runs nn's own rounds instead, so the answer never depends on the input, only the time.
 *   ⛳ ONE BLOCK, WAITING FOR ITSELF: the lanes' words, the bar, the held words, the picks' values. No other block. */
#define AMD_ROCM_BASE__ZZPRIVATE_TOP_K_HELD   1024u   /* words the block holds at or above the bar */
#define AMD_ROCM_BASE__ZZPRIVATE_TOP_K_DEPTH  16u     /* reads of sixteen bytes a lane has in flight */
/* A half's word: its order above, the index taken from all ones below; 0 for a NaN, which no round takes. */
static __device__ inline uint64_t amd_rocm_base__zzprivate_top_k_word(uint32_t h, uint32_t i) {
    const uint32_t z = (h & 0x7FFFu) == 0u ? 0u : h;
    const uint32_t order = (z & 0x8000u) != 0u ? (~z & 0xFFFFu) : (z | 0x8000u);
    return (h & 0x7FFFu) > 0x7C00u ? 0ull : ((uint64_t)order << 32) | (uint64_t)(0xFFFFFFFFu - i);
}
/* A word's value. */
static __device__ inline float amd_rocm_base__zzprivate_top_k_value(uint64_t word) {
    const uint32_t order = (uint32_t)(word >> 32);
    return nn__silicon__half_to_float((uint16_t)((order & 0x8000u) != 0u ? (order & 0x7FFFu) : (~order & 0xFFFFu)));
}
/* The largest of a read's eight halves — a max passes over a NaN and leaves one only when all eight are. */
static __device__ inline float amd_rocm_base__zzprivate_top_k_most(uint4 query) {
    const amd_rocm_base__half2 m = __builtin_elementwise_max(
        __builtin_elementwise_max(__builtin_bit_cast(amd_rocm_base__half2, query.x), __builtin_bit_cast(amd_rocm_base__half2, query.y)),
        __builtin_elementwise_max(__builtin_bit_cast(amd_rocm_base__half2, query.z), __builtin_bit_cast(amd_rocm_base__half2, query.w)));
    return fmaxf((float)m.x, (float)m.y);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_top_k_long(uint64_t* values, uint64_t stride,
                                                                                                uint16_t* weights, const uint16_t* x,
                                                                                                uint64_t length, uint64_t k) {
    const uint32_t DEPTH = AMD_ROCM_BASE__ZZPRIVATE_TOP_K_DEPTH, HELD = AMD_ROCM_BASE__ZZPRIVATE_TOP_K_HELD;
    __shared__ uint64_t lane_word[NN__SILICON__LANES_MAX];
    __shared__ uint64_t held[AMD_ROCM_BASE__ZZPRIVATE_TOP_K_HELD];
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
        uint4 q[AMD_ROCM_BASE__ZZPRIVATE_TOP_K_DEPTH];
#pragma unroll
        for (uint32_t d = 0u; d < DEPTH; ++d) { const uint32_t g = g0 + d * lanes; q[d] = xg[g < groups ? g : g0]; }
#pragma unroll
        for (uint32_t d = 0u; d < DEPTH; ++d) {
            const uint32_t g = g0 + d * lanes;
            const float most = amd_rocm_base__zzprivate_top_k_most(q[d]);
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
            const uint64_t word = amd_rocm_base__zzprivate_top_k_word((w[e / 2u] >> (16u * (e % 2u))) & 0xFFFFu, 8u * best_g + e);
            mine = word > mine ? word : mine;
        }
    }
    for (uint32_t i = 8u * groups + t; i < (uint32_t)length; i += lanes) {   /* the last few, past the whole groups */
        const uint64_t word = amd_rocm_base__zzprivate_top_k_word(x[i], i);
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
    const float floor_v = floor_word != 0ull ? amd_rocm_base__zzprivate_top_k_value(floor_word) : -NN__KERNELS__INFINITY;
    /* ② every word at or above the bar: a group whose largest is below the bar's value is passed at once; the few others
     *   are read again, from the cache, a half at a time */
    for (uint32_t g0 = t; g0 < groups; g0 += DEPTH * lanes) {
        uint4 q[AMD_ROCM_BASE__ZZPRIVATE_TOP_K_DEPTH];
#pragma unroll
        for (uint32_t d = 0u; d < DEPTH; ++d) { const uint32_t g = g0 + d * lanes; q[d] = xg[g < groups ? g : g0]; }
        uint32_t near = 0u;
#pragma unroll
        for (uint32_t d = 0u; d < DEPTH; ++d)
            near |= (g0 + d * lanes < groups && amd_rocm_base__zzprivate_top_k_most(q[d]) >= floor_v ? 1u : 0u) << d;
        while (near != 0u) {
            const uint32_t g = g0 + (uint32_t)__builtin_ctz(near) * lanes;
            near &= near - 1u;
            const uint4 r = xg[g];
            const uint32_t w[4] = { r.x, r.y, r.z, r.w };
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint64_t word = amd_rocm_base__zzprivate_top_k_word((w[e / 2u] >> (16u * (e % 2u))) & 0xFFFFu, 8u * g + e);
                if (word == 0ull || word < floor_word) continue;
                const uint32_t at = atomicAdd(&count, 1u);
                if (at < HELD) held[at] = word;
            }
        }
    }
    for (uint32_t i = 8u * groups + t; i < (uint32_t)length; i += lanes) {
        const uint64_t word = amd_rocm_base__zzprivate_top_k_word(x[i], i);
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
            picked[place] = amd_rocm_base__zzprivate_top_k_value(word);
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

/* ⭐ THE REPETITION PENALTY WITH ITS IDS IN SHARED MEMORY — nn's body asks each id whether an earlier lane holds it by
 *   reading the earlier ids again, and where they are the program's nodes, registered with the card, each of those reads
 *   crosses the bus. Here the block reads each id once, into shared memory, waits, and asks there. The same ids are
 *   penalised, once each, as nn's are. Up to `PENALIZE_HELD` ids, one block; more are nn's. */
#define AMD_ROCM_BASE__ZZPRIVATE_PENALIZE_HELD 2048u
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_penalize(uint16_t* values, uint64_t length, const uint64_t* ids,
                                                                                              uint64_t stride, uint64_t count, float penalty,
                                                                                              unsigned int* overflowed) {
    __shared__ uint64_t held[AMD_ROCM_BASE__ZZPRIVATE_PENALIZE_HELD];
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
static void nn_amd_rocm_base__vector__penalize(uint16_t* values, uint64_t length, const uint64_t* ids, uint64_t stride, uint64_t count,
                                                       float penalty, unsigned int* overflowed) {
    if (count == 0u || count > AMD_ROCM_BASE__ZZPRIVATE_PENALIZE_HELD) {
        nn_base__vector__penalize(values, length, ids, stride, count, penalty, overflowed);
        return;
    }
    void* args[] = { &values, &length, &ids, &stride, &count, &penalty, &overflowed };
    const size_t sizes[] = { sizeof values, sizeof length, sizeof ids, sizeof stride, sizeof count, sizeof penalty, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_penalize, "amd_rocm_base__zzprivate_penalize", 1u,
                        NN__SILICON__LANES_MAX, args, sizes, 7u);
}
/* Up to 1,024 values in one wave, more in one block with `x` on sixteen bytes; one to `NN__VECTOR__TOP_K_MAX` picks, each
 * its own word (`stride` not 0); anything else is nn's. */
static void nn_amd_rocm_base__vector__top_k(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, uint64_t length,
                                                    uint64_t k) {
    if (length == 0u || length > NN__KERNELS__INDEX_EXACT || k == 0u || k > NN__VECTOR__TOP_K_MAX || stride == 0u
     || (length > AMD_ROCM_BASE__ZZPRIVATE_TOP_K_MOST && ((uint64_t)(uintptr_t)x) % 16u != 0u)) {
        nn_base__vector__top_k(values, stride, weights, x, length, k);
        return;
    }
    if (length > AMD_ROCM_BASE__ZZPRIVATE_TOP_K_MOST) {
        void* args[] = { &values, &stride, &weights, &x, &length, &k };
        const size_t sizes[] = { sizeof values, sizeof stride, sizeof weights, sizeof x, sizeof length, sizeof k };
        nn__silicon__launch((const void*)amd_rocm_base__zzprivate_top_k_long, "amd_rocm_base__zzprivate_top_k_long", 1u,
                            NN__SILICON__LANES_MAX, args, sizes, 6u);
        return;
    }
    const void* kernel = length <= 4u * AMD_ROCM_BASE__ZZPRIVATE_WAVE ? (const void*)amd_rocm_base__zzprivate_top_k_4
                       : length <= 8u * AMD_ROCM_BASE__ZZPRIVATE_WAVE ? (const void*)amd_rocm_base__zzprivate_top_k_8
                       :                                               (const void*)amd_rocm_base__zzprivate_top_k_16;
    void* args[] = { &values, &stride, &weights, &x, &length, &k };
    const size_t sizes[] = { sizeof values, sizeof stride, sizeof weights, sizeof x, sizeof length, sizeof k };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_top_k", 1u, AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 6u);
}

/* Up to 1,024 experts in one wave, one to `NN__VECTOR__ROUTER_K_MAX` picks, each its own word (`stride` not 0); anything
 * else is nn's. */
static void nn_amd_rocm_base__vector__top_k_scored(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x,
                                                           const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score) {
    if (length == 0u || length > AMD_ROCM_BASE__ZZPRIVATE_TOP_K_MOST || k == 0u || k > NN__VECTOR__ROUTER_K_MAX || stride == 0u) {
        nn_base__vector__top_k_scored(values, stride, weights, x, bias, length, k, scale, score);
        return;
    }
    const void* kernel = length <= 4u * AMD_ROCM_BASE__ZZPRIVATE_WAVE ? (const void*)amd_rocm_base__zzprivate_top_k_scored_4
                       : length <= 8u * AMD_ROCM_BASE__ZZPRIVATE_WAVE ? (const void*)amd_rocm_base__zzprivate_top_k_scored_8
                       :                                               (const void*)amd_rocm_base__zzprivate_top_k_scored_16;
    void* args[] = { &values, &stride, &weights, &x, &bias, &length, &k, &scale, &score };
    const size_t sizes[] = { sizeof values, sizeof stride, sizeof weights, sizeof x, sizeof bias, sizeof length, sizeof k, sizeof scale,
                             sizeof score };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_top_k_scored", 1u, AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 9u);
}
/* ⭐ THE BIASED SIGMOID ROUTER — nn's `top_k_biased` (GLM's, Inkling 2's): the `k` experts whose σ(logit) + bias is largest,
 *   weighed by σ(logit) alone over their sum (+1e-20) and scaled. That is `top_k_scored` with the sigmoid its score: the
 *   same expressions, the same rule for a tie (the lowest index) and a NaN (never taken), no fault word in either — so the
 *   scored wave above answers it, nn's bits. nn's body is `k` rounds of a block's two folds: `MEASURED` (rocprof on Inkling 2
 *   Mini, node03's MI50, 8 of 128) 30.4 µs a call; the door bench 7.9 µs back to back for nn's body's 28.2, its picks and
 *   weights nn's host body's to the bit. */
static void nn_amd_rocm_base__vector__top_k_biased(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x,
                                                           const uint16_t* bias, uint64_t length, uint64_t k, float scale) {
    if (length == 0u || length > AMD_ROCM_BASE__ZZPRIVATE_TOP_K_MOST || k == 0u || k > NN__VECTOR__ROUTER_K_MAX || stride == 0u) {
        nn_base__vector__top_k_biased(values, stride, weights, x, bias, length, k, scale);
        return;
    }
    nn_amd_rocm_base__vector__top_k_scored(values, stride, weights, x, bias, length, k, scale, NN__VECTOR__SCORE_SIGMOID);
}

/* ⭐ A MESSAGE GATE'S END IN ONE LAUNCH — nn's `nn__vector__hadamard_rotate_multiply_gate_tanh` at 8 bits over a rank of 64: the rank rotated as
 *   `nn__vector__hadamard_blocks` rotates a block of 64 (`hadamard_at`, the block's first wave, into the block's own memory), forget's
 *   and gain's rows over it in nn's order (NN-290's ①, ▶ `gate_rank_dot`), each rounded to a half as that product writes it,
 *   and the gate as nn's `gate_tanh` body takes the two. So `o` is, to the bit, the family's three
 *   doors' — one launch for three, the rank and the products never leaving the block; `rotated` and `products` are not
 *   written. The rotated rank and the 8-bit levels are staged and waited for once, before any lane takes a row, every
 *   thread of the block reaching it. Forget's `n` rows then gain's, one after another, their codes on 8 bytes; anything
 *   else is nn's three doors. */
#define AMD_ROCM_BASE__ZZPRIVATE_GATE_RANK 64u
/* A row of 64 eight-bit codes against the rotated rank, nn's order (NN-290's ①, ▶ nn's `nn__turboquant__zzpackage_row_dot`):
 *   its 16 four-byte units each a partial — lane `b` of the row's sixteen its unit `b`, a fused chain over the unit's four
 *   columns from +0 — the other 48 of the 64 partials +0, then the halving tree, its first two steps adding those zeros.
 *   The sum on lane `b` 0. */
static __device__ inline float amd_rocm_base__zzprivate_gate_rank_dot(const uint8_t* codes, const uint16_t* rotated, const uint16_t* table8,
                                                                      uint64_t row, uint32_t lane, uint32_t b) {
    const uint32_t word = ((const uint32_t*)(const void*)(codes + row * AMD_ROCM_BASE__ZZPRIVATE_GATE_RANK))[b];
    float acc = 0.0f;
#pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e)
        acc = nn_base__float__multiply_add(nn__silicon__half_to_float(table8[(word >> (8u * e)) & 0xFFu]),
                                           nn__silicon__half_to_float(rotated[4u * b + e]), acc);
    acc = nn_base__float__add(acc, 0.0f);                          /* the tree's step of 32: partial b + partial b + 32 (+0) */
    acc = nn_base__float__add(acc, 0.0f);                          /* ...of 16: + partial b + 16 (+0) */
    for (uint32_t h = 8u; h >= 1u; h /= 2u) {
        const float other = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(acc), (int)(lane + h)));
        if (b < h) acc = nn_base__float__add(acc, other);
        if (h == 1u) break;
    }
    return acc;
}
static __device__ inline void amd_rocm_base__zzprivate_gate_rank_rows8(uint16_t* out, const uint16_t* first, const uint16_t* second, const uint16_t* rank,
                                                                          const uint16_t* sign, const uint8_t* codes, const uint8_t* scales,
                                                                          uint64_t length, unsigned int* overflowed) {
    const uint32_t L = 16u, W = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    __shared__ uint16_t rotated[AMD_ROCM_BASE__ZZPRIVATE_GATE_RANK];
    __shared__ uint16_t table8[256];
    for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * W)
        table8[e] = nn_base__turboquant__levels(8u)[e];
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % W);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(nn__silicon__lane() / W));
    if (wave == 0u) amd_rocm_base__zzpackage_hadamard_at<1u>(rotated, rank, 0u, sign, 0u, overflowed);
    __syncthreads();
    const uint32_t per = W / L, seat = lane / L, b = lane % L;   /* a wave's rows, this lane's */
    for (uint64_t r0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * per; r0 < length;
         r0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * per) {
        const uint64_t r = r0 + seat, mr = r < length ? r : length - 1u;
        const float forget_scale = nn__silicon__half_to_float((uint16_t)((uint32_t)scales[mr * 2ull] | ((uint32_t)scales[mr * 2ull + 1ull] << 8)));
        const float gain_scale = nn__silicon__half_to_float((uint16_t)((uint32_t)scales[(length + mr) * 2ull]
                                                                       | ((uint32_t)scales[(length + mr) * 2ull + 1ull] << 8)));
        const float forget_sum = amd_rocm_base__zzprivate_gate_rank_dot(codes, rotated, table8, mr, lane, b);
        const float gain_sum = amd_rocm_base__zzprivate_gate_rank_dot(codes, rotated, table8, length + mr, lane, b);
        if (b == 0u && r < length) {
            const uint16_t forget = nn_base__half__from_float(forget_sum * forget_scale, overflowed);
            const uint16_t gain = nn_base__half__from_float(gain_sum * gain_scale, overflowed);
            const float f = 1.0f - 2.0f / (nn__silicon__expf(2.0f * nn__silicon__half_to_float(forget)) + 1.0f);
            const float g = 1.0f - 2.0f / (nn__silicon__expf(2.0f * nn__silicon__half_to_float(gain)) + 1.0f);
            out[r] = nn_base__half__from_float((1.0f - f) * nn__silicon__half_to_float(first[r]) + g * nn__silicon__half_to_float(second[r]), overflowed);
        }
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_gate_rank(uint16_t* out, const uint16_t* first, const uint16_t* second,
                                                                                                const uint16_t* rank, const uint16_t* sign,
                                                                                                const uint8_t* codes, const uint8_t* scales,
                                                                                                uint64_t length, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_gate_rank_rows8(out, first, second, rank, sign, codes, scales, length, overflowed);
}
static void nn_amd_rocm_base__vector__hadamard_rotate_multiply_gate_tanh(uint16_t* out, uint16_t* rotated, uint16_t* products, const uint16_t* first, const uint16_t* second,
                                                             const uint16_t* rank, const uint16_t* sign, const uint8_t* codes, uint64_t codes_room,
                                                             const uint8_t* scales, uint64_t scales_room, uint64_t d, uint64_t length, uint64_t width,
                                                             unsigned int* overflowed) {
    const uint64_t rows = 2u * length;
    if (d != 8u || width != AMD_ROCM_BASE__ZZPRIVATE_GATE_RANK || length == 0u || ((uint64_t)(uintptr_t)codes) % 8u != 0u
     || codes_room / width < rows || scales_room / 2u < rows || (out < first + length && first < out + length) || (out < second + length && second < out + length)) {
        nn_base__vector__hadamard_rotate_multiply_gate_tanh(out, rotated, products, first, second, rank, sign, codes, codes_room, scales, scales_room, d, length, width, overflowed);
        return;
    }
    const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t per = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 16u;
    const uint32_t most = amd_rocm_base__zzpackage_resident((const void*)amd_rocm_base__zzprivate_gate_rank, threads, 0u);
    const uint64_t want = (length + per * AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / (per * AMD_ROCM_BASE__ZZPRIVATE_ROWS);
    const uint32_t blocks = want < most ? (uint32_t)want : most;
    void* args[] = { &out, &first, &second, &rank, &sign, &codes, &scales, &length, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof first, sizeof second, sizeof rank, sizeof sign, sizeof codes, sizeof scales, sizeof length, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_gate_rank, "amd_rocm_base__zzprivate_gate_rank", blocks, threads, args, sizes, 9u);
}

static void nn_amd_rocm_base__vector__sum(uint16_t* out, nn__vector_parts parts, uint64_t length, unsigned int* overflowed) {
    bool fit = length != 0u && length % 8u == 0u && parts.count != 0u && parts.count <= NN__VECTOR_PARTS__MAX && ((uint64_t)(uintptr_t)out) % 16u == 0u;
    for (uint64_t k = 0u; fit && k < parts.count; ++k) fit = parts.at[k] % 16u == 0u;
    if (!fit) {
        nn_base__vector__sum(out, parts, length, overflowed);
        return;
    }
    const uint64_t want = (length / 8u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &parts, &length, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof parts, sizeof length, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_sum, "amd_rocm_base__zzprivate_sum", blocks, AMD_ROCM_BASE__ZZPRIVATE_WAVE,
                        args, sizes, 4u);
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_VECTOR_CUH */
