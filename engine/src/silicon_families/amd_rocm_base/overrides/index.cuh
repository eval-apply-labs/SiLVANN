#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_INDEX_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_INDEX_CUH
/* ══ index's DOOR, RUN FASTER — amd_rocm_base ══════════════════════════════════════════════════════════════════════
 * nn's indexer doors (`nn/cpu/opcodes/index__abi.cuh`), where this family covers them: the pools' scores and the top `k` of
 * them, a row or many. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ⭐ THE POOLS' SCORES, A HALF-WAVE OR A WAVE A POOL — nn's `nn__vector__attention_index_scores` and
 *   `nn__matrix__attention_index_scores` (DeepSeek's indexer, pooled as GLM 5.3 Flash pools it; ERNIE 5.5's, a pool a
 *   position): nn's body gives a pool a block of 64 lanes, lane `h` a head's 128-long chain of products and the lanes past
 *   the heads zeros, then the fold. Here `SPAN` lanes of a wave take a pool — 32 to 32 heads, the whole wave to 64 — lane
 *   `h` of them the same chain over the same products in the same order, its head's query held in registers for the
 *   wave's pools of one row; the parts are exchanged 1, 2 … `SPAN / 2` apart, as the fold's first steps add them, and
 *   at a half-wave its last adds the other half's zeros — so every score is nn's to the bit, and a row's pools a few
 *   dozen waves rather than a block each. At 64 heads nn's body cost ERNIE 5.5's 3,043-position prompt 4.1 s of the
 *   card's time, 774 µs a row's call (`MEASURED` rocprof, node-01's MI50). */
#define AMD_ROCM_BASE__ZZPRIVATE_INDEX_POOLS  8u       /* steps a wave walks with one query, a pool a `SPAN` a step */
template <uint32_t SPAN>
static __device__ inline void amd_rocm_base__zzprivate_index_scores_run(float* scores, uint64_t scores_row, const uint16_t* query, const uint16_t* weight,
                                                                           const uint16_t* pooled, uint64_t heads, uint64_t len0, uint64_t kpool,
                                                                           uint64_t rows, float scale) {
    const uint32_t D = 128u, PW = AMD_ROCM_BASE__ZZPRIVATE_WAVE / SPAN, G = AMD_ROCM_BASE__ZZPRIVATE_INDEX_POOLS;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t wave = (uint32_t)nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t half = lane / SPAN, h = lane % SPAN;
    const uint64_t waves = nn__silicon__lanes() / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t groups = ((len0 + rows - 1u) / kpool + PW * G - 1u) / (PW * G), items = rows * groups;
    const float per_head = 1.0f / nn__silicon__sqrtf((float)heads);
    for (uint64_t x = (uint64_t)nn__silicon__block() * waves + wave; x < items; x += (uint64_t)nn__silicon__blocks() * waves) {
        const uint64_t u = x / groups, base = (x - u * groups) * PW * G, pools = (len0 + u) / kpool;
        const bool head = h < heads;
        uint32_t qv[64];
        const uint32_t* qw = (const uint32_t*)(const void*)(query + u * heads * D + (head ? h : 0u) * D);
#pragma unroll
        for (uint32_t i = 0u; i < 64u; ++i) qv[i] = qw[i];
        const float wh = head ? nn__silicon__half_to_float(weight[u * heads + h]) : 0.0f;
        for (uint32_t i = 0u; i < G; ++i) {
            const uint64_t p = base + PW * i + half;
            const bool real = p < pools;
            const uint32_t* kw = (const uint32_t*)(const void*)(pooled + (real ? p : 0u) * D);
            float part = 0.0f;
            if (head) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t c = 0u; c < 64u; ++c) {
                    const uint32_t k2 = kw[c];
                    dot += nn__silicon__half_to_float((uint16_t)(qv[c] & 0xFFFFu)) * nn__silicon__half_to_float((uint16_t)(k2 & 0xFFFFu));
                    dot += nn__silicon__half_to_float((uint16_t)(qv[c] >> 16)) * nn__silicon__half_to_float((uint16_t)(k2 >> 16));
                }
                dot *= scale;
                part += (dot > 0.0f ? dot : 0.0f) * wh * per_head;
            }
#pragma unroll
            for (uint32_t m = 1u; m < SPAN; m <<= 1) part = part + amd_rocm_base__zzpackage_xor(part, m);
            if (SPAN < AMD_ROCM_BASE__ZZPRIVATE_WAVE) part = part + 0.0f;    /* the fold's last step: the idle half's zeros */
            if (h == 0u && real) scores[u * scores_row + p] = part;
        }
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_index_scores(float* scores, uint64_t scores_row,
                                                                                                   const uint16_t* query, const uint16_t* weight,
                                                                                                   const uint16_t* pooled, uint64_t heads,
                                                                                                   uint64_t len0, uint64_t kpool,
                                                                                                   uint64_t rows, float scale) {
    amd_rocm_base__zzprivate_index_scores_run<AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u>(scores, scores_row, query, weight, pooled, heads, len0, kpool, rows, scale);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_index_scores_wave(float* scores, uint64_t scores_row,
                                                                                                        const uint16_t* query, const uint16_t* weight,
                                                                                                        const uint16_t* pooled, uint64_t heads,
                                                                                                        uint64_t len0, uint64_t kpool,
                                                                                                        uint64_t rows, float scale) {
    amd_rocm_base__zzprivate_index_scores_run<AMD_ROCM_BASE__ZZPRIVATE_WAVE>(scores, scores_row, query, weight, pooled, heads, len0, kpool, rows, scale);
}
/* Heads of 128, at most 64 of them — nn's block's lanes, a wave here — queries and pools on 4 bytes; anything else is nn's. */
static bool amd_rocm_base__zzprivate_index_scores_fit(const uint16_t* query, const uint16_t* pooled, uint64_t heads, uint64_t dim) {
    return dim == 128u && heads != 0u && heads <= AMD_ROCM_BASE__ZZPRIVATE_WAVE && ((uint64_t)(uintptr_t)query) % 4u == 0u
        && ((uint64_t)(uintptr_t)pooled) % 4u == 0u;
}
static void amd_rocm_base__zzprivate_index_scores_launch(float* scores, uint64_t scores_row, const uint16_t* query, const uint16_t* weight,
                                                            const uint16_t* pooled, uint64_t heads, uint64_t len0, uint64_t kpool,
                                                            uint64_t rows, float scale) {
    const bool half = heads <= AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u;                   /* a half-wave a pool, or a wave */
    const uint64_t G2 = (half ? 2u : 1u) * AMD_ROCM_BASE__ZZPRIVATE_INDEX_POOLS;
    const uint64_t items = rows * (((len0 + rows - 1u) / kpool + G2 - 1u) / G2);
    const uint64_t want = (items + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t blocks = want == 0u ? 1u : want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &scores_row, &query, &weight, &pooled, &heads, &len0, &kpool, &rows, &scale };
    const size_t sizes[] = { sizeof scores, sizeof scores_row, sizeof query, sizeof weight, sizeof pooled, sizeof heads, sizeof len0, sizeof kpool,
                             sizeof rows, sizeof scale };
    if (half)
        nn__silicon__launch((const void*)amd_rocm_base__zzprivate_index_scores, "amd_rocm_base__zzprivate_index_scores", blocks,
                            AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 10u);
    else
        nn__silicon__launch((const void*)amd_rocm_base__zzprivate_index_scores_wave, "amd_rocm_base__zzprivate_index_scores_wave", blocks,
                            AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 10u);
}
static void nn_amd_rocm_base__vector__attention_index_scores(float* scores, const uint16_t* query, const uint16_t* weight, const uint16_t* pooled,
                                                    uint64_t heads, uint64_t dim, uint64_t pools, float scale) {
    if (pools == 0u || !amd_rocm_base__zzprivate_index_scores_fit(query, pooled, heads, dim)) {
        nn_base__vector__attention_index_scores(scores, query, weight, pooled, heads, dim, pools, scale);
        return;
    }
    amd_rocm_base__zzprivate_index_scores_launch(scores, 0u, query, weight, pooled, heads, pools, 1u, 1u, scale);
}
static void nn_amd_rocm_base__matrix__attention_index_scores(float* scores, uint64_t scores_row, const uint16_t* query, const uint16_t* weight,
                                                         const uint16_t* pooled, uint64_t heads, uint64_t dim, uint64_t len0,
                                                         uint64_t kpool, uint64_t rows, float scale) {
    if (rows == 0u || kpool == 0u || (len0 + rows - 1u) / kpool == 0u
        || !amd_rocm_base__zzprivate_index_scores_fit(query, pooled, heads, dim)) {
        nn_base__matrix__attention_index_scores(scores, scores_row, query, weight, pooled, heads, dim, len0, kpool, rows, scale);
        return;
    }
    amd_rocm_base__zzprivate_index_scores_launch(scores, scores_row, query, weight, pooled, heads, len0, kpool, rows, scale);
}

/* A score as a key that orders as the score does: larger floats, larger keys — nn's. */
static __device__ inline uint32_t amd_rocm_base__zzprivate_index_key(float f) {
    union { float f; uint32_t u; } cast;
    cast.f = f;
    return (cast.u & 0x80000000u) != 0u ? ~cast.u : (cast.u | 0x80000000u);
}

/* ⭐ THE TOP `k` OF `pools` SCORES, AS POSITIONS — nn's `nn__vector__attention_index_select`: the `k`-th largest key found a bit at a time across
 *   the block, as nn's body finds it, then the pools above it and those equal to it by lowest index, in index order. nn's
 *   body walks every pool twice on one lane for that last part: `MEASURED` with rocprof on DeepSeek's chunk (node03), 257
 *   us a call over ~700 latents. Here the first wave walks them 64 at a time: a pool's place among the chosen is the count
 *   of chosen pools below it in the wave (a ballot) plus those of the waves' steps before, and an equal key is chosen while
 *   the equal keys below it leave room — so `index` and `count` are nn's, to the bit. */
static __device__ inline void amd_rocm_base__zzprivate_index_select_one(uint32_t* index, uint32_t* count, const float* scores,
                                                                           uint64_t pools, uint64_t k, uint64_t kpool, uint64_t tail_first,
                                                                           uint64_t tail);
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_index_select(uint32_t* index, uint32_t* count, const float* scores,
                                                                                                   uint64_t pools, uint64_t key, uint64_t kpool,
                                                                                                   uint64_t tail_first, uint64_t tail) {
    if (nn__silicon__block() != 0u) return;
    amd_rocm_base__zzprivate_index_select_one(index, count, scores, pools, key, kpool, tail_first, tail);
}
/* ⭐ THE SAME FOR `rows` ROWS AT ONCE (NN-115 ③) — nn's `select_rows`: a block a row, each the kernel above's to the bit. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_index_select_rows(uint32_t* index, uint64_t index_row,
                                                                                                        uint32_t* counts, const float* scores,
                                                                                                        uint64_t scores_row, uint64_t key,
                                                                                                        uint64_t kpool, uint64_t len0,
                                                                                                        uint64_t rows) {
    for (uint64_t u = nn__silicon__block(); u < rows; u += nn__silicon__blocks()) {
        const uint64_t len = len0 + u, pools = len / kpool;
        amd_rocm_base__zzprivate_index_select_one(index + u * index_row, counts + u, scores + u * scores_row, pools, key, kpool,
                                                     pools * kpool, len - pools * kpool);
    }
}
/* One block's choice of one row's. */
static __device__ inline void amd_rocm_base__zzprivate_index_select_one(uint32_t* index, uint32_t* count, const float* scores,
                                                                           uint64_t pools, uint64_t k, uint64_t kpool, uint64_t tail_first,
                                                                           uint64_t tail) {
    const uint64_t t = nn__silicon__lane(), lanes = nn__silicon__lanes();
    uint32_t cut = 0u;
    if (pools > k) {
        for (int bit = 31; bit >= 0; --bit) {
            const uint32_t want = cut | (1u << (uint32_t)bit);
            float have = 0.0f;
            for (uint64_t p = t; p < pools; p += lanes) have += amd_rocm_base__zzprivate_index_key(scores[p]) >= want ? 1.0f : 0.0f;
            if (nn__silicon__lanes_sum(have) >= (float)k) cut = want;
        }
    }
    if (t >= AMD_ROCM_BASE__ZZPRIVATE_WAVE) return;
    const uint32_t lane = (uint32_t)t;
    const uint64_t below = (1ull << lane) - 1ull;
    uint64_t above = 0u;
    if (pools > k) {
        for (uint64_t p = lane; p < pools; p += AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            above += amd_rocm_base__zzprivate_index_key(scores[p]) > cut ? 1u : 0u;
        for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; off > 0u; off >>= 1)
            above += (uint64_t)AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR((long long)above, (int)off);
    }
    const uint64_t ties = pools > k ? k - above : 0u;
    uint64_t n = 0u, equal = 0u;                          /* the same in every lane: pools chosen, equal keys passed */
    for (uint64_t base = 0u; base < pools; base += AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
        const uint64_t p = base + lane;
        const bool real = p < pools;
        const uint32_t key = real ? amd_rocm_base__zzprivate_index_key(scores[p]) : 0u;
        const bool same = real && pools > k && key == cut;
        const uint64_t same_mask = __ballot(same);
        const bool take = real && (pools <= k || key > cut || (same && equal + (uint64_t)__popcll(same_mask & below) < ties));
        const uint64_t take_mask = __ballot(take);
        if (take) {
            const uint64_t at = (n + (uint64_t)__popcll(take_mask & below)) * kpool;
            for (uint64_t i = 0u; i < kpool; ++i) index[at + i] = (uint32_t)(p * kpool + i);
        }
        n += (uint64_t)__popcll(take_mask);
        equal += (uint64_t)__popcll(same_mask);
    }
    for (uint64_t i = lane; i < tail; i += AMD_ROCM_BASE__ZZPRIVATE_WAVE) index[n * kpool + i] = (uint32_t)(tail_first + i);
    if (lane == 0u) count[0] = (uint32_t)(n * kpool + tail);
}

static void nn_amd_rocm_base__vector__attention_index_select(uint32_t* index, uint32_t* count, const float* scores, uint64_t pools, uint64_t keys,
                                                    uint64_t kpool, uint64_t tail_first, uint64_t tail) {
    void* args[] = { &index, &count, &scores, &pools, &keys, &kpool, &tail_first, &tail };
    const size_t sizes[] = { sizeof index, sizeof count, sizeof scores, sizeof pools, sizeof keys, sizeof kpool, sizeof tail_first, sizeof tail };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_index_select, "amd_rocm_base__zzprivate_index_select", 1u,
                        NN__SILICON__LANES_MAX, args, sizes, 8u);
}
static void nn_amd_rocm_base__matrix__attention_index_select(uint32_t* index, uint64_t index_row, uint32_t* counts, const float* scores,
                                                         uint64_t scores_row, uint64_t keys, uint64_t kpool, uint64_t len0, uint64_t rows) {
    if (rows == 0u || kpool == 0u) {
        nn_base__matrix__attention_index_select(index, index_row, counts, scores, scores_row, keys, kpool, len0, rows);
        return;
    }
    const uint32_t blocks = rows < NN__KERNELS__BLOCKS_MAX ? (uint32_t)rows : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &index, &index_row, &counts, &scores, &scores_row, &keys, &kpool, &len0, &rows };
    const size_t sizes[] = { sizeof index, sizeof index_row, sizeof counts, sizeof scores, sizeof scores_row, sizeof keys, sizeof kpool,
                             sizeof len0, sizeof rows };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_index_select_rows, "amd_rocm_base__zzprivate_index_select_rows",
                        blocks, NN__SILICON__LANES_MAX, args, sizes, 9u);
}

/* ⭐ A SPARSE ATTENTION'S CHOSEN ROWS GATHERED, A WAVE A ROW (NN-239) — nn's `nn__matrix__attention_index_gather` gives a lane one half and
 *   finds its row, its position and its column by three divisions of 64 bits: `MEASURED` (rocprof, node03's MI50) Flash-Next's
 *   20k prompt 27,000 launches, 9.75 s of the card's 78.4 busy (measurements/2026-12-01_push_reduce_node03.md ②) — a call
 *   of 16 rows of 2,051 chosen key rows of 1 KB at ~93 GB/s. Here a wave takes one chosen row: its count and its index read
 *   once for the wave, through the scalar unit, its halves moved sixteen bytes a lane. A copy, so the bytes are nn's; a
 *   position past its row's count is left as nn's leaves it. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_index_gather_rows(uint16_t* out, uint64_t out_row,
                                                                                                   const uint16_t* source, const uint32_t* index,
                                                                                                   uint64_t index_row, const uint32_t* counts,
                                                                                                   uint64_t most, uint64_t row, uint64_t rows) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t waves = (uint32_t)nn__silicon__lanes() / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t wave = __builtin_amdgcn_readfirstlane((uint32_t)nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t units = row / 8u;                                  /* sixteen bytes */
    for (uint64_t item = nn__silicon__block() * waves + wave; item < rows * most; item += nn__silicon__blocks() * waves) {
        const uint64_t u = item / most, i = item - u * most;
        if (i >= (uint64_t)counts[u]) continue;
        const uint4* from = (const uint4*)(const void*)(source + (uint64_t)index[u * index_row + i] * row);
        uint4* to = (uint4*)(void*)(out + u * out_row + i * row);
        for (uint64_t k = lane; k < units; k += AMD_ROCM_BASE__ZZPRIVATE_WAVE) to[k] = from[k];
    }
}
/* Through the waves where a row is whole runs of sixteen bytes and the source and every row of the output start on sixteen;
 * else nn's. */
static void nn_amd_rocm_base__matrix__attention_index_gather(uint16_t* out, uint64_t out_row, const uint16_t* source, const uint32_t* index,
                                                         uint64_t index_row, const uint32_t* counts, uint64_t most, uint64_t row,
                                                         uint64_t rows) {
    if (rows == 0u || most == 0u || row == 0u || row % 8u != 0u || out_row % 8u != 0u || ((uint64_t)(uintptr_t)out) % 16u != 0u
        || ((uint64_t)(uintptr_t)source) % 16u != 0u) {
        nn_base__matrix__attention_index_gather(out, out_row, source, index, index_row, counts, most, row, rows);
        return;
    }
    const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t want = (rows * most + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t most_blocks = amd_rocm_base__zzpackage_resident((const void*)amd_rocm_base__zzprivate_index_gather_rows, threads, 0u);
    const uint32_t blocks = want < most_blocks ? (uint32_t)want : most_blocks;
    void* args[] = { &out, &out_row, &source, &index, &index_row, &counts, &most, &row, &rows };
    const size_t sizes[] = { sizeof out, sizeof out_row, sizeof source, sizeof index, sizeof index_row, sizeof counts, sizeof most, sizeof row,
                             sizeof rows };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_index_gather_rows, "amd_rocm_base__zzprivate_index_gather_rows", blocks,
                        threads, args, sizes, 9u);
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_INDEX_CUH */
