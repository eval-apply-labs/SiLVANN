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
/* …and a wave a pool, where the heads fill the wave (ERNIE 5.5's 64): the pool's key row is the same for every lane, so the
 *   wave reads it once — a dword a lane, 256 bytes in one load — and hands each dword to every lane by readlane, where the
 *   form above loads all 64 of them in every lane: 212 registers, one wave a SIMD, each pool's load waited for in turn. The
 *   query stays in the lane's registers while the wave's rows are one row (a one-row call's every pool), and the next
 *   eight pools' rows are read before the first is scored. Each lane's chain is the same products in the same order, so
 *   every score is the same bits (`MEASURED` rocprof, node-01's MI50, roctracer on only through the last 4,096 positions
 *   of ERNIE 5.5's 100k prompt: 0.84 ms a call over ~96,000 pools, 20.6 s of the window; the door bench's 64 heads over
 *   96,000 pools 802 µs then, 340 µs here, node03's MI50 — measurements/2026-12-17_ernie_index_scores_node-01.md). */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_index_scores_wave(float* scores, uint64_t scores_row,
                                                                                                        const uint16_t* query, const uint16_t* weight,
                                                                                                        const uint16_t* pooled, uint64_t heads,
                                                                                                        uint64_t len0, uint64_t kpool,
                                                                                                        uint64_t rows, float scale) {
    const uint32_t D = 128u, G = AMD_ROCM_BASE__ZZPRIVATE_INDEX_POOLS;
    const uint32_t h = (uint32_t)nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t wave = __builtin_amdgcn_readfirstlane((uint32_t)nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t waves = nn__silicon__lanes() / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t groups = ((len0 + rows - 1u) / kpool + G - 1u) / G, items = rows * groups;
    const float per_head = 1.0f / nn__silicon__sqrtf((float)heads);
    const bool head = h < heads;
    uint32_t qv[64];
    float wh = 0.0f;
    uint64_t held = ~0ull;                                    /* the row whose query the registers hold */
    for (uint64_t x = (uint64_t)nn__silicon__block() * waves + wave; x < items; x += (uint64_t)nn__silicon__blocks() * waves) {
        const uint64_t u = x / groups, base = (x - u * groups) * G, pools = (len0 + u) / kpool;
        if (u != held) {
            const uint32_t* qw = (const uint32_t*)(const void*)(query + u * heads * D + (head ? h : 0u) * D);
#pragma unroll
            for (uint32_t i = 0u; i < 64u; ++i) qv[i] = qw[i];
            wh = head ? nn__silicon__half_to_float(weight[u * heads + h]) : 0.0f;
            held = u;
        }
        uint32_t kr[G];                                        /* the pools' rows, a dword a lane */
#pragma unroll
        for (uint32_t i = 0u; i < G; ++i) {
            const uint64_t p = base + i;
            kr[i] = ((const uint32_t*)(const void*)(pooled + (p < pools ? p : 0u) * D))[h];
        }
#pragma unroll
        for (uint32_t i = 0u; i < G; ++i) {
            const uint64_t p = base + i;
            float part = 0.0f;
            if (head) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t c = 0u; c < 64u; ++c) {
                    const uint32_t k2 = (uint32_t)__builtin_amdgcn_readlane((int)kr[i], (int)c);
                    dot += nn__silicon__half_to_float((uint16_t)(qv[c] & 0xFFFFu)) * nn__silicon__half_to_float((uint16_t)(k2 & 0xFFFFu));
                    dot += nn__silicon__half_to_float((uint16_t)(qv[c] >> 16)) * nn__silicon__half_to_float((uint16_t)(k2 >> 16));
                }
                dot *= scale;
                part += (dot > 0.0f ? dot : 0.0f) * wh * per_head;
            }
#pragma unroll
            for (uint32_t m = 1u; m < AMD_ROCM_BASE__ZZPRIVATE_WAVE; m <<= 1) part = part + amd_rocm_base__zzpackage_xor(part, m);
            if (h == 0u && p < pools) scores[u * scores_row + p] = part;
        }
    }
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

/* ⭐ THE TOP `k` OF `pools` SCORES, AS POSITIONS — nn's `nn__vector__attention_index_select`: the `k`-th largest key, then the pools above
 *   it and those equal to it by lowest index, in index order. nn's body finds that key a bit at a time, 32 passes over the
 *   pools with a fold each, and walks every pool twice on one lane for the rest. Here the key is found a byte at a time:
 *   4 passes, each counting the pools whose key matches the bytes found so far into 256 bins in shared memory, the next byte
 *   the bin where the count from the top reaches what is still wanted. The key is the same — the `k`-th largest is one key
 *   however it is found — and with it the count above it and the ties wanted. Then each wave takes a run of the pools:
 *   its pools above the key and equal to it counted first, the waves' counts staged, and after a wait each wave walks its
 *   run as the first wave walked them all, a pool's place the chosen below it in the wave (a ballot) plus those of the
 *   waves and steps before, an equal key chosen while the equal keys below it leave room — so `index` and `count` are nn's,
 *   to the bit. A block of 1,024 lanes, each lane's keys read eight at once and none behind a branch. A call over ERNIE
 *   5.5's ~96,000 positions took 3.4 ms with the bit-at-a-time key and one wave's walk (`MEASURED` rocprof, node-01's MI50,
 *   roctracer on only through the last 4,096 positions of a 100k prompt: 83.0 s of the window's 171 s); the door bench's
 *   2,048 of 98,000 3,734 µs then, 285 µs here (node03's MI50 — measurements/2026-12-17_ernie_100k_node-01.md). */
#define AMD_ROCM_BASE__ZZPRIVATE_SELECT_WAVES 16u     /* the most waves a block: 1,024 lanes */
#define AMD_ROCM_BASE__ZZPRIVATE_SELECT_LANES 1024u   /* a row's block: sixteen waves, each a sixteenth of the pools */
#define AMD_ROCM_BASE__ZZPRIVATE_SELECT_BOUNDS __launch_bounds__(1024)
#define AMD_ROCM_BASE__ZZPRIVATE_SELECT_ROWS_LANES 512u   /* the rows' blocks, a row each: eight waves, their registers whole */
#define AMD_ROCM_BASE__ZZPRIVATE_SELECT_ROWS_BOUNDS __launch_bounds__(512)
#define AMD_ROCM_BASE__ZZPRIVATE_SELECT_AHEAD 8u      /* a lane's keys read at once */
static __device__ inline void amd_rocm_base__zzprivate_index_select_one(uint32_t* index, uint32_t* count, const float* scores,
                                                                           uint64_t pools, uint64_t k, uint64_t kpool, uint64_t tail_first,
                                                                           uint64_t tail);
static __global__ AMD_ROCM_BASE__ZZPRIVATE_SELECT_BOUNDS void amd_rocm_base__zzprivate_index_select(uint32_t* index, uint32_t* count, const float* scores,
                                                                                                   uint64_t pools, uint64_t key, uint64_t kpool,
                                                                                                   uint64_t tail_first, uint64_t tail) {
    if (nn__silicon__block() != 0u) return;
    amd_rocm_base__zzprivate_index_select_one(index, count, scores, pools, key, kpool, tail_first, tail);
}
/* ⭐ THE SAME FOR `rows` ROWS AT ONCE (NN-115 ③) — nn's `nn__matrix__attention_index_select`: a block a row, its unfinished
 *   pool's positions and its `tail` after them, each the kernel above's to the bit. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_SELECT_ROWS_BOUNDS void amd_rocm_base__zzprivate_index_select_rows(uint32_t* index, uint64_t index_row,
                                                                                                        uint32_t* counts, const float* scores,
                                                                                                        uint64_t scores_row, uint64_t key,
                                                                                                        uint64_t kpool, uint64_t len0,
                                                                                                        uint64_t rows, uint64_t tail) {
    for (uint64_t u = nn__silicon__block(); u < rows; u += nn__silicon__blocks()) {
        const uint64_t len = len0 + u, pools = len / kpool;
        amd_rocm_base__zzprivate_index_select_one(index + u * index_row, counts + u, scores + u * scores_row, pools, key, kpool,
                                                     pools * kpool, len - pools * kpool + tail);
    }
}
/* One block's choice of one row's. */
static __device__ inline void amd_rocm_base__zzprivate_index_select_one(uint32_t* index, uint32_t* count, const float* scores,
                                                                           uint64_t pools, uint64_t k, uint64_t kpool, uint64_t tail_first,
                                                                           uint64_t tail) {
    constexpr uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE, AHEAD = AMD_ROCM_BASE__ZZPRIVATE_SELECT_AHEAD;
    __shared__ uint32_t bins[256];
    __shared__ uint32_t digit[2];                                         /* the byte found, and the pools above its bin */
    __shared__ uint64_t over[AMD_ROCM_BASE__ZZPRIVATE_SELECT_WAVES], equals[AMD_ROCM_BASE__ZZPRIVATE_SELECT_WAVES];
    const uint32_t t = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint32_t lane = t % W, wave = t / W, waves = lanes / W;
    const bool few = pools <= k;
    const uint64_t last = pools > 0u ? pools - 1u : 0u;                 /* a load past the pools reads the last one, unused */
    uint32_t cut = 0u, mask = 0u;
    uint64_t ties = 0u;
    if (!few) {
        uint64_t need = k;                                               /* the pools still wanted among those matching `cut` */
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (uint32_t i = t; i < 256u; i += lanes) bins[i] = 0u;
            __syncthreads();                                              /* the bins cleared */
            for (uint64_t p0 = t; p0 < pools; p0 += (uint64_t)lanes * AHEAD) {
                uint32_t key[AHEAD];
#pragma unroll
                for (uint32_t a = 0u; a < AHEAD; ++a) {                 /* every load issued, none behind a branch */
                    const uint64_t p = p0 + (uint64_t)lanes * a;
                    key[a] = amd_rocm_base__zzprivate_index_key(scores[p < pools ? p : last]);
                }
#pragma unroll
                for (uint32_t a = 0u; a < AHEAD; ++a)
                    if (p0 + (uint64_t)lanes * a < pools && (key[a] & mask) == cut) atomicAdd(&bins[(key[a] >> (uint32_t)shift) & 255u], 1u);
            }
            __syncthreads();                                              /* every pool counted */
            if (t == 0u) {
                uint64_t above = 0u;
                uint32_t d = 255u;
                while (d > 0u && above + bins[d] < need) above += bins[d--];
                digit[0] = d;
                digit[1] = (uint32_t)above;
            }
            __syncthreads();                                              /* the byte found */
            cut |= digit[0] << (uint32_t)shift;
            mask |= 255u << (uint32_t)shift;
            need -= digit[1];
            __syncthreads();                                              /* read before the next pass writes them */
        }
        ties = need;                                                     /* the equal keys wanted: `k` less those above the key */
    }
    /* each wave a run of the pools, whole steps of the wave: its pools above the key and equal to it counted */
    const uint64_t steps = (pools + W - 1u) / W, per = (steps + waves - 1u) / waves;
    const uint64_t r0 = (uint64_t)wave * per * W, r1 = r0 + per * W < pools ? r0 + per * W : pools;
    uint64_t mine_over = 0u, mine_equal = 0u;
    for (uint64_t base = r0 + lane; base < r1; base += (uint64_t)W * AHEAD) {
        uint32_t key[AHEAD];
#pragma unroll
        for (uint32_t a = 0u; a < AHEAD; ++a) {
            const uint64_t p = base + (uint64_t)W * a;
            key[a] = amd_rocm_base__zzprivate_index_key(scores[p < r1 ? p : last]);
        }
#pragma unroll
        for (uint32_t a = 0u; a < AHEAD; ++a) {
            const bool real = base + (uint64_t)W * a < r1;
            mine_over += real && (few || key[a] > cut) ? 1u : 0u;
            mine_equal += real && !few && key[a] == cut ? 1u : 0u;
        }
    }
    for (uint32_t off = W / 2u; off > 0u; off >>= 1) {
        mine_over += (uint64_t)AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR((long long)mine_over, (int)off);
        mine_equal += (uint64_t)AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR((long long)mine_equal, (int)off);
    }
    if (lane == 0u) { over[wave] = mine_over; equals[wave] = mine_equal; }
    __syncthreads();                                                      /* the waves' counts staged */
    uint64_t n = 0u, equal = 0u;                                          /* the same in every lane: chosen, equal keys passed */
    for (uint32_t w = 0u; w < wave; ++w) {
        n += over[w];
        equal += equals[w];
    }
    n += equal < ties ? equal : ties;
    const uint64_t below = (1ull << lane) - 1ull;
    for (uint64_t base = r0; base < r1; base += (uint64_t)W * AHEAD) {
        uint32_t key[AHEAD];
#pragma unroll
        for (uint32_t a = 0u; a < AHEAD; ++a) {
            const uint64_t p = base + (uint64_t)W * a + lane;
            key[a] = amd_rocm_base__zzprivate_index_key(scores[p < r1 ? p : last]);
        }
#pragma unroll
        for (uint32_t a = 0u; a < AHEAD; ++a) {
            const uint64_t p = base + (uint64_t)W * a + lane;
            const bool real = p < r1;
            const bool same = real && !few && key[a] == cut;
            const uint64_t same_mask = __ballot(same);
            const bool take = real && (few || key[a] > cut || (same && equal + (uint64_t)__popcll(same_mask & below) < ties));
            const uint64_t take_mask = __ballot(take);
            if (take) {
                const uint64_t at = (n + (uint64_t)__popcll(take_mask & below)) * kpool;
                for (uint64_t i = 0u; i < kpool; ++i) index[at + i] = (uint32_t)(p * kpool + i);
            }
            n += (uint64_t)__popcll(take_mask);
            equal += (uint64_t)__popcll(same_mask);
        }
    }
    const uint64_t chosen = few ? pools : k;
    if (wave == 0u) for (uint64_t i = lane; i < tail; i += W) index[chosen * kpool + i] = (uint32_t)(tail_first + i);
    if (t == 0u) count[0] = (uint32_t)(chosen * kpool + tail);
    __syncthreads();                                                      /* the waves' counts read, before a next row's are staged */
}

static void nn_amd_rocm_base__vector__attention_index_select(uint32_t* index, uint32_t* count, const float* scores, uint64_t pools, uint64_t keys,
                                                    uint64_t kpool, uint64_t tail_first, uint64_t tail) {
    void* args[] = { &index, &count, &scores, &pools, &keys, &kpool, &tail_first, &tail };
    const size_t sizes[] = { sizeof index, sizeof count, sizeof scores, sizeof pools, sizeof keys, sizeof kpool, sizeof tail_first, sizeof tail };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_index_select, "amd_rocm_base__zzprivate_index_select", 1u,
                        AMD_ROCM_BASE__ZZPRIVATE_SELECT_LANES, args, sizes, 8u);
}
static void nn_amd_rocm_base__matrix__attention_index_select(uint32_t* index, uint64_t index_row, uint32_t* counts, const float* scores,
                                                         uint64_t scores_row, uint64_t keys, uint64_t kpool, uint64_t len0, uint64_t rows,
                                                         uint64_t tail) {
    if (rows == 0u || kpool == 0u) {
        nn_base__matrix__attention_index_select(index, index_row, counts, scores, scores_row, keys, kpool, len0, rows, tail);
        return;
    }
    const uint32_t blocks = rows < NN__KERNELS__BLOCKS_MAX ? (uint32_t)rows : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &index, &index_row, &counts, &scores, &scores_row, &keys, &kpool, &len0, &rows, &tail };
    const size_t sizes[] = { sizeof index, sizeof index_row, sizeof counts, sizeof scores, sizeof scores_row, sizeof keys, sizeof kpool,
                             sizeof len0, sizeof rows, sizeof tail };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_index_select_rows, "amd_rocm_base__zzprivate_index_select_rows",
                        blocks, AMD_ROCM_BASE__ZZPRIVATE_SELECT_ROWS_LANES, args, sizes, 10u);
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
