#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_INDEX_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_INDEX_CUH
/* ══ index's DOORS, RUN FASTER — nvidia_cuda12 ════════════════════════════════════════════════════════════════════════
 * nn's indexer doors (`nn/cpu/opcodes/index__abi.cuh`), where this family covers them: the pools' scores and the top `k` of
 * them, a row or many. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ⭐ THE POOLS' SCORES, A WARP A POOL — nn's `nn__vector__attention_index_scores` and `nn__matrix__attention_index_scores` (DeepSeek's indexer, pooled as GLM 5.3
 *   Flash pools it): nn's body gives a pool a block of 64 lanes, lane `h` a head's 128-long chain of products and the lanes
 *   past the heads zeros, then the fold — lanes 1, 2 … 32 apart. Here a warp takes a pool, lane `h` the same chain over the
 *   same products in the same order, its head's query held in registers for 16 pools of one row; the warp's parts are
 *   exchanged 1, 2 … 16 apart, as the fold's first steps add them, and its last adds the other 32 lanes' zeros — so every
 *   score is nn's to the bit, and a row's pools a few dozen warps rather than a block each. */
#define NVIDIA_CUDA12__ZZPRIVATE_INDEX_POOLS 16u      /* pools a warp walks with one query */
#define NVIDIA_CUDA12__ZZPRIVATE_INDEX_WARPS 8u
#define NVIDIA_CUDA12__ZZPRIVATE_INDEX_BOUNDS __launch_bounds__(256)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_INDEX_BOUNDS void nvidia_cuda12__zzprivate_index_scores(float* scores, uint64_t scores_row, const uint16_t* query,
                                                                                    const uint16_t* weight, const uint16_t* pooled, uint64_t heads,
                                                                                    uint64_t len0, uint64_t kpool, uint64_t rows, float scale) {
    const uint32_t D = 128u, G = NVIDIA_CUDA12__ZZPRIVATE_INDEX_POOLS, WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t h = (uint32_t)nn__silicon__lane() % WARP, warp = (uint32_t)nn__silicon__lane() / WARP;
    const uint64_t warps = nn__silicon__lanes() / WARP;
    const uint64_t groups = ((len0 + rows - 1u) / kpool + G - 1u) / G, items = rows * groups;
    const float per_head = 1.0f / nn__silicon__sqrtf((float)heads);
    for (uint64_t x = (uint64_t)nn__silicon__block() * warps + warp; x < items; x += (uint64_t)nn__silicon__blocks() * warps) {
        const uint64_t u = x / groups, base = (x - u * groups) * G, pools = (len0 + u) / kpool;
        const bool head = h < heads;
        uint32_t qv[64];
        const uint32_t* qw = (const uint32_t*)(const void*)(query + u * heads * D + (head ? h : 0u) * D);
#pragma unroll
        for (uint32_t i = 0u; i < 64u; ++i) qv[i] = qw[i];
        const float wh = head ? nn__silicon__half_to_float(weight[u * heads + h]) : 0.0f;
        for (uint32_t i = 0u; i < G; ++i) {
            const uint64_t p = base + i;
            if (p >= pools) break;                                           /* the same for every lane of the warp */
            const uint32_t* kw = (const uint32_t*)(const void*)(pooled + p * D);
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
            for (uint32_t m = 1u; m < WARP; m <<= 1) part = part + __shfl_xor_sync(0xFFFFFFFFu, part, (int)m);
            part = part + 0.0f;                                              /* the fold's last step: the idle lanes' zeros */
            if (h == 0u) scores[u * scores_row + p] = part;
        }
    }
}
/* ⭐ …PAST 32 HEADS, TO 64 (ERNIE 5.5's indexer, a pool a position): lane `h` the chains of heads `h` and `h + 32`. nn's
 *   fold adds lanes 1, 2 … 32 apart, so its last step adds the first 32 lanes' sum to the second 32's: here each half's
 *   parts are exchanged 1, 2 … 16 apart and the halves' sums added last — nn's bits. The columns are the outer loop: a
 *   column pair of both heads' queries is read once and made floats once for the warp's 16 pools, each pool's key the same
 *   address in every lane, each (head, pool) chain a running sum in a register — the same products added in the same
 *   order as nn's. Two heads' queries held whole would take 128 registers a lane: past the card's 255 with the rest. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_index_fold(float dot, bool head, float wh, float per_head, float scale) {
    float part = 0.0f;
    if (head) {
        dot *= scale;
        part += (dot > 0.0f ? dot : 0.0f) * wh * per_head;
    }
#pragma unroll
    for (uint32_t m = 1u; m < NVIDIA_CUDA12__ZZPACKAGE_WARP; m <<= 1) part = part + __shfl_xor_sync(0xFFFFFFFFu, part, (int)m);
    return part;
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_INDEX_BOUNDS void nvidia_cuda12__zzprivate_index_scores_wide(float* scores, uint64_t scores_row, const uint16_t* query,
                                                                                         const uint16_t* weight, const uint16_t* pooled, uint64_t heads,
                                                                                         uint64_t len0, uint64_t kpool, uint64_t rows, float scale) {
    const uint32_t D = 128u, G = NVIDIA_CUDA12__ZZPRIVATE_INDEX_POOLS, WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t h = (uint32_t)nn__silicon__lane() % WARP, warp = (uint32_t)nn__silicon__lane() / WARP;
    const uint64_t warps = nn__silicon__lanes() / WARP;
    const uint64_t groups = ((len0 + rows - 1u) / kpool + G - 1u) / G, items = rows * groups;
    const float per_head = 1.0f / nn__silicon__sqrtf((float)heads);
    for (uint64_t x = (uint64_t)nn__silicon__block() * warps + warp; x < items; x += (uint64_t)nn__silicon__blocks() * warps) {
        const uint64_t u = x / groups, base = (x - u * groups) * G, pools = (len0 + u) / kpool;
        if (base >= pools) continue;                                         /* the same for every lane of the warp */
        const uint32_t n = pools - base < G ? (uint32_t)(pools - base) : G;
        const bool head = h < heads, head2 = h + WARP < heads;
        const uint32_t* qa = (const uint32_t*)(const void*)(query + u * heads * D + (head ? h : 0u) * D);
        const uint32_t* qb = (const uint32_t*)(const void*)(query + u * heads * D + (head2 ? h + WARP : 0u) * D);
        const uint32_t* kw = (const uint32_t*)(const void*)(pooled + base * D);
        float da[NVIDIA_CUDA12__ZZPRIVATE_INDEX_POOLS], db[NVIDIA_CUDA12__ZZPRIVATE_INDEX_POOLS];
#pragma unroll
        for (uint32_t i = 0u; i < G; ++i) { da[i] = 0.0f; db[i] = 0.0f; }
        for (uint32_t c = 0u; c < 64u; ++c) {
            const uint32_t a2 = qa[c], b2 = qb[c];
            const float a0 = nn__silicon__half_to_float((uint16_t)(a2 & 0xFFFFu)), a1 = nn__silicon__half_to_float((uint16_t)(a2 >> 16));
            const float b0 = nn__silicon__half_to_float((uint16_t)(b2 & 0xFFFFu)), b1 = nn__silicon__half_to_float((uint16_t)(b2 >> 16));
#pragma unroll
            for (uint32_t i = 0u; i < G; ++i) {
                if (i < n) {
                    const uint32_t k2 = kw[i * 64u + c];
                    const float k0 = nn__silicon__half_to_float((uint16_t)(k2 & 0xFFFFu)), k1 = nn__silicon__half_to_float((uint16_t)(k2 >> 16));
                    da[i] += a0 * k0;
                    da[i] += a1 * k1;
                    db[i] += b0 * k0;
                    db[i] += b1 * k1;
                }
            }
        }
        const float wh = head ? nn__silicon__half_to_float(weight[u * heads + h]) : 0.0f;
        const float wh2 = head2 ? nn__silicon__half_to_float(weight[u * heads + h + WARP]) : 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < G; ++i) {
            if (i < n) {
                const float first = nvidia_cuda12__zzprivate_index_fold(da[i], head, wh, per_head, scale);
                const float part = first + nvidia_cuda12__zzprivate_index_fold(db[i], head2, wh2, per_head, scale);
                if (h == 0u) scores[u * scores_row + base + i] = part;
            }
        }
    }
}
/* ⭐ …PAST 32 HEADS OVER MANY POOLS, A LANE A POOL: a block a row's run of 256 pools, the row's queries and weights staged
 *   once in shared memory as floats (heads past `heads` zeros, never folded) and waited for once (`STAGING`'s
 *   `index_scores_pools`); a lane its pool's key 8 columns a load, made floats once, and every head's chain a running sum
 *   in a register — each (head, pool) chain the same products added in the same order as `index_scores_wide`'s and nn's.
 *   Then each head's part as `index_fold` makes it, and the fold over the heads in registers as the warp's exchanges add
 *   them: at each step 1, 2 … 16 apart a lane's own part and the one past it, within each 32 — then the two 32s' sums: the
 *   same tree, so nn's bits. A row's queries are read once a block, not once a warp of 16 pools, and a key's columns made
 *   floats once, not once a lane. */
#define NVIDIA_CUDA12__ZZPRIVATE_INDEX_LANES 256u     /* pools a block, a lane a pool */
#define NVIDIA_CUDA12__ZZPRIVATE_INDEX_LANES_BOUNDS __launch_bounds__(NVIDIA_CUDA12__ZZPRIVATE_INDEX_LANES)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_INDEX_LANES_BOUNDS void nvidia_cuda12__zzprivate_index_scores_pools(float* scores, uint64_t scores_row,
                                                                                                  const uint16_t* query, const uint16_t* weight,
                                                                                                  const uint16_t* pooled, uint64_t heads, uint64_t len0,
                                                                                                  uint64_t kpool, uint64_t rows, float scale) {
    const uint32_t D = 128u, H = 2u * NVIDIA_CUDA12__ZZPACKAGE_WARP, L = NVIDIA_CUDA12__ZZPRIVATE_INDEX_LANES, WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    __shared__ __align__(16) float qs[2u * NVIDIA_CUDA12__ZZPACKAGE_WARP][128];
    __shared__ float ws[2u * NVIDIA_CUDA12__ZZPACKAGE_WARP];
    const uint32_t tid = (uint32_t)nn__silicon__lane();
    const uint64_t spans = ((len0 + rows - 1u) / kpool + L - 1u) / L, b = nn__silicon__block();
    const uint64_t u = b / spans, base = (b - u * spans) * L, pools = (len0 + u) / kpool, p = base + tid;
    if (base >= pools) return;                                           /* the whole block alike */
    for (uint32_t i = tid; i < H * D; i += L) qs[i / D][i % D] = i / D < heads ? nn__silicon__half_to_float(query[u * heads * D + i]) : 0.0f;
    for (uint32_t i = tid; i < H; i += L) ws[i] = i < heads ? nn__silicon__half_to_float(weight[u * heads + i]) : 0.0f;
    __syncthreads();
    if (p >= pools) return;                                              /* past the block's one wait */
    float dot[2u * NVIDIA_CUDA12__ZZPACKAGE_WARP];
#pragma unroll
    for (uint32_t h = 0u; h < H; ++h) dot[h] = 0.0f;
    const uint4* kp = (const uint4*)(const void*)(pooled + p * D);
    for (uint32_t c8 = 0u; c8 < D / 8u; ++c8) {
        const uint4 kw = kp[c8];
        const uint32_t w4[4] = { kw.x, kw.y, kw.z, kw.w };
        float k[8];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            k[2u * i] = nn__silicon__half_to_float((uint16_t)(w4[i] & 0xFFFFu));
            k[2u * i + 1u] = nn__silicon__half_to_float((uint16_t)(w4[i] >> 16));
        }
#pragma unroll
        for (uint32_t h = 0u; h < H; ++h) {
            const float4 a = *(const float4*)&qs[h][8u * c8], e = *(const float4*)&qs[h][8u * c8 + 4u];
            dot[h] += a.x * k[0];
            dot[h] += a.y * k[1];
            dot[h] += a.z * k[2];
            dot[h] += a.w * k[3];
            dot[h] += e.x * k[4];
            dot[h] += e.y * k[5];
            dot[h] += e.z * k[6];
            dot[h] += e.w * k[7];
        }
    }
    const float per_head = 1.0f / nn__silicon__sqrtf((float)heads);
#pragma unroll
    for (uint32_t h = 0u; h < H; ++h) {
        float part = 0.0f;
        if (h < heads) {
            float x = dot[h];
            x *= scale;
            part += (x > 0.0f ? x : 0.0f) * ws[h] * per_head;
        }
        dot[h] = part;
    }
#pragma unroll
    for (uint32_t m = 1u; m < WARP; m <<= 1)
#pragma unroll
        for (uint32_t i = 0u; i < WARP; i += 2u * m) {
            dot[i] = dot[i] + dot[i + m];
            dot[WARP + i] = dot[WARP + i] + dot[WARP + i + m];
        }
    scores[u * scores_row + p] = dot[0] + dot[WARP];
}
/* Heads of 128, at most 64 of them — nn's block's lanes, two a lane past a warp's — queries and pools on 4 bytes; anything
 * else is nn's. */
static bool nvidia_cuda12__zzprivate_index_scores_fit(const uint16_t* query, const uint16_t* pooled, uint64_t heads, uint64_t dim) {
    return dim == 128u && heads != 0u && heads <= 2u * NVIDIA_CUDA12__ZZPACKAGE_WARP && ((uint64_t)(uintptr_t)query) % 4u == 0u
        && ((uint64_t)(uintptr_t)pooled) % 4u == 0u;
}
static void nvidia_cuda12__zzprivate_index_scores_launch(float* scores, uint64_t scores_row, const uint16_t* query, const uint16_t* weight,
                                                         const uint16_t* pooled, uint64_t heads, uint64_t len0, uint64_t kpool,
                                                         uint64_t rows, float scale) {
    const uint64_t G = NVIDIA_CUDA12__ZZPRIVATE_INDEX_POOLS, W = NVIDIA_CUDA12__ZZPRIVATE_INDEX_WARPS;
    const uint64_t items = rows * (((len0 + rows - 1u) / kpool + G - 1u) / G);
    const uint64_t want = (items + W - 1u) / W;
    const uint32_t blocks = want == 0u ? 1u : want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &scores_row, &query, &weight, &pooled, &heads, &len0, &kpool, &rows, &scale };
    const size_t sizes[] = { sizeof scores, sizeof scores_row, sizeof query, sizeof weight, sizeof pooled, sizeof heads, sizeof len0, sizeof kpool,
                             sizeof rows, sizeof scale };
    const uint64_t spans = ((len0 + rows - 1u) / kpool + NVIDIA_CUDA12__ZZPRIVATE_INDEX_LANES - 1u) / NVIDIA_CUDA12__ZZPRIVATE_INDEX_LANES;
    if (heads <= NVIDIA_CUDA12__ZZPACKAGE_WARP)
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_index_scores, "nvidia_cuda12__zzprivate_index_scores", blocks,
                            (uint32_t)(W * NVIDIA_CUDA12__ZZPACKAGE_WARP), args, sizes, 10u);
    else if (((uint64_t)(uintptr_t)pooled) % 16u == 0u && rows * spans <= 0x7FFFFFFFull)
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_index_scores_pools, "nvidia_cuda12__zzprivate_index_scores_pools",
                            (uint32_t)(rows * spans), NVIDIA_CUDA12__ZZPRIVATE_INDEX_LANES, args, sizes, 10u);
    else
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_index_scores_wide, "nvidia_cuda12__zzprivate_index_scores_wide", blocks,
                            (uint32_t)(W * NVIDIA_CUDA12__ZZPACKAGE_WARP), args, sizes, 10u);
}
static void nn_nvidia_cuda12__vector__attention_index_scores(float* scores, const uint16_t* query, const uint16_t* weight, const uint16_t* pooled,
                                                 uint64_t heads, uint64_t dim, uint64_t pools, float scale) {
    if (pools == 0u || !nvidia_cuda12__zzprivate_index_scores_fit(query, pooled, heads, dim)) {
        nn_base__vector__attention_index_scores(scores, query, weight, pooled, heads, dim, pools, scale);
        return;
    }
    nvidia_cuda12__zzprivate_index_scores_launch(scores, 0u, query, weight, pooled, heads, pools, 1u, 1u, scale);
}
static void nn_nvidia_cuda12__matrix__attention_index_scores(float* scores, uint64_t scores_row, const uint16_t* query, const uint16_t* weight,
                                                      const uint16_t* pooled, uint64_t heads, uint64_t dim, uint64_t len0,
                                                      uint64_t kpool, uint64_t rows, float scale) {
    if (rows == 0u || kpool == 0u || (len0 + rows - 1u) / kpool == 0u || !nvidia_cuda12__zzprivate_index_scores_fit(query, pooled, heads, dim)) {
        nn_base__matrix__attention_index_scores(scores, scores_row, query, weight, pooled, heads, dim, len0, kpool, rows, scale);
        return;
    }
    nvidia_cuda12__zzprivate_index_scores_launch(scores, scores_row, query, weight, pooled, heads, len0, kpool, rows, scale);
}

/* A score as a key that orders as the score does: larger floats, larger keys — nn's. */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_index_key(float f) {
    union { float f; uint32_t u; } cast;
    cast.f = f;
    return (cast.u & 0x80000000u) != 0u ? ~cast.u : (cast.u | 0x80000000u);
}

/* ⭐ THE TOP `k` OF `pools` SCORES, AS POSITIONS — nn's `nn__vector__attention_index_select` and `select_rows`: the `k`-th
 *   largest key, then the pools above it and those equal to it by lowest index, in index order — so `index` and `count`
 *   are nn's, to the bit. nn's body finds that key a bit at a time, 32 walks over every pool; here the block finds it a byte
 *   at a time, four walks, each counting the pools that match the bytes found so far into 256 bins in shared memory, the
 *   largest byte whose bin and those above it reach the rank still wanted taken, and the counts above it subtracted — the
 *   same key, since both are the `k`-th largest, and the pools above it the counts subtracted. The chosen are then written
 *   in runs of SELECT_RUN blocks of pools: a pool's place among the chosen is the count chosen below it in its warp (a
 *   ballot), in the warps and the blocks of pools before it in the run (their totals in shared memory) and in the runs
 *   before; an equal key is chosen while the equal keys below it, counted the same way, leave room. A lane reads
 *   SELECT_RUN scores a step, a block apart, so one block keeps that many reads in flight. Every thread of the block
 *   reaches each wait — the walks' bounds are the block's alike. */
#define NVIDIA_CUDA12__ZZPRIVATE_SELECT_RUN 8u
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_select_block(uint32_t* index, uint32_t* count, const float* scores,
                                                                              uint64_t pools, uint64_t k, uint64_t kpool,
                                                                              uint64_t tail_first, uint64_t tail) {
    const uint32_t WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP, RUN = NVIDIA_CUDA12__ZZPRIVATE_SELECT_RUN;
    __shared__ uint32_t bins[256];
    __shared__ uint32_t warp_same[NVIDIA_CUDA12__ZZPRIVATE_SELECT_RUN][NN__SILICON__LANES_MAX / NVIDIA_CUDA12__ZZPACKAGE_WARP];
    __shared__ uint32_t warp_take[NVIDIA_CUDA12__ZZPRIVATE_SELECT_RUN][NN__SILICON__LANES_MAX / NVIDIA_CUDA12__ZZPACKAGE_WARP];
    __shared__ uint32_t found[2];
    const uint32_t t = (uint32_t)threadIdx.x, lanes = (uint32_t)blockDim.x, warps = lanes / WARP;
    const uint32_t lane = t % WARP, warp = t / WARP, below = (1u << lane) - 1u;
    const uint64_t step = (uint64_t)lanes * RUN;
    const bool some = pools > k;
    uint32_t cut = 0u, mask = 0u, key[NVIDIA_CUDA12__ZZPRIVATE_SELECT_RUN];
    uint64_t want = k;
    if (some) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (uint32_t i = t; i < 256u; i += lanes) bins[i] = 0u;
            __syncthreads();
            for (uint64_t base = 0u; base < pools; base += step) {
                for (uint32_t j = 0u; j < RUN; ++j) {
                    const uint64_t p = base + (uint64_t)j * lanes + t;
                    key[j] = p < pools ? nvidia_cuda12__zzprivate_index_key(scores[p]) : 0u;
                }
                for (uint32_t j = 0u; j < RUN; ++j) {
                    const uint64_t p = base + (uint64_t)j * lanes + t;
                    if (p < pools && (key[j] & mask) == cut) atomicAdd(&bins[(key[j] >> (uint32_t)shift) & 255u], 1u);
                }
            }
            __syncthreads();
            if (t == 0u) {
                uint64_t above = 0u;
                uint32_t b = 255u;
                while (b > 0u && above + bins[b] < want) { above += bins[b]; --b; }
                found[0] = b; found[1] = (uint32_t)above;
            }
            __syncthreads();
            cut |= found[0] << (uint32_t)shift;
            mask |= 255u << (uint32_t)shift;
            want -= found[1];
            __syncthreads();
        }
    }
    const uint64_t ties = some ? want : 0u;               /* the equal keys taken; the rest of `k` lies above `cut` */
    uint64_t n = 0u, equal = 0u;                          /* the same in every thread: pools chosen, equal keys passed */
    uint32_t same_mask[NVIDIA_CUDA12__ZZPRIVATE_SELECT_RUN];
    for (uint64_t base = 0u; base < pools; base += step) {
        for (uint32_t j = 0u; j < RUN; ++j) {
            const uint64_t p = base + (uint64_t)j * lanes + t;
            key[j] = p < pools ? nvidia_cuda12__zzprivate_index_key(scores[p]) : 0u;
        }
        for (uint32_t j = 0u; j < RUN; ++j) {
            const uint64_t p = base + (uint64_t)j * lanes + t;
            same_mask[j] = __ballot_sync(0xFFFFFFFFu, p < pools && some && key[j] == cut);
            if (lane == 0u) warp_same[j][warp] = (uint32_t)__popc(same_mask[j]);
        }
        __syncthreads();
        uint64_t same_run = equal;                        /* the equal keys before block of pools `j`, then before this warp */
        for (uint32_t j = 0u; j < RUN; ++j) {
            const uint64_t p = base + (uint64_t)j * lanes + t;
            uint64_t before = same_run + (uint64_t)__popc(same_mask[j] & below);
            for (uint32_t w = 0u; w < warps; ++w) { if (w < warp) before += warp_same[j][w]; same_run += warp_same[j][w]; }
            const bool real = p < pools;
            const bool same = (same_mask[j] >> lane) & 1u;
            const bool take = real && (!some || key[j] > cut || (same && before < ties));
            const uint32_t take_mask = __ballot_sync(0xFFFFFFFFu, take);
            if (lane == 0u) warp_take[j][warp] = (uint32_t)__popc(take_mask);
            key[j] = take ? 1u + (uint32_t)__popc(take_mask & below) : 0u;   /* 1 + its place in the warp, or 0 */
        }
        __syncthreads();
        uint64_t take_run = n;
        for (uint32_t j = 0u; j < RUN; ++j) {
            const uint64_t p = base + (uint64_t)j * lanes + t;
            uint64_t before = take_run;
            for (uint32_t w = 0u; w < warps; ++w) { if (w < warp) before += warp_take[j][w]; take_run += warp_take[j][w]; }
            if (key[j] != 0u) {
                const uint64_t at = (before + key[j] - 1u) * kpool;
                for (uint64_t i = 0u; i < kpool; ++i) index[at + i] = (uint32_t)(p * kpool + i);
            }
        }
        n = take_run;
        equal = same_run;
        __syncthreads();
    }
    for (uint64_t i = t; i < tail; i += lanes) index[n * kpool + i] = (uint32_t)(tail_first + i);
    if (t == 0u) count[0] = (uint32_t)(n * kpool + tail);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_INDEX_BOUNDS void nvidia_cuda12__zzprivate_index_select(uint32_t* index, uint32_t* count, const float* scores,
                                                                                    uint64_t pools, uint64_t key, uint64_t kpool,
                                                                                    uint64_t tail_first, uint64_t tail) {
    if (nn__silicon__block() != 0u) return;
    nvidia_cuda12__zzprivate_select_block(index, count, scores, pools, key, kpool, tail_first, tail);
}
/* ⭐ THE SAME FOR `rows` ROWS AT ONCE — nn's `nn__matrix__attention_index_select`: a block a row, its unfinished pool's
 *   positions and its `tail` after them (ERNIE 5.5's window), each the kernel above's to the bit. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_INDEX_BOUNDS void nvidia_cuda12__zzprivate_index_select_rows(uint32_t* index, uint64_t index_row,
                                                                                         uint32_t* counts, const float* scores,
                                                                                         uint64_t scores_row, uint64_t key, uint64_t kpool,
                                                                                         uint64_t len0, uint64_t rows, uint64_t tail) {
    for (uint64_t u = nn__silicon__block(); u < rows; u += nn__silicon__blocks()) {
        const uint64_t len = len0 + u, pools = len / kpool;
        nvidia_cuda12__zzprivate_select_block(index + u * index_row, counts + u, scores + u * scores_row, pools, key, kpool,
                                                  pools * kpool, len - pools * kpool + tail);
    }
}
static void nn_nvidia_cuda12__vector__attention_index_select(uint32_t* index, uint32_t* count, const float* scores, uint64_t pools, uint64_t keys,
                                                 uint64_t kpool, uint64_t tail_first, uint64_t tail) {
    void* args[] = { &index, &count, &scores, &pools, &keys, &kpool, &tail_first, &tail };
    const size_t sizes[] = { sizeof index, sizeof count, sizeof scores, sizeof pools, sizeof keys, sizeof kpool, sizeof tail_first, sizeof tail };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_index_select, "nvidia_cuda12__zzprivate_index_select", 1u,
                        NN__SILICON__LANES_MAX, args, sizes, 8u);
}
static void nn_nvidia_cuda12__matrix__attention_index_select(uint32_t* index, uint64_t index_row, uint32_t* counts, const float* scores,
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
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_index_select_rows, "nvidia_cuda12__zzprivate_index_select_rows", blocks,
                        NN__SILICON__LANES_MAX, args, sizes, 10u);
}

/* ⭐ THE CHOSEN ROWS GATHERED, A WARP A POSITION — nn's `nn__matrix__attention_index_gather` (a sparse attention's keys and values, Flash-Next's
 *   and GLM 5.3 Flash's): row `u`'s `counts[u]` positions at `index + u·index_row`, each `row` halves of `src`, into
 *   `out + u·out_row` one after another, and nothing past a row's count written. nn's body walks every half of every row's
 *   `most` slots with a divide and a remainder each; here a warp takes one slot, returns at once past its row's count, and
 *   moves the position's halves 16 bytes a lane — a copy, so the bytes are nn's. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_INDEX_BOUNDS void nvidia_cuda12__zzprivate_index_gather_rows(uint16_t* out, uint64_t out_row,
                                                                                         const uint16_t* source, const uint32_t* index,
                                                                                         uint64_t index_row, const uint32_t* counts,
                                                                                         uint64_t most, uint64_t row, uint64_t rows) {
    const uint32_t WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % WARP, warp = (uint32_t)nn__silicon__lane() / WARP;
    const uint64_t warps = nn__silicon__lanes() / WARP, items = rows * most, wide = row / 8u;
    for (uint64_t x = (uint64_t)nn__silicon__block() * warps + warp; x < items; x += (uint64_t)nn__silicon__blocks() * warps) {
        const uint64_t u = x / most, i = x - u * most;
        if (i >= (uint64_t)counts[u]) continue;                              /* the same for every lane of the warp */
        const uint4* from = (const uint4*)(const void*)(source + (uint64_t)index[u * index_row + i] * row);
        uint4* to = (uint4*)(void*)(out + u * out_row + i * row);
        for (uint64_t c = lane; c < wide; c += WARP) to[c] = from[c];
    }
}
/* Rows of a multiple of 8 halves, and every row's start on 16 bytes; anything else is nn's. */
static bool nvidia_cuda12__zzprivate_index_gather_fit(const uint16_t* out, uint64_t out_row, const uint16_t* source, uint64_t row) {
    return row != 0u && row % 8u == 0u && out_row % 8u == 0u && ((uint64_t)(uintptr_t)out) % 16u == 0u
        && ((uint64_t)(uintptr_t)source) % 16u == 0u;
}
static void nn_nvidia_cuda12__matrix__attention_index_gather(uint16_t* out, uint64_t out_row, const uint16_t* source, const uint32_t* index,
                                                      uint64_t index_row, const uint32_t* counts, uint64_t most, uint64_t row,
                                                      uint64_t rows) {
    if (rows == 0u || most == 0u || !nvidia_cuda12__zzprivate_index_gather_fit(out, out_row, source, row)) {
        nn_base__matrix__attention_index_gather(out, out_row, source, index, index_row, counts, most, row, rows);
        return;
    }
    const uint64_t W = NVIDIA_CUDA12__ZZPRIVATE_INDEX_WARPS, want = (rows * most + W - 1u) / W;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &out_row, &source, &index, &index_row, &counts, &most, &row, &rows };
    const size_t sizes[] = { sizeof out, sizeof out_row, sizeof source, sizeof index, sizeof index_row, sizeof counts, sizeof most,
                             sizeof row, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_index_gather_rows, "nvidia_cuda12__zzprivate_index_gather_rows", blocks,
                        (uint32_t)(W * NVIDIA_CUDA12__ZZPACKAGE_WARP), args, sizes, 9u);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_INDEX_CUH */
