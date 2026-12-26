#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_ATTENTION_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_ATTENTION_CUH
/* ══ attention's DOORS, RUN FASTER — nvidia_cuda12 ═══════════════════════════════════════════════════════════
 * nn's attention doors (`nn/cpu/opcodes/attention__abi.cuh`), where this family covers them: a prompt's rows over the
 * window, causally — the scores through `mma.sync`, the mix in nn's own order; a latent's grouped scores in tiles and its
 * mix over rows of their own, both nn's to the bit; MLA's absorb and expand, a row or many. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ══ ⭐⭐ THE MIX IN nn's CHUNKS (NN-274, ▶ nn's `NN__ATTENTION__SUM_CHUNK`) ═════════════════════════════════════════════
 * nn sums a head's element of the mix over its positions in chunks of 256 from the first — each chunk's terms in order, then
 *   the chunks' sums in order, chunk 0's the sum itself — so a chunk's sum is a family's to make alongside the others'. Every mix door here is one job:
 *   row `u`'s weights at `p + u·p_row`, its head `h`'s `len_u` of them from `h · len_u`; its values fp16 rows at
 *   `v + u·v_row` (position `t` of kv head `g` at `(t·kv_heads + g)·D`) or a TurboQuant tier's codes (row `t·kv_heads + g`,
 *   each element `scale · level` as nn's); its answer a half at `out + u·o_row + h·D + e` or a residual's `acc`
 *   (`res + (u·q_heads + h)·(D + 2) + 2 + e`). Each term `__fmaf_rn(w, value, part)` onto its chunk's sum from 0 — nn's
 *   `nn_base__float__multiply_add` — then the chunks' sums added in order (`__fadd_rn`, chunk 0's taken as it is).
 *   A thread a (chain, chunk) — or a tile of them — leaves its chunk's sum in card memory the family keeps, and a second
 *   launch adds a chain's chunks in turn; where that memory cannot be had, or the rows' lengths are the card's to read,
 *   a thread a chain walks its chunks itself. The two give the same bits: the same terms, the same order. */
typedef struct nvidia_cuda12__chunk_job {
    uint16_t* out; uint64_t o_row;            /* halves out, or null */
    float* res;                               /* a residual's `acc` out, or null */
    const float* p; uint64_t p_row, p_hs;     /* head `h`'s weights at `h · p_hs`, or `h · len_u` where 0 */
    const uint16_t* v; uint64_t v_row;        /* fp16 values, or null */
    const uint8_t* codes; const uint16_t* scales; uint64_t d;   /* a TurboQuant tier's, `d` its width */
    const uint32_t* lens; uint64_t len0, step;   /* row `u`'s length: `lens[u]`, or `len0 + u·step` */
    uint64_t q_heads, kv_heads, D, rows, chunks;  /* `chunks` the longest row's */
    float* part;                              /* the chunks' sums, `((u·q_heads + h)·chunks + c)·D + e`; null: a thread walks a chain */
    unsigned int* over;
    uint64_t vk;                              /* the kv heads the fp16 values hold where a group runs as several (0: `kv_heads`) */
} nvidia_cuda12__chunk_job;
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK NN__ATTENTION__SUM_CHUNK
static __device__ __forceinline__ uint64_t nvidia_cuda12__zzprivate_chunk_len(const nvidia_cuda12__chunk_job* j, uint64_t u) {
    return j->lens ? (uint64_t)j->lens[u] : j->len0 + u * j->step;
}
/* A group of more heads than the kernels take runs as several groups of `NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SPLIT` (`kv_heads` its
 *   groups, `vk` the kv heads the values hold): group `g`'s heads are its heads, its values its kv head's — each chain's terms
 *   and their order the same, only which block reads which values changes. The fp16 values' place of group `g`'s kv head and
 *   a position's stride, `vk` 0 the job's own kv heads. */
static __device__ __forceinline__ uint64_t nvidia_cuda12__zzprivate_value_head(const nvidia_cuda12__chunk_job* j, uint64_t g) {
    return j->vk ? g / (j->kv_heads / j->vk) : g;
}
static __device__ __forceinline__ uint64_t nvidia_cuda12__zzprivate_value_stride(const nvidia_cuda12__chunk_job* j) {
    return (j->vk ? j->vk : j->kv_heads) * j->D;
}
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK_G 16u     /* the most query heads a kv head this takes at once; a larger group runs split */
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SPLIT 8u  /* a split group's heads: the tile's and the rows' most */
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SPLIT_G 64u   /* the most query heads a kv head split */
/* The group of kv head `g`'s chains at (u, e) over positions `t0 .. t1`, each in turn: a value read once for every head. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_chunk_sums(const nvidia_cuda12__chunk_job* j, uint64_t u, uint64_t g, uint64_t e,
                                                                           uint64_t len, uint64_t t0, uint64_t t1, float* part) {
    const uint64_t G = j->q_heads / j->kv_heads, hs = j->p_hs ? j->p_hs : len;
    const float* w = j->p + u * j->p_row + g * G * hs;
#pragma unroll
    for (uint32_t k = 0u; k < NVIDIA_CUDA12__ZZPRIVATE_CHUNK_G; ++k) part[k] = 0.0f;
    if (j->codes) {
        const uint64_t row_bytes = nn__turboquant__row_bytes(j->d, j->D), per = 16u / j->d, mask = (1u << (uint32_t)j->d) - 1u;
        const uint16_t* levels = nn_base__turboquant__levels(j->d);
        const uint64_t at = (e / per) * 2u, shift = j->d * (e % per);
        for (uint64_t t = t0; t < t1; ++t) {
            const uint64_t row = t * j->kv_heads + g;
            const uint8_t* r = j->codes + row * row_bytes;
            const uint32_t unit = (uint32_t)r[at] | ((uint32_t)r[at + 1u] << 8);
            const float value = __fmul_rn(nn__silicon__half_to_float(j->scales[row]), nn__silicon__half_to_float(levels[(unit >> shift) & mask]));
#pragma unroll
            for (uint32_t k = 0u; k < NVIDIA_CUDA12__ZZPRIVATE_CHUNK_G; ++k) {
                if (k >= G) break;
                part[k] = __fmaf_rn(w[k * hs + t], value, part[k]);
            }
        }
    } else {
        const uint16_t* vg = j->v + u * j->v_row + nvidia_cuda12__zzprivate_value_head(j, g) * j->D + e;
        const uint64_t stride = nvidia_cuda12__zzprivate_value_stride(j);
        for (uint64_t t = t0; t < t1; ++t) {
            const float value = nn__silicon__half_to_float(vg[t * stride]);
#pragma unroll
            for (uint32_t k = 0u; k < NVIDIA_CUDA12__ZZPRIVATE_CHUNK_G; ++k) {
                if (k >= G) break;
                part[k] = __fmaf_rn(w[k * hs + t], value, part[k]);
            }
        }
    }
}
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_chunk_write(const nvidia_cuda12__chunk_job* j, uint64_t u, uint64_t h, uint64_t e, float sum) {
    if (j->out) j->out[u * j->o_row + h * j->D + e] = nn_base__half__from_float(sum, j->over);
    else j->res[(u * j->q_heads + h) * NN__ATTENTION__RESIDUAL_FLOATS(j->D) + 2u + e] = sum;
}
/* A thread a (row, kv head, element): its group's chains, their chunks in turn (`part` null); or a thread a (row, kv head,
 *   element, chunk), each head's chunk sum into `part`. */
static __global__ void nvidia_cuda12__zzprivate_chunk_mix(nvidia_cuda12__chunk_job j) {
    const uint64_t G = j.q_heads / j.kv_heads, places = j.rows * j.kv_heads * j.D, items = j.part ? places * j.chunks : places;
    float part[NVIDIA_CUDA12__ZZPRIVATE_CHUNK_G], sum[NVIDIA_CUDA12__ZZPRIVATE_CHUNK_G];
    for (uint64_t it = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < items;
         it += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t e = it % j.D, rest = it / j.D;
        if (j.part) {
            const uint64_t c = rest % j.chunks, place = rest / j.chunks, g = place % j.kv_heads, u = place / j.kv_heads;
            const uint64_t len = nvidia_cuda12__zzprivate_chunk_len(&j, u), t0 = c * NVIDIA_CUDA12__ZZPRIVATE_CHUNK;
            if (t0 >= len) continue;
            const uint64_t t1 = len - t0 < NVIDIA_CUDA12__ZZPRIVATE_CHUNK ? len : t0 + NVIDIA_CUDA12__ZZPRIVATE_CHUNK;
            nvidia_cuda12__zzprivate_chunk_sums(&j, u, g, e, len, t0, t1, part);
#pragma unroll
            for (uint32_t k = 0u; k < NVIDIA_CUDA12__ZZPRIVATE_CHUNK_G; ++k) {
                if (k >= G) break;
                j.part[((u * j.q_heads + g * G + k) * j.chunks + c) * j.D + e] = part[k];
            }
        } else {
            const uint64_t g = rest % j.kv_heads, u = rest / j.kv_heads, len = nvidia_cuda12__zzprivate_chunk_len(&j, u);
#pragma unroll
            for (uint32_t k = 0u; k < NVIDIA_CUDA12__ZZPRIVATE_CHUNK_G; ++k) sum[k] = 0.0f;
            for (uint64_t t0 = 0u; t0 < len; t0 += NVIDIA_CUDA12__ZZPRIVATE_CHUNK) {
                const uint64_t t1 = len - t0 < NVIDIA_CUDA12__ZZPRIVATE_CHUNK ? len : t0 + NVIDIA_CUDA12__ZZPRIVATE_CHUNK;
                nvidia_cuda12__zzprivate_chunk_sums(&j, u, g, e, len, t0, t1, part);
#pragma unroll
                for (uint32_t k = 0u; k < NVIDIA_CUDA12__ZZPRIVATE_CHUNK_G; ++k) sum[k] = t0 == 0u ? part[k] : __fadd_rn(sum[k], part[k]);
            }
#pragma unroll
            for (uint32_t k = 0u; k < NVIDIA_CUDA12__ZZPRIVATE_CHUNK_G; ++k) {
                if (k >= G) break;
                nvidia_cuda12__zzprivate_chunk_write(&j, u, g * G + k, e, sum[k]);
            }
        }
    }
}
/* ⭐ …A CHUNK OF A DECODED POSITION AS A TILE: a block a (row, kv head, 32 columns, chunk) — the chunk's values for its columns
 *   staged once into shared memory, coalesced, as floats (each nn's: a half widened, or `scale · level`), and its group's
 *   weights there; one wait (`STAGING`'s `chunk_mix_tile`); then a thread a (head, column) chain over the chunk, each term
 *   `fmaf(w, value, part)` in turn — the same terms in the same order, so the same bits as a thread's own walk. */
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS 32u
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK_TILE_G 8u      /* the most query heads a kv head the tile takes */
template <bool CODED>
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK_BOUNDS __launch_bounds__(NVIDIA_CUDA12__ZZPRIVATE_CHUNK_TILE_G * NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_CHUNK_BOUNDS void nvidia_cuda12__zzprivate_chunk_mix_tile(nvidia_cuda12__chunk_job j) {
    /* the values as floats (a TurboQuant tier's `scale · level`) or as the halves they are, widened as a chain reads them */
    __shared__ __align__(16) float vs[CODED ? NVIDIA_CUDA12__ZZPRIVATE_CHUNK : 1u][NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS];
    __shared__ __align__(16) uint16_t vh[CODED ? 1u : NVIDIA_CUDA12__ZZPRIVATE_CHUNK][NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS];
    __shared__ float ws[NVIDIA_CUDA12__ZZPRIVATE_CHUNK_TILE_G][NVIDIA_CUDA12__ZZPRIVATE_CHUNK];
    const uint32_t C = NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS, tid = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint64_t G = j.q_heads / j.kv_heads, tiles = j.D / C;
    const uint64_t b = nn__silicon__block(), c = b % j.chunks, ct = (b / j.chunks) % tiles, g = (b / j.chunks / tiles) % j.kv_heads;
    const uint64_t u = b / j.chunks / tiles / j.kv_heads, len = nvidia_cuda12__zzprivate_chunk_len(&j, u), t0 = c * NVIDIA_CUDA12__ZZPRIVATE_CHUNK;
    if (t0 >= len) return;                                     /* the whole block alike */
    const uint32_t n = (uint32_t)(len - t0 < NVIDIA_CUDA12__ZZPRIVATE_CHUNK ? len - t0 : NVIDIA_CUDA12__ZZPRIVATE_CHUNK);
    const uint64_t hs = j.p_hs ? j.p_hs : len, e0 = ct * C;
    const float* w = j.p + u * j.p_row + g * G * hs + t0;
    for (uint32_t i = tid; i < (uint32_t)G * n; i += lanes) ws[i / n][i % n] = w[(i / n) * hs + i % n];
    if (CODED) {
        const uint64_t row_bytes = nn__turboquant__row_bytes(j.d, j.D), per = 16u / j.d, mask = (1u << (uint32_t)j.d) - 1u;
        const uint16_t* levels = nn_base__turboquant__levels(j.d);
        for (uint32_t i = tid; i < n * C; i += lanes) {
            const uint32_t t = i / C, col = i % C;
            const uint64_t e = e0 + col, row = (t0 + t) * j.kv_heads + g;
            const uint8_t* r = j.codes + row * row_bytes;
            const uint32_t unit = (uint32_t)r[(e / per) * 2u] | ((uint32_t)r[(e / per) * 2u + 1u] << 8);
            vs[t][col] = __fmul_rn(nn__silicon__half_to_float(j.scales[row]), nn__silicon__half_to_float(levels[(unit >> (j.d * (e % per))) & mask]));
        }
    } else {                                                   /* eight halves a load: a position's 32 columns are four */
        const uint16_t* vg = j.v + u * j.v_row + nvidia_cuda12__zzprivate_value_head(&j, g) * j.D + e0;
        const uint64_t stride = nvidia_cuda12__zzprivate_value_stride(&j);
        for (uint32_t i = tid; i < n * (C / 8u); i += lanes)              /* every copy issued, then one wait for them all */
            nvidia_cuda12__zzpackage_copy16(&vh[i / (C / 8u)][8u * (i % (C / 8u))], vg + (t0 + i / (C / 8u)) * stride + 8u * (i % (C / 8u)), true);
        nvidia_cuda12__zzpackage_copies_issued();
        nvidia_cuda12__zzpackage_copies_landed(0u);
    }
    __syncthreads();
    const uint32_t k = tid / C, col = tid % C;
    if (k >= G) return;
    /* eight positions' operands read, then their terms added in turn: the loads in flight together, the chain nn's */
    float part = 0.0f;
    uint32_t t = 0u;
    for (; t + 8u <= n; t += 8u) {
        float wv[8], xv[8];
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            wv[i] = ws[k][t + i];
            xv[i] = CODED ? vs[t + i][col] : nn__silicon__half_to_float(vh[t + i][col]);
        }
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) part = __fmaf_rn(wv[i], xv[i], part);
    }
    for (; t < n; ++t) part = __fmaf_rn(ws[k][t], CODED ? vs[t][col] : nn__silicon__half_to_float(vh[t][col]), part);
    j.part[((u * j.q_heads + g * G + k) * j.chunks + c) * j.D + e0 + col] = part;
}
/* ⭐ …AND OVER A TURBOQUANT TIER, A WARP A CHUNK: a warp a (run of `RG` rows, kv head, chunk), eight warps a block; a lane
 *   `E = head_dim / 32` of a position's elements, its codes one load of `E · d / 8` bytes (element `i` of the lane at bit
 *   `i · d` of that word, the containers little-endian), each `scale · level` as nn's, and added into every chain of its
 *   elements — the group's heads of each row in the run, `slots · E` at most 32 — each chain's terms `fmaf(w, value, part)`
 *   in turn, the tile's terms in its order. A position's weights are the same address for every lane. No wait. */
/* chains a lane: 32 — `MEASURED` (BENCH_ATTENTION_ONLY, the 5060 Ti, the coded mix): 64 spills and doubles the long tiers'
 * time (24 heads over 8 at 90,000 positions 547 us -> 1,122) */
#define NVIDIA_CUDA12__ZZPRIVATE_CODED_CHAINS 32u
#define NVIDIA_CUDA12__ZZPRIVATE_CODED_WARPS 8u
/* positions read ahead of their adds: 8 — `MEASURED` (the same bench, µs at 28,672 positions 8 and 4 bits and 90,000): 4
 * ahead 72.1 · 68.8 · 551.9, 8 69.8 · 64.7 · 547.0, 16 76.9 · 69.7 · 462.8, 32 85.1 · 72.0 · 651.6; main's sliced mix 68.5 · 90.0 · 586.5 */
#define NVIDIA_CUDA12__ZZPRIVATE_CODED_AHEAD 8u
/* warps from which a tier takes this kernel (its rows · kv heads · chunks), a shorter one the column tile: 32 — `MEASURED`
 * (BENCH_ATTENTION_ONLY, the 5060 Ti; µs, this kernel against the tile): 16 heads over 2, 128 wide, 517 positions (4 warps)
 * 62.6 against 22.1; 256 wide, 1,681 positions (14) 47.1 against 38.8; and the 35B at 16,037 positions
 * (src_runtime_bench.py, auto) decoded 54.29 tokens/s at 32 against 50.26 at 256 (main 58.44) */
#define NVIDIA_CUDA12__ZZPRIVATE_CODED_FROM 32u
template <uint32_t E, uint32_t D>
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_coded_chunk(const nvidia_cuda12__chunk_job& j, uint64_t u0, uint32_t first, uint32_t slots,
                                                                           uint64_t g, uint64_t c, uint32_t lane, const float* lv) {
    constexpr uint32_t B = E * D / 8u, MASK = (1u << D) - 1u, S = NVIDIA_CUDA12__ZZPRIVATE_CODED_CHAINS / E;
    const uint64_t G = j.q_heads / j.kv_heads, t0 = c * NVIDIA_CUDA12__ZZPRIVATE_CHUNK, row_bytes = (uint64_t)E * 32u * D / 8u;
    const uint64_t stride = j.kv_heads * row_bytes;
    const uint8_t* cc = j.codes + (t0 * j.kv_heads + g) * row_bytes + (uint64_t)lane * B;
    const uint16_t* sp = j.scales + t0 * j.kv_heads + g;
    const float* w[S];
    uint32_t m[S];
    float part[S][E];
#pragma unroll
    for (uint32_t sl = 0u; sl < S; ++sl) {
        m[sl] = 0u;
        w[sl] = j.p;
#pragma unroll
        for (uint32_t i = 0u; i < E; ++i) part[sl][i] = 0.0f;
        if (sl < slots) {
            const uint64_t u = u0 + (first + sl) / G, k = (first + sl) % G, len = nvidia_cuda12__zzprivate_chunk_len(&j, u), hs = j.p_hs ? j.p_hs : len;
            m[sl] = t0 >= len ? 0u : (uint32_t)(len - t0 < NVIDIA_CUDA12__ZZPRIVATE_CHUNK ? len - t0 : NVIDIA_CUDA12__ZZPRIVATE_CHUNK);
            w[sl] = j.p + u * j.p_row + (g * G + k) * hs + t0;
        }
    }
    uint32_t n = 0u;
#pragma unroll
    for (uint32_t sl = 0u; sl < S; ++sl) n = m[sl] > n ? m[sl] : n;
    for (uint32_t t = 0u; t < n; t += NVIDIA_CUDA12__ZZPRIVATE_CODED_AHEAD) {
        uint64_t word[NVIDIA_CUDA12__ZZPRIVATE_CODED_AHEAD];
        uint16_t scale[NVIDIA_CUDA12__ZZPRIVATE_CODED_AHEAD];
#pragma unroll
        for (uint32_t q = 0u; q < NVIDIA_CUDA12__ZZPRIVATE_CODED_AHEAD; ++q) {
            const bool in = t + q < n;
            const uint8_t* r = cc + (uint64_t)(t + q) * stride;
            word[q] = !in ? 0u : B == 2u ? (uint64_t)*(const uint16_t*)(const void*)r : B == 4u ? (uint64_t)*(const uint32_t*)(const void*)r
                                                                                         : *(const uint64_t*)(const void*)r;
            scale[q] = in ? sp[(uint64_t)(t + q) * j.kv_heads] : (uint16_t)0u;
        }
#pragma unroll
        for (uint32_t q = 0u; q < NVIDIA_CUDA12__ZZPRIVATE_CODED_AHEAD; ++q) {
            const float sc = nn__silicon__half_to_float(scale[q]);
            float value[E];
#pragma unroll
            for (uint32_t i = 0u; i < E; ++i) value[i] = __fmul_rn(sc, lv[(uint32_t)(word[q] >> (i * D)) & MASK]);
#pragma unroll
            for (uint32_t sl = 0u; sl < S; ++sl) {
                if (t + q >= m[sl]) continue;
                const float wt = w[sl][t + q];
#pragma unroll
                for (uint32_t i = 0u; i < E; ++i) part[sl][i] = __fmaf_rn(wt, value[i], part[sl][i]);
            }
        }
    }
#pragma unroll
    for (uint32_t sl = 0u; sl < S; ++sl) {
        if (m[sl] == 0u) continue;
        float* out = j.part + (((u0 + (first + sl) / G) * j.q_heads + g * G + (first + sl) % G) * j.chunks + c) * j.D + (uint64_t)lane * E;
#pragma unroll
        for (uint32_t i = 0u; i < E; ++i) out[i] = part[sl][i];
    }
}
#define NVIDIA_CUDA12__ZZPRIVATE_CODED_BOUNDS __launch_bounds__(256)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_CODED_BOUNDS void nvidia_cuda12__zzprivate_chunk_mix_coded(nvidia_cuda12__chunk_job j, uint64_t RG) {
    __shared__ float lv[256];
    const uint32_t tid = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes(), lane = tid % 32u, warp = tid / 32u;
    const uint32_t d = (uint32_t)j.d;
    const uint16_t* levels = nn_base__turboquant__levels(j.d);
    for (uint32_t i = tid; i < (1u << d); i += lanes) lv[i] = nn__silicon__half_to_float(levels[i]);
    __syncthreads();
    const uint64_t G = j.q_heads / j.kv_heads, runs = (j.rows + RG - 1u) / RG, cb = (j.chunks + NVIDIA_CUDA12__ZZPRIVATE_CODED_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_CODED_WARPS;
    const uint64_t SG = NVIDIA_CUDA12__ZZPRIVATE_CODED_CHAINS / (j.D / 32u);          /* chains' heads a warp */
    const uint64_t parts = RG * G > SG ? (RG * G + SG - 1u) / SG : 1u;               /* a large group's heads in turns of warps */
    const uint64_t b = nn__silicon__block(), c = (b % cb) * NVIDIA_CUDA12__ZZPRIVATE_CODED_WARPS + warp, g = (b / cb) % j.kv_heads;
    const uint64_t sp = (b / cb / j.kv_heads) % parts, rb = b / cb / j.kv_heads / parts;
    if (rb >= runs || c >= j.chunks) return;
    const uint64_t u0 = rb * RG, un = j.rows - u0 < RG ? j.rows - u0 : RG, all = un * G, first = sp * SG;
    if (first >= all) return;
    const uint32_t slots = (uint32_t)(all - first < SG ? all - first : SG);
    if (j.D == 128u) {
        if (d == 4u) nvidia_cuda12__zzprivate_coded_chunk<4u, 4u>(j, u0, (uint32_t)first, slots, g, c, lane, lv);
        else nvidia_cuda12__zzprivate_coded_chunk<4u, 8u>(j, u0, (uint32_t)first, slots, g, c, lane, lv);
    } else {
        if (d == 4u) nvidia_cuda12__zzprivate_coded_chunk<8u, 4u>(j, u0, (uint32_t)first, slots, g, c, lane, lv);
        else nvidia_cuda12__zzprivate_coded_chunk<8u, 8u>(j, u0, (uint32_t)first, slots, g, c, lane, lv);
    }
}
/* ⭐ …AND OVER FP16 VALUES, THE NEXT ROWS ON THEIR WAY WHILE THESE ARE ADDED: a block a (row, kv head, `CB` columns — whole
 *   value rows where the group is small, 128 of them for Inkling's three heads — and `KC` consecutive chunks), the chunks walked
 *   `SUB` positions a stage through two buffers: a stage's values (sixteen bytes a copy, a row's columns together) and its
 *   group's weights (four bytes a copy) issued with `cp.async` before the stage before it is added, so the card's memory is
 *   read while a stage is added, whole rows of it at once (`MEASURED` the motive: a tile of 32 columns at half the 5060 Ti's
 *   bandwidth, its loads and its adds in turn). A thread a (head, column) chain carries its chunk's sum across the chunk's
 *   stages and writes it at the chunk's end: the same terms in the same order, the same bits. The waits: each stage's copies
 *   landed, then the block; and the block again before a buffer is copied into (`STAGING`'s `chunk_mix_stream`). */
/* chunks a block: one — `MEASURED` (BENCH_DECODE_MIX_ONLY, the 5060 Ti, Inkling's 24 heads over 8 at 1,024 · 4,096 · 20,000 ·
 * 65,536 positions): 12.9 · 26.2 · 117.4 · 364.0 µs at one, 17.9 · 25.7 · 117.8 · 365.3 at two, 27.9 · 48.5 · 139.7 · 378.7 at
 * eight — a block's four stages of its chunk already keep the copies ahead, and more chunks a block leave the card fewer */
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK_KC 1u
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SUB 64u     /* positions a stage */
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK_CB 128u     /* the most columns a block */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_copy4(void* shared, const void* global, bool valid);   /* below */
/* Stage `si` of the block's walk — positions `t0 .. t0 + n` — into a buffer. */
template <uint32_t GM>
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_chunk_stage(uint16_t (*vh)[NVIDIA_CUDA12__ZZPRIVATE_CHUNK_CB], float (*ws)[NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SUB],
                                                                            const nvidia_cuda12__chunk_job* j, uint64_t u, uint64_t g, uint64_t e0, uint32_t CB,
                                                                            uint64_t len, uint64_t t0, uint32_t n, uint32_t tid, uint32_t lanes) {
    const uint64_t G = j->q_heads / j->kv_heads, hs = j->p_hs ? j->p_hs : len, stride = nvidia_cuda12__zzprivate_value_stride(j);
    const uint32_t runs = CB / 8u;
    const uint16_t* vg = j->v + u * j->v_row + nvidia_cuda12__zzprivate_value_head(j, g) * j->D + e0;
    for (uint32_t i = tid; i < n * runs; i += lanes)
        nvidia_cuda12__zzpackage_copy16(&vh[i / runs][8u * (i % runs)], vg + (t0 + i / runs) * stride + 8u * (i % runs), true);
    const float* w = j->p + u * j->p_row + g * G * hs + t0;
    for (uint32_t i = tid; i < (uint32_t)G * n; i += lanes) nvidia_cuda12__zzprivate_copy4(&ws[i / n][i % n], w + (i / n) * hs + i % n, true);
    nvidia_cuda12__zzpackage_copies_issued();
}
#define NVIDIA_CUDA12__ZZPRIVATE_STREAM_BOUNDS __launch_bounds__(512)
template <uint32_t GM>
static __global__ NVIDIA_CUDA12__ZZPRIVATE_STREAM_BOUNDS void nvidia_cuda12__zzprivate_chunk_mix_stream(nvidia_cuda12__chunk_job j) {
    __shared__ __align__(16) uint16_t vh[2][NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SUB][NVIDIA_CUDA12__ZZPRIVATE_CHUNK_CB];
    __shared__ __align__(16) float ws[2][GM][NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SUB];
    const uint32_t KC = NVIDIA_CUDA12__ZZPRIVATE_CHUNK_KC, SUB = NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SUB, CH = (uint32_t)NVIDIA_CUDA12__ZZPRIVATE_CHUNK;
    const uint32_t tid = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint64_t G = j.q_heads / j.kv_heads;
    const uint32_t CB = (uint32_t)(lanes / G), tiles = (uint32_t)(j.D / CB);
    const uint64_t groups = (j.chunks + KC - 1u) / KC;
    const uint64_t b = nn__silicon__block(), cg = b % groups, ct = (b / groups) % tiles, g = (b / groups / tiles) % j.kv_heads;
    const uint64_t u = b / groups / tiles / j.kv_heads, len = nvidia_cuda12__zzprivate_chunk_len(&j, u), e0 = (uint64_t)ct * CB;
    const uint64_t first = cg * KC * CH;
    if (first >= len) return;                                  /* the whole block alike */
    const uint64_t last = first + (uint64_t)KC * CH < len ? first + (uint64_t)KC * CH : len;
    const uint32_t stages = (uint32_t)((last - first + SUB - 1u) / SUB);
    const uint32_t k = tid / CB, col = tid % CB;
    nvidia_cuda12__zzprivate_chunk_stage<GM>(vh[0], ws[0], &j, u, g, e0, CB, len, first,
                                             (uint32_t)(last - first < SUB ? last - first : SUB), tid, lanes);
    float part = 0.0f;
    for (uint32_t q = 0u; q < stages; ++q) {
        const uint64_t t0 = first + (uint64_t)q * SUB;
        const uint32_t n = (uint32_t)(last - t0 < SUB ? last - t0 : SUB);
        const bool ahead = q + 1u < stages;
        if (ahead) {
            const uint64_t t1 = t0 + SUB;
            nvidia_cuda12__zzprivate_chunk_stage<GM>(vh[(q + 1u) % 2u], ws[(q + 1u) % 2u], &j, u, g, e0, CB, len, t1,
                                                     (uint32_t)(last - t1 < SUB ? last - t1 : SUB), tid, lanes);
        }
        nvidia_cuda12__zzpackage_copies_landed(ahead ? 1u : 0u);
        __syncthreads();
        if (k < G) {
            const uint16_t (*xv)[NVIDIA_CUDA12__ZZPRIVATE_CHUNK_CB] = vh[q % 2u];
            const float* wk = ws[q % 2u][k];
            uint32_t t = 0u;
            for (; t + 8u <= n; t += 8u) {
                float wv[8], x[8];
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) { wv[i] = wk[t + i]; x[i] = nn__silicon__half_to_float(xv[t + i][col]); }
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) part = __fmaf_rn(wv[i], x[i], part);
            }
            for (; t < n; ++t) part = __fmaf_rn(wk[t], nn__silicon__half_to_float(xv[t][col]), part);
            const uint64_t end = t0 + n;
            if (end % CH == 0u || end == len) {                /* a chunk's end: its sum written, the next from 0 */
                const uint64_t c = (end - 1u) / CH;
                j.part[((u * j.q_heads + g * G + k) * j.chunks + c) * j.D + e0 + col] = part;
                part = 0.0f;
            }
        }
        __syncthreads();                                       /* this buffer read before the stage after next is copied into it */
    }
}
/* ⭐ …AND A ROW'S WHOLE LENGTH IN ONE BLOCK, WHERE NO CARD MEMORY HOLDS THE CHUNKS' SUMS: a block a (row, kv head, `CB`
 *   columns), the stream's stages from the row's first position to its last — each chunk's chain the stream's, from 0 in
 *   position order — and the chunks added as `chunk_add` adds them, chunk 0's the sum, then each next by `__fadd_rn`: the
 *   same terms in the same order as the two launches and as `chunk_mix`'s thread a chain, so the same bits, written as
 *   they write them. A row of no positions writes 0, as they do. The waits the stream's (`STAGING`'s `chunk_mix_walk`). */
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK_WALK_G 8u   /* the most query heads a kv head the walk takes */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_STREAM_BOUNDS void nvidia_cuda12__zzprivate_chunk_mix_walk(nvidia_cuda12__chunk_job j) {
    __shared__ __align__(16) uint16_t vh[2][NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SUB][NVIDIA_CUDA12__ZZPRIVATE_CHUNK_CB];
    __shared__ __align__(16) float ws[2][NVIDIA_CUDA12__ZZPRIVATE_CHUNK_WALK_G][NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SUB];
    const uint32_t SUB = NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SUB, CH = (uint32_t)NVIDIA_CUDA12__ZZPRIVATE_CHUNK;
    const uint32_t tid = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint64_t G = j.q_heads / j.kv_heads;
    const uint32_t CB = (uint32_t)(lanes / G), tiles = (uint32_t)(j.D / CB);
    const uint64_t b = nn__silicon__block(), ct = b % tiles, g = (b / tiles) % j.kv_heads, u = b / tiles / j.kv_heads;
    const uint64_t len = nvidia_cuda12__zzprivate_chunk_len(&j, u), e0 = (uint64_t)ct * CB;
    const uint32_t k = tid / CB, col = tid % CB;
    if (len == 0u) {                                           /* the whole block alike */
        if (k < G) nvidia_cuda12__zzprivate_chunk_write(&j, u, g * G + k, e0 + col, 0.0f);
        return;
    }
    const uint64_t stages = (len + SUB - 1u) / SUB;
    nvidia_cuda12__zzprivate_chunk_stage<NVIDIA_CUDA12__ZZPRIVATE_CHUNK_WALK_G>(vh[0], ws[0], &j, u, g, e0, CB, len, 0u,
                                                                              (uint32_t)(len < SUB ? len : SUB), tid, lanes);
    float part = 0.0f, sum = 0.0f;
    for (uint64_t q = 0u; q < stages; ++q) {
        const uint64_t t0 = q * SUB;
        const uint32_t n = (uint32_t)(len - t0 < SUB ? len - t0 : SUB);
        const bool ahead = q + 1u < stages;
        if (ahead) {
            const uint64_t t1 = t0 + SUB;
            nvidia_cuda12__zzprivate_chunk_stage<NVIDIA_CUDA12__ZZPRIVATE_CHUNK_WALK_G>(vh[(q + 1u) % 2u], ws[(q + 1u) % 2u], &j, u, g, e0, CB, len, t1,
                                                                                      (uint32_t)(len - t1 < SUB ? len - t1 : SUB), tid, lanes);
        }
        nvidia_cuda12__zzpackage_copies_landed(ahead ? 1u : 0u);
        __syncthreads();
        if (k < G) {
            const uint16_t (*xv)[NVIDIA_CUDA12__ZZPRIVATE_CHUNK_CB] = vh[q % 2u];
            const float* wk = ws[q % 2u][k];
            uint32_t t = 0u;
            for (; t + 8u <= n; t += 8u) {
                float wv[8], x[8];
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) { wv[i] = wk[t + i]; x[i] = nn__silicon__half_to_float(xv[t + i][col]); }
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) part = __fmaf_rn(wv[i], x[i], part);
            }
            for (; t < n; ++t) part = __fmaf_rn(wk[t], nn__silicon__half_to_float(xv[t][col]), part);
            const uint64_t end = t0 + n;
            if (end % CH == 0u || end == len) {                /* a chunk's end: added to the sum, the next from 0 */
                sum = end <= CH ? part : __fadd_rn(sum, part);
                part = 0.0f;
            }
        }
        __syncthreads();                                       /* this buffer read before the stage after next is copied into it */
    }
    if (k < G) nvidia_cuda12__zzprivate_chunk_write(&j, u, g * G + k, e0 + col, sum);
}
/* ⭐ …AND A GROUP OF 17 – 64 HEADS OVER ONE KV HEAD, ROWS OF THEIR OWN VALUES, A THREAD A COLUMN AND EVERY HEAD: a block a
 *   (row, kv head, `CB` columns), a thread a column carrying each head's chain in a register — its value read once for every
 *   head, straight from the card's memory, the block's threads its consecutive columns — and the group's weights staged as
 *   floats `WIDE_S` positions at a time, read four at once, the same address in every thread. Each chain's terms the walk's,
 *   from 0 in position order a chunk, the chunks added as `chunk_add` adds them: the same bits. A row of no positions writes
 *   0, as the others do. Two waits a stage (`STAGING`'s `chunk_mix_wide`): the weights written, then read. */
#define NVIDIA_CUDA12__ZZPRIVATE_WIDE_G 64u        /* the most query heads a kv head */
/* the most columns a block, a thread each: 128 — `MEASURED` (BENCH_ERNIE_ROWS_ONLY, the 5060 Ti, µs at 256 · 128 · 64): ERNIE's
 * compressed attention, 128 rows from 95,000 in one block, 7,461 · 6,564 · 7,215; its head mix 512 wide over 37 rows 98.5 · 76.5 · 87.3 */
#define NVIDIA_CUDA12__ZZPRIVATE_WIDE_COLS 128u
#define NVIDIA_CUDA12__ZZPRIVATE_WIDE_S 32u        /* positions a stage */
/* blocks from which a job takes this kernel — fewer leave the card idle, where the chunks' sums spread one row's work */
#define NVIDIA_CUDA12__ZZPRIVATE_WIDE_FROM 64u
#define NVIDIA_CUDA12__ZZPRIVATE_WIDE_BOUNDS __launch_bounds__(NVIDIA_CUDA12__ZZPRIVATE_WIDE_COLS)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_WIDE_BOUNDS void nvidia_cuda12__zzprivate_chunk_mix_wide(nvidia_cuda12__chunk_job j) {
    const uint32_t S = NVIDIA_CUDA12__ZZPRIVATE_WIDE_S, GM = NVIDIA_CUDA12__ZZPRIVATE_WIDE_G, CH = (uint32_t)NVIDIA_CUDA12__ZZPRIVATE_CHUNK;
    __shared__ __align__(16) float ws[NVIDIA_CUDA12__ZZPRIVATE_WIDE_G][NVIDIA_CUDA12__ZZPRIVATE_WIDE_S];
    const uint32_t tid = (uint32_t)nn__silicon__lane(), CB = (uint32_t)nn__silicon__lanes();
    const uint64_t G = j.q_heads / j.kv_heads, tiles = j.D / CB;
    const uint64_t b = nn__silicon__block(), ct = b % tiles, g = (b / tiles) % j.kv_heads, u = b / tiles / j.kv_heads;
    const uint64_t len = nvidia_cuda12__zzprivate_chunk_len(&j, u), e = ct * CB + tid, hs = j.p_hs ? j.p_hs : len;
    const float* w = j.p + u * j.p_row + g * G * hs;
    const uint16_t* vg = j.v + u * j.v_row + g * j.D + e;
    const uint64_t stride = j.kv_heads * j.D;
    float part[NVIDIA_CUDA12__ZZPRIVATE_WIDE_G], sum[NVIDIA_CUDA12__ZZPRIVATE_WIDE_G];
#pragma unroll
    for (uint32_t k = 0u; k < GM; ++k) { part[k] = 0.0f; sum[k] = 0.0f; }
    for (uint64_t t0 = 0u; t0 < len; t0 += S) {                /* the stage loop's bounds the block's alike */
        const uint32_t n = (uint32_t)(len - t0 < S ? len - t0 : S);
        for (uint32_t i = tid; i < (uint32_t)G * S; i += CB) {
            const uint32_t k = i / S, t = i % S;
            ws[k][t] = t < n ? w[k * hs + t0 + t] : 0.0f;
        }
        __syncthreads();
        uint32_t t = 0u;
        for (; t + 4u <= n; t += 4u) {
            float x[4];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) x[i] = nn__silicon__half_to_float(vg[(t0 + t + i) * stride]);
#pragma unroll
            for (uint32_t k = 0u; k < GM; ++k) {
                if (k >= G) break;
                const float4 wv = *(const float4*)&ws[k][t];
                part[k] = __fmaf_rn(wv.x, x[0], part[k]);
                part[k] = __fmaf_rn(wv.y, x[1], part[k]);
                part[k] = __fmaf_rn(wv.z, x[2], part[k]);
                part[k] = __fmaf_rn(wv.w, x[3], part[k]);
            }
        }
        for (; t < n; ++t) {
            const float x = nn__silicon__half_to_float(vg[(t0 + t) * stride]);
#pragma unroll
            for (uint32_t k = 0u; k < GM; ++k) {
                if (k >= G) break;
                part[k] = __fmaf_rn(ws[k][t], x, part[k]);
            }
        }
        const uint64_t end = t0 + n;
        if (end % CH == 0u || end == len) {                    /* a chunk's end: added to the sum, the next from 0 */
#pragma unroll
            for (uint32_t k = 0u; k < GM; ++k) {
                sum[k] = end <= CH ? part[k] : __fadd_rn(sum[k], part[k]);
                part[k] = 0.0f;
            }
        }
        __syncthreads();                                       /* the weights read before the next stage writes them */
    }
#pragma unroll
    for (uint32_t k = 0u; k < GM; ++k) {
        if (k >= G) break;
        nvidia_cuda12__zzprivate_chunk_write(&j, u, g * G + k, e, sum[k]);
    }
}
/* ⭐ …AND OVER A PROMPT'S ROWS, A STAGE OF VALUES FOR `RR` ROWS AT ONCE: a block a (run of `RR` rows, kv head, `CB` columns,
 *   chunk), the stream's two buffers of `RS` positions, each stage's values copied once and added into the chains of every
 *   row of the run — a thread a (head, column) carrying its `RR` rows' chains, each row's terms stopping at its own length.
 *   The rows read one set of values (`v_row` 0: a prompt's every row reads the window's), so the card's memory is read once
 *   for `RR · G` chains where the stream's one row reads it for `G`. Each chain's terms are the stream's in the stream's
 *   order: the same bits. The waits the stream's (`STAGING`'s `chunk_mix_rows`).
 *   Over a TurboQuant tier (`DB` its width, 4 or 8; 0 the halves) every row reads the same codes (a prompt's pass, ▶ the
 *   matrix tier doors): a stage copies its positions' codes for the block's columns (sixteen bytes a copy) and their scales,
 *   and each value is `scale · level(code)` as nn's, made where a chain reads it — the coded mix's value, so the same bits. */
#define NVIDIA_CUDA12__ZZPRIVATE_ROWS_R 8u         /* rows a block */
#define NVIDIA_CUDA12__ZZPRIVATE_ROWS_S 32u        /* positions a stage */
/* Stage `t0 .. t0 + n` of the run's rows `u0 ..` (`nr` of them) into a buffer: the values (the halves, or the codes and
 *   their scales as floats in `sf`), and each row's group's weights where the row reaches (the rest zeros, never added). */
template <uint32_t GM, uint32_t DB>
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_rows_stage(uint16_t (*vh)[NVIDIA_CUDA12__ZZPRIVATE_CHUNK_CB], float* sf,
                                                                           float (*ws)[GM][NVIDIA_CUDA12__ZZPRIVATE_ROWS_S],
                                                                           const nvidia_cuda12__chunk_job* j, uint64_t u0, uint32_t nr,
                                                                           uint64_t g, uint64_t e0, uint32_t CB,
                                                                           uint64_t t0, uint32_t n, uint32_t tid, uint32_t lanes) {
    const uint64_t G = j->q_heads / j->kv_heads;
    if (DB == 0u) {
        const uint64_t stride = nvidia_cuda12__zzprivate_value_stride(j);
        const uint32_t runs = CB / 8u;
        const uint16_t* vg = j->v + nvidia_cuda12__zzprivate_value_head(j, g) * j->D + e0;
        for (uint32_t i = tid; i < n * runs; i += lanes)
            nvidia_cuda12__zzpackage_copy16(&vh[i / runs][8u * (i % runs)], vg + (t0 + i / runs) * stride + 8u * (i % runs), true);
    } else {                                                   /* a position's codes for the columns, `CB · DB / 8` bytes */
        const uint64_t rb = nn__turboquant__row_bytes(DB, j->D), stride = j->kv_heads * rb;
        const uint32_t runs = CB * DB / 128u;
        const uint8_t* cg = j->codes + g * rb + e0 * DB / 8u;
        for (uint32_t i = tid; i < n * runs; i += lanes)
            nvidia_cuda12__zzpackage_copy16((uint8_t*)vh[i / runs] + 16u * (i % runs), cg + (t0 + i / runs) * stride + 16u * (i % runs), true);
        for (uint32_t t = tid; t < n; t += lanes) sf[t] = nn__silicon__half_to_float(j->scales[(t0 + t) * j->kv_heads + g]);
    }
    const uint32_t per = (uint32_t)G * n;
    for (uint32_t i = tid; i < nr * per; i += lanes) {
        const uint32_t r = i / per, k = (i % per) / n, t = i % n;
        const uint64_t len = nvidia_cuda12__zzprivate_chunk_len(j, u0 + r), hs = j->p_hs ? j->p_hs : len;
        const bool valid = t0 + t < len;
        const float* w = j->p + (u0 + r) * j->p_row + (g * G + k) * hs + t0 + t;
        nvidia_cuda12__zzprivate_copy4(&ws[r][k][t], valid ? w : j->p, valid);
    }
    nvidia_cuda12__zzpackage_copies_issued();
}
/* A staged position's value of column `col`: the half widened, or `scale · level` of its code (element `col` at bit
 *   `col · DB` of the copied bytes, the containers little-endian) — nn's value, so the coded mix's bits. */
template <uint32_t DB>
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_rows_value(const uint16_t* xv, float scale, const float* lv, uint32_t col) {
    if (DB == 0u) return nn__silicon__half_to_float(xv[col]);
    const uint8_t* cb = (const uint8_t*)xv;
    const uint32_t code = DB == 8u ? (uint32_t)cb[col] : ((uint32_t)cb[col / 2u] >> (4u * (col % 2u))) & 15u;
    return __fmul_rn(scale, lv[code]);
}
template <uint32_t GM, uint32_t DB>
static __global__ NVIDIA_CUDA12__ZZPRIVATE_STREAM_BOUNDS void nvidia_cuda12__zzprivate_chunk_mix_rows(nvidia_cuda12__chunk_job j) {
    const uint32_t RR = NVIDIA_CUDA12__ZZPRIVATE_ROWS_R, RS = NVIDIA_CUDA12__ZZPRIVATE_ROWS_S, CH = (uint32_t)NVIDIA_CUDA12__ZZPRIVATE_CHUNK;
    __shared__ __align__(16) uint16_t vh[2][RS][NVIDIA_CUDA12__ZZPRIVATE_CHUNK_CB];
    __shared__ __align__(16) float ws[2][RR][GM][RS];
    __shared__ float sf[2][RS], lv[DB ? 1u << DB : 1u];              /* a stage's scales; the tier's levels as floats */
    const uint32_t tid = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    if (DB) {
        const uint16_t* levels = nn_base__turboquant__levels(DB);
        for (uint32_t i = tid; i < (1u << DB); i += lanes) lv[i] = nn__silicon__half_to_float(levels[i]);
    }
    const uint64_t G = j.q_heads / j.kv_heads;
    const uint32_t CB = (uint32_t)(lanes / G), tiles = (uint32_t)(j.D / CB);
    const uint64_t b = nn__silicon__block(), c = b % j.chunks, ct = (b / j.chunks) % tiles, g = (b / j.chunks / tiles) % j.kv_heads;
    const uint64_t u0 = b / j.chunks / tiles / j.kv_heads * RR, e0 = (uint64_t)ct * CB, first = c * CH;
    const uint32_t nr = (uint32_t)(j.rows - u0 < RR ? j.rows - u0 : RR);
    uint32_t reach[NVIDIA_CUDA12__ZZPRIVATE_ROWS_R];               /* each row's positions in this chunk */
    uint64_t longest = 0u;
#pragma unroll
    for (uint32_t r = 0u; r < RR; ++r) {
        const uint64_t len = r < nr ? nvidia_cuda12__zzprivate_chunk_len(&j, u0 + r) : 0u;
        reach[r] = len > first ? (uint32_t)((len - first < CH ? len - first : CH)) : 0u;
        if (len > longest) longest = len;
    }
    if (first >= longest) return;                              /* the whole block alike */
    const uint32_t span = (uint32_t)(longest - first < CH ? longest - first : CH);
    const uint32_t stages = (span + RS - 1u) / RS;
    const uint32_t k = tid / CB, col = tid % CB;
    nvidia_cuda12__zzprivate_rows_stage<GM, DB>(vh[0], sf[0], ws[0], &j, u0, nr, g, e0, CB, first, span < RS ? span : RS, tid, lanes);
    float part[NVIDIA_CUDA12__ZZPRIVATE_ROWS_R];
#pragma unroll
    for (uint32_t r = 0u; r < RR; ++r) part[r] = 0.0f;
    for (uint32_t q = 0u; q < stages; ++q) {
        const uint32_t s0 = q * RS;                                /* the stage's first position in the chunk */
        const uint32_t n = span - s0 < RS ? span - s0 : RS;
        const bool ahead = q + 1u < stages;
        if (ahead) {
            const uint32_t s1 = s0 + RS;
            nvidia_cuda12__zzprivate_rows_stage<GM, DB>(vh[(q + 1u) % 2u], sf[(q + 1u) % 2u], ws[(q + 1u) % 2u], &j, u0, nr, g, e0, CB, first + s1,
                                                        span - s1 < RS ? span - s1 : RS, tid, lanes);
        }
        nvidia_cuda12__zzpackage_copies_landed(ahead ? 1u : 0u);
        __syncthreads();
        if (k < G) {
            const uint16_t (*xv)[NVIDIA_CUDA12__ZZPRIVATE_CHUNK_CB] = vh[q % 2u];
            const float (*wk)[GM][RS] = ws[q % 2u];
            const float* sc = sf[q % 2u];
            uint32_t t = 0u;
            for (; t + 4u <= n; t += 4u) {
                float x[4];
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) x[i] = nvidia_cuda12__zzprivate_rows_value<DB>(xv[t + i], sc[t + i], lv, col);
#pragma unroll
                for (uint32_t r = 0u; r < RR; ++r) {
                    const float4 w = *(const float4*)&wk[r][k][t];
                    if (s0 + t + 4u <= reach[r]) {                 /* a row's reach the block's alike: no lane parts from another */
                        part[r] = __fmaf_rn(w.x, x[0], part[r]); part[r] = __fmaf_rn(w.y, x[1], part[r]);
                        part[r] = __fmaf_rn(w.z, x[2], part[r]); part[r] = __fmaf_rn(w.w, x[3], part[r]);
                    } else {
                        if (s0 + t < reach[r]) part[r] = __fmaf_rn(w.x, x[0], part[r]);
                        if (s0 + t + 1u < reach[r]) part[r] = __fmaf_rn(w.y, x[1], part[r]);
                        if (s0 + t + 2u < reach[r]) part[r] = __fmaf_rn(w.z, x[2], part[r]);
                    }
                }
            }
            for (; t < n; ++t) {
                const float x = nvidia_cuda12__zzprivate_rows_value<DB>(xv[t], sc[t], lv, col);
#pragma unroll
                for (uint32_t r = 0u; r < RR; ++r) if (s0 + t < reach[r]) part[r] = __fmaf_rn(wk[r][k][t], x, part[r]);
            }
        }
        __syncthreads();                                       /* this buffer read before the stage after next is copied into it */
    }
    if (k < G) {
#pragma unroll
        for (uint32_t r = 0u; r < RR; ++r)
            if (reach[r]) j.part[(((u0 + r) * j.q_heads + g * G + k) * j.chunks + c) * j.D + e0 + col] = part[r];
    }
}
/* A chain's chunks' sums added in order: chunk 0's the sum itself, then each next added (nn's `sum_in_order`). */
static __global__ void nvidia_cuda12__zzprivate_chunk_add(nvidia_cuda12__chunk_job j) {
    const uint64_t chains = j.rows * j.q_heads * j.D;
    for (uint64_t it = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < chains;
         it += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t e = it % j.D, chain = it / j.D, h = chain % j.q_heads, u = chain / j.q_heads;
        const uint64_t n = (nvidia_cuda12__zzprivate_chunk_len(&j, u) + NVIDIA_CUDA12__ZZPRIVATE_CHUNK - 1u) / NVIDIA_CUDA12__ZZPRIVATE_CHUNK;
        const float* pc = j.part + chain * j.chunks * j.D + e;
        float sum = n ? pc[0] : 0.0f;
        for (uint64_t c = 1u; c < n; ++c) sum = __fadd_rn(sum, pc[c * j.D]);
        nvidia_cuda12__zzprivate_chunk_write(&j, u, h, e, sum);
    }
}
/* The card memory the two-launch form keeps its chunks' sums in, a card's: grown as a call needs more, never shrunk, the
 *   card waited for before an old one is released, since a launch still queued may read it. A size the card refused is
 *   not asked for again, nor any larger: such a call has none (its job walks its chunks), and what is held is kept. */
static float* nvidia_cuda12__zzprivate_chunk_room(uint64_t floats) {
    static void* at[64];
    static uint64_t held[64], refused[64];
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64) return 0;
    if (held[d] < floats) {
        if (refused[d] != 0u && floats >= refused[d]) return 0;
        if (at[d]) { (void)sys_nvidia_cuda12__device__completed(); sys_nvidia_cuda12__memory__free(at[d]); at[d] = 0; held[d] = 0u; }
        void* made = 0;
        if (sys_nvidia_cuda12__memory__allocate(&made, (size_t)floats * sizeof(float))) { at[d] = made; held[d] = floats; }
        else refused[d] = floats;
    }
    return (float*)at[d];
}
/* A job's launches, its `part` and `chunks` set: a chain's chunks' sums into `part` and their add, or (`part` null) a thread
 *   a chain walking its chunks. */
static inline void nvidia_cuda12__zzprivate_chunk_run(nvidia_cuda12__chunk_job j) {
    const uint64_t chains = j.rows * j.q_heads * j.D, places = j.rows * j.kv_heads * j.D;
    const uint64_t G = j.q_heads / j.kv_heads, items = j.part ? places * j.chunks : places;
    void* args[] = { &j };
    const size_t sizes[] = { sizeof j };
    const uint64_t tiles = j.rows * j.kv_heads * (j.D / NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS) * j.chunks;
    /* the fp16 tile's loads: the values and each row of them on sixteen bytes */
    const bool aligned = j.codes || (((uint64_t)(uintptr_t)j.v) % 16u == 0u && j.v_row % 8u == 0u && j.D % 8u == 0u);
    const uint64_t streams = j.rows * j.kv_heads * (j.D / NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS)
                           * ((j.chunks + NVIDIA_CUDA12__ZZPRIVATE_CHUNK_KC - 1u) / NVIDIA_CUDA12__ZZPRIVATE_CHUNK_KC);
    /* the streaming mix for a small group, the tile for a larger — `MEASURED` (the same bench, µs at 1,024 · 4,096 · 20,000 ·
     * 65,536): Inkling's 3 heads a kv head 12.9 · 26.2 · 117.4 · 364.0 streaming against the tile's 12.7 · 24.9 · 181.5 · 580.1;
     * the 35B's 8 at 4,096 · 20,000 30.0 · 104.4 streaming against the tile's 26.9 · 88.6 */
    /* `CB` columns a block, the stream's and the rows': whole value rows where `G · D` fits 512 lanes, else the most whole
     * 32s that do */
    uint32_t CB = (uint32_t)(j.D <= NVIDIA_CUDA12__ZZPRIVATE_CHUNK_CB ? j.D : NVIDIA_CUDA12__ZZPRIVATE_CHUNK_CB);
    while (CB > 32u && (G * CB > 512u || j.D % CB != 0u)) CB -= 32u;
    const uint64_t runs = (j.rows + NVIDIA_CUDA12__ZZPRIVATE_ROWS_R - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ROWS_R;
    if (j.part && !j.codes && j.rows > 1u && j.v_row == 0u && G <= 8u && j.D % NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS == 0u && aligned
     && runs * j.kv_heads * (j.D / CB) * j.chunks <= 0x7FFFFFFFull) {
        /* rows that read one set of values: a run of them a block (▶ `chunk_mix_rows`) — `MEASURED` (BENCH_TREE_TIMES, the
         * 5060 Ti, the causal mix of 256 rows): Inkling's 3 heads a kv head ending at 4,096 · 20,000 · 100,000 1,478 · 7,714 ·
         * 44,887 µs against the stream's 4,048 · 26,814 · 134,704; the 35B's 8 ending at 16,000 8,653 against the tile's 16,938 */
        const uint64_t blocks = runs * j.kv_heads * (j.D / CB) * j.chunks;
        nn__silicon__launch(G <= 4u ? (const void*)nvidia_cuda12__zzprivate_chunk_mix_rows<4u, 0u> : (const void*)nvidia_cuda12__zzprivate_chunk_mix_rows<8u, 0u>,
                            "nvidia_cuda12__zzprivate_chunk_mix_rows", (uint32_t)blocks, (uint32_t)(G * CB), args, sizes, 1u);
    } else if (j.part && j.codes && j.rows > 1u && G <= 8u && j.D % NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS == 0u
            && ((uint64_t)(uintptr_t)j.codes) % 16u == 0u && (j.D * j.d / 8u) % 16u == 0u   /* a row's codes, nn's width where `D` is whole 32s */
            && runs * j.kv_heads * (j.D / CB) * j.chunks <= 0x7FFFFFFFull) {
        /* a prompt's rows over a tier's codes, every row the same: a run of them a block (▶ `chunk_mix_rows`, `DB` the width) —
         * `MEASURED` (BENCH_TREE_TIMES, the 5060 Ti, Inkling's heads at 8 bits): 7 rows over 92,000 positions 1,344 µs against
         * the coded mix's 2,313; 50 rows over 14,000 1,407 against 1,509 */
        const uint64_t blocks = runs * j.kv_heads * (j.D / CB) * j.chunks;
        const void* k = j.d == 4u ? (G <= 4u ? (const void*)nvidia_cuda12__zzprivate_chunk_mix_rows<4u, 4u> : (const void*)nvidia_cuda12__zzprivate_chunk_mix_rows<8u, 4u>)
                                  : (G <= 4u ? (const void*)nvidia_cuda12__zzprivate_chunk_mix_rows<4u, 8u> : (const void*)nvidia_cuda12__zzprivate_chunk_mix_rows<8u, 8u>);
        nn__silicon__launch(k, "nvidia_cuda12__zzprivate_chunk_mix_rows", (uint32_t)blocks, (uint32_t)(G * CB), args, sizes, 1u);
    } else if (j.part && !j.codes && G <= 4u && j.D % NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS == 0u && aligned && streams <= 0x7FFFFFFFull) {
        const uint32_t GM = 4u;
        const uint64_t blocks = j.rows * j.kv_heads * (j.D / CB) * ((j.chunks + NVIDIA_CUDA12__ZZPRIVATE_CHUNK_KC - 1u) / NVIDIA_CUDA12__ZZPRIVATE_CHUNK_KC);
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_chunk_mix_stream<GM>,
                            "nvidia_cuda12__zzprivate_chunk_mix_stream", (uint32_t)blocks, (uint32_t)(G * CB), args, sizes, 1u);
    } else if (j.part && j.codes && (j.D == 128u || j.D == 256u) && ((uint64_t)(uintptr_t)j.codes) % 8u == 0u
            && j.rows * j.kv_heads * j.chunks >= NVIDIA_CUDA12__ZZPRIVATE_CODED_FROM) {
        /* a run of as many rows as the chains hold — a decoded position's one; a group the chains do not hold, its heads in
         * turns of warps, each reading the codes again */
        const uint64_t SG = NVIDIA_CUDA12__ZZPRIVATE_CODED_CHAINS / (j.D / 32u);
        uint64_t RG = SG / G;
        if (RG == 0u) RG = 1u;
        if (RG > j.rows) RG = j.rows;
        const uint64_t parts = RG * G > SG ? (RG * G + SG - 1u) / SG : 1u;
        const uint64_t blocks = ((j.rows + RG - 1u) / RG) * parts * j.kv_heads
                              * ((j.chunks + NVIDIA_CUDA12__ZZPRIVATE_CODED_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_CODED_WARPS);
        void* cargs[] = { &j, &RG };
        const size_t csizes[] = { sizeof j, sizeof RG };
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_chunk_mix_coded, "nvidia_cuda12__zzprivate_chunk_mix_coded",
                            (uint32_t)(blocks < 0x7FFFFFFFull ? blocks : 0x7FFFFFFFull), 32u * NVIDIA_CUDA12__ZZPRIVATE_CODED_WARPS, cargs, csizes, 2u);
    } else if (j.part && G <= NVIDIA_CUDA12__ZZPRIVATE_CHUNK_TILE_G && j.D % NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS == 0u && tiles <= 0x7FFFFFFFull && aligned) {
        nn__silicon__launch(j.codes ? (const void*)nvidia_cuda12__zzprivate_chunk_mix_tile<true> : (const void*)nvidia_cuda12__zzprivate_chunk_mix_tile<false>,
                            "nvidia_cuda12__zzprivate_chunk_mix_tile", (uint32_t)tiles, (uint32_t)(G * NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS), args, sizes, 1u);
    } else if (!j.part && !j.codes && G <= NVIDIA_CUDA12__ZZPRIVATE_CHUNK_WALK_G && j.D % NVIDIA_CUDA12__ZZPRIVATE_CHUNK_COLS == 0u && aligned
            && j.rows * j.kv_heads * (j.D / CB) <= 0x7FFFFFFFull) {
        /* no memory for the chunks' sums (a row's weights shared by every row, or the card's room refused): a block walks a
         * row's chunks — `MEASURED` in measurements/2026-12-16_nn303_ernie_100k_cuda_precision.md */
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_chunk_mix_walk, "nvidia_cuda12__zzprivate_chunk_mix_walk",
                            (uint32_t)(j.rows * j.kv_heads * (j.D / CB)), (uint32_t)(G * CB), args, sizes, 1u);
    } else {
        const uint64_t want = (items + 255u) / 256u;
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_chunk_mix, "nvidia_cuda12__zzprivate_chunk_mix",
                            (uint32_t)(want < 65535u ? want : 65535u), 256u, args, sizes, 1u);
    }
    if (j.part) {
        const uint64_t add = (chains + 255u) / 256u;
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_chunk_add, "nvidia_cuda12__zzprivate_chunk_add",
                            (uint32_t)(add < 65535u ? add : 65535u), 256u, args, sizes, 1u);
    }
}
/* The chunks' sums kept in at most this many floats: a prompt's rows run in batches of rows that fit, each batch's chunks'
 *   sums added before the next batch's are made (the launches in turn on the card). */
#define NVIDIA_CUDA12__ZZPRIVATE_CHUNK_ROOM (32ull << 20)
/* The job launched: false, and nothing launched, where its shape is not one (no rows, no heads, heads not whole groups). */
static inline bool nvidia_cuda12__zzprivate_chunk_launch(nvidia_cuda12__chunk_job j) {
    if (j.rows == 0u || j.q_heads == 0u || j.kv_heads == 0u || j.q_heads % j.kv_heads != 0u || j.D == 0u) return false;
    if (j.q_heads / j.kv_heads > NVIDIA_CUDA12__ZZPRIVATE_CHUNK_G) {
        const uint64_t G = j.q_heads / j.kv_heads;
        if (!j.codes && G <= NVIDIA_CUDA12__ZZPRIVATE_WIDE_G && j.v_row != 0u && j.D % 32u == 0u) {
            /* rows of their own values, enough blocks of them: a thread a column and every head (▶ `chunk_mix_wide`) —
             * `MEASURED` in measurements/2026-12-16_nn303_ernie_100k_cuda_precision.md */
            uint32_t CB = (uint32_t)(j.D <= NVIDIA_CUDA12__ZZPRIVATE_WIDE_COLS ? j.D : NVIDIA_CUDA12__ZZPRIVATE_WIDE_COLS);
            while (j.D % CB != 0u) CB -= 32u;
            const uint64_t blocks = j.rows * j.kv_heads * (j.D / CB);
            if (blocks >= NVIDIA_CUDA12__ZZPRIVATE_WIDE_FROM && blocks <= 0x7FFFFFFFull) {
                j.part = 0;
                void* args[] = { &j };
                const size_t sizes[] = { sizeof j };
                nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_chunk_mix_wide, "nvidia_cuda12__zzprivate_chunk_mix_wide", (uint32_t)blocks, CB,
                                    args, sizes, 1u);
                return true;
            }
        }
        /* a larger group of fp16 values (ERNIE 5.5's 64 heads over one): run as groups of `SPLIT`, each its kv head's values */
        if (j.codes || G > NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SPLIT_G || G % NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SPLIT != 0u) return false;
        j.vk = j.kv_heads;
        j.kv_heads = j.q_heads / NVIDIA_CUDA12__ZZPRIVATE_CHUNK_SPLIT;
    }
    if (j.codes && (j.d != 4u && j.d != 8u)) return false;
    j.part = 0;
    j.chunks = 0u;
    /* each batch of rows the two-launch form's: rows whose lengths are counted on the host (`len0 + u·step`, each no shorter
     * than the one before) their longest's chunks; rows of their own lengths (`lens`, in the card's memory) as many chunks
     * as a head's weights have room for — `p_hs`, or a row's weights over its heads (`p_row / q_heads`), each head at its
     * own length — every kernel skipping a row's chunks past its length, and the add adding only its row's */
    const uint64_t bound = j.p_hs ? j.p_hs : j.p_row / j.q_heads;
    if (!j.lens || bound != 0u) {
        const uint64_t longest = j.lens ? bound : j.len0 + (j.rows - 1u) * j.step;
        const uint64_t chunks = (longest + NVIDIA_CUDA12__ZZPRIVATE_CHUNK - 1u) / NVIDIA_CUDA12__ZZPRIVATE_CHUNK, per_row = j.q_heads * j.D * chunks;
        uint64_t nb = chunks != 0u ? NVIDIA_CUDA12__ZZPRIVATE_CHUNK_ROOM / per_row : 0u;
        if (nb > j.rows) nb = j.rows;
        float* part = nb ? nvidia_cuda12__zzprivate_chunk_room(nb * per_row) : 0;
        if (part) {
            for (uint64_t u0 = 0u; u0 < j.rows; u0 += nb) {
                nvidia_cuda12__chunk_job b = j;
                b.rows = j.rows - u0 < nb ? j.rows - u0 : nb;
                if (b.out) b.out += u0 * j.o_row;
                if (b.res) b.res += u0 * j.q_heads * NN__ATTENTION__RESIDUAL_FLOATS(j.D);
                b.p += u0 * j.p_row;
                if (b.v) b.v += u0 * j.v_row;
                if (j.lens) {
                    b.lens = j.lens + u0;
                    b.chunks = chunks;
                } else {
                    b.len0 = j.len0 + u0 * j.step;
                    b.chunks = (b.len0 + (b.rows - 1u) * b.step + NVIDIA_CUDA12__ZZPRIVATE_CHUNK - 1u) / NVIDIA_CUDA12__ZZPRIVATE_CHUNK;
                }
                b.part = part;
                nvidia_cuda12__zzprivate_chunk_run(b);
            }
            return true;
        }
        j.chunks = chunks;
    }
    nvidia_cuda12__zzprivate_chunk_run(j);
    return true;
}

/* ── ⭐ A PROMPT'S CAUSAL ATTENTION ──────────────────────────────────────────────────────────────────────────────────
 * nn's definitions (`nn/gpu/kernels/kernels.cuh`): row `r`'s query head `h` at position `first + r` scores the window's
 * keys up to itself, `p[(r · q_heads + h) · (first + rows) + t] = q · k[t] / √d`; `nn__matrix__attention_causal_softmax` makes each
 * row its softmax in place; the mix is `o[r][h] = Σ_t p[…][t] · v[t]`, rounded to a half. A kv head's queries are its
 * group's heads of every row, `j = r · group + hg`, and a WARP takes a tile of them:
 *   · THE SCORES on the tensor cores: 16 queries by 64 positions through `mma.sync`, the operands loaded from where they
 *     lie straight into registers, the columns in the order `expert.cuh` takes them (lane `t` of four the columns
 *     `16t .. 16t + 15` of a slice of 64, both operands alike); in fp32 as nn's, written up to each row's own length, a
 *     tile past every row's length skipped. The products are nn's and their sum's order is not — as nn's grouped scores
 *     already sum in pairs where its one-query scores do not.
 *   · THE MIX in nn's own order — ⛔ NOT on the tensor cores: it is the many-row form of `nn__vector__attention_mix`, and the two agree
 *     to the bit (test/src_abi_verbs_on_device.cpp). Each output is its weights times its values added from the first
 *     position on, as nn's lane adds them; what is this family's own is that a lane holds 8 queries' sums of one column,
 *     so a value is read once for all 8 — a slice of 32 positions' values loaded while the slice before is added — and the
 *     weights reach the lanes by shuffles from one coalesced read of 32. `MEASURED` (test/src_expert_gemm_sweep.cpp `a`,
 *     the 27B's 256 rows at 1779): 16 queries a lane held 180 registers and ran 3.47 ms, 8 ran 2.82, nn's body 5.55. */
#define NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS 8u
#define NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS __launch_bounds__(256)

/* The flat query `j` of kv head `g` as its row in `q` (and `o`, and `p` over the span). */
static __device__ __forceinline__ uint64_t nvidia_cuda12__zzprivate_query(uint64_t j, uint64_t gate, uint64_t group, uint64_t query_heads) {
    return (j / group) * query_heads + gate * group + j % group;
}

/* Sixteen halves at `at`, two to a register — two 16-byte loads; zeros where `at` is null. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_sixteen(const uint16_t* at, uint32_t w[8]) {
    if (!at) { for (uint32_t i = 0u; i < 8u; ++i) w[i] = 0u; return; }
    const uint4 a = ((const uint4*)(const void*)at)[0], b = ((const uint4*)(const void*)at)[1];
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}

/* Where query `j` of kv head `g` writes and reads its weights: in the causal doors' layout a row of `span` for every query,
 * `p[(r · q_heads + h) · span]`; in the many-row residuals' (`per_row`), each row's block of `q_heads · span` laid out as
 * the one-row door lays it, a head after another at the row's own length `len`. */
static __device__ __forceinline__ uint64_t nvidia_cuda12__zzprivate_weights_at(uint64_t j, uint64_t gate, uint64_t group, uint64_t query_heads,
                                                                               uint64_t span, uint64_t len, bool per_row) {
    return per_row ? (j / group) * query_heads * span + (gate * group + j % group) * len
                   : ((j / group) * query_heads + gate * group + j % group) * span;
}

/* ⭐ THE SCORES: a warp 16 queries by 64 positions, `d / 64` slices of the head's columns. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_scores(float* scores, const uint16_t* query, const uint16_t* key, uint64_t query_heads,
                                                                       uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows,
                                                                       bool per_row) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP, g8 = lane / 4u, t4 = lane % 4u;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension, span = first + rows, J = rows * group;
    const uint64_t q_tiles = (J + 15u) / 16u, p_tiles = (span + 63u) / 64u, items = key_value_heads * q_tiles * p_tiles;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension);
    for (uint64_t it = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP;
         it < items; it += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t pt = it % p_tiles, rest = it / p_tiles, qt = rest % q_tiles, g = rest / q_tiles;
        const uint64_t j0 = qt * 16u, p0 = pt * 64u;
        const uint64_t j_last = j0 + 15u < J ? j0 + 15u : J - 1u;
        if (p0 >= first + j_last / group + 1u) continue;          /* every position past every row's length */
        const uint64_t ja = j0 + g8, jb = j0 + g8 + 8u;
        const uint16_t* qa = ja < J ? query + nvidia_cuda12__zzprivate_query(ja, g, group, query_heads) * head_dimension : 0;
        const uint16_t* qb = jb < J ? query + nvidia_cuda12__zzprivate_query(jb, g, group, query_heads) * head_dimension : 0;
        float acc[8][4];
#pragma unroll
        for (uint32_t n = 0u; n < 8u; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        for (uint64_t e0 = 0u; e0 < head_dimension; e0 += 64u) {
            uint32_t a[2][8];
            nvidia_cuda12__zzprivate_sixteen(qa ? qa + e0 + 16u * t4 : 0, a[0]);
            nvidia_cuda12__zzprivate_sixteen(qb ? qb + e0 + 16u * t4 : 0, a[1]);
#pragma unroll
            for (uint32_t n = 0u; n < 8u; ++n) {
                const uint64_t pos = p0 + 8u * n + g8;
                uint32_t b[8];
                nvidia_cuda12__zzprivate_sixteen(pos < span ? key + pos * row + g * head_dimension + e0 + 16u * t4 : 0, b);
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s)
                    nvidia_cuda12__zzpackage_mma(acc[n], a[0][2u * s], a[1][2u * s], a[0][2u * s + 1u], a[1][2u * s + 1u], b[2u * s], b[2u * s + 1u]);
            }
        }
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint64_t j = j0 + g8 + 8u * h;
            if (j >= J) continue;
            const uint64_t len = first + j / group + 1u;
            float* pr = scores + nvidia_cuda12__zzprivate_weights_at(j, g, group, query_heads, span, len, per_row);
#pragma unroll
            for (uint32_t n = 0u; n < 8u; ++n)
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint64_t pos = p0 + 8u * n + 2u * t4 + e;
                    if (pos < len) pr[pos] = acc[n][2u * h + e] * scale;
                }
        }
    }
}

static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_causal_scores(float* scores, const uint16_t* query, const uint16_t* key,
                                                                                                  uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                                                  uint64_t first, uint64_t rows) {
    nvidia_cuda12__zzprivate_scores(scores, query, key, query_heads, key_value_heads, head_dimension, first, rows, false);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_causal_scores_rows(float* scores, const uint16_t* query, const uint16_t* key,
                                                                                                       uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                                                       uint64_t first, uint64_t rows) {
    nvidia_cuda12__zzprivate_scores(scores, query, key, query_heads, key_value_heads, head_dimension, first, rows, true);
}

#define NVIDIA_CUDA12__ZZPRIVATE_ONE_G 8u             /* the most queries a kv head the coded tier's nn-order kernels take */
/* Four bytes into shared memory without a register — a weight, whose rows are not on sixteen bytes. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_copy4(void* shared, const void* global, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t at = (uint32_t)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(at), "l"(global), "r"(valid ? 4u : 0u) : "memory");
#else
    *(uint32_t*)shared = valid ? *(const uint32_t*)global : 0u;
#endif
}

#define NVIDIA_CUDA12__ZZPRIVATE_SUM_ROUND 16u      /* nn's chunks staged at once: 16 · 257 floats of shared memory. MEASURED (the 5060 Ti, BENCH_ATTENTION_ONLY, scratch exp_r*.log): 8 · 16 · 32 a round — weights_tq at 28,672 positions 119.7 · 101.6 · 98.6 us, a prompt's 256 rows over the tier 11,684 · 11,641 · 11,670 us */
/* ⭐ A HEAD'S WEIGHTS AND THEIR SUM IN nn's CHUNKS (NN-274) — every weight `e^(score − top)` in place, and their sum: a round of
 *   `SUM_ROUND` chunks at a time, the block writing each weight also into shared memory (a chunk a row, one float of padding so
 *   that a lane a row reads its own bank), one wait, then a lane a chunk adding its row in order, one wait, and the first lane
 *   adding the round's chunks in order. The terms and their order are nn's; the reads the sums wait on are shared memory's,
 *   not the card's (`STAGING`'s `exp_chunks`: every lane of the block reaches each wait). The sum to every lane. */
static __device__ __noinline__ float nvidia_cuda12__zzprivate_exp_chunks(float* ph, uint64_t length, float top) {
    __shared__ float stage[NVIDIA_CUDA12__ZZPRIVATE_SUM_ROUND * (NN__ATTENTION__SUM_CHUNK + 1u)];
    __shared__ float parts[NVIDIA_CUDA12__ZZPRIVATE_SUM_ROUND];
    __shared__ float total;
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint64_t span = NVIDIA_CUDA12__ZZPRIVATE_SUM_ROUND * NN__ATTENTION__SUM_CHUNK;
    float sum = 0.0f;
    for (uint64_t b0 = 0u; b0 < length; b0 += span) {
        const uint64_t end = length - b0 < span ? length : b0 + span;
        for (uint64_t t = b0 + lane; t < end; t += 4u * lanes) {   /* four reads in flight a lane */
            float x[4];
            for (uint64_t k = 0u; k < 4u; ++k) x[k] = t + k * lanes < end ? ph[t + k * lanes] : 0.0f;
            for (uint64_t k = 0u; k < 4u; ++k) {
                const uint64_t u = t + k * lanes;
                if (u < end) {
                    const float e = nn__silicon__expf(x[k] - top);
                    const uint64_t o = u - b0;
                    ph[u] = e;
                    stage[(o / NN__ATTENTION__SUM_CHUNK) * (NN__ATTENTION__SUM_CHUNK + 1u) + o % NN__ATTENTION__SUM_CHUNK] = e;
                }
            }
        }
        __syncthreads();
        const uint64_t n = (end - b0 + NN__ATTENTION__SUM_CHUNK - 1u) / NN__ATTENTION__SUM_CHUNK;
        for (uint64_t c = lane; c < n; c += lanes) {
            const float* row = stage + c * (NN__ATTENTION__SUM_CHUNK + 1u);
            const uint64_t left = end - b0 - c * NN__ATTENTION__SUM_CHUNK;
            const uint64_t m = left < NN__ATTENTION__SUM_CHUNK ? left : NN__ATTENTION__SUM_CHUNK;
            float part = 0.0f;
            for (uint64_t k = 0u; k < m; ++k) part = __fadd_rn(part, row[k]);
            parts[c] = part;
        }
        __syncthreads();
        if (lane == 0u)
            for (uint64_t c = 0u; c < n; ++c) sum = b0 == 0u && c == 0u ? parts[c] : __fadd_rn(sum, parts[c]);
    }
    if (lane == 0u) total = sum;
    __syncthreads();
    const float all = total;
    __syncthreads();
    return all;
}

/* ⭐ AND ITS FIRST PASS'S SECOND HALF — `nn__vector__attention_weights` after the scores: each head's largest into its residual's `m`, the
 *   weights `e^(score - m)` in place and their sum its `l` (▶ `exp_chunks`), a block a head (`STAGING`'s `residual_head`: every lane
 *   of the block reaches each wait). */
static __device__ __noinline__ void nvidia_cuda12__zzprivate_residual_head(float* ph, float* rh, uint64_t length) {
    /* `rh` null: the one-call softmax — every weight then times `1 / l`, as nn's `nn__vector__attention_scores` normalises */
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    float top = -NN__KERNELS__INFINITY;
    for (uint64_t t = lane; t < length; t += 4u * lanes) {   /* four reads in flight a lane */
        float x[4];
        for (uint64_t k = 0u; k < 4u; ++k) x[k] = t + k * lanes < length ? ph[t + k * lanes] : -NN__KERNELS__INFINITY;
        for (uint64_t k = 0u; k < 4u; ++k) if (x[k] > top) top = x[k];
    }
    top = nn__silicon__lanes_max(top);
    const float sum = nvidia_cuda12__zzprivate_exp_chunks(ph, length, top);
    if (rh) {
        if (lane == 0u) {
            rh[0] = top;
            rh[1] = sum;
        }
        return;
    }
    const float inv = __fdiv_rn(1.0f, sum);
    for (uint64_t t = lane; t < length; t += lanes) ph[t] = __fmul_rn(ph[t], inv);
}
/* The one-call softmax over a decoded position's heads, a block a head (▶ `residual_head`). */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_softmax_heads(float* scores, uint64_t query_heads, uint64_t length) {
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) nvidia_cuda12__zzprivate_residual_head(scores + h * length, 0, length);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_residual_weights(float* scores, float* residual, uint64_t query_heads,
                                                                                       uint64_t head_dimension, uint64_t length) {
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks())
        nvidia_cuda12__zzprivate_residual_head(scores + h * length, residual + h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension), length);
}
/* …over many rows, row `r`'s heads at its own length `length + r · grow` (1 over the window, 0 over a tier) and its block
 *   of weights where the many-row residuals' layout puts it. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_residual_weights_rows(float* scores, float* residual, uint64_t query_heads,
                                                                                            uint64_t head_dimension, uint64_t length, uint64_t rows,
                                                                                            uint64_t grow) {
    const uint64_t span = length + (rows - 1u) * grow;
    for (uint64_t f = nn__silicon__block(); f < rows * query_heads; f += nn__silicon__blocks()) {
        const uint64_t r = f / query_heads, h = f % query_heads, len = length + r * grow;
        nvidia_cuda12__zzprivate_residual_head(scores + r * query_heads * span + h * len, residual + f * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension), len);
    }
}

/* ⭐ THE SOFTMAXES WITH A SINK — nn's `nn__vector__attention_softmax_sink_bias`, `nn__matrix__attention_window_softmax` and
 *   `nn__vector__attention_residual_sink_bias` (Inkling 2's), and `nn__vector__attention_softmax_sink` and
 *   `nn__matrix__attention_softmax_sink` (DeepSeek-V4's and ERNIE 5.5's, no bias), a block a head as `residual_head`: each score given its bias
 *   (from `first` on), the largest with the sink's among them, lane by lane across the head; the weights and their sum in
 *   nn's chunks (▶ `exp_chunks`), the sink's `e^(sink − m)` added once after them; then either `m` and that total into the
 *   residual, or every weight times `1 / total`. The same terms in nn's order, each step rounded as nn's (`STAGING`'s
 *   `sink_head`: every lane of the block reaches each wait). */
static __device__ __noinline__ void nvidia_cuda12__zzprivate_sink_head(float* ph, const float* bh, uint64_t first, float sk, uint64_t length, float* rh) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    float top = sk;
    for (uint64_t t = lane; t < length; t += lanes) {
        if (bh && t >= first) ph[t] = __fadd_rn(ph[t], bh[t - first]);
        if (ph[t] > top) top = ph[t];
    }
    top = nn__silicon__lanes_max(top);
    const float total = __fadd_rn(nvidia_cuda12__zzprivate_exp_chunks(ph, length, top), nn__silicon__expf(sk - top));
    if (rh) {
        if (lane == 0u) {
            rh[0] = top;
            rh[1] = total;
        }
        return;
    }
    const float inv = __fdiv_rn(1.0f, total);
    for (uint64_t t = lane; t < length; t += lanes) ph[t] = __fmul_rn(ph[t], inv);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_softmax_sink_bias(float* scores, const float* bias, const uint16_t* sink,
                                                                                                        uint64_t rows, uint64_t length) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks())
        nvidia_cuda12__zzprivate_sink_head(scores + r * length, bias + r * length, 0u, nn__silicon__half_to_float(sink[r]), length, 0);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_softmax_sink(float* scores, const uint16_t* sink, uint64_t rows,
                                                                                                   uint64_t length) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks())
        nvidia_cuda12__zzprivate_sink_head(scores + r * length, 0, 0u, nn__silicon__half_to_float(sink[r]), length, 0);
}
/* …row `u`'s `heads` rows at `scores + u · p_row`, `lens[u]` long and as far apart, head `h` with `sink[h]`. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_softmax_sink_rows(float* scores, uint64_t p_row, const uint32_t* lens,
                                                                                                        const uint16_t* sink, uint64_t heads, uint64_t rows) {
    for (uint64_t b = nn__silicon__block(); b < rows * heads; b += nn__silicon__blocks()) {
        const uint64_t u = b / heads, h = b - u * heads, length = (uint64_t)lens[u];
        nvidia_cuda12__zzprivate_sink_head(scores + u * p_row + h * length, 0, 0u, nn__silicon__half_to_float(sink[h]), length, 0);
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_window_softmax(float* scores, uint64_t p_row, const uint16_t* sink,
                                                                                                    uint64_t sink_row, uint64_t len0, uint64_t step,
                                                                                                    uint64_t heads, uint64_t rows) {
    for (uint64_t b = nn__silicon__block(); b < rows * heads; b += nn__silicon__blocks()) {
        const uint64_t u = b / heads, h = b - u * heads, length = len0 + u * step;
        nvidia_cuda12__zzprivate_sink_head(scores + u * p_row + h * length, 0, 0u, nn__silicon__half_to_float(sink[u * sink_row + h]), length, 0);
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_residual_sink_bias(float* scores, float* residual, const float* bias,
                                                                                                        const uint16_t* sink, uint64_t query_heads,
                                                                                                        uint64_t head_dimension, uint64_t first, uint64_t length) {
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks())
        nvidia_cuda12__zzprivate_sink_head(scores + h * length, bias + h * (length - first), first, nn__silicon__half_to_float(sink[h]), length,
                                           residual + h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension));
}
static inline uint32_t nvidia_cuda12__zzprivate_head_blocks(uint64_t n) { return n < NN__KERNELS__BLOCKS_MAX ? (uint32_t)n : NN__KERNELS__BLOCKS_MAX; }
/* ⭐ nn's ROW SOFTMAXES — `nn__matrix__attention_softmax` (rows `length` apart), `nn__matrix__attention_causal_softmax` (row `i`
 *   `first + i / q_heads + 1` long, the rows `first + rows` apart) and `nn__matrix__attention_softmax_lengths` (group `u`'s
 *   `heads` rows `lens[u]` long, at `p + u · p_row`): a block a row, each `residual_head`'s one-call softmax — nn's terms in
 *   nn's order, `1 / sum` and each weight times it as nn's. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_softmax_rows(float* scores, uint64_t rows, uint64_t length) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) nvidia_cuda12__zzprivate_residual_head(scores + r * length, 0, length);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_softmax_causal(float* scores, uint64_t query_heads, uint64_t first,
                                                                                                    uint64_t rows) {
    for (uint64_t i = nn__silicon__block(); i < rows * query_heads; i += nn__silicon__blocks())
        nvidia_cuda12__zzprivate_residual_head(scores + i * (first + rows), 0, first + i / query_heads + 1u);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_softmax_lengths(float* scores, uint64_t p_row, const uint32_t* lens,
                                                                                                     uint64_t heads, uint64_t rows) {
    for (uint64_t b = nn__silicon__block(); b < rows * heads; b += nn__silicon__blocks()) {
        const uint64_t u = b / heads, h = b - u * heads, length = (uint64_t)lens[u];
        nvidia_cuda12__zzprivate_residual_head(scores + u * p_row + h * length, 0, length);
    }
}
static void nn_nvidia_cuda12__matrix__attention_softmax(float* scores, uint64_t rows, uint64_t length) {
    if (rows == 0u || length == 0u) { nn_base__matrix__attention_softmax(scores, rows, length); return; }
    void* args[] = { &scores, &rows, &length };
    const size_t sizes[] = { sizeof scores, sizeof rows, sizeof length };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_softmax_rows, "nvidia_cuda12__zzprivate_softmax_rows",
                        nvidia_cuda12__zzprivate_head_blocks(rows), 256u, args, sizes, 3u);
}
static void nn_nvidia_cuda12__matrix__attention_causal_softmax(float* scores, uint64_t query_heads, uint64_t first, uint64_t rows) {
    if (rows == 0u || query_heads == 0u) { nn_base__matrix__attention_causal_softmax(scores, query_heads, first, rows); return; }
    void* args[] = { &scores, &query_heads, &first, &rows };
    const size_t sizes[] = { sizeof scores, sizeof query_heads, sizeof first, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_softmax_causal, "nvidia_cuda12__zzprivate_softmax_causal",
                        nvidia_cuda12__zzprivate_head_blocks(rows * query_heads), 256u, args, sizes, 4u);
}
static void nn_nvidia_cuda12__matrix__attention_softmax_lengths(float* scores, uint64_t p_row, const uint32_t* lens, uint64_t heads, uint64_t rows) {
    if (rows == 0u || heads == 0u) { nn_base__matrix__attention_softmax_lengths(scores, p_row, lens, heads, rows); return; }
    void* args[] = { &scores, &p_row, &lens, &heads, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof lens, sizeof heads, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_softmax_lengths, "nvidia_cuda12__zzprivate_softmax_lengths",
                        nvidia_cuda12__zzprivate_head_blocks(rows * heads), 256u, args, sizes, 5u);
}
static void nn_nvidia_cuda12__vector__attention_softmax_sink_bias(float* scores, const float* bias, const uint16_t* sink, uint64_t rows, uint64_t length) {
    if (rows == 0u || length == 0u) { nn_base__vector__attention_softmax_sink_bias(scores, bias, sink, rows, length); return; }
    void* args[] = { &scores, &bias, &sink, &rows, &length };
    const size_t sizes[] = { sizeof scores, sizeof bias, sizeof sink, sizeof rows, sizeof length };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_softmax_sink_bias, "nvidia_cuda12__zzprivate_softmax_sink_bias",
                        nvidia_cuda12__zzprivate_head_blocks(rows), 256u, args, sizes, 5u);
}
static void nn_nvidia_cuda12__vector__attention_softmax_sink(float* scores, const uint16_t* sink, uint64_t rows, uint64_t length) {
    if (rows == 0u || length == 0u) { nn_base__vector__attention_softmax_sink(scores, sink, rows, length); return; }
    void* args[] = { &scores, &sink, &rows, &length };
    const size_t sizes[] = { sizeof scores, sizeof sink, sizeof rows, sizeof length };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_softmax_sink, "nvidia_cuda12__zzprivate_softmax_sink",
                        nvidia_cuda12__zzprivate_head_blocks(rows), 256u, args, sizes, 4u);
}
static void nn_nvidia_cuda12__matrix__attention_softmax_sink(float* scores, uint64_t p_row, const uint32_t* lens, const uint16_t* sink, uint64_t heads,
                                                             uint64_t rows) {
    if (rows == 0u || heads == 0u) { nn_base__matrix__attention_softmax_sink(scores, p_row, lens, sink, heads, rows); return; }
    void* args[] = { &scores, &p_row, &lens, &sink, &heads, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof lens, sizeof sink, sizeof heads, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_softmax_sink_rows, "nvidia_cuda12__zzprivate_softmax_sink_rows",
                        nvidia_cuda12__zzprivate_head_blocks(rows * heads), 256u, args, sizes, 6u);
}
static void nn_nvidia_cuda12__matrix__attention_window_softmax(float* scores, uint64_t p_row, const uint16_t* sink, uint64_t sink_row, uint64_t len0,
                                                               uint64_t step, uint64_t heads, uint64_t rows) {
    if (rows == 0u || heads == 0u) { nn_base__matrix__attention_window_softmax(scores, p_row, sink, sink_row, len0, step, heads, rows); return; }
    void* args[] = { &scores, &p_row, &sink, &sink_row, &len0, &step, &heads, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof sink, sizeof sink_row, sizeof len0, sizeof step, sizeof heads, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_window_softmax, "nvidia_cuda12__zzprivate_window_softmax",
                        nvidia_cuda12__zzprivate_head_blocks(rows * heads), 256u, args, sizes, 8u);
}
static void nn_nvidia_cuda12__vector__attention_residual_sink_bias(float* scores, float* residual, const float* bias, const uint16_t* sink,
                                                                   uint64_t query_heads, uint64_t head_dimension, uint64_t first, uint64_t length) {
    if (query_heads == 0u || length == 0u || first > length) {
        nn_base__vector__attention_residual_sink_bias(scores, residual, bias, sink, query_heads, head_dimension, first, length);
        return;
    }
    void* args[] = { &scores, &residual, &bias, &sink, &query_heads, &head_dimension, &first, &length };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof bias, sizeof sink, sizeof query_heads, sizeof head_dimension, sizeof first,
                             sizeof length };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_sink_bias, "nvidia_cuda12__zzprivate_residual_sink_bias",
                        nvidia_cuda12__zzprivate_head_blocks(query_heads), 256u, args, sizes, 8u);
}

/* What both take: whole slices of 64 of a head's columns, whole groups, and `q` and `k` on sixteen bytes (the scores'
 * loads) or `o` and `v` on two (the mix's). */
static inline bool nvidia_cuda12__zzprivate_causal_fits(const void* query, const void* kv, uint64_t query_heads, uint64_t key_value_heads,
                                                       uint64_t head_dimension, uint64_t rows, uint64_t align) {
    return rows != 0u && key_value_heads != 0u && query_heads % key_value_heads == 0u && head_dimension != 0u && head_dimension % 64u == 0u
        && ((uint64_t)(uintptr_t)query) % align == 0u && ((uint64_t)(uintptr_t)kv) % align == 0u;
}

static inline bool nvidia_cuda12__zzprivate_scores_nn_fits(const uint16_t* q, const uint16_t* k, uint64_t q_heads, uint64_t kv_heads,
                                                           uint64_t head_dim);
static inline void nvidia_cuda12__zzprivate_scores_nn_launch(float* p, const uint16_t* q, const uint16_t* k, uint64_t q_heads,
                                                             uint64_t kv_heads, uint64_t head_dim, uint64_t base, uint64_t rows,
                                                             uint32_t causal, uint64_t row_stride, uint64_t hs);
static void nn_nvidia_cuda12__matrix__attention_causal_scores_grouped(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                                    uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (rows != 0u && nvidia_cuda12__zzprivate_scores_nn_fits(query, keys, query_heads, key_value_heads, head_dimension)) {   /* nn's order (NN-251) */
        nvidia_cuda12__zzprivate_scores_nn_launch(scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows, 1u,
                                                  query_heads * (first + rows), first + rows);
        return;
    }
    if (!nvidia_cuda12__zzprivate_causal_fits(query, keys, query_heads, key_value_heads, head_dimension, rows, 16u)) {
        nn_base__matrix__attention_causal_scores_grouped(scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    const uint64_t items = key_value_heads * ((rows * (query_heads / key_value_heads) + 15u) / 16u) * ((first + rows + 63u) / 64u);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &first, &rows };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof first, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_causal_scores, "nvidia_cuda12__zzprivate_causal_scores", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 8u);
}

static void nn_nvidia_cuda12__matrix__attention_causal_mix(uint16_t* out, const float* scores, const uint16_t* v, uint64_t query_heads,
                                                         uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows,
                                                         unsigned int* overflowed) {
    {   /* nn's chunks (NN-274, ▶ THE MIX IN nn's CHUNKS) */
        const nvidia_cuda12__chunk_job j = { out, query_heads * head_dimension, 0, scores, query_heads * (first + rows), first + rows, v, 0, 0, 0, 0, 0, first + 1u, 1u, query_heads, key_value_heads, head_dimension, rows, 0, 0, overflowed };
        if (nvidia_cuda12__zzprivate_chunk_launch(j)) return;
    }
    /* a shape the chunks do not take: nn's body, nn's order */
    nn_base__matrix__attention_causal_mix(out, scores, v, query_heads, key_value_heads, head_dimension, first, rows, overflowed);
}

/* ⭐ THE SCORES IN nn'S ORDER (NN-251) — `nn__vector__attention_score`, the scores in `nn__vector__attention_scores` and
 *   `nn__vector__attention_weights`, and over a prompt's rows `nn__matrix__attention_causal_scores_grouped` and
 *   `nn__matrix__attention_weights`: each score one chain, as nn's
 *   lane sums it (`nn__attention__zzprivate_dots`) — the products of the query's and the key's halves two at a time through
 *   `nn__silicon__dot2`, in the columns' order, then times `1 / sqrt(head_dim)`. A row of the many-row forms is so its
 *   one-row door's to the bit, as nn's definition of them asks (each the one-row door a row at a time). A block takes a kv
 *   head, 256 positions and a batch of rows, a lane a position: its key row read sixteen bytes at a time — the warp's 32
 *   rows copied into shared memory a run of eight halves a lane, so the warp's reads are whole lines — each read the next
 *   four steps of up to eight chains the lane keeps (a batch's rows by the group's query heads), the batch's queries
 *   staged in shared memory once (`STAGING`'s `scores_nn`: that wait, and the warp's around its copies). Row `r`'s length
 *   `L_r` is `base + r + 1` (`causal`) or `base`, its head `h`'s scores at `p + r · row_stride + h · (hs ? hs : L_r)`. Groups
 *   whose queries are within 4,096 halves, rows of whole eights, `q` and `k` on sixteen bytes; anything else keeps the
 *   kernels below, for the one-row doors and their many-row forms alike. */
#define NVIDIA_CUDA12__ZZPRIVATE_ONE_SCORES_Q 4096u
#define NVIDIA_CUDA12__ZZPRIVATE_ONE_SCORES_WARPS 8u      /* 256 lanes */
#define NVIDIA_CUDA12__ZZPRIVATE_ONE_SCORES_BOUNDS __launch_bounds__(256)
/* The rows a block takes at once: as many whole groups of queries as eight chains and the staged queries hold, one at least. */
static __host__ __device__ inline uint32_t nvidia_cuda12__zzprivate_nn_batch(uint64_t group, uint64_t width) {
    uint64_t rb = group < 8u ? 8u / group : 1u;
    while (rb > 1u && rb * group * width > NVIDIA_CUDA12__ZZPRIVATE_ONE_SCORES_Q) --rb;
    return (uint32_t)rb;
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ONE_SCORES_BOUNDS void nvidia_cuda12__zzprivate_scores_nn(float* p, const uint16_t* q, const uint16_t* k,
        uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t base, uint64_t rows, uint32_t causal, uint64_t row_stride,
        uint64_t hs) {
    __shared__ uint4 qs[NVIDIA_CUDA12__ZZPRIVATE_ONE_SCORES_Q / 8u];
    /* each warp's 32 key rows, eight runs of eight halves at a time, a row padded by one run so a lane's reads miss the others' banks */
    __shared__ uint4 ks[NVIDIA_CUDA12__ZZPRIVATE_ONE_SCORES_WARPS][NVIDIA_CUDA12__ZZPACKAGE_WARP * 9u];
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint32_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP, l = lane % W, warp = lane / W;
    const uint64_t group = q_heads / kv_heads, row = kv_heads * head_dim, chunks = head_dim / 8u;
    const uint64_t rb = nvidia_cuda12__zzprivate_nn_batch(group, head_dim), batches = (rows + rb - 1u) / rb;
    const uint64_t most = causal ? base + rows : base;
    const uint64_t tiles = (most + lanes - 1u) / lanes;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dim);
    const uint4* kg0 = (const uint4*)(const void*)k;
    uint4* mine = ks[warp];
    for (uint64_t b = nn__silicon__block(); b < kv_heads * tiles * batches; b += nn__silicon__blocks()) {
        const uint64_t g = b / (tiles * batches), tile = (b / batches) % tiles, bt = b % batches;
        const uint64_t r0 = bt * rb, nr = rows - r0 < rb ? rows - r0 : rb;
        const uint64_t longest = causal ? base + r0 + nr : base;               /* the batch's longest row */
        if (tile * lanes >= longest) continue;                                  /* the whole block alike */
        __syncthreads();                                                        /* the last batch's queries read */
        for (uint64_t i = lane; i < nr * group * chunks; i += lanes) {
            const uint64_t rr = i / (group * chunks), rest = i % (group * chunks);
            qs[i] = ((const uint4*)(const void*)(q + ((r0 + rr) * q_heads + g * group) * head_dim))[rest];
        }
        __syncthreads();
        const uint64_t t0 = tile * lanes + warp * W, t = t0 + l;
        if (t0 >= longest) continue;                           /* the whole warp: its copies need every lane */
        const uint64_t chains = nr * group;
        for (uint64_t c0 = 0u; c0 < chains; c0 += 8u) {
            const uint32_t m = chains - c0 < 8u ? (uint32_t)(chains - c0) : 8u;
            float dot[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint64_t cc = 0u; cc < chunks; cc += 8u) {
                const uint32_t runs = chunks - cc < 8u ? (uint32_t)(chunks - cc) : 8u;
                __syncwarp();                                  /* the last runs read: their room free */
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {           /* the warp's 32 rows' next runs, a row's runs on adjacent lanes */
                    const uint32_t at = i * W + l, r = at / 8u, c = at % 8u;
                    if (c < runs && t0 + r < longest) mine[r * 9u + c] = __ldg(kg0 + ((t0 + r) * row + g * head_dim) / 8u + cc + c);
                }
                __syncwarp();
                if (t < longest)
                    for (uint32_t c = 0u; c < runs; ++c) {
                        const uint4 kv = mine[l * 9u + c];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            if (j >= m) break;
                            const uint4 qv = qs[(c0 + j) * chunks + cc + c];
                            dot[j] = nn__silicon__dot2(qv.x, kv.x, dot[j]);
                            dot[j] = nn__silicon__dot2(qv.y, kv.y, dot[j]);
                            dot[j] = nn__silicon__dot2(qv.z, kv.z, dot[j]);
                            dot[j] = nn__silicon__dot2(qv.w, kv.w, dot[j]);
                        }
                    }
            }
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (j >= m) break;
                const uint64_t c = c0 + j, r = r0 + c / group, h = g * group + c % group;
                const uint64_t len = causal ? base + r + 1u : base;
                if (t < len) p[r * row_stride + h * (hs ? hs : len) + t] = dot[j] * scale;
            }
        }
    }
}
/* Whether the shape takes `scores_nn` — the one-row doors and their many-row forms asked alike, so a row is its door's. */
static inline bool nvidia_cuda12__zzprivate_scores_nn_fits(const uint16_t* q, const uint16_t* k, uint64_t q_heads, uint64_t kv_heads,
                                                           uint64_t head_dim) {
    return kv_heads != 0u && q_heads % kv_heads == 0u && head_dim != 0u && head_dim % 8u == 0u
        && (q_heads / kv_heads) * head_dim <= NVIDIA_CUDA12__ZZPRIVATE_ONE_SCORES_Q
        && ((uint64_t)(uintptr_t)q) % 16u == 0u && ((uint64_t)(uintptr_t)k) % 16u == 0u;
}
static inline void nvidia_cuda12__zzprivate_scores_nn_launch(float* p, const uint16_t* q, const uint16_t* k, uint64_t q_heads,
                                                             uint64_t kv_heads, uint64_t head_dim, uint64_t base, uint64_t rows,
                                                             uint32_t causal, uint64_t row_stride, uint64_t hs) {
    const uint64_t most = causal ? base + rows : base, rb = nvidia_cuda12__zzprivate_nn_batch(q_heads / kv_heads, head_dim);
    const uint64_t want = kv_heads * ((most + 255u) / 256u) * ((rows + rb - 1u) / rb);
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &p, &q, &k, &q_heads, &kv_heads, &head_dim, &base, &rows, &causal, &row_stride, &hs };
    const size_t sizes[] = { sizeof p, sizeof q, sizeof k, sizeof q_heads, sizeof kv_heads, sizeof head_dim, sizeof base, sizeof rows,
                             sizeof causal, sizeof row_stride, sizeof hs };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_scores_nn, "nvidia_cuda12__zzprivate_scores_nn", blocks, 256u,
                        args, sizes, 11u);
}
/* A decoded position's scores, `p[h · length + t]`, launched where they fit; false, and nothing launched, where they do not. */
static inline bool nvidia_cuda12__zzprivate_scores_one_launch(float* p, const uint16_t* q, const uint16_t* k, uint64_t q_heads,
                                                              uint64_t kv_heads, uint64_t head_dim, uint64_t length) {
    if (length == 0u || !nvidia_cuda12__zzprivate_scores_nn_fits(q, k, q_heads, kv_heads, head_dim)) return false;
    nvidia_cuda12__zzprivate_scores_nn_launch(p, q, k, q_heads, kv_heads, head_dim, length, 1u, 0u, 0u, length);
    return true;
}

/* ⭐ ONE QUERY — decode's `nn__vector__attention_scores` (its softmax in it) and `nn__vector__attention_mix` — AND THE CAUSAL ROWS' UNGROUPED SCORES,
 *   THROUGH THE SAME KERNELS. A query at position `length - 1` is the causal doors' one row from `first = length - 1`, in
 *   the same layout (`p[h · length + t]`, `q` and `o` a head a row), so a position decoded and a prompt's rows run the very
 *   kernels: the scores above, nn's own causal softmax — a lane's positions, the block's fold, the one-query softmax's
 *   arithmetic — and the mix in nn's order. nn's ungrouped causal scores go the same way, as its one-query scores' many-row
 *   form, to the bit. */
static void nn_nvidia_cuda12__matrix__attention_causal_scores(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                            uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    /* a wide head nn's own (▶ `nn__vector__attention_scores`): its rows are the one-query door's */
    if (head_dimension >= NN__ATTENTION__WIDE_HEAD
     || !nvidia_cuda12__zzprivate_causal_fits(query, keys, query_heads, key_value_heads, head_dimension, rows, 16u)) {
        nn_base__matrix__attention_causal_scores(scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    nn_nvidia_cuda12__matrix__attention_causal_scores_grouped(scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
    nn_base__matrix__attention_causal_softmax(scores, query_heads, first, rows);
}
static void nn_nvidia_cuda12__vector__attention_scores(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads, uint64_t key_value_heads,
                                                     uint64_t head_dimension, uint64_t length) {
    /* a wide head is nn's own: its body scores one a slice of the head a lane, through the fold (`NN__ATTENTION__WIDE_HEAD`) —
     * Inkling 2's attention residuals, one head of 2,304 over a few layers */
    if (head_dimension >= NN__ATTENTION__WIDE_HEAD || length == 0u
     || !nvidia_cuda12__zzprivate_causal_fits(query, keys, query_heads, key_value_heads, head_dimension, 1u, 16u)) {
        nn_base__vector__attention_scores(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    if (nvidia_cuda12__zzprivate_scores_one_launch(scores, query, keys, query_heads, key_value_heads, head_dimension, length)) {
        const uint32_t heads = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &scores, &query_heads, &length };
        const size_t sizes[] = { sizeof scores, sizeof query_heads, sizeof length };
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_softmax_heads, "nvidia_cuda12__zzprivate_softmax_heads", heads,
                            NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 3u);
        return;
    }
    nn_nvidia_cuda12__matrix__attention_causal_scores(scores, query, keys, query_heads, key_value_heads, head_dimension, length - 1u, 1u);
}
static void nn_nvidia_cuda12__vector__attention_mix(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads,
                                                  uint64_t head_dimension, uint64_t length, unsigned int* overflowed) {
    {   /* nn's chunks (NN-274, ▶ THE MIX IN nn's CHUNKS) */
        const nvidia_cuda12__chunk_job j = { out, 0, 0, scores, 0, 0, values, 0, 0, 0, 0, 0, length, 0, query_heads, key_value_heads, head_dimension, 1u, 0, 0, overflowed };
        if (nvidia_cuda12__zzprivate_chunk_launch(j)) return;
    }
    /* a shape the chunks do not take: nn's body, nn's order */
    nn_base__vector__attention_mix(out, scores, values, query_heads, key_value_heads, head_dimension, length, overflowed);
}

/* ⭐ A RESIDUAL OVER A RANGE — decode's tiered window: `nn__vector__attention_weights` as the scores above at one row and nn's own second
 *   half, `nn__vector__attention_residual_mix` as the one-row mix into fp32. */
static void nn_nvidia_cuda12__vector__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                      uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (length == 0u || !nvidia_cuda12__zzprivate_causal_fits(query, keys, query_heads, key_value_heads, head_dimension, 1u, 16u)) {
        nn_base__vector__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    if (!nvidia_cuda12__zzprivate_scores_one_launch(scores, query, keys, query_heads, key_value_heads, head_dimension, length))
        nn_nvidia_cuda12__matrix__attention_causal_scores_grouped(scores, query, keys, query_heads, key_value_heads, head_dimension, length - 1u, 1u);
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &residual, &query_heads, &head_dimension, &length };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof query_heads, sizeof head_dimension, sizeof length };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_weights, "nvidia_cuda12__zzprivate_residual_weights", blocks, 256u,
                        args, sizes, 5u);
}
static void nn_nvidia_cuda12__vector__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                           uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    {   /* nn's chunks (NN-274, ▶ THE MIX IN nn's CHUNKS) */
        const nvidia_cuda12__chunk_job j = { 0, 0, residual, scores, 0, 0, values, 0, 0, 0, 0, 0, length, 0, query_heads, key_value_heads, head_dimension, 1u, 0, 0, 0 };
        if (nvidia_cuda12__zzprivate_chunk_launch(j)) return;
    }
    /* a shape the chunks do not take: nn's body, nn's order */
    nn_base__vector__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, length);
}

/* ⭐ …AND OVER A PROMPT'S ROWS PAST THE TIERED CACHE'S WINDOW — `nn__matrix__attention_weights` as the scores over every row at once,
 *   causally, into the many-row residuals' layout, then each row's heads' second half; `nn__matrix__attention_residual_mix` as the mix,
 *   8 queries a warp. A row's weights and residual are the one-row doors' (test/src_abi_verbs_on_device.cpp, to the bit); what
 *   does not fit them is nn's, a row at a time through the one-row doors above. */
static void nn_nvidia_cuda12__matrix__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                           uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (!nvidia_cuda12__zzprivate_causal_fits(query, keys, query_heads, key_value_heads, head_dimension, rows, 16u)) {
        nn_base__matrix__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    if (nvidia_cuda12__zzprivate_scores_nn_fits(query, keys, query_heads, key_value_heads, head_dimension)) {   /* nn's order, each row its door's (NN-251) */
        nvidia_cuda12__zzprivate_scores_nn_launch(scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows, 1u,
                                                  query_heads * (first + rows), 0u);
    } else {
        const uint64_t items = key_value_heads * ((rows * (query_heads / key_value_heads) + 15u) / 16u) * ((first + rows + 63u) / 64u);
        const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
        const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
        void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &first, &rows };
        const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof first, sizeof rows };
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_causal_scores_rows, "nvidia_cuda12__zzprivate_causal_scores_rows", blocks,
                            NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 8u);
    }
    uint64_t length = first + 1u, grow = 1u;
    const uint32_t heads = rows * query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)(rows * query_heads) : NN__KERNELS__BLOCKS_MAX;
    void* wargs[] = { &scores, &residual, &query_heads, &head_dimension, &length, &rows, &grow };
    const size_t wsizes[] = { sizeof scores, sizeof residual, sizeof query_heads, sizeof head_dimension, sizeof length, sizeof rows, sizeof grow };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_weights_rows, "nvidia_cuda12__zzprivate_residual_weights_rows", heads,
                        256u, wargs, wsizes, 7u);
}
static void nn_nvidia_cuda12__matrix__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                                uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    {   /* nn's chunks (NN-274, ▶ THE MIX IN nn's CHUNKS) */
        const nvidia_cuda12__chunk_job j = { 0, 0, residual, scores, query_heads * (first + rows), 0, values, 0, 0, 0, 0, 0, first + 1u, 1u, query_heads, key_value_heads, head_dimension, rows, 0, 0, 0 };
        if (nvidia_cuda12__zzprivate_chunk_launch(j)) return;
    }
    /* a shape the chunks do not take: nn's body, nn's order */
    nn_base__matrix__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, first, rows);
}

/* ══ ⭐ THE TIERED CACHE'S TURBOQUANT ROWS — the warm tier at 8 bits, the cold at 4 ══════════════════════════════════════
 * nn's definitions: a key or value row is `head_dim` codes at the tier's width (row `t · kv_heads + g`) and one fp16 scale,
 * an element `scale · level(code)`. `nn__vector__attention_weights_tq` is `nn__vector__attention_weights` over such keys; `nn__vector__attention_residual_mix_tq`
 * the residual's `acc` over such values. Here:
 *   · the weights' scores on the tensor cores, as the window's: 16 queries by 64 positions, each key decoded from its codes
 *     into B operands as `turboquant.cuh` decodes a matrix's — nn's levels, two a register — its scale and `1/√d` then on
 *     its score; then nn's own max, exp and sum
 *   · the mix in nn's order, its element `scale · level` as nn's: a lane an element, one query a warp for a decoded position
 *     and eight over a prompt's rows, the 32 positions' codes and scales of a slice loaded while the slice before is added
 * Both take a prompt's rows too, every row the whole tier (`nn__matrix__attention_weights_tq`, `nn__matrix__attention_residual_mix_tq`).
 * Each stages nn's levels in shared memory once, the block waiting once before its first position — the category the rule
 * names for these two (`nn__vector__attention_weights_tq`, `attention_mix_tq`). */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_attention_weights_tq(float* scores, const uint16_t* query, const uint8_t* codes,
                                                                                      const uint16_t* scales, uint64_t query_heads,
                                                                                      uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                                      uint64_t d, uint64_t rows) {
    __shared__ uint32_t pair4[256];
    __shared__ uint16_t lev8[256];
    const uint32_t lid = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    for (uint32_t e = lid; e < 256u; e += lanes) {
        const uint16_t* lev4 = nn_base__turboquant__levels(4u);
        pair4[e] = (uint32_t)lev4[e & 15u] | ((uint32_t)lev4[e >> 4] << 16);
        lev8[e] = nn_base__turboquant__levels(8u)[e];
    }
    __syncthreads();
    const uint32_t lane = lid % NVIDIA_CUDA12__ZZPACKAGE_WARP, g8 = lane / 4u, t4 = lane % 4u;
    const uint64_t group = query_heads / key_value_heads, row_bytes = head_dimension * d / 8u, J = rows * group;
    const uint64_t q_tiles = (J + 15u) / 16u, p_tiles = (length + 63u) / 64u, items = key_value_heads * q_tiles * p_tiles;
    const float inv = 1.0f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);
    for (uint64_t it = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + lid / NVIDIA_CUDA12__ZZPACKAGE_WARP;
         it < items; it += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t pt = it % p_tiles, rest = it / p_tiles, qt = rest % q_tiles, g = rest / q_tiles;
        const uint64_t j0 = qt * 16u, p0 = pt * 64u, ja = j0 + g8, jb = j0 + g8 + 8u;
        const uint16_t* qa = ja < J ? query + nvidia_cuda12__zzprivate_query(ja, g, group, query_heads) * head_dimension : 0;
        const uint16_t* qb = jb < J ? query + nvidia_cuda12__zzprivate_query(jb, g, group, query_heads) * head_dimension : 0;
        float acc[8][4];
#pragma unroll
        for (uint32_t n = 0u; n < 8u; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        for (uint64_t e0 = 0u; e0 < head_dimension; e0 += 64u) {
            uint32_t a[2][8];
            nvidia_cuda12__zzprivate_sixteen(qa ? qa + e0 + 16u * t4 : 0, a[0]);
            nvidia_cuda12__zzprivate_sixteen(qb ? qb + e0 + 16u * t4 : 0, a[1]);
#pragma unroll
            for (uint32_t n = 0u; n < 8u; ++n) {
                const uint64_t pos = p0 + 8u * n + g8;
                /* this lane's 16 codes of the key at `pos`: 8 bytes at 4 bits, 16 at 8 */
                uint32_t c[4] = { 0u, 0u, 0u, 0u };
                if (pos < length) {
                    const uint8_t* kr = codes + (pos * key_value_heads + g) * row_bytes + (e0 + 16u * t4) * d / 8u;
                    const uint2 v0 = *(const uint2*)(const void*)kr;
                    c[0] = v0.x; c[1] = v0.y;
                    if (d == 8u) { const uint2 v1 = *(const uint2*)(const void*)(kr + 8); c[2] = v1.x; c[3] = v1.y; }
                }
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    uint32_t b0, b1;
                    if (d == 4u) {
                        const uint32_t word = c[s / 2u], sh = 16u * (s % 2u);
                        b0 = pair4[(word >> sh) & 0xFFu];
                        b1 = pair4[(word >> (sh + 8u)) & 0xFFu];
                    } else {
                        const uint32_t word = c[s];
                        b0 = (uint32_t)lev8[word & 0xFFu] | ((uint32_t)lev8[(word >> 8) & 0xFFu] << 16);
                        b1 = (uint32_t)lev8[(word >> 16) & 0xFFu] | ((uint32_t)lev8[word >> 24] << 16);
                    }
                    nvidia_cuda12__zzpackage_mma(acc[n], a[0][2u * s], a[1][2u * s], a[0][2u * s + 1u], a[1][2u * s + 1u], b0, b1);
                }
            }
        }
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint64_t j = j0 + g8 + 8u * h;
            if (j >= J) continue;
            float* ph = scores + nvidia_cuda12__zzprivate_query(j, g, group, query_heads) * length;
#pragma unroll
            for (uint32_t n = 0u; n < 8u; ++n)
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint64_t pos = p0 + 8u * n + 2u * t4 + e;
                    if (pos < length)
                        ph[pos] = acc[n][2u * h + e] * nn__silicon__half_to_float(scales[pos * key_value_heads + g]) * inv;
                }
        }
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_weights_tq(float* scores, const uint16_t* query, const uint8_t* codes,
                                                                                              const uint16_t* scales, uint64_t query_heads,
                                                                                              uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                                              uint64_t d, uint64_t rows) {
    nvidia_cuda12__zzprivate_attention_weights_tq(scores, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows);
}



/* ⭐ THE CODED TIER'S SCORES IN nn'S ORDER (NN-251) — `attention_weights_tq` for a decoded position or a prompt's rows, each
 *   score nn's body's to the bit (`nn_base__vector__attention_weights_tq_body`). An element of a key is `scale · level(code)`
 *   — the row's scale, nn's level table — and a SCORE is one chain over its columns in order, `dot += q[e] · (scale · level)`,
 *   then times `1 / sqrt(head_dim)`: a block a kv head and 256 positions, a lane a position, every query head of the group (up
 *   to eight at once) on the same element, the group's queries as floats and nn's levels staged in shared memory once
 *   (`STAGING`'s `scores_nn_tq`); then each head's largest, weights and sum by `residual_weights`, nn's second half in nn's
 *   chunks (NN-274). The mix is nn's chunks' (▶ THE MIX IN nn's CHUNKS). Codes of 4 or 8 bits, up to eight queries a kv head,
 *   columns a whole number of 32, the codes on sixteen bytes and their rows a whole number of sixteen, the scales on four and
 *   an even count of kv heads (a scale is read with its neighbour); anything else keeps the scores above, the same softmax. */
#define NVIDIA_CUDA12__ZZPRIVATE_TQ_ONE_Q 4096u          /* the batch's query elements a block holds as floats */
/* A run of sixteen bytes of a key's codes into up to eight chains, in the columns' order: its elements `scale · level` first,
 * a container's in turn, then each chain's products with its query's floats read four at a time. */
template <uint32_t D>
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_tq_run(uint4 kv, float scale, const float* lev, const float* qh,
                                                                       uint64_t head_dim, uint64_t c, uint32_t m, float dot[16]) {
    const uint32_t PER = 16u / D, E = 8u * PER, MASK = (1u << D) - 1u;     /* values a container, elements a run */
    const uint32_t words[4] = { kv.x, kv.y, kv.z, kv.w };
    float el[32];
#pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w)
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {                                   /* a word's two containers in turn */
            const uint32_t unit = (words[w] >> (16u * h)) & 0xFFFFu;
#pragma unroll
            for (uint32_t s = 0u; s < PER; ++s) el[(w * 2u + h) * PER + s] = scale * lev[(unit >> (D * s)) & MASK];
        }
    const uint64_t e0 = c * E;
#pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        if (j >= m) break;
        const float4* q4 = (const float4*)(const void*)(qh + j * head_dim + e0);
#pragma unroll
        for (uint32_t v = 0u; v < E / 4u; ++v) {
            const float4 qv = q4[v];
            dot[j] += qv.x * el[4u * v];
            dot[j] += qv.y * el[4u * v + 1u];
            dot[j] += qv.z * el[4u * v + 2u];
            dot[j] += qv.w * el[4u * v + 3u];
        }
    }
}
/* The rows a block of the coded passes takes at once: whole groups of queries, eight chains and the staged queries' floats at most. */
static __host__ __device__ inline uint32_t nvidia_cuda12__zzprivate_tq_batch(uint64_t group, uint64_t width) {
    uint64_t rb = group < 16u ? 16u / group : 1u;
    while (rb > 1u && rb * group * width > NVIDIA_CUDA12__ZZPRIVATE_TQ_ONE_Q) --rb;
    return (uint32_t)rb;
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ONE_SCORES_BOUNDS void nvidia_cuda12__zzprivate_scores_nn_tq(float* p, const uint16_t* q, const uint8_t* codes,
                                                                                                       const uint16_t* scales, uint64_t q_heads,
                                                                                                       uint64_t kv_heads, uint64_t head_dim,
                                                                                                       uint64_t length, uint64_t d, uint64_t rows) {
    __shared__ __align__(16) float qs[NVIDIA_CUDA12__ZZPRIVATE_TQ_ONE_Q];
    __shared__ float lev[256];
    __shared__ uint4 ks[NVIDIA_CUDA12__ZZPRIVATE_ONE_SCORES_WARPS][NVIDIA_CUDA12__ZZPACKAGE_WARP * 5u];   /* four runs a row at a time */
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint32_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP, l = lane % W, warp = lane / W;
    const uint64_t group = q_heads / kv_heads, row_bytes = head_dim * d / 8u;
    const uint64_t rb = nvidia_cuda12__zzprivate_tq_batch(group, head_dim), batches = (rows + rb - 1u) / rb;
    const uint64_t tiles = (length + lanes - 1u) / lanes;
    const uint16_t* levels = nn_base__turboquant__levels(d);
    for (uint32_t i = lane; i < (1u << (uint32_t)d); i += lanes) lev[i] = nn__silicon__half_to_float(levels[i]);
    const float inv = 1.0f / nn__silicon__sqrtf((float)(uint32_t)head_dim);
    const uint64_t runs_all = row_bytes / 16u;
    uint4* mine = ks[warp];
    for (uint64_t b = nn__silicon__block(); b < kv_heads * tiles * batches; b += nn__silicon__blocks()) {
        const uint64_t g = b / (tiles * batches), tile = (b / batches) % tiles, bt = b % batches;
        const uint64_t r0 = bt * rb, nr = rows - r0 < rb ? rows - r0 : rb;
        __syncthreads();                                                        /* the last batch's queries read */
        for (uint64_t i = lane; i < nr * group * head_dim; i += lanes) {
            const uint64_t rr = i / (group * head_dim), rest = i % (group * head_dim);
            qs[i] = nn__silicon__half_to_float(q[((r0 + rr) * q_heads + g * group) * head_dim + rest]);
        }
        __syncthreads();
        const uint64_t t0 = tile * lanes + warp * W, t = t0 + l;
        if (t0 >= length) continue;                            /* the whole warp: its copies need every lane */
        const float scale = nn__silicon__half_to_float(scales[(t < length ? t : t0) * kv_heads + g]);
        const uint64_t chains = nr * group;
        for (uint64_t c0 = 0u; c0 < chains; c0 += 16u) {
            const uint32_t m = chains - c0 < 16u ? (uint32_t)(chains - c0) : 16u;
            const float* qh = qs + c0 * head_dim;
            float dot[16] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint64_t c = 0u; c < runs_all; ++c) {
                if (c % 4u == 0u) {                            /* the warp's 32 rows' next four runs of sixteen bytes */
                    const uint32_t runs = runs_all - c < 4u ? (uint32_t)(runs_all - c) : 4u;
                    __syncwarp();
#pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t at = i * W + l, rr = at / 4u, cc = at % 4u;
                        if (cc < runs && t0 + rr < length)
                            mine[rr * 5u + cc] = __ldg((const uint4*)(const void*)(codes + ((t0 + rr) * kv_heads + g) * row_bytes) + c + cc);
                    }
                    __syncwarp();
                }
                if (t >= length) continue;
                const uint4 kv = mine[l * 5u + c % 4u];
                if (d == 8u) nvidia_cuda12__zzprivate_tq_run<8u>(kv, scale, lev, qh, head_dim, c, m, dot);
                else         nvidia_cuda12__zzprivate_tq_run<4u>(kv, scale, lev, qh, head_dim, c, m, dot);
            }
            if (t < length)
#pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    if (j >= m) break;
                    const uint64_t cj = c0 + j, r = r0 + cj / group, h = g * group + cj % group;
                    p[(r * q_heads + h) * length + t] = dot[j] * inv;
                }
        }
    }
}
/* What the two take (▶ above). */
static inline bool nvidia_cuda12__zzprivate_tq_one_fits(const void* q, const uint8_t* codes, const uint16_t* scales, uint64_t q_heads,
                                                        uint64_t kv_heads, uint64_t head_dim, uint64_t length, uint64_t d) {
    return length != 0u && length <= 0xFFFFFFFFull && (d == 4u || d == 8u) && kv_heads != 0u && kv_heads % 2u == 0u && q_heads % kv_heads == 0u
        && q_heads / kv_heads <= NVIDIA_CUDA12__ZZPRIVATE_ONE_G && head_dim != 0u && head_dim % 32u == 0u
        && (q_heads / kv_heads) * head_dim <= 2048u && (head_dim * d / 8u) % 16u == 0u
        && ((uint64_t)(uintptr_t)q) % 4u == 0u && ((uint64_t)(uintptr_t)codes) % 16u == 0u && ((uint64_t)(uintptr_t)scales) % 4u == 0u;
}
/* The coded scores of `rows` queries (`q` a row of `q_heads` heads apart), each over the whole tier, row `r` head `h`'s at
 * `p + (r · q_heads + h) · length`, then each head's largest, weights and sum (`residual_weights_rows`, nn's second half). */
static inline void nvidia_cuda12__zzprivate_tq_weights_nn(float* p, float* res, const uint16_t* q, const uint8_t* codes, const uint16_t* scales,
                                                          uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t length, uint64_t d,
                                                          uint64_t rows) {
    const uint64_t rb = nvidia_cuda12__zzprivate_tq_batch(q_heads / kv_heads, head_dim);
    const uint64_t want = kv_heads * ((length + 255u) / 256u) * ((rows + rb - 1u) / rb);
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* sargs[] = { &p, &q, &codes, &scales, &q_heads, &kv_heads, &head_dim, &length, &d, &rows };
    const size_t ssizes[] = { sizeof p, sizeof q, sizeof codes, sizeof scales, sizeof q_heads, sizeof kv_heads, sizeof head_dim,
                              sizeof length, sizeof d, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_scores_nn_tq, "nvidia_cuda12__zzprivate_scores_nn_tq", blocks, 256u,
                        sargs, ssizes, 10u);
    uint64_t grow = 0u;
    const uint32_t heads = rows * q_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)(rows * q_heads) : NN__KERNELS__BLOCKS_MAX;
    void* wargs[] = { &p, &res, &q_heads, &head_dim, &length, &rows, &grow };
    const size_t wsizes[] = { sizeof p, sizeof res, sizeof q_heads, sizeof head_dim, sizeof length, sizeof rows, sizeof grow };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_weights_rows, "nvidia_cuda12__zzprivate_residual_weights_rows", heads,
                        256u, wargs, wsizes, 7u);
}

/* 4 or 8 bits, whole slices of 64 of a head's columns, whole groups, `q` on 16 bytes and the codes on 8; anything else is nn's. */
static inline bool nvidia_cuda12__zzprivate_tq_fits(const void* query, const void* codes, uint64_t query_heads, uint64_t key_value_heads,
                                                    uint64_t head_dimension, uint64_t length, uint64_t d) {
    return length != 0u && (d == 4u || d == 8u) && key_value_heads != 0u && query_heads % key_value_heads == 0u && head_dimension != 0u && head_dimension % 64u == 0u
        && ((uint64_t)(uintptr_t)query) % 16u == 0u && ((uint64_t)(uintptr_t)codes) % 8u == 0u;
}
static void nn_nvidia_cuda12__vector__attention_weights_tq(float* scores, float* residual, const uint16_t* query, const uint8_t* codes, const uint16_t* scales,
                                                         uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d) {
    if (!nvidia_cuda12__zzprivate_tq_fits(query, codes, query_heads, key_value_heads, head_dimension, length, d)) {
        nn_base__vector__attention_weights_tq(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d);
        return;
    }
    if (nvidia_cuda12__zzprivate_tq_one_fits(query, codes, scales, query_heads, key_value_heads, head_dimension, length, d)) {   /* nn's order (NN-251) */
        nvidia_cuda12__zzprivate_tq_weights_nn(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d, 1u);
        return;
    }
    const uint64_t items = key_value_heads * ((query_heads / key_value_heads + 15u) / 16u) * ((length + 63u) / 64u);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    uint64_t one = 1u;
    void* args[] = { &scores, &query, &codes, &scales, &query_heads, &key_value_heads, &head_dimension, &length, &d, &one };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension,
                             sizeof length, sizeof d, sizeof one };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_weights_tq, "nvidia_cuda12__zzprivate_weights_tq", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 10u);
    const uint32_t heads = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* wargs[] = { &scores, &residual, &query_heads, &head_dimension, &length };
    const size_t wsizes[] = { sizeof scores, sizeof residual, sizeof query_heads, sizeof head_dimension, sizeof length };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_weights, "nvidia_cuda12__zzprivate_residual_weights", heads, 256u,
                        wargs, wsizes, 5u);
}
static void nn_nvidia_cuda12__vector__attention_residual_mix_tq(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                              uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                              uint64_t d) {
    {   /* nn's chunks (NN-274, ▶ THE MIX IN nn's CHUNKS) */
        const nvidia_cuda12__chunk_job j = { 0, 0, residual, scores, 0, 0, 0, 0, codes, scales, d, 0, length, 0, query_heads, key_value_heads, head_dimension, 1u, 0, 0, 0 };
        if (nvidia_cuda12__zzprivate_chunk_launch(j)) return;
    }
    /* a shape the chunks do not take: nn's body, nn's order */
    nn_base__vector__attention_residual_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d);
}

/* ⭐ …AND OVER A PROMPT'S ROWS — every row the whole tier: the scores over all the rows' queries at once, each row's heads' second
 *   half, and the mix 8 queries a warp; a row's weights and residual are the one-row doors' above. */
static void nn_nvidia_cuda12__matrix__attention_weights_tq(float* scores, float* residual, const uint16_t* query, const uint8_t* codes,
                                                              const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                              uint64_t head_dimension, uint64_t length, uint64_t d, uint64_t rows) {
    if (rows == 0u || !nvidia_cuda12__zzprivate_tq_fits(query, codes, query_heads, key_value_heads, head_dimension, length, d)) {
        nn_base__matrix__attention_weights_tq(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows);
        return;
    }
    if (nvidia_cuda12__zzprivate_tq_one_fits(query, codes, scales, query_heads, key_value_heads, head_dimension, length, d)) {   /* each row its door's (NN-251) */
        nvidia_cuda12__zzprivate_tq_weights_nn(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows);
        return;
    }
    const uint64_t items = key_value_heads * ((rows * (query_heads / key_value_heads) + 15u) / 16u) * ((length + 63u) / 64u);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &scores, &query, &codes, &scales, &query_heads, &key_value_heads, &head_dimension, &length, &d, &rows };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension,
                             sizeof length, sizeof d, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_weights_tq, "nvidia_cuda12__zzprivate_weights_tq", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 10u);
    uint64_t grow = 0u;
    const uint32_t heads = rows * query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)(rows * query_heads) : NN__KERNELS__BLOCKS_MAX;
    void* wargs[] = { &scores, &residual, &query_heads, &head_dimension, &length, &rows, &grow };
    const size_t wsizes[] = { sizeof scores, sizeof residual, sizeof query_heads, sizeof head_dimension, sizeof length, sizeof rows, sizeof grow };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_weights_rows, "nvidia_cuda12__zzprivate_residual_weights_rows", heads,
                        256u, wargs, wsizes, 7u);
}
static void nn_nvidia_cuda12__matrix__attention_residual_mix_tq(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                                   uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                   uint64_t d, uint64_t rows) {
    {   /* nn's chunks (NN-274, ▶ THE MIX IN nn's CHUNKS) */
        const nvidia_cuda12__chunk_job j = { 0, 0, residual, scores, query_heads * length, 0, 0, 0, codes, scales, d, 0, length, 0, query_heads, key_value_heads, head_dimension, rows, 0, 0, 0 };
        if (nvidia_cuda12__zzprivate_chunk_launch(j)) return;
    }
    /* a shape the chunks do not take: nn's body, nn's order */
    nn_base__matrix__attention_residual_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows);
}

/* ── ⭐ ATTENTION OVER A SET ───────────────────────────────────────────────────────────────────────────────────────────
 * nn's `nn__matrix__attention_set` (`nn/gpu/kernels/kernels.cuh`): every row's head `e` attends every row's, unmasked —
 * `o[r][e] = Σ_t softmax_t(q_r · k_t / √d) · v_t` over a vision tower's patches, q, k and v side by side in a row of `qkv`.
 * nn's body keeps a softmax a lane over its share of the keys and folds the lanes; here a WARP takes 16 queries of a head
 * and walks every key 16 at a time on the tensor cores, each row's largest score and sum carried along: the scores through
 * `mma.sync` over the head's columns 16 at a time (zeros past its width), then the 16 keys' weights, rounded to halves,
 * times their values, 8 columns a product. The operands are read from where they lie, as the causal scores' are, and the
 * warps of a block take neighbouring queries of one head, so they read the same keys. The weights' sum is in floats and
 * their products with the values in halves — a row's output within the bench's tolerance of nn's, not its bits. */
#define NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS 8u      /* the head's columns in slices of 16: 128 at most */
#define NVIDIA_CUDA12__ZZPRIVATE_SET_TILES 16u     /* …and in products of 8 */

/* Two halves at `at` as one register, or zeros. */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_pair(const uint16_t* at, bool valid) {
    return valid ? *(const uint32_t*)(const void*)at : 0u;
}
/* Two floats rounded to halves, the first low — a product's operand. */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_halves(float lo, float hi) {
    return (uint32_t)__half_as_ushort(__float2half_rn(lo)) | ((uint32_t)__half_as_ushort(__float2half_rn(hi)) << 16);
}

static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_set(uint16_t* out, const uint16_t* qkv, uint64_t rows,
                                                                                        uint64_t heads, uint64_t head_dimension, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP, g = lane / 4u, t = lane % 4u;
    const uint64_t H = heads * head_dimension, stride = 3u * H, q_tiles = (rows + 15u) / 16u, items = heads * q_tiles;
    const uint32_t steps = (uint32_t)((head_dimension + 15u) / 16u), tiles = (uint32_t)(head_dimension / 8u);
    const float scale = 1.4426950408889634f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);    /* log2(e) / √d */
    for (uint64_t it = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP;
         it < items; it += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t e = it / q_tiles, ra = (it % q_tiles) * 16u + g, rb = ra + 8u;
        const uint16_t* qh = qkv + e * head_dimension;              /* row r's query head at `qh + r · stride`, its key and value */
        const uint16_t* kh = qh + H;                          /* heads H and 2H further */
        const uint16_t* vh = qh + 2u * H;
        uint32_t a[NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS][4];
#pragma unroll
        for (uint32_t s = 0u; s < NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS; ++s) {
            const uint64_t c0 = 16u * s + 2u * t, c1 = c0 + 8u;
            a[s][0] = nvidia_cuda12__zzprivate_pair(qh + ra * stride + c0, ra < rows && c0 < head_dimension);
            a[s][1] = nvidia_cuda12__zzprivate_pair(qh + rb * stride + c0, rb < rows && c0 < head_dimension);
            a[s][2] = nvidia_cuda12__zzprivate_pair(qh + ra * stride + c1, ra < rows && c1 < head_dimension);
            a[s][3] = nvidia_cuda12__zzprivate_pair(qh + rb * stride + c1, rb < rows && c1 < head_dimension);
        }
        float acc[NVIDIA_CUDA12__ZZPRIVATE_SET_TILES][4];
#pragma unroll
        for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        float top[2] = { -NN__KERNELS__INFINITY, -NN__KERNELS__INFINITY }, sum[2] = { 0.0f, 0.0f };   /* rows g, g + 8 */
        for (uint64_t k0 = 0u; k0 < rows; k0 += 16u) {
            /* ① the scores of 16 keys, two products of 8: lane `4g + t` holds keys `2t, 2t + 1` of each, rows g and g + 8 */
            float sc[2][4];
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n) {
                sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
                const uint64_t key = k0 + 8u * n + g;
                const uint16_t* kr = kh + key * stride;
#pragma unroll
                for (uint32_t s = 0u; s < NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS; ++s) {
                    if (s < steps) {
                        const uint64_t c0 = 16u * s + 2u * t, c1 = c0 + 8u;
                        nvidia_cuda12__zzpackage_mma(sc[n], a[s][0], a[s][1], a[s][2], a[s][3],
                                                     nvidia_cuda12__zzprivate_pair(kr + c0, key < rows && c0 < head_dimension),
                                                     nvidia_cuda12__zzprivate_pair(kr + c1, key < rows && c1 < head_dimension));
                    }
                }
            }
            /* ② each row's largest so far, overflowed the four lanes that hold it; what came before scaled down to it */
            float best[2] = { top[0], top[1] };
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n)
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const uint64_t key = k0 + 8u * n + 2u * t + (c & 1u);
                    sc[n][c] = key < rows ? sc[n][c] * scale : -NN__KERNELS__INFINITY;
                    best[c >> 1] = fmaxf(best[c >> 1], sc[n][c]);
                }
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                best[h] = fmaxf(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 1));
                best[h] = fmaxf(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 2));
            }
            const float keep0 = exp2f(top[0] - best[0]), keep1 = exp2f(top[1] - best[1]);
            top[0] = best[0];
            top[1] = best[1];
            sum[0] *= keep0;
            sum[1] *= keep1;
#pragma unroll
            for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
                acc[j][0] *= keep0; acc[j][1] *= keep0; acc[j][2] *= keep1; acc[j][3] *= keep1;
            }
            float w[2][4];
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n)
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    w[n][c] = exp2f(sc[n][c] - top[c >> 1]);
                    sum[c >> 1] += w[n][c];
                }
            /* ③ the weights as a product's A — the scores' layout is A's, keys `2t` and `2t + 8` — times the values' 8
             *   columns a product: lane `4g + t` reads column `8j + g` of keys `2t, 2t + 1` and `2t + 8, 2t + 9` */
            const uint32_t p0 = nvidia_cuda12__zzprivate_halves(w[0][0], w[0][1]), p1 = nvidia_cuda12__zzprivate_halves(w[0][2], w[0][3]);
            const uint32_t p2 = nvidia_cuda12__zzprivate_halves(w[1][0], w[1][1]), p3 = nvidia_cuda12__zzprivate_halves(w[1][2], w[1][3]);
            const uint64_t ka = k0 + 2u * t, kb = ka + 8u;
#pragma unroll
            for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
                if (j < tiles) {
                    const uint16_t* vc = vh + 8u * j + g;
                    const uint32_t b0 = (uint32_t)(ka < rows ? vc[ka * stride] : 0u) | ((uint32_t)(ka + 1u < rows ? vc[(ka + 1u) * stride] : 0u) << 16);
                    const uint32_t b1 = (uint32_t)(kb < rows ? vc[kb * stride] : 0u) | ((uint32_t)(kb + 1u < rows ? vc[(kb + 1u) * stride] : 0u) << 16);
                    nvidia_cuda12__zzpackage_mma(acc[j], p0, p1, p2, p3, b0, b1);
                }
            }
        }
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 1);
            sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 2);
        }
#pragma unroll
        for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
            if (j < tiles) {
                const uint64_t d = e * head_dimension + 8u * j + 2u * t;
                if (ra < rows) {
                    out[ra * H + d] = nn_base__half__from_float(acc[j][0] / sum[0], overflowed);
                    out[ra * H + d + 1u] = nn_base__half__from_float(acc[j][1] / sum[0], overflowed);
                }
                if (rb < rows) {
                    out[rb * H + d] = nn_base__half__from_float(acc[j][2] / sum[1], overflowed);
                    out[rb * H + d + 1u] = nn_base__half__from_float(acc[j][3] / sum[1], overflowed);
                }
            }
        }
    }
}

/* What it takes: a head of whole products of 8 columns, 128 at most, and `qkv` on four bytes (its pairs' loads). */
static void nn_nvidia_cuda12__matrix__attention_set(uint16_t* out, const uint16_t* qkv, uint64_t rows, uint64_t heads, uint64_t head_dimension,
                                                  unsigned int* overflowed) {
    if (rows == 0u || heads == 0u || head_dimension == 0u || head_dimension % 8u != 0u || head_dimension > 16u * NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS
     || ((uint64_t)(uintptr_t)qkv) % 4u != 0u || ((uint64_t)(uintptr_t)out) % 2u != 0u) {
        nn_base__matrix__attention_set(out, qkv, rows, heads, head_dimension, overflowed);
        return;
    }
    const uint64_t items = heads * ((rows + 15u) / 16u);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &qkv, &rows, &heads, &head_dimension, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof qkv, sizeof rows, sizeof heads, sizeof head_dimension, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_set, "nvidia_cuda12__zzprivate_set", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 6u);
}

/* ── ⭐ ATTENTION WITH A KEY LIMIT A ROW ───────────────────────────────────────────────────────────────────────────────
 * nn's `nn__matrix__attention_limits`: query row r attends the key rows `0 .. limits[r]` — a diffusion transformer's sequence, its
 * prompt causal, a reference picture's rows their whole block, the generated picture's every row; and a later step's
 * picture rows alone against the prompt's keys kept from the first. The set's warp above, with q, k and v apart, each on
 * its own stride: a warp's 16 queries walk the keys 16 at a time up to the largest of their limits, and a key past a
 * row's own limit scores as no key for that row. A row's arithmetic is the same whichever rows share its warp — its
 * scores and its products are its own, every warp's tiles start at key 0, and a tile past its limit leaves its largest,
 * its sum and its values as they were — so a later step's rows alone answer what they answer among every row. A row whose
 * limit is 0 answers zeros, as nn's. `MEASURED` (precision, an RTX 5060 Ti; a block's attention of Qwen-Image 2.1 at
 * 1024²: 4,123 rows, 27 of them causal, 24 heads of 128, q, k and v planes of their own): 0.031 s, where nn's took 2.28 s;
 * 2.6e-4 of the largest from nn's, and a later step's 4,096 rows alone the whole run's to the bit. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_limits(uint16_t* out, const uint16_t* q, const uint16_t* k,
                                                                                           const uint16_t* vector, const uint32_t* limits,
                                                                                           uint64_t rows, uint64_t heads, uint64_t head_dimension,
                                                                                           uint64_t q_stride, uint64_t kv_stride,
                                                                                           unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP, g = lane / 4u, t = lane % 4u;
    const uint64_t H = heads * head_dimension, q_tiles = (rows + 15u) / 16u, items = heads * q_tiles;
    const uint32_t steps = (uint32_t)((head_dimension + 15u) / 16u), tiles = (uint32_t)(head_dimension / 8u);
    const float scale = 1.4426950408889634f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);    /* log2(e) / √d */
    for (uint64_t it = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP;
         it < items; it += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t e = it / q_tiles, ra = (it % q_tiles) * 16u + g, rb = ra + 8u;
        const uint16_t* qh = q + e * head_dimension;                /* row r's query head at `qh + r · q_stride`, key and value */
        const uint16_t* kh = k + e * head_dimension;                /* rows `kv_stride` apart */
        const uint16_t* vh = vector + e * head_dimension;
        const uint32_t la = ra < rows ? limits[ra] : 0u, lb = rb < rows ? limits[rb] : 0u;   /* rows g and g + 8's */
        uint32_t most = la > lb ? la : lb;                    /* the warp's largest, the same in every lane */
        most = max(most, __shfl_xor_sync(0xFFFFFFFFu, most, 4));
        most = max(most, __shfl_xor_sync(0xFFFFFFFFu, most, 8));
        most = max(most, __shfl_xor_sync(0xFFFFFFFFu, most, 16));
        uint32_t a[NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS][4];
#pragma unroll
        for (uint32_t s = 0u; s < NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS; ++s) {
            const uint64_t c0 = 16u * s + 2u * t, c1 = c0 + 8u;
            a[s][0] = nvidia_cuda12__zzprivate_pair(qh + ra * q_stride + c0, ra < rows && c0 < head_dimension);
            a[s][1] = nvidia_cuda12__zzprivate_pair(qh + rb * q_stride + c0, rb < rows && c0 < head_dimension);
            a[s][2] = nvidia_cuda12__zzprivate_pair(qh + ra * q_stride + c1, ra < rows && c1 < head_dimension);
            a[s][3] = nvidia_cuda12__zzprivate_pair(qh + rb * q_stride + c1, rb < rows && c1 < head_dimension);
        }
        float acc[NVIDIA_CUDA12__ZZPRIVATE_SET_TILES][4];
#pragma unroll
        for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        float top[2] = { -NN__KERNELS__INFINITY, -NN__KERNELS__INFINITY }, sum[2] = { 0.0f, 0.0f };   /* rows g, g + 8 */
        for (uint64_t k0 = 0u; k0 < most; k0 += 16u) {
            /* ① the scores of 16 keys, two products of 8: lane `4g + t` holds keys `2t, 2t + 1` of each, rows g and g + 8 */
            float sc[2][4];
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n) {
                sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
                const uint64_t key = k0 + 8u * n + g;
                const uint16_t* kr = kh + key * kv_stride;
#pragma unroll
                for (uint32_t s = 0u; s < NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS; ++s) {
                    if (s < steps) {
                        const uint64_t c0 = 16u * s + 2u * t, c1 = c0 + 8u;
                        nvidia_cuda12__zzpackage_mma(sc[n], a[s][0], a[s][1], a[s][2], a[s][3],
                                                     nvidia_cuda12__zzprivate_pair(kr + c0, key < most && c0 < head_dimension),
                                                     nvidia_cuda12__zzprivate_pair(kr + c1, key < most && c1 < head_dimension));
                    }
                }
            }
            /* ② each row's largest so far, overflowed the four lanes that hold it, its keys past its limit none; what came
             *   before scaled down to it — from 0 while a row has seen no key, so its sums stay zeros */
            float best[2] = { top[0], top[1] };
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n)
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const uint64_t key = k0 + 8u * n + 2u * t + (c & 1u);
                    sc[n][c] = key < (c < 2u ? la : lb) ? sc[n][c] * scale : -NN__KERNELS__INFINITY;
                    best[c >> 1] = fmaxf(best[c >> 1], sc[n][c]);
                }
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                best[h] = fmaxf(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 1));
                best[h] = fmaxf(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 2));
            }
            const float ref0 = best[0] > -NN__KERNELS__INFINITY ? best[0] : 0.0f;
            const float ref1 = best[1] > -NN__KERNELS__INFINITY ? best[1] : 0.0f;
            const float keep0 = exp2f(top[0] - ref0), keep1 = exp2f(top[1] - ref1);
            top[0] = best[0];
            top[1] = best[1];
            sum[0] *= keep0;
            sum[1] *= keep1;
#pragma unroll
            for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
                acc[j][0] *= keep0; acc[j][1] *= keep0; acc[j][2] *= keep1; acc[j][3] *= keep1;
            }
            float w[2][4];
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n)
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    w[n][c] = exp2f(sc[n][c] - (c < 2u ? ref0 : ref1));
                    sum[c >> 1] += w[n][c];
                }
            /* ③ the weights as a product's A, times the values' 8 columns a product, as the set's */
            const uint32_t p0 = nvidia_cuda12__zzprivate_halves(w[0][0], w[0][1]), p1 = nvidia_cuda12__zzprivate_halves(w[0][2], w[0][3]);
            const uint32_t p2 = nvidia_cuda12__zzprivate_halves(w[1][0], w[1][1]), p3 = nvidia_cuda12__zzprivate_halves(w[1][2], w[1][3]);
            const uint64_t ka = k0 + 2u * t, kb = ka + 8u;
#pragma unroll
            for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
                if (j < tiles) {
                    const uint16_t* vc = vh + 8u * j + g;
                    const uint32_t b0 = (uint32_t)(ka < most ? vc[ka * kv_stride] : 0u) | ((uint32_t)(ka + 1u < most ? vc[(ka + 1u) * kv_stride] : 0u) << 16);
                    const uint32_t b1 = (uint32_t)(kb < most ? vc[kb * kv_stride] : 0u) | ((uint32_t)(kb + 1u < most ? vc[(kb + 1u) * kv_stride] : 0u) << 16);
                    nvidia_cuda12__zzpackage_mma(acc[j], p0, p1, p2, p3, b0, b1);
                }
            }
        }
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 1);
            sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 2);
        }
#pragma unroll
        for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
            if (j < tiles) {
                const uint64_t d = e * head_dimension + 8u * j + 2u * t;
                if (ra < rows) {
                    out[ra * H + d] = sum[0] > 0.0f ? nn_base__half__from_float(acc[j][0] / sum[0], overflowed) : 0u;
                    out[ra * H + d + 1u] = sum[0] > 0.0f ? nn_base__half__from_float(acc[j][1] / sum[0], overflowed) : 0u;
                }
                if (rb < rows) {
                    out[rb * H + d] = sum[1] > 0.0f ? nn_base__half__from_float(acc[j][2] / sum[1], overflowed) : 0u;
                    out[rb * H + d + 1u] = sum[1] > 0.0f ? nn_base__half__from_float(acc[j][3] / sum[1], overflowed) : 0u;
                }
            }
        }
    }
}

/* What it takes: a head of whole products of 8 columns, 128 at most; q, k and v on four bytes and their strides even
 * (their pairs' loads). */
static void nn_nvidia_cuda12__matrix__attention_limits(uint16_t* out, const uint16_t* query, const uint16_t* keys, const uint16_t* values,
                                                     const uint32_t* limits, uint64_t rows, uint64_t heads, uint64_t head_dimension,
                                                     uint64_t q_stride, uint64_t kv_stride, unsigned int* overflowed) {
    if (rows == 0u || heads == 0u || head_dimension == 0u || head_dimension % 8u != 0u || head_dimension > 16u * NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS
     || ((uint64_t)(uintptr_t)query) % 4u != 0u || ((uint64_t)(uintptr_t)keys) % 4u != 0u || ((uint64_t)(uintptr_t)values) % 4u != 0u
     || q_stride % 2u != 0u || kv_stride % 2u != 0u || ((uint64_t)(uintptr_t)out) % 2u != 0u) {
        nn_base__matrix__attention_limits(out, query, keys, values, limits, rows, heads, head_dimension, q_stride, kv_stride, overflowed);
        return;
    }
    const uint64_t items = heads * ((rows + 15u) / 16u);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &query, &keys, &values, &limits, &rows, &heads, &head_dimension, &q_stride, &kv_stride, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof query, sizeof keys, sizeof values, sizeof limits, sizeof rows, sizeof heads, sizeof head_dimension,
                             sizeof q_stride, sizeof kv_stride, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_limits, "nvidia_cuda12__zzprivate_limits", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 11u);
}

/* ── ⭐ A LATENT'S ATTENTION — GLM's AND DEEPSEEK'S, ONE KV HEAD OF 512 READ BY MANY QUERY HEADS ───────────────────────── */

/* ⭐ THE GROUPED SCORES IN TILES — nn's `scores_grouped` and `scores_grouped_rows` where a kv head's queries are many: its
 *   work is the GEMM it is, its rows the group's query heads, its columns the key positions, summed over the head's width —
 *   64 heads by 64 positions a block, the width 64 columns at a time staged in shared memory, a lane 4 heads by 4 positions
 *   16 apart. Each dot is nn's: one chain of `dot2` over the width's pairs in order, then the scale — ⛔ not the tensor
 *   cores, whose sums are in their own order — so the scores are nn's generic kernel's to the bit, and the keys are read
 *   once for every head of the group, where nn's lanes read them a group of eight positions at a time. Row `u` of the rows
 *   form is the one-row form at its own length. */
#define NVIDIA_CUDA12__ZZPRIVATE_LT_KT 64u
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_scores_tile(float* p, const uint16_t* q, const uint16_t* k,
                                                                                    uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                                                                                    uint64_t length, uint64_t g, uint64_t mi, uint64_t ni,
                                                                                    uint32_t (*qs)[NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u],
                                                                                    uint32_t (*ks)[NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u]) {
    const uint32_t t = (uint32_t)nn__silicon__lane(), n = (uint32_t)nn__silicon__lanes();
    const uint32_t tr = (t / 16u) * 4u, tp = t % 16u;
    const uint64_t group = q_heads / kv_heads, krow = kv_heads * head_dim, m0 = mi * 64u, n0 = ni * 64u;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dim);
    float sum[4][4];
#pragma unroll
    for (uint32_t a = 0u; a < 4u; ++a)
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) sum[a][c] = 0.0f;
    for (uint64_t k0 = 0u; k0 < head_dim; k0 += NVIDIA_CUDA12__ZZPRIVATE_LT_KT) {
        /* a slice: 64 query heads and 64 keys, eight halves an item, two items a lane */
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t i = t + n * s, r = i / 8u, c = (i % 8u) * 4u;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u), kv = make_uint4(0u, 0u, 0u, 0u);
            const uint64_t m = m0 + r, pos = n0 + r;
            if (m < group) qv = *(const uint4*)(const void*)(q + (g * group + m) * head_dim + k0 + 2u * c);
            if (pos < length) kv = *(const uint4*)(const void*)(k + pos * krow + g * head_dim + k0 + 2u * c);
            qs[r][c] = qv.x; qs[r][c + 1u] = qv.y; qs[r][c + 2u] = qv.z; qs[r][c + 3u] = qv.w;
            ks[r][c] = kv.x; ks[r][c + 1u] = kv.y; ks[r][c + 2u] = kv.z; ks[r][c + 3u] = kv.w;
        }
        __syncthreads();
#pragma unroll 4
        for (uint32_t c = 0u; c < NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u; ++c) {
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
        __syncthreads();
    }
#pragma unroll
    for (uint32_t a = 0u; a < 4u; ++a) {
        const uint64_t m = m0 + tr + a;
        if (m >= group) continue;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint64_t pos = n0 + tp + 16u * j;
            if (pos < length) p[(g * group + m) * length + pos] = sum[a][j] * scale;
        }
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_latent_scores(float* scores, const uint16_t* query, const uint16_t* key,
                                                                                     uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                                     uint64_t length) {
    __shared__ uint32_t qs[64][NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u];
    __shared__ uint32_t ks[64][NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u];
    const uint64_t mt = (query_heads / key_value_heads + 63u) / 64u, nt = (length + 63u) / 64u;
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * mt * nt; b += nn__silicon__blocks())
        nvidia_cuda12__zzprivate_scores_tile(scores, query, key, query_heads, key_value_heads, head_dimension, length, b / (mt * nt), (b / nt) % mt, b % nt, qs, ks);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_latent_scores_rows(float* scores, uint64_t p_row, const uint16_t* query,
                                                                                          uint64_t q_row, const uint16_t* key, uint64_t k_row,
                                                                                          const uint32_t* lens, uint64_t query_heads,
                                                                                          uint64_t key_value_heads, uint64_t head_dimension, uint64_t most,
                                                                                          uint64_t rows) {
    __shared__ uint32_t qs[64][NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u];
    __shared__ uint32_t ks[64][NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u];
    const uint64_t mt = (query_heads / key_value_heads + 63u) / 64u, nt = (most + 63u) / 64u, per = key_value_heads * mt * nt;
    for (uint64_t b = nn__silicon__block(); b < rows * per; b += nn__silicon__blocks()) {
        const uint64_t u = b / per, rest = b - u * per, length = (uint64_t)lens[u];
        const uint64_t ni = rest % nt;
        if (ni * 64u >= length) continue;                                    /* the block's alike: the row's keys end before it */
        nvidia_cuda12__zzprivate_scores_tile(scores + u * p_row, query + u * q_row, key + u * k_row, query_heads, key_value_heads, head_dimension, length,
                                                    rest / (mt * nt), (rest / nt) % mt, ni, qs, ks);
    }
}
/* Whether the tile takes the scores: at least 32 query heads a kv head, the width whole slices of 64, every query and key
 * row on sixteen bytes. A query alone takes it at any length: `MEASURED` (test/src_gemv_27b_bench.cpp, BENCH_ATTENTION_ONLY,
 * the RTX 5060 Ti, GLM's 64 heads on a latent of 512) 23.8 us against nn's 99.0 at 37 keys, 24.3 against 100.1 at 640, 25.0
 * against 116.0 at 2,048, the launch and its wait included. */
static inline bool nvidia_cuda12__zzprivate_latent_scores_fit(const uint16_t* query, const uint16_t* key, uint64_t query_heads, uint64_t key_value_heads,
                                                             uint64_t head_dimension) {
    return key_value_heads != 0u && query_heads % key_value_heads == 0u && query_heads / key_value_heads >= 32u && head_dimension != 0u && head_dimension % 64u == 0u
        && ((uint64_t)(uintptr_t)query) % 16u == 0u && ((uint64_t)(uintptr_t)key) % 16u == 0u;
}
/* ⭐ A SMALL GROUP'S SCORES — a kv head's few query heads (Inkling 2's 24 over 8 kv heads of 128, a group of 3; its
 *   relative bias, 24 over one of 16) — which the latent kernel above, a warp 32 query heads, does not fit. nn's body
 *   gives an item a (kv head, eight positions, query head) and at a few hundred positions launches one block: `MEASURED`
 *   22 µs a call, 96 calls a token (nsys on the precision's 5060 Ti). Here a warp takes a kv head and `32 / P` positions,
 *   `P` lanes a position, each lane a run of eight halves of the key row read once in sixteen bytes; every query head
 *   of the group is dotted with it on the lane through `nn__silicon__dot2`, the `P` lanes' parts folded by the warp's
 *   shuffles one lane apart, then two, …, and the position's first lane writes. A key row of `8P` halves, `P` 1 to 32; a
 *   row of more is walked 256 halves a lane-step in the same order. The scores' last bits are this kernel's own sum,
 *   the same every call. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_small_group_scores(float* scores, const uint16_t* query, const uint16_t* key,
        uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint32_t P) {
    const uint32_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP, lane = (uint32_t)nn__silicon__lane() % W, warps = (uint32_t)nn__silicon__lanes() / W;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension, chunks = head_dimension / 8u;
    const uint32_t per = W / P, seg = lane / P, part = lane % P;
    const uint64_t tiles = (length + per - 1u) / per;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension);
    for (uint64_t task = (uint64_t)nn__silicon__block() * warps + (uint32_t)nn__silicon__lane() / W; task < key_value_heads * tiles;
         task += (uint64_t)nn__silicon__blocks() * warps) {
        const uint64_t g = task / tiles, t = (task % tiles) * per + seg;
        const bool live = t < length;
        const uint4* kr = (const uint4*)(const void*)(key + (live ? t : 0u) * row + g * head_dimension);
        for (uint64_t hg = 0u; hg < group; ++hg) {
            const uint64_t h = g * group + hg;
            const uint4* qr = (const uint4*)(const void*)(query + h * head_dimension);
            float dot = 0.0f;
            for (uint64_t c = part; c < chunks; c += P) {
                const uint4 kv = kr[c], qv = qr[c];
                dot = nn__silicon__dot2(qv.x, kv.x, dot);
                dot = nn__silicon__dot2(qv.y, kv.y, dot);
                dot = nn__silicon__dot2(qv.z, kv.z, dot);
                dot = nn__silicon__dot2(qv.w, kv.w, dot);
            }
            for (uint32_t m = 1u; m < P; m <<= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, (int)m);
            if (live && part == 0u) scores[h * length + t] = dot * scale;
        }
    }
}
/* The lanes a position takes: a key row's runs of eight, up to the warp's 32, a power of two that divides the runs or
 * (past 32) the warp's width; 0 where a row is none of these. */
static inline uint32_t nvidia_cuda12__zzprivate_small_group_lanes(uint64_t head_dimension) {
    if (head_dimension == 0u || head_dimension % 8u != 0u) return 0u;
    const uint64_t chunks = head_dimension / 8u;
    if (chunks >= NVIDIA_CUDA12__ZZPACKAGE_WARP) return chunks % NVIDIA_CUDA12__ZZPACKAGE_WARP == 0u ? NVIDIA_CUDA12__ZZPACKAGE_WARP : 0u;
    return (chunks & (chunks - 1u)) == 0u ? (uint32_t)chunks : 0u;
}
static inline bool nvidia_cuda12__zzprivate_small_group_launch(float* scores, const uint16_t* query, const uint16_t* key, uint64_t query_heads,
                                                               uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    uint32_t P = nvidia_cuda12__zzprivate_small_group_lanes(head_dimension);
    if (P == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || ((uint64_t)(uintptr_t)query) % 16u != 0u
     || ((uint64_t)(uintptr_t)key) % 16u != 0u)
        return false;
    const uint64_t per = NVIDIA_CUDA12__ZZPACKAGE_WARP / P, warps = key_value_heads * ((length + per - 1u) / per), want = (warps + 7u) / 8u;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &query, &key, &query_heads, &key_value_heads, &head_dimension, &length, &P };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof key, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length, sizeof P };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_small_group_scores, "nvidia_cuda12__zzprivate_small_group_scores", blocks,
                        256u, args, sizes, 8u);
    return true;
}
static void nn_nvidia_cuda12__vector__attention_score(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                             uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (length == 0u) return;
    if (nvidia_cuda12__zzprivate_scores_one_launch(scores, query, keys, query_heads, key_value_heads, head_dimension, length)) return;
    if (!nvidia_cuda12__zzprivate_latent_scores_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        if (!nvidia_cuda12__zzprivate_small_group_launch(scores, query, keys, query_heads, key_value_heads, head_dimension, length))
            nn_base__vector__attention_score(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    const uint64_t tiles = key_value_heads * ((query_heads / key_value_heads + 63u) / 64u) * ((length + 63u) / 64u);
    const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &length };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_latent_scores, "nvidia_cuda12__zzprivate_latent_scores", blocks, 256u,
                        args, sizes, 7u);
}
/* ⭐ A SMALL GROUP'S SCORES, ROWS AT ONCE, IN nn's ORDER — the rows door's queries each over keys of its own (QSA's chosen
 *   rows: Qwen 4's 16 query heads over 2 kv heads of 256, a group of 8), which the latent kernel below, a warp 32 query
 *   heads, does not fit. nn's body gives an item a (row, kv head, eight positions, query head) and walks each dot on one
 *   lane: `MEASURED` 7.0 s of the card's 26.8 s in Qwen 4 35B's 20k prompt (nsys on the precision's 5060 Ti,
 *   measurements/2026-12-25_q4_small_group_scores_rows_precision.md). Here a warp takes a (row, kv head) and 32 positions,
 *   the group's queries held in its registers as floats; at each position every lane reads its runs of two halves of the
 *   key row once for the whole group, and each dot is nn's (NN-290 1a, ▶ `nn__reduce__zzprivate_dot_halves`): lane i
 *   chains units i, i + 64, … (nn's partial i) and units i + 32, i + 96, … (its partial i + 32) by nn's fused
 *   multiply-add, each element onto its unit's chain in order from +0; the two added, then the halving tree 16 … 1 by the
 *   warp's shuffles, lane i with lane i ^ h — for i below h nn's add of partial i and i + h, above it the same two values
 *   the other way round, which IEEE's add gives the same — so every lane ends with nn's sum, and the scores are nn's to
 *   the bit. A warp takes `tw` positions, 32 where the launch has warps enough for the card (eight a multiprocessor)
 *   and fewer until it has (a few short rows: `MEASURED` the bench's 4 rows of 77, 16 heads over one of 64, 63.4 µs at 32
 *   against nn's 44.8); lane j keeps position t0 + j's scores and writes them a query head's row at a time. A key row of
 *   `D = 64·KD` halves, KD 1, 2, 4 or 8, and a group of at most 32 / KD heads (the queries' 64 floats a lane). */
template <uint32_t KD>
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_small_group_scores_rows(float* scores, uint64_t p_row,
                                                                                 const uint16_t* query, uint64_t q_row, const uint16_t* keys,
                                                                                 uint64_t k_row, const uint32_t* lens, uint64_t query_heads,
                                                                                 uint64_t key_value_heads, uint64_t most, uint64_t rows, uint32_t tw) {
    const uint32_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP, GM = 32u / KD, D = 64u * KD;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % W, warps = (uint32_t)nn__silicon__lanes() / W;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D, tiles = (most + tw - 1u) / tw;
    const uint64_t per = key_value_heads * tiles;
    const float scale = 1.0f / nn__silicon__sqrtf((float)D);
    for (uint64_t task = (uint64_t)nn__silicon__block() * warps + (uint32_t)nn__silicon__lane() / W; task < rows * per;
         task += (uint64_t)nn__silicon__blocks() * warps) {
        const uint64_t u = task / per, rem = task % per, g = rem / tiles, t0 = (rem % tiles) * tw, length = (uint64_t)lens[u];
        if (t0 >= length) continue;
        /* head hg's runs at 2·lane + 64·k of its row, k below KD, as floats */
        float q[32u / KD][2u * KD];
#pragma unroll
        for (uint32_t hg = 0u; hg < GM; ++hg) {
#pragma unroll
            for (uint32_t k = 0u; k < KD; ++k) {
                const uint32_t two = hg < group
                    ? *(const uint32_t*)(const void*)(query + u * q_row + (g * group + hg) * D + 2u * lane + 64u * k) : 0u;
                q[hg][2u * k] = nn__silicon__half_to_float((uint16_t)(two & 0xFFFFu));
                q[hg][2u * k + 1u] = nn__silicon__half_to_float((uint16_t)(two >> 16));
            }
        }
        float mine[32u / KD];
#pragma unroll
        for (uint32_t hg = 0u; hg < GM; ++hg) mine[hg] = 0.0f;
        const uint32_t span = length - t0 < tw ? (uint32_t)(length - t0) : tw;
        for (uint32_t j = 0u; j < span; ++j) {
            const uint16_t* kr = keys + u * k_row + (t0 + j) * row + g * D + 2u * lane;
            float kf[2u * KD];
#pragma unroll
            for (uint32_t k = 0u; k < KD; ++k) {
                const uint32_t two = *(const uint32_t*)(const void*)(kr + 64u * k);
                kf[2u * k] = nn__silicon__half_to_float((uint16_t)(two & 0xFFFFu));
                kf[2u * k + 1u] = nn__silicon__half_to_float((uint16_t)(two >> 16));
            }
#pragma unroll
            for (uint32_t hg = 0u; hg < GM; ++hg) {
                if (hg < group) {
                    float lo = 0.0f, hi = 0.0f;
#pragma unroll
                    for (uint32_t k = 0u; k < KD; ++k) {
                        if (k % 2u == 0u) {
                            lo = nn_base__float__multiply_add(q[hg][2u * k], kf[2u * k], lo);
                            lo = nn_base__float__multiply_add(q[hg][2u * k + 1u], kf[2u * k + 1u], lo);
                        } else {
                            hi = nn_base__float__multiply_add(q[hg][2u * k], kf[2u * k], hi);
                            hi = nn_base__float__multiply_add(q[hg][2u * k + 1u], kf[2u * k + 1u], hi);
                        }
                    }
                    float p = nn_base__float__add(lo, hi);
#pragma unroll
                    for (uint32_t h = 16u; h >= 1u; h >>= 1) p = nn_base__float__add(p, __shfl_xor_sync(0xFFFFFFFFu, p, (int)h));
                    if (lane == j) mine[hg] = p * scale;
                }
            }
        }
#pragma unroll
        for (uint32_t hg = 0u; hg < GM; ++hg)
            if (hg < group && lane < span) scores[u * p_row + (g * group + hg) * length + t0 + lane] = mine[hg];
    }
}
/* The bound card's multiprocessors, asked once a card (1 where the runtime does not say). */
#define NVIDIA_CUDA12__ZZPRIVATE_SG_CARDS 64
static inline uint64_t nvidia_cuda12__zzprivate_small_group_sms(void) {
    static int known[NVIDIA_CUDA12__ZZPRIVATE_SG_CARDS];
    int dev = 0, m = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= NVIDIA_CUDA12__ZZPRIVATE_SG_CARDS) return 1u;
    if (known[dev] == 0) known[dev] = cudaDeviceGetAttribute(&m, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && m > 0 ? m : 1;
    return (uint64_t)known[dev];
}
static inline bool nvidia_cuda12__zzprivate_small_group_rows_launch(float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row,
                                                                    const uint16_t* keys, uint64_t k_row, const uint32_t* lens,
                                                                    uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                    uint64_t most, uint64_t rows) {
    const uint64_t KD = head_dimension / 64u;
    if (rows == 0u || most == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension % 64u != 0u
     || (KD != 1u && KD != 2u && KD != 4u && KD != 8u) || (query_heads / key_value_heads) * KD > 32u || q_row % 2u != 0u
     || k_row % 2u != 0u || ((uint64_t)(uintptr_t)query) % 4u != 0u || ((uint64_t)(uintptr_t)keys) % 4u != 0u)
        return false;
    /* 32 positions a warp, halved while the launch has fewer warps than eight a multiprocessor */
    const uint64_t enough = 8u * nvidia_cuda12__zzprivate_small_group_sms();
    uint32_t tw = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    while (tw > 1u && rows * key_value_heads * ((most + tw - 1u) / tw) < enough) tw /= 2u;
    const uint64_t warps = rows * key_value_heads * ((most + tw - 1u) / tw), want = (warps + 7u) / 8u;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &p_row, &query, &q_row, &keys, &k_row, &lens, &query_heads, &key_value_heads, &most, &rows, &tw };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof q_row, sizeof keys, sizeof k_row, sizeof lens,
                             sizeof query_heads, sizeof key_value_heads, sizeof most, sizeof rows, sizeof tw };
    const void* k = KD == 1u ? (const void*)nvidia_cuda12__zzprivate_small_group_scores_rows<1u>
                  : KD == 2u ? (const void*)nvidia_cuda12__zzprivate_small_group_scores_rows<2u>
                  : KD == 4u ? (const void*)nvidia_cuda12__zzprivate_small_group_scores_rows<4u>
                             : (const void*)nvidia_cuda12__zzprivate_small_group_scores_rows<8u>;
    nn__silicon__launch(k, "nvidia_cuda12__zzprivate_small_group_scores_rows", blocks, 256u, args, sizes, 12u);
    return true;
}
static void nn_nvidia_cuda12__matrix__attention_score(float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row,
                                                                  const uint16_t* keys, uint64_t k_row, const uint32_t* lens, uint64_t query_heads,
                                                                  uint64_t key_value_heads, uint64_t head_dimension, uint64_t most, uint64_t rows) {
    if (rows == 0u || most == 0u || q_row % 8u != 0u || k_row % 8u != 0u
        || !nvidia_cuda12__zzprivate_latent_scores_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        if (!nvidia_cuda12__zzprivate_small_group_rows_launch(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads,
                                                              head_dimension, most, rows))
            nn_base__matrix__attention_score(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, head_dimension, most, rows);
        return;
    }
    const uint64_t tiles = rows * key_value_heads * ((query_heads / key_value_heads + 63u) / 64u) * ((most + 63u) / 64u);
    const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &p_row, &query, &q_row, &keys, &k_row, &lens, &query_heads, &key_value_heads, &head_dimension, &most, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof q_row, sizeof keys, sizeof k_row, sizeof lens, sizeof query_heads,
                             sizeof key_value_heads, sizeof head_dimension, sizeof most, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_latent_scores_rows, "nvidia_cuda12__zzprivate_latent_scores_rows", blocks,
                        256u, args, sizes, 12u);
}

/* Whole groups, a head's columns in whole warps, the weights on 4 bytes; anything else is nn's. */
static void nn_nvidia_cuda12__matrix__attention_mix(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                       uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
                                                       uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    {   /* nn's chunks (NN-274, ▶ THE MIX IN nn's CHUNKS) */
        const nvidia_cuda12__chunk_job j = { out, o_row, 0, scores, p_row, 0, values, v_row, 0, 0, 0, lens, 0, 0, query_heads, key_value_heads, head_dimension, rows, 0, 0, overflowed };
        if (nvidia_cuda12__zzprivate_chunk_launch(j)) return;
    }
    /* a shape the chunks do not take: nn's body, nn's order */
    nn_base__matrix__attention_mix(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, head_dimension, rows, overflowed);
}

/* ⭐ MLA's ABSORB, A WARP 32 OF A HEAD'S COLUMNS OVER 8 ROWS — nn's `absorb` and `absorb_rows`: each column's sum
 *   `Σᵢ W[i][c] · q[i]` in nn's order (1a, ▶ nn's `nn__attention__zzprivate_absorb_head`): units of two halves, unit u
 *   partial u mod 64, each a chain of fused multiply-adds from +0, then the halving tree — a lane a column, its own whole
 *   sum. The lane makes its partials in the order the tree adds them, 0, 32, 16, 48 … (their index's six bits reversed), and
 *   adds every whole pair as it comes, the lower first: the tree in seven floats a row, the loop unrolled so they stay in
 *   registers. A warp takes 32 columns of a head for 8 rows, so every weight it loads serves 8 rows, the rows' queries the
 *   same address in every lane. A partial's units are at most four (a query of at most 512, ▶ `absorb_fits`), their loop
 *   unrolled with the rest, so every load's address is known ahead and the loads of several partials go out together. */
#define NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS 8u
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_absorb_body(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads,
                                                                             uint64_t nope, uint64_t latent, uint64_t stride, float scale,
                                                                             uint64_t rows, unsigned int* overflowed, const uint32_t R) {
    const uint32_t WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t l = (uint32_t)nn__silicon__lane() % WARP;
    const uint64_t groups = latent / WARP, hg_all = heads * groups, items = hg_all * ((rows + R - 1u) / R);
    for (uint64_t x = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / WARP; x < items;
         x += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t hg = x % hg_all, t0 = (x / hg_all) * R, h = hg / groups, c = (hg % groups) * WARP + l;
        const uint16_t* w = weights + h * stride * latent + c;
        const uint16_t* qr[NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS];
#pragma unroll
        for (uint32_t r = 0u; r < NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS; ++r) {
            const uint64_t t = t0 + r < rows ? t0 + r : rows - 1u;   /* a block's last rows read the last row, unwritten */
            qr[r] = query + t * heads * nope + h * nope;
        }
        float stack[NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS][7];
#pragma unroll
        for (uint32_t n = 0u; n < 64u; ++n) {
            const uint64_t p = __brev(n) >> 26;                       /* the partial the tree wants n-th */
            float part[NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS];
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r) part[r] = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint64_t i = 2u * p + 128u * k;
                if (i >= nope) break;
                const float w0 = nn__silicon__half_to_float(w[i * latent]);
                const bool two = i + 1u < nope;
                const float w1 = two ? nn__silicon__half_to_float(w[(i + 1u) * latent]) : 0.0f;
#pragma unroll
                for (uint32_t r = 0u; r < R; ++r) {
                    part[r] = __fmaf_rn(w0, nn__silicon__half_to_float(qr[r][i]), part[r]);
                    if (two) part[r] = __fmaf_rn(w1, nn__silicon__half_to_float(qr[r][i + 1u]), part[r]);
                }
            }
            uint32_t depth = (uint32_t)__popc(n);                     /* the stack's height before this partial */
#pragma unroll
            for (uint32_t m = n + 1u; (m & 1u) == 0u; m >>= 1) {
                --depth;
#pragma unroll
                for (uint32_t r = 0u; r < R; ++r) part[r] = __fadd_rn(stack[r][depth], part[r]);
            }
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r) stack[r][depth] = part[r];
        }
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r)
            if (t0 + r < rows) out[(t0 + r) * heads * latent + h * latent + c] = nn_base__half__from_float(__fmul_rn(stack[r][0], scale), overflowed);
    }
}
/* Eight rows a warp over a prompt's rows; one for a decoded position, whose warp would otherwise add up its one row eight times. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights,
                                                                                          uint64_t heads, uint64_t nope, uint64_t latent,
                                                                                          uint64_t stride, float scale, uint64_t rows,
                                                                                          unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_absorb_body(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed, NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_absorb_one(uint16_t* out, const uint16_t* query, const uint16_t* weights,
                                                                                              uint64_t heads, uint64_t nope, uint64_t latent,
                                                                                              uint64_t stride, float scale, uint64_t rows,
                                                                                              unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_absorb_body(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed, 1u);
}
/* Columns in whole warps, a query in whole groups of 8 and at most 512, and `out` apart from the queries; anything else is nn's. */
static bool nvidia_cuda12__zzprivate_absorb_fits(const uint16_t* out, const uint16_t* query, uint64_t heads, uint64_t nope, uint64_t latent,
                                                 uint64_t rows) {
    const uint64_t q0 = (uint64_t)(uintptr_t)query, q1 = q0 + rows * heads * nope * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * heads * latent * 2u;
    return heads != 0u && rows != 0u && nope != 0u && nope <= 512u && latent != 0u && latent % NVIDIA_CUDA12__ZZPACKAGE_WARP == 0u
        && nope % 8u == 0u && (o1 <= q0 || q1 <= o0);
}
static void nvidia_cuda12__zzprivate_absorb_launch(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                   uint64_t latent, uint64_t stride, float scale, uint64_t rows, unsigned int* overflowed) {
    const uint64_t R = rows == 1u ? 1u : NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS;
    const uint64_t items = heads * (latent / NVIDIA_CUDA12__ZZPACKAGE_WARP) * ((rows + R - 1u) / R);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &query, &weights, &heads, &nope, &latent, &stride, &scale, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof query, sizeof weights, sizeof heads, sizeof nope, sizeof latent, sizeof stride, sizeof scale,
                             sizeof rows, sizeof overflowed };
    nn__silicon__launch(R == 1u ? (const void*)nvidia_cuda12__zzprivate_absorb_one : (const void*)nvidia_cuda12__zzprivate_absorb,
                        "nvidia_cuda12__zzprivate_absorb", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 10u);
}
static void nn_nvidia_cuda12__vector__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                     uint64_t latent, uint64_t stride, float scale, unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_absorb_fits(out, query, heads, nope, latent, 1u)) {
        nn_base__vector__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, 1u, overflowed);
}
static void nn_nvidia_cuda12__matrix__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                          uint64_t latent, uint64_t stride, float scale, uint64_t rows, unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_absorb_fits(out, query, heads, nope, latent, rows)) {
        nn_base__matrix__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed);
}

/* ⭐ MLA's EXPAND AT A LATENT OF 512, A WARP 4 OF A HEAD'S OUTPUTS OVER 32 ROWS — nn's `expand` and `expand_rows`: an
 *   output's sum over the latent in nn's order (1a, ▶ nn's `nn__attention__zzprivate_expand_one`): units of two halves, unit
 *   u partial u mod 64, each a chain of fused multiply-adds from +0, then the halving tree. Lane `l` of the warp makes
 *   partials l and l + 32 — units l + 64k and l + 32 + 64k, four each — and adds them as the tree's first step does; the
 *   warp's shuffles 16, 8 … 1 apart are the tree's other five, lane 0 the sum. A warp's four weight rows stay in its
 *   registers for its 32 rows, and nothing waits for the block. */
#define NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS 4u
#define NVIDIA_CUDA12__ZZPRIVATE_EXPAND_ROWS 32u
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_expand512(uint16_t* out, const uint16_t* o,
                                                                                             const uint16_t* weights, uint64_t heads, uint64_t width,
                                                                                             uint64_t stride, uint64_t offset, uint64_t rows,
                                                                                             unsigned int* overflowed) {
    const uint32_t J = NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS, R = NVIDIA_CUDA12__ZZPRIVATE_EXPAND_ROWS, WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t LAT = 512u;
    const uint32_t l = (uint32_t)nn__silicon__lane() % WARP;
    const uint64_t per = width / J, outs = heads * per, items = outs * ((rows + R - 1u) / R);
    for (uint64_t x = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / WARP; x < items;
         x += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t hj = x % outs, t0 = (x / outs) * R, h = hj / per, j0 = (hj % per) * J;
        const uint64_t tn = rows - t0 < R ? rows - t0 : R;
        float wv[NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS][2][4][2];      /* partial l + 32q's unit k: columns 2(l + 32q + 64k), +1 */
#pragma unroll
        for (uint32_t jj = 0u; jj < J; ++jj) {
            const uint16_t* row = weights + (h * stride + offset + j0 + jj) * LAT;
#pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q)
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k)
#pragma unroll
                    for (uint32_t e = 0u; e < 2u; ++e) wv[jj][q][k][e] = nn__silicon__half_to_float(row[2u * (l + WARP * q + 64u * k) + e]);
        }
        for (uint64_t r = 0u; r < tn; ++r) {
            const uint16_t* xr = o + (t0 + r) * heads * LAT + h * LAT;
            float ov[2][4][2];
#pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q)
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k)
#pragma unroll
                    for (uint32_t e = 0u; e < 2u; ++e) ov[q][k][e] = nn__silicon__half_to_float(xr[2u * (l + WARP * q + 64u * k) + e]);
#pragma unroll
            for (uint32_t jj = 0u; jj < J; ++jj) {
                float p[2];
#pragma unroll
                for (uint32_t q = 0u; q < 2u; ++q) {
                    float part = 0.0f;
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k)
#pragma unroll
                        for (uint32_t e = 0u; e < 2u; ++e) part = __fmaf_rn(wv[jj][q][k][e], ov[q][k][e], part);
                    p[q] = part;
                }
                float sum = __fadd_rn(p[0], p[1]);
#pragma unroll
                for (uint32_t m = WARP / 2u; m >= 1u; m >>= 1) sum = __fadd_rn(sum, __shfl_down_sync(0xFFFFFFFFu, sum, (int)m));
                if (l == 0u) out[(t0 + r) * heads * width + h * width + j0 + jj] = nn_base__half__from_float(sum, overflowed);
            }
        }
    }
}
static void nvidia_cuda12__zzprivate_expand_launch(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                   uint64_t stride, uint64_t offset, uint64_t rows, unsigned int* overflowed) {
    const uint64_t items = heads * (width / NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS)
                         * ((rows + NVIDIA_CUDA12__ZZPRIVATE_EXPAND_ROWS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_EXPAND_ROWS);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &o, &weights, &heads, &width, &stride, &offset, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o, sizeof weights, sizeof heads, sizeof width, sizeof stride, sizeof offset, sizeof rows,
                             sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_expand512, "nvidia_cuda12__zzprivate_expand512", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 9u);
}
/* A latent of 512 and outputs in whole fours; anything else is nn's. */
static void nn_nvidia_cuda12__vector__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                     uint64_t latent, uint64_t stride, uint64_t offset, unsigned int* overflowed) {
    if (latent != 512u || heads == 0u || width == 0u || width % NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS != 0u) {
        nn_base__vector__attention_expand(out, o, weights, heads, width, latent, stride, offset, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_expand_launch(out, o, weights, heads, width, stride, offset, 1u, overflowed);
}
static void nn_nvidia_cuda12__matrix__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                          uint64_t latent, uint64_t stride, uint64_t offset, uint64_t rows,
                                                          unsigned int* overflowed) {
    if (latent != 512u || heads == 0u || width == 0u || rows == 0u || width % NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS != 0u) {
        nn_base__matrix__attention_expand(out, o, weights, heads, width, latent, stride, offset, rows, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_expand_launch(out, o, weights, heads, width, stride, offset, rows, overflowed);
}

/* ⭐ TWO RESIDUALS INTO ONE, A WARP A HEAD — what the tiered cache does once a tier is in: nn's `nn__vector__attention_merge` gives a
 *   lane a whole head and walks its `d + 2` floats alone, one lane of a block busy for each head. Here, as
 *   amd_rocm6_wave64's, a warp takes a head and each lane every 32nd element of it. The head's two `m` and `l` are read by
 *   the first lane alone and handed to the others by shuffle, and that lane writes the merged pair after its elements, so
 *   `into` may be `a` or `b` as nn allows with no lane reading what another writes — a warp's lanes are not in step here, as
 *   a wave's are on AMD. A head is one warp's alone. Each value is nn's own expression, so the output is nn's generic
 *   kernel's to the bit (`REASONED`; `MEASURED` so on gfx906). */
#define NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS 8u
#define NVIDIA_CUDA12__ZZPRIVATE_MERGE_BOUNDS __launch_bounds__(256)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_MERGE_BOUNDS void nvidia_cuda12__zzprivate_merge(float* into, const float* first, const float* second, uint64_t query_heads,
                                                                              uint64_t head_dimension) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t warp = (uint32_t)nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint64_t w = NN__ATTENTION__RESIDUAL_FLOATS(head_dimension);
    for (uint64_t h = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS + warp; h < query_heads;
         h += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS) {
        float ma = 0.0f, la = 0.0f, mb = 0.0f, lb = 0.0f;
        if (lane == 0u) { ma = first[h * w]; la = first[h * w + 1ull]; mb = second[h * w]; lb = second[h * w + 1ull]; }
        ma = __shfl_sync(0xFFFFFFFFu, ma, 0);
        mb = __shfl_sync(0xFFFFFFFFu, mb, 0);
        la = __shfl_sync(0xFFFFFFFFu, la, 0);
        lb = __shfl_sync(0xFFFFFFFFu, lb, 0);
        /* an empty residual (`l` 0) the other's answer: its factor 0, the other's 1 (▶ ruling 7) */
        const float m = la == 0.0f ? mb : lb == 0.0f ? ma : ma > mb ? ma : mb;
        const float fa = la == 0.0f ? 0.0f : nn__silicon__expf(ma - m), fb = lb == 0.0f ? 0.0f : nn__silicon__expf(mb - m);
        for (uint64_t e = lane; e < head_dimension; e += NVIDIA_CUDA12__ZZPACKAGE_WARP)
            into[h * w + 2ull + e] = first[h * w + 2ull + e] * fa + second[h * w + 2ull + e] * fb;
        if (lane == 0u) {
            into[h * w] = m;
            into[h * w + 1ull] = la * fa + lb * fb;
        }
    }
}
static void nn_nvidia_cuda12__vector__attention_merge(float* into, const float* first, const float* second, uint64_t query_heads, uint64_t head_dimension) {
    if (query_heads == 0u || head_dimension == 0u) {
        nn_base__vector__attention_merge(into, first, second, query_heads, head_dimension);
        return;
    }
    const uint64_t want = (query_heads + NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &into, &first, &second, &query_heads, &head_dimension };
    const size_t sizes[] = { sizeof into, sizeof first, sizeof second, sizeof query_heads, sizeof head_dimension };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_merge, "nvidia_cuda12__zzprivate_merge", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 5u);
}

/* ══ ⭐ A FEW QUERIES' MIX OVER A FEW STATES AS WIDE AS THE MODEL, A WARP A QUERY'S SUMS ═════════════════════════════════
 * nn's `nn__vector__attention_states` — a learned query's mix: Inkling 2's block states, a loop layer's messages — runs a block a
 * query and gives a lane a slice of the width, read a half at a time: at 2,304 one to four blocks on the card, and
 * `MEASURED` 14.3 µs a call, 119 calls a token (nsys on the precision's 5060 Ti, measurements/2026-11-24_nn213_inkling2_
 * rates_precision.md). Here, as amd_rocm_base's port has it, a warp takes a query's sums whole itself — eight halves a
 * read, the reads of every group and every state issued before the first is waited on, the lanes' parts through the
 * warp's shuffles — so it needs no other warp, no shared memory and no wait for its block; and the query's row is cut
 * across warps (`cuts`), each writing its own groups of eight. Every warp of a query sums the same halves in the same
 * order, so every warp holds the same weights to the bit.
 * The arithmetic is nn's: the current state normed as `rmsnorm` norms it, with no weight, and rounded to a half as a
 * stored state is; the scores over √width; the softmax from the largest; the stored states weighed in their order, then
 * the current, each a fused multiply-add, and the sum over the total rounded once into `o`, its overflow in the fault
 * word. The products are `nn__silicon__dot2`'s and summed eight to a lane before the fold, so a score's last bits are
 * this kernel's own. Halves are made by the family's `zzpackage_to_half` (▶ kernels.cuh), never `__float2half_rn`.
 * A kernel for each pair of counts a lane holds — groups of eight (`HELD`: rows up to 1,024 or 3,072 halves) and
 * stored states (`STATES`: 2, 4 or 8) — so a call reads what its shape uses. A group past the row, or a state past the
 * call's, is read from a row that exists and taken as zeros, so the reads are issued without a branch; a zero added to
 * a sum leaves it as it was, so a call's answer does not depend on which kernel takes it (`REASONED`: x + 0 is x, and a
 * score's sign of zero does not reach its exponential). Widths that are not whole groups of eight or are past 3,072,
 * memory not on 16 bytes, or an output that overlaps what is read take nn's door. */
#define NVIDIA_CUDA12__ZZPRIVATE_STATES_HELD 12u     /* groups of eight a lane holds at most: rows up to 3,072 halves */
#define NVIDIA_CUDA12__ZZPRIVATE_STATES_BOUNDS __launch_bounds__(32)

/* Eight halves by eight onto `c`: four of the family's dots. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_states_dot8(uint4 first, uint4 second, float c) {
    c = nn__silicon__dot2(first.x, second.x, c);
    c = nn__silicon__dot2(first.y, second.y, c);
    c = nn__silicon__dot2(first.z, second.z, c);
    return nn__silicon__dot2(first.w, second.w, c);
}
/* ⭐ Eight halves normed: each `x · gain` rounded to a half, as a stored state is, its fault not raised — the product by
 *   `__fmul_rn`, which nvcc never contracts, then the card's own conversion (`cvt.rn.f16.f32`): two roundings, as nn's.
 *   NVIDIA has no instruction that multiplies into the conversion, so nothing can fold them into one; the family's
 *   `zzpackage_to_half` carries nn's conversion for every half it does not take, and 96 of them inlined in the current's
 *   norm made a call with the current 14-16 µs where one without it was 4.9 (nsys, the precision's 5060 Ti). An overflow
 *   is infinity either way; the product of a finite half and a finite gain is no NaN. */
static __device__ __forceinline__ uint4 nvidia_cuda12__zzprivate_states_normed8(uint4 values, float gain) {
    const uint32_t xs[4] = { values.x, values.y, values.z, values.w };
    uint32_t out[4];
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k)
        out[k] = (uint32_t)__half_as_ushort(__float2half_rn(__fmul_rn(nn__silicon__half_to_float((uint16_t)(xs[k] & 0xFFFFu)), gain)))
               | ((uint32_t)__half_as_ushort(__float2half_rn(__fmul_rn(nn__silicon__half_to_float((uint16_t)(xs[k] >> 16)), gain))) << 16);
    return make_uint4(out[0], out[1], out[2], out[3]);
}
/* Eight halves weighed onto eight sums, each a fused multiply-add. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_states_weigh8(uint4 values, float weight, float* sum) {
    const uint32_t xs[4] = { values.x, values.y, values.z, values.w };
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        sum[2u * k]      = __fmaf_rn(weight, nn__silicon__half_to_float((uint16_t)(xs[k] & 0xFFFFu)), sum[2u * k]);
        sum[2u * k + 1u] = __fmaf_rn(weight, nn__silicon__half_to_float((uint16_t)(xs[k] >> 16)), sum[2u * k + 1u]);
    }
}
template <uint32_t HELD, uint32_t STATES>
static __global__ NVIDIA_CUDA12__ZZPRIVATE_STATES_BOUNDS void nvidia_cuda12__zzprivate_attention_states(uint16_t* o, const uint16_t* q,
        const uint16_t* states, const uint16_t* current, uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current,
        uint64_t cuts, float epsilon, unsigned int* overflowed) {
    const uint32_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % W, warps = (uint32_t)nn__silicon__lanes() / W;
    const uint32_t groups = (uint32_t)(width / 8u), held = (groups + W - 1u) / W, per = (held + (uint32_t)cuts - 1u) / (uint32_t)cuts;
    const uint32_t stored = (uint32_t)rows;
    const bool has_current = with_current != 0u;
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);
    const float scale = 1.0f / nn__silicon__sqrtf((float)width);
    for (uint64_t task = (uint64_t)nn__silicon__block() * warps + (uint32_t)nn__silicon__lane() / W; task < queries * cuts;
         task += (uint64_t)nn__silicon__blocks() * warps) {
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
            squares = nvidia_cuda12__zzprivate_states_dot8(ck[k], ck[k], squares);
#pragma unroll
            for (uint32_t t = 0u; t < STATES; ++t) {
                const uint4 sv = ((const uint4*)(const void*)(t < stored ? states + (uint64_t)t * width : qh))[at];
                weight[t] = nvidia_cuda12__zzprivate_states_dot8(qk[k], in && t < stored ? sv : none, weight[t]);
            }
        }
        /* ② the lanes' parts folded: every lane holds the sums */
        squares = nvidia_cuda12__zzpackage_warp_sum(squares);
#pragma unroll
        for (uint32_t t = 0u; t < STATES; ++t) weight[t] = nvidia_cuda12__zzpackage_warp_sum(weight[t]);
        /* ③ the current normed, a half an element, from the groups ① holds, and its score */
        if (has_current) {
            gain = 1.0f / nn__silicon__sqrtf(squares / (float)width + epsilon);
#pragma unroll
            for (uint32_t k = 0u; k < HELD; ++k)
                mine = nvidia_cuda12__zzprivate_states_dot8(qk[k], nvidia_cuda12__zzprivate_states_normed8(ck[k], gain), mine);
            mine = nvidia_cuda12__zzpackage_warp_sum(mine);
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
        /* ⑤ this warp's groups of the query's row: the states weighed in their order, then the current, overflowed the total */
        uint4* orow = (uint4*)(void*)(o + h * width);
#pragma unroll 1
        for (uint32_t k = k0; k < k1; ++k) {
            const uint32_t g = lane + k * W;
            if (g >= groups) continue;
            float sum[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (uint32_t t = 0u; t < STATES; ++t)
                if (t < stored) nvidia_cuda12__zzprivate_states_weigh8(((const uint4*)(const void*)(states + (uint64_t)t * width))[g], weight[t], sum);
            if (has_current) nvidia_cuda12__zzprivate_states_weigh8(nvidia_cuda12__zzprivate_states_normed8(cr[g], gain), mine, sum);
            uint32_t out[4];
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e)
                out[e] = (uint32_t)nvidia_cuda12__zzpackage_to_half(sum[2u * e] / total, overflowed)
                       | ((uint32_t)nvidia_cuda12__zzpackage_to_half(sum[2u * e + 1u] / total, overflowed) << 16);
            orow[g] = make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
}
static inline bool nvidia_cuda12__zzprivate_states_apart(const uint16_t* first, uint64_t length, const uint16_t* second, uint64_t m) {
    return first + length <= second || second + m <= first;
}
static void nn_nvidia_cuda12__vector__attention_states(uint16_t* out, const uint16_t* q, const uint16_t* states, const uint16_t* current,
                                                     uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current,
                                                     float epsilon, unsigned int* overflowed) {
    static const void* const kernels[2][3] = {          /* by groups a lane holds (4, 12), then stored states (2, 4, 8) */
        { (const void*)nvidia_cuda12__zzprivate_attention_states<4u, 2u>,  (const void*)nvidia_cuda12__zzprivate_attention_states<4u, 4u>,
          (const void*)nvidia_cuda12__zzprivate_attention_states<4u, 8u> },
        { (const void*)nvidia_cuda12__zzprivate_attention_states<12u, 2u>, (const void*)nvidia_cuda12__zzprivate_attention_states<12u, 4u>,
          (const void*)nvidia_cuda12__zzprivate_attention_states<12u, 8u> } };
    const uint64_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP, held = (width / 8u + W - 1u) / W, count = rows + (with_current != 0u ? 1u : 0u);
    const uint64_t span = queries * width;
    if (queries == 0u || width == 0u || width % 8u != 0u || held > NVIDIA_CUDA12__ZZPRIVATE_STATES_HELD || count == 0u
     || count > NN__ATTENTION__STATES_MAX || ((uint64_t)(uintptr_t)out) % 16u != 0u || ((uint64_t)(uintptr_t)q) % 16u != 0u
     || (rows != 0u && ((uint64_t)(uintptr_t)states) % 16u != 0u) || (with_current != 0u && ((uint64_t)(uintptr_t)current) % 16u != 0u)
     || !nvidia_cuda12__zzprivate_states_apart(out, span, q, span)
     || (rows != 0u && !nvidia_cuda12__zzprivate_states_apart(out, span, states, rows * width))
     || (with_current != 0u && !nvidia_cuda12__zzprivate_states_apart(out, span, current, width))) {
        nn_base__vector__attention_states(out, q, states, current, queries, width, rows, with_current, epsilon, overflowed);
        return;
    }
    const uint32_t hi = held <= 4u ? 0u : 1u, si = rows <= 2u ? 0u : rows <= 4u ? 1u : 2u;
    const void* kernel = kernels[hi][si];
    /* a warp a block; each query's row cut across as many warps as the card holds at once for this many queries, at
     * most a warp a group of a lane — asked of the card once a kernel */
    static int resident[2][3];
    int d = 0;
    if (resident[hi][si] == 0) {
        int sms = 0, blocks = 0;
        if (cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d) == cudaSuccess
         && cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, (int)W, 0) == cudaSuccess)
            resident[hi][si] = sms * blocks > 0 ? sms * blocks : 1;
        else resident[hi][si] = 1;
    }
    uint64_t cuts = (uint64_t)resident[hi][si] / queries;
    cuts = cuts < 1u ? 1u : cuts > held ? held : cuts;
    cuts = (held + (held + cuts - 1u) / cuts - 1u) / ((held + cuts - 1u) / cuts);     /* no cut left without a group */
    const uint64_t want = queries * cuts;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &q, &states, &current, &queries, &width, &rows, &with_current, &cuts, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof q, sizeof states, sizeof current, sizeof queries, sizeof width, sizeof rows,
                             sizeof with_current, sizeof cuts, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(kernel, "nvidia_cuda12__zzprivate_attention_states", blocks, (uint32_t)W, args, sizes, 11u);
}

/* ⭐⭐ A CHUNK'S ATTENTION OVER ITS WINDOWS, IN TILES — nn's `nn__matrix__attention_window_scores` and `nn__matrix__attention_window_mix` (Inkling 2's
 *   prompt as rows: a sliding layer's chunk, each row over the keys up to itself, one key row further on a row; a full
 *   layer's rows over the cache from its start while its hot window holds it). Row `u`'s keys are the cache's rows from
 *   `u·kr` (`kr` the doors' `k_row` in key rows), `len0 + u·step` of them, so a chunk's rows read the union of their
 *   windows: the scores are a GEMM per kv head over that union, the mix one walk of it.
 * THE SCORES: a block a tile of 64 query vectors (a chunk row's query heads of the kv head) by 64 key rows, a lane 4 by 4 of
 *   them, its four of each side by side in shared memory and read 16 bytes at a time; the queries and keys staged in shared memory 64 of a head's elements at a time, each converted to a float once
 *   — the value nn's `dot2` converts — and each score's dot one chain over the head's elements in order, as nn's `dots`
 *   makes it. The bias's states and the table rows the tile's scores reach are staged beside them (a table row a distance:
 *   a window moving at most one key row a row reaches at most 128 in a tile), its dot one chain over the rank. A tile no
 *   row's window reaches is not run; inside one a key outside its row's window is not written. Each score is nn's:
 *   `dot · scale + bias · bias_scale` written as nn's body writes it.
 * THE MIX is nn's chunks' (▶ THE MIX IN nn's CHUNKS). So the scores are nn's generic body's to the bit on this card. The softmax between them stays nn's. */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_T 64u            /* query vectors and key rows a scores tile */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_E 64u            /* a head's elements staged at a time */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_RANK 16u         /* the bias's rank, at most */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_BOUNDS __launch_bounds__(256)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_WIN_BOUNDS void nvidia_cuda12__zzprivate_window_scores_tile(
        float* scores, uint64_t p_row, const uint16_t* query, const uint16_t* k, uint64_t kr, const uint16_t* bq, const uint16_t* table,
        uint64_t last, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t rank,
        uint64_t rows, uint64_t mtiles, uint64_t ctiles) {
    const uint32_t T = NVIDIA_CUDA12__ZZPRIVATE_WIN_T, E = NVIDIA_CUDA12__ZZPRIVATE_WIN_E, R = NVIDIA_CUDA12__ZZPRIVATE_WIN_RANK;
    __shared__ __align__(16) float qs[NVIDIA_CUDA12__ZZPRIVATE_WIN_E][NVIDIA_CUDA12__ZZPRIVATE_WIN_T + 4u];
    __shared__ __align__(16) float ks[NVIDIA_CUDA12__ZZPRIVATE_WIN_E][NVIDIA_CUDA12__ZZPRIVATE_WIN_T + 4u];
    __shared__ __align__(16) float bs[NVIDIA_CUDA12__ZZPRIVATE_WIN_T][NVIDIA_CUDA12__ZZPRIVATE_WIN_RANK];
    __shared__ __align__(16) float ts[2u * NVIDIA_CUDA12__ZZPRIVATE_WIN_T][NVIDIA_CUDA12__ZZPRIVATE_WIN_RANK];
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes(), tx = lane % 16u, ty = lane / 16u;
    const uint64_t group = query_heads / key_value_heads, M = rows * group, row = key_value_heads * head_dimension, q_row = query_heads * head_dimension;
    const uint64_t bq_row = query_heads * rank, keys = (rows - 1ull) * kr + len0 + (rows - 1ull) * step, d = kr + step;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension), bias_scale = 1.0f / nn__silicon__sqrtf((float)rank);
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * mtiles * ctiles; b += nn__silicon__blocks()) {
        const uint64_t g = b / (mtiles * ctiles), rest = b - g * (mtiles * ctiles), mt = rest / ctiles, ct = rest - mt * ctiles;
        const uint64_t m0 = mt * T, c0 = ct * T, m_end = m0 + T < M ? m0 + T : M;
        const uint64_t u_lo = m0 / group, u_hi = (m_end - 1ull) / group;
        const uint64_t lo = u_lo * kr, hi = u_hi * kr + len0 + u_hi * step;
        if (c0 >= hi || c0 + T <= lo) continue;                              /* the same for the whole block */
        /* the table's rows the tile reaches: from the furthest, at the tile's last row and first key */
        const int64_t t_first = (int64_t)last + 1 - (int64_t)len0 + (int64_t)c0 - (int64_t)(u_hi * d);
        __syncthreads();                                              /* the last tile's reads done */
        for (uint32_t i = lane; i < T * R; i += lanes) {
            const uint32_t mi = i / R, r = i - mi * R;
            const uint64_t m = m0 + mi;
            float val = 0.0f;
            if (m < M && r < rank) {
                const uint64_t u = (uint32_t)m / (uint32_t)group, h = g * group + (m - u * group);
                val = nn__silicon__half_to_float(bq[u * bq_row + h * rank + r]);
            }
            bs[mi][r] = val;
        }
        for (uint32_t i = lane; i < 2u * T * R; i += lanes) {
            const uint32_t ti = i / R, r = i - ti * R;
            const int64_t tr = t_first + (int64_t)ti;
            ts[ti][r] = (tr >= 0 && (uint64_t)tr <= last && r < rank) ? nn__silicon__half_to_float(table[(uint64_t)tr * rank + r]) : 0.0f;
        }
        float dot[4][4];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i)
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) dot[i][j] = 0.0f;
        for (uint64_t e0 = 0ull; e0 < head_dimension; e0 += E) {
            const uint32_t width = head_dimension - e0 < E ? (uint32_t)(head_dimension - e0) : E;
            __syncthreads();                                          /* the last slice's reads done */
            for (uint32_t i = lane; i < T * E / 2u; i += lanes) {             /* two halves a lane: 4-byte reads */
                const uint32_t mi = i / (E / 2u), e = 2u * (i - mi * (E / 2u));
                const uint64_t m = m0 + mi;
                uint32_t two = 0u;
                if (m < M && e < width) {
                    const uint64_t u = (uint32_t)m / (uint32_t)group, h = g * group + (m - u * group);
                    two = *(const uint32_t*)(const void*)(query + u * q_row + h * head_dimension + e0 + e);
                }
                qs[e][mi] = nn__silicon__half_to_float((uint16_t)(two & 0xFFFFu));
                qs[e + 1u][mi] = nn__silicon__half_to_float((uint16_t)(two >> 16));
            }
            for (uint32_t i = lane; i < T * E / 2u; i += lanes) {
                const uint32_t ci = i / (E / 2u), e = 2u * (i - ci * (E / 2u));
                const uint64_t c = c0 + ci;
                const uint32_t two = (c < keys && e < width) ? *(const uint32_t*)(const void*)(k + c * row + g * head_dimension + e0 + e) : 0u;
                ks[e][ci] = nn__silicon__half_to_float((uint16_t)(two & 0xFFFFu));
                ks[e + 1u][ci] = nn__silicon__half_to_float((uint16_t)(two >> 16));
            }
            __syncthreads();                                          /* the slice staged */
            for (uint32_t e = 0u; e < width; ++e) {
                const float4 q4 = *(const float4*)(const void*)&qs[e][ty * 4u], k4 = *(const float4*)(const void*)&ks[e][tx * 4u];
                const float qv[4] = { q4.x, q4.y, q4.z, q4.w }, kv[4] = { k4.x, k4.y, k4.z, k4.w };
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i)
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) dot[i][j] = dot[i][j] + qv[i] * kv[j];
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint64_t m = m0 + ty * 4u + i;
            if (m >= M) continue;
            const uint64_t u = (uint32_t)m / (uint32_t)group, h = g * group + (m - u * group), length = len0 + u * step, base = u * kr;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint64_t c = c0 + tx * 4u + j;
                if (c < base || c >= base + length) continue;
                const uint32_t ti = (uint32_t)((int64_t)last + 1 - (int64_t)len0 + (int64_t)c - (int64_t)(u * d) - t_first);
                float bias = 0.0f;
                for (uint32_t r = 0u; r < rank; r += 4u) {                   /* the rank's staged rows padded with noughts past it */
                    const float4 b4 = *(const float4*)(const void*)&bs[ty * 4u + i][r], t4 = *(const float4*)(const void*)&ts[ti][r];
                    bias = bias + b4.x * t4.x;
                    if (r + 1u < rank) bias = bias + b4.y * t4.y;
                    if (r + 2u < rank) bias = bias + b4.z * t4.z;
                    if (r + 3u < rank) bias = bias + b4.w * t4.w;
                }
                scores[u * p_row + h * length + (c - base)] = __fmaf_rn(dot[i][j], scale, __fmul_rn(bias, bias_scale));
            }
        }
    }
}
/* The scores: heads of an even number of halves, at most 128, the queries and keys on 4 bytes, a bias's rank of at most 16, a window that moves at most one key row a row, the
 *   keys a whole number of key rows apart; anything else is nn's. */
static void nn_nvidia_cuda12__matrix__attention_window_scores(float* scores, uint64_t p_row, const uint16_t* query, const uint16_t* keys, uint64_t k_row,
                                                            const uint16_t* bq, const uint16_t* table, uint64_t last, uint64_t len0,
                                                            uint64_t step, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                            uint64_t rank, uint64_t rows) {
    const uint64_t row = key_value_heads * head_dimension, T = NVIDIA_CUDA12__ZZPRIVATE_WIN_T;
    if (rows == 0u || key_value_heads == 0u || head_dimension == 0u || query_heads % key_value_heads != 0u || head_dimension > 2u * NVIDIA_CUDA12__ZZPRIVATE_WIN_E
     || rank == 0u || rank > NVIDIA_CUDA12__ZZPRIVATE_WIN_RANK || k_row % row != 0u || k_row / row + step > 1u || len0 == 0u
     || rows * query_heads > 0x7FFFFFFFull || head_dimension % 2u != 0u || ((uint64_t)(uintptr_t)query) % 4u != 0u || ((uint64_t)(uintptr_t)keys) % 4u != 0u) {
        nn_base__matrix__attention_window_scores(scores, p_row, query, keys, k_row, bq, table, last, len0, step, query_heads, key_value_heads, head_dimension, rank, rows);
        return;
    }
    uint64_t kr = k_row / row;
    uint64_t mtiles = (rows * (query_heads / key_value_heads) + T - 1u) / T, ctiles = ((rows - 1u) * kr + len0 + (rows - 1u) * step + T - 1u) / T;
    const uint64_t want = key_value_heads * mtiles * ctiles;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &p_row, &query, &keys, &kr, &bq, &table, &last, &len0, &step, &query_heads, &key_value_heads, &head_dimension, &rank, &rows, &mtiles, &ctiles };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof keys, sizeof kr, sizeof bq, sizeof table, sizeof last, sizeof len0,
                             sizeof step, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof rank, sizeof rows, sizeof mtiles,
                             sizeof ctiles };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_window_scores_tile, "nvidia_cuda12__zzprivate_window_scores_tile", blocks,
                        256u, args, sizes, 17u);
}
/* The mix: heads of a whole number of 64 halves, the values a whole number of key rows apart; anything else is nn's. A block
 *   16 query vectors where that still gives the card a few blocks for each of its units, else 8. */
static void nn_nvidia_cuda12__matrix__attention_window_mix(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                         uint64_t v_row, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads,
                                                         uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    {   /* nn's chunks (NN-274, ▶ THE MIX IN nn's CHUNKS) */
        const nvidia_cuda12__chunk_job j = { out, o_row, 0, scores, p_row, 0, values, v_row, 0, 0, 0, 0, len0, step, query_heads, key_value_heads, head_dimension, rows, 0, 0, overflowed };
        if (nvidia_cuda12__zzprivate_chunk_launch(j)) return;
    }
    /* a shape the chunks do not take: nn's body, nn's order */
    nn_base__matrix__attention_window_mix(out, o_row, scores, p_row, values, v_row, len0, step, query_heads, key_value_heads, head_dimension, rows, overflowed);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_ATTENTION_CUH */
