#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_FAST_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_FAST_CUH
/* ══ THE FAST FLOAT GEMM (NN-311, NN-314's fastGEMMfloat) — HALVES BY `v_dot2_f32_f16`, A BOUND — amd_rocm_base ═══════════════
 * nn's fast doors (`nn/gpu/kernels/kernels.cuh`, the fast GEMM): every operand a half — tq8 and tq4 decoded to their levels'
 *   halves where the tile brings them on chip, fp16 as it is — the products summed in fp32 in the tile's order, the row's
 *   scale after the sum as the exact body applies it. Held to nn's fast body within the bench's bound
 *   (`K · 2^-22 · Σ|a · b| · |s|` and a half's ulp), one order a call: the same bits every run.
 * The MI50 has no matrix cores; its float rate is `v_dot2_f32_f16`, two products of halves onto an fp32 sum a lane. The tile
 *   is fastGEMMint8's (▶ int8.cuh): a block 128 matrix rows by 64 pairs, the slices through shared memory, each lane 8 rows by
 *   4 pairs of sums, the slices from a place of the block's own — here 32 columns a slice, the same 64 bytes a row as int8's
 *   64. Each sum runs over the columns in that block's order, a slice's 32 in pairs, so a call's order is fixed by its shape. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share: the 4-bit levels by `v_perm_b32`, the dot, the half an output holds */
#include "int8.cuh"         /* the int8 tile's shape, and the exact doors' arms the fast arm stands beside */

#define AMD_ROCM_BASE__ZZPRIVATE_F16_KT  32u      /* the columns a slice */

typedef struct amd_rocm_base__fast_job {
    uint64_t codes[NN__EXPERT_GROUPS__MAX], luts[NN__EXPERT_GROUPS__MAX], out_rows[NN__EXPERT_GROUPS__MAX];
    uint64_t out_at[NN__EXPERT_GROUPS__MAX], pairs_at[NN__EXPERT_GROUPS__MAX], pairs[NN__EXPERT_GROUPS__MAX], first[NN__EXPERT_GROUPS__MAX + 1];
    uint64_t stride[NN__EXPERT_GROUPS__MAX];
    uint64_t sums_at[NN__EXPERT_GROUPS__MAX + 1];       /* where each matrix's sums start in a part's `sums`, `pairs · out_rows` each */
    uint64_t count, cols, splits;                       /* `splits` the parts a tile's slices are cut into (▶ `fast_launch`) */
    float* sums;                                        /* the parts' sums, a part after another, where `splits` is over 1 */
    uint16_t* out; float* acc; const uint16_t* x; const uint32_t* rows; const uint16_t* w; unsigned int* over;
} amd_rocm_base__fast_job;

/* ⭐ ON THE MATRIX CORES — gfx90a, gfx942 and gfx950: a slice's products of halves by `v_mfma_f32_16x16x16f16` (kernels.cuh's
 *   `matrix`), 16 rows by 16 pairs an instruction, in place of each lane's 8 rows by 4 pairs of `v_dot2`, as int8.cuh's tile
 *   does: a wave 32 of the tile's rows by its 64 pairs, a lane A's row and B's pair `l % 16` at the slice's halves
 *   `4 (l / 16) ..` of each 16, D's rows `4 (l / 16) ..` at pair `l % 16`. The products are summed in fp32 in the matrix core's
 *   order, one order a call — within the contract's fast float bound (§3), not the dot tile's bits. The staging and the steps
 *   after the sums are the dot tile's. 0 elsewhere: every other target keeps the dot tile. */
#if defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
#define AMD_ROCM_BASE__ZZPRIVATE_F16_MFMA 1
#else
#define AMD_ROCM_BASE__ZZPRIVATE_F16_MFMA 0
#endif

/* `D` 8 and 4 the coded forms (each row's scale after its sum), 16 a matrix of halves (no scale). */
template <uint32_t D>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_fast_tile(const amd_rocm_base__fast_job* jp) {
    const amd_rocm_base__fast_job& j = *jp;
    const uint32_t TR = AMD_ROCM_BASE__ZZPRIVATE_I8_TR, TP = AMD_ROCM_BASE__ZZPRIVATE_I8_TP, KT = AMD_ROCM_BASE__ZZPRIVATE_F16_KT;
    const uint32_t RT = TR / 16u, PT = TP / 16u, KW = KT / 2u, SW = KW + 4u;
    __shared__ uint32_t ws[AMD_ROCM_BASE__ZZPRIVATE_I8_TR * (AMD_ROCM_BASE__ZZPRIVATE_F16_KT / 2u + 4u)];
    __shared__ uint32_t xs[AMD_ROCM_BASE__ZZPRIVATE_I8_TP * (AMD_ROCM_BASE__ZZPRIVATE_F16_KT / 2u + 4u)];
    __shared__ uint16_t lev8[256];
    const uint32_t t = (uint32_t)nn__silicon__lane(), tx = t % 16u, ty = t / 16u;
    uint32_t low[4] = { 0u, 0u, 0u, 0u }, high[4] = { 0u, 0u, 0u, 0u };
    if (D == 4u) {
        const uint16_t* table = nn_base__turboquant__levels(4u);
#pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w)
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                low[w]  |= ((uint32_t)table[4u * w + b] & 0xFFu) << (8u * b);
                high[w] |= ((uint32_t)table[4u * w + b] >> 8) << (8u * b);
            }
    }
    if (D == 8u) { lev8[t] = nn_base__turboquant__levels(8u)[t]; }
    const uint64_t cols = j.cols, slices = cols / KT;
    for (uint64_t bp = nn__silicon__block(); bp < j.first[j.count] * j.splits; bp += nn__silicon__blocks()) {
        const uint64_t b = bp / j.splits, part = bp % j.splits;      /* the tile, and the part of its slices */
        uint64_t i = 0u;
        while (b >= j.first[i + 1u]) ++i;
        const uint64_t tiles_p = (j.pairs[i] + TP - 1u) / TP, local = b - j.first[i];
        const uint64_t r0 = (local / tiles_p) * TR, p0 = (local % tiles_p) * TP;
        const uint64_t out_rows = j.out_rows[i], pairs = j.pairs[i], pair_base = j.pairs_at[i];
        const uint8_t* codes = (const uint8_t*)(uintptr_t)j.codes[i];
        const uint64_t row_bytes = cols * D / 8u;
#if AMD_ROCM_BASE__ZZPRIVATE_F16_MFMA
        /* a wave's 32 rows (two blocks of 16) by the tile's 64 pairs (four blocks of 16) */
        const uint32_t mw = t / 64u, ml = t % 64u, mi = ml % 16u, mk = ml / 16u;
        amd_rocm_base__matrix_float4 mf[2][4];
#pragma unroll
        for (uint32_t a = 0u; a < 2u; ++a)
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) mf[a][c] = amd_rocm_base__matrix_float4{ 0.0f, 0.0f, 0.0f, 0.0f };
#else
        float sum[AMD_ROCM_BASE__ZZPRIVATE_I8_TR / 16u][AMD_ROCM_BASE__ZZPRIVATE_I8_TP / 16u];
#pragma unroll
        for (uint32_t a = 0u; a < RT; ++a)
#pragma unroll
            for (uint32_t c = 0u; c < PT; ++c) sum[a][c] = 0.0f;
#endif
        /* the staging's loads a lane: `x` 64 pairs × 32 halves, a 16-byte load each (eight halves); the matrix 128 rows × 32
         *   columns: 16 bytes of tq8 codes (sixteen), 8 of tq4 (sixteen), or 16 bytes of halves twice (sixteen) */
        const uint32_t xp = t / 4u, xc = t % 4u;
        const bool xok = p0 + xp < pairs;
        const uint16_t* xrow = j.x + (uint64_t)j.rows[2u * (pair_base + p0 + (xok ? xp : 0u))] * cols;
        const uint32_t wr_row = t / 2u, wr_c = t % 2u;              /* sixteen columns a lane */
        const bool wok = r0 + wr_row < out_rows;
        const uint8_t* wrow = codes + (r0 + (wok ? wr_row : 0u)) * row_bytes;
        uint4 xr, wa, wb;
        auto fetch = [&](uint64_t k0) {
            xr = xok ? *(const uint4*)(const void*)(xrow + k0 + 8u * xc) : make_uint4(0u, 0u, 0u, 0u);
            if (D == 16u) {
                const uint4* at = (const uint4*)(const void*)(wrow + 2u * (k0 + 16u * wr_c));
                wa = wok ? at[0] : make_uint4(0u, 0u, 0u, 0u);
                wb = wok ? at[1] : make_uint4(0u, 0u, 0u, 0u);
            } else if (D == 8u) {
                wa = wok ? *(const uint4*)(const void*)(wrow + k0 + 16u * wr_c) : make_uint4(0u, 0u, 0u, 0u);
            } else {
                const uint2 v = wok ? *(const uint2*)(const void*)(wrow + k0 / 2u + 8u * wr_c) : make_uint2(0u, 0u);
                wa = make_uint4(v.x, v.y, 0u, 0u);
            }
        };
        auto store = [&]() {
            uint32_t* xd = xs + xp * SW + 4u * xc;
            xd[0] = xr.x; xd[1] = xr.y; xd[2] = xr.z; xd[3] = xr.w;
            uint32_t* wd = ws + wr_row * SW + 8u * wr_c;
            if (D == 16u) {
                wd[0] = wa.x; wd[1] = wa.y; wd[2] = wa.z; wd[3] = wa.w; wd[4] = wb.x; wd[5] = wb.y; wd[6] = wb.z; wd[7] = wb.w;
            } else if (D == 8u) {
                const uint32_t c4[4] = { wa.x, wa.y, wa.z, wa.w };
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    wd[2u * e] = (uint32_t)lev8[c4[e] & 0xFFu] | ((uint32_t)lev8[(c4[e] >> 8) & 0xFFu] << 16);
                    wd[2u * e + 1u] = (uint32_t)lev8[(c4[e] >> 16) & 0xFFu] | ((uint32_t)lev8[c4[e] >> 24] << 16);
                }
            } else {
                const uint32_t c2[2] = { wa.x, wa.y };
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t four = (c2[e / 2u] >> (16u * (e % 2u))) & 0xFFFFu;
                    const uint32_t lo = amd_rocm_base__zzpackage_levels4(low, four), hi = amd_rocm_base__zzpackage_levels4(high, four);
                    wd[2u * e] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
                    wd[2u * e + 1u] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
                }
            }
        };
        const uint64_t low = part * slices / j.splits, high = (part + 1u) * slices / j.splits, mine = high - low;
        const uint64_t start = low + (b * 7u) % mine;
        fetch(start * KT);
        for (uint64_t s = 0u; s < mine; ++s) {
            __syncthreads();                                 /* a staging wait: the slice before read by every lane */
            store();
            __syncthreads();                                 /* a staging wait: this slice written by every lane */
            if (s + 1u < mine) { uint64_t next = start + s + 1u; if (next >= high) next -= mine; fetch(next * KT); }
#if AMD_ROCM_BASE__ZZPRIVATE_F16_MFMA
#pragma unroll
            for (uint32_t k = 0u; k < KW; k += 8u) {         /* 16 halves an instruction, a lane's four from word `2 (l / 16)` */
                const uint32_t kl = k + 2u * mk;
#pragma unroll
                for (uint32_t a = 0u; a < 2u; ++a) {
                    const uint32_t* wa = ws + (32u * mw + 16u * a + mi) * SW + kl;
                    const amd_rocm_base__matrix_half4 av = amd_rocm_base__zzpackage_matrix_halves(wa[0], wa[1]);
#pragma unroll
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        const uint32_t* xa = xs + (16u * c + mi) * SW + kl;
                        mf[a][c] = amd_rocm_base__zzpackage_matrix(av, amd_rocm_base__zzpackage_matrix_halves(xa[0], xa[1]), mf[a][c]);
                    }
                }
            }
#else
#pragma unroll
            for (uint32_t k = 0u; k < KW; k += 4u) {
                uint4 a[AMD_ROCM_BASE__ZZPRIVATE_I8_TR / 16u], x[AMD_ROCM_BASE__ZZPRIVATE_I8_TP / 16u];
#pragma unroll
                for (uint32_t r = 0u; r < RT; ++r) a[r] = *(const uint4*)(const void*)(ws + (tx + 16u * r) * SW + k);
#pragma unroll
                for (uint32_t c = 0u; c < PT; ++c) x[c] = *(const uint4*)(const void*)(xs + (ty + 16u * c) * SW + k);
#pragma unroll
                for (uint32_t r = 0u; r < RT; ++r)
#pragma unroll
                    for (uint32_t c = 0u; c < PT; ++c) {
                        sum[r][c] = amd_rocm_base__zzpackage_dot2(a[r].x, x[c].x, sum[r][c]);
                        sum[r][c] = amd_rocm_base__zzpackage_dot2(a[r].y, x[c].y, sum[r][c]);
                        sum[r][c] = amd_rocm_base__zzpackage_dot2(a[r].z, x[c].z, sum[r][c]);
                        sum[r][c] = amd_rocm_base__zzpackage_dot2(a[r].w, x[c].w, sum[r][c]);
                    }
            }
#endif
        }
#if AMD_ROCM_BASE__ZZPRIVATE_F16_MFMA
        if (j.splits > 1u) {   /* a part's sums into its own place (▶ `fast_finish`) */
            float* mine_sums = j.sums + part * j.sums_at[j.count] + j.sums_at[i];
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint64_t p = p0 + 16u * c + mi;
                if (p >= pairs) continue;
#pragma unroll
                for (uint32_t a = 0u; a < 2u; ++a)
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        const uint64_t row = r0 + 32u * mw + 16u * a + 4u * mk + e;
                        if (row < out_rows) mine_sums[p * out_rows + row] = mf[a][c][e];
                    }
            }
        } else {   /* the steps below, on the lane's sums: rows `32 · wave + 16 a + 4 (l / 16) + e`, pairs `16 c + l % 16` */
            const uint8_t* lut = (const uint8_t*)(uintptr_t)j.luts[i];
            float scale[2][4];
#pragma unroll
            for (uint32_t a = 0u; a < 2u; ++a)
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint64_t row = r0 + 32u * mw + 16u * a + 4u * mk + e;
                    scale[a][e] = D == 16u ? 1.0f
                                : row < out_rows ? nn__silicon__half_to_float((uint16_t)((uint32_t)lut[row * 2u] | ((uint32_t)lut[row * 2u + 1u] << 8))) : 0.0f;
                }
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint64_t p = p0 + 16u * c + mi;
                if (p >= pairs) continue;
                const uint64_t pair = pair_base + p;
                const uint64_t at = j.out_at[i] + (uint64_t)j.rows[2u * pair + 1u] * j.stride[i];
                const float weight = j.acc ? nn__silicon__half_to_float(j.w[j.rows[2u * pair]]) : 0.0f;
#pragma unroll
                for (uint32_t a = 0u; a < 2u; ++a)
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        const uint64_t row = r0 + 32u * mw + 16u * a + 4u * mk + e;
                        if (row >= out_rows) continue;
                        const float answer = D == 16u ? mf[a][c][e] : nn_base__float__multiply(mf[a][c][e], scale[a][e]);
                        if (j.acc) j.acc[at + row] = nn_base__float__add(j.acc[at + row], nn_base__float__multiply(answer, weight));
                        else j.out[at + row] = amd_rocm_base__zzpackage_to_half(answer, j.over);
                    }
            }
        }
#else
        if (j.splits > 1u) {   /* a part's sums into its own place (▶ `fast_finish`) */
            float* mine_sums = j.sums + part * j.sums_at[j.count] + j.sums_at[i];
            for (uint32_t c = 0u; c < PT; ++c) {
                const uint64_t p = p0 + ty + 16u * c;
                if (p >= pairs) continue;
                for (uint32_t r = 0u; r < RT; ++r) {
                    const uint64_t row = r0 + tx + 16u * r;
                    if (row < out_rows) mine_sums[p * out_rows + row] = sum[r][c];
                }
            }
            continue;
        }
        float scale[AMD_ROCM_BASE__ZZPRIVATE_I8_TR / 16u];
#pragma unroll
        for (uint32_t r = 0u; r < RT; ++r) {
            const uint64_t row = r0 + tx + 16u * r;
            const uint8_t* lut = (const uint8_t*)(uintptr_t)j.luts[i];
            scale[r] = D == 16u ? 1.0f
                     : row < out_rows ? nn__silicon__half_to_float((uint16_t)((uint32_t)lut[row * 2u] | ((uint32_t)lut[row * 2u + 1u] << 8))) : 0.0f;
        }
#pragma unroll
        for (uint32_t c = 0u; c < PT; ++c) {
            const uint64_t p = p0 + ty + 16u * c;
            if (p >= pairs) continue;
            const uint64_t pair = pair_base + p;
            const uint64_t at = j.out_at[i] + (uint64_t)j.rows[2u * pair + 1u] * j.stride[i];
            const float weight = j.acc ? nn__silicon__half_to_float(j.w[j.rows[2u * pair]]) : 0.0f;
#pragma unroll
            for (uint32_t r = 0u; r < RT; ++r) {
                const uint64_t row = r0 + tx + 16u * r;
                if (row >= out_rows) continue;
                const float answer = D == 16u ? sum[r][c] : nn_base__float__multiply(sum[r][c], scale[r]);
                if (j.acc) j.acc[at + row] = nn_base__float__add(j.acc[at + row], nn_base__float__multiply(answer, weight));
                else j.out[at + row] = amd_rocm_base__zzpackage_to_half(answer, j.over);
            }
        }
#endif
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_fast_tile8(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_tile<8u>(&j);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_fast_tile4(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_tile<4u>(&j);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_fast_tile16(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_tile<16u>(&j);
}

/* ══ ⭐⭐ THE WIDE TILE ON THE MATRIX CORES (NN-321) — int8.cuh's wide tile, on halves ══════════════════════════════════════
 * A block 128 matrix rows by 128 pairs, its four waves two by two, each 64 rows by 64 pairs, by the 32 × 32 MFMA on halves
 *   (gfx950 `v_mfma_f32_32x32x16_f16`, gfx942 and gfx90a `…_32x32x8f16`): four accumulators of sixteen floats a lane. A slice is
 *   64 columns — 128 bytes of halves a row, int8's wide slice — through shared memory, the next slice's loads issued before this
 *   slice's products. The instruction's A is the pairs and its B the matrix rows, so a register's 32 lanes write one pair's 32 rows
 *   side by side; each pair's place and weight are read once a tile. The fp32 sums run in the matrix core's order, one order a
 *   call: held to §3's fast float bound, the bench's FAST mode. */
#define AMD_ROCM_BASE__ZZPRIVATE_F16W_KT 64u      /* the wide tile's columns a slice where a CU's shared memory holds two such blocks */
#define AMD_ROCM_BASE__ZZPRIVATE_F16W_KS 32u      /* …and where it holds 64 KB (gfx90a, gfx942: int8.cuh's `wide8_64`) */
template <uint32_t D, uint32_t KT>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_fast_wide(const amd_rocm_base__fast_job* jp) {
#if AMD_ROCM_BASE__ZZPRIVATE_F16_MFMA
    const amd_rocm_base__fast_job& j = *jp;
    const uint32_t TR = 128u, TP = 128u, KW = KT / 2u, SW = KW + 4u;
    __shared__ uint32_t ws[128u * (KT / 2u + 4u)];
    __shared__ uint32_t xs[128u * (KT / 2u + 4u)];
    __shared__ uint16_t lev8[256];
    __shared__ uint64_t pair_at[128];
    __shared__ float pair_weight[128];
    typedef float amd_rocm_base__fast_wide_sums __attribute__((ext_vector_type(16)));
#if defined(__gfx950__)
    const uint32_t LW = 4u;                          /* the words of a row a lane gives one instruction: eight halves */
    typedef _Float16 amd_rocm_base__fast_wide_halves __attribute__((ext_vector_type(8)));
#else
    const uint32_t LW = 2u;                          /* four halves */
    typedef _Float16 amd_rocm_base__fast_wide_halves __attribute__((ext_vector_type(4)));
#endif
    const uint32_t t = (uint32_t)nn__silicon__lane(), w = t / 64u, l = t % 64u, li = l % 32u, lk = l / 32u;
    const uint32_t wr = w / 2u, wc = w % 2u;           /* the wave's rows `64 · wr ..`, its pairs `64 · wc ..` */
    uint32_t low[4] = { 0u, 0u, 0u, 0u }, high[4] = { 0u, 0u, 0u, 0u };
    if (D == 4u) {
        const uint16_t* table = nn_base__turboquant__levels(4u);
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q)
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                low[q]  |= ((uint32_t)table[4u * q + b] & 0xFFu) << (8u * b);
                high[q] |= ((uint32_t)table[4u * q + b] >> 8) << (8u * b);
            }
    }
    if (D == 8u) lev8[t] = nn_base__turboquant__levels(8u)[t];
    const uint64_t cols = j.cols, slices = cols / KT;
    /* the staging's loads, 16 bytes each: `x` 128 pairs × KT halves (XC a pair's, XU a lane's); the matrix 128 rows × KT columns,
     *   KT bytes of tq8 codes, KT / 2 of tq4 or 2 KT of halves (WC a row's, WU a lane's at most: at 4 bits on slices of 32, a row's
     *   16 bytes are one load, and half the lanes load) */
    const uint32_t XC = KT / 8u, XU = TP * XC / 256u, WC = D == 16u ? KT / 8u : D == 8u ? KT / 16u : KT / 32u, WU = (TR * WC + 255u) / 256u;
    for (uint64_t bp = nn__silicon__block(); bp < j.first[j.count] * j.splits; bp += nn__silicon__blocks()) {
        const uint64_t b = bp / j.splits, part = bp % j.splits;      /* the tile, and the part of its slices */
        uint64_t i = 0u;
        while (b >= j.first[i + 1u]) ++i;
        const uint64_t tiles_p = (j.pairs[i] + TP - 1u) / TP, local = b - j.first[i];
        const uint64_t r0 = (local / tiles_p) * TR, p0 = (local % tiles_p) * TP;
        const uint64_t out_rows = j.out_rows[i], pairs = j.pairs[i], pair_base = j.pairs_at[i];
        const uint8_t* codes = (const uint8_t*)(uintptr_t)j.codes[i];
        const uint64_t row_bytes = cols * D / 8u;
        amd_rocm_base__fast_wide_sums mf[2][2];
#pragma unroll
        for (uint32_t a = 0u; a < 2u; ++a)
#pragma unroll
            for (uint32_t c = 0u; c < 2u; ++c)
#pragma unroll
                for (uint32_t e = 0u; e < 16u; ++e) mf[a][c][e] = 0.0f;
        const uint16_t* xrow[XU];
        bool xok[XU];
#pragma unroll
        for (uint32_t h = 0u; h < XU; ++h) {
            const uint32_t p = (t + 256u * h) / XC;
            xok[h] = p0 + p < pairs;
            xrow[h] = j.x + (uint64_t)j.rows[2u * (pair_base + p0 + (xok[h] ? p : 0u))] * cols;
        }
        uint4 xr[XU], wv[WU];
        auto fetch = [&](uint64_t k0) {
#pragma unroll
            for (uint32_t h = 0u; h < XU; ++h) {
                const uint32_t c = (t + 256u * h) % XC;
                xr[h] = xok[h] ? *(const uint4*)(const void*)(xrow[h] + k0 + 8u * c) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (uint32_t h = 0u; h < WU; ++h) {
                const uint32_t e = t + 256u * h, r = e / WC, c = e % WC;
                wv[h] = e < TR * WC && r0 + r < out_rows ? *(const uint4*)(const void*)(codes + (r0 + r) * row_bytes + k0 * D / 8u + 16u * c) : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store = [&]() {
#pragma unroll
            for (uint32_t h = 0u; h < XU; ++h) {
                const uint32_t e = t + 256u * h, p = e / XC, c = e % XC;
                *(uint4*)(void*)(xs + p * SW + 4u * c) = xr[h];
            }
#pragma unroll
            for (uint32_t h = 0u; h < WU; ++h) {
                const uint32_t e = t + 256u * h, r = e / WC, c = e % WC;
                if (e >= TR * WC) continue;
                if (D == 16u) *(uint4*)(void*)(ws + r * SW + 4u * c) = wv[h];
                else if (D == 8u) {                          /* sixteen codes, sixteen halves */
                    const uint32_t c4[4] = { wv[h].x, wv[h].y, wv[h].z, wv[h].w };
                    uint32_t* wd = ws + r * SW + 8u * c;
#pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        wd[2u * q] = (uint32_t)lev8[c4[q] & 0xFFu] | ((uint32_t)lev8[(c4[q] >> 8) & 0xFFu] << 16);
                        wd[2u * q + 1u] = (uint32_t)lev8[(c4[q] >> 16) & 0xFFu] | ((uint32_t)lev8[c4[q] >> 24] << 16);
                    }
                } else {                                     /* thirty-two codes, thirty-two halves */
                    const uint32_t c4[4] = { wv[h].x, wv[h].y, wv[h].z, wv[h].w };
                    uint32_t* wd = ws + r * SW + 16u * c;
#pragma unroll
                    for (uint32_t q = 0u; q < 8u; ++q) {
                        const uint32_t four = (c4[q / 2u] >> (16u * (q % 2u))) & 0xFFFFu;
                        const uint32_t lo = amd_rocm_base__zzpackage_levels4(low, four), hi = amd_rocm_base__zzpackage_levels4(high, four);
                        wd[2u * q] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
                        wd[2u * q + 1u] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
                    }
                }
            }
        };
        const uint64_t low = part * slices / j.splits, high = (part + 1u) * slices / j.splits, mine = high - low;
        const uint64_t start = low + (b * 7u) % mine;
        fetch(start * KT);
        for (uint64_t s = 0u; s < mine; ++s) {
            __syncthreads();                                 /* a staging wait: the slice before read by every lane */
            store();
            __syncthreads();                                 /* a staging wait: this slice written by every lane */
            if (s + 1u < mine) { uint64_t next = start + s + 1u; if (next >= high) next -= mine; fetch(next * KT); }
#pragma unroll
            for (uint32_t k = 0u; k < KW; k += 2u * LW) {
                const uint32_t kl = k + lk * LW;
#pragma unroll
                for (uint32_t c = 0u; c < 2u; ++c) {
                    const uint32_t* xa = xs + (64u * wc + 32u * c + li) * SW + kl;
#if defined(__gfx950__)
                    const amd_rocm_base__fast_wide_halves A = __builtin_bit_cast(amd_rocm_base__fast_wide_halves, *(const uint4*)(const void*)xa);
#else
                    const amd_rocm_base__fast_wide_halves A = __builtin_bit_cast(amd_rocm_base__fast_wide_halves, *(const uint2*)(const void*)xa);
#endif
#pragma unroll
                    for (uint32_t a = 0u; a < 2u; ++a) {
                        const uint32_t* wa = ws + (64u * wr + 32u * a + li) * SW + kl;
#if defined(__gfx950__)
                        const amd_rocm_base__fast_wide_halves B = __builtin_bit_cast(amd_rocm_base__fast_wide_halves, *(const uint4*)(const void*)wa);
                        mf[a][c] = __builtin_amdgcn_mfma_f32_32x32x16_f16(A, B, mf[a][c], 0, 0, 0);
#else
                        const amd_rocm_base__fast_wide_halves B = __builtin_bit_cast(amd_rocm_base__fast_wide_halves, *(const uint2*)(const void*)wa);
                        mf[a][c] = __builtin_amdgcn_mfma_f32_32x32x8f16(A, B, mf[a][c], 0, 0, 0);
#endif
                    }
                }
            }
        }
        if (j.splits > 1u) {   /* a part's sums into its own place (▶ `fast_finish`) */
            float* mine_sums = j.sums + part * j.sums_at[j.count] + j.sums_at[i];
#pragma unroll
            for (uint32_t a = 0u; a < 2u; ++a) {
                const uint64_t row = r0 + 64u * wr + 32u * a + li;
                if (row >= out_rows) continue;
#pragma unroll
                for (uint32_t c = 0u; c < 2u; ++c)
#pragma unroll
                    for (uint32_t e = 0u; e < 16u; ++e) {
                        const uint32_t q = 64u * wc + 32u * c + 8u * (e / 4u) + 4u * lk + e % 4u;
                        if (p0 + q < pairs) mine_sums[(p0 + q) * out_rows + row] = mf[a][c][e];
                    }
            }
            continue;
        }
        if (t < TP) {
            const uint64_t p = p0 + t, pair = pair_base + (p < pairs ? p : 0u);
            pair_at[t] = j.out_at[i] + (uint64_t)j.rows[2u * pair + 1u] * j.stride[i];
            pair_weight[t] = j.acc ? nn__silicon__half_to_float(j.w[j.rows[2u * pair]]) : 0.0f;
        }
        __syncthreads();                                     /* a staging wait: the tile's pairs written by their lanes */
        const uint8_t* lut = (const uint8_t*)(uintptr_t)j.luts[i];
#pragma unroll
        for (uint32_t a = 0u; a < 2u; ++a) {
            const uint64_t row = r0 + 64u * wr + 32u * a + li;
            if (row >= out_rows) continue;
            const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)lut[row * 2u] | ((uint32_t)lut[row * 2u + 1u] << 8)));
#pragma unroll
            for (uint32_t c = 0u; c < 2u; ++c)
#pragma unroll
                for (uint32_t e = 0u; e < 16u; ++e) {
                    const uint32_t q = 64u * wc + 32u * c + 8u * (e / 4u) + 4u * lk + e % 4u;
                    if (p0 + q >= pairs) continue;
                    const uint64_t at = pair_at[q];
                    const float answer = D == 16u ? mf[a][c][e] : nn_base__float__multiply(mf[a][c][e], scale);
                    if (j.acc) j.acc[at + row] = nn_base__float__add(j.acc[at + row], nn_base__float__multiply(answer, pair_weight[q]));
                    else j.out[at + row] = amd_rocm_base__zzpackage_to_half(answer, j.over);
                }
        }
    }
#else
    (void)jp;
#endif
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_fast_wide8(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_wide<8u, AMD_ROCM_BASE__ZZPRIVATE_F16W_KT>(&j);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_fast_wide4(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_wide<4u, AMD_ROCM_BASE__ZZPRIVATE_F16W_KT>(&j);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_fast_wide16(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_wide<16u, AMD_ROCM_BASE__ZZPRIVATE_F16W_KT>(&j);
}
/* ⭐ TWO BLOCKS A CU WHERE THE CU HAS 64 KB OF SHARED MEMORY (gfx90a, gfx942) — int8.cuh's `wide8_64`, on halves: slices of 32
 *   columns, ~21 KB of shared memory, the registers held to 256 a lane. */
static __global__ AMD_ROCM_BASE__ZZPACKAGE_TWO_WAVES void amd_rocm_base__zzprivate_fast_wide8_32(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_wide<8u, AMD_ROCM_BASE__ZZPRIVATE_F16W_KS>(&j);
}
static __global__ AMD_ROCM_BASE__ZZPACKAGE_TWO_WAVES void amd_rocm_base__zzprivate_fast_wide4_32(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_wide<4u, AMD_ROCM_BASE__ZZPRIVATE_F16W_KS>(&j);
}
static __global__ AMD_ROCM_BASE__ZZPACKAGE_TWO_WAVES void amd_rocm_base__zzprivate_fast_wide16_32(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_wide<16u, AMD_ROCM_BASE__ZZPRIVATE_F16W_KS>(&j);
}
/* ⭐ A TILE'S SLICES IN PARTS, WHERE THE TILES ARE FEWER THAN THE CARD HOLDS (NN-321) — int8.cuh's parts, on floats: each part
 *   writes its fp32 sums into a place of its own, and this kernel adds the parts in their order, the first part's onward — one
 *   order a call, as the tile's own is — then takes each answer through the tile's float steps. A lane an answer. */
template <uint32_t D>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_fast_finish(const amd_rocm_base__fast_job* jp) {
    const amd_rocm_base__fast_job& j = *jp;
    const uint64_t total = j.sums_at[j.count];
    for (uint64_t e = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); e < total;
         e += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        uint64_t i = 0u;
        while (e >= j.sums_at[i + 1u]) ++i;
        const uint64_t local = e - j.sums_at[i], p = local / j.out_rows[i], row = local - p * j.out_rows[i], pair = j.pairs_at[i] + p;
        float sum = j.sums[e];
        for (uint64_t part = 1u; part < j.splits; ++part) sum = nn_base__float__add(sum, j.sums[part * total + e]);
        const uint8_t* lut = (const uint8_t*)(uintptr_t)j.luts[i];
        const float answer = D == 16u ? sum
            : nn_base__float__multiply(sum, nn__silicon__half_to_float((uint16_t)((uint32_t)lut[row * 2u] | ((uint32_t)lut[row * 2u + 1u] << 8))));
        const uint64_t at = j.out_at[i] + (uint64_t)j.rows[2u * pair + 1u] * j.stride[i] + row;
        if (j.acc) j.acc[at] = nn_base__float__add(j.acc[at], nn_base__float__multiply(answer, nn__silicon__half_to_float(j.w[j.rows[2u * pair]])));
        else j.out[at] = amd_rocm_base__zzpackage_to_half(answer, j.over);
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_fast_finish8(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_finish<8u>(&j);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_fast_finish4(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_finish<4u>(&j);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_fast_finish16(amd_rocm_base__fast_job j) {
    amd_rocm_base__zzprivate_fast_finish<16u>(&j);
}
/* The parts' sums: a buffer a thread, grown as calls ask, as int8.cuh's is. */
static inline float* amd_rocm_base__zzprivate_fast_sums_room(uint64_t bytes) {
    static thread_local uint8_t* room = 0;
    static thread_local uint64_t held = 0u;
    static thread_local int on = -1;
    int device = -1;
    (void)hipGetDevice(&device);
    if (room != 0 && (held < bytes || on != device)) {
        if (on == device) (void)hipFree(room);
        room = 0; held = 0u;
    }
    if (room == 0) {
        const uint64_t want = bytes < (1ull << 20) ? (1ull << 20) : bytes + bytes / 4u;
        void* made = 0;
        if (hipMalloc(&made, want) != hipSuccess) return 0;
        room = (uint8_t*)made; held = want; on = device;
    }
    return (float*)(void*)room;
}
/* One job launched at one width: the wide tile (128 rows by 128 pairs) on a card with the 32 × 32 MFMA (kernels.cuh's
 *   `matrix_card`), where the columns are whole slices, every matrix meets more than 64 pairs and its codes lie on 16 bytes; else
 *   the narrow tile. Where the CU has 64 KB of shared memory, the wide tile's slice is 32 columns (two blocks a CU) or 64 (one), as
 *   kernels.cuh's `rounds_halved` picks them from the tiles; and on such a card, where the tiles are half the CUs or fewer, each
 *   tile's slices are cut into parts — int8.cuh's `int8_launch` — the parts added by `fast_finish`. */
static inline void amd_rocm_base__zzprivate_fast_launch(amd_rocm_base__fast_job* j, uint32_t d) {
    bool small = false;
    const bool matrix_card = amd_rocm_base__zzpackage_matrix_card(&small);
    bool wide = j->cols % (small ? AMD_ROCM_BASE__ZZPRIVATE_F16W_KS : AMD_ROCM_BASE__ZZPRIVATE_F16W_KT) == 0u && matrix_card;
    for (uint64_t i = 0u; wide && i < j->count; ++i) wide = j->pairs[i] > 64u && j->codes[i] % 16u == 0u;   /* the codes a slice on 16 bytes */
    const uint32_t tr = wide ? 128u : AMD_ROCM_BASE__ZZPRIVATE_I8_TR, tp = wide ? 128u : AMD_ROCM_BASE__ZZPRIVATE_I8_TP;
    j->first[0] = 0u; j->sums_at[0] = 0u;
    for (uint64_t i = 0u; i < j->count; ++i) {
        j->first[i + 1u] = j->first[i] + ((j->out_rows[i] + tr - 1u) / tr) * ((j->pairs[i] + tp - 1u) / tp);
        j->sums_at[i + 1u] = j->sums_at[i] + j->pairs[i] * j->out_rows[i];
    }
    const uint64_t tiles = j->first[j->count];
    if (tiles == 0u) return;
    const void* halved_kernel = d == 8u ? (const void*)amd_rocm_base__zzprivate_fast_wide8_32 : d == 4u ? (const void*)amd_rocm_base__zzprivate_fast_wide4_32
                                                                                                    : (const void*)amd_rocm_base__zzprivate_fast_wide16_32;
    const void* whole_kernel = d == 8u ? (const void*)amd_rocm_base__zzprivate_fast_wide8 : d == 4u ? (const void*)amd_rocm_base__zzprivate_fast_wide4
                                                                                                 : (const void*)amd_rocm_base__zzprivate_fast_wide16;
    bool halved = small && (j->cols % AMD_ROCM_BASE__ZZPRIVATE_F16W_KT != 0u || amd_rocm_base__zzpackage_rounds_halved(tiles, halved_kernel, whole_kernel));
    bool parts = matrix_card;
    uint64_t forced = 0u;
    const uint64_t kt = wide ? (halved ? AMD_ROCM_BASE__ZZPRIVATE_F16W_KS : AMD_ROCM_BASE__ZZPRIVATE_F16W_KT) : AMD_ROCM_BASE__ZZPRIVATE_F16_KT;
    const void* kernel = wide && halved ? (d == 8u ? (const void*)amd_rocm_base__zzprivate_fast_wide8_32 : d == 4u ? (const void*)amd_rocm_base__zzprivate_fast_wide4_32
                                                                                                                 : (const void*)amd_rocm_base__zzprivate_fast_wide16_32)
                       : wide ? (d == 8u ? (const void*)amd_rocm_base__zzprivate_fast_wide8 : d == 4u ? (const void*)amd_rocm_base__zzprivate_fast_wide4
                                                                                                      : (const void*)amd_rocm_base__zzprivate_fast_wide16)
                              : (d == 8u ? (const void*)amd_rocm_base__zzprivate_fast_tile8 : d == 4u ? (const void*)amd_rocm_base__zzprivate_fast_tile4
                                                                                                      : (const void*)amd_rocm_base__zzprivate_fast_tile16);
    const char* name = wide && halved ? (d == 8u ? "amd_rocm_base__zzprivate_fast_wide8_32" : d == 4u ? "amd_rocm_base__zzprivate_fast_wide4_32" : "amd_rocm_base__zzprivate_fast_wide16_32")
                     : wide ? (d == 8u ? "amd_rocm_base__zzprivate_fast_wide8" : d == 4u ? "amd_rocm_base__zzprivate_fast_wide4" : "amd_rocm_base__zzprivate_fast_wide16")
                            : (d == 8u ? "amd_rocm_base__zzprivate_fast_tile8" : d == 4u ? "amd_rocm_base__zzprivate_fast_tile4" : "amd_rocm_base__zzprivate_fast_tile16");
    j->splits = 1u; j->sums = 0;
    if (parts) {
        const uint64_t most = (j->cols / kt) / 4u;
        uint64_t want = (uint64_t)amd_rocm_base__zzpackage_compute_units() / tiles;
        if (want < 2u) want = 1u;
        if (forced) want = forced;
        if (want > most) want = most;
        if (want > 1u) {
            float* sums = amd_rocm_base__zzprivate_fast_sums_room(want * j->sums_at[j->count] * 4u);
            if (sums != 0) { j->splits = want; j->sums = sums; }
        }
    }
    const uint64_t launched = tiles * j->splits;
    const uint32_t blocks = launched < NN__KERNELS__BLOCKS_MAX ? (uint32_t)launched : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { j };
    nn__silicon__launch(kernel, name, blocks, 256u, args, 0, 1u);
    if (j->splits > 1u) {
        const uint64_t want = (j->sums_at[j->count] + 255u) / 256u;
        const uint32_t finish_blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        if (d == 8u) nn__silicon__launch((const void*)amd_rocm_base__zzprivate_fast_finish8, "amd_rocm_base__zzprivate_fast_finish8", finish_blocks, 256u, args, 0, 1u);
        else if (d == 4u) nn__silicon__launch((const void*)amd_rocm_base__zzprivate_fast_finish4, "amd_rocm_base__zzprivate_fast_finish4", finish_blocks, 256u, args, 0, 1u);
        else nn__silicon__launch((const void*)amd_rocm_base__zzprivate_fast_finish16, "amd_rocm_base__zzprivate_fast_finish16", finish_blocks, 256u, args, 0, 1u);
    }
}
/* Whether a matrix at width `d` fits the tile: 4, 8 or 16 bits, whole slices of 32 columns, its codes on 16 bytes (on 8 at 4
 *   bits), `x` on 16 bytes (its rows then are too, the columns whole slices). */
static inline bool amd_rocm_base__zzprivate_fast_fits(uint64_t d, uint64_t columns, const void* codes, const void* values) {
    return (d == 4u || d == 8u || d == 16u) && columns != 0u && columns % AMD_ROCM_BASE__ZZPRIVATE_F16_KT == 0u
        && ((uint64_t)(uintptr_t)codes) % (d == 4u ? 8u : 16u) == 0u && ((uint64_t)(uintptr_t)values) % 16u == 0u;
}
/* A call over `count` matrices, as int8's (▶ `int8_gemm`): a launch a width; the downs a matrix at a time, in order. */
static inline bool amd_rocm_base__zzpackage_fast_gemm(uint16_t* out, float* acc, const nn__expert_groups* g, const uint16_t* values, const uint32_t* rows,
                                                      const uint16_t* weight, uint64_t columns, uint64_t out_stride, unsigned int* overflowed) {
    if (g->count == 0u || g->count > NN__EXPERT_GROUPS__MAX) return false;
    for (uint64_t i = 0u; i < g->count; ++i)
        if (!amd_rocm_base__zzprivate_fast_fits(g->d[i], columns, (const void*)(uintptr_t)g->codes[i], values)) {
            amd_rocm_base__zzpackage_arm_say("the fast GEMM", "the fit", g->d[i], columns, (const void*)(uintptr_t)g->codes[i], values);
            return false;
        }
    amd_rocm_base__fast_job jobs[3] = {};
    for (uint32_t k = 0u; k < 3u; ++k) {
        jobs[k].cols = columns; jobs[k].out = out; jobs[k].acc = acc; jobs[k].x = values; jobs[k].rows = rows; jobs[k].w = weight; jobs[k].over = overflowed;
    }
    for (uint64_t i = 0u; i < g->count; ++i) {
        if (g->out_rows[i] == 0u || g->pairs[i] == 0u) continue;
        const uint32_t k = g->d[i] == 8u ? 0u : g->d[i] == 4u ? 1u : 2u;
        amd_rocm_base__fast_job* j = &jobs[k];
        const uint64_t n = j->count;
        j->codes[n] = g->codes[i]; j->luts[n] = g->luts[i]; j->out_rows[n] = g->out_rows[i]; j->out_at[n] = g->out_at[i];
        j->pairs_at[n] = g->pairs_at[i]; j->pairs[n] = g->pairs[i]; j->stride[n] = out_stride != 0u ? out_stride : g->out_rows[i]; j->count = n + 1u;
        if (acc) { amd_rocm_base__zzprivate_fast_launch(j, (uint32_t)g->d[i]); j->count = 0u; }
    }
    if (!acc) {
        if (jobs[0].count) amd_rocm_base__zzprivate_fast_launch(&jobs[0], 8u);
        if (jobs[1].count) amd_rocm_base__zzprivate_fast_launch(&jobs[1], 4u);
        if (jobs[2].count) amd_rocm_base__zzprivate_fast_launch(&jobs[2], 16u);
    }
    return true;
}
static inline bool amd_rocm_base__zzprivate_fast_one(uint16_t* out, float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                     uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                     uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = columns * d / 8u;
    if (row_bytes == 0u) return false;
    const uint64_t held_codes = weights_room / row_bytes, held_scales = scales_room / 2u, held = held_codes < held_scales ? held_codes : held_scales;
    nn__expert_groups g = {};
    g.codes[0] = (uint64_t)(uintptr_t)weights; g.luts[0] = (uint64_t)(uintptr_t)scales; g.out_rows[0] = out_rows < held ? out_rows : held;
    g.d[0] = d; g.pairs[0] = count; g.count = 1u;
    if (g.out_rows[0] == 0u || count == 0u) return true;
    return amd_rocm_base__zzpackage_fast_gemm(out, acc, &g, values, rows, weight, columns, 0u, overflowed);
}

static void nn_amd_rocm_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                           uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                           uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_fast_one(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, 8u, out_rows, columns, overflowed))
        nn_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
}
static void nn_amd_rocm_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                           uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                           uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_fast_one(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, 4u, out_rows, columns, overflowed))
        nn_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
}
static void nn_amd_rocm_base__expert__rows_sum_fast_tq8(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                        const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows,
                                                        uint64_t columns) {
    if (!amd_rocm_base__zzprivate_fast_one(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 8u, out_rows, columns, 0))
        nn_base__expert__rows_sum_fast_tq8(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}
static void nn_amd_rocm_base__expert__rows_sum_fast_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                        const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows,
                                                        uint64_t columns) {
    if (!amd_rocm_base__zzprivate_fast_one(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 4u, out_rows, columns, 0))
        nn_base__expert__rows_sum_fast_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}
static void nn_amd_rocm_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                                        const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    bool widths = gate.count != 0u && gate.count <= NN__EXPERT_GROUPS__MAX;
    for (uint64_t i = 0u; widths && i < gate.count; ++i) widths = gate.d[i] == 4u || gate.d[i] == 8u;
    if (!widths || !amd_rocm_base__zzpackage_fast_gemm(out, 0, &gate, values, rows, 0, columns, 0u, overflowed))
        nn_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
}
static void nn_amd_rocm_base__expert__rows_sum_grouped_fast_tq(float* acc, nn__expert_groups down, const uint16_t* values, const uint32_t* rows,
                                                              const uint16_t* weight, uint64_t columns) {
    bool widths = down.count != 0u && down.count <= NN__EXPERT_GROUPS__MAX;
    for (uint64_t i = 0u; widths && i < down.count; ++i) widths = down.d[i] == 4u || down.d[i] == 8u;
    if (!widths || !amd_rocm_base__zzpackage_fast_gemm(0, acc, &down, values, rows, weight, columns, 0u, 0))
        nn_base__expert__rows_sum_grouped_fast_tq(acc, down, values, rows, weight, columns);
}
/* The halves' product, `out[i][j] = half(Σ_k a[i][k] · b[j][k])`: `b` the tile's matrix at 16 bits, `a`'s rows its pairs. */
static void nn_amd_rocm_base__matrix__matrix_multiply_fast_fp16_fp16_fp16(uint16_t* out, const uint16_t* a, const uint16_t* b, uint64_t rows, uint64_t columns,
                                                                          uint64_t inner, unsigned int* overflowed) {
    const uint32_t* inputs = rows <= 0xFFFFFFFFull ? amd_rocm_base__zzpackage_int8_inputs(rows) : 0;
    nn__expert_groups g = {};
    g.codes[0] = (uint64_t)(uintptr_t)b; g.out_rows[0] = columns; g.d[0] = 16u; g.pairs[0] = rows; g.count = 1u;
    if (rows == 0u || columns == 0u) return;
    if (inputs == 0 || !amd_rocm_base__zzpackage_fast_gemm(out, 0, &g, a, inputs, 0, inner, 0u, overflowed))
        nn_base__matrix__matrix_multiply_fast_fp16_fp16_fp16(out, a, b, rows, columns, inner, overflowed);
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_FAST_CUH */
