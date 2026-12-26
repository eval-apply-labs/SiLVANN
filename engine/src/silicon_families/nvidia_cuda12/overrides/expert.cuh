#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_EXPERT_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_EXPERT_CUH
/* ══ expert's DOORS, ON THE TENSOR CORES — nvidia_cuda12 ══════════════════════════════════════════════════════════════
 * nn's expert doors (`nn/cpu/opcodes/expert__abi.cuh`), where this family covers them: the expert-major GEMM through
 * `mma.sync`, into halves, weighted into a sum, or over several matrices. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include <stdlib.h>         /* getenv: the internal arm's switch */
#include "kernels.cuh"      /* what the overrides share */

/* ══ ⭐⭐ THE EXPERT-MAJOR GEMM IN TILES, ON THE TENSOR CORES ═══════════════════════════════════════════════════════════
 * nn's definitions (`nn/gpu/kernels/kernels.cuh`, the expert-major GEMM): a matrix applied to a list of pairs (a row of
 * `x`, a row of `out`), plain, weighted into an fp32 sum, or several matrices in one launch. A block takes a TILE — eight
 * warps of 16 matrix rows each, by `8 · NT` pairs — and walks the columns 64 at a time:
 *   · the tile's slices of `x` are staged in shared memory, two at once: the next is copied in (`cp.async`) while this
 *     one is multiplied, and every warp reads its pairs' columns from there
 *   · each lane loads its own codes of its warp's rows straight into registers, a slice ahead of the one being multiplied
 *     (two for the narrow tiles), and decodes them there into A operands (nn's fp16 levels): a code never touches shared memory
 *     and is decoded once a tile, then multiplied into all of the tile's pairs by `mma.sync` (▶ `kernels.cuh`), in fp32
 *   · ⭐ THE COLUMNS ARE TAKEN IN ANOTHER ORDER, THE SAME ONE FOR BOTH OPERANDS. The instruction gives lane `t` of a
 *     group of four the columns `2t, 2t + 1, 2t + 8, 2t + 9` of a step of 16; over a slice's four steps, lane `t` here
 *     takes the slice's columns `16t .. 16t + 15` instead, four a step, so its codes of a row are one 8-byte load at 4
 *     bits (two at 8) and its `x` of a pair, two steps at a time, one 16-byte read. A dot product is the same sum over
 *     its columns in any order; what can differ is where the fp32 sum rounds.
 * The tile is 128 matrix rows by 64 pairs for a matrix many rows read (a dense projection over a chunk), by 32 or by 16
 * for the few rows each routed expert gets. Covers 4 and 8 bits over whole slices of 64 columns, codes on 8 bytes and `x`
 * on 4, and 16 bits over any even number of columns (the halves' tile below); anything else is the generic door. A row of `out` is written by the one lane holding its sum: nn's contract has a
 * call's pairs name distinct out rows (the MoE's down: a pick's row is its own), so the weighted sum needs no guard.
 * ⛳ THE BARRIERS are the tile's own: the block waits once the levels are staged, once a slice has landed, and once more
 *   before the slice after next overwrites it — the lanes of one launch waiting for each other, as the family's fold does. */
#define NVIDIA_CUDA12__ZZPRIVATE_KT      64u                               /* columns a slice */
#define NVIDIA_CUDA12__ZZPRIVATE_WARPS   8u
#define NVIDIA_CUDA12__ZZPRIVATE_ROWS    (16u * NVIDIA_CUDA12__ZZPRIVATE_WARPS)   /* matrix rows a tile */
#define NVIDIA_CUDA12__ZZPRIVATE_XS      (NVIDIA_CUDA12__ZZPRIVATE_KT + 8u)  /* a staged row of `x`, in halves: 144 bytes */
#define NVIDIA_CUDA12__ZZPRIVATE_NT_MAX  8u
#define NVIDIA_CUDA12__ZZPRIVATE_BOUNDS  __launch_bounds__(256, 2)

typedef struct nvidia_cuda12__tile_job {
    uint64_t codes[NN__EXPERT_GROUPS__MAX], luts[NN__EXPERT_GROUPS__MAX], out_rows[NN__EXPERT_GROUPS__MAX];
    uint64_t d[NN__EXPERT_GROUPS__MAX], out_at[NN__EXPERT_GROUPS__MAX], pairs_at[NN__EXPERT_GROUPS__MAX];
    uint64_t pairs[NN__EXPERT_GROUPS__MAX], first[NN__EXPERT_GROUPS__MAX + 1];
    uint64_t count, cols, x16;
    uint16_t* out; float* acc; const uint16_t* x; const uint32_t* rows; const uint16_t* w; unsigned int* over;
} nvidia_cuda12__tile_job;
/* A pair's row of `x` (`side` 0) or of `out` (`side` 1) — the halves' tile reads its pairs through this: with no list of pairs
 * (`pr` null, the fast GEMM of halves below), pair `p` is row `p` of both. */
static __device__ __forceinline__ uint64_t nvidia_cuda12__zzprivate_pair_row(const uint32_t* pr, uint64_t p, uint32_t side) {
    return pr ? (uint64_t)pr[2u * p + side] : p;
}

/* One lane's codes of rows `g` and `g + 8` of its warp's sixteen, at the slice's columns `16t .. 16t + 15`: `D / 2` words a
 * row — two at 4 bits, four at 8. A row past the matrix (`row` null) reads nothing; its sums are never written. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_codes(const uint32_t D, const uint8_t* lo, const uint8_t* hi, uint64_t k0,
                                                                       uint32_t t, uint32_t raw[2][4]) {
    const uint8_t* row[2] = { lo, hi };
#pragma unroll
    for (uint32_t r = 0u; r < 2u; ++r) {
        raw[r][0] = raw[r][1] = raw[r][2] = raw[r][3] = 0u;
        if (!row[r]) continue;
        const uint2* p = (const uint2*)(const void*)(row[r] + k0 * D / 8u + 2u * D * t);
#pragma unroll
        for (uint32_t h = 0u; h < D / 4u; ++h) {
            const uint2 v = p[h];
            raw[r][2u * h] = v.x; raw[r][2u * h + 1u] = v.y;
        }
    }
}

/* Those codes as the A operands of step `s`: four registers, each two fp16 levels in column order — rows `g` and `g + 8`
 * at the step's first two columns, then at its last two. At 4 bits a byte is two codes, their two levels one register
 * by byte permutes over nn's levels in registers (▶ kernels.cuh's `levels4_pairs`, a word's four bytes at once — the two
 * steps of one word decode it alike, and the compiler keeps one); at 8 bits a code is a byte, and `lev8` its level. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_operand(const uint32_t D, const uint32_t raw[2][4], uint32_t s,
                                                                         const uint32_t tl[4], const uint32_t th[4],
                                                                         const uint16_t* lev8, uint32_t a[4]) {
#pragma unroll
    for (uint32_t r = 0u; r < 2u; ++r) {
        if (D == 4u) {
            uint32_t h[4];
            nvidia_cuda12__zzpackage_levels4_pairs(raw[r][s / 2u], tl, th, h);
            a[r]      = h[2u * (s % 2u)];
            a[2u + r] = h[2u * (s % 2u) + 1u];
        } else {
            const uint32_t word = raw[r][s];
            a[r]      = (uint32_t)lev8[word & 0xFFu] | ((uint32_t)lev8[(word >> 8) & 0xFFu] << 16);
            a[2u + r] = (uint32_t)lev8[(word >> 16) & 0xFFu] | ((uint32_t)lev8[word >> 24] << 16);
        }
    }
}

/* A slice of the tile's `x` into `xs`: pair `p`'s columns `k0 .. k0 + 63`, sixteen bytes a copy; a pair past the
 * matrix's is zeros. Copied without a register where `x` lies on sixteen bytes, loaded and stored where it lies on four. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_stage(const nvidia_cuda12__tile_job* j, uint16_t (*xs)[NVIDIA_CUDA12__ZZPRIVATE_XS],
                                                                       const uint32_t* pr, uint64_t p0, uint64_t pairs, uint64_t k0,
                                                                       uint32_t TP, uint32_t lane, uint32_t lanes) {
    for (uint32_t e = lane; e < TP * 8u; e += lanes) {
        const uint32_t p = e / 8u, c = e % 8u;
        const bool valid = p0 + p < pairs;
        const uint16_t* src = valid ? j->x + (uint64_t)pr[2u * (p0 + p)] * j->cols + k0 + 8u * c : j->x;
        if (j->x16) nvidia_cuda12__zzpackage_copy16(&xs[p][8u * c], src, valid);
        else {
            const uint32_t* s4 = (const uint32_t*)(const void*)src;
            *(uint4*)(void*)&xs[p][8u * c] = valid ? make_uint4(s4[0], s4[1], s4[2], s4[3]) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    nvidia_cuda12__zzpackage_copies_issued();
}

/* One tile body, its pairs' width `8 · NT`, its codes' width `D` and how many slices ahead its codes are loaded the
 * arguments — inlined into each kernel below, so all three are constants there and the loops and the registers come out as
 * if written for them. A launch's matrices all have its kernel's `D`. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_tile(const nvidia_cuda12__tile_job* j, const uint32_t NT, const uint32_t D,
                                                                      const uint32_t AHEAD) {
    __shared__ uint16_t lev8[256];
    __shared__ __align__(16) uint16_t xs[2][NVIDIA_CUDA12__ZZPRIVATE_NT_MAX * 8u][NVIDIA_CUDA12__ZZPRIVATE_XS];
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    uint32_t tl[4], th[4];                                 /* the 4-bit levels, in registers (▶ kernels.cuh) */
    nvidia_cuda12__zzpackage_levels4(tl, th);
    for (uint32_t e = lane; e < 256u; e += lanes) lev8[e] = nn_base__turboquant__levels(8u)[e];
    __syncthreads();
    const uint32_t warp = lane / NVIDIA_CUDA12__ZZPACKAGE_WARP, l = lane % NVIDIA_CUDA12__ZZPACKAGE_WARP, g = l / 4u, t = l % 4u;
    const uint32_t TP = 8u * NT, KT = NVIDIA_CUDA12__ZZPRIVATE_KT;
    for (uint64_t b = nn__silicon__block(); b < j->first[j->count]; b += nn__silicon__blocks()) {
        uint64_t i = 0u;
        while (b >= j->first[i + 1u]) ++i;
        const uint64_t tiles_p = (j->pairs[i] + TP - 1u) / TP, local = b - j->first[i];
        const uint64_t r0 = (local / tiles_p) * NVIDIA_CUDA12__ZZPRIVATE_ROWS + 16u * warp, p0 = (local % tiles_p) * TP;
        const uint64_t out_rows = j->out_rows[i], pairs = j->pairs[i], cols = j->cols, row_bytes = cols * D / 8u;
        const uint8_t* codes = (const uint8_t*)(uintptr_t)j->codes[i];
        const uint32_t* pr = j->rows + 2u * j->pairs_at[i];
        const uint8_t* lo = r0 + g < out_rows ? codes + (r0 + g) * row_bytes : 0;
        const uint8_t* hi = r0 + g + 8u < out_rows ? codes + (r0 + g + 8u) * row_bytes : 0;
        float acc[NVIDIA_CUDA12__ZZPRIVATE_NT_MAX][4];
#pragma unroll
        for (uint32_t n = 0u; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        nvidia_cuda12__zzprivate_stage(j, xs[0], pr, p0, pairs, 0u, TP, lane, lanes);
        /* the codes of the slice `AHEAD - 1` past the next, loaded while the next is multiplied */
        uint32_t raw[2][4], far[2][4];
        nvidia_cuda12__zzprivate_codes(D, lo, hi, 0u, t, raw);
        if (AHEAD > 1u && KT < cols) nvidia_cuda12__zzprivate_codes(D, lo, hi, KT, t, far);
        uint32_t buf = 0u;
        for (uint64_t k0 = 0u; k0 < cols; k0 += KT, buf ^= 1u) {
            const bool more = k0 + KT < cols;
            if (more) nvidia_cuda12__zzprivate_stage(j, xs[buf ^ 1u], pr, p0, pairs, k0 + KT, TP, lane, lanes);
            nvidia_cuda12__zzpackage_copies_landed(more ? 1u : 0u);
            __syncthreads();
            uint32_t now[2][4];
#pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r)
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) now[r][q] = raw[r][q];
            if (AHEAD > 1u) {
#pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r)
#pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) raw[r][q] = far[r][q];
                if (k0 + 2u * KT < cols) nvidia_cuda12__zzprivate_codes(D, lo, hi, k0 + 2u * KT, t, far);
            } else if (more) nvidia_cuda12__zzprivate_codes(D, lo, hi, k0 + KT, t, raw);
#pragma unroll
            for (uint32_t s2 = 0u; s2 < 2u; ++s2) {
                uint32_t a0[4], a1[4];
                nvidia_cuda12__zzprivate_operand(D, now, 2u * s2, tl, th, lev8, a0);
                nvidia_cuda12__zzprivate_operand(D, now, 2u * s2 + 1u, tl, th, lev8, a1);
#pragma unroll
                for (uint32_t n = 0u; n < NT; ++n) {
                    const uint4 q = *(const uint4*)(const void*)&xs[buf][8u * n + g][16u * t + 8u * s2];
                    nvidia_cuda12__zzpackage_mma(acc[n], a0[0], a0[1], a0[2], a0[3], q.x, q.y);
                    nvidia_cuda12__zzpackage_mma(acc[n], a1[0], a1[1], a1[2], a1[3], q.z, q.w);
                }
            }
            __syncthreads();
        }
        const uint8_t* lut = (const uint8_t*)(uintptr_t)j->luts[i];
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint64_t r = r0 + g + 8u * h;
            if (r >= out_rows) continue;
            const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8)));
#pragma unroll
            for (uint32_t n = 0u; n < NT; ++n)
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint64_t p = p0 + 8u * n + 2u * t + e;
                    if (p >= pairs) continue;
                    const uint64_t at = (uint64_t)pr[2u * p + 1u] * out_rows + r;
                    const float v = acc[n][2u * h + e] * scale;
                    if (j->out) (j->out + j->out_at[i])[at] = nn_base__half__from_float(v, j->over);
                    else j->acc[at] += v * nn__silicon__half_to_float(j->w[pr[2u * p]]);
                }
        }
    }
}
/* The three widths — 64 pairs for a matrix many rows read, 32 and 16 for a routed expert's few — at each of the two codes'
 * widths. The narrow tiles read little `x` a slice and wait on their codes, so theirs are loaded two slices ahead. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_BOUNDS void nvidia_cuda12__zzprivate_tile_64_4(nvidia_cuda12__tile_job j) {
    nvidia_cuda12__zzprivate_tile(&j, 8u, 4u, 1u);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_BOUNDS void nvidia_cuda12__zzprivate_tile_32_4(nvidia_cuda12__tile_job j) {
    nvidia_cuda12__zzprivate_tile(&j, 4u, 4u, 2u);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_BOUNDS void nvidia_cuda12__zzprivate_tile_16_4(nvidia_cuda12__tile_job j) {
    nvidia_cuda12__zzprivate_tile(&j, 2u, 4u, 2u);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_BOUNDS void nvidia_cuda12__zzprivate_tile_64_8(nvidia_cuda12__tile_job j) {
    nvidia_cuda12__zzprivate_tile(&j, 8u, 8u, 1u);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_BOUNDS void nvidia_cuda12__zzprivate_tile_32_8(nvidia_cuda12__tile_job j) {
    nvidia_cuda12__zzprivate_tile(&j, 4u, 8u, 2u);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_BOUNDS void nvidia_cuda12__zzprivate_tile_16_8(nvidia_cuda12__tile_job j) {
    nvidia_cuda12__zzprivate_tile(&j, 2u, 8u, 2u);
}

/* ⭐ THE SAME TILE FOR A MATRIX OF 16 BITS — nn's width of halves, no levels and no scale: a VAE's convolutions over a
 * picture's pixels, a text encoder's exact layers over a prompt, a vision tower's MLP. A lane's 16 columns of a row are
 * eight words, the A operands as they stand, loaded a slice ahead; the columns are any even number, a slice past them
 * zeros in both operands (a 3 x 3 convolution of 96 channels is 864 columns, 13½ slices). `x` is staged a word at a time,
 * its row on four bytes. A kernel of its own, so the codes' tiles are compiled as they were. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_halves_row(const uint16_t* row, uint64_t k0, uint64_t columns, uint32_t t,
                                                                            uint32_t raw[8]) {
#pragma unroll
    for (uint32_t q = 0u; q < 8u; ++q) {
        const uint64_t c = k0 + 16u * t + 2u * q;
        raw[q] = row && c < columns ? *(const uint32_t*)(const void*)(row + c) : 0u;
    }
}
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_tile_halves(const nvidia_cuda12__tile_job* j, const uint32_t NT) {
    __shared__ __align__(16) uint16_t xs[NVIDIA_CUDA12__ZZPRIVATE_NT_MAX * 8u][NVIDIA_CUDA12__ZZPRIVATE_XS];
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint32_t warp = lane / NVIDIA_CUDA12__ZZPACKAGE_WARP, l = lane % NVIDIA_CUDA12__ZZPACKAGE_WARP, g = l / 4u, t = l % 4u;
    const uint32_t TP = 8u * NT, KT = NVIDIA_CUDA12__ZZPRIVATE_KT;
    for (uint64_t b = nn__silicon__block(); b < j->first[j->count]; b += nn__silicon__blocks()) {
        uint64_t i = 0u;
        while (b >= j->first[i + 1u]) ++i;
        const uint64_t tiles_p = (j->pairs[i] + TP - 1u) / TP, local = b - j->first[i];
        const uint64_t r0 = (local / tiles_p) * NVIDIA_CUDA12__ZZPRIVATE_ROWS + 16u * warp, p0 = (local % tiles_p) * TP;
        const uint64_t out_rows = j->out_rows[i], pairs = j->pairs[i], cols = j->cols;
        const uint16_t* w = (const uint16_t*)(uintptr_t)j->codes[i];
        const uint32_t* pr = j->rows ? j->rows + 2u * j->pairs_at[i] : 0;
        const uint16_t* lo = r0 + g < out_rows ? w + (r0 + g) * cols : 0;
        const uint16_t* hi = r0 + g + 8u < out_rows ? w + (r0 + g + 8u) * cols : 0;
        float acc[NVIDIA_CUDA12__ZZPRIVATE_NT_MAX][4];
#pragma unroll
        for (uint32_t n = 0u; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        uint32_t raw[2][8];
        nvidia_cuda12__zzprivate_halves_row(lo, 0u, cols, t, raw[0]);
        nvidia_cuda12__zzprivate_halves_row(hi, 0u, cols, t, raw[1]);
        for (uint64_t k0 = 0u; k0 < cols; k0 += KT) {
            /* the tile's slice of `x`: pair `p`'s columns `k0 .. k0 + 63` a word at a time, past the pairs or the columns
             * zeros; the first wait is for the slice, the second keeps it until every warp has read it */
            for (uint32_t e = lane; e < TP * (KT / 2u); e += lanes) {
                const uint32_t p = e / (KT / 2u), c = e % (KT / 2u);
                const uint64_t col = k0 + 2u * c;
                ((uint32_t*)(void*)xs[p])[c] = p0 + p < pairs && col < cols
                    ? *(const uint32_t*)(const void*)(j->x + nvidia_cuda12__zzprivate_pair_row(pr, p0 + p, 0u) * cols + col) : 0u;
            }
            __syncthreads();
            uint32_t now[2][8];
#pragma unroll
            for (uint32_t r = 0u; r < 2u; ++r)
#pragma unroll
                for (uint32_t q = 0u; q < 8u; ++q) now[r][q] = raw[r][q];
            if (k0 + KT < cols) {
                nvidia_cuda12__zzprivate_halves_row(lo, k0 + KT, cols, t, raw[0]);
                nvidia_cuda12__zzprivate_halves_row(hi, k0 + KT, cols, t, raw[1]);
            }
#pragma unroll
            for (uint32_t s2 = 0u; s2 < 2u; ++s2) {
                /* steps 2·s2 and 2·s2 + 1: the lane's columns `16t + 8·s2 ..` four a step, rows g and g + 8 */
                const uint32_t a0[4] = { now[0][4u * s2], now[1][4u * s2], now[0][4u * s2 + 1u], now[1][4u * s2 + 1u] };
                const uint32_t a1[4] = { now[0][4u * s2 + 2u], now[1][4u * s2 + 2u], now[0][4u * s2 + 3u], now[1][4u * s2 + 3u] };
#pragma unroll
                for (uint32_t n = 0u; n < NT; ++n) {
                    const uint4 q = *(const uint4*)(const void*)&xs[8u * n + g][16u * t + 8u * s2];
                    nvidia_cuda12__zzpackage_mma(acc[n], a0[0], a0[1], a0[2], a0[3], q.x, q.y);
                    nvidia_cuda12__zzpackage_mma(acc[n], a1[0], a1[1], a1[2], a1[3], q.z, q.w);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint64_t r = r0 + g + 8u * h;
            if (r >= out_rows) continue;
#pragma unroll
            for (uint32_t n = 0u; n < NT; ++n)
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint64_t p = p0 + 8u * n + 2u * t + e;
                    if (p >= pairs) continue;
                    const uint64_t at = nvidia_cuda12__zzprivate_pair_row(pr, p, 1u) * out_rows + r;
                    const float v = acc[n][2u * h + e];
                    if (j->out) (j->out + j->out_at[i])[at] = nn_base__half__from_float(v, j->over);
                    else j->acc[at] += v * nn__silicon__half_to_float(j->w[nvidia_cuda12__zzprivate_pair_row(pr, p, 0u)]);
                }
        }
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_BOUNDS void nvidia_cuda12__zzprivate_tile_64_16(nvidia_cuda12__tile_job j) {
    nvidia_cuda12__zzprivate_tile_halves(&j, 8u);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_BOUNDS void nvidia_cuda12__zzprivate_tile_32_16(nvidia_cuda12__tile_job j) {
    nvidia_cuda12__zzprivate_tile_halves(&j, 4u);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_BOUNDS void nvidia_cuda12__zzprivate_tile_16_16(nvidia_cuda12__tile_job j) {
    nvidia_cuda12__zzprivate_tile_halves(&j, 2u);
}

/* A tile job for `count` matrices, each checked as the generic body would — every one 4 or 8 bits over whole slices of 64
 * columns, codes on 8 bytes, or every one 16 bits over an even number of columns, on 4 bytes — false, and nothing launched,
 * when one does not fit, for the caller's fallback. The matrices of each width are one launch, on the tile its widest
 * pairs want. A token's few rows of 16 bits (16 pairs or fewer) stay nn's, as on AMD's family, where a tile made the 35B's
 * answer slower. */
static inline bool nvidia_cuda12__zzprivate_tiles(const nvidia_cuda12__tile_job* all) {
    if (all->count == 0u || all->count > NN__EXPERT_GROUPS__MAX || all->cols == 0u || ((uint64_t)(uintptr_t)all->x) % 4u != 0u)
        return false;
    const bool halves = all->d[0] == 16u;
    if (halves ? all->cols % 2u != 0u : all->cols % NVIDIA_CUDA12__ZZPRIVATE_KT != 0u) return false;
    uint64_t widest = 0u;
    for (uint64_t i = 0u; i < all->count; ++i) {
        if (halves ? all->d[i] != 16u || ((uint64_t)(uintptr_t)all->codes[i]) % 4u != 0u
                   : (all->d[i] != 4u && all->d[i] != 8u) || ((uint64_t)(uintptr_t)all->codes[i]) % 8u != 0u) return false;
        if (all->out_rows[i] == 0u) return false;
        if (all->pairs[i] > widest) widest = all->pairs[i];
    }
    if (halves && widest <= 16u) return false;
    for (uint64_t D = 4u; D <= 16u; D *= 2u) {
        nvidia_cuda12__tile_job j = *all;
        j.count = 0u;
        uint64_t most = 0u;
        for (uint64_t i = 0u; i < all->count; ++i) {
            if (all->d[i] != D) continue;
            const uint64_t k = j.count++;
            j.codes[k] = all->codes[i]; j.luts[k] = all->luts[i]; j.out_rows[k] = all->out_rows[i]; j.d[k] = D;
            j.out_at[k] = all->out_at[i]; j.pairs_at[k] = all->pairs_at[i]; j.pairs[k] = all->pairs[i];
            if (all->pairs[i] > most) most = all->pairs[i];
        }
        const uint64_t TP = most <= 16u ? 16u : most <= 32u ? 32u : 64u, TR = NVIDIA_CUDA12__ZZPRIVATE_ROWS;
        j.x16 = ((uint64_t)(uintptr_t)j.x) % 16u == 0u ? 1u : 0u;
        j.first[0] = 0u;
        for (uint64_t i = 0u; i < j.count; ++i)
            j.first[i + 1u] = j.first[i] + ((j.out_rows[i] + TR - 1u) / TR) * ((j.pairs[i] + TP - 1u) / TP);
        if (j.first[j.count] == 0u) continue;
        const uint32_t blocks = j.first[j.count] < NN__KERNELS__BLOCKS_MAX ? (uint32_t)j.first[j.count] : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &j };
        const size_t sizes[] = { sizeof j };
        const void* kernel = D == 4u ? (TP == 16u ? (const void*)nvidia_cuda12__zzprivate_tile_16_4
                                      : TP == 32u ? (const void*)nvidia_cuda12__zzprivate_tile_32_4 : (const void*)nvidia_cuda12__zzprivate_tile_64_4)
                           : D == 8u ? (TP == 16u ? (const void*)nvidia_cuda12__zzprivate_tile_16_8
                                      : TP == 32u ? (const void*)nvidia_cuda12__zzprivate_tile_32_8 : (const void*)nvidia_cuda12__zzprivate_tile_64_8)
                                     : (TP == 16u ? (const void*)nvidia_cuda12__zzprivate_tile_16_16
                                      : TP == 32u ? (const void*)nvidia_cuda12__zzprivate_tile_32_16 : (const void*)nvidia_cuda12__zzprivate_tile_64_16);
        nn__silicon__launch(kernel, "nvidia_cuda12__zzprivate_tile", blocks, NVIDIA_CUDA12__ZZPRIVATE_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP,
                            args, sizes, 1u);
    }
    return true;
}
/* One matrix's call as a tile job: the rows the room holds, as the generic body bounds them. */
static inline bool nvidia_cuda12__zzprivate_tiles_one(uint16_t* out, float* acc, const uint8_t* weights, uint64_t weights_room,
                                                     const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows,
                                                     const uint16_t* weight, uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns,
                                                     unsigned int* overflowed) {
    const uint64_t row_bytes = columns * d / 8u;
    if (count == 0u || row_bytes == 0u || out_rows > weights_room / row_bytes || (d != 16u && out_rows > scales_room / 2u)) return false;
    nvidia_cuda12__tile_job j = {};
    j.codes[0] = (uint64_t)(uintptr_t)weights; j.luts[0] = (uint64_t)(uintptr_t)scales; j.out_rows[0] = out_rows; j.d[0] = d;
    j.out_at[0] = 0u; j.pairs_at[0] = 0u; j.pairs[0] = count; j.count = 1u; j.cols = columns;
    j.out = out; j.acc = acc; j.x = values; j.rows = rows; j.w = weight; j.over = overflowed;
    return nvidia_cuda12__zzprivate_tiles(&j);
}

/* ══ ⭐⭐ THE FAST GEMM (NN-311) ON THE TENSOR CORES — nn's `nn__matrix__matrix_multiply_fast_…` ═══════════════════════════
 * nn's fast doors (`nn/gpu/kernels/kernels.cuh`): halves summed in fp32 in the hardware's order, held to nn's body within a
 * bound, not to the bit. The order is this family's own, so the tile here is shaped for speed alone:
 *   · a block takes BM matrix rows by BN pairs and walks the columns 32 at a time; both operands are staged in shared memory
 *     as halves and read into the instruction's fragments by `ldmatrix`, the 16-byte pieces of a row placed by a swizzle
 *     (piece `c` of row `r` at `c ^ ((r >> 1) & 3)`) so the eight rows a read takes fall in eight different banks
 *   · `x` and a matrix of halves are copied in by `cp.async` three slices deep; codes are loaded into registers two slices
 *     ahead, a lane sixteen codes, and decoded once a block into the staged halves (nn's 8-bit levels from a table in shared
 *     memory, the 4-bit ones by byte permutes in registers, ▶ kernels.cuh)
 *   · each warp holds MI × NI fragments of the sums, MI · 16 rows by NI · 8 pairs
 * ⭐ THE SHAPE IS CHOSEN FROM THE CALL (▶ `fast_plan`): seven tiles from 128 × 128 to 64 × 16, and the columns split into S
 *   parts (S from 1 to 16) where the tiles alone leave the card's multiprocessors idle. Each part's sums go to a buffer of
 *   floats, and a second launch adds the parts in their order, 0 first, before the row's scale. The choice follows from the
 *   call's shape and the card's multiprocessors alone, so one call on one card gives the same bits every time: no sum is
 *   added atomically, and the parts are added in one order.
 * What these do not cover (columns not a whole number of 32, `x` not on 16 bytes, a card before `sm_80`, a buffer the card
 *   refuses) goes to the tiles above where they fit, and nn's fast body where they do not. */
#define NVIDIA_CUDA12__ZZPRIVATE_FAST_BK 32u        /* columns a slice */
#define NVIDIA_CUDA12__ZZPRIVATE_FAST_ST 3u         /* slices of `x` in flight */
#define NVIDIA_CUDA12__ZZPRIVATE_FAST_BOUNDS __launch_bounds__(WM * WN * 32u, MINB)   /* a tile's lanes, and its blocks a multiprocessor */
typedef struct nvidia_cuda12__fast_job {
    uint64_t codes[NN__EXPERT_GROUPS__MAX], luts[NN__EXPERT_GROUPS__MAX], out_rows[NN__EXPERT_GROUPS__MAX];
    uint64_t out_at[NN__EXPERT_GROUPS__MAX], pairs_at[NN__EXPERT_GROUPS__MAX], pairs[NN__EXPERT_GROUPS__MAX];
    uint64_t tn[NN__EXPERT_GROUPS__MAX];            /* a matrix's tiles along its pairs */
    uint64_t first[NN__EXPERT_GROUPS__MAX + 1];     /* the tiles before matrix `i` */
    uint64_t room_at[NN__EXPERT_GROUPS__MAX + 1];   /* where matrix `i`'s sums start in a part's floats */
    uint64_t count, cols, d, splits, per;           /* `per` slices a part */
    uint64_t group;                                 /* the tiles' order: bands a group (▶ kernels.cuh's `tile_at`) */
    uint16_t* out; float* acc; const uint16_t* x; const uint32_t* rows; const uint16_t* w; float* room; unsigned int* over;
} nvidia_cuda12__fast_job;

/* Element `(row, 8 · piece)` of a staged slice — 32 halves a row, its four 16-byte pieces swizzled. */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_fast_at(uint32_t row, uint32_t piece) {
    return row * NVIDIA_CUDA12__ZZPRIVATE_FAST_BK + ((piece ^ ((row >> 1) & 3u)) * 8u);
}
/* Four 8 × 8 matrices of halves from shared memory, lane `l` naming the row address `l` reads. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_fast_ldsm(uint32_t r[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
    (void)p; r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}
/* A pair's row of `x` (`side` 0) or of `out` (`side` 1): with no list, pair `p` is row `p` of both. */
static __device__ __forceinline__ uint64_t nvidia_cuda12__zzprivate_fast_row(const nvidia_cuda12__fast_job* j, uint64_t i, uint64_t p, uint32_t side) {
    return j->rows ? (uint64_t)j->rows[2u * (j->pairs_at[i] + p) + side] : p;
}
/* A row's scale, the half at `lut + 2r`; 1 for a matrix of halves. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_fast_scale(const nvidia_cuda12__fast_job* j, uint64_t i, uint64_t r) {
    if (j->d == 16u) return 1.0f;
    const uint8_t* lut = (const uint8_t*)(uintptr_t)j->luts[i];
    return nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8)));
}
/* A finished sum: into `out` as a half, or weighted into `acc`. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_fast_put(const nvidia_cuda12__fast_job* j, uint64_t i, uint64_t p, uint64_t r, float v) {
    const uint64_t at = nvidia_cuda12__zzprivate_fast_row(j, i, p, 1u) * j->out_rows[i] + r;
    if (j->out) (j->out + j->out_at[i])[at] = nn_base__half__from_float(v, j->over);
    else j->acc[at] += v * nn__silicon__half_to_float(j->w[nvidia_cuda12__zzprivate_fast_row(j, i, p, 0u)]);
}

/* One slice's copies by `cp.async`, from column `k0`: the lane's pieces of `x` into `bs`, and of a matrix of halves into `as`
 * (a piece past the pairs or the rows, zeros). */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_fast_copy(uint32_t QB, uint32_t QA, uint16_t* bs, uint16_t* as,
                                                                          const uint16_t* const* xsrc, const uint32_t* xat, const bool* xhas,
                                                                          const bool* xin, const uint16_t* const* asrc, const uint32_t* aat,
                                                                          const bool* ahas, const bool* ain, uint64_t k0) {
#pragma unroll
    for (uint32_t q = 0u; q < QB; ++q)
        if (xhas[q]) nvidia_cuda12__zzpackage_copy16(bs + xat[q], xsrc[q] + (xin[q] ? k0 : 0u), xin[q]);
#pragma unroll
    for (uint32_t q = 0u; q < QA; ++q)
        if (ahas[q]) nvidia_cuda12__zzpackage_copy16(as + aat[q], asrc[q] + (ain[q] ? k0 : 0u), ain[q]);
}
/* A lane's sixteen codes of one slice from `src` (its row's, at the slice's columns `16 · (e % 2) ..`; null past the matrix:
 * zeros). */
static __device__ __forceinline__ uint4 nvidia_cuda12__zzprivate_fast_codes(uint32_t D, const uint8_t* src) {
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (src) {
        if (D == 8u) raw = *(const uint4*)(const void*)src;
        else { const uint2 v = *(const uint2*)(const void*)src; raw.x = v.x; raw.y = v.y; }
    }
    return raw;
}
/* Those sixteen codes as halves, into the staged slice: two 16-byte pieces. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_fast_decode(uint32_t D, uint4 raw, uint32_t e, uint16_t* as, const uint16_t* lev8,
                                                                            const uint32_t tl[4], const uint32_t th[4]) {
    const uint32_t row = e / 2u, h = e % 2u;
    uint32_t o[8];
    if (D == 8u) {
        const uint32_t w[4] = { raw.x, raw.y, raw.z, raw.w };
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            o[2u * q]      = (uint32_t)lev8[w[q] & 0xFFu] | ((uint32_t)lev8[(w[q] >> 8) & 0xFFu] << 16);
            o[2u * q + 1u] = (uint32_t)lev8[(w[q] >> 16) & 0xFFu] | ((uint32_t)lev8[w[q] >> 24] << 16);
        }
    } else {
        nvidia_cuda12__zzpackage_levels4_pairs(raw.x, tl, th, o);
        nvidia_cuda12__zzpackage_levels4_pairs(raw.y, tl, th, o + 4);
    }
    *(uint4*)(void*)(as + nvidia_cuda12__zzprivate_fast_at(row, 2u * h))      = make_uint4(o[0], o[1], o[2], o[3]);
    *(uint4*)(void*)(as + nvidia_cuda12__zzprivate_fast_at(row, 2u * h + 1u)) = make_uint4(o[4], o[5], o[6], o[7]);
}

/* ⭐ THE TILE: `WM × WN` warps, each `MI · 16` rows by `NI · 8` pairs; `D` the width (4, 8 or 16 bits) of every matrix of the
 * launch. A block walks the tiles of every part: part `s` of tile `t` is block number `s · tiles + t`. A lane's rows — of `x`,
 * of a matrix of halves, of codes — are found once a tile, their addresses at column 0 kept in registers for every slice. */
template <uint32_t D, uint32_t WM, uint32_t WN, uint32_t MI, uint32_t NI, uint32_t MINB>
static __global__ NVIDIA_CUDA12__ZZPRIVATE_FAST_BOUNDS void nvidia_cuda12__zzprivate_fast_tile(nvidia_cuda12__fast_job j) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint32_t T = WM * WN * 32u, BM = WM * MI * 16u, BN = WN * NI * 8u, BK = NVIDIA_CUDA12__ZZPRIVATE_FAST_BK;
    constexpr uint32_t ST = NVIDIA_CUDA12__ZZPRIVATE_FAST_ST, AST = D == 16u ? ST : 2u, IT = (BM * 2u) / T;
    constexpr uint32_t QB = (BN * 4u + T - 1u) / T, QA = D == 16u ? (BM * 4u + T - 1u) / T : 1u;
    __shared__ __align__(128) uint16_t as[AST][BM * BK];
    __shared__ __align__(128) uint16_t bs[ST][BN * BK];
    __shared__ uint16_t lev8[D == 8u ? 256u : 1u];
    const uint32_t tid = (uint32_t)nn__silicon__lane(), lane = tid % 32u, warp = tid / 32u, wm = warp / WN, wn = warp % WN;
    uint32_t tl[4], th[4];
    if (D == 4u) nvidia_cuda12__zzpackage_levels4(tl, th);
    if (D == 8u) for (uint32_t e = tid; e < 256u; e += T) lev8[e] = nn_base__turboquant__levels(8u)[e];
    __syncthreads();
    const uint64_t K = j.cols, nk = K / BK, tiles = j.first[j.count];
    for (uint64_t b = nn__silicon__block(); b < tiles * j.splits; b += nn__silicon__blocks()) {
        const uint64_t s = b / tiles, t = b % tiles;
        uint64_t i = 0u;
        while (t >= j.first[i + 1u]) ++i;
        const uint64_t R = j.out_rows[i], P = j.pairs[i], local = t - j.first[i];
        uint64_t at = 0u, band = 0u;
        nvidia_cuda12__zzpackage_tile_at(local, j.tn[i], (R + BM - 1u) / BM, j.group, &at, &band);
        const uint64_t r0 = band * BM, p0 = at * BN;
        const uint32_t* prs = j.rows ? j.rows + 2u * j.pairs_at[i] : 0;
        const uint8_t* cb = (const uint8_t*)(uintptr_t)j.codes[i];
        const uint64_t kb = s * j.per, ke = kb + j.per < nk ? kb + j.per : nk;
        const uint32_t n = ke > kb ? (uint32_t)(ke - kb) : 0u;
        /* the lane's pieces: `x`'s (and a matrix of halves') 16 bytes of a row, its codes' 16 codes of a row */
        const uint16_t* xsrc[QB]; uint32_t xat[QB]; bool xhas[QB], xin[QB];
#pragma unroll
        for (uint32_t q = 0u; q < QB; ++q) {
            const uint32_t e = tid + q * T, row = e / 4u, c = e % 4u;
            xhas[q] = e < BN * 4u; xin[q] = xhas[q] && p0 + row < P; xat[q] = nvidia_cuda12__zzprivate_fast_at(row, c);
            xsrc[q] = xin[q] ? j.x + (prs ? (uint64_t)prs[2u * (p0 + row)] : p0 + row) * K + 8u * c : j.x;
        }
        const uint16_t* asrc[QA]; uint32_t aat[QA]; bool ahas[QA], ain[QA];
#pragma unroll
        for (uint32_t q = 0u; q < QA; ++q) {
            const uint32_t e = tid + q * T, row = e / 4u, c = e % 4u;
            ahas[q] = D == 16u && e < BM * 4u; ain[q] = ahas[q] && r0 + row < R; aat[q] = nvidia_cuda12__zzprivate_fast_at(row, c);
            asrc[q] = ain[q] ? (const uint16_t*)(const void*)cb + (r0 + row) * K + 8u * c : (const uint16_t*)(const void*)cb;
        }
        const uint8_t* csrc[IT];
#pragma unroll
        for (uint32_t q = 0u; q < IT; ++q) {
            const uint32_t e = tid + q * T, row = e / 2u, h = e % 2u;
            csrc[q] = D != 16u && r0 + row < R ? cb + (r0 + row) * (K * D / 8u) + 16u * h * D / 8u : 0;
        }
        float acc[MI][NI][4];
#pragma unroll
        for (uint32_t a = 0u; a < MI; ++a)
#pragma unroll
            for (uint32_t c = 0u; c < NI; ++c) acc[a][c][0] = acc[a][c][1] = acc[a][c][2] = acc[a][c][3] = 0.0f;
#pragma unroll
        for (uint32_t st = 0u; st + 1u < ST; ++st) {
            if (st < n) nvidia_cuda12__zzprivate_fast_copy(QB, QA, bs[st], as[st % AST], xsrc, xat, xhas, xin, asrc, aat, ahas, ain, (kb + st) * BK);
            nvidia_cuda12__zzpackage_copies_issued();
        }
        uint4 now[IT], next[IT];
#pragma unroll
        for (uint32_t q = 0u; q < IT; ++q) {
            now[q] = nvidia_cuda12__zzprivate_fast_codes(D, n > 0u && csrc[q] ? csrc[q] + kb * BK * D / 8u : 0);
            next[q] = nvidia_cuda12__zzprivate_fast_codes(D, n > 1u && csrc[q] ? csrc[q] + (kb + 1u) * BK * D / 8u : 0);
        }
        for (uint32_t kt = 0u; kt < n; ++kt) {
            const uint32_t ab = D == 16u ? kt % ST : kt % 2u;
            if (D != 16u) {
                /* this slice's codes decoded; the slice after next's loaded while this one is multiplied */
#pragma unroll
                for (uint32_t q = 0u; q < IT; ++q) {
                    nvidia_cuda12__zzprivate_fast_decode(D, now[q], tid + q * T, as[ab], lev8, tl, th);
                    now[q] = next[q];
                    if (kt + 2u < n && csrc[q]) next[q] = nvidia_cuda12__zzprivate_fast_codes(D, csrc[q] + (kb + kt + 2u) * BK * D / 8u);
                }
            }
            nvidia_cuda12__zzpackage_copies_landed(1u);
            __syncthreads();
            if (kt + ST - 1u < n)
                nvidia_cuda12__zzprivate_fast_copy(QB, QA, bs[(kt + ST - 1u) % ST], as[(kt + ST - 1u) % AST], xsrc, xat, xhas, xin, asrc, aat, ahas,
                                                   ain, (kb + kt + ST - 1u) * BK);
            nvidia_cuda12__zzpackage_copies_issued();
            const uint16_t* a_s = as[ab];
            const uint16_t* b_s = bs[kt % ST];
#pragma unroll
            for (uint32_t kk = 0u; kk < 2u; ++kk) {
                uint32_t af[MI][4], bf[NI][2];
#pragma unroll
                for (uint32_t mi = 0u; mi < MI; ++mi)
                    nvidia_cuda12__zzprivate_fast_ldsm(af[mi], a_s + nvidia_cuda12__zzprivate_fast_at(wm * MI * 16u + mi * 16u + lane % 16u, 2u * kk + lane / 16u));
#pragma unroll
                for (uint32_t nj = 0u; nj < NI / 2u; ++nj) {
                    uint32_t r[4];
                    nvidia_cuda12__zzprivate_fast_ldsm(r, b_s + nvidia_cuda12__zzprivate_fast_at(wn * NI * 8u + nj * 16u + (lane / 16u) * 8u + lane % 8u,
                                                                                                2u * kk + (lane / 8u) % 2u));
                    bf[2u * nj][0] = r[0]; bf[2u * nj][1] = r[1]; bf[2u * nj + 1u][0] = r[2]; bf[2u * nj + 1u][1] = r[3];
                }
#pragma unroll
                for (uint32_t mi = 0u; mi < MI; ++mi)
#pragma unroll
                    for (uint32_t ni = 0u; ni < NI; ++ni)
                        nvidia_cuda12__zzpackage_mma(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
            }
        }
        __syncthreads();      /* every warp past its last slice before the next tile's first copies land */
        const uint32_t g = lane / 4u, tq = lane % 4u;
#pragma unroll
        for (uint32_t mi = 0u; mi < MI; ++mi)
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint64_t r = r0 + wm * MI * 16u + mi * 16u + g + 8u * h;
                if (r >= R) continue;
                const float scale = j.splits == 1u ? nvidia_cuda12__zzprivate_fast_scale(&j, i, r) : 1.0f;
#pragma unroll
                for (uint32_t ni = 0u; ni < NI; ++ni)
#pragma unroll
                    for (uint32_t e = 0u; e < 2u; ++e) {
                        const uint64_t p = p0 + wn * NI * 8u + ni * 8u + 2u * tq + e;
                        if (p >= P) continue;
                        const float v = acc[mi][ni][2u * h + e];
                        if (j.splits == 1u) nvidia_cuda12__zzprivate_fast_put(&j, i, p, r, v * scale);
                        else j.room[s * j.room_at[j.count] + j.room_at[i] + p * R + r] = v;
                    }
            }
    }
#endif
}
/* The parts' sums added in their order, part 0 first, then the row's scale: a lane an element of every matrix's output. */
static __global__ void nvidia_cuda12__zzprivate_fast_add(nvidia_cuda12__fast_job j) {
    const uint64_t all = j.room_at[j.count];
    for (uint64_t e = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); e < all;
         e += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        uint64_t i = 0u;
        while (e >= j.room_at[i + 1u]) ++i;
        float sum = j.room[e];
        for (uint64_t s = 1u; s < j.splits; ++s) sum = __fadd_rn(sum, j.room[s * all + e]);
        const uint64_t p = (e - j.room_at[i]) / j.out_rows[i], r = (e - j.room_at[i]) % j.out_rows[i];
        nvidia_cuda12__zzprivate_fast_put(&j, i, p, r, sum * nvidia_cuda12__zzprivate_fast_scale(&j, i, r));
    }
}

/* The card memory the parts' sums are kept in, a card's: grown as a call needs more, never shrunk, the card waited for
 *   before an old one is released, since a launch still queued may read it. A size the card refused is not asked for again,
 *   nor any larger: such a call is planned with no split. */
static float* nvidia_cuda12__zzprivate_fast_room(uint64_t floats) {
    static void* at[64];
    static uint64_t held[64], refused[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (held[dev] < floats) {
        if (refused[dev] != 0u && floats >= refused[dev]) return 0;
        if (at[dev]) { (void)sys_nvidia_cuda12__device__completed(); sys_nvidia_cuda12__memory__free(at[dev]); at[dev] = 0; held[dev] = 0u; }
        void* made = 0;
        if (sys_nvidia_cuda12__memory__allocate(&made, (size_t)floats * sizeof(float))) { at[dev] = made; held[dev] = floats; }
        else refused[dev] = floats;
    }
    return (float*)at[dev];
}
/* The card's multiprocessors, or 0 before `sm_80` (no `cp.async`, no `ldmatrix` of this form): asked once a device. */
static uint32_t nvidia_cuda12__zzprivate_fast_sms(void) {
    static int known[64], sms[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0u;
    if (!known[dev]) {
        int major = 0, count = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) major = 0;
        if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) count = 0;
        sms[dev] = major >= 8 ? count : 0;
        known[dev] = 1;
    }
    return (uint32_t)sms[dev];
}

/* ⭐ THE PLAN: of the seven tiles and the splits 1 … 16, the one whose estimated time is least — the card's multiprocessors
 *   each running their share of the blocks at the tile's rate, a slice at least 0.25 µs, never under the bytes read once at
 *   448 GB/s, and a split paying its floats written and read back and a launch (2 µs). The rates are each tile's own,
 *   TFLOP/s on the 36 multiprocessors of an RTX 5060 Ti at 1,057 pairs by 9,216 × 2,560: `MEASURED` precision, the
 *   microbench beside measurements/2026-12-20_fast_gemm_cuda_tile_precision.md (`mb/fgemm.cu`, `mb/rates.txt`); on another card
 *   only their ratios matter. The tile's number, BM × BN, its blocks a multiprocessor, then the rates at 4, 8 and 16 bits. */
#define NVIDIA_CUDA12__ZZPRIVATE_FAST_TILES 7u
static const uint32_t nvidia_cuda12__zzprivate_fast_shape[NVIDIA_CUDA12__ZZPRIVATE_FAST_TILES][3] = {
    {128u, 128u, 2u}, {128u, 64u, 2u}, {128u, 64u, 3u}, {64u, 32u, 4u}, {128u, 32u, 2u}, {64u, 16u, 4u}, {128u, 16u, 2u} };
static const double nvidia_cuda12__zzprivate_fast_rate[NVIDIA_CUDA12__ZZPRIVATE_FAST_TILES][3] = {
    {41.3, 40.6, 41.4}, {44.1, 42.5, 41.3}, {40.2, 41.8, 43.7}, {41.1, 30.2, 38.2}, {31.4, 27.3, 40.1}, {27.2, 16.6, 25.8}, {24.0, 16.5, 28.0} };
static void nvidia_cuda12__zzprivate_fast_plan(const nvidia_cuda12__fast_job* j, uint32_t sms, uint32_t* tile, uint32_t* splits) {
    static const uint32_t parts[8] = { 1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u };
    const uint64_t nk = j->cols / NVIDIA_CUDA12__ZZPRIVATE_FAST_BK;
    const uint32_t w = j->d == 4u ? 0u : j->d == 8u ? 1u : 2u;
    double bytes = 0.0, outs = 0.0, best = 1e300;
    for (uint64_t i = 0u; i < j->count; ++i) {
        bytes += (double)j->out_rows[i] * (double)j->cols * (double)j->d / 8.0 + (double)j->pairs[i] * (double)j->cols * 2.0;
        outs += (double)j->out_rows[i] * (double)j->pairs[i];
    }
    *tile = 1u; *splits = 1u;
    for (uint32_t c = 0u; c < NVIDIA_CUDA12__ZZPRIVATE_FAST_TILES; ++c) {
        const uint64_t BM = nvidia_cuda12__zzprivate_fast_shape[c][0], BN = nvidia_cuda12__zzprivate_fast_shape[c][1];
        const uint64_t occ = nvidia_cuda12__zzprivate_fast_shape[c][2];
        const double rate = nvidia_cuda12__zzprivate_fast_rate[c][w] * 1e6 / 36.0;      /* FLOP a µs, a multiprocessor */
        uint64_t tiles = 0u;
        for (uint64_t i = 0u; i < j->count; ++i) tiles += ((j->out_rows[i] + BM - 1u) / BM) * ((j->pairs[i] + BN - 1u) / BN);
        for (uint32_t q = 0u; q < 8u; ++q) {
            const uint64_t S = parts[q], per = (nk + S - 1u) / S;
            if (S > 1u && per < 4u) continue;
            const uint64_t blocks = tiles * S, nb = (blocks + sms - 1u) / sms;
            double est = (double)nb * 2.0 * (double)(BM * BN * per * NVIDIA_CUDA12__ZZPRIVATE_FAST_BK) / rate;
            const double slices = (double)((nb + occ - 1u) / occ) * (double)per * 0.25;
            if (est < slices) est = slices;
            if (est < bytes / 448e3) est = bytes / 448e3;
            if (S > 1u) est += (double)(S + 1u) * outs * 4.0 / 448e3 + 2.0;
            if (est < best) { best = est; *tile = c + 1u; *splits = (uint32_t)S; }
        }
    }
}
/* One launch of tile `c` at width `D`. */
#define NVIDIA_CUDA12__ZZPRIVATE_FAST_KERNEL(D) \
    (c == 1u ? (const void*)nvidia_cuda12__zzprivate_fast_tile<D, 2u, 4u, 4u, 4u, 2u> : c == 2u ? (const void*)nvidia_cuda12__zzprivate_fast_tile<D, 4u, 2u, 2u, 4u, 2u> \
   : c == 3u ? (const void*)nvidia_cuda12__zzprivate_fast_tile<D, 2u, 2u, 4u, 4u, 3u> : c == 4u ? (const void*)nvidia_cuda12__zzprivate_fast_tile<D, 2u, 2u, 2u, 2u, 4u> \
   : c == 5u ? (const void*)nvidia_cuda12__zzprivate_fast_tile<D, 4u, 2u, 2u, 2u, 2u> : c == 6u ? (const void*)nvidia_cuda12__zzprivate_fast_tile<D, 4u, 1u, 1u, 2u, 4u> \
   : (const void*)nvidia_cuda12__zzprivate_fast_tile<D, 8u, 1u, 1u, 2u, 2u>)
static const uint32_t nvidia_cuda12__zzprivate_fast_threads[NVIDIA_CUDA12__ZZPRIVATE_FAST_TILES] = { 256u, 256u, 128u, 128u, 256u, 128u, 256u };

/* A fast job for `count` matrices of one width — every one 4 or 8 bits, or 16, its codes on 16 bytes (8 at 4 bits), the
 * columns a whole number of 32 and `x` on 16 bytes — planned and launched; false, and nothing launched, when a call does not
 * fit, for the caller's fallback. */
static inline bool nvidia_cuda12__zzprivate_fast(nvidia_cuda12__fast_job* j) {
    const uint32_t sms = nvidia_cuda12__zzprivate_fast_sms();
    if (sms == 0u || j->count == 0u || j->count > NN__EXPERT_GROUPS__MAX || j->cols == 0u || j->cols % NVIDIA_CUDA12__ZZPRIVATE_FAST_BK != 0u
     || ((uint64_t)(uintptr_t)j->x) % 16u != 0u || (j->d != 4u && j->d != 8u && j->d != 16u)) return false;
    const uint64_t align = j->d == 4u ? 8u : 16u;
    for (uint64_t i = 0u; i < j->count; ++i)
        if (j->out_rows[i] == 0u || ((uint64_t)(uintptr_t)j->codes[i]) % align != 0u) return false;
    uint32_t c = 1u, S = 1u;
    nvidia_cuda12__zzprivate_fast_plan(j, sms, &c, &S);
    const uint64_t BM = nvidia_cuda12__zzprivate_fast_shape[c - 1u][0], BN = nvidia_cuda12__zzprivate_fast_shape[c - 1u][1];
    j->first[0] = 0u; j->room_at[0] = 0u;
    for (uint64_t i = 0u; i < j->count; ++i) {
        j->tn[i] = (j->pairs[i] + BN - 1u) / BN;
        j->first[i + 1u] = j->first[i] + ((j->out_rows[i] + BM - 1u) / BM) * j->tn[i];
        j->room_at[i + 1u] = j->room_at[i] + j->out_rows[i] * j->pairs[i];
    }
    if (j->first[j->count] == 0u) return true;
    j->room = 0;
    if (S > 1u) {
        j->room = nvidia_cuda12__zzprivate_fast_room(S * j->room_at[j->count]);
        if (!j->room) S = 1u;
    }
    j->splits = S;
    j->per = (j->cols / NVIDIA_CUDA12__ZZPRIVATE_FAST_BK + S - 1u) / S;
    uint64_t bands = 0u, pairs = 0u;
    for (uint64_t i = 0u; i < j->count; ++i) {
        if ((j->out_rows[i] + BM - 1u) / BM > bands) bands = (j->out_rows[i] + BM - 1u) / BM;
        pairs += j->pairs[i];
    }
    j->group = nvidia_cuda12__zzpackage_tile_group(pairs * j->cols * 2u, bands);
    const uint64_t blocks = j->first[j->count] * S;
    void* args[] = { j };
    const size_t sizes[] = { sizeof *j };
    const void* kernel = j->d == 4u ? NVIDIA_CUDA12__ZZPRIVATE_FAST_KERNEL(4u) : j->d == 8u ? NVIDIA_CUDA12__ZZPRIVATE_FAST_KERNEL(8u)
                                                                          : NVIDIA_CUDA12__ZZPRIVATE_FAST_KERNEL(16u);
    nn__silicon__launch(kernel, "nvidia_cuda12__zzprivate_fast_tile", blocks < NN__KERNELS__BLOCKS_MAX ? (uint32_t)blocks : NN__KERNELS__BLOCKS_MAX,
                        nvidia_cuda12__zzprivate_fast_threads[c - 1u], args, sizes, 1u);
    if (S > 1u) {
        const uint64_t lanes = j->room_at[j->count], add = (lanes + 255u) / 256u;
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_fast_add, "nvidia_cuda12__zzprivate_fast_add",
                            add < NN__KERNELS__BLOCKS_MAX ? (uint32_t)add : NN__KERNELS__BLOCKS_MAX, 256u, args, sizes, 1u);
    }
    return true;
}
/* One matrix's call as a fast job: the rows the room holds, as the generic body bounds them. */
static inline bool nvidia_cuda12__zzprivate_fast_one(uint16_t* out, float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                     uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                     uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = columns * d / 8u;
    if (count == 0u || row_bytes == 0u || out_rows > weights_room / row_bytes || (d != 16u && out_rows > scales_room / 2u)) return false;
    nvidia_cuda12__fast_job j = {};
    j.codes[0] = (uint64_t)(uintptr_t)weights; j.luts[0] = (uint64_t)(uintptr_t)scales; j.out_rows[0] = out_rows;
    j.out_at[0] = 0u; j.pairs_at[0] = 0u; j.pairs[0] = count; j.count = 1u; j.cols = columns; j.d = d;
    j.out = out; j.acc = acc; j.x = values; j.rows = rows; j.w = weight; j.over = overflowed;
    return nvidia_cuda12__zzprivate_fast(&j);
}

/* The fast doors: the fast tile where the call fits it, else the tiles above (the same contract: `mma.sync`'s order, the
 * scale after the sum, one block a tile), else nn's fast body. The halves' form has no list of pairs: row `i` of `a` against
 * every row of `b`, written to row `i` of `out`. */
static void nn_nvidia_cuda12__matrix__matrix_multiply_fast_fp16_fp16_fp16(uint16_t* out, const uint16_t* a, const uint16_t* b, uint64_t rows,
                                                                          uint64_t columns, uint64_t inner, unsigned int* overflowed) {
    if (rows == 0u || columns == 0u || inner == 0u) {
        nn_base__matrix__matrix_multiply_fast_fp16_fp16_fp16(out, a, b, rows, columns, inner, overflowed);
        return;
    }
    nvidia_cuda12__fast_job f = {};
    f.codes[0] = (uint64_t)(uintptr_t)b; f.out_rows[0] = columns; f.pairs[0] = rows; f.count = 1u; f.cols = inner; f.d = 16u;
    f.out = out; f.x = a; f.rows = 0; f.over = overflowed;
    if (nvidia_cuda12__zzprivate_fast(&f)) return;
    nvidia_cuda12__tile_job j = {};
    j.codes[0] = (uint64_t)(uintptr_t)b; j.out_rows[0] = columns; j.d[0] = 16u; j.pairs[0] = rows; j.count = 1u; j.cols = inner;
    j.out = out; j.x = a; j.rows = 0; j.over = overflowed;
    if (!nvidia_cuda12__zzprivate_tiles(&j))
        nn_base__matrix__matrix_multiply_fast_fp16_fp16_fp16(out, a, b, rows, columns, inner, overflowed);
}
static void nn_nvidia_cuda12__matrix__matrix_multiply_fast_tq8_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                          const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                          const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns,
                                                                          unsigned int* overflowed) {
    if (nvidia_cuda12__zzprivate_fast_one(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, 8u, out_rows, columns, overflowed)) return;
    if (!nvidia_cuda12__zzprivate_tiles_one(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, 8u, out_rows, columns, overflowed))
        nn_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
}
static void nn_nvidia_cuda12__matrix__matrix_multiply_fast_tq4_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                          const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                          const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns,
                                                                          unsigned int* overflowed) {
    if (nvidia_cuda12__zzprivate_fast_one(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, 4u, out_rows, columns, overflowed)) return;
    if (!nvidia_cuda12__zzprivate_tiles_one(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, 4u, out_rows, columns, overflowed))
        nn_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
}
static void nn_nvidia_cuda12__expert__rows_sum_fast_tq8(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                        uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                        uint64_t count, uint64_t out_rows, uint64_t columns) {
    if (nvidia_cuda12__zzprivate_fast_one(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 8u, out_rows, columns, 0)) return;
    if (!nvidia_cuda12__zzprivate_tiles_one(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 8u, out_rows, columns, 0))
        nn_base__expert__rows_sum_fast_tq8(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}
static void nn_nvidia_cuda12__expert__rows_sum_fast_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                        uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                        uint64_t count, uint64_t out_rows, uint64_t columns) {
    if (nvidia_cuda12__zzprivate_fast_one(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 4u, out_rows, columns, 0)) return;
    if (!nvidia_cuda12__zzprivate_tiles_one(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 4u, out_rows, columns, 0))
        nn_base__expert__rows_sum_fast_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}
/* A routed layer's groups at once: each width's groups one fast job; a group at another width writes nothing, as nn's fast
 * body has it. Where a width's groups do not fit the fast tile, the whole call goes to the tiles above, or to nn's body. */
static void nn_nvidia_cuda12__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                                       const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    nvidia_cuda12__fast_job f[2] = {};
    bool fit = true;
    for (uint32_t w = 0u; w < 2u; ++w) {
        const uint64_t D = w == 0u ? 4u : 8u;
        for (uint64_t i = 0u; i < gate.count && i < NN__EXPERT_GROUPS__MAX; ++i) {
            if (gate.d[i] != D) continue;
            const uint64_t k = f[w].count++;
            f[w].codes[k] = gate.codes[i]; f[w].luts[k] = gate.luts[i]; f[w].out_rows[k] = gate.out_rows[i];
            f[w].out_at[k] = gate.out_at[i]; f[w].pairs_at[k] = gate.pairs_at[i]; f[w].pairs[k] = gate.pairs[i];
        }
        f[w].cols = columns; f[w].d = D; f[w].out = out; f[w].x = values; f[w].rows = rows; f[w].over = overflowed;
        /* a width's fit is asked before anything is launched: a call goes whole to one path */
        fit = fit && (f[w].count == 0u || (nvidia_cuda12__zzprivate_fast_sms() != 0u && columns % NVIDIA_CUDA12__ZZPRIVATE_FAST_BK == 0u
                                           && ((uint64_t)(uintptr_t)values) % 16u == 0u));
        for (uint64_t k = 0u; k < f[w].count; ++k)
            fit = fit && f[w].out_rows[k] != 0u && f[w].codes[k] % (D == 4u ? 8u : 16u) == 0u;
    }
    if (fit && f[0].count + f[1].count > 0u) {
        for (uint32_t w = 0u; w < 2u; ++w) if (f[w].count) (void)nvidia_cuda12__zzprivate_fast(&f[w]);
        return;
    }
    nvidia_cuda12__tile_job j = {};
    for (uint64_t i = 0u; i < gate.count && i < NN__EXPERT_GROUPS__MAX; ++i) {
        if (gate.d[i] != 4u && gate.d[i] != 8u) continue;
        const uint64_t k = j.count++;
        j.codes[k] = gate.codes[i]; j.luts[k] = gate.luts[i]; j.out_rows[k] = gate.out_rows[i]; j.d[k] = gate.d[i];
        j.out_at[k] = gate.out_at[i]; j.pairs_at[k] = gate.pairs_at[i]; j.pairs[k] = gate.pairs[i];
    }
    j.cols = columns; j.out = out; j.acc = 0; j.x = values; j.rows = rows; j.w = 0; j.over = overflowed;
    if (j.count == 0u || nvidia_cuda12__zzprivate_tiles(&j)) return;
    nn_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
}
/* How the coded prompt GEMMs below are answered: 0 this family's tiles (what ships), 1 the fast doors above, 2 nn's bodies
 * in nn's order. Only an internal switch chooses another. */
static int nvidia_cuda12__zzprivate_gemm_arm(void) {
    static int arm = 0;
    return arm;
}

static void nn_nvidia_cuda12__expert__rows(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t d, uint64_t out_rows,
                                                uint64_t columns, unsigned int* overflowed) {
    const int arm = nvidia_cuda12__zzprivate_gemm_arm();
    if (arm == 1 && (d == 8u || d == 4u)) {
        (d == 8u ? nn_nvidia_cuda12__matrix__matrix_multiply_fast_tq8_tqfp16_fp16 : nn_nvidia_cuda12__matrix__matrix_multiply_fast_tq4_tqfp16_fp16)(
            out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
        return;
    }
    if (arm != 2 && nvidia_cuda12__zzprivate_tiles_one(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, d, out_rows, columns, overflowed)) return;
    nn_base__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, d, out_rows, columns, overflowed);
}

static void nn_nvidia_cuda12__expert__rows_sum(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                    uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                    uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns) {
    const int arm = nvidia_cuda12__zzprivate_gemm_arm();
    if (arm == 1 && (d == 8u || d == 4u)) {
        (d == 8u ? nn_nvidia_cuda12__expert__rows_sum_fast_tq8 : nn_nvidia_cuda12__expert__rows_sum_fast_tq4)(acc, weights, weights_room, scales, scales_room,
                                                                                                         values, rows, weight, count, out_rows, columns);
        return;
    }
    if (arm != 2 && nvidia_cuda12__zzprivate_tiles_one(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns, 0)) return;
    nn_base__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns);
}

static void nn_nvidia_cuda12__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows,
                                                  uint64_t columns, unsigned int* overflowed) {
    const int arm = nvidia_cuda12__zzprivate_gemm_arm();
    bool coded = gate.count > 0u;
    for (uint64_t i = 0u; i < gate.count && i < NN__EXPERT_GROUPS__MAX; ++i) coded = coded && (gate.d[i] == 4u || gate.d[i] == 8u);
    if (arm == 1 && coded) {
        nn_nvidia_cuda12__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
        return;
    }
    if (arm == 2) {
        nn_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
        return;
    }
    nvidia_cuda12__tile_job j = {};
    for (uint64_t i = 0u; i < gate.count && i < NN__EXPERT_GROUPS__MAX; ++i) {
        j.codes[i] = gate.codes[i]; j.luts[i] = gate.luts[i]; j.out_rows[i] = gate.out_rows[i]; j.d[i] = gate.d[i];
        j.out_at[i] = gate.out_at[i]; j.pairs_at[i] = gate.pairs_at[i]; j.pairs[i] = gate.pairs[i];
    }
    j.count = gate.count; j.cols = columns; j.out = out; j.acc = 0; j.x = values; j.rows = rows; j.w = 0; j.over = overflowed;
    if (nvidia_cuda12__zzprivate_tiles(&j)) return;
    nn_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
}

/* ⭐ A CHUNK'S ROWS ROUNDED, EACH PICK'S SUM ADDED IN ITS ORDER — nn's `nn__expert__rows_reduce`: `out[t][c] = residual[t][c] +
 *   Σ_j acc[t][j][c]`, the `k` picks added in their order into a sum from nought, the residual then added and rounded to a
 *   half once, `acc` left at nought. nn's body gives an element a lane and finds its row and column by a 64-bit division,
 *   a pick's float at a time. Here a block takes a row and a lane four columns: each pick's four floats read and zeroed
 *   sixteen bytes at a time, the `k` loads of a lane in flight together, each column summed exactly as nn's body sums it.
 *   Columns a whole number of 4 and `acc` on sixteen bytes, `out` and `residual` on eight; anything else is nn's. */
#define NVIDIA_CUDA12__ZZPRIVATE_REDUCE_PICKS 16u     /* picks read together; more are taken sixteen at a time */
static __global__ void nvidia_cuda12__zzprivate_rows_reduce(uint16_t* out, float4* acc, const uint16_t* residual, uint64_t length,
                                                            uint32_t key, uint32_t c4, unsigned int* overflowed) {
    for (uint64_t t = nn__silicon__block(); t < length; t += nn__silicon__blocks()) {
        float4* at = acc + t * key * c4;
        for (uint32_t c = (uint32_t)nn__silicon__lane(); c < c4; c += (uint32_t)nn__silicon__lanes()) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t j0 = 0u; j0 < key; j0 += NVIDIA_CUDA12__ZZPRIVATE_REDUCE_PICKS) {
                /* up to sixteen picks' floats read before any is zeroed — a store between them would hold each read back */
                float4 a[NVIDIA_CUDA12__ZZPRIVATE_REDUCE_PICKS];
                const uint32_t m = key - j0 < NVIDIA_CUDA12__ZZPRIVATE_REDUCE_PICKS ? key - j0 : NVIDIA_CUDA12__ZZPRIVATE_REDUCE_PICKS;
#pragma unroll
                for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_REDUCE_PICKS; ++j) if (j < m) a[j] = at[(uint64_t)(j0 + j) * c4 + c];
#pragma unroll
                for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_REDUCE_PICKS; ++j)
                    if (j < m) { s0 += a[j].x; s1 += a[j].y; s2 += a[j].z; s3 += a[j].w; }
#pragma unroll
                for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_REDUCE_PICKS; ++j)
                    if (j < m) at[(uint64_t)(j0 + j) * c4 + c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            const uint64_t i = t * 4u * c4 + 4u * c;
            const uint2 r = *(const uint2*)(const void*)(residual + i);
            uint2 o;
            o.x = (uint32_t)nn_base__half__from_float(nn__silicon__half_to_float((uint16_t)(r.x & 0xFFFFu)) + s0, overflowed)
                | ((uint32_t)nn_base__half__from_float(nn__silicon__half_to_float((uint16_t)(r.x >> 16)) + s1, overflowed) << 16);
            o.y = (uint32_t)nn_base__half__from_float(nn__silicon__half_to_float((uint16_t)(r.y & 0xFFFFu)) + s2, overflowed)
                | ((uint32_t)nn_base__half__from_float(nn__silicon__half_to_float((uint16_t)(r.y >> 16)) + s3, overflowed) << 16);
            *(uint2*)(void*)(out + i) = o;
        }
    }
}
static void nn_nvidia_cuda12__expert__rows_reduce(uint16_t* out, float* acc, const uint16_t* residual, uint64_t length, uint64_t key,
                                                       uint64_t columns, unsigned int* overflowed) {
    if (length == 0u || key == 0u || columns == 0u || columns % 4u != 0u || columns / 4u > 0xFFFFFFFFull || key > 0xFFFFFFFFull
     || ((uint64_t)(uintptr_t)acc) % 16u != 0u || ((uint64_t)(uintptr_t)out) % 8u != 0u || ((uint64_t)(uintptr_t)residual) % 8u != 0u) {
        nn_base__expert__rows_reduce(out, acc, residual, length, key, columns, overflowed);
        return;
    }
    float4* a4 = (float4*)(void*)acc;
    uint32_t k32 = (uint32_t)key, c4 = (uint32_t)(columns / 4u);
    const uint32_t blocks = length < NN__KERNELS__BLOCKS_MAX ? (uint32_t)length : NN__KERNELS__BLOCKS_MAX;
    const uint32_t lanes = c4 >= 256u ? 256u : c4 > 128u ? 256u : c4 > 64u ? 128u : 64u;
    void* args[] = { &out, &a4, &residual, &length, &k32, &c4, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof a4, sizeof residual, sizeof length, sizeof k32, sizeof c4, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_rows_reduce, "nvidia_cuda12__zzprivate_rows_reduce", blocks, lanes, args,
                        sizes, 7u);
}

/* ⭐ THE EXPERT MATVEC IN HALVES, A WARP A DOT — nn's `nn__expert__multiply_fp16` and `_rows` (`out[t · rows + r] = W[r] ·
 *   x[t]`): each dot nn's lone lane's to the bit (units of two halves, unit u partial u mod 64, the chains from +0, the tree;
 *   ▶ `nvidia_cuda12__zzpackage_order_sum`), the warp's 32 lanes along the row where nn's body gives a dot one lane, so the
 *   row and the input are read 128 bytes a load. Neighbouring warps take neighbouring inputs against one row of `W`. */
#define NVIDIA_CUDA12__ZZPRIVATE_FP16_WARPS 8u
#define NVIDIA_CUDA12__ZZPRIVATE_FP16_BOUNDS __launch_bounds__(256)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_FP16_BOUNDS void nvidia_cuda12__zzprivate_multiply_fp16_rows(uint16_t* out, const uint16_t* weights,
                                                                                         const uint16_t* values, uint64_t rows,
                                                                                         uint64_t columns, uint64_t length,
                                                                                         unsigned int* overflowed) {
    const uint32_t WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP, WARPS = NVIDIA_CUDA12__ZZPRIVATE_FP16_WARPS;
    const uint64_t dots = rows * length;
    for (uint64_t d = (uint64_t)blockIdx.x * WARPS + threadIdx.x / WARP; d < dots; d += (uint64_t)gridDim.x * WARPS) {
        const uint64_t r = d / length, t = d - r * length;
        const float sum = nvidia_cuda12__zzpackage_order_sum<NVIDIA_CUDA12__ZZPACKAGE_ORDER_DOT, 0u>(weights + r * columns, 0,
                                                                                                     values + t * columns, 0, 0.0f, columns);
        if (threadIdx.x % WARP == 0u) out[t * rows + r] = nn_base__half__from_float(sum, overflowed);
    }
}
static void nvidia_cuda12__zzprivate_multiply_fp16_launch(uint16_t* out, const uint16_t* weights, const uint16_t* values, uint64_t rows,
                                                          uint64_t columns, uint64_t length, unsigned int* overflowed) {
    const uint64_t want = (rows * length + NVIDIA_CUDA12__ZZPRIVATE_FP16_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_FP16_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &weights, &values, &rows, &columns, &length, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof weights, sizeof values, sizeof rows, sizeof columns, sizeof length, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_multiply_fp16_rows, "nvidia_cuda12__zzprivate_multiply_fp16_rows", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_FP16_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 7u);
}
/* nn's order as P = 64 and no pairs rule it; anything else, or nothing to do, is nn's. */
static void nn_nvidia_cuda12__expert__multiply_fp16(uint16_t* out, const uint16_t* weights, const uint16_t* values, uint64_t rows,
                                                    uint64_t columns, unsigned int* overflowed) {
    if (NN__REDUCE__PARTIALS != 64ull || NN__REDUCE__PAIRS || rows == 0u || columns == 0u) {
        nn_base__expert__multiply_fp16(out, weights, values, rows, columns, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_multiply_fp16_launch(out, weights, values, rows, columns, 1u, overflowed);
}
static void nn_nvidia_cuda12__expert__multiply_fp16_rows(uint16_t* out, const uint16_t* weights, const uint16_t* values, uint64_t rows,
                                                         uint64_t columns, uint64_t length, unsigned int* overflowed) {
    if (NN__REDUCE__PARTIALS != 64ull || NN__REDUCE__PAIRS || rows == 0u || columns == 0u || length == 0u) {
        nn_base__expert__multiply_fp16_rows(out, weights, values, rows, columns, length, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_multiply_fp16_launch(out, weights, values, rows, columns, length, overflowed);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_EXPERT_CUH */
