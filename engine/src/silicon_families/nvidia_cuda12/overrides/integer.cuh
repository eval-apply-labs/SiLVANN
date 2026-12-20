#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_INTEGER_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_INTEGER_CUH
/* ══ THE ROUTED EXPERTS IN INTEGERS — nn's A doors at 4 bits, nvidia_cuda12 ═══════════════════════════════════════════
 * nn's A (src/docs/design/pending/integer_experts.md §1, nn's kernels.cuh "THE EXPERTS' PRODUCTS IN INTEGERS WHOLE"):
 *   · `x` with one scale a vector — `m` its largest magnitude, each value `x · (127 / m)` rounded half away from zero, an int8
 *   · a 4-bit code's level from nn's int8 table (`nn_base__turboquant__levels_int8`)
 *   · a row `Σ q · level` in int32 — an integer, so the same in any order: here four columns a `__dp4a`, a lane's columns
 *     and then the warp's lanes in whatever order the shuffles take
 *   · its float step the contract's three operations, the combined scale first: `c = m / 127`, `k = (c · s_r) · (1/127)`,
 *     `(float)sum · k`; the downs' weighted sum `acc + v · w_i` from 0 over the groups in their order (ascending expert
 *     index, as the routed path hands them), each product and add rounded by itself (nn's `nn_base__float__*`), the residual added
 *     once. Every float step here is an explicitly rounded operation (`__fmul_rn`, `__fdiv_rn`, `__fadd_rn`),
 *     so nvcc's contraction cannot fuse a multiply into the add after it, where nn's host body rounds the product
 *     (as the hyper-connection's post found, NN-268).
 * What is this family's own: a block stages its vectors once — their largest magnitudes, then their int8 values packed four
 *   to a word — and a byte of codes becomes its two columns' int8 levels through a 256-entry table in shared memory, so
 *   sixteen bytes of codes are eight `__dp4a` against eight staged words. The GEMVs give a warp a row at a time, a lane
 *   sixteen bytes of it at a time; the prompt's GEMM gives a warp a weight row and `P` staged vectors at once, each byte of
 *   codes turned into levels once for all `P`. 8 bits, and every shape these do not fit, are nn's body of the width. */

#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

#define NVIDIA_CUDA12__ZZPRIVATE_A_LANES 256u      /* lanes a block */
#define NVIDIA_CUDA12__ZZPRIVATE_A_BOUNDS __launch_bounds__(256)
#define NVIDIA_CUDA12__ZZPRIVATE_A_STAGED 16384u   /* the int8 values a block stages: 16 KB */
#define NVIDIA_CUDA12__ZZPRIVATE_A_VECTORS 12u     /* the vectors a block stages at most: a groups door's, or the GEMM's P */
#define NVIDIA_CUDA12__ZZPRIVATE_A_P 8u            /* the GEMM's vectors a block */

/* A row's scale, the half at `lut + 2r`, read a byte at a time as nn reads it. */
static __device__ __forceinline__ uint16_t nvidia_cuda12__zzprivate_a_scale(const uint8_t* lut, uint64_t r) {
    return (uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8));
}
/* nn's float step: the combined scale first, then one float times the integer. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_a_value(int32_t sum, float largest, uint16_t row_scale) {
    const float c = __fdiv_rn(largest, 127.0f);
    const float k = __fmul_rn(__fmul_rn(c, nn__silicon__half_to_float(row_scale)), __fdiv_rn(1.0f, 127.0f));
    return __fmul_rn(__int2float_rn(sum), k);
}
/* nn's quantising: the half times `127 / m`, rounded half away from zero. */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_a_quantise(uint16_t half, float inverse) {
    const float t = __fmul_rn(nn__silicon__half_to_float(half), inverse);
    const int32_t q = t >= 0.0f ? (int32_t)__fadd_rn(t, 0.5f) : -(int32_t)__fadd_rn(-t, 0.5f);
    return (uint32_t)(uint8_t)(int8_t)q;
}

/* ⭐ THE STAGING: `n` vectors of `columns` at `values` (vector `i` at `i · columns`, or at row `list[2i]` when a pairs list is
 *   given), each its largest magnitude into `largest[i]` and its int8 values into `qs` — vector `i`'s at `i · columns / 4`
 *   words, four columns a word, the first the low byte. Every lane of the block calls it; it waits for the block between the
 *   largest and the values, and once at the end (`STAGING`'s `a_stage`), so a block may stage again once every warp is
 *   past its last row: the values are written only after the first wait. */
static __device__ __noinline__ void nvidia_cuda12__zzprivate_a_stage(uint32_t* qs, float* largest, const uint16_t* values, const uint32_t* list,
                                                                     uint32_t n, uint64_t columns) {
    __shared__ uint32_t most[NVIDIA_CUDA12__ZZPRIVATE_A_VECTORS][NVIDIA_CUDA12__ZZPRIVATE_A_LANES / NVIDIA_CUDA12__ZZPACKAGE_WARP];
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes(), W = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint16_t* x = values + (list ? (uint64_t)list[2u * i] : (uint64_t)i) * columns;
        uint32_t mx = 0u;
        for (uint64_t c = lane; c < columns; c += lanes) {
            const uint32_t m = (uint32_t)x[c] & 0x7FFFu;
            if (m > mx && m < 0x7C00u) mx = m;                        /* infinities and NaNs are not a scale */
        }
#pragma unroll
        for (uint32_t w = 16u; w > 0u; w >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, mx, (int)w);
            mx = o > mx ? o : mx;
        }
        if (lane % W == 0u) most[i][lane / W] = mx;
    }
    __syncthreads();
    for (uint32_t i = lane; i < n; i += lanes) {
        uint32_t mx = 0u;
        for (uint32_t w = 0u; w < lanes / W; ++w) mx = most[i][w] > mx ? most[i][w] : mx;
        largest[i] = nn__silicon__half_to_float((uint16_t)mx);
    }
    __syncthreads();
    for (uint32_t i = 0u; i < n; ++i) {
        const uint16_t* x = values + (list ? (uint64_t)list[2u * i] : (uint64_t)i) * columns;
        const float inverse = largest[i] > 0.0f ? __fdiv_rn(127.0f, largest[i]) : 0.0f;
        uint32_t* q = qs + (uint64_t)i * (columns / 4u);
        for (uint64_t w = lane; w < columns / 4u; w += lanes)
            q[w] = nvidia_cuda12__zzprivate_a_quantise(x[4u * w], inverse) | (nvidia_cuda12__zzprivate_a_quantise(x[4u * w + 1u], inverse) << 8)
                 | (nvidia_cuda12__zzprivate_a_quantise(x[4u * w + 2u], inverse) << 16)
                 | (nvidia_cuda12__zzprivate_a_quantise(x[4u * w + 3u], inverse) << 24);
    }
    __syncthreads();
}

/* The 4-bit codes' level pairs: byte `b`'s two columns' int8 levels, its low nibble's the low byte. Filled before a block's
 *   first `a_stage`, whose waits make them every warp's. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_a_pairs_table(uint16_t* pairs) {
    const int8_t* lev = nn_base__turboquant__levels_int8(4u);
    for (uint32_t b = (uint32_t)nn__silicon__lane(); b < 256u; b += (uint32_t)nn__silicon__lanes())
        pairs[b] = (uint16_t)((uint32_t)(uint8_t)lev[b & 15u] | ((uint32_t)(uint8_t)lev[b >> 4] << 8));
}
/* Sixteen bytes of a row's codes — 32 columns, a byte's low nibble the even column — as eight words of int8 levels, four
 *   columns a word in the staged values' order. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_a_levels(uint32_t lv[8], uint4 c, const uint16_t* pairs) {
    const uint32_t w[4] = { c.x, c.y, c.z, c.w };
#pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        lv[2u * g] = (uint32_t)pairs[w[g] & 0xFFu] | ((uint32_t)pairs[(w[g] >> 8) & 0xFFu] << 16);
        lv[2u * g + 1u] = (uint32_t)pairs[(w[g] >> 16) & 0xFFu] | ((uint32_t)pairs[w[g] >> 24] << 16);
    }
}
/* Eight words of levels against eight staged words: their products' exact sum onto `acc`. */
static __device__ __forceinline__ int32_t nvidia_cuda12__zzprivate_a_dot(const uint32_t lv[8], const uint32_t* q, int32_t acc) {
    const uint4 q0 = *(const uint4*)(const void*)q, q1 = *(const uint4*)(const void*)(q + 4u);
    acc = __dp4a((int32_t)lv[0], (int32_t)q0.x, acc);
    acc = __dp4a((int32_t)lv[1], (int32_t)q0.y, acc);
    acc = __dp4a((int32_t)lv[2], (int32_t)q0.z, acc);
    acc = __dp4a((int32_t)lv[3], (int32_t)q0.w, acc);
    acc = __dp4a((int32_t)lv[4], (int32_t)q1.x, acc);
    acc = __dp4a((int32_t)lv[5], (int32_t)q1.y, acc);
    acc = __dp4a((int32_t)lv[6], (int32_t)q1.z, acc);
    return __dp4a((int32_t)lv[7], (int32_t)q1.w, acc);
}
/* A warp's lanes' integers summed: exact, so any order of the shuffles is nn's sum. */
static __device__ __forceinline__ int32_t nvidia_cuda12__zzprivate_a_warp_sum(int32_t v) {
#pragma unroll
    for (uint32_t w = 16u; w > 0u; w >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, (int)w);
    return v;
}
/* A row's integer: its `chunks` sixteen-byte runs over the warp's lanes, against the staged vector `q`. */
static __device__ __forceinline__ int32_t nvidia_cuda12__zzprivate_a_row(const uint4* row, uint64_t chunks, const uint32_t* q, const uint16_t* pairs,
                                                                         uint32_t l) {
    int32_t acc = 0;
    for (uint64_t k = l; k < chunks; k += NVIDIA_CUDA12__ZZPACKAGE_WARP) {
        uint32_t lv[8];
        nvidia_cuda12__zzprivate_a_levels(lv, __ldg(row + k), pairs);
        acc = nvidia_cuda12__zzprivate_a_dot(lv, q + 8u * k, acc);
    }
    return nvidia_cuda12__zzprivate_a_warp_sum(acc);
}

/* ⭐ A POSITION'S GATES AND UPS — every group's rows one list, a warp a row at a time, the block's one staged vector. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_A_BOUNDS void nvidia_cuda12__zzprivate_a_groups(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                         uint64_t columns, uint64_t total, unsigned int* overflowed) {
    __shared__ __align__(16) uint32_t qs[NVIDIA_CUDA12__ZZPRIVATE_A_STAGED / 4u];
    __shared__ uint16_t pairs[256];
    __shared__ float largest[1];
    nvidia_cuda12__zzprivate_a_pairs_table(pairs);
    nvidia_cuda12__zzprivate_a_stage(qs, largest, values, 0, 1u, columns);
    const uint32_t lane = (uint32_t)nn__silicon__lane(), W = NVIDIA_CUDA12__ZZPACKAGE_WARP, l = lane % W;
    const uint64_t warps = nn__silicon__lanes() / W, row_bytes = columns / 2u, chunks = row_bytes / 16u;
    const float m = largest[0];
    for (uint64_t r = (uint64_t)nn__silicon__block() * warps + lane / W; r < total; r += (uint64_t)nn__silicon__blocks() * warps) {
        uint64_t i = 0u, rr = r;
        while (rr >= gate.rows[i]) { rr -= gate.rows[i]; ++i; }
        const int32_t sum = nvidia_cuda12__zzprivate_a_row((const uint4*)(uintptr_t)(gate.codes[i] + rr * row_bytes), chunks, qs, pairs, l);
        if (l == 0u)
            out[gate.out_at[i] + rr] = nn_base__half__from_float(
                nvidia_cuda12__zzprivate_a_value(sum, m, nvidia_cuda12__zzprivate_a_scale((const uint8_t*)(uintptr_t)gate.luts[i], rr)), overflowed);
    }
}
/* ⭐ A POSITION'S DOWNS, WEIGHTED, ONTO THE RESIDUAL — each group its own staged vector, a warp a row: its lanes take the row's
 *   (group, sixteen-byte run) items in turn across every group at once — a short row (Qwen 4's 512 columns, sixteen runs)
 *   fills the warp, and every group's codes are asked for together — each item's integer added into its group's. Then each
 *   group's integer summed over the warp, and the float steps in the groups' order: `acc = fma(v_i, w_i, acc)` from 0,
 *   the residual added once, as nn's body. With `products`, each pick's `v_i` in its slot instead and its `w_i` beside
 *   the `slots` slots (`…_grouped_products_…`), summed later by `nn__expert__products_sum`. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_A_BOUNDS void nvidia_cuda12__zzprivate_a_groups_sum(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                             const uint16_t* weight, const uint16_t* residual,
                                                                                             uint64_t rows, uint64_t columns, unsigned int* overflowed,
                                                                                             float* products, uint64_t slots) {
    __shared__ __align__(16) uint32_t qs[NVIDIA_CUDA12__ZZPRIVATE_A_STAGED / 4u];
    __shared__ uint16_t pairs[256];
    __shared__ float largest[NVIDIA_CUDA12__ZZPRIVATE_A_VECTORS];
    const uint32_t n = (uint32_t)gate.count;
    nvidia_cuda12__zzprivate_a_pairs_table(pairs);
    nvidia_cuda12__zzprivate_a_stage(qs, largest, values, 0, n, columns);
    const uint32_t lane = (uint32_t)nn__silicon__lane(), W = NVIDIA_CUDA12__ZZPACKAGE_WARP, l = lane % W;
    const uint64_t warps = nn__silicon__lanes() / W, row_bytes = columns / 2u, chunks = row_bytes / 16u, items = (uint64_t)n * chunks;
    if (products && nn__silicon__block() == 0u && lane == 0u)
        for (uint32_t i = 0u; i < n; ++i) products[slots * rows + gate.out_at[i]] = nn__silicon__half_to_float(weight[gate.out_at[i]]);
    for (uint64_t r = (uint64_t)nn__silicon__block() * warps + lane / W; r < rows; r += (uint64_t)nn__silicon__blocks() * warps) {
        int32_t part[NVIDIA_CUDA12__ZZPRIVATE_A_VECTORS] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint64_t it = l; it < items; it += W) {
            const uint32_t i = (uint32_t)(it / chunks);
            const uint64_t k = it - (uint64_t)i * chunks;
            uint32_t lv[8];
            nvidia_cuda12__zzprivate_a_levels(lv, __ldg((const uint4*)(uintptr_t)(gate.codes[i] + r * row_bytes) + k), pairs);
            const int32_t d = nvidia_cuda12__zzprivate_a_dot(lv, qs + (uint64_t)i * (columns / 4u) + 8u * k, 0);
#pragma unroll
            for (uint32_t g = 0u; g < NVIDIA_CUDA12__ZZPRIVATE_A_VECTORS; ++g) part[g] += g == i ? d : 0;
        }
        float acc = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < NVIDIA_CUDA12__ZZPRIVATE_A_VECTORS; ++i) {
            if (i >= n) break;
            const int32_t sum = nvidia_cuda12__zzprivate_a_warp_sum(part[i]);
            const float v = nvidia_cuda12__zzprivate_a_value(sum, largest[i], nvidia_cuda12__zzprivate_a_scale((const uint8_t*)(uintptr_t)gate.luts[i], r));
            if (products) { if (l == 0u) products[gate.out_at[i] * rows + r] = v; }
            else acc = nn_base__float__multiply_add(v, nn__silicon__half_to_float(weight[gate.out_at[i]]), acc);
        }
        if (l == 0u && !products) out[r] = nn_base__half__from_float(__fadd_rn(nn__silicon__half_to_float(residual[r]), acc), overflowed);
    }
}

/* ⭐ A PROMPT'S ROWS — the expert-major GEMM's two A doors, one kernel: a block takes one group's tile of `P` pairs and a run of
 *   its weight rows; it stages the pairs' vectors, and each warp takes a weight row at a time, each sixteen bytes of its codes
 *   turned into levels once and dotted with all `P` vectors. The pairs' answers are nn's: `out` a half at its pair's out-row
 *   (`grouped_pairs`), or `acc = acc + v · weight[x row]` there, each rounded by itself (`rows_sum`). A row past the `held` rows adds nothing. */
template <bool SUM>
static __global__ NVIDIA_CUDA12__ZZPRIVATE_A_BOUNDS void nvidia_cuda12__zzprivate_a_pairs(uint16_t* out, float* sums, nn__expert_groups gate,
                                                                                        const uint16_t* values, const uint32_t* pairs_list,
                                                                                        const uint16_t* weight, uint64_t columns, uint64_t held,
                                                                                        uint64_t run, uint32_t P, uint64_t tiles_all,
                                                                                        unsigned int* overflowed) {
    __shared__ __align__(16) uint32_t qs[NVIDIA_CUDA12__ZZPRIVATE_A_STAGED / 4u];
    __shared__ uint16_t pairs[256];
    __shared__ float largest[NVIDIA_CUDA12__ZZPRIVATE_A_P];
    nvidia_cuda12__zzprivate_a_pairs_table(pairs);
    for (uint64_t tile = nn__silicon__block(); tile < tiles_all; tile += nn__silicon__blocks()) {
        /* which group, pair tile and run of rows this tile is — the whole block alike */
        uint64_t b = tile, i = 0u;
        for (; i < gate.count; ++i) {
            const uint64_t tiles = ((gate.pairs[i] + P - 1u) / P) * ((gate.out_rows[i] + run - 1u) / run);
            if (b < tiles) break;
            b -= tiles;
        }
        const uint64_t runs = (gate.out_rows[i] + run - 1u) / run, t = b / runs, r0 = (b % runs) * run;
        const uint32_t* list = pairs_list + 2u * (gate.pairs_at[i] + t * P);
        const uint32_t np = (uint32_t)(gate.pairs[i] - t * P < P ? gate.pairs[i] - t * P : P);
        const uint32_t lane = (uint32_t)nn__silicon__lane(), W = NVIDIA_CUDA12__ZZPACKAGE_WARP, l = lane % W;
        nvidia_cuda12__zzprivate_a_stage(qs, largest, values, list, np, columns);
        const uint64_t warps = nn__silicon__lanes() / W, row_bytes = columns / 2u, chunks = row_bytes / 16u, out_rows = gate.out_rows[i];
        const uint64_t r1 = r0 + run < out_rows ? r0 + run : out_rows;
        const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[i];
        const uint8_t* luts = (const uint8_t*)(uintptr_t)gate.luts[i];
        for (uint64_t r = r0 + lane / W; r < r1; r += warps) {
            if (SUM && r >= held) continue;
            const uint4* row = (const uint4*)(const void*)(codes + r * row_bytes);
            int32_t acc[NVIDIA_CUDA12__ZZPRIVATE_A_P] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (uint64_t k = l; k < chunks; k += W) {
                uint32_t lv[8];
                nvidia_cuda12__zzprivate_a_levels(lv, __ldg(row + k), pairs);
#pragma unroll
                for (uint32_t p = 0u; p < NVIDIA_CUDA12__ZZPRIVATE_A_P; ++p)
                    if (p < np) acc[p] = nvidia_cuda12__zzprivate_a_dot(lv, qs + (uint64_t)p * (columns / 4u) + 8u * k, acc[p]);
            }
            const uint16_t s = nvidia_cuda12__zzprivate_a_scale(luts, r);
#pragma unroll
            for (uint32_t p = 0u; p < NVIDIA_CUDA12__ZZPRIVATE_A_P; ++p) {
                if (p >= np) break;
                const int32_t sum = nvidia_cuda12__zzprivate_a_warp_sum(acc[p]);
                if (l != 0u) continue;
                const float v = nvidia_cuda12__zzprivate_a_value(sum, largest[p], s);
                const uint64_t at = (uint64_t)list[2u * p + 1u] * out_rows + r;
                if (SUM) sums[at] = nn_base__float__add(sums[at], nn_base__float__multiply(v, nn__silicon__half_to_float(weight[list[2u * p]])));
                else     out[gate.out_at[i] + at] = nn_base__half__from_float(v, overflowed);
            }
        }
    }
}

/* ══ ⭐ A PROMPT'S ROWS ON THE TENSOR CORES IN INTEGERS — `a_pairs`' answers by `mma.sync` over int8 ═══════════════════
 * A block takes a TILE as the fp16 expert GEMM does (▶ expert.cuh): eight warps of 16 weight rows by `8 · NT` pairs. First
 *   each pair's vector's largest magnitude (infinities and NaNs left out, as `a_stage` takes it), a warp a pair over its
 *   whole row; then the columns 64 at a time: the tile's slice of each pair's values quantised to int8 as nn quantises them
 *   (`a_quantise` by its row's `127 / m`) into shared memory, and each lane's codes of its warp's rows `g` and `g + 8` — the
 *   slice's columns `16t .. 16t + 15`, one 8-byte load a row — turned into int8 levels through the pairs' table, then two
 *   `mma.sync.m16n8k32.s8` a block of eight pairs: step 0 the lane's columns `16t .. 16t + 7`, step 1 `16t + 8 .. 16t +
 *   15`, the same columns for both operands. The int32 sums are exact, so the same in any order as nn's; each (pair, row)'s
 *   float steps and its out or weighted sum are `a_pairs`' to the bit. The int8 `mma` is sm_80's and later's: older cards
 *   are given `a_pairs` (▶ the doors). */
#define NVIDIA_CUDA12__ZZPRIVATE_A_KT 64u                                 /* columns a slice */
#define NVIDIA_CUDA12__ZZPRIVATE_A_TILE_WARPS 8u
#define NVIDIA_CUDA12__ZZPRIVATE_A_TILE_ROWS (16u * NVIDIA_CUDA12__ZZPRIVATE_A_TILE_WARPS)
#define NVIDIA_CUDA12__ZZPRIVATE_A_XS (NVIDIA_CUDA12__ZZPRIVATE_A_KT + 16u)  /* a staged row of int8 values: 80 bytes */
#define NVIDIA_CUDA12__ZZPRIVATE_A_TILE_BOUNDS __launch_bounds__(256, 2)
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_a_mma(int32_t c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                                      uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
/* A word of a row's codes — eight 4-bit columns, a byte's low nibble the even one — as two words of int8 levels. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_a_word(uint32_t w, const uint16_t* pairs, uint32_t* lo, uint32_t* hi) {
    *lo = (uint32_t)pairs[w & 0xFFu] | ((uint32_t)pairs[(w >> 8) & 0xFFu] << 16);
    *hi = (uint32_t)pairs[(w >> 16) & 0xFFu] | ((uint32_t)pairs[w >> 24] << 16);
}
template <uint32_t NT, bool SUM>
static __global__ NVIDIA_CUDA12__ZZPRIVATE_A_TILE_BOUNDS void nvidia_cuda12__zzprivate_a_tile(uint16_t* out, float* sums, nn__expert_groups gate,
                                                                                             const uint16_t* values, const uint32_t* pairs_list,
                                                                                             const uint16_t* weight, uint64_t columns, uint64_t held,
                                                                                             uint64_t tiles_all, unsigned int* overflowed) {
    constexpr uint32_t TP = 8u * NT, KT = NVIDIA_CUDA12__ZZPRIVATE_A_KT;
    __shared__ __align__(16) uint8_t xs[TP][NVIDIA_CUDA12__ZZPRIVATE_A_XS];
    __shared__ uint16_t pairs[256];
    __shared__ float most[TP], inverse[TP];
    nvidia_cuda12__zzprivate_a_pairs_table(pairs);
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes(), W = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t warp = lane / W, l = lane % W, g = l / 4u, t = l % 4u;
    for (uint64_t tile = nn__silicon__block(); tile < tiles_all; tile += nn__silicon__blocks()) {
        /* which group, run of rows and pairs this tile is — the whole block alike */
        uint64_t b = tile, i = 0u;
        for (; i < gate.count; ++i) {
            const uint64_t tiles = ((gate.pairs[i] + TP - 1u) / TP) * ((gate.out_rows[i] + NVIDIA_CUDA12__ZZPRIVATE_A_TILE_ROWS - 1u)
                                                                       / NVIDIA_CUDA12__ZZPRIVATE_A_TILE_ROWS);
            if (b < tiles) break;
            b -= tiles;
        }
        const uint64_t tiles_p = (gate.pairs[i] + TP - 1u) / TP, p0 = (b % tiles_p) * TP;
        const uint64_t r0 = (b / tiles_p) * NVIDIA_CUDA12__ZZPRIVATE_A_TILE_ROWS + 16u * warp;
        const uint64_t out_rows = gate.out_rows[i], np = gate.pairs[i], row_bytes = columns / 2u;
        const uint32_t* list = pairs_list + 2u * gate.pairs_at[i];
        const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[i];
        const uint8_t* lo = r0 + g < out_rows ? codes + (r0 + g) * row_bytes : (const uint8_t*)0;
        const uint8_t* hi = r0 + g + 8u < out_rows ? codes + (r0 + g + 8u) * row_bytes : (const uint8_t*)0;
        /* each pair's largest magnitude, a warp a pair */
        for (uint32_t p = warp; p < TP; p += NVIDIA_CUDA12__ZZPRIVATE_A_TILE_WARPS) {
            uint32_t mx = 0u;
            if (p0 + p < np) {
                const uint4* x = (const uint4*)(const void*)(values + (uint64_t)list[2u * (p0 + p)] * columns);
                for (uint64_t c = l; c < columns / 8u; c += W) {
                    const uint4 v = __ldg(x + c);
                    const uint32_t w4[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t m = (w4[e / 2u] >> (16u * (e % 2u))) & 0x7FFFu;
                        if (m > mx && m < 0x7C00u) mx = m;           /* infinities and NaNs are not a scale */
                    }
                }
            }
#pragma unroll
            for (uint32_t o = 16u; o > 0u; o >>= 1) {
                const uint32_t v = __shfl_xor_sync(0xFFFFFFFFu, mx, (int)o);
                mx = v > mx ? v : mx;
            }
            if (l == 0u) {
                const float m = nn__silicon__half_to_float((uint16_t)mx);
                most[p] = m;
                inverse[p] = m > 0.0f ? __fdiv_rn(127.0f, m) : 0.0f;
            }
        }
        __syncthreads();
        int32_t acc[NT][4];
#pragma unroll
        for (uint32_t n = 0u; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0;
        for (uint64_t k0 = 0u; k0 < columns; k0 += KT) {
            /* the slice's values, quantised: a (pair, eight columns) a lane at a time */
            for (uint32_t e = lane; e < TP * 8u; e += lanes) {
                const uint32_t p = e / 8u, c = e % 8u;
                uint2 q = make_uint2(0u, 0u);
                if (p0 + p < np) {
                    const uint4 v = __ldg((const uint4*)(const void*)(values + (uint64_t)list[2u * (p0 + p)] * columns + k0 + 8u * c));
                    const float inv = inverse[p];
                    q.x = nvidia_cuda12__zzprivate_a_quantise((uint16_t)(v.x & 0xFFFFu), inv) | (nvidia_cuda12__zzprivate_a_quantise((uint16_t)(v.x >> 16), inv) << 8)
                        | (nvidia_cuda12__zzprivate_a_quantise((uint16_t)(v.y & 0xFFFFu), inv) << 16) | (nvidia_cuda12__zzprivate_a_quantise((uint16_t)(v.y >> 16), inv) << 24);
                    q.y = nvidia_cuda12__zzprivate_a_quantise((uint16_t)(v.z & 0xFFFFu), inv) | (nvidia_cuda12__zzprivate_a_quantise((uint16_t)(v.z >> 16), inv) << 8)
                        | (nvidia_cuda12__zzprivate_a_quantise((uint16_t)(v.w & 0xFFFFu), inv) << 16) | (nvidia_cuda12__zzprivate_a_quantise((uint16_t)(v.w >> 16), inv) << 24);
                }
                *(uint2*)(void*)&xs[p][8u * c] = q;
            }
            const uint2 cl = lo ? __ldg((const uint2*)(const void*)(lo + k0 / 2u + 8u * t)) : make_uint2(0u, 0u);
            const uint2 ch = hi ? __ldg((const uint2*)(const void*)(hi + k0 / 2u + 8u * t)) : make_uint2(0u, 0u);
            __syncthreads();
#pragma unroll
            for (uint32_t st = 0u; st < 2u; ++st) {
                uint32_t a0, a2, a1, a3;
                nvidia_cuda12__zzprivate_a_word(st == 0u ? cl.x : cl.y, pairs, &a0, &a2);
                nvidia_cuda12__zzprivate_a_word(st == 0u ? ch.x : ch.y, pairs, &a1, &a3);
#pragma unroll
                for (uint32_t n = 0u; n < NT; ++n) {
                    const uint2 q = *(const uint2*)(const void*)&xs[8u * n + g][16u * t + 8u * st];
                    nvidia_cuda12__zzprivate_a_mma(acc[n], a0, a1, a2, a3, q.x, q.y);
                }
            }
            __syncthreads();
        }
        const uint8_t* luts = (const uint8_t*)(uintptr_t)gate.luts[i];
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint64_t r = r0 + g + 8u * h;
            if (r >= out_rows || (SUM && r >= held)) continue;
            const uint16_t sc = nvidia_cuda12__zzprivate_a_scale(luts, r);
#pragma unroll
            for (uint32_t n = 0u; n < NT; ++n)
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint32_t pl = 8u * n + 2u * t + e;
                    const uint64_t p = p0 + pl;
                    if (p >= np) continue;
                    const float v = nvidia_cuda12__zzprivate_a_value(acc[n][2u * h + e], most[pl], sc);
                    const uint64_t at = (uint64_t)list[2u * p + 1u] * out_rows + r;
                    if (SUM) sums[at] = nn_base__float__add(sums[at], nn_base__float__multiply(v, nn__silicon__half_to_float(weight[list[2u * p]])));
                    else     out[gate.out_at[i] + at] = nn_base__half__from_float(v, overflowed);
                }
        }
        __syncthreads();                                   /* `most` read before the next tile's are written */
    }
}

/* What these kernels take: 4 bits, `columns` whole runs of 32 (a row whole sixteen-byte runs), the staged values within the
 *   block's room, and codes on sixteen bytes; anything else is nn's body of the width. */
static inline bool nvidia_cuda12__zzprivate_a_fits(uint64_t columns, uint64_t vectors) {
    return columns != 0u && columns % 32u == 0u && vectors != 0u && vectors <= NVIDIA_CUDA12__ZZPRIVATE_A_VECTORS
        && vectors * columns <= NVIDIA_CUDA12__ZZPRIVATE_A_STAGED;
}
static inline bool nvidia_cuda12__zzprivate_a_codes_fit(const uint64_t* codes, const uint64_t* d, uint64_t count) {
    for (uint64_t i = 0u; i < count; ++i)
        if (d[i] != 4u || codes[i] % 16u != 0u) return false;
    return true;
}
/* The GEMVs' blocks: a warp a row, as many blocks as the card holds four of an SM, fewer where the rows run out. */
static inline uint32_t nvidia_cuda12__zzprivate_a_blocks(uint64_t rows) {
    static int sms[64];
    int d = 0;
    uint64_t most = 144u;
    if (cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < 64) {
        if (sms[d] == 0 && cudaDeviceGetAttribute(&sms[d], cudaDevAttrMultiProcessorCount, d) != cudaSuccess) sms[d] = 0;
        if (sms[d] > 0) most = 4u * (uint64_t)sms[d];
    }
    const uint64_t warps = NVIDIA_CUDA12__ZZPRIVATE_A_LANES / NVIDIA_CUDA12__ZZPACKAGE_WARP, want = (rows + warps - 1u) / warps;
    return (uint32_t)(want < most ? want : most);
}

static void nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                     uint64_t columns, unsigned int* overflowed) {
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) total += gate.rows[i];
    if (gate.count == 0u || gate.count > NN__MATRIX_GROUPS__MAX || total == 0u || !nvidia_cuda12__zzprivate_a_fits(columns, 1u)
     || !nvidia_cuda12__zzprivate_a_codes_fit(gate.codes, gate.d, gate.count)) {
        nn_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(out, gate, values, columns, overflowed);
        return;
    }
    const uint32_t blocks = nvidia_cuda12__zzprivate_a_blocks(total);
    void* args[] = { &out, &gate, &values, &columns, &total, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof gate, sizeof values, sizeof columns, sizeof total, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_a_groups, "nvidia_cuda12__zzprivate_a_groups", blocks, NVIDIA_CUDA12__ZZPRIVATE_A_LANES,
                        args, sizes, 6u);
}
static void nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                         const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                                         uint64_t columns, unsigned int* overflowed) {
    if (gate.count == 0u || gate.count > NN__MATRIX_GROUPS__MAX || rows == 0u || !nvidia_cuda12__zzprivate_a_fits(columns, gate.count)
     || !nvidia_cuda12__zzprivate_a_codes_fit(gate.codes, gate.d, gate.count)) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    const uint32_t blocks = nvidia_cuda12__zzprivate_a_blocks(rows);
    float* products = 0;
    uint64_t slots = 0u;
    void* args[] = { &out, &gate, &values, &weight, &residual, &rows, &columns, &overflowed, &products, &slots };
    const size_t sizes[] = { sizeof out, sizeof gate, sizeof values, sizeof weight, sizeof residual, sizeof rows, sizeof columns, sizeof overflowed,
                             sizeof products, sizeof slots };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_a_groups_sum, "nvidia_cuda12__zzprivate_a_groups_sum", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_A_LANES, args, sizes, 10u);
}
static void nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(float* products, nn__matrix_groups gate,
                                                                                              const uint16_t* values, const uint16_t* weight,
                                                                                              uint64_t slots, uint64_t stride, uint64_t first,
                                                                                              uint64_t rows, uint64_t columns) {
    /* the kernel writes whole slots: a part of every slot (`stride` past `rows`, or `first` past 0) is nn's body's */
    if (gate.count == 0u || gate.count > NN__MATRIX_GROUPS__MAX || rows == 0u || stride != rows || first != 0u
     || !nvidia_cuda12__zzprivate_a_fits(columns, gate.count) || !nvidia_cuda12__zzprivate_a_codes_fit(gate.codes, gate.d, gate.count)) {
        nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(products, gate, values, weight, slots, stride, first, rows, columns);
        return;
    }
    const uint32_t blocks = nvidia_cuda12__zzprivate_a_blocks(rows);
    uint16_t* out = 0;
    const uint16_t* residual = 0;
    unsigned int* overflowed = 0;
    void* args[] = { &out, &gate, &values, &weight, &residual, &rows, &columns, &overflowed, &products, &slots };
    const size_t sizes[] = { sizeof out, sizeof gate, sizeof values, sizeof weight, sizeof residual, sizeof rows, sizeof columns, sizeof overflowed,
                             sizeof products, sizeof slots };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_a_groups_sum, "nvidia_cuda12__zzprivate_a_groups_sum", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_A_LANES, args, sizes, 10u);
}
/* The GEMM's vectors a block: as many as fit the staged room, eight at most. */
static inline uint32_t nvidia_cuda12__zzprivate_a_p(uint64_t columns) {
    const uint64_t p = columns == 0u ? 0u : NVIDIA_CUDA12__ZZPRIVATE_A_STAGED / columns;
    return (uint32_t)(p < NVIDIA_CUDA12__ZZPRIVATE_A_P ? p : NVIDIA_CUDA12__ZZPRIVATE_A_P);
}
/* The GEMM's tiles: every group's pair tiles by its runs of rows. */
static inline uint64_t nvidia_cuda12__zzprivate_a_pair_tiles(const nn__expert_groups* gate, uint64_t run, uint32_t P) {
    uint64_t tiles = 0u;
    for (uint64_t i = 0u; i < gate->count; ++i) tiles += ((gate->pairs[i] + P - 1u) / P) * ((gate->out_rows[i] + run - 1u) / run);
    return tiles;
}
/* ⭐ THE TILE'S LAUNCH (▶ `a_tile`): sm_80 and later, `columns` whole slices of 64, the values and the codes on sixteen
 *   bytes; the tile's pairs as the fp16 GEMM chooses them — 16, 32 or 64, by the group with the most. False, and nothing
 *   launched, where it does not apply. */
static inline bool nvidia_cuda12__zzprivate_a_tile_launch(uint16_t* out, float* sums, const nn__expert_groups* gate, const uint16_t* values,
                                                          const uint32_t* rows, const uint16_t* weight, uint64_t columns, uint64_t held,
                                                          unsigned int* overflowed) {
    static int major[64];
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64) return false;
    if (major[d] == 0 && cudaDeviceGetAttribute(&major[d], cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess) major[d] = -1;
    if (major[d] < 8 || columns == 0u || columns % NVIDIA_CUDA12__ZZPRIVATE_A_KT != 0u || ((uint64_t)(uintptr_t)values) % 16u != 0u
     || gate->count == 0u || gate->count > NN__EXPERT_GROUPS__MAX) return false;
    uint64_t widest = 0u;
    for (uint64_t i = 0u; i < gate->count; ++i) {
        if (gate->d[i] != 4u || gate->codes[i] % 16u != 0u || gate->out_rows[i] == 0u) return false;
        if (gate->pairs[i] > widest) widest = gate->pairs[i];
    }
    const uint32_t NT = widest <= 16u ? 2u : widest <= 32u ? 4u : 8u;
    uint64_t tiles = 0u;
    for (uint64_t i = 0u; i < gate->count; ++i)
        tiles += ((gate->pairs[i] + 8u * NT - 1u) / (8u * NT))
               * ((gate->out_rows[i] + NVIDIA_CUDA12__ZZPRIVATE_A_TILE_ROWS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_A_TILE_ROWS);
    if (tiles == 0u) return true;
    const uint32_t blocks = (uint32_t)(tiles < NN__KERNELS__BLOCKS_MAX ? tiles : NN__KERNELS__BLOCKS_MAX);
    nn__expert_groups g = *gate;
    void* args[] = { &out, &sums, &g, &values, &rows, &weight, &columns, &held, &tiles, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof sums, sizeof g, sizeof values, sizeof rows, sizeof weight, sizeof columns, sizeof held,
                             sizeof tiles, sizeof overflowed };
    const void* kernel = sums ? (NT == 2u ? (const void*)nvidia_cuda12__zzprivate_a_tile<2u, true> : NT == 4u ? (const void*)nvidia_cuda12__zzprivate_a_tile<4u, true>
                                                                                                    : (const void*)nvidia_cuda12__zzprivate_a_tile<8u, true>)
                              : (NT == 2u ? (const void*)nvidia_cuda12__zzprivate_a_tile<2u, false> : NT == 4u ? (const void*)nvidia_cuda12__zzprivate_a_tile<4u, false>
                                                                                                     : (const void*)nvidia_cuda12__zzprivate_a_tile<8u, false>);
    nn__silicon__launch(kernel, "nvidia_cuda12__zzprivate_a_tile", blocks, NVIDIA_CUDA12__ZZPRIVATE_A_TILE_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP,
                        args, sizes, 10u);
    return true;
}
#define NVIDIA_CUDA12__ZZPRIVATE_A_RUN 64u           /* a GEMM block's weight rows */
static void nn_nvidia_cuda12__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                                    const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    uint64_t run = NVIDIA_CUDA12__ZZPRIVATE_A_RUN;
    uint32_t P = nvidia_cuda12__zzprivate_a_p(columns);
    uint64_t tiles = gate.count == 0u || gate.count > NN__EXPERT_GROUPS__MAX || P == 0u ? 0u : nvidia_cuda12__zzprivate_a_pair_tiles(&gate, run, P);
    if (tiles == 0u || !nvidia_cuda12__zzprivate_a_fits(columns, P) || !nvidia_cuda12__zzprivate_a_codes_fit(gate.codes, gate.d, gate.count)) {
        nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
        return;
    }
    float* sums = 0;
    const uint16_t* weight = 0;
    uint64_t held = 0xFFFFFFFFFFFFFFFFull;
    if (nvidia_cuda12__zzprivate_a_tile_launch(out, sums, &gate, values, rows, weight, columns, held, overflowed)) return;
    const uint32_t blocks = (uint32_t)(tiles < NN__KERNELS__BLOCKS_MAX ? tiles : NN__KERNELS__BLOCKS_MAX);
    void* args[] = { &out, &sums, &gate, &values, &rows, &weight, &columns, &held, &run, &P, &tiles, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof sums, sizeof gate, sizeof values, sizeof rows, sizeof weight, sizeof columns, sizeof held,
                             sizeof run, sizeof P, sizeof tiles, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_a_pairs<false>, "nvidia_cuda12__zzprivate_a_pairs", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_A_LANES, args, sizes, 12u);
}
static void nn_nvidia_cuda12__expert__rows_sum_int8_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                        uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                        uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns) {
    uint64_t run = NVIDIA_CUDA12__ZZPRIVATE_A_RUN;
    nn__expert_groups gate = {};
    gate.codes[0] = (uint64_t)(uintptr_t)weights; gate.luts[0] = (uint64_t)(uintptr_t)scales; gate.out_rows[0] = out_rows; gate.d[0] = 4u;
    gate.out_at[0] = 0u; gate.pairs_at[0] = 0u; gate.pairs[0] = count; gate.count = 1u;
    const uint64_t row_bytes = columns / 2u, rows_held = row_bytes == 0u ? 0u : weights_room / row_bytes;
    uint64_t held = rows_held < scales_room / 2u ? rows_held : scales_room / 2u;
    uint32_t P = nvidia_cuda12__zzprivate_a_p(columns);
    uint64_t tiles = count == 0u || out_rows == 0u || P == 0u ? 0u : nvidia_cuda12__zzprivate_a_pair_tiles(&gate, run, P);
    if (tiles == 0u || !nvidia_cuda12__zzprivate_a_fits(columns, P) || ((uint64_t)(uintptr_t)weights) % 16u != 0u) {
        nn_base__expert__rows_sum_int8_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns);
        return;
    }
    uint16_t* out = 0;
    unsigned int* overflowed = 0;
    if (nvidia_cuda12__zzprivate_a_tile_launch(out, acc, &gate, values, rows, weight, columns, held, overflowed)) return;
    const uint32_t blocks = (uint32_t)(tiles < NN__KERNELS__BLOCKS_MAX ? tiles : NN__KERNELS__BLOCKS_MAX);
    void* args[] = { &out, &acc, &gate, &values, &rows, &weight, &columns, &held, &run, &P, &tiles, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof acc, sizeof gate, sizeof values, sizeof rows, sizeof weight, sizeof columns, sizeof held,
                             sizeof run, sizeof P, sizeof tiles, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_a_pairs<true>, "nvidia_cuda12__zzprivate_a_pairs", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_A_LANES, args, sizes, 12u);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_INTEGER_CUH */
