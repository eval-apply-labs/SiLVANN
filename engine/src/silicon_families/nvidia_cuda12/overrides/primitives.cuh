#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_PRIMITIVES_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_PRIMITIVES_CUH
/* ══ primitives' DOOR, RUN FASTER — nvidia_cuda12 ═════════════════════════════════════════════════════════════════════
 * nn's primitives doors (`nn/cpu/opcodes/primitives__abi.cuh`), where this family covers them: rmsnorm over one row and
 * over several, of halves and of floats, and the norm with its rotation in one launch. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */
#include "hadamard.cuh"     /* a warp's block of the rotation, the one `nn__vector__hadamard_rotate` runs */

/* ══ ⭐ rmsnorm, A ROW A BLOCK, ITS SUM IN NN-290's ORDER ════════════════════════════════════════════════════════════
 * ⚖ 2026-12-18 *"go with P=64"* (NN-290's 1a): a row's sum of squares in the GEMV's order — its 4-byte units (two halves,
 * or one float) dealt round-robin to 64 partials, each an fma chain from +0 over its units in order, a unit's elements in
 * order, then the halving tree — so every family that keeps the rule norms to the bit. A warp takes the sum, lane j partials
 * 2j and 2j + 1 (one 8-byte read a lane a step, eight steps in flight, `up_squares`), and has the scale on every lane; then
 * nn's arithmetic — `1 / sqrt(mean + eps)`, each element `(x · scale) · w` rounded once — eight halves a lane at a time.
 *   · fewer than 8 rows (a decoded token's): a block a row — the block asks L2 for the row, every warp takes the whole sum
 *     (its own lanes' scale, no exchange), one wait every lane reaches, and the block's 256 lanes write the row
 *   · 8 rows and more (a prompt's): a warp a row, 8 a block — no wait
 * A row normed in place is safe either way: no lane writes before every lane that reads the row for its sum has read it —
 * the wait in a block; in a warp, the tree's shuffles, which take every lane's reads. ⛳ BOTH DOORS TAKE IT, the one-row and
 * the rows, so a prompt's rows and its positions norm alike; and `nn__vector__rmsnorm_pair_hadamard_rotate` below takes the
 * same sum. Rows whose width is not whole groups of eight, or whose memory is not 16-byte aligned, are nn's.
 * `MEASURED` precision (RTX 5060 Ti; measurements/2026-12-19_nn290_p64_families_precision.md, norms_check): a warp alone on
 *   a decoded token's row wrote it 20 reads deep — 16.0 µs at 5120 against a block's 8.1. */
#define NVIDIA_CUDA12__ZZPRIVATE_NORM_LANES 256u       /* nn's door's */
#define NVIDIA_CUDA12__ZZPRIVATE_NORM_BOUNDS __launch_bounds__(NVIDIA_CUDA12__ZZPRIVATE_NORM_LANES)
/* A row of halves' sum of squares in NN-290's order, by the calling warp, on every lane of it: a step the row's next 64
 * units — lane j's two, one 8-byte read — onto partials 2j and 2j + 1 by fused multiply-adds, then the tree. `length` a
 * multiple of 4 (a step's read is whole or absent). */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_up_squares(const uint16_t* values, uint64_t length) {
    const uint32_t j = (uint32_t)nn__silicon__lane() & 31u;
    float a[2] = { 0.0f, 0.0f };
#pragma unroll 8
    for (uint64_t at = 4u * j; at < length; at += 128u) {
        const uint2 v = *(const uint2*)(const void*)(values + at);
        const float h0 = nn__silicon__half_to_float((uint16_t)(v.x & 0xFFFFu)), h1 = nn__silicon__half_to_float((uint16_t)(v.x >> 16));
        const float h2 = nn__silicon__half_to_float((uint16_t)(v.y & 0xFFFFu)), h3 = nn__silicon__half_to_float((uint16_t)(v.y >> 16));
        a[0] = __fmaf_rn(h0, h0, a[0]); a[0] = __fmaf_rn(h1, h1, a[0]);
        a[1] = __fmaf_rn(h2, h2, a[1]); a[1] = __fmaf_rn(h3, h3, a[1]);
    }
    return __shfl_sync(0xFFFFFFFFu, nvidia_cuda12__zzpackage_up_tree(a), 0);
}
/* The same of a row of floats, a unit one float: lane j's two floats a step — one 8-byte read where the row is 8-byte
 * aligned and even, else each read alone (a row of any length). */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_up_squares_fp32(const float* values, uint64_t length) {
    const uint32_t j = (uint32_t)nn__silicon__lane() & 31u;
    float a[2] = { 0.0f, 0.0f };
    if (length % 2u == 0u && ((uint64_t)(uintptr_t)values) % 8u == 0u) {
#pragma unroll 16
        for (uint64_t at = 2u * j; at < length; at += 64u) {
            const float2 v = *(const float2*)(const void*)(values + at);
            a[0] = __fmaf_rn(v.x, v.x, a[0]);
            a[1] = __fmaf_rn(v.y, v.y, a[1]);
        }
        return __shfl_sync(0xFFFFFFFFu, nvidia_cuda12__zzpackage_up_tree(a), 0);
    }
#pragma unroll 4
    for (uint64_t at = 2u * j; at < length; at += 64u) {
        const float v0 = values[at];
        a[0] = __fmaf_rn(v0, v0, a[0]);
        if (at + 1u < length) { const float v1 = values[at + 1u]; a[1] = __fmaf_rn(v1, v1, a[1]); }
    }
    return __shfl_sync(0xFFFFFFFFu, nvidia_cuda12__zzpackage_up_tree(a), 0);
}
/* One element normed, `(x · scale) · w` rounded once: the expression every form here writes with. */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_normed(uint32_t values, uint32_t weight, float scale, unsigned int* overflowed) {
    return nvidia_cuda12__zzpackage_to_half((nn__silicon__half_to_float((uint16_t)values) * scale) * nn__silicon__half_to_float((uint16_t)weight), overflowed);
}
static __device__ __forceinline__ uint4 nvidia_cuda12__zzprivate_normed8(uint4 query, uint4 r, float scale, unsigned int* overflowed) {
    const uint32_t xs[4] = { query.x, query.y, query.z, query.w }, ws[4] = { r.x, r.y, r.z, r.w };
    uint32_t out[4];
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k)
        out[k] = nvidia_cuda12__zzprivate_normed(xs[k] & 0xFFFFu, ws[k] & 0xFFFFu, scale, overflowed)
               | (nvidia_cuda12__zzprivate_normed(xs[k] >> 16, ws[k] >> 16, scale, overflowed) << 16);
    return make_uint4(out[0], out[1], out[2], out[3]);
}
/* A row's scale, `1 / sqrt(mean + eps)`, on every lane, each warp's own. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_norm_scale(const uint16_t* values, uint64_t length, float epsilon) {
    return 1.0f / nn__silicon__sqrtf(nvidia_cuda12__zzprivate_up_squares(values, length) / (float)length + epsilon);
}
/* A row's `bytes` at `at` asked of L2 by the block, a line a lane: a warp's walk over the row then finds it there. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_norm_prefetch(const void* at, uint64_t bytes) {
    for (uint64_t off = 128u * (uint64_t)nn__silicon__lane(); off < bytes; off += 128u * (uint64_t)nn__silicon__lanes())
        asm volatile("prefetch.global.L2 [%0];" :: "l"((const uint8_t*)at + off));
}
/* fewer than 8 rows: a block a row, the wait between the sum's reads and the row's writes */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_NORM_BOUNDS void nvidia_cuda12__zzprivate_norm_block(uint16_t* out, const uint16_t* values,
        const uint16_t* weight, uint64_t length, uint64_t rows, uint64_t x_stride, uint64_t o_stride, float epsilon, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint64_t groups = length / 8u;
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const uint16_t* xr = values + r * x_stride;
        uint4* orow = (uint4*)(void*)(out + r * o_stride);
        nvidia_cuda12__zzprivate_norm_prefetch(xr, length * 2u);
        const float scale = nvidia_cuda12__zzprivate_norm_scale(xr, length, epsilon);
        __syncthreads();
        for (uint64_t g = lane; g < groups; g += lanes)
            orow[g] = nvidia_cuda12__zzprivate_normed8(((const uint4*)(const void*)xr)[g], ((const uint4*)(const void*)weight)[g], scale, overflowed);
    }
}
/* 8 rows and more: a warp a row */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_NORM_BOUNDS void nvidia_cuda12__zzprivate_norm_rows(uint16_t* out, const uint16_t* values,
        const uint16_t* weight, uint64_t length, uint64_t rows, uint64_t x_stride, uint64_t o_stride, float epsilon, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint64_t warps = NVIDIA_CUDA12__ZZPRIVATE_NORM_LANES / NVIDIA_CUDA12__ZZPACKAGE_WARP, groups = length / 8u;
    for (uint64_t r = (uint64_t)nn__silicon__block() * warps + (uint64_t)nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP; r < rows;
         r += (uint64_t)nn__silicon__blocks() * warps) {
        const uint16_t* xr = values + r * x_stride;
        uint4* orow = (uint4*)(void*)(out + r * o_stride);
        const float scale = nvidia_cuda12__zzprivate_norm_scale(xr, length, epsilon);
        for (uint64_t g = lane; g < groups; g += NVIDIA_CUDA12__ZZPACKAGE_WARP)
            orow[g] = nvidia_cuda12__zzprivate_normed8(((const uint4*)(const void*)xr)[g], ((const uint4*)(const void*)weight)[g], scale, overflowed);
    }
}
static inline bool nvidia_cuda12__zzprivate_norm_fit(const void* out, const void* values, const void* weight, uint64_t length, uint64_t x_stride,
                                                      uint64_t o_stride) {
    return length != 0u && length % 8u == 0u && x_stride % 8u == 0u && o_stride % 8u == 0u && ((uint64_t)(uintptr_t)out) % 16u == 0u
        && ((uint64_t)(uintptr_t)values) % 16u == 0u && ((uint64_t)(uintptr_t)weight) % 16u == 0u;
}
static void nn_nvidia_cuda12__matrix__rmsnorm_fp16_fp16_fp16(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length, uint64_t rows,
                                                 uint64_t x_stride, uint64_t o_stride, float epsilon, unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_norm_fit(out, values, weight, length, x_stride, o_stride) || rows == 0u) {
        nn_base__matrix__rmsnorm_fp16_fp16_fp16(out, values, weight, length, rows, x_stride, o_stride, epsilon, overflowed);
        return;
    }
    const bool few = rows < 8u;
    const uint64_t want = few ? rows : (rows + 7u) / 8u;   /* a row a block, or a row a warp and eight a block */
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &values, &weight, &length, &rows, &x_stride, &o_stride, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof length, sizeof rows, sizeof x_stride, sizeof o_stride, sizeof epsilon, sizeof overflowed };
    if (few) nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_norm_block, "nvidia_cuda12__zzprivate_norm_block", blocks,
                                 NVIDIA_CUDA12__ZZPRIVATE_NORM_LANES, args, sizes, 9u);
    else     nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_norm_rows, "nvidia_cuda12__zzprivate_norm_rows", blocks,
                                 NVIDIA_CUDA12__ZZPRIVATE_NORM_LANES, args, sizes, 9u);
}
static void nn_nvidia_cuda12__vector__rmsnorm_fp16_fp16_fp16(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length, float epsilon, unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_norm_fit(out, values, weight, length, length, length)) { nn_base__vector__rmsnorm_fp16_fp16_fp16(out, values, weight, length, epsilon, overflowed); return; }
    nn_nvidia_cuda12__matrix__rmsnorm_fp16_fp16_fp16(out, values, weight, length, 1u, length, length, epsilon, overflowed);
}

/* ⭐ THE PAIR'S NORMS AND ROTATION IN ONE LAUNCH — `nn__vector__rmsnorm_pair_hadamard_rotate`: two rows `x` and `y` of `n` normed by one weight
 *   into `o` and `o + n`, each its own scale, and the rotation over the pair's `2n` — nn's definition is three doors (two
 *   norms and a rotation; Inkling 2's message gate, `nn/gpu/doors.cuh`). Here every block of 256 lanes takes both rows'
 *   scales as the norm above takes them — each warp the same sum, so the same scales — and then
 *   each of its warps a block of the rotation's ladder over `2n` (the 512s, then a 256 and a 128, as `nn__vector__hadamard_rotate`
 *   places them past 512, ▶ hadamard.cuh): a lane writes `o` at its elements `l, l + 32, …` as the norm writes them, an
 *   element `i` from `x` below `n` and from `y` past it, and the warp rotates them with `nn__vector__hadamard_rotate`'s own
 *   `rotation_at`, whose lane reads exactly the elements it has just written. `o` and `rot` are then, to the bit, the
 *   three doors' (the door bench's `pair_rotate` cases). `MEASURED` on the 5060 Ti at 2 × 2,304, back to back: 7.6 µs
 *   against the three doors' 8.4.
 * ⛔ NOT THE SINGLE ROW'S `nn__vector__rmsnorm_hadamard_rotate`: one launch for the norm and its rotation was slower here than the two doors
 *   — at 2,048 7.1 µs against 4.9, at 2,304 7.3 against 5.7 (the door bench, back to back): a launch after a launch costs
 *   this card ~0.3 µs, and the two doors spread the rotation across more blocks — so nn's two doors run it. */
#define NVIDIA_CUDA12__ZZPRIVATE_NORM_ROT_WARPS 8u     /* 256 lanes: the norm's block */
/* The ladder's blocks over `n` (whole 128s): how many, and block `u`'s start and its lanes' elements `E` (16, 8, 4). */
static __device__ __forceinline__ uint64_t nvidia_cuda12__zzprivate_ladder_units(uint64_t length) {
    const uint64_t rest = length % 512u;
    return length / 512u + (rest >= 256u ? 1u : 0u) + (rest % 256u != 0u ? 1u : 0u);
}
static __device__ __forceinline__ uint64_t nvidia_cuda12__zzprivate_ladder_unit(uint64_t length, uint64_t up, uint32_t* E) {
    const uint64_t whole = length / 512u, rest = length % 512u;
    if (up < whole) { *E = 16u; return up * 512u; }
    if (rest >= 256u && up == whole) { *E = 8u; return whole * 512u; }
    *E = 4u;
    return whole * 512u + (rest >= 256u ? 256u : 0u);
}
/* A warp's block of `E · 32` at `at`: its elements normed into `o` — from `x` below `split`, scaled by `sx`, from `y` at
 * `i - split` past it, by `sy`, each against `w[i mod split]` — then rotated from `o` into `rot`. */
template <uint32_t E>
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_norm_rotate_unit(uint16_t* rotated, uint16_t* out, const uint16_t* first, const uint16_t* second,
        const uint16_t* weight, const uint16_t* sign, uint64_t split, uint64_t at, float sx, float sy, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP;
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        const uint64_t i = at + lane + NVIDIA_CUDA12__ZZPACKAGE_WARP * e;
        out[i] = i < split ? (uint16_t)nvidia_cuda12__zzprivate_normed(first[i], weight[i], sx, overflowed)
                         : (uint16_t)nvidia_cuda12__zzprivate_normed(second[i - split], weight[i - split], sy, overflowed);
    }
    nvidia_cuda12__zzpackage_rotation_at(rotated, out, at, sign, 0u, overflowed, E);
}
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_norm_rotate_ladder(uint16_t* rotated, uint16_t* out, const uint16_t* first,
        const uint16_t* second, const uint16_t* weight, const uint16_t* sign, uint64_t split, uint64_t total, float sx, float sy,
        unsigned int* overflowed) {
    const uint32_t warp = (uint32_t)nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint64_t units = nvidia_cuda12__zzprivate_ladder_units(total);
    for (uint64_t u = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_NORM_ROT_WARPS + warp; u < units;
         u += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_NORM_ROT_WARPS) {
        uint32_t E = 0u;
        const uint64_t at = nvidia_cuda12__zzprivate_ladder_unit(total, u, &E);
        if (E == 16u)     nvidia_cuda12__zzprivate_norm_rotate_unit<16u>(rotated, out, first, second, weight, sign, split, at, sx, sy, overflowed);
        else if (E == 8u) nvidia_cuda12__zzprivate_norm_rotate_unit<8u>(rotated, out, first, second, weight, sign, split, at, sx, sy, overflowed);
        else              nvidia_cuda12__zzprivate_norm_rotate_unit<4u>(rotated, out, first, second, weight, sign, split, at, sx, sy, overflowed);
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_NORM_BOUNDS void nvidia_cuda12__zzprivate_norm_pair_rotate(uint16_t* rotated, uint16_t* out,
        const uint16_t* first, const uint16_t* second, const uint16_t* weight, const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    const float sx = nvidia_cuda12__zzprivate_norm_scale(first, length, epsilon), sy = nvidia_cuda12__zzprivate_norm_scale(second, length, epsilon);
    nvidia_cuda12__zzprivate_norm_rotate_ladder(rotated, out, first, second, weight, sign, length, 2u * length, sx, sy, overflowed);
}
static void nn_nvidia_cuda12__vector__rmsnorm_pair_hadamard_rotate(uint16_t* rotated, uint16_t* out, const uint16_t* first, const uint16_t* second, const uint16_t* weight,
                                                        const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    const uint64_t t = 2u * length;
    const bool apart = (rotated + t <= out || out + t <= rotated) && (rotated + t <= first || first + length <= rotated) && (rotated + t <= second || second + length <= rotated)
                    && (out + t <= first || first + length <= out) && (out + t <= second || second + length <= out);
    /* the widths the rotation's door takes as the ladder (▶ hadamard.cuh): 512 and on in whole 128s */
    if (length == 0u || t < 512u || t % 128u != 0u || !apart || !nvidia_cuda12__zzprivate_norm_fit(out, first, weight, length, length, length)
     || ((uint64_t)(uintptr_t)second) % 16u != 0u) {
        nn_base__vector__rmsnorm_pair_hadamard_rotate(rotated, out, first, second, weight, sign, length, epsilon, overflowed);
        return;
    }
    const uint64_t rest = t % 512u, units = t / 512u + (rest >= 256u ? 1u : 0u) + (rest % 256u != 0u ? 1u : 0u);
    const uint64_t want = (units + NVIDIA_CUDA12__ZZPRIVATE_NORM_ROT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_NORM_ROT_WARPS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &rotated, &out, &first, &second, &weight, &sign, &length, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof rotated, sizeof out, sizeof first, sizeof second, sizeof weight, sizeof sign, sizeof length, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_norm_pair_rotate, "nvidia_cuda12__zzprivate_norm_pair_rotate", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_NORM_LANES, args, sizes, 9u);
}

/* ⭐ THE NORM OF A ROW OF FLOATS, INTO HALVES — nn's `nn__vector__rmsnorm_fp32_fp16_fp16`, a hyper-connection's collapse (DeepSeek's streams are
 *   floats): the sum of squares in NN-290's order, a unit a float, every warp its own (▶ rmsnorm above); each element
 *   `(x · scale) · w` rounded once, its overflow in the fault word, a lane's elements read RUN at a time, all in flight
 *   together. */
#define NVIDIA_CUDA12__ZZPRIVATE_NORM_RUN   16u
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_norm_fp32_row(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length,
                                                                              float epsilon, unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint32_t RUN = NVIDIA_CUDA12__ZZPRIVATE_NORM_RUN;
    nvidia_cuda12__zzprivate_norm_prefetch(values, length * 4u);
    const float scale = 1.0f / nn__silicon__sqrtf(nvidia_cuda12__zzprivate_up_squares_fp32(values, length) / (float)length + epsilon);
    uint64_t i = lane;
    for (; i + (RUN - 1u) * lanes < length; i += RUN * lanes) {
        float v[NVIDIA_CUDA12__ZZPRIVATE_NORM_RUN], g[NVIDIA_CUDA12__ZZPRIVATE_NORM_RUN];
#pragma unroll
        for (uint32_t u = 0u; u < RUN; ++u) {
            v[u] = values[i + u * lanes];
            g[u] = nn__silicon__half_to_float(weight[i + u * lanes]);
        }
#pragma unroll
        for (uint32_t u = 0u; u < RUN; ++u) out[i + u * lanes] = nn_base__half__from_float((v[u] * scale) * g[u], overflowed);
    }
    for (; i < length; i += lanes) out[i] = nn_base__half__from_float((values[i] * scale) * nn__silicon__half_to_float(weight[i]), overflowed);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_NORM_BOUNDS void nvidia_cuda12__zzprivate_norm_fp32(uint16_t* out, const float* values, const uint16_t* weight,
                                                                                               uint64_t length, float epsilon, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_norm_fp32_row(out, values, weight, length, epsilon, overflowed);
}
/* One block of 256 lanes; a row written over its own floats is nn's door's (a lane reads its elements again after the sum,
 * and writes halves over another lane's floats). */
static void nn_nvidia_cuda12__vector__rmsnorm_fp32_fp16_fp16(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length, float epsilon, unsigned int* overflowed) {
    const bool apart = (const char*)(out + length) <= (const char*)values || (const char*)(values + length) <= (const char*)out;
    if (length == 0u || !apart) {
        nn_base__vector__rmsnorm_fp32_fp16_fp16(out, values, weight, length, epsilon, overflowed);
        return;
    }
    void* args[] = { &out, &values, &weight, &length, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof length, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_norm_fp32, "nvidia_cuda12__zzprivate_norm_fp32", 1u,
                        NVIDIA_CUDA12__ZZPRIVATE_NORM_LANES, args, sizes, 6u);
}

/* ⭐ …AND `rows` OF THEM, nn's `nn__matrix__rmsnorm_fp32_fp16_fp16`: row `r` of `n` floats normed by the gain's row `r mod period`, a block
 *   a row, each the one-row kernel's body, so a row norms alike in either door. Every row's floats apart from every row's halves and `period` not 0 (AMD's fit: nn's body takes
 *   the gain's first row there); anything else is nn's. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_NORM_BOUNDS void nvidia_cuda12__zzprivate_norm_fp32_rows(uint16_t* out, const float* values,
                                                                                                    const uint16_t* weight, uint64_t length,
                                                                                                    uint64_t rows, uint64_t period,
                                                                                                    float epsilon, unsigned int* overflowed) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks())
        nvidia_cuda12__zzprivate_norm_fp32_row(out + r * length, values + r * length, weight + (r % period) * length, length, epsilon, overflowed);
}
static void nn_nvidia_cuda12__matrix__rmsnorm_fp32_fp16_fp16(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length, uint64_t rows,
                                                      uint64_t period, float epsilon, unsigned int* overflowed) {
    const bool apart = (const char*)(out + rows * length) <= (const char*)values || (const char*)(values + rows * length) <= (const char*)out;
    if (length == 0u || rows == 0u || period == 0u || !apart) {
        nn_base__matrix__rmsnorm_fp32_fp16_fp16(out, values, weight, length, rows, period, epsilon, overflowed);
        return;
    }
    const uint32_t blocks = rows < NN__KERNELS__BLOCKS_MAX ? (uint32_t)rows : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &values, &weight, &length, &rows, &period, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof length, sizeof rows, sizeof period, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_norm_fp32_rows, "nvidia_cuda12__zzprivate_norm_fp32_rows", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_NORM_LANES, args, sizes, 8u);
}

/* ⭐ LAYERNORM IN nn's ORDER, A WARP A ROW — nn's `nn__vector__layernorm` and `nn__matrix__layernorm`: the mean nn's block's
 *   sum of the row (units of two halves, its spread's fold), the squares of `x − mean` nn's block's close (a float term a unit,
 *   every partial through the fold), each to the bit (▶ `nvidia_cuda12__zzpackage_order_sum`), then nn's own
 *   `(x − mean) · inv · w + b` an element a lane. Where nn's body gives a row a block of which 64 lanes chain and 8 sum, a
 *   warp does it and nothing waits for the block. */
#define NVIDIA_CUDA12__ZZPRIVATE_LAYERNORM_WARPS 8u
#define NVIDIA_CUDA12__ZZPRIVATE_LAYERNORM_BOUNDS __launch_bounds__(256)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_LAYERNORM_BOUNDS void nvidia_cuda12__zzprivate_layernorm_rows(uint16_t* out, const uint16_t* values, const uint16_t* weight,
                                                                                      const uint16_t* b, uint64_t length, uint64_t rows,
                                                                                      uint64_t x_stride, uint64_t o_stride, float epsilon,
                                                                                      unsigned int* overflowed) {
    const uint32_t WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP, WARPS = NVIDIA_CUDA12__ZZPRIVATE_LAYERNORM_WARPS;
    const uint32_t l = (uint32_t)threadIdx.x % WARP;
    for (uint64_t r = (uint64_t)blockIdx.x * WARPS + threadIdx.x / WARP; r < rows; r += (uint64_t)gridDim.x * WARPS) {
        const uint16_t* xr = values + r * x_stride;
        uint16_t* orow = out + r * o_stride;
        const float total = nvidia_cuda12__zzpackage_order_sum<NVIDIA_CUDA12__ZZPACKAGE_ORDER_SUM, 1u>(xr, 0, 0, 0, 0.0f, length);
        const float mean = __shfl_sync(0xFFFFFFFFu, total, 0) / (float)length;
        const float sq = nvidia_cuda12__zzpackage_order_sum<NVIDIA_CUDA12__ZZPACKAGE_ORDER_DEVIATIONS, 2u>(xr, 0, 0, 0, mean, length);
        const float inv = 1.0f / nn__silicon__sqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) / (float)length + epsilon);
        for (uint64_t i = l; i < length; i += WARP) {
            const float v = (nn__silicon__half_to_float(xr[i]) - mean) * inv * nn__silicon__half_to_float(weight[i])
                          + nn__silicon__half_to_float(b[i]);
            orow[i] = nn_base__half__from_float(v, overflowed);
        }
    }
}
static void nvidia_cuda12__zzprivate_layernorm_launch(uint16_t* out, const uint16_t* values, const uint16_t* weight, const uint16_t* b,
                                                      uint64_t length, uint64_t rows, uint64_t x_stride, uint64_t o_stride, float epsilon,
                                                      unsigned int* overflowed) {
    const uint64_t want = (rows + NVIDIA_CUDA12__ZZPRIVATE_LAYERNORM_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_LAYERNORM_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &values, &weight, &b, &length, &rows, &x_stride, &o_stride, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof b, sizeof length, sizeof rows, sizeof x_stride, sizeof o_stride,
                             sizeof epsilon, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_layernorm_rows, "nvidia_cuda12__zzprivate_layernorm_rows", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_LAYERNORM_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 10u);
}
/* nn's order as P = 64 and no pairs rule it; anything else, or nothing to do, is nn's. */
static void nn_nvidia_cuda12__vector__layernorm(uint16_t* out, const uint16_t* values, const uint16_t* weight, const uint16_t* b, uint64_t length,
                                                float epsilon, unsigned int* overflowed) {
    if (NN__REDUCE__PARTIALS != 64ull || NN__REDUCE__PAIRS || length == 0u) {
        nn_base__vector__layernorm(out, values, weight, b, length, epsilon, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_layernorm_launch(out, values, weight, b, length, 1u, 0u, 0u, epsilon, overflowed);
}
static void nn_nvidia_cuda12__matrix__layernorm(uint16_t* out, const uint16_t* values, const uint16_t* weight, const uint16_t* b, uint64_t length,
                                                uint64_t rows, uint64_t x_stride, uint64_t o_stride, float epsilon, unsigned int* overflowed) {
    if (NN__REDUCE__PARTIALS != 64ull || NN__REDUCE__PAIRS || length == 0u || rows == 0u) {
        nn_base__matrix__layernorm(out, values, weight, b, length, rows, x_stride, o_stride, epsilon, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_layernorm_launch(out, values, weight, b, length, rows, x_stride, o_stride, epsilon, overflowed);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_PRIMITIVES_CUH */
