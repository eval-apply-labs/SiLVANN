#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_PRIMITIVES_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_PRIMITIVES_CUH
/* ══ primitives' DOOR, RUN FASTER — nvidia_cuda12 ═════════════════════════════════════════════════════════════════════
 * nn's primitives doors (`nn/cpu/opcodes/primitives__abi.cuh`), where this family covers them: rmsnorm over one row and
 * over several, of halves and of floats, and the norm with its rotation in one launch. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */
#include "hadamard.cuh"     /* a warp's block of the rotation, the one `nn__vector__hadamard_rotate` runs */

/* ══ ⭐ rmsnorm, A ROW A BLOCK, EIGHT HALVES A READ ═══════════════════════════════════════════════════════════════════
 * nn's body takes a row's squares one half at a time, `lane`, `lane + lanes`, …: at the 27B's 5120 twenty dependent reads
 * a lane. Here, as amd_rocm6_wave64's block form, each of the block's 256 lanes reads eight halves at once (16 bytes), so
 * the row is three reads deep, and the sum goes through the family's fold. The arithmetic is nn's — the mean of the squares
 * in fp32, `1 / sqrt(mean + eps)`, each element `(x · scale) · w` rounded once — with the squares grouped eight to a lane,
 * so the sum's last bits are this kernel's own. ⛳ BOTH DOORS TAKE IT, the one-row and the rows, so a prompt's rows and its
 * positions norm alike; and `nn__vector__rmsnorm_pair_hadamard_rotate` below takes the same sum. Rows whose width is not whole groups of eight, or
 * whose memory is not 16-byte aligned, are nn's. AMD's other form, a row cut across waves that each take the whole sum, is
 * gfx906's answer to a decoded token's one row on one block; here a row stays one block's (`REASONED`: a row of 5120 is
 * 10 KB, and the launch, not the block, sets its time — to be measured). A row normed in place is safe: every lane reads
 * the row for the sum before the fold's waits, and afterwards reads and writes only its own groups. */
#define NVIDIA_CUDA12__ZZPRIVATE_NORM_LANES 256u       /* nn's door's */
#define NVIDIA_CUDA12__ZZPRIVATE_NORM_BOUNDS __launch_bounds__(NVIDIA_CUDA12__ZZPRIVATE_NORM_LANES)
/* A group's eight squares onto `part`, in order, each a fused multiply-add written as one, so every form sums alike. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_squares8(uint4 query, float part) {
    const uint32_t words[4] = { query.x, query.y, query.z, query.w };
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const float a = nn__silicon__half_to_float((uint16_t)(words[k] & 0xFFFFu)), b = nn__silicon__half_to_float((uint16_t)(words[k] >> 16));
        part = __fmaf_rn(a, a, part);
        part = __fmaf_rn(b, b, part);
    }
    return part;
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
/* A row's scale, `1 / sqrt(mean + eps)`, by the whole block: lane `L` of 256 sums its groups `L`, `L + 256`, … */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_norm_scale(const uint16_t* values, uint64_t length, float epsilon) {
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint64_t groups = length / 8u;
    float part = 0.0f;
    for (uint64_t g = lane; g < groups; g += lanes) part = nvidia_cuda12__zzprivate_squares8(((const uint4*)(const void*)values)[g], part);
    return 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(part) / (float)length + epsilon);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_NORM_BOUNDS void nvidia_cuda12__zzprivate_norm_rows(uint16_t* out, const uint16_t* values,
        const uint16_t* weight, uint64_t length, uint64_t rows, uint64_t x_stride, uint64_t o_stride, float epsilon, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint64_t groups = length / 8u;
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const uint16_t* xr = values + r * x_stride;
        uint4* orow = (uint4*)(void*)(out + r * o_stride);
        const float scale = nvidia_cuda12__zzprivate_norm_scale(xr, length, epsilon);
        for (uint64_t g = lane; g < groups; g += lanes)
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
    const uint32_t blocks = rows < NN__KERNELS__BLOCKS_MAX ? (uint32_t)rows : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &values, &weight, &length, &rows, &x_stride, &o_stride, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof length, sizeof rows, sizeof x_stride, sizeof o_stride, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_norm_rows, "nvidia_cuda12__zzprivate_norm_rows", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_NORM_LANES, args, sizes, 9u);
}
static void nn_nvidia_cuda12__vector__rmsnorm_fp16_fp16_fp16(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length, float epsilon, unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_norm_fit(out, values, weight, length, length, length)) { nn_base__vector__rmsnorm_fp16_fp16_fp16(out, values, weight, length, epsilon, overflowed); return; }
    nn_nvidia_cuda12__matrix__rmsnorm_fp16_fp16_fp16(out, values, weight, length, 1u, length, length, epsilon, overflowed);
}

/* ⭐ THE PAIR'S NORMS AND ROTATION IN ONE LAUNCH — `nn__vector__rmsnorm_pair_hadamard_rotate`: two rows `x` and `y` of `n` normed by one weight
 *   into `o` and `o + n`, each its own scale, and the rotation over the pair's `2n` — nn's definition is three doors (two
 *   norms and a rotation; Inkling 2's message gate, `nn/gpu/doors.cuh`). Here every block of 256 lanes takes both rows'
 *   scales as the norm above takes them — the same lanes, the same groups, the same fold, so the same scales — and then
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
 *   floats): nn's block, lanes and fold, a lane's squares added element by element as nn's lane adds them, each element
 *   `(x · scale) · w` rounded once, its overflow in the fault word — so nn's bits. What is this family's own: a lane's
 *   elements read RUN at a time, all in flight together, where nn's body waits for each before the next, twice. */
#define NVIDIA_CUDA12__ZZPRIVATE_NORM_RUN   16u
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_norm_fp32_row(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length,
                                                                              float epsilon, unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint32_t RUN = NVIDIA_CUDA12__ZZPRIVATE_NORM_RUN;
    float part = 0.0f;
    uint64_t i = lane;
    for (; i + (RUN - 1u) * lanes < length; i += RUN * lanes) {
        float v[NVIDIA_CUDA12__ZZPRIVATE_NORM_RUN];
#pragma unroll
        for (uint32_t u = 0u; u < RUN; ++u) v[u] = values[i + u * lanes];
#pragma unroll
        for (uint32_t u = 0u; u < RUN; ++u) part += v[u] * v[u];
    }
    for (; i < length; i += lanes) part += values[i] * values[i];
    const float mean  = nn__silicon__lanes_sum(part) / (float)length;
    const float scale = 1.0f / nn__silicon__sqrtf(mean + epsilon);
    i = lane;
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
/* nn's door's one block of 256 lanes, so a lane's stride and the fold are nn's; a row written over its own floats is nn's
 * door's (a lane reads its elements again after the fold, and writes halves over another lane's floats). */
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
 *   a row, each the one-row kernel's body — so nn's bits, row by row, where nn's body launched the same block a row with
 *   an element at a time. Every row's floats apart from every row's halves and `period` not 0 (AMD's fit: nn's body takes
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

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_PRIMITIVES_CUH */
