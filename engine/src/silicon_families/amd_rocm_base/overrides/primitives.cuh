#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_PRIMITIVES_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_PRIMITIVES_CUH
/* ══ primitives' DOORS, RUN FASTER — amd_rocm_base ═════════════════════════════════════════════════════════════════
 * nn's primitives doors (`nn/cpu/opcodes/primitives__abi.cuh`), where this family covers them: rmsnorm, over one row
 * and over several, of halves and of floats. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */
#include "hadamard.cuh"     /* the rotation's butterfly, for the norm that rotates */

/* ══ ⭐ rmsnorm, A ROW A BLOCK, EIGHT HALVES A READ ═══════════════════════════════════════════════════════════
 * nn's body takes a row's squares one half at a time, `lane`, `lane + lanes`, …: at the 27B's 5120 that is twenty dependent
 * reads a lane, and a call cost ~24 us on the card (`MEASURED`, rocprof over a 27B decode) where its bytes are 30 KB. Here
 * each lane reads eight halves at once (16 bytes), so the row is three reads deep; the sum goes through the family's own
 * fold. The arithmetic is nn's — the mean of the squares in fp32, `1 / sqrt(mean + eps)`, each element `(x · scale) · w`
 * rounded once — with the squares grouped eight to a lane, so the sum's last bits are this kernel's own. ⛳ BOTH DOORS TAKE
 * IT, the one-row and the rows — or the wave form below, the same bits — so a prompt's rows and its positions norm alike. Rows whose width is not whole groups of
 * eight, or whose memory is not 16-byte aligned, take nn's generic door. */
/* A group's eight squares onto `part`, in order, each a fused multiply-add written as one: the one expression both forms
 * below sum with. ⛳ Written, not left to the compiler: on gfx90a, which has packed fp32, it splits `part += a * a` into a
 * packed multiply and an add in one form and fuses it in the other (`REASONED`, the ISA of a 3-arch build), and the two
 * forms must agree. */
static __device__ inline float amd_rocm_base__zzprivate_squares8(uint4 query, float part) {
    const uint32_t words[4] = { query.x, query.y, query.z, query.w };
    for (uint32_t k = 0u; k < 4u; ++k) {
        const float a = nn__silicon__half_to_float((uint16_t)(words[k] & 0xFFFFu)), b = nn__silicon__half_to_float((uint16_t)(words[k] >> 16));
        part = __builtin_fmaf(a, a, part);
        part = __builtin_fmaf(b, b, part);
    }
    return part;
}
/* A group's eight outputs, `(x · scale) · w` each rounded once. */
static __device__ inline uint4 amd_rocm_base__zzprivate_normed8(uint4 query, uint4 r, float scale, unsigned int* overflowed) {
    const uint32_t xs[4] = { query.x, query.y, query.z, query.w }, ws[4] = { r.x, r.y, r.z, r.w };
    uint32_t out[4];
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t lo = amd_rocm_base__zzpackage_to_half((nn__silicon__half_to_float((uint16_t)(xs[k] & 0xFFFFu)) * scale)
                                                                * nn__silicon__half_to_float((uint16_t)(ws[k] & 0xFFFFu)), overflowed);
        const uint32_t hi = amd_rocm_base__zzpackage_to_half((nn__silicon__half_to_float((uint16_t)(xs[k] >> 16)) * scale)
                                                                * nn__silicon__half_to_float((uint16_t)(ws[k] >> 16)), overflowed);
        out[k] = lo | (hi << 16);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}
static __device__ inline void amd_rocm_base__zzprivate_rmsnorm_row(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length,
                                                                       float epsilon, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)threadIdx.x, lanes = (uint32_t)blockDim.x;
    const uint64_t groups = length / 8u;
    float part = 0.0f;
    for (uint64_t g = lane; g < groups; g += lanes) part = amd_rocm_base__zzprivate_squares8(((const uint4*)(const void*)values)[g], part);
    const float scale = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(part) / (float)length + epsilon);
    for (uint64_t g = lane; g < groups; g += lanes)
        ((uint4*)(void*)out)[g] = amd_rocm_base__zzprivate_normed8(((const uint4*)(const void*)values)[g], ((const uint4*)(const void*)weight)[g], scale, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_rmsnorm_rows(uint16_t* out, const uint16_t* values,
        const uint16_t* weight, uint64_t length, uint64_t rows, uint64_t x_stride, uint64_t o_stride, float epsilon, unsigned int* overflowed) {
    for (uint64_t r = blockIdx.x; r < rows; r += gridDim.x)
        amd_rocm_base__zzprivate_rmsnorm_row(out + r * o_stride, values + r * x_stride, weight, length, epsilon, overflowed);
}

/* ⭐ THE SAME NORM, A WAVE A SLICE OF A ROW — the block above, run by one wave. The block's arithmetic is lane `L` of 256
 *   summing its groups `L`, `L + 256`, … and the fold adding the 256 parts pairwise, neighbours first. Lane `l` of a wave
 *   keeps the parts of lanes `l`, `l + 64`, `l + 128` and `l + 192`: the fold's first six rounds are the wave's shuffles on
 *   each of the four, and its last two are `(p0 + p1) + (p2 + p3)` — the same additions in the same order, so the same
 *   bits, and no shared memory and no barrier. A wave then needs no other wave's sum, so a row is cut across waves (`cuts`),
 *   each taking the whole sum itself and writing its own groups: a decoded token's one row of 5120 is ten waves, not one
 *   block. All of a row's reads are issued before the first is waited on, so a row waits on memory once (`REASONED`, the ISA:
 *   sixteen global loads ahead of the first wait in the kernel of twelve); the writes are a loop of one group at a time, so
 *   the kernel holds one copy of them however wide the row — unrolled, the writes made the kernel larger and slower. Up to
 *   64 · `HELD` groups a row; wider rows are the block's. ⛔ A ROW NORMED IN PLACE IS ONE WAVE'S: cut across waves, a slice
 *   another wave writes could land before this wave has read it for its sum — `MEASURED` racing under load before the
 *   check, 0 of 4,000 after it — and nn's verb promises in place.
 *   `MEASURED` (a sweep run once, back to back, gfx906, against the block with the same conversion): rows of 5120 5.4-7.7
 *   us over 4 to 48 rows where the block is 7.5-9.1, and past the compute units' count of rows the block is faster — so the
 *   slices are taken while the rows are fewer than the compute units, and the block past that. */
#define AMD_ROCM_BASE__ZZPRIVATE_NORM_HELD 12u      /* groups of eight a lane holds: rows up to 6,144 halves */
template <uint32_t HELD>
static __device__ inline void amd_rocm_base__zzprivate_norm_slices(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length,
                                                                       uint64_t rows, uint64_t x_stride, uint64_t o_stride,
                                                                       uint64_t cuts, float epsilon, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t waves = (uint32_t)(nn__silicon__lanes() / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t groups = length / 8u, held = (groups + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t per = (held + cuts - 1u) / cuts;    /* a cut's groups a lane */
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);     /* a group past the row: squares of +0, which add nothing */
    const uint4* wr = (const uint4*)(const void*)weight;
    for (uint64_t t = (uint64_t)nn__silicon__block() * waves + nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
         t < rows * cuts; t += (uint64_t)nn__silicon__blocks() * waves) {
        const uint64_t r = t / cuts, k0 = (t % cuts) * per, k1 = k0 + per < held ? k0 + per : held;
        const uint4* xr = (const uint4*)(const void*)(values + r * x_stride);
        /* the slice's first group of `values` and `weight` read with the sum's, so its write waits on nothing more */
        uint64_t g = lane + k0 * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        uint4 xa = k0 < k1 && g < groups ? xr[g] : none, wa = k0 < k1 && g < groups ? wr[g] : none;
        uint4 q[HELD];
#pragma unroll
        for (uint32_t k = 0u; k < HELD; ++k) {
            const uint64_t gk = lane + (uint64_t)k * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
            q[k] = k < held && gk < groups ? xr[gk] : none;
        }
        float part[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (uint32_t k = 0u; k < HELD; ++k)
            if (k < held) part[k % 4u] = amd_rocm_base__zzprivate_squares8(q[k], part[k % 4u]);
#pragma unroll
        for (uint32_t off = 1u; off < AMD_ROCM_BASE__ZZPRIVATE_WAVE; off <<= 1)
#pragma unroll
            for (uint32_t k = 0u; k < (HELD < 4u ? HELD : 4u); ++k) part[k] += amd_rocm_base__zzpackage_xor(part[k], off);
        const float scale = 1.0f / nn__silicon__sqrtf(((part[0] + part[1]) + (part[2] + part[3])) / (float)length + epsilon);
        /* the slice's groups one at a time, the next one's reads in flight while this one is written: one copy of the
         * writing code however many groups a lane holds */
        uint4* orow = (uint4*)(void*)(out + r * o_stride);
#pragma unroll 1
        for (uint64_t k = k0; k < k1; ++k) {
            const uint64_t gn = g + AMD_ROCM_BASE__ZZPRIVATE_WAVE;
            const uint4 xn = k + 1u < k1 && gn < groups ? xr[gn] : none, wn = k + 1u < k1 && gn < groups ? wr[gn] : none;
            if (g < groups) orow[g] = amd_rocm_base__zzprivate_normed8(xa, wa, scale, overflowed);
            g = gn; xa = xn; wa = wn;
        }
    }
}
/* A kernel for each count of groups a lane holds, so a row needs only the registers its width uses. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_norm_h1(uint16_t* out, const uint16_t* values, const uint16_t* weight,
        uint64_t length, uint64_t rows, uint64_t x_stride, uint64_t o_stride, uint64_t cuts, float epsilon, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_norm_slices<1u>(out, values, weight, length, rows, x_stride, o_stride, cuts, epsilon, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_norm_h4(uint16_t* out, const uint16_t* values, const uint16_t* weight,
        uint64_t length, uint64_t rows, uint64_t x_stride, uint64_t o_stride, uint64_t cuts, float epsilon, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_norm_slices<4u>(out, values, weight, length, rows, x_stride, o_stride, cuts, epsilon, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_norm_h12(uint16_t* out, const uint16_t* values, const uint16_t* weight,
        uint64_t length, uint64_t rows, uint64_t x_stride, uint64_t o_stride, uint64_t cuts, float epsilon, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_norm_slices<12u>(out, values, weight, length, rows, x_stride, o_stride, cuts, epsilon, overflowed);
}

static inline bool amd_rocm_base__zzprivate_norm_fit(const void* out, const void* values, const void* weight, uint64_t length, uint64_t x_stride,
                                                         uint64_t o_stride) {
    return length != 0u && length % 8u == 0u && x_stride % 8u == 0u && o_stride % 8u == 0u && ((uint64_t)(uintptr_t)out) % 16u == 0u
        && ((uint64_t)(uintptr_t)values) % 16u == 0u && ((uint64_t)(uintptr_t)weight) % 16u == 0u;
}
static void nn_amd_rocm_base__matrix__rmsnorm_fp16_fp16_fp16(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length, uint64_t rows,
                                                    uint64_t x_stride, uint64_t o_stride, float epsilon, unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_norm_fit(out, values, weight, length, x_stride, o_stride) || rows == 0u) {
        nn_base__matrix__rmsnorm_fp16_fp16_fp16(out, values, weight, length, rows, x_stride, o_stride, epsilon, overflowed);
        return;
    }
    /* a wave's slices while the rows are fewer than the compute units, so every unit has work; a row a block beyond */
    const uint64_t held = (length / 8u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    if (held <= AMD_ROCM_BASE__ZZPRIVATE_NORM_HELD && rows < amd_rocm_base__zzpackage_compute_units()) {
        const void* kernel = held == 1u ? (const void*)amd_rocm_base__zzprivate_norm_h1
                           : held <= 4u ? (const void*)amd_rocm_base__zzprivate_norm_h4
                           :              (const void*)amd_rocm_base__zzprivate_norm_h12;
        const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        /* each row cut across as many waves as the card holds at once for this many rows — rounded down, since a wave
         * the card cannot hold yet waits for a whole one to finish — and at most a wave a group */
        const uint64_t waves = (uint64_t)amd_rocm_base__zzpackage_resident(kernel, threads, 0u) * AMD_ROCM_BASE__ZZPRIVATE_ROWS;
        uint64_t cuts = waves / rows;
        cuts = cuts < 1u ? 1u : cuts > held ? held : cuts;
        /* a row normed in place is one wave's: a slice another wave writes could land before this wave has read it for its sum */
        if (!(out + (rows - 1u) * o_stride + length <= values || values + (rows - 1u) * x_stride + length <= out)) cuts = 1u;
        const uint64_t want = (rows * cuts + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &out, &values, &weight, &length, &rows, &x_stride, &o_stride, &cuts, &epsilon, &overflowed };
        const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof length, sizeof rows, sizeof x_stride, sizeof o_stride, sizeof cuts,
                                 sizeof epsilon, sizeof overflowed };
        nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_norm", blocks, threads, args, sizes, 10u);
        return;
    }
    const uint32_t blocks = rows < NN__KERNELS__BLOCKS_MAX ? (uint32_t)rows : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &values, &weight, &length, &rows, &x_stride, &o_stride, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof length, sizeof rows, sizeof x_stride, sizeof o_stride, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_rmsnorm_rows, "amd_rocm_base__zzprivate_rmsnorm_rows", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 9u);
}
static void nn_amd_rocm_base__vector__rmsnorm_fp16_fp16_fp16(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length, float epsilon,
                                               unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_norm_fit(out, values, weight, length, length, length)) { nn_base__vector__rmsnorm_fp16_fp16_fp16(out, values, weight, length, epsilon, overflowed); return; }
    nn_amd_rocm_base__matrix__rmsnorm_fp16_fp16_fp16(out, values, weight, length, 1u, length, length, epsilon, overflowed);
}

/* ⭐ THE NORM OF A ROW OF FLOATS, INTO HALVES — nn's `nn__vector__rmsnorm_fp32_fp16_fp16`, a hyper-connection's collapse (DeepSeek's streams are
 *   floats). nn's body is one block whose lanes read a float at a time, twenty dependent reads a lane at 5120 and twenty more
 *   for the writes: `MEASURED` with rocprof on DeepSeek's layers on one card (node03), 22 us a call. Here a wave takes the
 *   row's sum itself, sixteen bytes a read and every read in flight before the first is waited on, and writes its own
 *   slice of the groups of four, as the halves' slices above do: no shared memory and no barrier. The arithmetic is nn's
 *   — the mean of the squares in fp32, `1 / sqrt(mean + eps)`, each element `(x · scale) · w` rounded once, its overflow
 *   in the fault word — with the squares grouped four to a part, so the sum's last bits are this kernel's own. Rows of
 *   whole groups of four up to 64 · `NORM_FP32_HELD` groups, `x` on sixteen bytes and `o` and `w` on eight; anything
 *   else is nn's. */
#define AMD_ROCM_BASE__ZZPRIVATE_NORM_FP32_HELD 24u   /* groups of four floats a lane holds: rows up to 6,144 */
static __device__ inline float amd_rocm_base__zzprivate_squares4(float4 query, float part) {
    part = __builtin_fmaf(query.x, query.x, part);
    part = __builtin_fmaf(query.y, query.y, part);
    part = __builtin_fmaf(query.z, query.z, part);
    return __builtin_fmaf(query.w, query.w, part);
}
/* One wave's part of one row: the row's whole sum of squares, and its slice `t` of `cuts` written. */
static __device__ inline void amd_rocm_base__zzprivate_norm_fp32_cut(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length,
                                                                       uint64_t cuts, uint64_t t, float epsilon, unsigned int* overflowed) {
    const uint32_t HELD = AMD_ROCM_BASE__ZZPRIVATE_NORM_FP32_HELD, W = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % W);
    const uint64_t groups = length / 4u, held = (groups + W - 1u) / W, per = (held + cuts - 1u) / cuts;
    const float4 none = make_float4(0.0f, 0.0f, 0.0f, 0.0f);   /* a group past the row: squares of +0, which add nothing */
    const float4* xr = (const float4*)(const void*)values;
    float4 q[AMD_ROCM_BASE__ZZPRIVATE_NORM_FP32_HELD];
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k) {
        const uint64_t gk = lane + (uint64_t)k * W;
        q[k] = k < held && gk < groups ? xr[gk] : none;
    }
    float part[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k)
        if (k < held) part[k % 4u] = amd_rocm_base__zzprivate_squares4(q[k], part[k % 4u]);
#pragma unroll
    for (uint32_t off = 1u; off < W; off <<= 1)
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) part[k] += amd_rocm_base__zzpackage_xor(part[k], off);
    const float scale = 1.0f / nn__silicon__sqrtf(((part[0] + part[1]) + (part[2] + part[3])) / (float)length + epsilon);
    const uint64_t k0 = t * per, k1 = k0 + per < held ? k0 + per : held;
#pragma unroll 1
    for (uint64_t k = k0; k < k1; ++k) {
        const uint64_t g = lane + k * W;
        if (g >= groups) continue;
        const float4 v = xr[g];
        const uint2 ws = ((const uint2*)(const void*)weight)[g];
        const uint32_t a = amd_rocm_base__zzpackage_to_half((v.x * scale) * nn__silicon__half_to_float((uint16_t)(ws.x & 0xFFFFu)), overflowed);
        const uint32_t b = amd_rocm_base__zzpackage_to_half((v.y * scale) * nn__silicon__half_to_float((uint16_t)(ws.x >> 16)), overflowed);
        const uint32_t c = amd_rocm_base__zzpackage_to_half((v.z * scale) * nn__silicon__half_to_float((uint16_t)(ws.y & 0xFFFFu)), overflowed);
        const uint32_t d = amd_rocm_base__zzpackage_to_half((v.w * scale) * nn__silicon__half_to_float((uint16_t)(ws.y >> 16)), overflowed);
        ((uint2*)(void*)out)[g] = make_uint2(a | (b << 16), c | (d << 16));
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_norm_fp32(uint16_t* out, const float* values, const uint16_t* weight,
                                                                                                uint64_t length, uint64_t cuts, float epsilon,
                                                                                                unsigned int* overflowed) {
    const uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE, waves = (uint32_t)(nn__silicon__lanes() / W);
    for (uint64_t t = (uint64_t)nn__silicon__block() * waves + nn__silicon__lane() / W; t < cuts; t += (uint64_t)nn__silicon__blocks() * waves)
        amd_rocm_base__zzprivate_norm_fp32_cut(out, values, weight, length, cuts, t, epsilon, overflowed);
}
/* ⭐ …AND `rows` OF THEM, nn's `nn__matrix__rmsnorm_fp32_fp16_fp16`: row `r` of `n` floats normed by the gain's row `r mod period`, each row
 *   `cuts` waves as the one-row door cuts it, the same wave's arithmetic — so a row is the bytes `nn__vector__rmsnorm_fp32_fp16_fp16` gives it. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_norm_fp32_rows(uint16_t* out, const float* values,
                                                                                                     const uint16_t* weight, uint64_t length,
                                                                                                     uint64_t rows, uint64_t period,
                                                                                                     uint64_t cuts, float epsilon,
                                                                                                     unsigned int* overflowed) {
    const uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE, waves = (uint32_t)(nn__silicon__lanes() / W);
    for (uint64_t u = (uint64_t)nn__silicon__block() * waves + nn__silicon__lane() / W; u < rows * cuts;
         u += (uint64_t)nn__silicon__blocks() * waves) {
        const uint64_t r = u / cuts;
        amd_rocm_base__zzprivate_norm_fp32_cut(out + r * length, values + r * length, weight + (r % period) * length, length, cuts, u - r * cuts, epsilon, overflowed);
    }
}
static void nn_amd_rocm_base__matrix__rmsnorm_fp32_fp16_fp16(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length, uint64_t rows,
                                                         uint64_t period, float epsilon, unsigned int* overflowed) {
    const uint64_t held = (length / 4u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    if (length == 0u || length % 4u != 0u || rows == 0u || period == 0u || held > AMD_ROCM_BASE__ZZPRIVATE_NORM_FP32_HELD
     || ((uint64_t)(uintptr_t)values) % 16u != 0u || ((uint64_t)(uintptr_t)out) % 8u != 0u || ((uint64_t)(uintptr_t)weight) % 8u != 0u
     || !((const char*)(out + rows * length) <= (const char*)values || (const char*)(values + rows * length) <= (const char*)out)) {
        nn_base__matrix__rmsnorm_fp32_fp16_fp16(out, values, weight, length, rows, period, epsilon, overflowed);
        return;
    }
    /* each row cut as the one-row door cuts it — as many waves as the card holds at once, a row's share of them */
    const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t waves = (uint64_t)amd_rocm_base__zzpackage_resident((const void*)amd_rocm_base__zzprivate_norm_fp32_rows, threads, 0u)
                         * AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    uint64_t cuts = waves / rows;
    cuts = cuts < 1u ? 1u : cuts > held ? held : cuts;
    const uint64_t want = (rows * cuts + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &values, &weight, &length, &rows, &period, &cuts, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof length, sizeof rows, sizeof period, sizeof cuts, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_norm_fp32_rows, "amd_rocm_base__zzprivate_norm_fp32_rows", blocks, threads,
                        args, sizes, 9u);
}
static void nn_amd_rocm_base__vector__rmsnorm_fp32_fp16_fp16(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length, float epsilon,
                                                    unsigned int* overflowed) {
    const uint64_t held = (length / 4u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    if (length == 0u || length % 4u != 0u || held > AMD_ROCM_BASE__ZZPRIVATE_NORM_FP32_HELD || ((uint64_t)(uintptr_t)values) % 16u != 0u
     || ((uint64_t)(uintptr_t)out) % 8u != 0u || ((uint64_t)(uintptr_t)weight) % 8u != 0u) {
        nn_base__vector__rmsnorm_fp32_fp16_fp16(out, values, weight, length, epsilon, overflowed);
        return;
    }
    /* a wave a group of four a lane, as many waves as the card holds at once; a row written overflowed its own floats is one
     * wave's, as the halves' slices above */
    const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t waves = (uint64_t)amd_rocm_base__zzpackage_resident((const void*)amd_rocm_base__zzprivate_norm_fp32, threads, 0u)
                         * AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    uint64_t cuts = held < waves ? held : waves;
    if (!((const char*)(out + length) <= (const char*)values || (const char*)(values + length) <= (const char*)out)) cuts = 1u;
    const uint64_t want = (cuts + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &values, &weight, &length, &cuts, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof length, sizeof cuts, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_norm_fp32, "amd_rocm_base__zzprivate_norm_fp32", blocks, threads, args,
                        sizes, 7u);
}

/* ⭐ THE NORM AND ITS ROTATION IN ONE LAUNCH — `nn__vector__rmsnorm_hadamard_rotate`, a wave a 512-block of the row. nn's definition is the
 *   norm's door and then the rotation's (`nn/gpu/doors.cuh`); here each wave takes the whole row's sum of squares as a
 *   slice of `norm_slices` does — the same groups, the same parts, the same fold, so the same scale — norms its own 64
 *   groups as that slice writes them, and rotates the eight halves a lane now holds with the rotation's own butterfly,
 *   from the halves `o` receives. So `o` and `rot` are, to the bit, the two doors' — one launch and one read of `x`
 *   instead of two launches and the normed row read back. Rows `n` a multiple of 512 of up to 64 · `NORM_HELD` groups,
 *   16-byte aligned, `rot` apart from `o` and `x`; anything else is nn's two doors. */
template <uint32_t HELD>
static __device__ inline void amd_rocm_base__zzprivate_norm_rotate_wave(uint16_t* rotated, uint16_t* out, const uint16_t* values, const uint16_t* weight,
                                                                            const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t block = (uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS
                         + nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t groups = length / 8u, held = (groups + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    if (block * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK >= length) return;
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);
    const uint4* xr = (const uint4*)(const void*)values;
    const uint64_t g = block * AMD_ROCM_BASE__ZZPRIVATE_WAVE + lane;          /* this lane's group: its block's elements 8·lane … */
    const uint4 xa = xr[g], wa = ((const uint4*)(const void*)weight)[g];
    uint4 q[HELD];
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k) {
        const uint64_t gk = lane + (uint64_t)k * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        q[k] = k < held && gk < groups ? xr[gk] : none;
    }
    float part[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k)
        if (k < held) part[k % 4u] = amd_rocm_base__zzprivate_squares8(q[k], part[k % 4u]);
#pragma unroll
    for (uint32_t off = 1u; off < AMD_ROCM_BASE__ZZPRIVATE_WAVE; off <<= 1)
#pragma unroll
        for (uint32_t k = 0u; k < (HELD < 4u ? HELD : 4u); ++k) part[k] += amd_rocm_base__zzpackage_xor(part[k], off);
    const float scale = 1.0f / nn__silicon__sqrtf(((part[0] + part[1]) + (part[2] + part[3])) / (float)length + epsilon);
    const uint4 normed = amd_rocm_base__zzprivate_normed8(xa, wa, scale, overflowed);
    ((uint4*)(void*)out)[g] = normed;
    const uint32_t words[4] = { normed.x, normed.y, normed.z, normed.w };
    const uint32_t c0 = lane * AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH;
    float v[AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH];
#pragma unroll
    for (uint32_t e = 0u; e < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; ++e)
        v[e] = nn__silicon__half_to_float((uint16_t)(words[e / 2u] >> (16u * (e % 2u)))) * nn__silicon__half_to_float(sign[c0 + e]);
    amd_rocm_base__zzpackage_butterfly8(v, lane);
    const float inv = 1.0f / nn__silicon__sqrtf((float)AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK);
    uint16_t h[AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH];
#pragma unroll
    for (uint32_t e = 0u; e < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; ++e) h[e] = amd_rocm_base__zzpackage_to_half(v[e] * inv, overflowed);
    const uint64_t at = block * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK + c0;
#pragma unroll
    for (uint32_t e = 0u; e < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; ++e) rotated[at + e] = h[e];
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_norm_rotate_h4(uint16_t* rotated, uint16_t* out, const uint16_t* values,
        const uint16_t* weight, const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_norm_rotate_wave<4u>(rotated, out, values, weight, sign, length, epsilon, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_norm_rotate_h12(uint16_t* rotated, uint16_t* out, const uint16_t* values,
        const uint16_t* weight, const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_norm_rotate_wave<12u>(rotated, out, values, weight, sign, length, epsilon, overflowed);
}
/* ⭐ …AND OVER THE PACK'S LADDER — a row that is not whole 512-blocks, rotated as `nn__vector__hadamard_rotate` rotates it: its
 *   512-blocks, then a 256 when that much is left, then a 128 (2,304: four 512s and a 256; ▶ hadamard.cuh). A wave a
 *   block of the ladder: the whole row's sum of squares as the wave above takes it, so the same scale; then its own
 *   block normed with the norm's arithmetic, written to `o`, and rotated with the ladder's butterfly — a lane `E = block
 *   / 64` consecutive halves, two lanes to a group of eight at a 256, four at a 128. So `o` and `rot` are, to the bit, the
 *   norm's door and the ladder's: one launch and one read of `x` for two launches and the normed row read back. */
template <uint32_t E>
static __device__ inline void amd_rocm_base__zzprivate_norm_rotate_piece(uint16_t* rotated, uint16_t* out, const uint16_t* values, const uint16_t* weight,
                                                                             const uint16_t* sign, uint64_t at, float scale, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t first = at + (uint64_t)lane * E, g = first / 8u;
    const uint32_t sub = (uint32_t)(first % 8u);                              /* where in its group of eight the lane starts */
    const uint4 normed = amd_rocm_base__zzprivate_normed8(((const uint4*)(const void*)values)[g], ((const uint4*)(const void*)weight)[g], scale, overflowed);
    const uint32_t words[4] = { normed.x, normed.y, normed.z, normed.w };
    uint16_t nh[E];
    float v[E];
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        nh[e] = (uint16_t)(words[(sub + e) / 2u] >> (16u * ((sub + e) % 2u)));
        v[e] = nn__silicon__half_to_float(nh[e]) * nn__silicon__half_to_float(sign[lane * E + e]);
    }
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) out[first + e] = nh[e];
    amd_rocm_base__zzpackage_butterfly_of<E>(v, lane);
    const float inv = 1.0f / nn__silicon__sqrtf((float)(E * AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    uint16_t h[E];
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) h[e] = amd_rocm_base__zzpackage_to_half(v[e] * inv, overflowed);
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) rotated[first + e] = h[e];
}
template <uint32_t HELD>
static __device__ inline void amd_rocm_base__zzprivate_norm_rotate_ladder(uint16_t* rotated, uint16_t* out, const uint16_t* values, const uint16_t* weight,
                                                                              const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t unit = (uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS
                        + nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t whole = length / AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK, rest = length - whole * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK;
    const uint64_t units = whole + (rest >= 256u ? 1u : 0u) + (rest % 256u != 0u ? 1u : 0u);
    if (unit >= units) return;
    const uint64_t groups = length / 8u, held = (groups + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);
    const uint4* xr = (const uint4*)(const void*)values;
    uint4 q[HELD];
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k) {
        const uint64_t gk = lane + (uint64_t)k * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        q[k] = k < held && gk < groups ? xr[gk] : none;
    }
    float part[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k)
        if (k < held) part[k % 4u] = amd_rocm_base__zzprivate_squares8(q[k], part[k % 4u]);
#pragma unroll
    for (uint32_t off = 1u; off < AMD_ROCM_BASE__ZZPRIVATE_WAVE; off <<= 1)
#pragma unroll
        for (uint32_t k = 0u; k < (HELD < 4u ? HELD : 4u); ++k) part[k] += amd_rocm_base__zzpackage_xor(part[k], off);
    const float scale = 1.0f / nn__silicon__sqrtf(((part[0] + part[1]) + (part[2] + part[3])) / (float)length + epsilon);
    if (unit < whole)
        amd_rocm_base__zzprivate_norm_rotate_piece<8u>(rotated, out, values, weight, sign, unit * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK, scale, overflowed);
    else if (rest >= 256u && unit == whole)
        amd_rocm_base__zzprivate_norm_rotate_piece<4u>(rotated, out, values, weight, sign, whole * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK, scale, overflowed);
    else
        amd_rocm_base__zzprivate_norm_rotate_piece<2u>(rotated, out, values, weight, sign, whole * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK + (rest >= 256u ? 256u : 0u),
                                                       scale, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_norm_rotate_ladder_h4(uint16_t* rotated, uint16_t* out, const uint16_t* values,
        const uint16_t* weight, const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_norm_rotate_ladder<4u>(rotated, out, values, weight, sign, length, epsilon, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_norm_rotate_ladder_h12(uint16_t* rotated, uint16_t* out, const uint16_t* values,
        const uint16_t* weight, const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_norm_rotate_ladder<12u>(rotated, out, values, weight, sign, length, epsilon, overflowed);
}
static void nn_amd_rocm_base__vector__rmsnorm_hadamard_rotate(uint16_t* rotated, uint16_t* out, const uint16_t* values, const uint16_t* weight, const uint16_t* sign,
                                                      uint64_t length, float epsilon, unsigned int* overflowed) {
    const uint64_t held = (length / 8u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const bool apart = (rotated + length <= out || out + length <= rotated) && (rotated + length <= values || values + length <= rotated) && (out + length <= values || values + length <= out);
    /* the widths `nn__vector__hadamard_rotate` ladders (▶ hadamard.cuh) */
    const bool ladder = length % AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK != 0u && length % 128u == 0u
                     && (length > AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK || length == 128u || length == 256u);
    if (length == 0u || (length % AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK != 0u && !ladder) || held > AMD_ROCM_BASE__ZZPRIVATE_NORM_HELD || !apart
     || !amd_rocm_base__zzprivate_norm_fit(out, values, weight, length, length, length) || ((uint64_t)(uintptr_t)rotated) % 16u != 0u) {
        nn_base__vector__rmsnorm_hadamard_rotate(rotated, out, values, weight, sign, length, epsilon, overflowed);
        return;
    }
    if (ladder) {
        const void* kernel = held <= 4u ? (const void*)amd_rocm_base__zzprivate_norm_rotate_ladder_h4
                                        : (const void*)amd_rocm_base__zzprivate_norm_rotate_ladder_h12;
        const uint64_t whole = length / AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK, rest = length - whole * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK;
        const uint64_t units = whole + (rest >= 256u ? 1u : 0u) + (rest % 256u != 0u ? 1u : 0u);
        const uint32_t launch = (uint32_t)((units + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS);
        void* args[] = { &rotated, &out, &values, &weight, &sign, &length, &epsilon, &overflowed };
        const size_t sizes[] = { sizeof rotated, sizeof out, sizeof values, sizeof weight, sizeof sign, sizeof length, sizeof epsilon, sizeof overflowed };
        nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_norm_rotate_ladder", launch,
                            AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 8u);
        return;
    }
    const void* kernel = held <= 4u ? (const void*)amd_rocm_base__zzprivate_norm_rotate_h4
                                    : (const void*)amd_rocm_base__zzprivate_norm_rotate_h12;
    const uint64_t blocks = length / AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK;
    const uint32_t launch = (uint32_t)((blocks + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS);
    void* args[] = { &rotated, &out, &values, &weight, &sign, &length, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof rotated, sizeof out, sizeof values, sizeof weight, sizeof sign, sizeof length, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_norm_rotate", launch,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 8u);
}

/* ⭐ TWO NORMS AND THEIR PAIR'S ROTATION IN ONE LAUNCH — `nn__vector__rmsnorm_pair_hadamard_rotate`, a wave a 512-block of the pair. nn's
 *   definition is the norm's door on each row, then the rotation's over the two (`nn/gpu/doors.cuh`); here a wave takes the
 *   sum of squares of each row its block holds as a slice of `norm_slices` takes a row's — the same groups, parts and fold,
 *   so the same scale — norms the eight halves a lane holds with its own row's, and rotates them with the rotation's own
 *   butterfly from the halves `o` receives, as `norm_rotate_wave` does a row. A block across the two rows holds lanes of
 *   each. So `o` and `rot` are, to the bit, the three doors': one launch where they were three, the normed pair never
 *   read back. Rows of a multiple of 256 (the pair whole 512-blocks) of up to 64 · `NORM_HELD` groups, 16-byte aligned,
 *   `o` and `rot` apart from each other and from the rows; anything else is nn's three doors. */
template <uint32_t HELD>
static __device__ inline float amd_rocm_base__zzprivate_norm_scale(const uint16_t* values, uint64_t length, float epsilon) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t groups = length / 8u, held = (groups + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);
    const uint4* xr = (const uint4*)(const void*)values;
    uint4 q[HELD];
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k) {
        const uint64_t gk = lane + (uint64_t)k * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        q[k] = k < held && gk < groups ? xr[gk] : none;
    }
    float part[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k)
        if (k < held) part[k % 4u] = amd_rocm_base__zzprivate_squares8(q[k], part[k % 4u]);
#pragma unroll
    for (uint32_t off = 1u; off < AMD_ROCM_BASE__ZZPRIVATE_WAVE; off <<= 1)
#pragma unroll
        for (uint32_t k = 0u; k < (HELD < 4u ? HELD : 4u); ++k) part[k] += amd_rocm_base__zzpackage_xor(part[k], off);
    return 1.0f / nn__silicon__sqrtf(((part[0] + part[1]) + (part[2] + part[3])) / (float)length + epsilon);
}
template <uint32_t HELD>
static __device__ inline void amd_rocm_base__zzprivate_norm_pair_rotate_wave(uint16_t* rotated, uint16_t* out, const uint16_t* first, const uint16_t* y,
                                                                                 const uint16_t* weight, const uint16_t* sign, uint64_t length, float epsilon,
                                                                                 unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t block = (uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS
                         + nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    if (block * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK >= 2u * length) return;
    const uint64_t groups = length / 8u;
    const uint64_t g = block * AMD_ROCM_BASE__ZZPRIVATE_WAVE + lane;          /* this lane's group of the pair: its elements 8·g … */
    const bool second = g >= groups;
    const uint64_t own = second ? g - groups : g;                               /* …the group `own` of its own row */
    const uint4 xa = ((const uint4*)(const void*)(second ? y : first))[own], wa = ((const uint4*)(const void*)weight)[own];
    /* the scale of each row the block holds — the same for every lane of the wave, so each wave reads only its rows */
    const float sx = block * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK < length ? amd_rocm_base__zzprivate_norm_scale<HELD>(first, length, epsilon) : 0.0f;
    const float sy = (block + 1u) * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK > length ? amd_rocm_base__zzprivate_norm_scale<HELD>(y, length, epsilon) : 0.0f;
    const uint4 normed = amd_rocm_base__zzprivate_normed8(xa, wa, second ? sy : sx, overflowed);
    ((uint4*)(void*)out)[g] = normed;
    const uint32_t words[4] = { normed.x, normed.y, normed.z, normed.w };
    const uint32_t c0 = lane * AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH;
    float v[AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH];
#pragma unroll
    for (uint32_t e = 0u; e < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; ++e)
        v[e] = nn__silicon__half_to_float((uint16_t)(words[e / 2u] >> (16u * (e % 2u)))) * nn__silicon__half_to_float(sign[c0 + e]);
    amd_rocm_base__zzpackage_butterfly8(v, lane);
    const float inv = 1.0f / nn__silicon__sqrtf((float)AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK);
    uint16_t h[AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH];
#pragma unroll
    for (uint32_t e = 0u; e < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; ++e) h[e] = amd_rocm_base__zzpackage_to_half(v[e] * inv, overflowed);
    const uint64_t at = block * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK + c0;
#pragma unroll
    for (uint32_t e = 0u; e < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; ++e) rotated[at + e] = h[e];
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_norm_pair_rotate_h4(uint16_t* rotated, uint16_t* out, const uint16_t* first,
        const uint16_t* second, const uint16_t* weight, const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_norm_pair_rotate_wave<4u>(rotated, out, first, second, weight, sign, length, epsilon, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_norm_pair_rotate_h12(uint16_t* rotated, uint16_t* out, const uint16_t* first,
        const uint16_t* second, const uint16_t* weight, const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_norm_pair_rotate_wave<12u>(rotated, out, first, second, weight, sign, length, epsilon, overflowed);
}
static void nn_amd_rocm_base__vector__rmsnorm_pair_hadamard_rotate(uint16_t* rotated, uint16_t* out, const uint16_t* first, const uint16_t* second, const uint16_t* weight,
                                                           const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    const uint64_t held = (length / 8u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE, pair = 2u * length;
    const bool apart = (rotated + pair <= out || out + pair <= rotated) && (rotated + pair <= first || first + length <= rotated) && (rotated + pair <= second || second + length <= rotated)
                    && (out + pair <= first || first + length <= out) && (out + pair <= second || second + length <= out);
    if (length == 0u || pair % AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK != 0u || held > AMD_ROCM_BASE__ZZPRIVATE_NORM_HELD || !apart
     || !amd_rocm_base__zzprivate_norm_fit(out, first, weight, length, length, length) || ((uint64_t)(uintptr_t)second) % 16u != 0u
     || ((uint64_t)(uintptr_t)rotated) % 16u != 0u) {
        nn_base__vector__rmsnorm_pair_hadamard_rotate(rotated, out, first, second, weight, sign, length, epsilon, overflowed);
        return;
    }
    const void* kernel = held <= 4u ? (const void*)amd_rocm_base__zzprivate_norm_pair_rotate_h4
                                    : (const void*)amd_rocm_base__zzprivate_norm_pair_rotate_h12;
    const uint64_t blocks = pair / AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK;
    const uint32_t launch = (uint32_t)((blocks + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS);
    void* args[] = { &rotated, &out, &first, &second, &weight, &sign, &length, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof rotated, sizeof out, sizeof first, sizeof second, sizeof weight, sizeof sign, sizeof length, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_norm_pair_rotate", launch,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 9u);
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_PRIMITIVES_CUH */
