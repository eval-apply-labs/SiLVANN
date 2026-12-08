#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_HADAMARD_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_HADAMARD_CUH
/* ══ hadamard's DOORS, RUN FASTER — amd_rocm_base ══════════════════════════════════════════════════════════════════
 * nn's hadamard doors (`nn/cpu/opcodes/hadamard__abi.cuh`), where this family covers them: the rotation over blocks
 * of 512, and over blocks of 64, 128, 256 or 512 at a head's width. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ── THE ROTATION — a wave a 512-block, the butterfly through shuffles ────────────────────────────────
 * nn's definition (`nn/gpu/kernels/kernels.cuh`): `out = H·(S ⊙ in) / √b` over blocks of 512, the sign vector
 * starting afresh at each block; the generic body sums each output directly, one lane an output. Here a WAVE
 * takes a block and each lane holds 8 consecutive elements: the stages that pair elements under 8 apart
 * are done inside a lane's registers, and the six that pair them 8..256 apart swap across lanes with a
 * shuffle — no barrier, since a wave's shuffle waits on nothing outside the wave. O(b log b) work against the
 * direct sum's O(b²), in fp32 and rounded to a half once, as the generic body is. Covers `n` a multiple of 512
 * with `out` apart from `in`; anything else is the generic door, whose in-place butterfly defines that case.
 * `MEASURED` (rocprof over test/src_gemv_27b_bench.cpp, gfx906): 6.2 us a call at every width a model rotates, against an
 * empty launch's 2.1; 3.5-4.3 with the conversion above and the shuffles inside a row on DPP, the same bits. */
#define AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK 512u
#define AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH  8u       /* elements a lane holds: 512 / 64 */

/* The butterfly of a 512-block whose lane `lane` holds elements `8·lane … 8·lane + 7` in `v`: the three stages inside a lane,
 * the six across lanes. Unscaled; the caller divides by √512 and rounds. */
static __device__ __forceinline__ void amd_rocm_base__zzpackage_butterfly8(float* vector, uint32_t lane) {
#pragma unroll
    for (uint32_t h = 1u; h < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; h <<= 1) {          /* inside the lane */
#pragma unroll
        for (uint32_t e = 0u; e < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; ++e) {
            if ((e & h) == 0u) {
                const float x = vector[e], y = vector[e + h];
                vector[e] = x + y;
                vector[e + h] = x - y;
            }
        }
    }
#pragma unroll
    for (uint32_t m = 1u; m < AMD_ROCM_BASE__ZZPRIVATE_WAVE; m <<= 1) {              /* across lanes */
        const bool low = (lane & m) == 0u;
#pragma unroll
        for (uint32_t e = 0u; e < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; ++e) {
            const float other = amd_rocm_base__zzpackage_xor(vector[e], m);
            vector[e] = low ? vector[e] + other : other - vector[e];
        }
    }
}

/* The butterfly of a block of `E · 64` whose lane `lane` holds elements `E·lane … E·lane + E − 1` in `v` — the stages
 * of `hadamard_at` below on values already in registers, in its order, so a block of 128 or 256 rotated from them is the
 * ladder's to the bit (and a 512 `butterfly8`'s). Unscaled. */
template <uint32_t E>
static __device__ __forceinline__ void amd_rocm_base__zzpackage_butterfly_of(float* vector, uint32_t lane) {
#pragma unroll
    for (uint32_t h = 1u; h < E; h <<= 1) {                                         /* inside the lane */
#pragma unroll
        for (uint32_t e = 0u; e < E; ++e) {
            if ((e & h) == 0u) {
                const float x = vector[e], y = vector[e + h];
                vector[e] = x + y;
                vector[e + h] = x - y;
            }
        }
    }
#pragma unroll
    for (uint32_t m = 1u; m < AMD_ROCM_BASE__ZZPRIVATE_WAVE; m <<= 1) {         /* across lanes */
        const bool low = (lane & m) == 0u;
#pragma unroll
        for (uint32_t e = 0u; e < E; ++e) {
            const float other = amd_rocm_base__zzpackage_xor(vector[e], m);
            vector[e] = low ? vector[e] + other : other - vector[e];
        }
    }
}

static __device__ inline void amd_rocm_base__zzprivate_rotate_block(uint16_t* out, const uint16_t* in, const uint16_t* sign,
                                                                        uint64_t blocks, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t block = nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS
                         + nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    if (block >= blocks) return;
    const uint64_t at = block * AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK;
    const uint32_t c0 = lane * AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH;
    float v[AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH];
#pragma unroll
    for (uint32_t e = 0u; e < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; ++e)
        v[e] = nn__silicon__half_to_float(in[at + c0 + e]) * nn__silicon__half_to_float(sign[c0 + e]);
    amd_rocm_base__zzpackage_butterfly8(v, lane);
    const float inv = 1.0f / nn__silicon__sqrtf((float)AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK);
    /* every half made before any is written, so the eight leave as one write */
    uint16_t h[AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH];
#pragma unroll
    for (uint32_t e = 0u; e < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; ++e) h[e] = amd_rocm_base__zzpackage_to_half(v[e] * inv, overflowed);
#pragma unroll
    for (uint32_t e = 0u; e < AMD_ROCM_BASE__ZZPRIVATE_ROT_EACH; ++e) out[at + c0 + e] = h[e];
}

static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_rotate(uint16_t* out, const uint16_t* in,
                                                                                             const uint16_t* sign, uint64_t blocks,
                                                                                             unsigned int* overflowed) {
    amd_rocm_base__zzprivate_rotate_block(out, in, sign, blocks, overflowed);
}

static void nn_amd_rocm_base__matrix__hadamard_ladder(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t cols,
                                                            uint64_t rows, unsigned int* over);   /* below */

/* ⭐ THE ROTATION of whole 512-blocks, `out` apart from `in`; a length of 128 or 256, or of 512-blocks and then a 256 and a
 *   128 for what is left — the blocks nn's body cuts it into (DeepSeek's q rank of 1,280, its experts' 2,304) — as the
 *   ladder's one row: `MEASURED` with rocprof on DeepSeek's chunk (node03), nn's body 43 us a call at those lengths. Anything
 *   else is the generic door. */
static void nn_amd_rocm_base__vector__hadamard_rotate(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t length,
                                                       unsigned int* overflowed) {
    const bool apart = out + length <= in || in + length <= out;
    if (length % AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK != 0u && length % 128u == 0u && (length > AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK || length == 128u || length == 256u)
     && apart) {
        nn_amd_rocm_base__matrix__hadamard_ladder(out, in, sign, length, 1u, overflowed);
        return;
    }
    if (length == 0u || length % AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK != 0u || !apart) {
        nn_base__vector__hadamard_rotate(out, in, sign, length, overflowed);
        return;
    }
    uint64_t blocks = length / AMD_ROCM_BASE__ZZPRIVATE_ROT_BLOCK;
    const uint64_t want = (blocks + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t launch = want > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)want;
    void* args[] = { &out, &in, &sign, &blocks, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof in, sizeof sign, sizeof blocks, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_rotate, "amd_rocm_base__zzprivate_rotate", launch,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 5u);
}

/* ⭐ THE ROTATION OF ANY BLOCK OF 128, 256 OR 512 — `nn__vector__hadamard_blocks`, the rotation's own shape at a head's width. nn's
 *   generic body gives a lane an output and sums its block directly, 256 terms at a head of 256: `MEASURED` 55 us a call
 *   under rocprof, and a 27B prompt row makes two a layer for its keys and values. Here a WAVE takes a block, each lane
 *   `E = block / 64` consecutive elements, and the butterfly is the 512-block's above: the stages under `E` apart in a
 *   lane's registers, the rest across lanes by shuffles. `inverse` leaves the input unsigned and signs the output, as
 *   nn's body does. A wave reads its whole block before it writes any of it, so `out` may be `in`. */
/* One block of `E · 64` from `at`, a wave's: what `hadamard_block` below and the ladder's rows run. */
template <uint32_t E>
static __device__ __forceinline__ void amd_rocm_base__zzpackage_hadamard_at(uint16_t* out, const uint16_t* in, uint64_t at,
                                                                       const uint16_t* sign, uint64_t inverse, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t B = E * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t c0 = lane * E;
    /* the lane's halves and signs read once, before either use, so each is one read: read where they are used, under
     * `inverse`, they are 3·E reads of two bytes, and a block of 512 6.3 us against 3.7 this way (`MEASURED`, back to back) */
    uint16_t xh[E], sh[E];
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) { xh[e] = in[at + c0 + e]; sh[e] = sign[c0 + e]; }
    float v[E];
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        v[e] = nn__silicon__half_to_float(xh[e]);
        if (inverse == 0u) v[e] *= nn__silicon__half_to_float(sh[e]);
    }
#pragma unroll
    for (uint32_t h = 1u; h < E; h <<= 1) {                                         /* inside the lane */
#pragma unroll
        for (uint32_t e = 0u; e < E; ++e) {
            if ((e & h) == 0u) {
                const float x = v[e], y = v[e + h];
                v[e] = x + y;
                v[e + h] = x - y;
            }
        }
    }
#pragma unroll
    for (uint32_t m = 1u; m < AMD_ROCM_BASE__ZZPRIVATE_WAVE; m <<= 1) {         /* across lanes */
        const bool low = (lane & m) == 0u;
#pragma unroll
        for (uint32_t e = 0u; e < E; ++e) {
            const float other = amd_rocm_base__zzpackage_xor(v[e], m);
            v[e] = low ? v[e] + other : other - v[e];
        }
    }
    const float norm = 1.0f / nn__silicon__sqrtf((float)B);
    uint16_t o[E];
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) {
        float r = v[e] * norm;
        if (inverse != 0u) r *= nn__silicon__half_to_float(sh[e]);
        o[e] = amd_rocm_base__zzpackage_to_half(r, overflowed);
    }
#pragma unroll
    for (uint32_t e = 0u; e < E; ++e) out[at + c0 + e] = o[e];
}
template <uint32_t E>
static __device__ inline void amd_rocm_base__zzprivate_hadamard_block(uint16_t* out, const uint16_t* in, const uint16_t* sign,
                                                                          uint64_t blocks, uint64_t inverse, unsigned int* overflowed) {
    const uint64_t block = nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS
                         + nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    if (block >= blocks) return;
    const uint32_t B = E * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    amd_rocm_base__zzpackage_hadamard_at<E>(out, in, block * B, sign, inverse, overflowed);
}

static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hadamard_e1(uint16_t* out, const uint16_t* in, const uint16_t* sign,
                                                                                                  uint64_t blocks, uint64_t inverse, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hadamard_block<1u>(out, in, sign, blocks, inverse, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hadamard_e2(uint16_t* out, const uint16_t* in, const uint16_t* sign,
                                                                                                  uint64_t blocks, uint64_t inverse, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hadamard_block<2u>(out, in, sign, blocks, inverse, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hadamard_e4(uint16_t* out, const uint16_t* in, const uint16_t* sign,
                                                                                                  uint64_t blocks, uint64_t inverse, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hadamard_block<4u>(out, in, sign, blocks, inverse, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_hadamard_e8(uint16_t* out, const uint16_t* in, const uint16_t* sign,
                                                                                                  uint64_t blocks, uint64_t inverse, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_hadamard_block<8u>(out, in, sign, blocks, inverse, overflowed);
}

/* ⭐ `nn__vector__hadamard_blocks` over whole blocks of 64, 128, 256 or 512, `out` either `in` or apart from it; anything else is the
 *   generic door. A block of 64 is a lane an element, every stage across lanes — Inkling 2's message gate rotates its
 *   rank of 64 so: `MEASURED` (rocprof on the model, node03's MI50) nn's body 14.8 µs a call there, 96 calls a token; the
 *   door bench 16.1 µs back to back for nn's body, 2.3 for this. Like the other sizes it sums in the butterfly's order,
 *   not nn's direct one: within a half's step of nn's host body (the bench), and in the model not nn's bits (`MEASURED`,
 *   measurements/2026-11-24_nn207_inkling2_rates_node03.md ⑪). */
static void nn_amd_rocm_base__vector__hadamard_blocks(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t length,
                                                       uint64_t block, uint64_t inverse, unsigned int* overflowed) {
    const bool apart = out == in || out + length <= in || in + length <= out;
    if (length == 0u || (block != 64u && block != 128u && block != 256u && block != 512u) || length % block != 0u || !apart) {
        nn_base__vector__hadamard_blocks(out, in, sign, length, block, inverse, overflowed);
        return;
    }
    uint64_t blocks = length / block;
    const void* kernel = block == 64u  ? (const void*)amd_rocm_base__zzprivate_hadamard_e1
                       : block == 128u ? (const void*)amd_rocm_base__zzprivate_hadamard_e2
                       : block == 256u ? (const void*)amd_rocm_base__zzprivate_hadamard_e4
                       :                 (const void*)amd_rocm_base__zzprivate_hadamard_e8;
    const uint64_t want = (blocks + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t launch = want > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)want;
    void* args[] = { &out, &in, &sign, &blocks, &inverse, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof in, sizeof sign, sizeof blocks, sizeof inverse, sizeof overflowed };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_hadamard", launch,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 6u);
}

/* ⭐ THE PACK'S LADDER, ROW BY ROW — `nn__matrix__hadamard_ladder`: each row of `cols` rotated in blocks of 512, then a 256 when
 *   at least that much is left, then a 128 (a row of 1152: 512 · 512 · 128), each block's signs from the vector's start,
 *   as the packer rotated a matrix that wide. nn's generic body gives a lane an output and sums its whole block directly
 *   — `MEASURED` (rocprof, node03, the 27B's tower at 16,384 patches): 3.1 s of a 16.6 s picture. Here a wave takes a
 *   block of a row, the butterfly of `nn__vector__hadamard_blocks` above. Rows whose width is whole 128s; anything else is nn's. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_ladder(uint16_t* out, const uint16_t* in,
                                                                                             const uint16_t* sign, uint64_t columns,
                                                                                             uint64_t rows, unsigned int* overflowed) {
    const uint64_t whole = columns / 512u, rest = columns - whole * 512u;
    const uint64_t units = whole + (rest >= 256u ? 1u : 0u) + (rest % 256u != 0u ? 1u : 0u);
    for (uint64_t u = nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
         u < rows * units; u += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
        const uint64_t row = u / units, j = u - row * units, at = row * columns;
        if (j < whole)
            amd_rocm_base__zzpackage_hadamard_at<8u>(out, in, at + j * 512u, sign, 0u, overflowed);
        else if (rest >= 256u && j == whole)
            amd_rocm_base__zzpackage_hadamard_at<4u>(out, in, at + whole * 512u, sign, 0u, overflowed);
        else
            amd_rocm_base__zzpackage_hadamard_at<2u>(out, in, at + whole * 512u + (rest >= 256u ? 256u : 0u), sign, 0u, overflowed);
    }
}
static void nn_amd_rocm_base__matrix__hadamard_ladder(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t columns,
                                                            uint64_t rows, unsigned int* overflowed) {
    /* ⛳ APART, as nn's body asks: in place, 1,664 wide, the card's answer is not the host body's (`MEASURED` node03,
     *   scripts/src_abi_verbs_on_device.sh through `nn__vector__hadamard_rotate`, 5,164 ulp) — so it is nn's generic door */
    const uint64_t n = columns * rows;
    const bool apart = out + n <= in || in + n <= out;
    if (columns == 0u || rows == 0u || columns % 128u != 0u || !apart) {
        nn_base__matrix__hadamard_ladder(out, in, sign, columns, rows, overflowed);
        return;
    }
    const uint64_t units = rows * (columns / 512u + (columns % 512u >= 256u ? 1u : 0u) + (columns % 256u != 0u ? 1u : 0u));
    const uint64_t want = (units + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t launch = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &in, &sign, &columns, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof in, sizeof sign, sizeof columns, sizeof rows, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_ladder, "amd_rocm_base__zzprivate_ladder", launch,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 6u);
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_HADAMARD_CUH */
