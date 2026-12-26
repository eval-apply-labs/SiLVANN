#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_TURBOQUANT_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_TURBOQUANT_CUH
/* ══ turboquant's DOORS, RUN FASTER — amd_rocm_base ════════════════════════════════════════════════════════════════
 * nn's turboquant doors (`nn/cpu/opcodes/turboquant__abi.cuh`), where this family covers them: the gemv at 4 and 8
 * bits, exact and in int8, and at 16 bits; the gemv over several matrices, and their weighted sum onto a residual;
 * and the gemv over an `x` wider than the lanes hold. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ── THE int8 GEMV AT 4 BITS — the card's four-way int8 dot product ─────────────────────────────────────
 * nn's definition (`nn/gpu/kernels/kernels.cuh`, the int8 gemv): x in blocks of 32 columns, quantised by
 * nn's own `zzabi_quantise`; the levels as int8; each block's products summed exactly in int32, then its
 * float scale; the row's scale / 127 once the row is summed. What is this family's own:
 *   · one WAVE a row, four rows a block, a lane a block of 32 columns — `lane`, `lane + 64`, … — and each
 *     lane quantises its own blocks of `x` once, into registers, so nothing is shared between lanes but the
 *     row's sum, and there is no barrier: the wave's sum is a shuffle
 *   · the sixteen levels in four registers, and eight codes' levels in two `v_perm_b32` a half: a nibble's
 *     low three bits pick a byte from one pair of registers or the other, and its top bit picks the pair
 *   · four products at a time: `v_dot4_i32_i8`, which gfx906 and gfx908 have, or RDNA's `v_dot4_i32_iu8` with both
 *     operands signed (the Radeons `amd_rocm10` takes); any other target sums the four itself, to the same integer
 * The integer sums are the generic body's exactly; the float sum over blocks is taken in another order. */
#define AMD_ROCM_BASE__ZZPRIVATE_HELD      4u        /* blocks of x a lane holds: up to 64 · 4 · 32 = 8192 columns */

/* ⭐ EIGHT CODES — a word of a row, low nibble first — as four registers of two fp16 levels, in the order
 *   (c0,c2) (c4,c6) (c1,c3) (c5,c7). The even codes are the word's low nibbles and the odd its high ones, so one mask
 *   puts each set four codes a byte. nn's sixteen levels are symmetric — `level[15 - c]` is `level[c]` with its sign
 *   turned — so only the eight positive ones are held, `low` and `high` their low and high bytes in two registers
 *   each: one exclusive-or over the whole word turns every code into its level's place among the eight and leaves,
 *   in the nibble's top bit, whether the level is negative, which `v_and_or_b32` puts into the high byte. Where a
 *   code's top bit chose between two lookups with a byte mask, it was 27 instructions for eight codes; this is 18.
 *   The caller holds `x` in the same order. */
static __device__ inline void amd_rocm_base__zzprivate_levels8(const uint32_t* low, const uint32_t* high, uint32_t word,
                                                                  uint32_t* pairs) {
    const uint32_t tops = word & 0x88888888u;                     /* 8 in each nibble whose level is positive */
    /* each nibble c becomes: its place k among the positive levels (c - 8, or 7 - c), and 8 where c < 8 */
    const uint32_t w = ~(word ^ (tops - (tops >> 3)));
#pragma unroll
    for (uint32_t s = 0u; s < 2u; ++s) {
        const uint32_t n = s == 0u ? w : w >> 4;
        const uint32_t pick = n & 0x07070707u;
        const uint32_t sign = (s == 0u ? w << 4 : w) & 0x80808080u;
        const uint32_t lo = __builtin_amdgcn_perm(low[1], low[0], pick);
        const uint32_t hi = __builtin_amdgcn_perm(high[1], high[0], pick) | sign;
        pairs[2u * s + 0u] = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
        pairs[2u * s + 1u] = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
    }
}
/* `x`'s eight halves at `at` in levels8's order: (x0,x2) (x4,x6) (x1,x3) (x5,x7). */
static __device__ inline void amd_rocm_base__zzprivate_x8(const uint16_t* at, uint32_t* out) {
    out[0] = (uint32_t)at[0] | ((uint32_t)at[2] << 16);
    out[1] = (uint32_t)at[4] | ((uint32_t)at[6] << 16);
    out[2] = (uint32_t)at[1] | ((uint32_t)at[3] << 16);
    out[3] = (uint32_t)at[5] | ((uint32_t)at[7] << 16);
}

static __device__ inline void amd_rocm_base__zzprivate_int8_rows4(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                      const uint16_t* values, uint64_t rows, uint64_t cols,
                                                                      unsigned int* overflowed) {
    const int8_t* table = nn_base__turboquant__levels_int8(4u);
    uint32_t lev[4];
    for (uint32_t w = 0u; w < 4u; ++w)
        lev[w] = (uint32_t)(uint8_t)table[4u * w] | ((uint32_t)(uint8_t)table[4u * w + 1u] << 8)
               | ((uint32_t)(uint8_t)table[4u * w + 2u] << 16) | ((uint32_t)(uint8_t)table[4u * w + 3u] << 24);
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t blocks = cols / 32u, row_bytes = cols / 2u;
    uint32_t q[AMD_ROCM_BASE__ZZPRIVATE_HELD][8];
    float s[AMD_ROCM_BASE__ZZPRIVATE_HELD];
#pragma unroll
    for (uint32_t k = 0u; k < AMD_ROCM_BASE__ZZPRIVATE_HELD; ++k) {
        const uint64_t b = lane + (uint64_t)k * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        s[k] = b < blocks ? nn_base__turboquant__quantise(values, b * 32u, q[k]) : 0.0f;
    }
    for (uint64_t r = nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; r < rows;
         r += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
        const uint8_t* row = weights + r * row_bytes;
        float part = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < AMD_ROCM_BASE__ZZPRIVATE_HELD; ++k) {
            const uint64_t b = lane + (uint64_t)k * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
            if (b < blocks) {
                const uint64_t* codes = (const uint64_t*)(row + b * 16u);    /* 32 columns: 16 bytes */
                int32_t acc = 0;
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint64_t c = codes[e];
                    acc = amd_rocm_base__zzpackage_dot4(amd_rocm_base__zzpackage_levels4(lev, (uint32_t)c), q[k][4u * e + 0u], acc);
                    acc = amd_rocm_base__zzpackage_dot4(amd_rocm_base__zzpackage_levels4(lev, (uint32_t)(c >> 16)), q[k][4u * e + 1u], acc);
                    acc = amd_rocm_base__zzpackage_dot4(amd_rocm_base__zzpackage_levels4(lev, (uint32_t)(c >> 32)), q[k][4u * e + 2u], acc);
                    acc = amd_rocm_base__zzpackage_dot4(amd_rocm_base__zzpackage_levels4(lev, (uint32_t)(c >> 48)), q[k][4u * e + 3u], acc);
                }
                part += (float)acc * s[k];
            }
        }
        for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; off > 0u; off >>= 1) part += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(part, (int)off);
        if (lane == 0u) {
            const float scale = nn__silicon__half_to_float(
                                    (uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
            out[r] = nn_base__half__from_float(part * scale / 127.0f, overflowed);
        }
    }
}

static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_int8_4(uint16_t* out, const uint8_t* weights,
                                                                                             const uint8_t* scales, const uint16_t* values,
                                                                                             uint64_t rows, uint64_t columns,
                                                                                             unsigned int* overflowed) {
    amd_rocm_base__zzprivate_int8_rows4(out, weights, scales, values, rows, columns, overflowed);
}

/* ── THE EXACT GEMV AT 4 BITS — the same row, in fp32 ──────────────────────────────────────────────────
 * nn's definition: each code's fp16 level times its fp16 `x`, summed in fp32, times the row's scale. The
 * same shape as the int8 route above — a wave a row, a lane's blocks of `x` held in registers (as halves,
 * two a register), the levels found by `v_perm_b32` — and two things of its own:
 *   · a level is two bytes, so the sixteen are held as two byte tables of four registers each, the low
 *     bytes and the high; one nibble lookup into each gives four levels' two halves, and one more
 *     `v_perm_b32` interleaves them into two registers of two fp16 levels
 *   · two products at a time: `v_dot2_f32_f16`, which gfx906 and gfx908 have — a product of two halves is
 *     exact in fp32, so only the order of the sum differs from the generic body; any other target widens
 *     the halves and multiplies them itself */

/* ⭐ `x` IN SHARED MEMORY, ONCE A BLOCK: a lane held its blocks of `x` in registers — 48 of a 5120-wide row's 124 —
 *   which left room for two waves a SIMD, too few to cover a row's loads. The block's four waves write `x` once,
 *   in levels8's order, wait for each other once, and each lane then reads eight columns' halves in one 16-byte
 *   read. The one barrier is before the first row, so nothing waits on it once the rows begin. */
#define AMD_ROCM_BASE__ZZPRIVATE_X_SHARED  8192u     /* columns `x` may have: 16 KB of halves */
/* The blocks of 32 columns a lane holds for a row of `cols`, which picks the kernel and sizes its room. */
static __device__ __host__ inline uint64_t amd_rocm_base__zzprivate_held(uint64_t columns) {
    return (columns / 32u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
}
/* The room a block's kernel is given, sized to the call: `x`'s halves as `stage_x` lays them out, then nn's 256 8-bit
 * levels where a kernel reads them. A row of 5120 is then 12.5 KB, where a room of the widest row allowed only three
 * blocks a CU. */
static inline size_t amd_rocm_base__zzprivate_room_bytes(uint64_t columns) {
    return (size_t)amd_rocm_base__zzprivate_held(columns) * AMD_ROCM_BASE__ZZPRIVATE_WAVE * 64u + 512u;
}
/* ⭐ `x` WRITTEN WORD-MAJOR: eight columns `q` of block `b` at `xs[q * HELD * 64 + b]`, so the lanes of a wave, which hold
 *   consecutive blocks, read consecutive 16 bytes. Laid out block-major, a lane's four reads are 64 bytes from its
 *   neighbour's and a wave's 16-byte read meets only 8 of the 32 banks: `MEASURED` (rocprof, the 27B's shapes on one
 *   MI50) shared memory stalled on its banks 36-46% of the time in every 4-bit row kernel, against 0.3-2.3% word-major,
 *   and the 8-bit head took 2571 us against 2050. Each word's run is as long as the kernel's blocks, `HELD * 64`,
 *   whatever the row's width, so every read is one register and a constant offset; the blocks past the row's end hold
 *   zeros. */
template <uint32_t HELD>
static __device__ inline void amd_rocm_base__zzprivate_stage_x(uint4* xs, const uint16_t* values, uint64_t columns) {
    const uint32_t S = HELD * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t blocks = columns / 32u;
    for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 4u * S; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
        const uint32_t q = e / S, b = e % S;
        uint32_t v[4] = { 0u, 0u, 0u, 0u };
        if (b < blocks) amd_rocm_base__zzprivate_x8(values + 32u * (uint64_t)b + 8u * q, v);
        xs[e] = make_uint4(v[0], v[1], v[2], v[3]);
    }
}

/* ⭐ A ROW'S CODES ARE SAID TO BE IN THE CARD'S MEMORY — the type carries it: an address made from an integer, as a matrix
 *   taken from the groups' table is, is otherwise read with flat instructions, and a flat read is counted with shared
 *   memory's, so every wait for `x` waited for the codes too. */
typedef const __attribute__((address_space(1))) uint8_t amd_rocm_base__global_byte;
typedef const __attribute__((address_space(1))) uint64_t amd_rocm_base__global_word;
/* An answer's place in the card's memory, written as global memory: a pointer made from an integer is otherwise a flat one,
 *   and on gfx906 a flat store counts against the shared memory's wait too, so a row's store held up the next row's reads of
 *   the staged `x` and the levels. */
typedef __attribute__((address_space(1))) uint16_t amd_rocm_base__global_half;
typedef __attribute__((address_space(1))) float amd_rocm_base__global_float;
static __device__ inline amd_rocm_base__global_byte* amd_rocm_base__zzprivate_global(uint64_t at) {
    return (amd_rocm_base__global_byte*)(uintptr_t)at;
}

/* ⭐ A LANE'S PART OF ONE ROW AT 4 BITS — its blocks of the row's codes and of `x`, each block's sixteen products summed
 *   on their own and then onto the row's. `last` is where the lane's last block starts, and `real` whether that block is
 *   in the row: a block past the row's end reads the row's first codes and is weighed by zeros, so every load is
 *   unconditional and a row's loads are issued together. Every block but the last is in the row, since a kernel holds
 *   the fewest blocks its width needs. The word loop is unrolled, so a word is a register and not a selection. */
template <uint32_t HELD>
static __device__ inline float amd_rocm_base__zzprivate_part4(amd_rocm_base__global_byte* row, uint32_t last, bool real, const uint4* xs,
                                                                 uint32_t lane, const uint32_t* low, const uint32_t* high) {
    const uint32_t S = HELD * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    uint64_t cur[HELD][2];
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k) {
        amd_rocm_base__global_word* c = (amd_rocm_base__global_word*)(row + (k + 1u < HELD ? (lane + k * AMD_ROCM_BASE__ZZPRIVATE_WAVE) * 16u : last));
        cur[k][0] = c[0]; cur[k][1] = c[1];
    }
    float part = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k) {
        float sub = 0.0f;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {                             /* eight columns at a time */
            uint32_t pairs[4];
            amd_rocm_base__zzprivate_levels8(low, high, (uint32_t)(cur[k][q / 2u] >> (32u * (q % 2u))), pairs);
            const uint4 xv = xs[q * S + k * AMD_ROCM_BASE__ZZPRIVATE_WAVE + lane];
            sub = amd_rocm_base__zzpackage_dot2(pairs[0], xv.x, sub);
            sub = amd_rocm_base__zzpackage_dot2(pairs[1], xv.y, sub);
            sub = amd_rocm_base__zzpackage_dot2(pairs[2], xv.z, sub);
            sub = amd_rocm_base__zzpackage_dot2(pairs[3], xv.w, sub);
        }
        part += (k + 1u < HELD || real) ? sub : 0.0f;
    }
    return part;
}
/* One block's sixteen products at 4 bits, `x` from shared memory at block `b` of every word's run. */
template <uint32_t HELD>
static __device__ inline float amd_rocm_base__zzprivate_block4(const uint64_t* cur, const uint4* xs, uint32_t b,
                                                                  const uint32_t* low, const uint32_t* high) {
    const uint32_t S = HELD * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    float sub = 0.0f;
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        uint32_t pairs[4];
        amd_rocm_base__zzprivate_levels8(low, high, (uint32_t)(cur[q / 2u] >> (32u * (q % 2u))), pairs);
        const uint4 xv = xs[q * S + b];
        sub = amd_rocm_base__zzpackage_dot2(pairs[0], xv.x, sub);
        sub = amd_rocm_base__zzpackage_dot2(pairs[1], xv.y, sub);
        sub = amd_rocm_base__zzpackage_dot2(pairs[2], xv.z, sub);
        sub = amd_rocm_base__zzpackage_dot2(pairs[3], xv.w, sub);
    }
    return sub;
}
/* ⭐ TWO ROWS AT ONCE, AND THE LAST BLOCK SHARED — both rows' codes loaded before either is decoded, so a wave has twice the
 *   bytes in flight. Where a row's last blocks fill no more than half the wave (`split`: the 27B's 5120 columns are 160
 *   blocks, 32 of them in the third run), the lower half of the wave takes the first row's last block and the upper half
 *   the second's, and one exchange 32 lanes apart hands each lower lane the second row's, where otherwise half the wave
 *   decodes a block it then weighs by zero, a sixth of all the decoding at that width. `last` is the lane's last block —
 *   counted from its half when split — and `real` whether it is in the row. Each lane computes each block exactly as
 *   part4 does and adds it in part4's order, so each row's sum is part4's to the bit. */
template <uint32_t HELD>
static __device__ inline void amd_rocm_base__zzprivate_part4x2(amd_rocm_base__global_byte* row0, amd_rocm_base__global_byte* row1, bool split, uint32_t last,
                                                                  bool real, const uint4* xs, uint32_t lane, const uint32_t* low,
                                                                  const uint32_t* high, float* part) {
    const uint32_t L = HELD - 1u;
    const uint32_t off = real ? last * 16u : 0u;              /* a block past the row's end reads the row's first codes */
    uint64_t cur[2][HELD][2];
#pragma unroll
    for (uint32_t k = 0u; k < L; ++k)
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            amd_rocm_base__global_word* c = (amd_rocm_base__global_word*)((j == 0u ? row0 : row1) + (lane + k * AMD_ROCM_BASE__ZZPRIVATE_WAVE) * 16u);
            cur[j][k][0] = c[0]; cur[j][k][1] = c[1];
        }
    {
        amd_rocm_base__global_word* c = (amd_rocm_base__global_word*)((split && (lane & 32u) != 0u ? row1 : row0) + off);
        cur[0][L][0] = c[0]; cur[0][L][1] = c[1];
    }
    if (!split) {
        amd_rocm_base__global_word* c = (amd_rocm_base__global_word*)(row1 + off);
        cur[1][L][0] = c[0]; cur[1][L][1] = c[1];
    }
    part[0] = 0.0f; part[1] = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < L; ++k)
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j)
            part[j] += amd_rocm_base__zzprivate_block4<HELD>(cur[j][k], xs, lane + k * AMD_ROCM_BASE__ZZPRIVATE_WAVE, low, high);
    if (split) {
        const float own = amd_rocm_base__zzprivate_block4<HELD>(cur[0][L], xs, last, low, high);
        const float other = AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(own, 32);
        const bool lower = real && (lane & 32u) == 0u;
        part[0] += lower ? own : 0.0f;
        part[1] += lower ? other : 0.0f;
    } else {
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j)
            part[j] += real ? amd_rocm_base__zzprivate_block4<HELD>(cur[j][L], xs, last, low, high) : 0.0f;
    }
}
/* ⭐ R ROWS AT ONCE WHERE A LANE HOLDS ONE BLOCK — a row 2048 wide is a kilobyte a wave at 4 bits, too little in flight
 *   for a wave to cover its own wait, so four rows' codes (two at 8 bits) are loaded before any is decoded, and each read
 *   of `x` serves all of them. Each row's sum is part4's or part8's, in their order; a lane's block past the row's end
 *   reads the row's first codes and is weighed by zero. */
template <uint32_t D, uint32_t R>
static __device__ inline void amd_rocm_base__zzprivate_part1xr(amd_rocm_base__global_byte* const* rows, uint32_t off, bool real,
                                                                  const uint4* xs, uint32_t lane, const uint32_t* low,
                                                                  const uint32_t* high, const uint16_t* table, float* part) {
    uint64_t c[R][D / 2u];
#pragma unroll
    for (uint32_t j = 0u; j < R; ++j) {
        amd_rocm_base__global_word* p = (amd_rocm_base__global_word*)(rows[j] + off);
#pragma unroll
        for (uint32_t h = 0u; h < D / 2u; ++h) c[j][h] = p[h];
    }
    float sub[R];
#pragma unroll
    for (uint32_t j = 0u; j < R; ++j) sub[j] = 0.0f;
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint4 xv = xs[q * AMD_ROCM_BASE__ZZPRIVATE_WAVE + lane];
#pragma unroll
        for (uint32_t j = 0u; j < R; ++j) {
            if (D == 4u) {
                uint32_t pairs[4];
                amd_rocm_base__zzprivate_levels8(low, high, (uint32_t)(c[j][q / 2u] >> (32u * (q % 2u))), pairs);
                sub[j] = amd_rocm_base__zzpackage_dot2(pairs[0], xv.x, sub[j]);
                sub[j] = amd_rocm_base__zzpackage_dot2(pairs[1], xv.y, sub[j]);
                sub[j] = amd_rocm_base__zzpackage_dot2(pairs[2], xv.z, sub[j]);
                sub[j] = amd_rocm_base__zzpackage_dot2(pairs[3], xv.w, sub[j]);
            } else {
                const uint64_t cw = c[j][q % (D / 2u)];
                const uint32_t l0 = table[cw & 0xFFu], l1 = table[(cw >> 8) & 0xFFu], l2 = table[(cw >> 16) & 0xFFu];
                const uint32_t l3 = table[(cw >> 24) & 0xFFu], l4 = table[(cw >> 32) & 0xFFu], l5 = table[(cw >> 40) & 0xFFu];
                const uint32_t l6 = table[(cw >> 48) & 0xFFu], l7 = table[(cw >> 56) & 0xFFu];
                sub[j] = amd_rocm_base__zzpackage_dot2(l0 | (l2 << 16), xv.x, sub[j]);
                sub[j] = amd_rocm_base__zzpackage_dot2(l4 | (l6 << 16), xv.y, sub[j]);
                sub[j] = amd_rocm_base__zzpackage_dot2(l1 | (l3 << 16), xv.z, sub[j]);
                sub[j] = amd_rocm_base__zzpackage_dot2(l5 | (l7 << 16), xv.w, sub[j]);
            }
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < R; ++j) {
        part[j] = 0.0f;
        part[j] += real ? sub[j] : 0.0f;
    }
}
/* ...and at 8 bits: a block is 32 bytes, each code's level from nn's table in shared memory, two levels a half pair. */
template <uint32_t HELD>
static __device__ inline float amd_rocm_base__zzprivate_part8(amd_rocm_base__global_byte* row, uint32_t last, bool real, const uint4* xs,
                                                                 uint32_t lane, const uint16_t* table) {
    const uint32_t S = HELD * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    float part = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k) {
        amd_rocm_base__global_word* codes = (amd_rocm_base__global_word*)(row + (k + 1u < HELD ? (lane + k * AMD_ROCM_BASE__ZZPRIVATE_WAVE) * 32u : last));
        uint64_t c[4];
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) c[q] = codes[q];
        float sub = 0.0f;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {                             /* eight columns at a time */
            const uint64_t cw = c[q];
            const uint32_t l0 = table[cw & 0xFFu], l1 = table[(cw >> 8) & 0xFFu], l2 = table[(cw >> 16) & 0xFFu];
            const uint32_t l3 = table[(cw >> 24) & 0xFFu], l4 = table[(cw >> 32) & 0xFFu], l5 = table[(cw >> 40) & 0xFFu];
            const uint32_t l6 = table[(cw >> 48) & 0xFFu], l7 = table[(cw >> 56) & 0xFFu];
            const uint4 xv = xs[q * S + k * AMD_ROCM_BASE__ZZPRIVATE_WAVE + lane];
            sub = amd_rocm_base__zzpackage_dot2(l0 | (l2 << 16), xv.x, sub);
            sub = amd_rocm_base__zzpackage_dot2(l4 | (l6 << 16), xv.y, sub);
            sub = amd_rocm_base__zzpackage_dot2(l1 | (l3 << 16), xv.z, sub);
            sub = amd_rocm_base__zzpackage_dot2(l5 | (l7 << 16), xv.w, sub);
        }
        part += (k + 1u < HELD || real) ? sub : 0.0f;
    }
    return part;
}

/* ⭐ FOUR ROWS FOLDED IN ONE PASS — a wave's parts of four rows summed across its lanes by the butterfly every row kernel
 *   here uses (lanes 32 apart, then 16, 8, 4, 2, 1), with the first two steps shared: 32 apart the lower half keeps rows
 *   0 and 2 and hands over 1 and 3, 16 apart each quarter keeps one row. Each addition is between the same two values as
 *   in the one-row fold, at most in the other order, so every row's sum is that fold's to the bit: 7 exchanges where
 *   four folds took 24, and the four results are rounded to halves by four lanes at once. Row 0 ends in lane 0, row 1
 *   in lane 32, row 2 in lane 16, row 3 in lane 48. */
#define AMD_ROCM_BASE__ZZPRIVATE_FOLD      4u        /* rows a wave sums before it folds them */
/* The value of the lane `m` away (`lane ^ m`, `m` under 32): `ds_swizzle`, whose pattern is in the instruction, where a
 * shuffle needs a register a distance holding every lane's address, live through the whole kernel. */
template <uint32_t M>
static __device__ inline float amd_rocm_base__zzprivate_xor(float vector) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, vector), (int)(0x1Fu | (M << 10))));
}
static __device__ inline float amd_rocm_base__zzprivate_fold4(float p0, float p1, float p2, float p3, uint32_t lane) {
    const bool upper = (lane & 32u) != 0u, second = (lane & 16u) != 0u;
    const float a = (upper ? p1 : p0) + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(upper ? p0 : p1, 32);
    const float b = (upper ? p3 : p2) + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(upper ? p2 : p3, 32);
    float v = (second ? b : a) + amd_rocm_base__zzprivate_xor<16u>(second ? a : b);
    v += amd_rocm_base__zzprivate_xor<8u>(v);
    v += amd_rocm_base__zzprivate_xor<4u>(v);
    v += amd_rocm_base__zzprivate_xor<2u>(v);
    v += amd_rocm_base__zzprivate_xor<1u>(v);
    return v;
}
/* Which of the four rows a lane's folded sum is, for the four lanes that hold one. */
static __device__ inline uint32_t amd_rocm_base__zzprivate_fold_row(uint32_t lane) { return ((lane >> 5) & 1u) | ((lane >> 3) & 2u); }

/* ⭐ THE ROWS A WAVE TAKES, AS SCALARS: the wave's number is the same in every lane of it, and said so — read from the first
 *   lane — the rows, their addresses and the loop around them are the compiler's scalar registers; worked out from the
 *   lane's own number they are 64-bit products in every lane, three a row. A wave takes rows `first`, `first + step`, …
 *   four at a time, and folds each four once. */
template <uint32_t HELD>
static __device__ inline void amd_rocm_base__zzprivate_exact_rows4(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                       const uint16_t* values, uint64_t rows, uint64_t columns,
                                                                       unsigned int* overflowed) {
    const uint32_t FOLD = AMD_ROCM_BASE__ZZPRIVATE_FOLD;
    extern __shared__ uint4 room[];
    uint4* xs = room;
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint64_t blocks = columns / 32u, row_bytes = columns / 2u;
    amd_rocm_base__zzprivate_stage_x<HELD>(xs, values, columns);
    __syncthreads();
    /* the lane's last block: its own, or — where the last blocks fill no more than half the wave — its half's */
    const uint32_t used = (uint32_t)(blocks - (uint64_t)(HELD - 1u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const bool split = used <= AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u;
    const uint32_t pos = split ? lane % (AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u) : lane;
    const bool real = pos < used;
    const uint32_t last = pos + (HELD - 1u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t step = (uint64_t)nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    for (uint64_t r0 = (uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; r0 < rows; r0 += FOLD * step) {
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        if (HELD == 1u && r0 + 3u * step < rows) {                       /* a lane's one block: four whole rows at once */
            amd_rocm_base__global_byte* rp[4];
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) rp[a] = (amd_rocm_base__global_byte*)(weights + (r0 + a * step) * row_bytes);
            const bool own = lane < blocks;
            float four[4];
            amd_rocm_base__zzprivate_part1xr<4u, 4u>(rp, own ? lane * 16u : 0u, own, xs, lane, low, high, 0, four);
            p3 = four[0]; p2 = four[1]; p1 = four[2]; p0 = four[3];
        } else {
#pragma unroll 1
            for (uint32_t a = 0u; a < FOLD; a += 2u) {                   /* p3 ends as the first row's, p0 the last's */
                const uint64_t ra = r0 + a * step, rb = ra + step;
                float two[2] = { 0.0f, 0.0f };
                if (rb < rows)
                    amd_rocm_base__zzprivate_part4x2<HELD>((amd_rocm_base__global_byte*)(weights + ra * row_bytes),
                                                              (amd_rocm_base__global_byte*)(weights + rb * row_bytes), split, last, real,
                                                              xs, lane, low, high, two);
                else if (ra < rows) {                                    /* a wave's last row alone, its blocks the lane's own */
                    const bool own = lane + (HELD - 1u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE < blocks;
                    two[0] = amd_rocm_base__zzprivate_part4<HELD>((amd_rocm_base__global_byte*)(weights + ra * row_bytes),
                                                                     own ? (lane + (HELD - 1u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE) * 16u : 0u,
                                                                     own, xs, lane, low, high);
                }
                p3 = p1; p2 = p0; p1 = two[0]; p0 = two[1];
            }
        }
        /* the row this lane writes, its scale read before the fold so the fold covers the wait */
        const uint64_t r = r0 + amd_rocm_base__zzprivate_fold_row(lane) * step;
        const bool mine = (lane & 15u) == 0u && r < rows;
        uint32_t scale_bits = 0u;
        if (mine) scale_bits = (uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8);
        const float sum = amd_rocm_base__zzprivate_fold4(p3, p2, p1, p0, lane);
        if (mine) out[r] = nn_base__half__from_float(sum * nn__silicon__half_to_float((uint16_t)scale_bits), overflowed);
    }
}

/* A kernel for each count of `x` blocks a lane holds, so a row needs only the registers its width uses. */

static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_exact_4_h1(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                                 const uint16_t* values, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_exact_rows4<1u>(out, weights, scales, values, rows, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_exact_4_h2(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                                 const uint16_t* values, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_exact_rows4<2u>(out, weights, scales, values, rows, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_exact_4_h3(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                                 const uint16_t* values, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_exact_rows4<3u>(out, weights, scales, values, rows, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_exact_4_h4(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                                 const uint16_t* values, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_exact_rows4<4u>(out, weights, scales, values, rows, columns, overflowed);
}

/* ── THE EXACT GEMV AT 8 BITS — the 4-bit kernel's shape, a byte a code ──────────────────────────────────
 * A wave a row, a lane's blocks of `x` held as halves. A code is a byte, so a block of 32 columns is 32 bytes,
 * four 8-byte loads; its level is looked up in nn's 256-entry fp16 table, which stays in the L1 — a table
 * shared memory would hold needs a barrier to fill, and a card barrier belongs only in a fold. Two levels
 * make a half pair and `v_dot2_f32_f16` takes it, as at 4 bits. */
template <uint32_t HELD>
static __device__ inline void amd_rocm_base__zzprivate_exact_rows8(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                       const uint16_t* values, uint64_t rows, uint64_t columns,
                                                                       unsigned int* overflowed) {
    const uint32_t FOLD = AMD_ROCM_BASE__ZZPRIVATE_FOLD;
    extern __shared__ uint4 room[];
    uint4* xs = room;
    uint16_t* table = (uint16_t*)(room + 4u * HELD * AMD_ROCM_BASE__ZZPRIVATE_WAVE);   /* nn's 8-bit levels, read here
                                                                                             rather than gathered a code at a time */
    for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        table[e] = nn_base__turboquant__levels(8u)[e];
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint64_t blocks = columns / 32u, row_bytes = columns;
    amd_rocm_base__zzprivate_stage_x<HELD>(xs, values, columns);
    __syncthreads();
    const bool real = lane + (HELD - 1u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE < blocks;
    const uint32_t last = real ? (lane + (HELD - 1u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE) * 32u : 0u;
    const uint64_t step = (uint64_t)nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    for (uint64_t r0 = (uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; r0 < rows; r0 += FOLD * step) {
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll 1
        for (uint32_t a = 0u; a < FOLD; ++a) {
            const uint64_t r = r0 + a * step;
            const float part = r < rows ? amd_rocm_base__zzprivate_part8<HELD>((amd_rocm_base__global_byte*)(weights + r * row_bytes),
                                                                                  last, real, xs, lane, table)
                                        : 0.0f;
            p3 = p2; p2 = p1; p1 = p0; p0 = part;
        }
        const uint64_t r = r0 + amd_rocm_base__zzprivate_fold_row(lane) * step;
        const bool mine = (lane & 15u) == 0u && r < rows;
        uint32_t scale_bits = 0u;
        if (mine) scale_bits = (uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8);
        const float sum = amd_rocm_base__zzprivate_fold4(p3, p2, p1, p0, lane);
        if (mine) out[r] = nn_base__half__from_float(sum * nn__silicon__half_to_float((uint16_t)scale_bits), overflowed);
    }
}


static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_exact_8_h1(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                                 const uint16_t* values, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_exact_rows8<1u>(out, weights, scales, values, rows, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_exact_8_h2(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                                 const uint16_t* values, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_exact_rows8<2u>(out, weights, scales, values, rows, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_exact_8_h3(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                                 const uint16_t* values, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_exact_rows8<3u>(out, weights, scales, values, rows, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_exact_8_h4(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                                 const uint16_t* values, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_exact_rows8<4u>(out, weights, scales, values, rows, columns, overflowed);
}

/* Whether a call is one the kernels here cover: 4 or 8 bits, whole blocks of 32 columns, rows 8-byte aligned,
 * an `x` the lanes can hold, and the rows and scales it names actually present. */
static inline bool amd_rocm_base__zzprivate_fits(const uint8_t* weights, uint64_t weights_room, uint64_t scales_room, uint64_t d,
                                                    uint64_t rows, uint64_t columns) {
    return (d == 4u || d == 8u) && columns % 32u == 0u && columns != 0u
        && columns <= 32u * AMD_ROCM_BASE__ZZPRIVATE_WAVE * AMD_ROCM_BASE__ZZPRIVATE_HELD
        && ((uint64_t)(uintptr_t)weights) % 8u == 0u && rows <= weights_room / (columns * d / 8u) && rows <= scales_room / 2u;
}

static inline uint32_t amd_rocm_base__zzprivate_blocks(const void* kernel, uint64_t rows, size_t room) {
    const uint64_t want = (rows + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, room);
    return want == 0u ? 1u : want < most ? (uint32_t)want : most;
}
/* A row kernel's launch with its room; one HIP refuses is said and remembered, as nn's own launch does (▶ ../nn.cuh). */
static inline void amd_rocm_base__zzprivate_launch_room(const void* kernel, uint32_t blocks, void** args, size_t room) {
    const hipError_t e = hipLaunchKernel(kernel, dim3(blocks), dim3(AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE), args, room, 0);
    amd_rocm_base__zzpackage_queued = 1u;   /* the calling verb returns before the card has run it (▶ sys.cuh) */
    if (e != hipSuccess) {
        fprintf(stderr, AMD_ROCM_BASE__NAME ": a row kernel did not launch (%u blocks, a room of %zu): %s\n", blocks, room, hipGetErrorString(e));
        amd_rocm_base__zzpackage_launch_refused();
    }
}

/* One launch of a row kernel: four rows a block, up to the most blocks a wide door starts. */
static inline void amd_rocm_base__zzprivate_launch4(const void* kernel, const char* name, uint16_t* out, const uint8_t* weights,
                                                       const uint8_t* scales, const uint16_t* values, uint64_t rows, uint64_t columns,
                                                       unsigned int* overflowed) {
    /* the int8 kernel holds its `values` in registers and is given no room */
    const size_t room = kernel == (const void*)amd_rocm_base__zzprivate_int8_4 ? 0u : amd_rocm_base__zzprivate_room_bytes(columns);
    (void)name;
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, rows, room);
    void* args[] = { &out, &weights, &scales, &values, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}

/* An `x` wider than the lanes hold — below, with the groups' sum it is built like. */
static bool amd_rocm_base__zzprivate_wide_gemv(uint16_t* out, const uint8_t* weights, uint64_t w_room, const uint8_t* luts,
                                                  uint64_t l_room, const uint16_t* x, uint64_t d, uint64_t rows, uint64_t cols,
                                                  unsigned int* over);

/* ⭐ WHERE THE UNITS KERNEL TAKES AN 8-BIT ROW: one block a lane, or two where both are whole. Its two rows a wave hold a
 *   row's second blocks in a lane each, so a row of 2560 (80 blocks) fills 16 of 64 lanes on its second and one of 3072 32,
 *   and the row kernels — which answer the units kernel's bits — are faster there: `MEASURED` (the door bench, back to
 *   back, measurements/2026-11-01_projection_gemv_node03.md) Flash-Next's DeltaNet in 10240 × 2560 66.6 → 48.0 µs, its
 *   attention q 12288 × 2560 77.1 → 56.8, a 12288 × 3072 81.0 → 61.1; as groups, its DeltaNet's four maps 99.6 → 84.6,
 *   a 122B-sized 16,896 × 3072 108.4 → 92.9 — every dump byte for byte. A row of 4096 fills both. */
static inline bool amd_rocm_base__zzprivate_units_take8(uint64_t columns) {
    const uint64_t blocks = columns / 32u;
    return blocks <= AMD_ROCM_BASE__ZZPRIVATE_WAVE || blocks % AMD_ROCM_BASE__ZZPRIVATE_WAVE == 0u;
}

/* A call of narrow rows at 8 bits, several a wave — below, beside the units kernel it answers as. */
static bool amd_rocm_base__zzprivate_narrow(uint16_t* out, const uint8_t* weights, const uint8_t* luts, const uint16_t* x,
                                               uint64_t d, uint64_t rows, uint64_t cols, unsigned int* over);

/* A call whose rows are one or two blocks a lane — below, with the groups it is built for. */
static bool amd_rocm_base__zzprivate_units(uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, unsigned int* over,
                                              const void* per_row);

/* ── THE GEMV AT 16 BITS — a matrix of plain halves, as the MoE router is packed ──────────────────────────
 * nn's generic body gives a block of 256 lanes a row: lane `l` sums columns 4l..4l+3, then 4(l+256)..4(l+256)+3, and on,
 * each product onto its running sum in that order, and the block's fold adds the 256 parts pairwise — lanes 1 apart,
 * then 2, then 4, up to 128. `MEASURED` (rocprof, a 35B decode): 16.5 us a call, 40 a token, for 1 MB of codes. Here a
 * WAVE takes a row and each of its lanes plays four of those 256 — `l`, `l + 64`, `l + 128`, `l + 192` — over the same
 * columns in the same order; each quarter's parts are added by shuffles 1, 2, 4 … 32 apart, which is the fold's own
 * order, and the four quarters then as the fold adds them, `(q0 + q1) + (q2 + q3)`. The same sums in the same order,
 * so the answer is nn's generic kernel's to the bit (`MEASURED` on gfx906, every dumped output against the generic kernel's; on
 * gfx90a, where the compiler pairs products into packed multiplies in both, unverified). `MEASURED`
 * (rocprof over the bench): 256 x 2048, 15.7 -> 7.0 us. No barrier: a row is a wave's alone. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_halves(uint16_t* out, const uint8_t* weights,
                                                                                             const uint16_t* values, uint64_t rows,
                                                                                             uint64_t columns, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t PLAYED = 4u * AMD_ROCM_BASE__ZZPRIVATE_WAVE;      /* the generic body's lanes a row */
    const uint64_t runs = columns / 4u;                                     /* a run is four halves, eight bytes */
    const uint2* xr = (const uint2*)(const void*)values;
    for (uint64_t r = nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; r < rows;
         r += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
        const uint2* row = (const uint2*)(const void*)(weights + r * columns * 2u);
        float q[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        /* two of each quarter's runs a step, every read issued before the first product: a quarter's runs `j0 + 64 s` and
         * `j0 + 256 + 64 s`, taken in that order */
        for (uint64_t j0 = lane; j0 < runs; j0 += 2u * PLAYED) {
            uint2 c[8], xv[8];
#pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u) {
                const uint64_t j = j0 + (uint64_t)(u / 4u) * PLAYED + (uint64_t)(u % 4u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
                c[u] = row[j < runs ? j : j0];
                xv[u] = xr[j < runs ? j : j0];
            }
#pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u) {
                const uint64_t j = j0 + (uint64_t)(u / 4u) * PLAYED + (uint64_t)(u % 4u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
                if (j < runs) {
                    q[u % 4u] += nn__silicon__half_to_float((uint16_t)(c[u].x & 0xFFFFu)) * nn__silicon__half_to_float((uint16_t)(xv[u].x & 0xFFFFu));
                    q[u % 4u] += nn__silicon__half_to_float((uint16_t)(c[u].x >> 16)) * nn__silicon__half_to_float((uint16_t)(xv[u].x >> 16));
                    q[u % 4u] += nn__silicon__half_to_float((uint16_t)(c[u].y & 0xFFFFu)) * nn__silicon__half_to_float((uint16_t)(xv[u].y & 0xFFFFu));
                    q[u % 4u] += nn__silicon__half_to_float((uint16_t)(c[u].y >> 16)) * nn__silicon__half_to_float((uint16_t)(xv[u].y >> 16));
                }
            }
        }
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s)
            for (uint32_t off = 1u; off < AMD_ROCM_BASE__ZZPRIVATE_WAVE; off <<= 1) q[s] += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(q[s], (int)off);
        if (lane == 0u) out[r] = nn_base__half__from_float(((q[0] + q[1]) + (q[2] + q[3])) * 1.0f, overflowed);
    }
}
/* Whether the halves' kernel takes the call: 16 bits, rows of whole runs, codes and `x` on 8 bytes, the rows present. */
static inline bool amd_rocm_base__zzprivate_halves_fit(const uint8_t* weights, uint64_t weights_room, const uint16_t* values, uint64_t d,
                                                          uint64_t rows, uint64_t columns) {
    return d == 16u && columns != 0u && columns % 4u == 0u && rows != 0u && ((uint64_t)(uintptr_t)weights) % 8u == 0u
        && ((uint64_t)(uintptr_t)values) % 8u == 0u && rows <= weights_room / (columns * 2u);
}

/* ══ ⭐⭐ THE GEMV IN nn's ORDER (NN-290 ①) — A LANE A LEAF ══════════════════════════════════════════════════════════════
 * nn's row dot (▶ nn's `nn__turboquant__zzpackage_row_dot`): the columns in leaves of 256, each leaf one chain of fused
 *   multiply-adds from +0 in column order (`v_fma_mix_f32`, a level and its `x` converted from halves in it), the leaves
 *   added in order, × the row's scale, one half.
 * A lane takes a leaf: a row of `L` leaves is `P` lanes beside each other (`L` rounded up to a power of two), a wave
 *   64 / P rows; its 256 columns read 32 at a time, 16 bytes of codes at 4 bits, and `x` staged in shared memory once a
 *   block. The leaves are added by the row's first lane taking each from its lane in turn.
 * `PAIRS` true — `acc + v_dot2_f32_f16(levels, x, 0.0f)`, a pair's two exact products rounded once — is a measurement only
 *   (`SILVANN_NN290_GEMV=pairs`, ⚖ 2026-12-18 the pairs withdrawn: what they would buy on the MI50). */
#define AMD_ROCM_BASE__ZZPRIVATE_LEAF 64u                             /* the leaves of stage 2's measured arms */
static __device__ inline float amd_rocm_base__zzprivate_leaf_step(float leaf, uint32_t w, uint32_t x, bool pairs) {
    if (pairs) return leaf + amd_rocm_base__zzpackage_dot2(w, x, 0.0f);
    const float w0 = nn__silicon__half_to_float((uint16_t)(w & 0xFFFFu)), w1 = nn__silicon__half_to_float((uint16_t)(w >> 16));
    const float x0 = nn__silicon__half_to_float((uint16_t)(x & 0xFFFFu)), x1 = nn__silicon__half_to_float((uint16_t)(x >> 16));
    return __builtin_fmaf(w1, x1, __builtin_fmaf(w0, x0, leaf));
}
/* Eight codes as four adjacent pairs of levels (c0,c1) (c2,c3) (c4,c5) (c6,c7), from levels8's (c0,c2) (c4,c6) (c1,c3) (c5,c7). */
static __device__ inline void amd_rocm_base__zzprivate_adjacent8(const uint32_t* low, const uint32_t* high, uint32_t word, uint32_t* pairs) {
    uint32_t p[4];
    amd_rocm_base__zzprivate_levels8(low, high, word, p);
    pairs[0] = __builtin_amdgcn_perm(p[2], p[0], 0x05040100u);
    pairs[1] = __builtin_amdgcn_perm(p[2], p[0], 0x07060302u);
    pairs[2] = __builtin_amdgcn_perm(p[3], p[1], 0x05040100u);
    pairs[3] = __builtin_amdgcn_perm(p[3], p[1], 0x07060302u);
}
/* Sixteen bytes of the card's memory at `at` (on 16 bytes) as four words, from two global loads. */
static __device__ inline void amd_rocm_base__zzprivate_words16(amd_rocm_base__global_byte* at, uint32_t* w) {
    const uint64_t a = ((amd_rocm_base__global_word*)at)[0], b = ((amd_rocm_base__global_word*)at)[1];
    w[0] = (uint32_t)a; w[1] = (uint32_t)(a >> 32); w[2] = (uint32_t)b; w[3] = (uint32_t)(b >> 32);
}
template <uint32_t D, bool PAIRS>
static __device__ inline float amd_rocm_base__zzprivate_leaf(amd_rocm_base__global_byte* row, const uint4* x, uint32_t first, uint32_t end,
                                                             const uint32_t* low, const uint32_t* high, const uint16_t* table) {
    float leaf = 0.0f;
    for (uint32_t c = first; c < end; c += 32u) {
        const uint4 x0 = x[c / 8u], x1 = x[c / 8u + 1u], x2 = x[c / 8u + 2u], x3 = x[c / 8u + 3u];
        const uint32_t xs[16] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w };
        uint32_t w[16];
        if (D == 4u) {
            uint32_t codes[4];
            amd_rocm_base__zzprivate_words16(row + c / 2u, codes);
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) amd_rocm_base__zzprivate_adjacent8(low, high, codes[k], w + 4u * k);
        } else if (D == 8u) {
            uint32_t bytes[8];
            amd_rocm_base__zzprivate_words16(row + c, bytes);
            amd_rocm_base__zzprivate_words16(row + c + 16u, bytes + 4);
#pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) {
                const uint32_t word = bytes[k / 2u] >> (16u * (k % 2u));
                w[k] = (uint32_t)table[word & 0xFFu] | ((uint32_t)table[(word >> 8) & 0xFFu] << 16);
            }
        } else {
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) amd_rocm_base__zzprivate_words16(row + 2u * c + 16u * k, w + 4u * k);
        }
#pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[k], xs[k], PAIRS);
    }
    return leaf;
}
template <uint32_t D, bool PAIRS, bool PAD>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_leaves_rows(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                             const uint16_t* values, uint64_t rows, uint64_t columns,
                                                                                             uint32_t lanes_a_row, unsigned int* overflowed) {
    __shared__ uint16_t table[256];                                   /* nn's 8-bit levels, read here rather than gathered */
    extern __shared__ uint4 room[];                                   /* `x`, staged once a block */
    if (D == 8u)
        for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            table[e] = nn_base__turboquant__levels(8u)[e];
    /* `PAD`: a leaf's runs of `x` then one unused, so the leaves of a row read different banks at once */
    for (uint32_t e = (uint32_t)nn__silicon__lane(); e < columns / 8u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        room[PAD ? e + e / (AMD_ROCM_BASE__ZZPRIVATE_LEAF / 8u) : e] = ((const uint4*)values)[e];
    __syncthreads();
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t t = (uint32_t)nn__silicon__lane(), P = lanes_a_row, k = t % P, lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t per_block = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / P;
    const uint32_t leaves = (uint32_t)((columns + AMD_ROCM_BASE__ZZPRIVATE_LEAF - 1u) / AMD_ROCM_BASE__ZZPRIVATE_LEAF);
    const uint64_t row_bytes = columns * D / 8u;
    for (uint64_t r0 = (uint64_t)nn__silicon__block() * per_block; r0 < rows; r0 += (uint64_t)nn__silicon__blocks() * per_block) {
        const uint64_t r = r0 + t / P, rr = r < rows ? r : rows - 1u;
        float leaf = 0.0f;
        if (k < leaves) {
            const uint32_t first = k * AMD_ROCM_BASE__ZZPRIVATE_LEAF;
            const uint32_t end = columns - first < AMD_ROCM_BASE__ZZPRIVATE_LEAF ? (uint32_t)columns : first + AMD_ROCM_BASE__ZZPRIVATE_LEAF;
            leaf = amd_rocm_base__zzprivate_leaf<D, PAIRS>(amd_rocm_base__zzprivate_global((uint64_t)(uintptr_t)weights) + rr * row_bytes,
                                                         PAD ? room + k : room, first, end, low, high, table);
        }
        float sum = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(leaf), (int)(lane - k)));
        for (uint32_t j = 1u; j < leaves; ++j)
            sum = sum + __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(leaf), (int)(lane - k + j)));
        if (k == 0u && r < rows) {
            const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
            out[r] = nn_base__half__from_float(sum * scale, overflowed);
        }
    }
}
/* ══ INTERLEAVED PARTIALS — a candidate re-shape of ① (not ruled; a measurement, `SILVANN_NN290_GEMV=partials64|128|256`) ════
 * A row's columns dealt to `P` partial sums, column c to partial c mod P, each partial a fused chain from +0 over its
 *   columns in column order; then the `P` partials folded by a halving tree — partial[i] += partial[i + P/2] for i < P/2,
 *   repeated until one is left — × the row's scale, one half. A wave a row: its lane l holds partials l, l + 64, …; the
 *   block stages its four rows' codes and `x` in shared memory with coalesced loads (a wait before and after each four
 *   rows), and a lane walks its partials' columns there; the tree's steps within a lane first, then shuffles down. */
template <uint32_t D, uint32_t P>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_partials_rows(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                               const uint16_t* values, uint64_t rows, uint64_t columns,
                                                                                               unsigned int* overflowed) {
    __shared__ uint16_t table[256];
    extern __shared__ uint4 room[];                                   /* `x`, then the four rows' codes */
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t row_bytes = columns * D / 8u, chunks = row_bytes / 16u;
    uint16_t* xs = (uint16_t*)room;
    uint4* codes = room + columns / 8u;
    if (D != 16u) for (uint32_t e = t; e < (1u << D) && e < 256u; e += threads) table[e] = nn_base__turboquant__levels(D)[e];
    for (uint32_t e = t; e < columns / 8u; e += threads) room[e] = ((const uint4*)values)[e];
    for (uint64_t r0 = (uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS; r0 < rows;
         r0 += (uint64_t)nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
        __syncthreads();
        const uint64_t have = rows - r0 < AMD_ROCM_BASE__ZZPRIVATE_ROWS ? rows - r0 : AMD_ROCM_BASE__ZZPRIVATE_ROWS;
        for (uint64_t e = t; e < have * chunks; e += threads) {
            uint32_t w[4];
            amd_rocm_base__zzprivate_words16(amd_rocm_base__zzprivate_global((uint64_t)(uintptr_t)weights) + r0 * row_bytes + 16u * e, w);
            codes[e] = make_uint4(w[0], w[1], w[2], w[3]);
        }
        __syncthreads();
        const uint64_t r = r0 + wave;
        const uint8_t* row = (const uint8_t*)(codes + (uint64_t)wave * chunks);
        float part[P / 64u];
#pragma unroll
        for (uint32_t j = 0u; j < P / 64u; ++j) part[j] = 0.0f;
        for (uint64_t c0 = 0u; c0 < columns; c0 += P) {
#pragma unroll
            for (uint32_t j = 0u; j < P / 64u; ++j) {
                const uint64_t c = c0 + lane + 64u * j;
                if (c >= columns) continue;
                uint16_t level;
                if (D == 4u) level = table[(row[c / 2u] >> (4u * (uint32_t)(c % 2u))) & 15u];
                else if (D == 8u) level = table[row[c]];
                else level = ((const uint16_t*)row)[c];
                part[j] = __builtin_fmaf(nn__silicon__half_to_float(level), nn__silicon__half_to_float(xs[c]), part[j]);
            }
        }
#pragma unroll
        for (uint32_t h = P / 2u; h >= 64u; h /= 2u)
#pragma unroll
            for (uint32_t j = 0u; j < h / 64u; ++j) part[j] = part[j] + part[j + h / 64u];
        float v = part[0];
        for (uint32_t h = 32u; h >= 1u; h /= 2u) {
            const float other = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(v), (int)(lane + h < 64u ? lane + h : lane)));
            if (lane < h) v = v + other;
        }
        if (lane == 0u && r < rows) {
            const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
            out[r] = nn_base__half__from_float(v * scale, overflowed);
        }
    }
}
static inline bool amd_rocm_base__zzprivate_partials(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                     uint64_t scales_room, const uint16_t* values, uint64_t d, uint64_t rows, uint64_t columns,
                                                     unsigned int* overflowed, uint32_t P) {
    const size_t room = (size_t)columns * 2u + AMD_ROCM_BASE__ZZPRIVATE_ROWS * (size_t)(columns * d / 8u);
    if ((d != 4u && d != 8u && d != 16u) || columns == 0u || columns % 32u != 0u || room > 48u * 1024u
        || ((uint64_t)(uintptr_t)weights) % 16u != 0u || ((uint64_t)(uintptr_t)values) % 16u != 0u
        || rows > weights_room / (columns * d / 8u) || (d != 16u && rows > scales_room / 2u) || rows == 0u)
        return false;
#define AMD_ROCM_BASE__ZZPRIVATE_PARTIALS_PICK(D) \
    (P == 64u ? (const void*)amd_rocm_base__zzprivate_partials_rows<D, 64u> : P == 128u ? (const void*)amd_rocm_base__zzprivate_partials_rows<D, 128u> \
              : (const void*)amd_rocm_base__zzprivate_partials_rows<D, 256u>)
    const void* kernel = d == 4u ? AMD_ROCM_BASE__ZZPRIVATE_PARTIALS_PICK(4u) : d == 8u ? AMD_ROCM_BASE__ZZPRIVATE_PARTIALS_PICK(8u)
                                                                                       : AMD_ROCM_BASE__ZZPRIVATE_PARTIALS_PICK(16u);
#undef AMD_ROCM_BASE__ZZPRIVATE_PARTIALS_PICK
    const uint64_t want = (rows + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, room);
    const uint32_t blocks = want < most ? (uint32_t)want : most;
    void* args[] = { &out, &weights, &scales, &values, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
    return true;
}

/* ══ RUNS DEALT ROUND-ROBIN — main's memory pattern as an order (a measured arm, `SILVANN_NN290_GEMV=runs64|runs32`) ═════
 * ⚖ 2026-12-18 *"the actual shape of the reference contract must be investigated if it matches what the hardware would
 *   like"*: column c to partial floor(c / B) mod P, B one 16-byte run of codes (32 columns at 4 bits, 16 at 8, 8 at 16);
 *   each partial a fused chain from +0 over its runs in order, a run's columns in order (`v_fma_mix_f32`); the P partials
 *   folded by the halving tree (partial[i] += partial[i + P/2], i < P/2, until one is left); × the row's scale, one half.
 *   A lane a partial — P 64 a wave a row, P 32 a wave two rows — each lane's runs `x` held in registers, the codes read a
 *   16-byte run a lane side by side, as main's kernels read them; the tree by shuffles down. */
template <uint32_t D, uint32_t P, uint32_t HELD>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_runs_rows(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                           const uint16_t* values, uint64_t rows, uint64_t columns,
                                                                                           unsigned int* overflowed) {
    __shared__ uint16_t table[256];                                   /* nn's 8-bit levels */
    if (D == 8u) {
        for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            table[e] = nn_base__turboquant__levels(8u)[e];
        __syncthreads();
    }
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t B = 128u / D, XW = B / 8u;                         /* a run's columns, and its x in 16-byte words */
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE, part = lane % P, sub = lane / P;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint64_t row_bytes = columns * D / 8u, runs = row_bytes / 16u;
    uint4 xr[HELD][128u / D / 8u];
#pragma unroll
    for (uint32_t h = 0u; h < HELD; ++h) {
        const uint64_t j = part + (uint64_t)P * h;
#pragma unroll
        for (uint32_t k = 0u; k < XW; ++k) xr[h][k] = j < runs ? ((const uint4*)values)[j * XW + k] : make_uint4(0u, 0u, 0u, 0u);
    }
    const uint32_t per_wave = AMD_ROCM_BASE__ZZPRIVATE_WAVE / P;
    for (uint64_t r0 = ((uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * per_wave; r0 < rows;
         r0 += (uint64_t)nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * per_wave) {
        const uint64_t r = r0 + sub, rr = r < rows ? r : rows - 1u;
        amd_rocm_base__global_byte* row = amd_rocm_base__zzprivate_global((uint64_t)(uintptr_t)weights) + rr * row_bytes;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < HELD; ++h) {
            const uint64_t j = part + (uint64_t)P * h;
            if (j >= runs) break;
            uint32_t c[4], w[16];
            amd_rocm_base__zzprivate_words16(row + 16u * j, c);
            if (D == 4u) {
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) amd_rocm_base__zzprivate_adjacent8(low, high, c[k], w + 4u * k);
            } else if (D == 8u) {
#pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t word = c[k / 2u] >> (16u * (k % 2u));
                    w[k] = (uint32_t)table[word & 0xFFu] | ((uint32_t)table[(word >> 8) & 0xFFu] << 16);
                }
            } else {
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) w[k] = c[k];
            }
            uint32_t xs[16];
#pragma unroll
            for (uint32_t k = 0u; k < XW; ++k) { xs[4u * k] = xr[h][k].x; xs[4u * k + 1u] = xr[h][k].y; xs[4u * k + 2u] = xr[h][k].z; xs[4u * k + 3u] = xr[h][k].w; }
#pragma unroll
            for (uint32_t k = 0u; k < B / 2u; ++k) acc = amd_rocm_base__zzprivate_leaf_step(acc, w[k], xs[k], false);
        }
        for (uint32_t s = P / 2u; s >= 1u; s /= 2u) {
            const float other = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(acc), (int)(part < s ? lane + s : lane)));
            if (part < s) acc = acc + other;
        }
        if (part == 0u && r < rows) {
            const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
            out[r] = nn_base__half__from_float(acc * scale, overflowed);
        }
    }
}
static inline bool amd_rocm_base__zzprivate_runs(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                 uint64_t scales_room, const uint16_t* values, uint64_t d, uint64_t rows, uint64_t columns,
                                                 unsigned int* overflowed, uint32_t P) {
    if ((d != 4u && d != 8u && d != 16u) || columns == 0u || (columns * d / 8u) % 16u != 0u
        || ((uint64_t)(uintptr_t)weights) % 16u != 0u || ((uint64_t)(uintptr_t)values) % 16u != 0u
        || rows > weights_room / (columns * d / 8u) || (d != 16u && rows > scales_room / 2u) || rows == 0u)
        return false;
    const uint64_t runs = columns * d / 8u / 16u, held = (runs + P - 1u) / P;
    if (held > 8u) return false;
    const uint32_t H = held <= 1u ? 1u : held <= 2u ? 2u : held <= 4u ? 4u : 8u;
#define AMD_ROCM_BASE__ZZPRIVATE_RUNS_PICK(D, PP) \
    (H == 1u ? (const void*)amd_rocm_base__zzprivate_runs_rows<D, PP, 1u> : H == 2u ? (const void*)amd_rocm_base__zzprivate_runs_rows<D, PP, 2u> \
   : H == 4u ? (const void*)amd_rocm_base__zzprivate_runs_rows<D, PP, 4u> : (const void*)amd_rocm_base__zzprivate_runs_rows<D, PP, 8u>)
#define AMD_ROCM_BASE__ZZPRIVATE_RUNS_P(D) (P == 64u ? AMD_ROCM_BASE__ZZPRIVATE_RUNS_PICK(D, 64u) : AMD_ROCM_BASE__ZZPRIVATE_RUNS_PICK(D, 32u))
    const void* kernel = d == 4u ? AMD_ROCM_BASE__ZZPRIVATE_RUNS_P(4u) : d == 8u ? AMD_ROCM_BASE__ZZPRIVATE_RUNS_P(8u) : AMD_ROCM_BASE__ZZPRIVATE_RUNS_P(16u);
#undef AMD_ROCM_BASE__ZZPRIVATE_RUNS_P
#undef AMD_ROCM_BASE__ZZPRIVATE_RUNS_PICK
    const uint64_t per_block = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / P;
    const uint64_t want = (rows + per_block - 1u) / per_block;
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, 0u);
    /* `SILVANN_NN290_RUNS_ROWS`: rows a wave at least (its `x` read once for them), down to a block a compute unit */
    const char* each = getenv("SILVANN_NN290_RUNS_ROWS");
    const uint64_t at_least = each != 0 && atoi(each) > 0 ? (uint64_t)atoi(each) : 1u;
    uint64_t fewer = (rows + per_block * at_least - 1u) / (per_block * at_least);
    const uint64_t units = amd_rocm_base__zzpackage_compute_units();
    if (fewer < units) fewer = want < units ? want : units;
    const uint64_t cap = fewer < want ? fewer : want;
    const uint32_t blocks = cap < most ? (uint32_t)cap : most;
    void* args[] = { &out, &weights, &scales, &values, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, 0u);
    return true;
}

/* ══ ① ON A LAYOUT OF 64-ROW BLOCKS (a measured arm, `SILVANN_NN290_GEMV=blocked64|blocked64u` — the codes handed RE-LAID) ════════════
 * ⚖ 2026-12-18 *"yes, send the 64-row block test to both"*: the codes plane in blocks of 64 rows, inside a block unit by unit
 *   — a unit 4 bytes of one row (8 columns at 4 bits, 4 at 8, 2 at 16) — [unit 0 of rows 0 … 63][unit 1 of rows 0 … 63] …;
 *   the scales as they are. The order is ① as ruled: a row's leaves of 256, each a fused chain from +0 in column order,
 *   the leaves added in order, × scale, one half. A lane a row: at each step the wave's 64 lanes read one unit of the
 *   block's 64 rows, 256 bytes side by side, and `x` once for all of them; a block's four waves take a row block's leaves
 *   w, w + 4, …, their sums kept in shared memory, and the first wave adds each row's leaves in order (one wait). The
 *   bench re-lays the codes before it times (▶ gemv_arms6.cpp); a pack's codes are row-major, so the door takes this arm
 *   only when it is asked for. */
#define AMD_ROCM_BASE__ZZPRIVATE_BLOCK_ROWS 64u
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_blocked_rows(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                              const uint16_t* values, uint64_t rows, uint64_t columns,
                                                                                              unsigned int* overflowed) {
    __shared__ uint16_t table[256];
    __shared__ float leaves_of[32u * AMD_ROCM_BASE__ZZPRIVATE_BLOCK_ROWS];
    if (D == 8u)
        for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            table[e] = nn_base__turboquant__levels(8u)[e];
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t PER = 32u / D;                                     /* columns a 4-byte unit */
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint64_t units = columns / PER, row_blocks = (rows + 63u) / 64u;
    const uint32_t leaves = (uint32_t)((columns + 255u) / 256u);
    const __attribute__((address_space(1))) uint32_t* codes = (const __attribute__((address_space(1))) uint32_t*)amd_rocm_base__zzprivate_global((uint64_t)(uintptr_t)weights);
    for (uint64_t b = nn__silicon__block(); b < row_blocks; b += nn__silicon__blocks()) {
        __syncthreads();
        const __attribute__((address_space(1))) uint32_t* block = codes + b * units * 64u;
        for (uint32_t k = wave; k < leaves; k += AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
            const uint64_t first = (uint64_t)k * 256u / PER, end = (uint64_t)(k + 1u) * 256u / PER < units ? (uint64_t)(k + 1u) * 256u / PER : units;
            float leaf = 0.0f;
            for (uint64_t u = first; u < end; ++u) {
                const uint32_t word = block[u * 64u + lane];
                const uint64_t c = u * PER;
                if (D == 4u) {
                    uint32_t w[4];
                    amd_rocm_base__zzprivate_adjacent8(low, high, word, w);
                    const uint4 x = *(const uint4*)(values + c);
                    leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[0], x.x, false);
                    leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[1], x.y, false);
                    leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[2], x.z, false);
                    leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[3], x.w, false);
                } else if (D == 8u) {
                    const uint2 x = *(const uint2*)(values + c);
                    const uint32_t w0 = (uint32_t)table[word & 0xFFu] | ((uint32_t)table[(word >> 8) & 0xFFu] << 16);
                    const uint32_t w1 = (uint32_t)table[(word >> 16) & 0xFFu] | ((uint32_t)table[word >> 24] << 16);
                    leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w0, x.x, false);
                    leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w1, x.y, false);
                } else {
                    const uint32_t x = *(const uint32_t*)(values + c);
                    leaf = amd_rocm_base__zzprivate_leaf_step(leaf, word, x, false);
                }
            }
            leaves_of[k * 64u + lane] = leaf;
        }
        __syncthreads();
        const uint64_t r = b * 64u + lane;
        if (wave == 0u && r < rows) {
            float sum = leaves_of[lane];
            for (uint32_t k = 1u; k < leaves; ++k) sum = sum + leaves_of[k * 64u + lane];
            const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
            out[r] = nn_base__half__from_float(sum * scale, overflowed);
        }
    }
}
/* The same order and layout, eight waves a row block (512 lanes): wave w takes the leaves w, w + 8, …, so a row block's
 *   eight leaves run at once; within a leaf the codes are read 32 units ahead of the chain that takes them, and `x` through
 *   the scalar unit (`blocked64u`). */
#define AMD_ROCM_BASE__ZZPRIVATE_BLOCK_WAVES 8u
#define AMD_ROCM_BASE__ZZPRIVATE_BLOCK_AHEAD 32u
#define AMD_ROCM_BASE__ZZPRIVATE_BLOCK_BOUNDS __launch_bounds__(512)
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BLOCK_BOUNDS void amd_rocm_base__zzprivate_blocked_ahead_rows(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                          const uint16_t* values, uint64_t rows, uint64_t columns,
                                                                                          unsigned int* overflowed) {
    __shared__ uint16_t table[256];
    __shared__ float leaves_of[32u * AMD_ROCM_BASE__ZZPRIVATE_BLOCK_ROWS];
    if (D == 8u)
        for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_BLOCK_WAVES * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            table[e] = nn_base__turboquant__levels(8u)[e];
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t PER = 32u / D;
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint64_t units = columns / PER, row_blocks = (rows + 63u) / 64u;
    const uint32_t leaves = (uint32_t)((columns + 255u) / 256u);
    /* `x` through the scalar unit: its address is the wave's, so each step reads it once for the 64 lanes */
    const __attribute__((address_space(4))) uint32_t* xs = (const __attribute__((address_space(4))) uint32_t*)(uintptr_t)values;
    const __attribute__((address_space(1))) uint32_t* codes = (const __attribute__((address_space(1))) uint32_t*)amd_rocm_base__zzprivate_global((uint64_t)(uintptr_t)weights);
    for (uint64_t b = nn__silicon__block(); b < row_blocks; b += nn__silicon__blocks()) {
        __syncthreads();
        const __attribute__((address_space(1))) uint32_t* block = codes + b * units * 64u;
        for (uint32_t k = wave; k < leaves; k += AMD_ROCM_BASE__ZZPRIVATE_BLOCK_WAVES) {
            const uint64_t first = (uint64_t)k * 256u / PER, end = (uint64_t)(k + 1u) * 256u / PER < units ? (uint64_t)(k + 1u) * 256u / PER : units;
            float leaf = 0.0f;
            for (uint64_t u0 = first; u0 < end; u0 += AMD_ROCM_BASE__ZZPRIVATE_BLOCK_AHEAD) {
                uint32_t words[AMD_ROCM_BASE__ZZPRIVATE_BLOCK_AHEAD];
#pragma unroll
                for (uint32_t q = 0u; q < AMD_ROCM_BASE__ZZPRIVATE_BLOCK_AHEAD; ++q) words[q] = u0 + q < end ? block[(u0 + q) * 64u + lane] : 0u;
#pragma unroll
                for (uint32_t q = 0u; q < AMD_ROCM_BASE__ZZPRIVATE_BLOCK_AHEAD; ++q) {
                    if (u0 + q >= end) break;
                    const uint32_t word = words[q];
                    const uint64_t c = (u0 + q) * PER;
                    if (D == 4u) {
                        uint32_t w[4];
                        amd_rocm_base__zzprivate_adjacent8(low, high, word, w);
                        const uint4 x = make_uint4(xs[c / 2u], xs[c / 2u + 1u], xs[c / 2u + 2u], xs[c / 2u + 3u]);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[0], x.x, false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[1], x.y, false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[2], x.z, false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[3], x.w, false);
                    } else if (D == 8u) {
                        const uint2 x = make_uint2(xs[c / 2u], xs[c / 2u + 1u]);
                        const uint32_t w0 = (uint32_t)table[word & 0xFFu] | ((uint32_t)table[(word >> 8) & 0xFFu] << 16);
                        const uint32_t w1 = (uint32_t)table[(word >> 16) & 0xFFu] | ((uint32_t)table[word >> 24] << 16);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w0, x.x, false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w1, x.y, false);
                    } else {
                        const uint32_t x = xs[c / 2u];
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, word, x, false);
                    }
                }
            }
            leaves_of[k * 64u + lane] = leaf;
        }
        __syncthreads();
        const uint64_t r = b * 64u + lane;
        if (wave == 0u && r < rows) {
            float sum = leaves_of[lane];
            for (uint32_t k = 1u; k < leaves; ++k) sum = sum + leaves_of[k * 64u + lane];
            const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
            out[r] = nn_base__half__from_float(sum * scale, overflowed);
        }
    }
}
/* ① with leaves of L columns on the same layout (`SILVANN_NN290_GEMV=leafL32|leafL64|leafL256`, ⚖ 2026-12-18 *"yes, time
 *   leaves of 32 and 64 on the block layout"*): a row's columns in leaves of L from column 0, each a fused chain from +0 in
 *   column order, the leaves added in order, × scale, one half. A lane is a row and a leaf: a wave takes one leaf of a
 *   64-row block, reading its units of the 64 rows side by side, `x` through the scalar unit. A row block's leaves are
 *   dealt to G blocks (G = 1 when the row blocks fill the card), each block's four waves its leaves k, k + 4, …, their sums
 *   in shared memory. With G = 1 the first wave folds them; with G > 1 each block writes its sums to `parked` and counts
 *   itself in, and the block that counts last folds the row block — a lane a row walking the row's leaf sums in order
 *   (no block waits on another). */
template <uint32_t D, uint32_t L>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_leaf_blocks_rows(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                                                 const uint16_t* values, uint64_t rows, uint64_t columns,
                                                                                                 uint32_t G, float* parked, uint32_t* counted,
                                                                                                 unsigned int* overflowed) {
    __shared__ uint16_t table[256];
    extern __shared__ float leaves_of[];                              /* a block's leaves' sums, 64 a leaf */
    __shared__ uint32_t last;
    if (D == 8u)
        for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            table[e] = nn_base__turboquant__levels(8u)[e];
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t PER = 32u / D, UNITS = L / PER;                      /* columns a unit, units a leaf */
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint64_t units = columns / PER, row_blocks = (rows + 63u) / 64u;
    const uint32_t leaves = (uint32_t)((columns + L - 1u) / L), per_block = (leaves + G - 1u) / G;
    const __attribute__((address_space(4))) uint32_t* xs = (const __attribute__((address_space(4))) uint32_t*)(uintptr_t)values;
    const __attribute__((address_space(1))) uint32_t* codes = (const __attribute__((address_space(1))) uint32_t*)amd_rocm_base__zzprivate_global((uint64_t)(uintptr_t)weights);
    for (uint64_t item = nn__silicon__block(); item < row_blocks * G; item += nn__silicon__blocks()) {
        const uint64_t b = item / G;
        const uint32_t g = (uint32_t)(item % G), from = g * per_block < leaves ? g * per_block : leaves;
        const uint32_t to = from + per_block < leaves ? from + per_block : leaves;           /* a block past the last leaf has none */
        __syncthreads();
        const __attribute__((address_space(1))) uint32_t* block = codes + b * units * 64u;
        for (uint32_t k = from + wave; k < to; k += AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
            const uint64_t first = (uint64_t)k * UNITS, end = first + UNITS < units ? first + UNITS : units;
            float leaf = 0.0f;
            for (uint64_t u0 = first; u0 < end; u0 += (UNITS < 32u ? UNITS : 32u)) {
                const uint32_t AHEAD = UNITS < 32u ? UNITS : 32u;
                uint32_t words[UNITS < 32u ? UNITS : 32u];
#pragma unroll
                for (uint32_t q = 0u; q < AHEAD; ++q) words[q] = u0 + q < end ? block[(u0 + q) * 64u + lane] : 0u;
#pragma unroll
                for (uint32_t q = 0u; q < AHEAD; ++q) {
                    if (u0 + q >= end) break;
                    const uint32_t word = words[q];
                    const uint64_t c = (u0 + q) * PER;
                    if (D == 4u) {
                        uint32_t w[4];
                        amd_rocm_base__zzprivate_adjacent8(low, high, word, w);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[0], xs[c / 2u], false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[1], xs[c / 2u + 1u], false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[2], xs[c / 2u + 2u], false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[3], xs[c / 2u + 3u], false);
                    } else if (D == 8u) {
                        const uint32_t w0 = (uint32_t)table[word & 0xFFu] | ((uint32_t)table[(word >> 8) & 0xFFu] << 16);
                        const uint32_t w1 = (uint32_t)table[(word >> 16) & 0xFFu] | ((uint32_t)table[word >> 24] << 16);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w0, xs[c / 2u], false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w1, xs[c / 2u + 1u], false);
                    } else {
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, word, xs[c / 2u], false);
                    }
                }
            }
            leaves_of[(k - from) * 64u + lane] = leaf;
        }
        __syncthreads();
        const uint64_t r = b * 64u + lane;
        if (G == 1u) {
            if (wave == 0u && r < rows) {
                float sum = leaves_of[lane];
                for (uint32_t k = 1u; k < leaves; ++k) sum = sum + leaves_of[k * 64u + lane];
                const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
                out[r] = nn_base__half__from_float(sum * scale, overflowed);
            }
            continue;
        }
        for (uint32_t e = t; e < (to - from) * 64u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            parked[(b * leaves + from) * 64u + e] = leaves_of[e];
        __threadfence();
        __syncthreads();
        if (t == 0u) last = __hip_atomic_fetch_add(&counted[b], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == G - 1u ? 1u : 0u;
        __syncthreads();
        if (last != 0u && wave == 0u) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");             /* the other blocks' sums, past this unit's cache */
            if (r < rows) {
                /* the row's leaf sums read sixteen at a time, all sixteen loads before the first add, then added in order */
                const float* row_leaves = parked + b * leaves * 64u + lane;
                float sum = 0.0f;
                for (uint32_t k0 = 0u; k0 < leaves; k0 += 16u) {
                    float got[16];
#pragma unroll
                    for (uint32_t q = 0u; q < 16u; ++q) got[q] = k0 + q < leaves ? row_leaves[(k0 + q) * 64u] : 0.0f;
#pragma unroll
                    for (uint32_t q = 0u; q < 16u; ++q)
                        if (k0 + q < leaves) sum = k0 + q == 0u ? got[q] : sum + got[q];
                }
                const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
                out[r] = nn_base__half__from_float(sum * scale, overflowed);
            }
            if (lane == 0u) counted[b] = 0u;
        }
    }
}
/* The arm's own room for the parked leaf sums and the row blocks' counts, kept from call to call (a measurement's). */
static inline bool amd_rocm_base__zzprivate_leaf_blocks(uint16_t* out, const uint8_t* weights, const uint8_t* scales, uint64_t scales_room,
                                                        const uint16_t* values, uint64_t d, uint64_t rows, uint64_t columns, unsigned int* overflowed,
                                                        uint32_t L) {
    if ((d != 4u && d != 8u && d != 16u) || (L != 32u && L != 64u && L != 256u) || columns == 0u || columns % (32u / d * 4u) != 0u
        || (columns + L - 1u) / L > 128u
        || ((uint64_t)(uintptr_t)weights) % 16u != 0u || ((uint64_t)(uintptr_t)values) % 16u != 0u || (d != 16u && rows > scales_room / 2u) || rows == 0u)
        return false;
    static float* parked = 0;
    static uint32_t* counted = 0;
    static uint64_t parked_room = 0u, counted_room = 0u;
    const uint64_t row_blocks = (rows + 63u) / 64u, leaves = (columns + L - 1u) / L;   /* the last leaf may be short */
    const uint64_t units = amd_rocm_base__zzpackage_compute_units();
    uint64_t G = row_blocks >= 4u * units ? 1u : (4u * units + row_blocks - 1u) / row_blocks;
    const uint64_t most_G = (leaves + 3u) / 4u;
    if (G > most_G) G = most_G;
    if (G < 1u) G = 1u;
    if (G > 1u) {
        if (parked_room < row_blocks * leaves * 64u) {
            if (parked) (void)hipFree(parked);
            parked_room = row_blocks * leaves * 64u;
            if (hipMalloc((void**)&parked, parked_room * sizeof(float)) != hipSuccess) { parked = 0; parked_room = 0u; return false; }
        }
        if (counted_room < row_blocks) {
            if (counted) (void)hipFree(counted);
            counted_room = row_blocks;
            if (hipMalloc((void**)&counted, counted_room * sizeof(uint32_t)) != hipSuccess) { counted = 0; counted_room = 0u; return false; }
            (void)hipMemset(counted, 0, counted_room * sizeof(uint32_t));
        }
    }
#define AMD_ROCM_BASE__ZZPRIVATE_LEAF_BLOCKS_PICK(DD) \
    (L == 32u ? (const void*)amd_rocm_base__zzprivate_leaf_blocks_rows<DD, 32u> : L == 64u ? (const void*)amd_rocm_base__zzprivate_leaf_blocks_rows<DD, 64u> \
                                                                               : (const void*)amd_rocm_base__zzprivate_leaf_blocks_rows<DD, 256u>)
    const void* kernel = d == 4u ? AMD_ROCM_BASE__ZZPRIVATE_LEAF_BLOCKS_PICK(4u) : d == 8u ? AMD_ROCM_BASE__ZZPRIVATE_LEAF_BLOCKS_PICK(8u)
                                                                                         : AMD_ROCM_BASE__ZZPRIVATE_LEAF_BLOCKS_PICK(16u);
#undef AMD_ROCM_BASE__ZZPRIVATE_LEAF_BLOCKS_PICK
    const uint64_t want = row_blocks * G;
    const size_t room = (size_t)((leaves + G - 1u) / G) * 64u * sizeof(float);   /* 32 KB at the most */
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, room);
    const uint32_t blocks = want < most ? (uint32_t)want : most;
    uint32_t g32 = (uint32_t)G;
    void* args[] = { &out, &weights, &scales, &values, &rows, &columns, &g32, &parked, &counted, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
    return true;
}
static inline bool amd_rocm_base__zzprivate_blocked(uint16_t* out, const uint8_t* weights, const uint8_t* scales, uint64_t scales_room,
                                                    const uint16_t* values, uint64_t d, uint64_t rows, uint64_t columns, unsigned int* overflowed,
                                                    bool ahead) {
    if ((d != 4u && d != 8u && d != 16u) || columns == 0u || columns % (32u / d * 4u) != 0u || columns > 32u * 256u
        || ((uint64_t)(uintptr_t)weights) % 16u != 0u || ((uint64_t)(uintptr_t)values) % 16u != 0u || (d != 16u && rows > scales_room / 2u) || rows == 0u)
        return false;
    const uint64_t want = (rows + 63u) / 64u;
    if (ahead) {
        const void* kernel = d == 4u ? (const void*)amd_rocm_base__zzprivate_blocked_ahead_rows<4u>
                           : d == 8u ? (const void*)amd_rocm_base__zzprivate_blocked_ahead_rows<8u> : (const void*)amd_rocm_base__zzprivate_blocked_ahead_rows<16u>;
        const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_BLOCK_WAVES * AMD_ROCM_BASE__ZZPRIVATE_WAVE, 0u);
        const uint32_t blocks = want < most ? (uint32_t)want : most;
        void* args[] = { &out, &weights, &scales, &values, &rows, &columns, &overflowed };
        const hipError_t e = hipLaunchKernel(kernel, dim3(blocks), dim3(AMD_ROCM_BASE__ZZPRIVATE_BLOCK_WAVES * AMD_ROCM_BASE__ZZPRIVATE_WAVE), args, 0u, 0);
        amd_rocm_base__zzpackage_queued = 1u;   /* the calling verb returns before the card has run it (▶ sys.cuh) */
        if (e != hipSuccess) {
            fprintf(stderr, AMD_ROCM_BASE__NAME ": a row kernel did not launch (%u blocks): %s\n", blocks, hipGetErrorString(e));
            amd_rocm_base__zzpackage_launch_refused();
        }
        return true;
    }
    const void* kernel = d == 4u ? (const void*)amd_rocm_base__zzprivate_blocked_rows<4u> : d == 8u ? (const void*)amd_rocm_base__zzprivate_blocked_rows<8u>
                                                                                                    : (const void*)amd_rocm_base__zzprivate_blocked_rows<16u>;
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, 0u);
    const uint32_t blocks = want < most ? (uint32_t)want : most;
    void* args[] = { &out, &weights, &scales, &values, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, 0u);
    return true;
}

/* ══ ① RE-SHAPED AS UNIT PARTIALS, ON ROW-MAJOR CODES (a measured arm, `SILVANN_NN290_GEMV=units16|units32|units64`, `q` and `d` wider loads) ═══
 * ⚖ 2026-12-18 *"yes, send it to both"*: a row's 4-byte units (8 columns at 4 bits, 4 at 8, 2 at 16) dealt round-robin to P
 *   partials — unit u to partial u mod P; each partial a fused chain from +0 over its units in order, a unit's columns in
 *   column order; then the P partials folded by the fixed halving tree (partial[i] + partial[i + h], i < h, h = P/2 … 1);
 *   × the row's scale; one half. A row is P / Q lanes, a lane Q partials (Q 1; 2 with 8-byte loads, the `d` arms; 4 with 16-byte, the `q`):
 *   at a step the row's lanes read 4·P contiguous bytes, a lane its own Q units. `x` is staged in shared memory once a
 *   block, permuted into the order the lanes read it — for each step and each pair of a unit's columns, the P partials'
 *   pairs side by side (a word each) — so a lane's reads are consecutive words and meet no bank twice; the permutation is
 *   inside the call (every block makes its own, O(columns)). The tree: the strides Q and wider across lanes (shuffles
 *   within the row's lanes), the narrower within a lane. */
/* A launch's matrices — the one-matrix door's one, the grouped door's groups (one `x`), or the weighted sum's one group —
 *   each its row blocks' items from `first[i]`; `weight` 0, no sum. */
typedef struct amd_rocm_base__units_job {
    uint64_t codes[NN__MATRIX_GROUPS__MAX], scales[NN__MATRIX_GROUPS__MAX], rows[NN__MATRIX_GROUPS__MAX], out_at[NN__MATRIX_GROUPS__MAX];
    uint64_t first[NN__MATRIX_GROUPS__MAX + 1u];
    uint64_t count, columns;
    uint16_t* out; const uint16_t* values; const uint16_t* weight; const uint16_t* residual; unsigned int* over;
    uint32_t where;                                                   /* 1: `x` read where it lies (a wide row), not staged */
} amd_rocm_base__units_job;
/* x staged permuted, and nn's 8-bit levels, in a block's shared memory (every thread calls it; one wait at its end). */
template <uint32_t D, uint32_t P>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_unit_partials_stage(uint32_t* xs, uint16_t* table, const uint16_t* values,
                                                                                     uint64_t columns) {
    const uint32_t PER = 32u / D, PAIRS = PER / 2u;
    if (D == 8u)
        for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            table[e] = nn_base__turboquant__levels(8u)[e];
    const uint64_t units = columns / PER, steps = (units + P - 1u) / P;
    for (uint64_t w = (uint64_t)nn__silicon__lane(); w < steps * PAIRS * P; w += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
        const uint64_t p = w % P, k = (w / P) % PAIRS, st = w / P / PAIRS, u = st * P + p;
        xs[w] = u < units ? ((const uint32_t*)values)[(u * PER) / 2u + k] : 0u;
    }
    __syncthreads();
}
/* One row block of a matrix: its rows' partials and the tree — the row's dot before its scale on the row's first lane
 *   (`*first_lane` true there), the row in `*row_out`. `XG`: `x` read where it lies (`xg`, through the caches — every row
 *   reads the same x, a wave a contiguous run of it a step) rather than staged; the same words, so the same sums. */
template <uint32_t D, uint32_t P, uint32_t Q, bool XG = false>
static __device__ __forceinline__ float amd_rocm_base__zzprivate_unit_partials_dot(const uint32_t* xs, const uint16_t* table, uint64_t codes,
                                                                                    uint64_t rows, uint64_t row_block, uint64_t columns,
                                                                                    uint64_t* row_out, bool* first_lane, const uint16_t* xg = 0) {
    const uint32_t PER = 32u / D, PAIRS = PER / 2u, LANES = P / Q;    /* columns a unit, column pairs a unit, lanes a row */
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t t = (uint32_t)nn__silicon__lane(), l = t % LANES, lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t per_block = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / LANES;
    const uint64_t units = columns / PER, steps = (units + P - 1u) / P, row_bytes = columns * D / 8u;
    const uint64_t r = row_block * per_block + t / LANES, rr = r < rows ? r : rows - 1u;
    amd_rocm_base__global_byte* row = amd_rocm_base__zzprivate_global(codes) + rr * row_bytes;
    float acc[Q];
#pragma unroll
    for (uint32_t q = 0u; q < Q; ++q) acc[q] = 0.0f;
    /* `AHEAD` steps' codes loaded before the first is taken (a step's word a load, the rows' 4-byte units on 4 bytes) */
    const uint32_t AHEAD = Q == 1u ? 8u : Q == 2u ? 4u : 2u;
    for (uint64_t s0 = 0u; s0 < steps; s0 += AHEAD) {
        uint32_t words[AHEAD][Q];
#pragma unroll
        for (uint32_t a = 0u; a < AHEAD; ++a) {
            const uint64_t u0 = (s0 + a) * P + (uint64_t)l * Q;
            if (Q == 4u && u0 + 4u <= units) {
                amd_rocm_base__zzprivate_words16(row + u0 * 4u, words[a]);
            } else if (Q == 2u && u0 + 2u <= units) {
                const uint64_t pair = *(amd_rocm_base__global_word*)(row + u0 * 4u);
                words[a][0] = (uint32_t)pair; words[a][Q - 1u] = (uint32_t)(pair >> 32);
            } else {
#pragma unroll
                for (uint32_t q = 0u; q < Q; ++q)
                    words[a][q] = u0 + q < units ? ((const __attribute__((address_space(1))) uint32_t*)row)[u0 + q] : 0u;
            }
        }
#pragma unroll
        for (uint32_t a = 0u; a < AHEAD; ++a) {
            const uint64_t st = s0 + a;
            if (st >= steps) break;
            const uint64_t u0 = st * P + (uint64_t)l * Q;               /* the lane's first unit this step */
            const uint32_t* word = words[a];
#pragma unroll
            for (uint32_t q = 0u; q < Q; ++q) {
                if (u0 + q >= units) break;
                const uint32_t p = l * Q + q;
                const uint32_t XS = XG ? 1u : P;                         /* pair k at xp[k · XS] */
                const uint32_t* xp = XG ? (const uint32_t*)(const void*)xg + ((st * P + p) * PER) / 2u : xs + (st * PAIRS) * P + p;
                if (D == 4u) {
                    uint32_t w4[4];
                    amd_rocm_base__zzprivate_adjacent8(low, high, word[q], w4);
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) acc[q] = amd_rocm_base__zzprivate_leaf_step(acc[q], w4[k], xp[k * XS], false);
                } else if (D == 8u) {
                    const uint32_t w0 = (uint32_t)table[word[q] & 0xFFu] | ((uint32_t)table[(word[q] >> 8) & 0xFFu] << 16);
                    const uint32_t w1 = (uint32_t)table[(word[q] >> 16) & 0xFFu] | ((uint32_t)table[word[q] >> 24] << 16);
                    acc[q] = amd_rocm_base__zzprivate_leaf_step(acc[q], w0, xp[0], false);
                    acc[q] = amd_rocm_base__zzprivate_leaf_step(acc[q], w1, xp[XS], false);
                } else {
                    acc[q] = amd_rocm_base__zzprivate_leaf_step(acc[q], word[q], xp[0], false);
                }
            }
        }
    }
    /* the halving tree: strides of Q partials and more across the row's lanes, then within the lane */
#pragma unroll
    for (uint32_t h = P / 2u; h >= Q && h >= 1u; h /= 2u) {
        const uint32_t from = h / Q;                                   /* the lane holding partial i + h */
#pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) {
            const float other = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(acc[q]), (int)(lane + from)));
            if (l < from) acc[q] = acc[q] + other;
        }
        if (h == 1u) break;
    }
#pragma unroll
    for (uint32_t h = Q / 2u; h >= 1u; h /= 2u) {
#pragma unroll
        for (uint32_t q = 0u; q < h; ++q) acc[q] = acc[q] + acc[q + h];
        if (h == 1u) break;
    }
    *row_out = r;
    *first_lane = l == 0u;
    return acc[0];
}
/* One row block of a matrix: its rows' partials, the tree, and each row's half (or the weighted sum's). */
template <uint32_t D, uint32_t P, uint32_t Q, bool XG = false>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_unit_partials_item(const uint32_t* xs, const uint16_t* table, uint64_t codes,
                                                                                    const uint8_t* scales, uint64_t rows, uint64_t row_block,
                                                                                    uint64_t columns, uint16_t* out, uint64_t out_at,
                                                                                    const uint16_t* weight, const uint16_t* residual,
                                                                                    unsigned int* over, const uint16_t* xg = 0) {
    uint64_t r = 0u;
    bool first = false;
    const float dot = amd_rocm_base__zzprivate_unit_partials_dot<D, P, Q, XG>(xs, table, codes, rows, row_block, columns, &r, &first, xg);
    if (first && r < rows) {
        const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
        const float value = dot * scale;
        if (weight == 0) {
            out[out_at + r] = nn_base__half__from_float(value, over);
        } else {
            const float part = __builtin_fmaf(value, nn__silicon__half_to_float(weight[out_at]), 0.0f);
            out[r] = nn_base__half__from_float(nn__silicon__half_to_float(residual[r]) + part, over);
        }
    }
}
/* The same row block's dot with `x` held in the lane's registers — a lane its partial's `XW` words (a word two columns'
 *   halves), the same for every row, read once a block from the permuted `x` (`XW` = columns / 2P: 16 at 2,048 columns and
 *   P = 64) — and every step's codes loaded before the first is taken. One partial a lane; the row's dot before its scale on
 *   the row's first lane (`*first_lane` true there), the row in `*row_out`. */
template <uint32_t D, uint32_t P, uint32_t XW>
static __device__ __forceinline__ float amd_rocm_base__zzprivate_unit_partials_dot_held(const uint32_t* xr, const uint16_t* table, uint64_t codes,
                                                                                         uint64_t rows, uint64_t row_block, uint64_t* row_out,
                                                                                         bool* first_lane) {
    const uint32_t PER = 32u / D, PAIRS = PER / 2u, STEPS = XW / PAIRS, UNITS = STEPS * P;
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t t = (uint32_t)nn__silicon__lane(), l = t % P, lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t per_block = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / P;
    const uint64_t row_bytes = (uint64_t)UNITS * 4u;
    const uint64_t r = row_block * per_block + t / P, rr = r < rows ? r : rows - 1u;
    const __attribute__((address_space(1))) uint32_t* row =
        (const __attribute__((address_space(1))) uint32_t*)(amd_rocm_base__zzprivate_global(codes) + rr * row_bytes);
    uint32_t words[STEPS];
#pragma unroll
    for (uint32_t st = 0u; st < STEPS; ++st) words[st] = row[st * P + l];
    float acc = 0.0f;
#pragma unroll
    for (uint32_t st = 0u; st < STEPS; ++st) {
        const uint32_t* xp = xr + st * PAIRS;                              /* pair k at xp[k] */
        if (D == 4u) {
            uint32_t w4[4];
            amd_rocm_base__zzprivate_adjacent8(low, high, words[st], w4);
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) acc = amd_rocm_base__zzprivate_leaf_step(acc, w4[k], xp[k], false);
        } else if (D == 8u) {
            const uint32_t w0 = (uint32_t)table[words[st] & 0xFFu] | ((uint32_t)table[(words[st] >> 8) & 0xFFu] << 16);
            const uint32_t w1 = (uint32_t)table[(words[st] >> 16) & 0xFFu] | ((uint32_t)table[words[st] >> 24] << 16);
            acc = amd_rocm_base__zzprivate_leaf_step(acc, w0, xp[0], false);
            acc = amd_rocm_base__zzprivate_leaf_step(acc, w1, xp[1], false);
        } else {
            acc = amd_rocm_base__zzprivate_leaf_step(acc, words[st], xp[0], false);
        }
    }
#pragma unroll
    for (uint32_t h = P / 2u; h >= 1u; h /= 2u) {
        const float other = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(acc), (int)(lane + h)));
        if (l < h) acc = acc + other;
        if (h == 1u) break;
    }
    *row_out = r;
    *first_lane = l == 0u;
    return acc;
}
/* The held row block's half (or the weighted sum's). */
template <uint32_t D, uint32_t P, uint32_t XW>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_unit_partials_item_held(const uint32_t* xr, const uint16_t* table, uint64_t codes,
                                                                                         const uint8_t* scales, uint64_t rows, uint64_t row_block,
                                                                                         uint16_t* out, uint64_t out_at, const uint16_t* weight,
                                                                                         const uint16_t* residual, unsigned int* over) {
    uint64_t r = 0u;
    bool first = false;
    const float acc = amd_rocm_base__zzprivate_unit_partials_dot_held<D, P, XW>(xr, table, codes, rows, row_block, &r, &first);
    if (first && r < rows) {
        const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
        const float value = acc * scale;
        if (weight == 0) {
            out[out_at + r] = nn_base__half__from_float(value, over);
        } else {
            const float part = __builtin_fmaf(value, nn__silicon__half_to_float(weight[out_at]), 0.0f);
            out[r] = nn_base__half__from_float(nn__silicon__half_to_float(residual[r]) + part, over);
        }
    }
}
/* One matrix: its arguments plain. */
template <uint32_t D, uint32_t P, uint32_t Q>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_unit_partials_rows(uint16_t* out, uint64_t weights, const uint8_t* scales,
                                                                                                   const uint16_t* values, uint64_t rows, uint64_t columns,
                                                                                                   const uint16_t* weight, const uint16_t* residual,
                                                                                                   unsigned int* over, uint32_t hold) {
    __shared__ uint16_t table[256];
    extern __shared__ uint32_t xs[];                                  /* `x` permuted: word ((s·PAIRS + k)·P + p) the pair k of step s, partial p */
    const uint64_t per_block = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / (P / Q);
    /* ⭐ `x` WHERE IT LIES for a wide row (`hold` 2): nothing staged but the levels, so the shared memory takes no room */
    if (hold == 2u) {
        amd_rocm_base__zzprivate_unit_partials_stage<D, P>(xs, table, values, 0u);
        for (uint64_t b = nn__silicon__block(); b * per_block < rows; b += nn__silicon__blocks())
            amd_rocm_base__zzprivate_unit_partials_item<D, P, Q, true>(xs, table, weights, scales, rows, b, columns, out, 0u, weight, residual, over, values);
        return;
    }
    amd_rocm_base__zzprivate_unit_partials_stage<D, P>(xs, table, values, columns);
    /* ⭐ `x` IN THE LANE'S REGISTERS where a row is 2P · XW columns (one partial a lane): read once, kept for every row */
#define AMD_ROCM_BASE__ZZPRIVATE_UNITS_HELD(XW) \
    if (hold != 0u && Q == 1u && columns == 2u * P * (XW)) { \
        uint32_t xr[(XW)]; \
        const uint32_t l = (uint32_t)nn__silicon__lane() % P; \
        _Pragma("unroll") for (uint32_t k = 0u; k < (XW); ++k) xr[k] = xs[k * P + l]; \
        for (uint64_t b = nn__silicon__block(); b * per_block < rows; b += nn__silicon__blocks()) \
            amd_rocm_base__zzprivate_unit_partials_item_held<D, P, (XW)>(xr, table, weights, scales, rows, b, out, 0u, weight, residual, over); \
        return; \
    }
    AMD_ROCM_BASE__ZZPRIVATE_UNITS_HELD(4u)
    AMD_ROCM_BASE__ZZPRIVATE_UNITS_HELD(8u)
    AMD_ROCM_BASE__ZZPRIVATE_UNITS_HELD(16u)
    AMD_ROCM_BASE__ZZPRIVATE_UNITS_HELD(32u)
#undef AMD_ROCM_BASE__ZZPRIVATE_UNITS_HELD
    for (uint64_t b = nn__silicon__block(); b * per_block < rows; b += nn__silicon__blocks())
        amd_rocm_base__zzprivate_unit_partials_item<D, P, Q>(xs, table, weights, scales, rows, b, columns, out, 0u, weight, residual, over);
}
/* A launch's groups: the job read where it was passed, the kernel's arguments — an index found at run time into a job
 *   taken by value copies it to the lanes' private memory. */
template <uint32_t D, uint32_t P, uint32_t Q>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_unit_partials_groups_rows(amd_rocm_base__units_job j) {
    __shared__ uint16_t table[256];
    extern __shared__ uint32_t xs[];
    amd_rocm_base__zzprivate_unit_partials_stage<D, P>(xs, table, j.values, j.where ? 0u : j.columns);
    const __attribute__((address_space(4))) amd_rocm_base__units_job* jp =
        (const __attribute__((address_space(4))) amd_rocm_base__units_job*)__builtin_amdgcn_kernarg_segment_ptr();
    for (uint64_t item = nn__silicon__block(); item < jp->first[jp->count]; item += nn__silicon__blocks()) {
        uint64_t i = 0u;
        while (item >= jp->first[i + 1u]) ++i;
        if (j.where)
            amd_rocm_base__zzprivate_unit_partials_item<D, P, Q, true>(xs, table, jp->codes[i], (const uint8_t*)(uintptr_t)jp->scales[i], jp->rows[i],
                                                                       item - jp->first[i], j.columns, j.out, jp->out_at[i], j.weight, j.residual, j.over,
                                                                       j.values);
        else
            amd_rocm_base__zzprivate_unit_partials_item<D, P, Q>(xs, table, jp->codes[i], (const uint8_t*)(uintptr_t)jp->scales[i], jp->rows[i],
                                                                 item - jp->first[i], j.columns, j.out, jp->out_at[i], j.weight, j.residual, j.over);
    }
}
/* The groups' GEMVs as unit partials — every group one width and the door's `columns`, codes on 4 bytes — or false, nothing
 *   launched. A weight names the weighted sum (one group). */
/* ⭐ A WIDE ROW IN SLICES — nn's ① at P = 64 where `x` is too wide to stage: lane `l` is partial `l` of every row, so its units
 *   — `l`, `l + 64`, … — and the `x` they meet are the same for every row. A wave takes `RW` rows; the row walked `S` steps (a
 *   step 64 units) a slice: the lane's `x` for the slice read into registers once, then each row's codes for the slice, a
 *   contiguous run of 256 bytes a step, onto that row's partial — each partial's units in rising order, as nn's, so nn's
 *   bits. Then the tree, a row at a time. `x` is read once a wave a slice rather than once a row a step. */
#define AMD_ROCM_BASE__ZZPRIVATE_SLICED_ROWS   4u      /* rows a wave where the arm names none */
#define AMD_ROCM_BASE__ZZPRIVATE_SLICED_STEPS  8u      /* steps a slice */
template <uint32_t D, uint32_t RW>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_unit_partials_sliced(uint16_t* out, uint64_t weights, const uint8_t* scales,
                                                                                                     const uint16_t* values, uint64_t rows, uint64_t columns,
                                                                                                     const uint16_t* weight, const uint16_t* residual,
                                                                                                     unsigned int* over) {
    const uint32_t P = 64u, PER = 32u / D, PAIRS = PER / 2u, S = AMD_ROCM_BASE__ZZPRIVATE_SLICED_STEPS;
    __shared__ uint16_t table[256];
    extern __shared__ uint32_t xs[];
    amd_rocm_base__zzprivate_unit_partials_stage<D, P>(xs, table, values, 0u);   /* the 8-bit levels alone */
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t t = (uint32_t)nn__silicon__lane(), l = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE, wave = t / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t units = columns / PER, steps = (units + P - 1u) / P, row_bytes = columns * D / 8u;
    const uint64_t per_block = (uint64_t)AMD_ROCM_BASE__ZZPRIVATE_ROWS * RW;
    const uint32_t* xw = (const uint32_t*)(const void*)values;
    for (uint64_t b = nn__silicon__block(); b * per_block < rows; b += nn__silicon__blocks()) {
        const uint64_t r0 = b * per_block + (uint64_t)wave * RW;
        float acc[RW];
#pragma unroll
        for (uint32_t r = 0u; r < RW; ++r) acc[r] = 0.0f;
        for (uint64_t s0 = 0u; s0 < steps; s0 += S) {
            uint32_t xr[AMD_ROCM_BASE__ZZPRIVATE_SLICED_STEPS][PAIRS];
#pragma unroll
            for (uint32_t st = 0u; st < S; ++st) {
                const uint64_t u = (s0 + st) * P + l;
#pragma unroll
                for (uint32_t k = 0u; k < PAIRS; ++k) xr[st][k] = u < units ? xw[(u * PER) / 2u + k] : 0u;
            }
#pragma unroll
            for (uint32_t r = 0u; r < RW; ++r) {
                const uint64_t rr = r0 + r < rows ? r0 + r : rows - 1u;
                const __attribute__((address_space(1))) uint32_t* row =
                    (const __attribute__((address_space(1))) uint32_t*)(amd_rocm_base__zzprivate_global(weights) + rr * row_bytes);
                uint32_t w[AMD_ROCM_BASE__ZZPRIVATE_SLICED_STEPS];
#pragma unroll
                for (uint32_t st = 0u; st < S; ++st) {
                    const uint64_t u = (s0 + st) * P + l;
                    w[st] = u < units ? row[u] : 0u;
                }
#pragma unroll
                for (uint32_t st = 0u; st < S; ++st) {
                    if ((s0 + st) * P + l >= units) break;                  /* the lane's units end: nothing more onto its partial */
                    if (D == 4u) {
                        uint32_t w4[4];
                        amd_rocm_base__zzprivate_adjacent8(low, high, w[st], w4);
#pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) acc[r] = amd_rocm_base__zzprivate_leaf_step(acc[r], w4[k], xr[st][k], false);
                    } else if (D == 8u) {
                        const uint32_t w0 = (uint32_t)table[w[st] & 0xFFu] | ((uint32_t)table[(w[st] >> 8) & 0xFFu] << 16);
                        const uint32_t w1 = (uint32_t)table[(w[st] >> 16) & 0xFFu] | ((uint32_t)table[w[st] >> 24] << 16);
                        acc[r] = amd_rocm_base__zzprivate_leaf_step(acc[r], w0, xr[st][0], false);
                        acc[r] = amd_rocm_base__zzprivate_leaf_step(acc[r], w1, xr[st][PAIRS - 1u], false);
                    } else {
                        acc[r] = amd_rocm_base__zzprivate_leaf_step(acc[r], w[st], xr[st][0], false);
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t r = 0u; r < RW; ++r) {
            float a = acc[r];
#pragma unroll
            for (uint32_t h = P / 2u; h >= 1u; h /= 2u) {
                const float other = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(a), (int)(l + h)));
                if (l < h) a = a + other;
                if (h == 1u) break;
            }
            const uint64_t rw = r0 + r;
            if (l == 0u && rw < rows) {
                const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)scales[rw * 2ull] | ((uint32_t)scales[rw * 2ull + 1ull] << 8)));
                const float value = a * scale;
                if (weight == 0) {
                    out[rw] = nn_base__half__from_float(value, over);
                } else {
                    const float part = __builtin_fmaf(value, nn__silicon__half_to_float(weight[0]), 0.0f);
                    out[rw] = nn_base__half__from_float(nn__silicon__half_to_float(residual[rw]) + part, over);
                }
            }
        }
    }
}
/* `x` staged permuted at width `d`: its bytes in a block's shared memory — whole steps of P units, a unit's column pairs a word. */
static inline uint64_t amd_rocm_base__zzprivate_units_room(uint64_t d, uint64_t columns, uint32_t P) {
    const uint64_t per = 32u / d, units = columns / per, steps = (units + P - 1u) / P;
    return steps * (per / 2u) * P * 4u;
}
/* The most of a block's shared memory `x` may take: gfx906's 64 KB less the 8-bit levels' 512 bytes and a margin. */
#define AMD_ROCM_BASE__ZZPRIVATE_UNITS_ROOM 61440u
/* ...and the widest row the sliced kernel was measured past (an internal arm): `x` is staged wherever it fits the room above —
 *   the 4B's and Ministral 14B's decode 0.953 and 0.951 of the kernels before NN-290 staged, the sliced kernel at best 0.942 and
 *   0.863, `x` read where it lies 0.846 and 0.843 (`MEASURED` node03 MI50, ▶ the backlog's §NN-310) — and read where it lies
 *   only past it. */
#define AMD_ROCM_BASE__ZZPRIVATE_UNITS_STAGED 8192u
/* ...`go` false: whether it would launch, nothing launched — so a door splitting its groups launches all or none. */
static inline bool amd_rocm_base__zzprivate_unit_partials_groups_go(uint16_t* out, const nn__matrix_groups* gate, const uint64_t* rooms,
                                                                    const uint16_t* values, uint64_t columns, const uint16_t* weight,
                                                                    const uint16_t* residual, unsigned int* overflowed, uint32_t P, uint32_t Q,
                                                                    bool go) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || (weight != 0 && gate->count != 1u) || (P != 16u && P != 32u && P != 64u))
        return false;
    const uint64_t d = gate->d[0];
    if ((d != 4u && d != 8u && d != 16u) || columns == 0u || columns % (32u / d) != 0u || ((uint64_t)(uintptr_t)values) % 4u != 0u)
        return false;
    const bool where = amd_rocm_base__zzprivate_units_room(d, columns, P) > AMD_ROCM_BASE__ZZPRIVATE_UNITS_ROOM;
    bool sliced_arm = false;
    const uint64_t row_bytes = columns * d / 8u;
    for (uint64_t i = 0u; i < gate->count; ++i) {
        if (gate->d[i] != d || gate->rows[i] == 0u || rooms[2u * i] < gate->rows[i] * row_bytes || (d != 16u && rooms[2u * i + 1u] < gate->rows[i] * 2u)
            || gate->codes[i] % 4u != 0u) return false;
        if (gate->codes[i] % (4u * Q) != 0u || row_bytes % (4u * Q) != 0u) Q = 1u;   /* wide loads: a row's codes on their width */
    }
    if (P != 64u && Q == 2u) Q = 1u;                                                /* the shapes made */
    const bool one = gate->count == 1u;                               /* one matrix: its arguments plain */
#define AMD_ROCM_BASE__ZZPRIVATE_UNITS_PICK(K, DD) \
    (P == 16u ? (Q == 4u ? (const void*)K<DD, 16u, 4u> : (const void*)K<DD, 16u, 1u>) \
   : P == 32u ? (Q == 4u ? (const void*)K<DD, 32u, 4u> : (const void*)K<DD, 32u, 1u>) \
              : (Q == 4u ? (const void*)K<DD, 64u, 4u> : Q == 2u ? (const void*)K<DD, 64u, 2u> : (const void*)K<DD, 64u, 1u>))
#define AMD_ROCM_BASE__ZZPRIVATE_UNITS_KERNEL(K) \
    (d == 4u ? AMD_ROCM_BASE__ZZPRIVATE_UNITS_PICK(K, 4u) : d == 8u ? AMD_ROCM_BASE__ZZPRIVATE_UNITS_PICK(K, 8u) : AMD_ROCM_BASE__ZZPRIVATE_UNITS_PICK(K, 16u))
    const void* kernel = one ? AMD_ROCM_BASE__ZZPRIVATE_UNITS_KERNEL(amd_rocm_base__zzprivate_unit_partials_rows)
                             : AMD_ROCM_BASE__ZZPRIVATE_UNITS_KERNEL(amd_rocm_base__zzprivate_unit_partials_groups_rows);
#undef AMD_ROCM_BASE__ZZPRIVATE_UNITS_KERNEL
#undef AMD_ROCM_BASE__ZZPRIVATE_UNITS_PICK
    if (!go) return true;
    const uint64_t per = 32u / d, units = columns / per, steps = (units + P - 1u) / P;
    const size_t room = where ? 0u : (size_t)steps * (per / 2u) * P * 4u; /* `x` permuted, padded to whole steps; none read where it lies */
    const uint64_t per_block = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / (P / Q);
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, room);
    if (one && sliced_arm && P == 64u) {
        uint64_t weights = gate->codes[0], rows = gate->rows[0];
        const uint8_t* scales = (const uint8_t*)(uintptr_t)gate->luts[0];
        uint16_t* out_at = weight != 0 ? out : out + gate->out_at[0];
        const uint16_t* weight_at = weight != 0 ? weight + gate->out_at[0] : weight;
        uint32_t rw = AMD_ROCM_BASE__ZZPRIVATE_SLICED_ROWS;
#define AMD_ROCM_BASE__ZZPRIVATE_SLICED_PICK(DD) \
        (rw == 1u ? (const void*)amd_rocm_base__zzprivate_unit_partials_sliced<DD, 1u> : rw == 2u ? (const void*)amd_rocm_base__zzprivate_unit_partials_sliced<DD, 2u> \
       : rw == 8u ? (const void*)amd_rocm_base__zzprivate_unit_partials_sliced<DD, 8u> : (const void*)amd_rocm_base__zzprivate_unit_partials_sliced<DD, 4u>)
        const void* sliced = d == 4u ? AMD_ROCM_BASE__ZZPRIVATE_SLICED_PICK(4u) : d == 8u ? AMD_ROCM_BASE__ZZPRIVATE_SLICED_PICK(8u)
                                     : AMD_ROCM_BASE__ZZPRIVATE_SLICED_PICK(16u);
#undef AMD_ROCM_BASE__ZZPRIVATE_SLICED_PICK
        const uint64_t per = (uint64_t)AMD_ROCM_BASE__ZZPRIVATE_ROWS * rw;
        const uint32_t room_most = amd_rocm_base__zzpackage_resident(sliced, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, 0u);
        const uint64_t want = (rows + per - 1u) / per;
        const uint32_t blocks = want < room_most ? (uint32_t)want : room_most;
        void* args[] = { &out_at, &weights, &scales, &values, &rows, &columns, &weight_at, &residual, &overflowed };
        amd_rocm_base__zzprivate_launch_room(sliced, blocks, args, 0u);
        return true;
    }
    if (one) {
        uint64_t weights = gate->codes[0], rows = gate->rows[0];
        const uint8_t* scales = (const uint8_t*)(uintptr_t)gate->luts[0];
        const uint64_t want = (rows + per_block - 1u) / per_block;
        const uint32_t blocks = want < most ? (uint32_t)want : most;
        /* a weighted sum's `out_at` names its weight among the door's, not a place in `out` */
        uint16_t* out_at = weight != 0 ? out : out + gate->out_at[0];
        const uint16_t* weight_at = weight != 0 ? weight + gate->out_at[0] : weight;
        uint32_t hold = where ? 2u : 1u;
        void* args[] = { &out_at, &weights, &scales, &values, &rows, &columns, &weight_at, &residual, &overflowed, &hold };
        amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
        return true;
    }
    amd_rocm_base__units_job j = {};
    j.first[0] = 0u;
    for (uint64_t i = 0u; i < gate->count; ++i) {
        j.codes[i] = gate->codes[i]; j.scales[i] = gate->luts[i]; j.rows[i] = gate->rows[i]; j.out_at[i] = gate->out_at[i];
        j.first[i + 1u] = j.first[i] + (gate->rows[i] + per_block - 1u) / per_block;
    }
    j.count = gate->count; j.columns = columns; j.out = out; j.values = values; j.weight = weight; j.residual = residual; j.over = overflowed;
    j.where = where ? 1u : 0u;
    const uint32_t blocks = j.first[j.count] < most ? (uint32_t)j.first[j.count] : most;
    void* args[] = { &j };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
    return true;
}
static inline bool amd_rocm_base__zzprivate_unit_partials_groups(uint16_t* out, const nn__matrix_groups* gate, const uint64_t* rooms,
                                                                 const uint16_t* values, uint64_t columns, const uint16_t* weight,
                                                                 const uint16_t* residual, unsigned int* overflowed, uint32_t P, uint32_t Q) {
    return amd_rocm_base__zzprivate_unit_partials_groups_go(out, gate, rooms, values, columns, weight, residual, overflowed, P, Q, true);
}
/* ⭐ GROUPS OF MIXED WIDTHS — a 4-bit expert's gate and up beside an 8-bit shared expert's: a launch a width, each its groups'
 *   outputs at their own `out_at`, every launch checked before the first — all of them or none (false). */
static inline bool amd_rocm_base__zzprivate_unit_partials_widths(uint16_t* out, const nn__matrix_groups* gate, const uint64_t* rooms,
                                                                 const uint16_t* values, uint64_t columns, unsigned int* overflowed,
                                                                 uint32_t P, uint32_t Q) {
    static const uint64_t widths[3] = { 4u, 8u, 16u };
    nn__matrix_groups part[3] = {};
    uint64_t part_rooms[3][2u * NN__MATRIX_GROUPS__MAX];
    uint64_t seen = 0u;
    for (uint32_t w = 0u; w < 3u; ++w) {
        for (uint64_t i = 0u; i < gate->count && i < NN__MATRIX_GROUPS__MAX; ++i) {
            if (gate->d[i] != widths[w]) continue;
            const uint64_t k = part[w].count++;
            part[w].codes[k] = gate->codes[i]; part[w].luts[k] = gate->luts[i]; part[w].rows[k] = gate->rows[i];
            part[w].d[k] = gate->d[i]; part[w].out_at[k] = gate->out_at[i];
            part_rooms[w][2u * k] = rooms[2u * i]; part_rooms[w][2u * k + 1u] = rooms[2u * i + 1u];
        }
        seen += part[w].count;
    }
    if (seen != gate->count) return false;                          /* a width the kernels do not take */
    for (uint32_t w = 0u; w < 3u; ++w)
        if (part[w].count != 0u && !amd_rocm_base__zzprivate_unit_partials_groups_go(out, &part[w], part_rooms[w], values, columns, 0, 0,
                                                                                     overflowed, P, Q, false)) return false;
    for (uint32_t w = 0u; w < 3u; ++w)
        if (part[w].count != 0u) (void)amd_rocm_base__zzprivate_unit_partials_groups(out, &part[w], part_rooms[w], values, columns, 0, 0, overflowed, P, Q);
    return true;
}
static inline bool amd_rocm_base__zzprivate_unit_partials(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                          uint64_t scales_room, const uint16_t* values, uint64_t d, uint64_t rows, uint64_t columns,
                                                          unsigned int* overflowed, uint32_t P, uint32_t Q) {
    nn__matrix_groups one = {};
    one.codes[0] = (uint64_t)(uintptr_t)weights; one.luts[0] = (uint64_t)(uintptr_t)scales; one.rows[0] = rows; one.d[0] = d; one.count = 1u;
    const uint64_t rooms[2] = { weights_room, scales_room };
    return amd_rocm_base__zzprivate_unit_partials_groups(out, &one, rooms, values, columns, 0, 0, overflowed, P, Q);
}
/* ⭐ A WEIGHTED SUM OF SEVERAL MATRICES — nn's `nn__matrix__zzprivate_grouped_sum_row`: a row's sum over the groups in order,
 *   each `fma(dot_i · scale_i, w_i, sum)` from +0, the dot nn's (▶ `unit_partials_dot`), then `half(residual + sum)`. Group
 *   `i` reads its own `x` (`values + i · columns`) where it lies (staging every group's for a block of four rows cost more
 *   than the rows), so a group of 4 bits and one of 8 sum in one launch (the 35B's experts and its shared expert). */
typedef struct amd_rocm_base__units_sum_job {
    uint64_t codes[NN__MATRIX_GROUPS__MAX], scales[NN__MATRIX_GROUPS__MAX], d[NN__MATRIX_GROUPS__MAX];
    uint64_t which[NN__MATRIX_GROUPS__MAX];                           /* each group's weight among the door's */
    uint64_t count, rows, columns;
    uint16_t* out; const uint16_t* values; const uint16_t* weight; const uint16_t* residual; unsigned int* over;
} amd_rocm_base__units_sum_job;
template <uint32_t P>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_unit_partials_sum_rows(amd_rocm_base__units_sum_job j) {
    __shared__ uint16_t table[256];
    extern __shared__ uint32_t xs[];
    const __attribute__((address_space(4))) amd_rocm_base__units_sum_job* jp =
        (const __attribute__((address_space(4))) amd_rocm_base__units_sum_job*)__builtin_amdgcn_kernarg_segment_ptr();
    amd_rocm_base__zzprivate_unit_partials_stage<8u, P>(xs, table, j.values, 0u);   /* the 8-bit levels alone: each x read where it lies */
    const uint64_t per_block = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / P;
    for (uint64_t b = nn__silicon__block(); b * per_block < j.rows; b += nn__silicon__blocks()) {
        float sum = 0.0f;
        uint64_t r = 0u;
        bool first = false;
        for (uint64_t i = 0u; i < jp->count; ++i) {
            const uint64_t d = jp->d[i];
            const uint16_t* x = j.values + i * j.columns;
            const float dot = d == 4u ? amd_rocm_base__zzprivate_unit_partials_dot<4u, P, 1u, true>(xs, table, jp->codes[i], j.rows, b, j.columns, &r, &first, x)
                            : d == 8u ? amd_rocm_base__zzprivate_unit_partials_dot<8u, P, 1u, true>(xs, table, jp->codes[i], j.rows, b, j.columns, &r, &first, x)
                                      : amd_rocm_base__zzprivate_unit_partials_dot<16u, P, 1u, true>(xs, table, jp->codes[i], j.rows, b, j.columns, &r, &first, x);
            if (first && r < j.rows) {
                const uint8_t* lut = (const uint8_t*)(uintptr_t)jp->scales[i];
                const float scale = d == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2ull] | ((uint32_t)lut[r * 2ull + 1ull] << 8)));
                sum = nn_base__float__multiply_add(nn_base__float__multiply(dot, scale), nn__silicon__half_to_float(j.weight[jp->which[i]]), sum);
            }
        }
        if (first && r < j.rows)
            j.out[r] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(j.residual[r]), sum), j.over);
    }
}
/* The weighted sum of `gate`'s groups at P = 64, a row `rows` long each, or false, nothing launched. */
static inline bool amd_rocm_base__zzprivate_unit_partials_sum(uint16_t* out, const nn__matrix_groups* gate, const uint16_t* values,
                                                              const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                              uint64_t columns, unsigned int* overflowed, uint32_t P) {
    if (P != 64u || gate->count < 2u || gate->count > NN__MATRIX_GROUPS__MAX || rows == 0u || columns == 0u
     || ((uint64_t)(uintptr_t)values) % 4u != 0u || (columns * 2u) % 4u != 0u) return false;
    amd_rocm_base__units_sum_job j = {};
    for (uint64_t i = 0u; i < gate->count; ++i) {
        const uint64_t d = gate->d[i];
        if ((d != 4u && d != 8u && d != 16u) || columns % (32u / d) != 0u || gate->codes[i] % 4u != 0u || (columns * d / 8u) % 4u != 0u)
            return false;
        j.codes[i] = gate->codes[i]; j.scales[i] = gate->luts[i]; j.d[i] = d; j.which[i] = gate->out_at[i];
    }
    const size_t room = 0u;                                           /* each group's x read where it lies */
    j.count = gate->count; j.rows = rows; j.columns = columns; j.out = out; j.values = values; j.weight = weight; j.residual = residual;
    j.over = overflowed;
    const void* kernel = (const void*)amd_rocm_base__zzprivate_unit_partials_sum_rows<64u>;
    const uint64_t per_block = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / 64u;
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, room);
    const uint64_t want = (rows + per_block - 1u) / per_block;
    const uint32_t blocks = want < most ? (uint32_t)want : most;
    void* args[] = { &j };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
    return true;
}
/* The GEMV doors' order: nn's (unit partials at `NN__REDUCE__PARTIALS`, two a lane) unless `SILVANN_NN290_GEMV` names another
 *   arm — `units16|32|64` another P (its `q` 4 partials a lane with 16-byte loads, its `d` 2 with 8-byte), anything else
 *   one of the measured arms or the family's kernels before (0). */
static inline uint32_t amd_rocm_base__zzprivate_units_arm(uint32_t* Q) {
    const char* arm = getenv("SILVANN_NN290_GEMV");
    *Q = 2u;                       /* two partials a lane, 8-byte loads: the 4B's decode 0.96 of main's where one a lane gave 0.87, Ministral's 0.77 against 0.71 */
    if (arm == 0 || arm[0] == 0) return (uint32_t)NN__REDUCE__PARTIALS;
    *Q = 1u;
    if (arm[0] != 'u' || arm[1] != 'n' || arm[2] != 'i' || arm[3] != 't' || arm[4] != 's') return 0u;
    *Q = arm[7] == 'q' ? 4u : arm[7] == 'd' ? 2u : 1u;
    return arm[5] == '3' ? 32u : arm[5] == '6' ? 64u : 16u;
}

/* The leaf kernel's fit: 4, 8 or 16 bits, whole runs of 32 columns, at most 64 leaves a row (its `x` 16 KB of shared
 *   memory), `x` and the codes on 16 bytes, the rows within their rooms. `SILVANN_NN290_GEMV`: `pairs` the pairs, `own` the
 *   family's kernels before (main's order), `fmapad` the chain with `x` padded a run a leaf, for the record's comparison;
 *   anything else the plain chain. */
static inline bool amd_rocm_base__zzprivate_leaves(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                   uint64_t scales_room, const uint16_t* values, uint64_t d, uint64_t rows, uint64_t columns,
                                                   unsigned int* overflowed) {
    const char* arm = getenv("SILVANN_NN290_GEMV");
    if (arm != 0 && arm[0] == 'o' && arm[1] == 'w' && arm[2] == 'n' && arm[3] == 0) return false;
    if (arm == 0 || arm[0] == 0)                                                                    /* nn's order: P partials */
        return amd_rocm_base__zzprivate_unit_partials(out, weights, weights_room, scales, scales_room, values, d, rows, columns, overflowed,
                                                      (uint32_t)NN__REDUCE__PARTIALS, 1u);
    if (arm != 0 && arm[0] == 'u' && arm[1] == 'n' && arm[2] == 'i' && arm[3] == 't' && arm[4] == 's')  /* units16, units32, units16q, units32q */
        return amd_rocm_base__zzprivate_unit_partials(out, weights, weights_room, scales, scales_room, values, d, rows, columns, overflowed,
                                                      arm[5] == '3' ? 32u : arm[5] == '6' ? 64u : 16u,
                                                      arm[7] == 'q' ? 4u : arm[7] == 'd' ? 2u : 1u);
    if (arm != 0 && arm[0] == 'l' && arm[1] == 'e' && arm[2] == 'a' && arm[3] == 'f' && arm[4] == 'L')  /* leafL32, leafL64, leafL256: re-laid */
        return amd_rocm_base__zzprivate_leaf_blocks(out, weights, scales, scales_room, values, d, rows, columns, overflowed,
                                                    arm[5] == '3' ? 32u : arm[5] == '6' ? 64u : 256u);
    if (arm != 0 && arm[0] == 'b' && arm[1] == 'l' && arm[2] == 'o' && arm[3] == 'c')               /* blocked64: the codes re-laid */
        return amd_rocm_base__zzprivate_blocked(out, weights, scales, scales_room, values, d, rows, columns, overflowed, arm[9] == 'u');
    if (arm != 0 && arm[0] == 'r' && arm[1] == 'u' && arm[2] == 'n' && arm[3] == 's')               /* runs64, runs32 */
        return amd_rocm_base__zzprivate_runs(out, weights, weights_room, scales, scales_room, values, d, rows, columns, overflowed,
                                             arm[4] == '3' ? 32u : 64u);
    if (arm != 0 && arm[0] == 'p' && arm[1] == 'a' && arm[2] == 'r' && arm[3] == 't') {             /* partials64, partials128, partials256 */
        const uint32_t P = arm[8] == '6' ? 64u : arm[8] == '1' ? 128u : 256u;
        return amd_rocm_base__zzprivate_partials(out, weights, weights_room, scales, scales_room, values, d, rows, columns, overflowed, P);
    }
    if ((d != 4u && d != 8u && d != 16u) || columns == 0u || columns % 32u != 0u
        || (columns + AMD_ROCM_BASE__ZZPRIVATE_LEAF - 1u) / AMD_ROCM_BASE__ZZPRIVATE_LEAF > AMD_ROCM_BASE__ZZPRIVATE_WAVE || columns > 8192u
        || ((uint64_t)(uintptr_t)weights) % 16u != 0u || ((uint64_t)(uintptr_t)values) % 16u != 0u
        || rows > weights_room / (columns * d / 8u) || (d != 16u && rows > scales_room / 2u) || rows == 0u)
        return false;
    const bool pairs = arm != 0 && arm[0] == 'p' && arm[1] == 'a' && arm[2] == 'i' && arm[3] == 'r' && arm[4] == 's' && arm[5] == 0;
    const bool pad = arm != 0 && arm[0] == 'f' && arm[1] == 'm' && arm[2] == 'a' && arm[3] == 'p' && arm[4] == 'a' && arm[5] == 'd' && arm[6] == 0;
    uint32_t P = 1u;
    while (P < (columns + AMD_ROCM_BASE__ZZPRIVATE_LEAF - 1u) / AMD_ROCM_BASE__ZZPRIVATE_LEAF) P *= 2u;
#define AMD_ROCM_BASE__ZZPRIVATE_LEAVES_PICK(D) \
    (pairs ? (const void*)amd_rocm_base__zzprivate_leaves_rows<D, true, false> \
           : pad ? (const void*)amd_rocm_base__zzprivate_leaves_rows<D, false, true> : (const void*)amd_rocm_base__zzprivate_leaves_rows<D, false, false>)
    const void* kernel = d == 4u ? AMD_ROCM_BASE__ZZPRIVATE_LEAVES_PICK(4u) : d == 8u ? AMD_ROCM_BASE__ZZPRIVATE_LEAVES_PICK(8u)
                                                                                     : AMD_ROCM_BASE__ZZPRIVATE_LEAVES_PICK(16u);
#undef AMD_ROCM_BASE__ZZPRIVATE_LEAVES_PICK
    const uint64_t per_block = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / P;
    const uint64_t want = (rows + per_block - 1u) / per_block;
    const size_t room = (size_t)columns * 2u + (pad ? (columns / AMD_ROCM_BASE__ZZPRIVATE_LEAF + 1u) * 16u : 0u);   /* `x`: 16 KB at the most */
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, room);
    const uint32_t blocks = want < most ? (uint32_t)want : most;
    void* args[] = { &out, &weights, &scales, &values, &rows, &columns, &P, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
    return true;
}

/* ══ ⭐⭐ THE GEMV DOORS ON 64-ROW BLOCKS (NN-290's measurement, `SILVANN_NN290_BLOCKED=1`) ══════════════════════════════════
 * ⚖ 2026-12-18 *"go with 64-row blocks and L=64, do the measurement branch"*: the codes of a matrix the GEMV doors read —
 *   the one-matrix door, the grouped one and the weighted sum of one group — re-laid the first time on the card, in blocks
 *   of 64 rows, unit by unit (a unit 4 bytes of a row: 8 columns at 4 bits, 4 at 8, 2 at 16), [unit 0 of rows 0 … 63][unit
 *   1 of rows 0 … 63] …, a last block's missing rows zeros; the scales as they are (▶ sys.cuh's table). The row-major codes
 *   stay where they were, for every other door.
 * The order is nn's ① (▶ `nn__turboquant__zzpackage_row_dot`): a row's columns in leaves of `AMD_ROCM_BASE__ZZPRIVATE_LEAF` from
 *   column 0, each a fused chain from +0 in column order, the leaves added in order, × scale, one half. A lane is a row and
 *   a leaf: a wave takes one leaf of a 64-row block, reading the leaf's units of those rows side by side, `x` through the
 *   scalar unit. A launch's row blocks — every group's — are dealt to G blocks each, G = 1 where they fill the card;
 *   a block's four waves take its leaves k, k + 4, …, their sums in shared memory. With G = 1 the first wave folds them, a
 *   lane a row walking its row's sums in order; with G > 1 each block parks its sums and counts itself in, and the block
 *   that counts last folds the row block (sixteen sums read at a time, added in order). No block waits on another.
 * The weighted sum (one group): the row's dot × scale, `fma(·, w, +0)`, then the residual plus it, one half — nn's. */
#define AMD_ROCM_BASE__ZZPRIVATE_BLOCKED_ROWS 64u
static inline bool amd_rocm_base__zzprivate_blocked_on(void) {
    static int on = -1;
    if (on < 0) { const char* e = getenv("SILVANN_NN290_BLOCKED"); on = (e != 0 && e[0] == '1') ? 1 : 0; }
    return on == 1;
}
/* The row-major codes re-laid: a thread a 4-byte word of the copy, its four bytes from their row (bytes, as the codes may
 *   sit anywhere). */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_blocked_lay(uint8_t* blocked, const uint8_t* codes, uint64_t rows,
                                                                                            uint64_t row_bytes) {
    const uint64_t units = row_bytes / 4u, words = (rows + 63u) / 64u * units * 64u;
    for (uint64_t w = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); w < words;
         w += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t r = w % 64u, u = (w / 64u) % units, b = w / 64u / units, row = b * 64u + r;
        for (uint32_t e = 0u; e < 4u; ++e) blocked[w * 4u + e] = row < rows ? codes[row * row_bytes + 4u * u + e] : 0u;
    }
}
/* The blocked copy of the matrix at `codes`, laid now if it has none; 0 where it will not be. */
static inline const uint8_t* amd_rocm_base__zzprivate_blocked_of(const uint8_t* codes, uint64_t d, uint64_t rows, uint64_t columns) {
    const uint64_t row_bytes = columns * d / 8u, bytes = rows * row_bytes, at = (uint64_t)(uintptr_t)codes;
    int device = 0;
    (void)hipGetDevice(&device);
    amd_rocm_base__zzpackage_blocked_take();
    for (uint32_t i = 0u; i < amd_rocm_base__zzpackage_blocked_count; ++i) {
        const amd_rocm_base__blocked_copy c = amd_rocm_base__zzpackage_blocked[i];
        if (c.codes == at && c.rows == rows && c.columns == columns && c.d == d && c.device == device) {
            amd_rocm_base__zzpackage_blocked_give();
            return (const uint8_t*)c.blocked;
        }
    }
    const uint64_t blocked_bytes = (rows + 63u) / 64u * 64u * row_bytes;
    void* blocked = 0;
    if (amd_rocm_base__zzpackage_blocked_count >= AMD_ROCM_BASE__ZZPACKAGE_BLOCKED_MOST || hipMalloc(&blocked, blocked_bytes) != hipSuccess) {
        amd_rocm_base__zzpackage_blocked_give();
        return 0;
    }
    amd_rocm_base__blocked_copy c;
    c.codes = at; c.bytes = bytes; c.rows = rows; c.columns = columns; c.d = d; c.device = device; c.blocked = blocked;
    c.blocked_bytes = blocked_bytes;
    amd_rocm_base__zzpackage_blocked[amd_rocm_base__zzpackage_blocked_count++] = c;
    amd_rocm_base__zzpackage_blocked_bytes += blocked_bytes;
    amd_rocm_base__zzpackage_blocked_give();
    uint8_t* to = (uint8_t*)blocked;
    const uint8_t* from = codes;
    uint64_t rows_arg = rows, row_bytes_arg = row_bytes;
    void* args[] = { &to, &from, &rows_arg, &row_bytes_arg };
    amd_rocm_base__zzprivate_launch_room((const void*)amd_rocm_base__zzprivate_blocked_lay, 960u, args, 0u);
    return (const uint8_t*)blocked;
}
typedef struct amd_rocm_base__blocked_job {
    uint64_t blocked[NN__MATRIX_GROUPS__MAX], scales[NN__MATRIX_GROUPS__MAX], rows[NN__MATRIX_GROUPS__MAX], out_at[NN__MATRIX_GROUPS__MAX];
    uint64_t first[NN__MATRIX_GROUPS__MAX + 1u];         /* each group's first item: an item a (row block, share of its leaves) */
    uint64_t row_block_at[NN__MATRIX_GROUPS__MAX];       /* each group's first row block among the launch's */
    uint64_t count, columns, G;
    uint16_t* out; const uint16_t* values; const uint16_t* weight; const uint16_t* residual;   /* weight 0: no sum */
    float* parked; uint32_t* counted; unsigned int* over;
} amd_rocm_base__blocked_job;
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_blocked_groups_rows(amd_rocm_base__blocked_job j) {
    __shared__ uint16_t table[256];
    extern __shared__ float leaves_of[];                              /* a block's leaves' sums, 64 a leaf */
    __shared__ uint32_t last;
    if (D == 8u)
        for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            table[e] = nn_base__turboquant__levels(8u)[e];
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t PER = 32u / D, UNITS = (uint32_t)AMD_ROCM_BASE__ZZPRIVATE_LEAF / PER;          /* columns a unit, units a leaf */
    const uint32_t AHEAD = UNITS < 32u ? UNITS : 32u;
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint64_t columns = j.columns, units = columns / PER, G = j.G;
    const uint32_t leaves = (uint32_t)((columns + AMD_ROCM_BASE__ZZPRIVATE_LEAF - 1u) / AMD_ROCM_BASE__ZZPRIVATE_LEAF), per_block = (uint32_t)((leaves + G - 1u) / G);
    const __attribute__((address_space(4))) uint32_t* xs = (const __attribute__((address_space(4))) uint32_t*)(uintptr_t)j.values;
    for (uint64_t item = nn__silicon__block(); item < j.first[j.count]; item += nn__silicon__blocks()) {
        uint64_t i = 0u;
        while (item >= j.first[i + 1u]) ++i;
        const uint64_t local = item - j.first[i], b = local / G, rows = j.rows[i];
        const uint32_t g = (uint32_t)(local % G), from = g * per_block < leaves ? g * per_block : leaves;
        const uint32_t to = from + per_block < leaves ? from + per_block : leaves;
        const __attribute__((address_space(1))) uint32_t* block =
            (const __attribute__((address_space(1))) uint32_t*)amd_rocm_base__zzprivate_global(j.blocked[i]) + b * units * 64u;
        __syncthreads();
        for (uint32_t k = from + wave; k < to; k += AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
            const uint64_t first = (uint64_t)k * UNITS, end = first + UNITS < units ? first + UNITS : units;
            float leaf = 0.0f;
            for (uint64_t u0 = first; u0 < end; u0 += AHEAD) {
                uint32_t words[UNITS < 32u ? UNITS : 32u];
#pragma unroll
                for (uint32_t q = 0u; q < AHEAD; ++q) words[q] = u0 + q < end ? block[(u0 + q) * 64u + lane] : 0u;
#pragma unroll
                for (uint32_t q = 0u; q < AHEAD; ++q) {
                    if (u0 + q >= end) break;
                    const uint32_t word = words[q];
                    const uint64_t c = (u0 + q) * PER;
                    if (D == 4u) {
                        uint32_t w[4];
                        amd_rocm_base__zzprivate_adjacent8(low, high, word, w);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[0], xs[c / 2u], false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[1], xs[c / 2u + 1u], false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[2], xs[c / 2u + 2u], false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w[3], xs[c / 2u + 3u], false);
                    } else if (D == 8u) {
                        const uint32_t w0 = (uint32_t)table[word & 0xFFu] | ((uint32_t)table[(word >> 8) & 0xFFu] << 16);
                        const uint32_t w1 = (uint32_t)table[(word >> 16) & 0xFFu] | ((uint32_t)table[word >> 24] << 16);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w0, xs[c / 2u], false);
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, w1, xs[c / 2u + 1u], false);
                    } else {
                        leaf = amd_rocm_base__zzprivate_leaf_step(leaf, word, xs[c / 2u], false);
                    }
                }
            }
            leaves_of[(k - from) * 64u + lane] = leaf;
        }
        __syncthreads();
        const uint64_t r = b * 64u + lane;
        bool fold = G == 1u;
        const float* sums = leaves_of;
        uint64_t stride = 64u;
        if (G != 1u) {
            float* parked = j.parked + (j.row_block_at[i] + b) * (uint64_t)leaves * 64u;
            for (uint32_t e = t; e < (to - from) * 64u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
                parked[(uint64_t)from * 64u + e] = leaves_of[e];
            __threadfence();
            __syncthreads();
            if (t == 0u)
                last = __hip_atomic_fetch_add(&j.counted[j.row_block_at[i] + b], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == G - 1u ? 1u : 0u;
            __syncthreads();
            fold = last != 0u;
            if (fold) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");   /* the other blocks' sums, past this unit's cache */
            sums = parked;
        }
        if (fold && wave == 0u) {
            if (r < rows) {
                float sum = 0.0f;
                for (uint32_t k0 = 0u; k0 < leaves; k0 += 16u) {
                    float got[16];
#pragma unroll
                    for (uint32_t q = 0u; q < 16u; ++q) got[q] = k0 + q < leaves ? sums[(k0 + q) * stride + lane] : 0.0f;
#pragma unroll
                    for (uint32_t q = 0u; q < 16u; ++q)
                        if (k0 + q < leaves) sum = k0 + q == 0u ? got[q] : sum + got[q];
                }
                const uint8_t* lut = (const uint8_t*)(uintptr_t)j.scales[i];
                const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2ull] | ((uint32_t)lut[r * 2ull + 1ull] << 8)));
                const float value = sum * scale;
                if (j.weight == 0) {
                    j.out[j.out_at[i] + r] = nn_base__half__from_float(value, j.over);
                } else {
                    const float part = __builtin_fmaf(value, nn__silicon__half_to_float(j.weight[j.out_at[i]]), 0.0f);
                    j.out[r] = nn_base__half__from_float(nn__silicon__half_to_float(j.residual[r]) + part, j.over);
                }
            }
            if (G != 1u && lane == 0u) j.counted[j.row_block_at[i] + b] = 0u;
        }
    }
}
/* The launch's room for parked sums and the row blocks' counts, kept from call to call and grown as a launch needs. */
static float* amd_rocm_base__zzprivate_blocked_parked = 0;
static uint32_t* amd_rocm_base__zzprivate_blocked_counted = 0;
static uint64_t amd_rocm_base__zzprivate_blocked_parked_room = 0u;
static uint64_t amd_rocm_base__zzprivate_blocked_counted_room = 0u;
/* The groups' GEMVs on their blocked copies — every group one width, the door's `columns` — or false, nothing launched. A
 *   weight names the weighted sum (one group). */
static inline bool amd_rocm_base__zzprivate_blocked_groups(uint16_t* out, const nn__matrix_groups* gate, const uint64_t* rooms,
                                                           const uint16_t* values, uint64_t columns, const uint16_t* weight,
                                                           const uint16_t* residual, unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_blocked_on() || gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || (weight != 0 && gate->count != 1u))
        return false;
    const uint64_t d = gate->d[0];
    if ((d != 4u && d != 8u && d != 16u) || columns == 0u || columns % (32u / d * 4u) != 0u
        || (columns + AMD_ROCM_BASE__ZZPRIVATE_LEAF - 1u) / AMD_ROCM_BASE__ZZPRIVATE_LEAF > 128u || ((uint64_t)(uintptr_t)values) % 4u != 0u)
        return false;
    for (uint64_t i = 0u; i < gate->count; ++i)
        if (gate->d[i] != d || gate->rows[i] == 0u || rooms[2u * i] < gate->rows[i] * (columns * d / 8u)
            || (d != 16u && rooms[2u * i + 1u] < gate->rows[i] * 2u)) return false;
    amd_rocm_base__blocked_job j = {};
    uint64_t row_blocks = 0u;
    for (uint64_t i = 0u; i < gate->count; ++i) {
        const uint8_t* blocked = amd_rocm_base__zzprivate_blocked_of((const uint8_t*)(uintptr_t)gate->codes[i], d, gate->rows[i], columns);
        if (blocked == 0) return false;
        j.blocked[i] = (uint64_t)(uintptr_t)blocked; j.scales[i] = gate->luts[i]; j.rows[i] = gate->rows[i]; j.out_at[i] = gate->out_at[i];
        j.row_block_at[i] = row_blocks;
        row_blocks += (gate->rows[i] + 63u) / 64u;
    }
    const uint64_t leaves = (columns + AMD_ROCM_BASE__ZZPRIVATE_LEAF - 1u) / AMD_ROCM_BASE__ZZPRIVATE_LEAF;
    const uint64_t units = amd_rocm_base__zzpackage_compute_units();
    uint64_t G = row_blocks >= 4u * units ? 1u : (4u * units + row_blocks - 1u) / row_blocks;
    const uint64_t most_G = (leaves + 3u) / 4u;
    if (G > most_G) G = most_G;
    if (G < 1u) G = 1u;
    if (G > 1u) {
        if (amd_rocm_base__zzprivate_blocked_parked_room < row_blocks * leaves * 64u) {
            if (amd_rocm_base__zzprivate_blocked_parked) (void)hipFree(amd_rocm_base__zzprivate_blocked_parked);
            amd_rocm_base__zzprivate_blocked_parked_room = row_blocks * leaves * 64u;
            if (hipMalloc((void**)&amd_rocm_base__zzprivate_blocked_parked, amd_rocm_base__zzprivate_blocked_parked_room * sizeof(float)) != hipSuccess) {
                amd_rocm_base__zzprivate_blocked_parked = 0; amd_rocm_base__zzprivate_blocked_parked_room = 0u; return false;
            }
        }
        if (amd_rocm_base__zzprivate_blocked_counted_room < row_blocks) {
            if (amd_rocm_base__zzprivate_blocked_counted) (void)hipFree(amd_rocm_base__zzprivate_blocked_counted);
            amd_rocm_base__zzprivate_blocked_counted_room = row_blocks;
            if (hipMalloc((void**)&amd_rocm_base__zzprivate_blocked_counted, row_blocks * sizeof(uint32_t)) != hipSuccess) {
                amd_rocm_base__zzprivate_blocked_counted = 0; amd_rocm_base__zzprivate_blocked_counted_room = 0u; return false;
            }
            (void)hipMemset(amd_rocm_base__zzprivate_blocked_counted, 0, row_blocks * sizeof(uint32_t));
        }
    }
    j.first[0] = 0u;
    for (uint64_t i = 0u; i < gate->count; ++i) j.first[i + 1u] = j.first[i] + (gate->rows[i] + 63u) / 64u * G;
    j.count = gate->count; j.columns = columns; j.G = G;
    j.out = out; j.values = values; j.weight = weight; j.residual = residual;
    j.parked = amd_rocm_base__zzprivate_blocked_parked; j.counted = amd_rocm_base__zzprivate_blocked_counted; j.over = overflowed;
    const void* kernel = d == 4u ? (const void*)amd_rocm_base__zzprivate_blocked_groups_rows<4u>
                       : d == 8u ? (const void*)amd_rocm_base__zzprivate_blocked_groups_rows<8u> : (const void*)amd_rocm_base__zzprivate_blocked_groups_rows<16u>;
    const size_t room = (size_t)((leaves + G - 1u) / G) * 64u * sizeof(float);   /* 32 KB at the most */
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, room);
    const uint32_t blocks = j.first[j.count] < most ? (uint32_t)j.first[j.count] : most;
    void* args[] = { &j };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
    return true;
}

/* ⭐ THE EXACT GEMV at 4 and 8 bits, and at 16; anything else is the generic door. */
static void nn_amd_rocm_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                       const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                       uint64_t d, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    if (amd_rocm_base__zzprivate_blocked_on()) {
        nn__matrix_groups one = {};
        one.codes[0] = (uint64_t)(uintptr_t)weights; one.luts[0] = (uint64_t)(uintptr_t)scales; one.rows[0] = rows; one.d[0] = d; one.count = 1u;
        const uint64_t rooms[2] = { weights_room, scales_room };
        if (amd_rocm_base__zzprivate_blocked_groups(out, &one, rooms, values, columns, 0, 0, overflowed)) return;
    }
    if (amd_rocm_base__zzprivate_leaves(out, weights, weights_room, scales, scales_room, values, d, rows, columns, overflowed)) return;
    if (amd_rocm_base__zzprivate_halves_fit(weights, weights_room, values, d, rows, columns)) {
        const uint32_t blocks = amd_rocm_base__zzprivate_blocks((const void*)amd_rocm_base__zzprivate_halves, rows, 0u);
        void* args[] = { &out, &weights, &values, &rows, &columns, &overflowed };
        amd_rocm_base__zzprivate_launch_room((const void*)amd_rocm_base__zzprivate_halves, blocks, args, 0u);
        return;
    }
    if (!amd_rocm_base__zzprivate_fits(weights, weights_room, scales_room, d, rows, columns)) {
        if (!amd_rocm_base__zzprivate_wide_gemv(out, weights, weights_room, scales, scales_room, values, d, rows, columns, overflowed))
            nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, d, rows, columns, overflowed);
        return;
    }
    /* a row of at most 32 blocks at 8 bits: several rows a wave, the units kernel's answer (▶ `narrow_rows8`) */
    if (amd_rocm_base__zzprivate_narrow(out, weights, scales, values, d, rows, columns, overflowed)) return;
    /* a row of one or two blocks a lane, and rows enough: the units kernel, the matrix one group of it — at 8 bits where
     * a lane's blocks are all whole (▶ `units_take8`) */
    const uint64_t held_units = (columns / 32u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    if (held_units <= 2u && (d != 8u || amd_rocm_base__zzprivate_units_take8(columns))) {
        nn__matrix_groups g = {};
        g.codes[0] = (uint64_t)(uintptr_t)weights; g.luts[0] = (uint64_t)(uintptr_t)scales; g.rows[0] = rows; g.d[0] = d; g.out_at[0] = 0u;
        g.count = 1u;
        const bool one = columns <= 32u * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        const void* per_row = d == 4u ? (one ? (const void*)amd_rocm_base__zzprivate_exact_4_h1 : (const void*)amd_rocm_base__zzprivate_exact_4_h2)
                                      : (one ? (const void*)amd_rocm_base__zzprivate_exact_8_h1 : (const void*)amd_rocm_base__zzprivate_exact_8_h2);
        if (amd_rocm_base__zzprivate_units(out, g, values, columns, overflowed, per_row)) return;
    }
    if (d == 4u) {
        const uint64_t held = (columns / 32u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        const void* kernel = held == 1u ? (const void*)amd_rocm_base__zzprivate_exact_4_h1
                           : held == 2u ? (const void*)amd_rocm_base__zzprivate_exact_4_h2
                           : held == 3u ? (const void*)amd_rocm_base__zzprivate_exact_4_h3
                           :              (const void*)amd_rocm_base__zzprivate_exact_4_h4;
        amd_rocm_base__zzprivate_launch4(kernel, "amd_rocm_base__zzprivate_exact_4", out, weights, scales, values, rows, columns, overflowed);
    }
    else {
        const uint64_t held = (columns / 32u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        const void* kernel = held == 1u ? (const void*)amd_rocm_base__zzprivate_exact_8_h1
                           : held == 2u ? (const void*)amd_rocm_base__zzprivate_exact_8_h2
                           : held == 3u ? (const void*)amd_rocm_base__zzprivate_exact_8_h3
                           :              (const void*)amd_rocm_base__zzprivate_exact_8_h4;
        amd_rocm_base__zzprivate_launch4(kernel, "amd_rocm_base__zzprivate_exact_8", out, weights, scales, values, rows, columns, overflowed);
    }
}

/* ══ ⭐⭐ A LIST OF PRODUCTS IN ONE LAUNCH (§2b, `nn__vector__products_tq_tqfp16_fp16`) ═════════════════════════════════
 * Every entry's row blocks dealt to the launch's blocks, as the grouped door deals its groups': each row the exact GEMV's
 *   unit partials above in nn's order (P = `NN__REDUCE__PARTIALS`, ▶ `unit_partials_dot`) over the entry's own `x`, times
 *   the row's scale unfused, then the entry's final steps by nn's `nn_base__products__step` before its one store — so the
 *   door answers nn's bytes. A block stages an entry's `x` permuted when its next row block is another entry's over another
 *   `x` (a site's projections of one input share it): an entry's row blocks are one run, so a block stages each entry once
 *   at the most, every thread waiting before the stage (the last `x` read) and after it. An entry whose row is 2P · XW
 *   columns (XW 4, 8, 16 or 32: 512 – 4,096 at P = 64) is taken as the one-matrix door takes it, by a kernel of its own a
 *   launch (`products_held_rows`, a class a launch): `x` held in each lane's registers, read once from the staging for all
 *   the block's row blocks of the entry, one partial a lane and every step's codes loaded before the first is taken (▶
 *   `unit_partials_dot_held`) — the same partials and tree, so the same bits. Apart, because the held path's registers in
 *   the one kernel held it to a wave a SIMD: `MEASURED` (rocprof, the 4B's shapes) 132 VGPRs, the in-projections' list
 *   166 µs against 64.8 µs at 56. Each kernel is made for its entries' one width, or chooses each entry's where they differ. An entry the kernel does not take —
 *   another width, `x` or the codes off 4 bytes, a row too wide to stage — goes to nn's body with the others that do not, in
 *   a second launch. */
typedef struct amd_rocm_base__products_job {
    nn__products list;
    uint64_t first[NN__PRODUCTS__MAX + 1u];                           /* each entry's first row block in the launch */
    unsigned int* over;
} amd_rocm_base__products_job;
/* Row `r` of entry `i`'s dot through the row's scale, the entry's steps by nn's `nn_base__products__step` (each step's kind
 *   and operand read through the job's scalar loads), and its half. */
template <uint32_t D>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_products_finish(const __attribute__((address_space(4))) amd_rocm_base__products_job* jp,
                                                                                uint64_t i, uint64_t r, float dot) {
    amd_rocm_base__global_byte* scales = amd_rocm_base__zzprivate_global(jp->list.luts[i]);
    const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
    float t = nn_base__float__multiply(dot, scale);
    bool hit = false;
    for (uint32_t k = 0u; k < NN__PRODUCTS__STEPS; ++k) {
        const uint64_t kind = jp->list.step[i * NN__PRODUCTS__STEPS + k];
        if (kind == NN__PRODUCTS__STEP_END) break;
        t = nn_base__products__step(kind, jp->list.operand[i * NN__PRODUCTS__STEPS + k], r, t, &hit);
    }
    ((amd_rocm_base__global_half*)(uintptr_t)jp->list.out[i])[r] = nn_base__half__from_float(t, jp->over);
    if (hit) *jp->over = NN__KERNELS__OVERFLOWED;
}
/* One row block of entry `i`: its rows' dots, then each row finished. */
template <uint32_t D, uint32_t Q>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_products_item(const uint32_t* xs, const uint16_t* table,
                                                                              const __attribute__((address_space(4))) amd_rocm_base__products_job* jp,
                                                                              uint64_t i, uint64_t row_block) {
    uint64_t r = 0u;
    bool first = false;
    const uint64_t rows = jp->list.rows[i];
    const float dot = amd_rocm_base__zzprivate_unit_partials_dot<D, (uint32_t)NN__REDUCE__PARTIALS, Q>(xs, table, jp->list.codes[i], rows, row_block,
                                                                                                      jp->list.columns[i], &r, &first);
    if (first && r < rows) amd_rocm_base__zzprivate_products_finish<D>(jp, i, r, dot);
}
/* Every row block of held entry `i` this block takes from `item` on: the lane's `XW` words of the staged `x` read into its
 *   registers once, then each row block's dots and rows. Answers the block's first item past the entry. */
template <uint32_t D, uint32_t XW>
static __device__ __forceinline__ uint64_t amd_rocm_base__zzprivate_products_held(const uint32_t* xs, const uint16_t* table,
                                                                                  const __attribute__((address_space(4))) amd_rocm_base__products_job* jp,
                                                                                  uint64_t i, uint64_t item) {
    const uint32_t P = (uint32_t)NN__REDUCE__PARTIALS;
    uint32_t xr[XW];
    const uint32_t l = (uint32_t)nn__silicon__lane() % P;
#pragma unroll
    for (uint32_t k = 0u; k < XW; ++k) xr[k] = xs[k * P + l];
    const uint64_t first = jp->first[i], past = jp->first[i + 1u], rows = jp->list.rows[i], codes = jp->list.codes[i];
    for (; item < past; item += nn__silicon__blocks()) {
        uint64_t r = 0u;
        bool lead = false;
        const float dot = amd_rocm_base__zzprivate_unit_partials_dot_held<D, P, XW>(xr, table, codes, rows, item - first, &r, &lead);
        if (lead && r < rows) amd_rocm_base__zzprivate_products_finish<D>(jp, i, r, dot);
    }
    return item;
}
/* The held launch: every entry's row 2P · `XW` columns, `W` their one width or 0. */
template <uint32_t W, uint32_t XW>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_products_held_rows(amd_rocm_base__products_job j) {
    __shared__ uint16_t table[256];
    extern __shared__ uint32_t xs[];
    const uint32_t P = (uint32_t)NN__REDUCE__PARTIALS;
    const __attribute__((address_space(4))) amd_rocm_base__products_job* jp =
        (const __attribute__((address_space(4))) amd_rocm_base__products_job*)__builtin_amdgcn_kernarg_segment_ptr();
    (void)j;
    uint64_t staged_x = 0u, staged_d = 0u;
    uint64_t item = nn__silicon__block();
    while (item < jp->first[jp->list.count]) {
        uint64_t i = 0u;
        while (item >= jp->first[i + 1u]) ++i;
        const uint64_t d = W != 0u ? W : jp->list.d[i], at = jp->list.x[i], columns = 2u * P * XW;
        if (at != staged_x || d != staged_d) {
            __syncthreads();
            const uint16_t* x = (const uint16_t*)(uintptr_t)at;
            if (d == 4u) amd_rocm_base__zzprivate_unit_partials_stage<4u, P>(xs, table, x, columns);
            else if (d == 8u) amd_rocm_base__zzprivate_unit_partials_stage<8u, P>(xs, table, x, columns);
            else amd_rocm_base__zzprivate_unit_partials_stage<16u, P>(xs, table, x, columns);
            staged_x = at; staged_d = d;
        }
        if (d == 4u) item = amd_rocm_base__zzprivate_products_held<4u, XW>(xs, table, jp, i, item);
        else if (d == 8u) item = amd_rocm_base__zzprivate_products_held<8u, XW>(xs, table, jp, i, item);
        else item = amd_rocm_base__zzprivate_products_held<16u, XW>(xs, table, jp, i, item);
    }
}
/* The launch: the job read where it was passed, as the grouped door's (an index found at run time into a job taken by value
 *   copies it to the lanes' private memory). `W` the list's one width, or 0 where its entries' widths differ (each item's
 *   chosen in the kernel); `Q` partials a lane, 2 where every entry's rows lie on 8 bytes. */
template <uint32_t W, uint32_t Q>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_products_rows(amd_rocm_base__products_job j) {
    __shared__ uint16_t table[256];
    extern __shared__ uint32_t xs[];                                  /* the staged entry's `x`, permuted as the units kernel's */
    const uint32_t P = (uint32_t)NN__REDUCE__PARTIALS;
    const __attribute__((address_space(4))) amd_rocm_base__products_job* jp =
        (const __attribute__((address_space(4))) amd_rocm_base__products_job*)__builtin_amdgcn_kernarg_segment_ptr();
    (void)j;
    uint64_t staged_x = 0u, staged_columns = 0u, staged_d = 0u;      /* the `x` staged, none yet */
    for (uint64_t item = nn__silicon__block(); item < jp->first[jp->list.count]; item += nn__silicon__blocks()) {
        uint64_t i = 0u;
        while (item >= jp->first[i + 1u]) ++i;
        const uint64_t d = W != 0u ? W : jp->list.d[i], columns = jp->list.columns[i], at = jp->list.x[i];
        if (at != staged_x || columns != staged_columns || d != staged_d) {   /* entries over one `x` share its staging */
            __syncthreads();
            const uint16_t* x = (const uint16_t*)(uintptr_t)at;
            if (d == 4u) amd_rocm_base__zzprivate_unit_partials_stage<4u, P>(xs, table, x, columns);
            else if (d == 8u) amd_rocm_base__zzprivate_unit_partials_stage<8u, P>(xs, table, x, columns);
            else amd_rocm_base__zzprivate_unit_partials_stage<16u, P>(xs, table, x, columns);
            staged_x = at; staged_columns = columns; staged_d = d;
        }
        const uint64_t b = item - jp->first[i];
        if (d == 4u) amd_rocm_base__zzprivate_products_item<4u, Q>(xs, table, jp, i, b);
        else if (d == 8u) amd_rocm_base__zzprivate_products_item<8u, Q>(xs, table, jp, i, b);
        else amd_rocm_base__zzprivate_products_item<16u, Q>(xs, table, jp, i, b);
    }
}
/* Entry `i` of `from` as the next entry of `to`, its steps with it. */
static inline void amd_rocm_base__zzprivate_products_take(nn__products* to, const nn__products* from, uint64_t i) {
    const uint64_t k = to->count++;
    to->codes[k] = from->codes[i]; to->luts[k] = from->luts[i]; to->rows[k] = from->rows[i]; to->columns[k] = from->columns[i];
    to->d[k] = from->d[i]; to->x[k] = from->x[i]; to->out[k] = from->out[i];
    for (uint64_t s = 0u; s < NN__PRODUCTS__STEPS; ++s) {
        to->step[k * NN__PRODUCTS__STEPS + s] = from->step[i * NN__PRODUCTS__STEPS + s];
        to->operand[k * NN__PRODUCTS__STEPS + s] = from->operand[i * NN__PRODUCTS__STEPS + s];
    }
}
/* The `x` words a lane holds for a row of `columns` at P partials — 4, 8, 16 or 32 where the row is 2P times that — or 0. */
static inline uint64_t amd_rocm_base__zzprivate_products_held_words(uint64_t columns) {
    const uint64_t P = NN__REDUCE__PARTIALS;
    bool on = true;
    if (!on || columns % (2u * P) != 0u) return 0u;
    const uint64_t words = columns / (2u * P);
    return (words == 4u || words == 8u || words == 16u || words == 32u) ? words : 0u;
}
/* One class's launch: its entries (`j.list`), their row blocks counted at `per_block` rows a block. */
static inline void amd_rocm_base__zzprivate_products_launch(amd_rocm_base__products_job* j, uint64_t per_block, uint32_t Q, uint64_t XW, size_t room) {
    j->first[0] = 0u;
    for (uint64_t i = 0u; i < j->list.count; ++i) j->first[i + 1u] = j->first[i] + (j->list.rows[i] + per_block - 1u) / per_block;
    uint64_t width = j->list.d[0];
    for (uint64_t i = 1u; i < j->list.count; ++i) if (j->list.d[i] != width) width = 0u;
#define AMD_ROCM_BASE__ZZPRIVATE_PRODUCTS_HELD(WW) \
    (XW == 4u ? (const void*)amd_rocm_base__zzprivate_products_held_rows<WW, 4u> : XW == 8u ? (const void*)amd_rocm_base__zzprivate_products_held_rows<WW, 8u> \
   : XW == 16u ? (const void*)amd_rocm_base__zzprivate_products_held_rows<WW, 16u> : (const void*)amd_rocm_base__zzprivate_products_held_rows<WW, 32u>)
#define AMD_ROCM_BASE__ZZPRIVATE_PRODUCTS_PICK(WW) \
    (XW != 0u ? AMD_ROCM_BASE__ZZPRIVATE_PRODUCTS_HELD(WW) \
              : Q == 2u ? (const void*)amd_rocm_base__zzprivate_products_rows<WW, 2u> : (const void*)amd_rocm_base__zzprivate_products_rows<WW, 1u>)
    const void* kernel = width == 4u ? AMD_ROCM_BASE__ZZPRIVATE_PRODUCTS_PICK(4u) : width == 8u ? AMD_ROCM_BASE__ZZPRIVATE_PRODUCTS_PICK(8u)
                       : width == 16u ? AMD_ROCM_BASE__ZZPRIVATE_PRODUCTS_PICK(16u) : AMD_ROCM_BASE__ZZPRIVATE_PRODUCTS_PICK(0u);
#undef AMD_ROCM_BASE__ZZPRIVATE_PRODUCTS_PICK
#undef AMD_ROCM_BASE__ZZPRIVATE_PRODUCTS_HELD
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, room);
    const uint32_t blocks = j->first[j->list.count] < most ? (uint32_t)j->first[j->list.count] : most;
    void* args[] = { j };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}
static void nn_amd_rocm_base__vector__products_tq_tqfp16_fp16(nn__products list, unsigned int* overflowed) {
    const uint32_t P = (uint32_t)NN__REDUCE__PARTIALS;
    static const uint64_t words[5] = { 0u, 4u, 8u, 16u, 32u };       /* the classes: staged, then held at each XW */
    amd_rocm_base__products_job j[5] = {};
    nn__products rest = {};
    uint32_t Q = 2u;
    size_t room[5] = { 0u, 0u, 0u, 0u, 0u };
    for (uint64_t i = 0u; i < list.count && i < NN__PRODUCTS__MAX; ++i) {
        const uint64_t d = list.d[i], columns = list.columns[i];
        const bool width = (d == 4u || d == 8u || d == 16u) && columns != 0u && columns % (32u / d) == 0u;
        const uint64_t need = width ? amd_rocm_base__zzprivate_units_room(d, columns, P) : 0u;
        const bool fits = width && list.rows[i] != 0u && list.codes[i] % 4u == 0u && list.x[i] % 4u == 0u && need <= AMD_ROCM_BASE__ZZPRIVATE_UNITS_ROOM;
        if (!fits) { amd_rocm_base__zzprivate_products_take(&rest, &list, i); continue; }
        const uint64_t held = amd_rocm_base__zzprivate_products_held_words(columns);
        const uint32_t c = held == 4u ? 1u : held == 8u ? 2u : held == 16u ? 3u : held == 32u ? 4u : 0u;
        amd_rocm_base__zzprivate_products_take(&j[c].list, &list, i);
        if (c == 0u && (list.codes[i] % 8u != 0u || (columns * d / 8u) % 8u != 0u)) Q = 1u;   /* wide loads: a row's codes on 8 bytes */
        if (need > room[c]) room[c] = (size_t)need;
    }
    for (uint32_t c = 0u; c < 5u; ++c) {
        if (j[c].list.count == 0u) continue;
        j[c].over = overflowed;
        const uint64_t per_block = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / (c == 0u ? P / Q : P);   /* held: one partial a lane */
        amd_rocm_base__zzprivate_products_launch(&j[c], per_block, Q, words[c], room[c]);
    }
    if (rest.count != 0u) nn_base__vector__products_tq_tqfp16_fp16(rest, overflowed);
}

/* ══ ⭐⭐ THE TYPED LIST (`nn__vector__products`, §2 – §5): its exact and fast float entries in one launch ════════════════════
 * The list's plan is made at its first call from the table's RAM mirror and kept on the card in the table's slot: a record an
 *   entry the kernel takes — `b`'s first row, its scales, its shape and width, `a`'s first column, where row `r`'s answer goes,
 *   its steps' place, its first row block — a class's records together and a sentinel after them (the staged entries, then
 *   the held ones at XW 4, 8, 16 and 32, a launch a class, as the list door's above), then the places of the entries it does
 *   not take. Each row the exact GEMV's unit partials in nn's order (held in registers for a row of 2P · XW columns), the
 *   row's scale unfused, the entry's steps by nn's `nn_base__products__apply`, one store by the out's format
 *   (halves, floats, or halves into the entry's scratch for a quantised out) — nn's bytes. Taken: the exact and the fast float
 *   contracts (a GEMV's fast float answer is the exact one), `b` tq4, tq8 or halves on 4 bytes with whole units a row and no
 *   column view, `a` halves on 4 bytes whose `x` stages; everything else, the int8 entries among them, nn's body over their
 *   places, then nn's quantising pass where an out is quantised. */
typedef struct amd_rocm_base__typed_record {
    uint64_t codes, luts, rows, columns, d, x;
    uint64_t out, out_format, out_width, steps_at, steps, first;
} amd_rocm_base__typed_record;
#define AMD_ROCM_BASE__ZZPRIVATE_TYPED_MARK 0xA3D50001ull           /* the plan in a table's slot is this kernel's */
typedef const __attribute__((address_space(4))) amd_rocm_base__typed_record amd_rocm_base__typed_constant;
typedef const __attribute__((address_space(4))) nn__products_step amd_rocm_base__typed_step;
/* A row's answer's first steps' operands and its scale, read before its sum so their loads overlap the sum's rather than follow
 *   it (MEASURED: the bias's load after the sum a row's latency more, ▶ the record). */
#define AMD_ROCM_BASE__ZZPRIVATE_TYPED_AHEAD 4u
typedef struct amd_rocm_base__typed_ahead {
    uint16_t operand[AMD_ROCM_BASE__ZZPRIVATE_TYPED_AHEAD];
    uint16_t scale;
} amd_rocm_base__typed_ahead;
template <uint32_t D>
static __device__ __forceinline__ amd_rocm_base__typed_ahead amd_rocm_base__zzprivate_typed_read_ahead(amd_rocm_base__typed_constant* rec,
                                                                                                       amd_rocm_base__typed_step* steps, uint64_t r) {
    amd_rocm_base__typed_ahead a = {};
    if (r >= rec->rows) return a;
    if (D != 16u) {
        amd_rocm_base__global_byte* scales = amd_rocm_base__zzprivate_global(rec->luts);
        a.scale = (uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8));
    }
#pragma unroll
    for (uint32_t k = 0u; k < AMD_ROCM_BASE__ZZPRIVATE_TYPED_AHEAD; ++k) {
        if (k >= rec->steps) break;
        const uint64_t at = nn_base__products__operand_at(steps[rec->steps_at + k].kind, steps[rec->steps_at + k].parameter, 0u, r, rec->out_width);
        if (at != 0u) a.operand[k] = *(const amd_rocm_base__global_half*)(uintptr_t)at;
    }
    return a;
}
/* One step on a row's answer `t`, its operand read: what the out holds before the store read where the step takes it. */
static __device__ __forceinline__ float amd_rocm_base__zzprivate_typed_step(uint64_t kind, uint64_t parameter, uint16_t operand, uint64_t at, bool floats,
                                                                            float t, bool* hit) {
    float old = 0.0f;
    if (kind == NN__PRODUCTS__STEP_ACCUMULATE || kind == NN__PRODUCTS__STEP_DECAY)
        old = floats ? *(const amd_rocm_base__global_float*)(uintptr_t)at : nn__silicon__half_to_float(*(const amd_rocm_base__global_half*)(uintptr_t)at);
    return nn_base__products__apply_read(kind, parameter, operand, old, t, hit);
}
/* Row `r` of record `rec`'s dot through its scale, its steps, and its one store. */
template <uint32_t D>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_typed_finish(amd_rocm_base__typed_constant* rec, amd_rocm_base__typed_step* steps,
                                                                             uint64_t r, float dot, const amd_rocm_base__typed_ahead* ahead,
                                                                             unsigned int* over) {
    const float scale = D == 16u ? 1.0f : nn__silicon__half_to_float(ahead->scale);
    float t = D == 16u ? dot : nn_base__float__multiply(dot, scale);
    const uint64_t format = rec->out_format;
    const bool floats = format == NN__DATATYPE_FP32;
    const uint64_t at = rec->out + r * (floats ? 4ull : 2ull);
    bool hit = false;
    const uint64_t n = rec->steps;
    /* the steps read ahead a constant place each, so their operands stay in registers (a place found at run time spilled
     *   them to scratch: MEASURED rocprof, 16 bytes a lane), then the rest */
#pragma unroll
    for (uint32_t k = 0u; k < AMD_ROCM_BASE__ZZPRIVATE_TYPED_AHEAD; ++k)
        if (k < n) t = amd_rocm_base__zzprivate_typed_step(steps[rec->steps_at + k].kind, steps[rec->steps_at + k].parameter, ahead->operand[k], at, floats,
                                                         t, &hit);
    for (uint64_t k = AMD_ROCM_BASE__ZZPRIVATE_TYPED_AHEAD; k < n; ++k) {
        const uint64_t kind = steps[rec->steps_at + k].kind, parameter = steps[rec->steps_at + k].parameter;
        const uint64_t operand_at = nn_base__products__operand_at(kind, parameter, 0u, r, rec->out_width);
        const uint16_t operand = operand_at != 0u ? *(const amd_rocm_base__global_half*)(uintptr_t)operand_at : (uint16_t)0u;
        t = amd_rocm_base__zzprivate_typed_step(kind, parameter, operand, at, floats, t, &hit);
    }
    if (floats) *(amd_rocm_base__global_float*)(uintptr_t)at = t;
    else *(amd_rocm_base__global_half*)(uintptr_t)at = nn_base__half__from_float(t, over);
    if (hit) *over = NN__KERNELS__OVERFLOWED;
}
template <uint32_t D, uint32_t Q>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_typed_item(const uint32_t* xs, const uint16_t* table, amd_rocm_base__typed_constant* rec,
                                                                           amd_rocm_base__typed_step* steps, uint64_t row_block, unsigned int* over) {
    uint64_t r = 0u;
    bool first = false;
    const uint64_t rows = rec->rows;
    const uint32_t LANES = (uint32_t)NN__REDUCE__PARTIALS / Q;
    const uint32_t t = (uint32_t)nn__silicon__lane();
    const uint64_t mine = row_block * (AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / LANES) + t / LANES;
    amd_rocm_base__typed_ahead ahead = {};
    if (t % LANES == 0u) ahead = amd_rocm_base__zzprivate_typed_read_ahead<D>(rec, steps, mine);
    const float dot = amd_rocm_base__zzprivate_unit_partials_dot<D, (uint32_t)NN__REDUCE__PARTIALS, Q>(xs, table, rec->codes, rows, row_block, rec->columns, &r, &first);
    if (first && r < rows) amd_rocm_base__zzprivate_typed_finish<D>(rec, steps, r, dot, &ahead, over);
}
template <uint32_t D, uint32_t XW>
static __device__ __forceinline__ uint64_t amd_rocm_base__zzprivate_typed_held(const uint32_t* xs, const uint16_t* table, amd_rocm_base__typed_constant* rec,
                                                                               amd_rocm_base__typed_step* steps, uint64_t item, uint64_t past, unsigned int* over) {
    const uint32_t P = (uint32_t)NN__REDUCE__PARTIALS;
    uint32_t xr[XW];
    const uint32_t l = (uint32_t)nn__silicon__lane() % P;
#pragma unroll
    for (uint32_t k = 0u; k < XW; ++k) xr[k] = xs[k * P + l];
    const uint64_t first = rec->first, rows = rec->rows, codes = rec->codes;
    const uint32_t t = (uint32_t)nn__silicon__lane();
    for (; item < past; item += nn__silicon__blocks()) {
        uint64_t r = 0u;
        bool lead = false;
        const uint64_t mine = (item - first) * (AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / P) + t / P;
        amd_rocm_base__typed_ahead ahead = {};
        if (t % P == 0u) ahead = amd_rocm_base__zzprivate_typed_read_ahead<D>(rec, steps, mine);
        const float dot = amd_rocm_base__zzprivate_unit_partials_dot_held<D, P, XW>(xr, table, codes, rows, item - first, &r, &lead);
        if (lead && r < rows) amd_rocm_base__zzprivate_typed_finish<D>(rec, steps, r, dot, &ahead, over);
    }
    return item;
}
/* A class's launch: `count` records and a sentinel after them (its `first` the launch's row blocks); `XW` 0 the staged
 *   class (`Q` partials a lane), else the held class at `XW`. */
template <uint32_t W, uint32_t Q, uint32_t XW>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_typed_rows(const amd_rocm_base__typed_record* plan, uint64_t count,
                                                                                          const nn__products_step* steps_at, unsigned int* over) {
    __shared__ uint16_t table[256];
    extern __shared__ uint32_t xs[];
    const uint32_t P = (uint32_t)NN__REDUCE__PARTIALS;
    amd_rocm_base__typed_constant* recs = (amd_rocm_base__typed_constant*)plan;
    amd_rocm_base__typed_step* steps = (amd_rocm_base__typed_step*)steps_at;
    const uint64_t items = recs[count].first;
    uint64_t staged_x = 0u, staged_columns = 0u, staged_d = 0u;
    uint64_t item = nn__silicon__block();
    while (item < items) {
        uint64_t i = 0u;
        while (item >= recs[i + 1u].first) ++i;
        amd_rocm_base__typed_constant* rec = recs + i;
        const uint64_t d = W != 0u ? W : rec->d, columns = rec->columns, at = rec->x;
        if (at != staged_x || columns != staged_columns || d != staged_d) {
            __syncthreads();
            const uint16_t* x = (const uint16_t*)(uintptr_t)at;
            if (d == 4u) amd_rocm_base__zzprivate_unit_partials_stage<4u, P>(xs, table, x, columns);
            else if (d == 8u) amd_rocm_base__zzprivate_unit_partials_stage<8u, P>(xs, table, x, columns);
            else amd_rocm_base__zzprivate_unit_partials_stage<16u, P>(xs, table, x, columns);
            staged_x = at; staged_columns = columns; staged_d = d;
        }
        const uint64_t past = recs[i + 1u].first;
        if (XW != 0u) {
            if (d == 4u) item = amd_rocm_base__zzprivate_typed_held<4u, (XW != 0u ? XW : 4u)>(xs, table, rec, steps, item, past, over);
            else if (d == 8u) item = amd_rocm_base__zzprivate_typed_held<8u, (XW != 0u ? XW : 4u)>(xs, table, rec, steps, item, past, over);
            else item = amd_rocm_base__zzprivate_typed_held<16u, (XW != 0u ? XW : 4u)>(xs, table, rec, steps, item, past, over);
            continue;
        }
        const uint64_t b = item - rec->first;
        if (d == 4u) amd_rocm_base__zzprivate_typed_item<4u, Q>(xs, table, rec, steps, b, over);
        else if (d == 8u) amd_rocm_base__zzprivate_typed_item<8u, Q>(xs, table, rec, steps, b, over);
        else amd_rocm_base__zzprivate_typed_item<16u, Q>(xs, table, rec, steps, b, over);
        item += nn__silicon__blocks();
    }
}
/* ⭐⭐ ATTENTION AS LISTS: THE TILE (v4 part 2; ⚖ 2026-12-24) — the entries attention's lists make over a KV cache's head
 *   (`live`), which the typed kernel above leaves, each a GEMM of `a`'s rows (a key-value head's group of query heads; a
 *   chunk's positions × the group under the causal mode), taken in nn's order (NN-290) so every byte is nn's body's:
 *   · THE SCORES — a block a run of the cache's positions, a wave a position at a time against eight of `a`'s rows held in
 *     its lanes' registers: lane p makes partial p of each row's dot — its units p, p + 64, … of the key row, two halves a
 *     unit, or a TurboQuant row's four (tq8) or eight (tq4) codes, each element's fused multiply-add in order — read once for
 *     the eight rows; then nn's tree over the wave's lanes (lane i adds lane i + h's, h = 32 … 1), a TurboQuant row's scale
 *     after it, the entry's steps, and its one store — the scores as floats into a softmax's scratch, whose pass is nn's.
 *     Under the causal mode a position past every row's last is no dot, its rows' −∞ stored; one past some rows' theirs.
 *   · THE MIX (the transposed mode) — a block sixteen of the head's columns, two a wave, against eight of `a`'s rows (the
 *     weights P): the cache's values staged transposed into shared memory a stretch of 64 units at a time — two positions a
 *     unit where they are halves; one where they are TurboQuant, each code expanded to its level and the row's scale
 *     multiplied into the input (`x'[k] = P[k] · s[k]`, a float) as P is staged — and lane p carries partial p's chain of
 *     each (row, column) over the stretches in order, then nn's tree; a row's positions past its causal last left out.
 *   Every lane of a wave walks the same positions, so the shuffles of the tree meet; a block waits only for its stagings. */
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_ROWS 8u                 /* a's rows a pass */
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORE_WAVES 4u
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX_WAVES 4u
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX_COLUMNS 16u         /* a mix block's columns: four a wave */
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX_EACH 4u
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_BLOCKS 16u              /* the most blocks an entry's scores take; they stride its positions,
                                                                 so every wave is resident at once and its start is paid once */
/* The positions an entry reads: its matrix's rows, or a cache's head's up to the length it holds. */
static __device__ __forceinline__ uint64_t amd_rocm_base__zzprivate_tile_positions(const nn__products_entry* e, uint64_t rows) {
    if (e->live == 0u) return rows;
    const uint64_t held = *(const amd_rocm_base__global_word*)(uintptr_t)e->live;
    return held < rows ? held : rows;
}
/* The chunk's first position under the causal mode (its rows' lasts `p0 + ⌊r / group⌋`), or none. */
static __device__ __forceinline__ uint64_t amd_rocm_base__zzprivate_tile_first(const nn__products_entry* e) {
    if (e->causal_group == 0u) return 0u;
    const uint64_t length = *(const amd_rocm_base__global_word*)(uintptr_t)e->causal_at, chunk = e->a.rows / e->causal_group;
    return length >= chunk ? length - chunk : 0u;
}
static __device__ __forceinline__ uint64_t amd_rocm_base__zzprivate_tile_last(const nn__products_entry* e, uint64_t p0, uint64_t row) {
    return e->causal_group == 0u ? ~0ull : p0 + row / e->causal_group;
}
/* The positions row `row` sums in the mix: the cache's, or up to its causal last. */
static __device__ __forceinline__ uint64_t amd_rocm_base__zzprivate_tile_count(const nn__products_entry* e, uint64_t p0, uint64_t positions, uint64_t row) {
    const uint64_t last = amd_rocm_base__zzprivate_tile_last(e, p0, row);
    return last != ~0ull && last + 1u < positions ? last + 1u : positions;
}
/* Out row `row`'s element `j`'s place: a softmax's scratch (a float), or the out's own. */
static __device__ __forceinline__ uint64_t amd_rocm_base__zzprivate_tile_at(const nn__products_entry* e, uint64_t row, uint64_t j) {
    if (e->state != 0u) return e->scratch + (row * e->out.columns + j) * 4u;
    const uint64_t bytes = e->out.format == NN__DATATYPE_FP32 ? 4u : 2u;
    return e->out.at + (e->out.row_start + row) * e->out.stride + (e->out.column_start + j) * bytes;
}
/* An answer through the entry's steps (`i` the row, as nn's plain entry passes it) into its one store: nn's finish. */
static __device__ __forceinline__ void amd_rocm_base__zzprivate_tile_finish(const nn__products_entry* e, const nn__products_step* steps, uint64_t row,
                                                                           uint64_t j, float t, unsigned int* over) {
    const uint64_t at = amd_rocm_base__zzprivate_tile_at(e, row, j);
    const bool floats = e->out.format == NN__DATATYPE_FP32 || e->state != 0u;
    bool hit = false;
    for (uint64_t k = 0u; k < e->steps; ++k) {
        const uint64_t kind = steps[e->steps_at + k].kind, parameter = steps[e->steps_at + k].parameter;
        float old = 0.0f;
        if (kind == NN__PRODUCTS__STEP_ACCUMULATE || kind == NN__PRODUCTS__STEP_DECAY)
            old = e->out.format == NN__DATATYPE_FP32 ? *(const amd_rocm_base__global_float*)(uintptr_t)at
                                                     : nn__silicon__half_to_float(*(const amd_rocm_base__global_half*)(uintptr_t)at);
        t = nn_base__products__apply(kind, parameter, row, j, e->out.columns, old, t, &hit);
    }
    if (floats) *(amd_rocm_base__global_float*)(uintptr_t)at = t;
    else *(amd_rocm_base__global_half*)(uintptr_t)at = nn_base__half__from_float(t, over);
    if (hit) *over = NN__KERNELS__OVERFLOWED;
}
/* Past the causal last: −∞ as the out takes it, no step (nn's masked store). */
static __device__ __forceinline__ void amd_rocm_base__zzprivate_tile_masked(const nn__products_entry* e, uint64_t row, uint64_t j) {
    const uint64_t at = amd_rocm_base__zzprivate_tile_at(e, row, j);
    if (e->out.format == NN__DATATYPE_FP32 || e->state != 0u) *(amd_rocm_base__global_float*)(uintptr_t)at = -NN__KERNELS__INFINITY;
    else *(amd_rocm_base__global_half*)(uintptr_t)at = (uint16_t)0xFC00u;
}
/* nn's tree over a wave's 64 partials, lane p holding partial p: lane 0 the sum. */
static __device__ __forceinline__ float amd_rocm_base__zzprivate_tile_tree(float t, uint32_t lane) {
#pragma unroll
    for (uint32_t h = 32u; h >= 1u; h /= 2u) {
        const float other = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(t), (int)(lane + h)));
        if (lane < h) t = t + other;
        if (h == 1u) break;
    }
    return t;
}
/* An element of a unit's word: a half, or a TurboQuant code's level (tq8 a byte, tq4 a nibble, low first). */
template <uint32_t BITS>
static __device__ __forceinline__ float amd_rocm_base__zzprivate_tile_element(uint32_t word, uint32_t el, const uint16_t* levels) {
    if (BITS == 16u) return nn__silicon__half_to_float((uint16_t)(word >> (16u * el)));
    const uint32_t code = (word >> (BITS * el)) & ((1u << BITS) - 1u);
    return nn__silicon__half_to_float(levels[code]);
}
/* An entry's first steps read once a block (`count` of them, at most four held; more read a position at a time). */
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_HELD 4u
typedef struct amd_rocm_base__tile_steps {
    uint64_t kind[AMD_ROCM_BASE__ZZPRIVATE_TILE_HELD], parameter[AMD_ROCM_BASE__ZZPRIVATE_TILE_HELD];
} amd_rocm_base__tile_steps;
static __device__ __forceinline__ amd_rocm_base__tile_steps amd_rocm_base__zzprivate_tile_hold(const nn__products_entry* e, const nn__products_step* steps) {
    amd_rocm_base__tile_steps h = {};
#pragma unroll
    for (uint32_t k = 0u; k < AMD_ROCM_BASE__ZZPRIVATE_TILE_HELD; ++k)
        if (k < e->steps) { h.kind[k] = steps[e->steps_at + k].kind; h.parameter[k] = steps[e->steps_at + k].parameter; }
    return h;
}
/* nn's finish with the held steps (▶ `amd_rocm_base__zzprivate_tile_finish`), the rest read where there are more. */
static __device__ __forceinline__ void amd_rocm_base__zzprivate_tile_finish_held(const nn__products_entry* e, const amd_rocm_base__tile_steps* h,
                                                                                const nn__products_step* steps, uint64_t row, uint64_t j, float t,
                                                                                unsigned int* over) {
    const uint64_t at = amd_rocm_base__zzprivate_tile_at(e, row, j);
    const bool floats = e->out.format == NN__DATATYPE_FP32 || e->state != 0u;
    bool hit = false;
#pragma unroll
    for (uint32_t k = 0u; k < AMD_ROCM_BASE__ZZPRIVATE_TILE_HELD; ++k) {
        if (k >= e->steps) break;
        float old = 0.0f;
        if (h->kind[k] == NN__PRODUCTS__STEP_ACCUMULATE || h->kind[k] == NN__PRODUCTS__STEP_DECAY)
            old = e->out.format == NN__DATATYPE_FP32 ? *(const amd_rocm_base__global_float*)(uintptr_t)at
                                                     : nn__silicon__half_to_float(*(const amd_rocm_base__global_half*)(uintptr_t)at);
        t = nn_base__products__apply(h->kind[k], h->parameter[k], row, j, e->out.columns, old, t, &hit);
    }
    for (uint64_t k = AMD_ROCM_BASE__ZZPRIVATE_TILE_HELD; k < e->steps; ++k) {
        const uint64_t kind = steps[e->steps_at + k].kind, parameter = steps[e->steps_at + k].parameter;
        float old = 0.0f;
        if (kind == NN__PRODUCTS__STEP_ACCUMULATE || kind == NN__PRODUCTS__STEP_DECAY)
            old = e->out.format == NN__DATATYPE_FP32 ? *(const amd_rocm_base__global_float*)(uintptr_t)at
                                                     : nn__silicon__half_to_float(*(const amd_rocm_base__global_half*)(uintptr_t)at);
        t = nn_base__products__apply(kind, parameter, row, j, e->out.columns, old, t, &hit);
    }
    if (floats) *(amd_rocm_base__global_float*)(uintptr_t)at = t;
    else *(amd_rocm_base__global_half*)(uintptr_t)at = nn_base__half__from_float(t, over);
    if (hit) *over = NN__KERNELS__OVERFLOWED;
}
/* A position's key: lane `lane`'s units' words, 0 past the row's units. */
template <uint32_t UPL>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_tile_key(uint32_t (&word)[UPL], uint64_t row_at, uint32_t lane, uint64_t units) {
#pragma unroll
    for (uint32_t k = 0u; k < UPL; ++k) {
        const uint64_t u = lane + 64u * k;
        word[k] = u < units ? *(const __attribute__((address_space(1))) uint32_t*)(uintptr_t)(row_at + 4u * u) : 0u;
    }
}
/* A position's eight dots' partials: each element's fused multiply-add onto its row's chain, in the unit's order. */
template <uint32_t BITS, uint32_t UPL, uint32_t PER, uint32_t R>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_tile_dots(float (&chain)[R], const float (&x)[R][UPL][PER],
                                                                         const uint32_t (&word)[UPL], const uint16_t* levels) {
#pragma unroll
    for (uint32_t r = 0u; r < R; ++r) chain[r] = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < UPL; ++k)
#pragma unroll
        for (uint32_t el = 0u; el < PER; ++el) {
            const float v = amd_rocm_base__zzprivate_tile_element<BITS>(word[k], el, levels);
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r) chain[r] = nn_base__float__multiply_add(x[r][k][el], v, chain[r]);
        }
}
/* The eight trees, and lane r given row r's sum. A unit past the row's adds +0 to a chain from +0: the partial unchanged. */
template <uint32_t R>
static __device__ __forceinline__ float amd_rocm_base__zzprivate_tile_sums(const float (&chain)[R], uint32_t lane) {
    float mine = 0.0f;
#pragma unroll
    for (uint32_t r = 0u; r < R; ++r) {
        const float sum = amd_rocm_base__zzprivate_tile_tree(chain[r], lane);
        const float lead = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(sum), 0));
        if (lane == r) mine = lead;
    }
    return mine;
}
/* ── the scores: `UPL` units a lane (a row's units over 64), `BITS` the cache's (16 halves, 8, 4); a wave two positions a
 *   step, their keys' loads in flight together ── */
template <uint32_t BITS, uint32_t UPL, uint32_t R>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_tile_scores(const nn__products_entry* entries, const uint64_t* which,
                                                                                    uint64_t per_entry, const nn__products_step* steps,
                                                                                    unsigned int* over) {
    const uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORE_WAVES;
    const uint32_t PER = BITS == 16u ? 2u : 32u / BITS;                       /* a unit's elements: its 4 bytes */
    const uint32_t lane = (uint32_t)nn__silicon__lane() % 64u, wave = (uint32_t)nn__silicon__lane() / 64u;
    const uint32_t block = (uint32_t)nn__silicon__block(), per = (uint32_t)per_entry;
    const nn__products_entry entry = entries[which[block / per]];
    const nn__products_entry* e = &entry;
    const amd_rocm_base__tile_steps held = amd_rocm_base__zzprivate_tile_hold(e, steps);
    const uint64_t part = block % per;
    const uint64_t units = e->b.columns / PER, positions = amd_rocm_base__zzprivate_tile_positions(e, e->b.rows);
    const uint64_t p0 = amd_rocm_base__zzprivate_tile_first(e);
    const uint64_t b_at = e->b.at + e->b.row_start * e->b.stride;
    const uint64_t s_step = e->b.scales_stride != 0u ? e->b.scales_stride : 2u, s_at = e->b.scales + e->b.row_start * s_step;
    const uint16_t* levels = BITS == 16u ? 0 : nn_base__turboquant__levels(BITS);
    const uint64_t stride = per_entry * W;
    for (uint64_t row0 = 0u; row0 < e->a.rows; row0 += R) {
        const uint32_t nrow = e->a.rows - row0 < R ? (uint32_t)(e->a.rows - row0) : R;
        float x[R][UPL][PER];
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            const amd_rocm_base__global_half* xr =
                (const amd_rocm_base__global_half*)(uintptr_t)(e->a.at + (e->a.row_start + row0 + (r < nrow ? r : 0u)) * e->a.stride);
#pragma unroll
            for (uint32_t k = 0u; k < UPL; ++k) {
                const uint64_t u = lane + 64u * k;
                const bool real = r < nrow && u < units;
#pragma unroll
                for (uint32_t q = 0u; q < PER / 2u; ++q) {               /* two halves a word */
                    const uint32_t pair = real ? *(const __attribute__((address_space(1))) uint32_t*)(uintptr_t)(xr + u * PER + 2u * q) : 0u;
                    x[r][k][2u * q] = nn__silicon__half_to_float((uint16_t)pair);
                    x[r][k][2u * q + 1u] = nn__silicon__half_to_float((uint16_t)(pair >> 16));
                }
            }
        }
        const uint64_t last_row = amd_rocm_base__zzprivate_tile_last(e, p0, row0 + nrow - 1u);
        const uint64_t my_last = amd_rocm_base__zzprivate_tile_last(e, p0, row0 + (lane < nrow ? lane : 0u));
        for (uint64_t pos = part * W + wave; pos < positions; pos += 2u * stride) {
            const uint64_t pos2 = pos + stride;
            const bool two = pos2 < positions;
            if (pos > last_row) {                                     /* past the diagonal: no dot, every row −∞ */
                if (lane < nrow) {
                    amd_rocm_base__zzprivate_tile_masked(e, row0 + lane, pos);
                    if (two) amd_rocm_base__zzprivate_tile_masked(e, row0 + lane, pos2);
                }
                continue;
            }
            uint32_t w1[UPL], w2[UPL];
            amd_rocm_base__zzprivate_tile_key<UPL>(w1, b_at + pos * e->b.stride, lane, units);
            amd_rocm_base__zzprivate_tile_key<UPL>(w2, b_at + (two && pos2 <= last_row ? pos2 : pos) * e->b.stride, lane, units);
            uint16_t s1 = 0u, s2 = 0u;
            if (BITS != 16u && lane < nrow) {
                const amd_rocm_base__global_byte* a1 = (const amd_rocm_base__global_byte*)(uintptr_t)(s_at + pos * s_step);
                s1 = (uint16_t)((uint32_t)a1[0] | ((uint32_t)a1[1] << 8));
                if (two) {
                    const amd_rocm_base__global_byte* a2 = (const amd_rocm_base__global_byte*)(uintptr_t)(s_at + pos2 * s_step);
                    s2 = (uint16_t)((uint32_t)a2[0] | ((uint32_t)a2[1] << 8));
                }
            }
            float c1[R], c2[R];
            amd_rocm_base__zzprivate_tile_dots<BITS, UPL, PER, R>(c1, x, w1, levels);
            amd_rocm_base__zzprivate_tile_dots<BITS, UPL, PER, R>(c2, x, w2, levels);
            const float m1 = amd_rocm_base__zzprivate_tile_sums<R>(c1, lane), m2 = amd_rocm_base__zzprivate_tile_sums<R>(c2, lane);
            if (lane < nrow) {
                const uint64_t row = row0 + lane;
                if (pos > my_last) amd_rocm_base__zzprivate_tile_masked(e, row, pos);
                else amd_rocm_base__zzprivate_tile_finish_held(e, &held, steps, row, pos,
                                                               BITS == 16u ? m1 : nn_base__float__multiply(m1, nn__silicon__half_to_float(s1)), over);
                if (two) {
                    if (pos2 > my_last) amd_rocm_base__zzprivate_tile_masked(e, row, pos2);
                    else amd_rocm_base__zzprivate_tile_finish_held(e, &held, steps, row, pos2,
                                                                   BITS == 16u ? m2 : nn_base__float__multiply(m2, nn__silicon__half_to_float(s2)), over);
                }
            }
        }
    }
}
/* ── the mix (transposed): `BITS` the cache's ── */
template <uint32_t BITS, uint32_t R>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_tile_mix(const nn__products_entry* entries, const uint64_t* which,
                                                                                 uint64_t per_entry, const nn__products_step* steps,
                                                                                 unsigned int* over) {
    const uint32_t C = AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX_COLUMNS;
    const uint32_t PER = BITS == 16u ? 2u : 1u, STRETCH = 64u * PER;          /* a unit's positions; a stretch's */
    __shared__ float vt[AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX_COLUMNS][128];      /* the values, a column a row */
    __shared__ float xs[AMD_ROCM_BASE__ZZPRIVATE_TILE_ROWS][128];             /* the inputs: P, or P · s */
    const uint32_t t = (uint32_t)nn__silicon__lane(), n = (uint32_t)nn__silicon__lanes();
    const uint32_t lane = t % 64u, wave = t / 64u;
    const nn__products_entry entry = entries[which[nn__silicon__block() / per_entry]];
    const nn__products_entry* e = &entry;
    const uint64_t j0 = (nn__silicon__block() % per_entry) * C;
    if (j0 >= e->b.columns) return;                                   /* a narrower entry than the launch's widest */
    const uint64_t positions = amd_rocm_base__zzprivate_tile_positions(e, e->b.rows), p0 = amd_rocm_base__zzprivate_tile_first(e);
    const uint64_t b_at = e->b.at + e->b.row_start * e->b.stride;
    const uint64_t s_step = e->b.scales_stride != 0u ? e->b.scales_stride : 2u, s_at = e->b.scales + e->b.row_start * s_step;
    const uint16_t* levels = BITS == 16u ? 0 : nn_base__turboquant__levels(BITS);
    for (uint64_t row0 = 0u; row0 < e->a.rows; row0 += R) {
        const uint32_t nrow = e->a.rows - row0 < R ? (uint32_t)(e->a.rows - row0) : R;
        uint64_t count[R];                                            /* each row's positions; the last row's the most */
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r) count[r] = r < nrow ? amd_rocm_base__zzprivate_tile_count(e, p0, positions, row0 + r) : 0u;
        const uint64_t most = amd_rocm_base__zzprivate_tile_count(e, p0, positions, row0 + nrow - 1u);
        const uint32_t EACH = AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX_EACH;
        float chain[R][AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX_EACH];
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r)
#pragma unroll
            for (uint32_t c = 0u; c < EACH; ++c) chain[r][c] = 0.0f;
        for (uint64_t s0 = 0u; s0 < most; s0 += STRETCH) {
            __syncthreads();                                          /* the last stretch read */
            /* the values: a 4-byte word of a position's columns a lane, expanded transposed */
            const uint32_t per_word = BITS == 16u ? 2u : 32u / BITS, words = C / per_word;
            for (uint32_t i = t; i < STRETCH * words; i += n) {
                const uint32_t k = i / words, w = i % words;
                float v[8];
                if (s0 + k < most) {
                    const uint64_t at = b_at + (s0 + k) * e->b.stride + (j0 * BITS) / 8u + 4u * w;
                    const uint32_t word = *(const __attribute__((address_space(1))) uint32_t*)(uintptr_t)at;
#pragma unroll
                    for (uint32_t el = 0u; el < 8u; ++el) v[el] = el < per_word ? amd_rocm_base__zzprivate_tile_element<BITS>(word, el, levels) : 0.0f;
                } else {
#pragma unroll
                    for (uint32_t el = 0u; el < 8u; ++el) v[el] = 0.0f;
                }
#pragma unroll
                for (uint32_t el = 0u; el < 8u; ++el) if (el < per_word) vt[w * per_word + el][k] = v[el];
            }
            /* the inputs: P, a TurboQuant row's scale multiplied in */
            for (uint32_t i = t; i < R * STRETCH; i += n) {
                const uint32_t r = i / STRETCH, k = i % STRETCH;
                float x = 0.0f;
                uint64_t own = 0u;                                    /* row r's count, picked from the registers */
#pragma unroll
                for (uint32_t q = 0u; q < R; ++q) own = q == r ? count[q] : own;
                if (r < nrow && s0 + k < own) {
                    const amd_rocm_base__global_half* xr = (const amd_rocm_base__global_half*)(uintptr_t)(e->a.at + (e->a.row_start + row0 + r) * e->a.stride);
                    x = nn__silicon__half_to_float(xr[s0 + k]);
                    if (BITS != 16u) {
                        const amd_rocm_base__global_byte* sc = (const amd_rocm_base__global_byte*)(uintptr_t)(s_at + (s0 + k) * s_step);
                        x = nn_base__float__multiply(x, nn__silicon__half_to_float((uint16_t)((uint32_t)sc[0] | ((uint32_t)sc[1] << 8))));
                    }
                }
                xs[r][k] = x;
            }
            __syncthreads();                                          /* the stretch staged */
#pragma unroll
            for (uint32_t el = 0u; el < PER; ++el) {
                const uint32_t k = lane * PER + el;
                float v[AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX_EACH];
#pragma unroll
                for (uint32_t c = 0u; c < EACH; ++c) v[c] = vt[EACH * wave + c][k];
#pragma unroll
                for (uint32_t r = 0u; r < R; ++r)
                    if (s0 + k < count[r]) {
                        const float x = xs[r][k];
#pragma unroll
                        for (uint32_t c = 0u; c < EACH; ++c) chain[r][c] = nn_base__float__multiply_add(x, v[c], chain[r][c]);
                    }
            }
        }
        float mine = 0.0f;
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r)
#pragma unroll
            for (uint32_t c = 0u; c < EACH; ++c) {
                const float sum = amd_rocm_base__zzprivate_tile_tree(chain[r][c], lane);
                const float lead = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(sum), 0));
                if (lane == EACH * r + c) mine = lead;
            }
        if (lane < EACH * nrow) amd_rocm_base__zzprivate_tile_finish(e, steps, row0 + lane / EACH, j0 + EACH * wave + lane % EACH, mine, over);
    }
}
/* ⭐ THE SOFTMAX'S PASS (`softmax_partial`), A WAVE A ROW — nn's pass (`nn_base__vector__products_softmax_body`) in its order,
 *   with no wait for the block: `m` the row's largest score over the wave (a largest is the same whatever the order); lane p
 *   makes the halves `P = half(exp(s − m))` of its units p, p + 64, … (two halves a unit), stores them and chains their sum in
 *   order, then nn's tree over the wave — `l` the sum of the halves as stored, the bits nn's pass gives; `m`, `l` into the
 *   state's row. `which` the entries with a state, `rows` their out rows a row-major count. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_tile_softmax(const nn__products_entry* entries, const uint64_t* which,
                                                                                    uint64_t count, unsigned int* over) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % 64u;
    uint64_t item = (uint64_t)nn__silicon__block() * (nn__silicon__lanes() / 64u) + nn__silicon__lane() / 64u;
    uint64_t k = 0u;
    for (; k < count; ++k) {                                          /* the entry this wave's row is in */
        const uint64_t rows = entries[which[k]].out.rows;
        if (item < rows) break;
        item -= rows;
    }
    if (k >= count) return;
    const nn__products_entry* e = &entries[which[k]];
    const uint64_t width = e->out.columns;
    uint64_t n = width;
    if (e->live != 0u) { const uint64_t held = *(const amd_rocm_base__global_word*)(uintptr_t)e->live; n = held < width ? held : width; }
    const amd_rocm_base__global_float* s = (const amd_rocm_base__global_float*)(uintptr_t)(e->scratch + item * width * 4u);
    amd_rocm_base__global_half* p = (amd_rocm_base__global_half*)(uintptr_t)(e->out.at + (e->out.row_start + item) * e->out.stride + 2u * e->out.column_start);
    float top = -NN__KERNELS__INFINITY;
    for (uint64_t j = lane; j < n; j += 64u) top = s[j] > top ? s[j] : top;
#pragma unroll
    for (uint32_t m = 1u; m < 64u; m <<= 1) {
        const float other = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(__float_as_int(top), (int)m));
        top = other > top ? other : top;
    }
    float chain = 0.0f;
    for (uint64_t j = 2u * lane; j < n; j += 128u) {
        const uint16_t h0 = nn_base__half__from_float(nn__silicon__expf(s[j] - top), over);
        p[j] = h0;
        chain = nn_base__float__multiply_add(nn__silicon__half_to_float(h0), 1.0f, chain);
        if (j + 1u < n) {
            const uint16_t h1 = nn_base__half__from_float(nn__silicon__expf(s[j + 1u] - top), over);
            p[j + 1u] = h1;
            chain = nn_base__float__multiply_add(nn__silicon__half_to_float(h1), 1.0f, chain);
        }
    }
    const float sum = amd_rocm_base__zzprivate_tile_tree(chain, lane);
    if (lane == 0u) {
        amd_rocm_base__global_float* state = (amd_rocm_base__global_float*)(uintptr_t)(e->state + item * NN__ATTENTION__RESIDUAL_FLOATS(e->b.columns) * 4u);
        state[0] = top;
        state[1] = sum;
    }
}
/* The tile's launches a list can hold: the scores at each width (16, 8, 4) and units a lane (1, 2, 4), then the mix at
 *   each width — a kind of entry each, at eight rows a pass, then the same twelve at four (a group of four or fewer, whose
 *   pass would leave half its chains and trees empty at eight). */
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_KINDS 24u
/* Which of the tile's launches takes entry `e`, plus one; 0 none. The scores: a cache's head (`live`) of halves, tq8 or tq4
 *   rows whose units fill a lane's word, at most four units a lane; `a` halves; `out` halves or floats, or a softmax's; no
 *   pairs, no int8. The mix the same with the transposed mode, its columns whole tiles of sixteen. */
static inline uint32_t amd_rocm_base__zzprivate_tile_kind(const nn__products_entry* e) {
    const uint64_t bf = e->b.format, af = e->a.format, of = e->out.format;
    if (e->live == 0u || e->pairs != 0u || e->group != 0u || e->contract == NN__PRODUCTS__CONTRACT_FAST_INT8) return 0u;
    if ((af != NN__DATATYPE_FP16 && af != NN__DATATYPE_TQFP16) || e->a.column_start != 0u || e->b.column_start != 0u) return 0u;
    if (e->state == 0u && of != NN__DATATYPE_FP32 && of != NN__DATATYPE_FP16 && of != NN__DATATYPE_TQFP16) return 0u;
    const uint32_t bits = bf == NN__DATATYPE_TQ4 ? 4u : bf == NN__DATATYPE_TQ8 ? 8u : (bf == NN__DATATYPE_FP16 || bf == NN__DATATYPE_TQFP16) ? 16u : 0u;
    if (bits == 0u || e->a.rows == 0u || e->b.rows == 0u || e->b.stride % 4u != 0u || e->b.at % 4u != 0u) return 0u;
    const uint32_t width = bits == 16u ? 0u : bits == 8u ? 1u : 2u;
    if (e->transposed != 0u) {
        if (e->b.columns % AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX_COLUMNS != 0u || e->a.columns < e->b.rows) return 0u;
        return 10u + width + (e->a.rows <= 4u ? 12u : 0u);
    }
    const uint64_t per = bits == 16u ? 2u : 32u / bits;
    if (e->b.columns % per != 0u || e->a.columns != e->b.columns) return 0u;
    if ((e->a.at + e->a.row_start * e->a.stride) % 4u != 0u || e->a.stride % 4u != 0u) return 0u;   /* `a` read a word at a time */
    const uint64_t units = e->b.columns / per, upl = (units + 63u) / 64u;
    if (upl > 4u) return 0u;
    return 1u + 3u * width + (upl == 1u ? 0u : upl == 2u ? 1u : 2u) + (e->a.rows <= 4u ? 12u : 0u);
}
/* One of the tile's launches: `count` entries from `which` on the card. */
static inline void amd_rocm_base__zzprivate_tile_launch(uint32_t kind, const nn__products_entry* entries, const uint64_t* which, uint64_t count,
                                                       uint64_t most_rows, uint64_t most_columns, const nn__products_step* steps,
                                                       unsigned int* overflowed) {
    const void* kernel = 0;
    uint64_t per_entry = 0u;
    uint32_t threads = 0u;
    const bool four = kind > 12u;                                      /* four rows a pass */
    if (four) kind -= 12u;
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX(B) (four ? (const void*)amd_rocm_base__zzprivate_tile_mix<B, 4u> : (const void*)amd_rocm_base__zzprivate_tile_mix<B, 8u>)
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORE(B, U) \
    (four ? (const void*)amd_rocm_base__zzprivate_tile_scores<B, U, 4u> : (const void*)amd_rocm_base__zzprivate_tile_scores<B, U, 8u>)
    if (kind >= 10u) {
        kernel = kind == 10u ? AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX(16u) : kind == 11u ? AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX(8u) : AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX(4u);
        per_entry = most_columns / AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX_COLUMNS;
        threads = 64u * AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX_WAVES;
    } else {
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORES(B) \
        (kind % 3u == 1u ? AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORE(B, 1u) : kind % 3u == 2u ? AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORE(B, 2u) \
                         : AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORE(B, 4u))
        kernel = kind <= 3u ? AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORES(16u) : kind <= 6u ? AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORES(8u)
                                                                       : AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORES(4u);
#undef AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORES
        /* a wave a position a step, four positions a wave at least: the blocks an entry's longest cache asks, at most 16 */
        const uint64_t want = (most_rows + 4u * AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORE_WAVES - 1u) / (4u * AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORE_WAVES);
        per_entry = want == 0u ? 1u : want < AMD_ROCM_BASE__ZZPRIVATE_TILE_BLOCKS ? want : AMD_ROCM_BASE__ZZPRIVATE_TILE_BLOCKS;
        threads = 64u * AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORE_WAVES;
    }
#undef AMD_ROCM_BASE__ZZPRIVATE_TILE_MIX
#undef AMD_ROCM_BASE__ZZPRIVATE_TILE_SCORE
    if (per_entry == 0u || count == 0u) return;
    void* args[] = { &entries, &which, &per_entry, &steps, &overflowed };
    const hipError_t e = hipLaunchKernel(kernel, dim3((uint32_t)(count * per_entry)), dim3(threads), args, 0, 0);
    if (e != hipSuccess) {
        fprintf(stderr, AMD_ROCM_BASE__NAME ": attention's tile did not launch (%u blocks): %s\n", (unsigned)(count * per_entry), hipGetErrorString(e));
        amd_rocm_base__zzpackage_launch_refused();
    }
}

/* What a call needs of its plan, made again on the host each call from the RAM mirror (a pass over the entries); the plan on
 *   the card made once. `taken` the entries the kernel takes, `tiled` those attention's tile takes (`tiles` a launch's,
 *   its entries' longest cache and widest head), `rest` the others, `quantised` whether a pass follows. */
#define AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES 5u                   /* staged, then held at XW 4, 8, 16, 32 */
typedef struct amd_rocm_base__typed_summary {
    uint64_t taken, rest, tiled, soft, soft_rows;
    uint64_t tiles[AMD_ROCM_BASE__ZZPRIVATE_TILE_KINDS], tile_rows[AMD_ROCM_BASE__ZZPRIVATE_TILE_KINDS], tile_columns[AMD_ROCM_BASE__ZZPRIVATE_TILE_KINDS];
    uint64_t count[AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES], width[AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES], room[AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES];
    uint64_t items[AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES];
    uint32_t Q;
    bool quantised;
} amd_rocm_base__typed_summary;
static inline uint32_t amd_rocm_base__zzprivate_typed_class(uint64_t held) {
    return held == 4u ? 1u : held == 8u ? 2u : held == 16u ? 3u : held == 32u ? 4u : 0u;
}
/* Whether the kernel takes entry `e`, and its width; its `x` words a lane where held. */
static inline bool amd_rocm_base__zzprivate_typed_takes(const nn__products_entry* e, uint64_t* d, uint64_t* need, uint64_t* held) {
    const uint32_t P = (uint32_t)NN__REDUCE__PARTIALS;
    const uint64_t bf = e->b.format, af = e->a.format, columns = e->b.columns;
    if (e->contract == NN__PRODUCTS__CONTRACT_FAST_INT8 || e->pairs != 0u || e->group != 0u) return false;
    if (e->live != 0u || e->state != 0u || e->b.scales_stride != 0u || e->a.rows != 1u || e->causal_group != 0u || e->transposed != 0u)
        return false;   /* a KV cache's head, a softmax's, a GEMM's, a causal or a transposed entry: the tile below, or nn's body */
    *d = bf == NN__DATATYPE_TQ4 ? 4u : bf == NN__DATATYPE_TQ8 ? 8u : (bf == NN__DATATYPE_FP16 || bf == NN__DATATYPE_TQFP16) ? 16u : 0u;
    if (*d == 0u || (af != NN__DATATYPE_FP16 && af != NN__DATATYPE_TQFP16) || e->b.column_start != 0u || e->a.column_start != 0u) return false;
    if (columns == 0u || columns % (32u / *d) != 0u || e->b.rows == 0u || e->b.stride != columns * *d / 8u) return false;
    const uint64_t codes = e->b.at + e->b.row_start * e->b.stride, x = e->a.at + e->a.row_start * e->a.stride;
    if (codes % 4u != 0u || x % 4u != 0u) return false;
    *need = amd_rocm_base__zzprivate_units_room(*d, columns, P);
    if (*need > AMD_ROCM_BASE__ZZPRIVATE_UNITS_ROOM) return false;
    *held = amd_rocm_base__zzprivate_products_held_words(columns);
    return true;
}
static inline amd_rocm_base__typed_summary amd_rocm_base__zzprivate_typed_summary(const nn__products_table* table) {
    const uint32_t P = (uint32_t)NN__REDUCE__PARTIALS;
    const nn__products_entry* entries = (const nn__products_entry*)(uintptr_t)table->entries_ram;
    amd_rocm_base__typed_summary m = {};
    m.Q = 2u;
    for (uint32_t c = 0u; c < AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES; ++c) m.width[c] = ~0ull;
    for (uint64_t i = 0u; i < table->count; ++i) {
        const nn__products_entry* e = &entries[i];
        const uint64_t of = e->out.format;
        if (of == NN__DATATYPE_TQINT8 || of == NN__DATATYPE_TQ4 || of == NN__DATATYPE_TQ8) m.quantised = true;
        if (e->state != 0u) { ++m.soft; m.soft_rows += e->out.rows; }
        uint64_t d = 0u, need = 0u, held = 0u;
        if (!amd_rocm_base__zzprivate_typed_takes(e, &d, &need, &held)) {
            const uint32_t kind = amd_rocm_base__zzprivate_tile_kind(e);
            if (kind == 0u) { ++m.rest; continue; }
            ++m.tiled; ++m.tiles[kind - 1u];
            if (e->b.rows > m.tile_rows[kind - 1u]) m.tile_rows[kind - 1u] = e->b.rows;
            if (e->b.columns > m.tile_columns[kind - 1u]) m.tile_columns[kind - 1u] = e->b.columns;
            continue;
        }
        ++m.taken;
        const uint32_t c = amd_rocm_base__zzprivate_typed_class(held);
        ++m.count[c];
        const uint64_t codes = e->b.at + e->b.row_start * e->b.stride;
        if (c == 0u && (codes % 8u != 0u || e->b.stride % 8u != 0u)) m.Q = 1u;
        if (need > m.room[c]) m.room[c] = need;
        m.width[c] = m.width[c] == ~0ull ? d : (m.width[c] == d ? d : 0u);
    }
    for (uint64_t i = 0u; i < table->count; ++i) {
        uint64_t d = 0u, need = 0u, held = 0u;
        if (!amd_rocm_base__zzprivate_typed_takes(&entries[i], &d, &need, &held)) continue;
        const uint32_t c = amd_rocm_base__zzprivate_typed_class(held);
        const uint64_t per = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / (c == 0u ? P / m.Q : P);
        m.items[c] += (entries[i].b.rows + per - 1u) / per;
    }
    for (uint32_t c = 0u; c < AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES; ++c) if (m.width[c] == ~0ull) m.width[c] = 0u;
    return m;
}
/* The plan on the card: each class's records and its sentinel, then the rest's places. False where the card had no room
 *   (nothing kept). */
static inline bool amd_rocm_base__zzprivate_typed_plan(nn__products_table* table, const amd_rocm_base__typed_summary* m) {
    const uint32_t P = (uint32_t)NN__REDUCE__PARTIALS;
    const nn__products_entry* entries = (const nn__products_entry*)(uintptr_t)table->entries_ram;
    const uint64_t records_bytes = (m->taken + AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES) * sizeof(amd_rocm_base__typed_record);
    const uint64_t bytes = records_bytes + (m->rest + 1u + m->tiled + m->soft) * sizeof(uint64_t);
    uint8_t* ram = (uint8_t*)calloc(1u, (size_t)bytes);
    if (ram == 0) return false;
    amd_rocm_base__typed_record* recs = (amd_rocm_base__typed_record*)ram;
    uint64_t* rest = (uint64_t*)(ram + records_bytes);
    uint64_t* tiled = rest + m->rest + 1u;                             /* each tile launch's entries, a launch after another */
    uint64_t* soft = tiled + m->tiled;                                  /* the entries with a softmax's state */
    uint64_t tile_at[AMD_ROCM_BASE__ZZPRIVATE_TILE_KINDS], s = 0u;
    for (uint32_t c = 0u, t = 0u; c < AMD_ROCM_BASE__ZZPRIVATE_TILE_KINDS; ++c) { tile_at[c] = t; t += (uint32_t)m->tiles[c]; }
    uint64_t at[AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES], first[AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES], k = 0u, n = 0u;
    for (uint32_t c = 0u; c < AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES; ++c) { at[c] = k; k += m->count[c] + 1u; first[c] = 0u; }
    for (uint64_t i = 0u; i < table->count; ++i) {
        const nn__products_entry* e = &entries[i];
        uint64_t d = 0u, need = 0u, held = 0u;
        if (e->state != 0u) soft[s++] = i;
        if (!amd_rocm_base__zzprivate_typed_takes(e, &d, &need, &held)) {
            const uint32_t kind = amd_rocm_base__zzprivate_tile_kind(e);
            if (kind == 0u) rest[n++] = i;
            else tiled[tile_at[kind - 1u]++] = i;
            continue;
        }
        const uint32_t c = amd_rocm_base__zzprivate_typed_class(held);
        amd_rocm_base__typed_record* r = &recs[at[c]++];
        const bool quantised = e->out.format == NN__DATATYPE_TQINT8 || e->out.format == NN__DATATYPE_TQ4 || e->out.format == NN__DATATYPE_TQ8;
        r->codes = e->b.at + e->b.row_start * e->b.stride;
        r->luts = e->b.scales + e->b.row_start * 2u;
        r->rows = e->b.rows; r->columns = e->b.columns; r->d = d;
        r->x = e->a.at + e->a.row_start * e->a.stride;
        r->out_format = quantised ? NN__DATATYPE_FP16 : e->out.format;
        r->out = quantised ? e->scratch : e->out.at + e->out.row_start * e->out.stride + e->out.column_start * (e->out.format == NN__DATATYPE_FP32 ? 4u : 2u);
        r->out_width = e->out.columns;
        r->steps_at = e->steps_at; r->steps = e->steps; r->first = first[c];
        const uint64_t per = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE / (c == 0u ? P / m->Q : P);
        first[c] += (e->b.rows + per - 1u) / per;
    }
    for (uint32_t c = 0u; c < AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES; ++c) recs[at[c]].first = first[c];   /* each class's sentinel */
    void* card = 0;
    if (!sys_amd_rocm_base__memory__allocate(&card, (size_t)bytes) || hipMemcpy(card, ram, (size_t)bytes, hipMemcpyHostToDevice) != hipSuccess) {
        if (card != 0) (void)hipFree(card);
        free(ram);
        return false;
    }
    free(ram);
    table->plan_at = (uint64_t)(uintptr_t)card;
    table->plan_bytes = bytes;
    table->plan_family = AMD_ROCM_BASE__ZZPRIVATE_TYPED_MARK;
    return true;
}
static void nn_amd_rocm_base__vector__products(nn__products_table* table, unsigned int* overflowed) {
    if (table == 0 || table->count == 0u) return;
    const amd_rocm_base__typed_summary m = amd_rocm_base__zzprivate_typed_summary(table);
    const nn__products_entry* entries = (const nn__products_entry*)(uintptr_t)table->entries;
    const nn__products_step* steps = (const nn__products_step*)(uintptr_t)table->steps;
    const nn__operand* matrices = (const nn__operand*)(uintptr_t)table->matrices;
    if (m.taken + m.tiled == 0u || (table->plan_family != AMD_ROCM_BASE__ZZPRIVATE_TYPED_MARK && (table->plan_at != 0u || !amd_rocm_base__zzprivate_typed_plan(table, &m)))) {
        nn_base__vector__products_entries(entries, 0, table->count, steps, matrices, overflowed);
        if (m.quantised) nn_base__vector__products_quantise(entries, 0, table->count, overflowed);
        if (table->softmax != 0u) nn_base__vector__products_softmax(entries, 0, table->count, overflowed);
        return;
    }
    uint64_t record = 0u;
    for (uint32_t c = 0u; c < AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES; ++c) {
        const uint64_t count = m.count[c];
        const amd_rocm_base__typed_record* plan = (const amd_rocm_base__typed_record*)(uintptr_t)table->plan_at + record;
        record += count + 1u;
        if (count == 0u) continue;
        const uint32_t Q = m.Q;
        const uint64_t W = m.width[c];
#define AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASS(WW) \
        (c == 1u ? (const void*)amd_rocm_base__zzprivate_typed_rows<WW, 1u, 4u> : c == 2u ? (const void*)amd_rocm_base__zzprivate_typed_rows<WW, 1u, 8u> \
       : c == 3u ? (const void*)amd_rocm_base__zzprivate_typed_rows<WW, 1u, 16u> : c == 4u ? (const void*)amd_rocm_base__zzprivate_typed_rows<WW, 1u, 32u> \
       : Q == 2u ? (const void*)amd_rocm_base__zzprivate_typed_rows<WW, 2u, 0u> : (const void*)amd_rocm_base__zzprivate_typed_rows<WW, 1u, 0u>)
        const void* kernel = W == 4u ? AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASS(4u) : W == 8u ? AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASS(8u)
                           : W == 16u ? AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASS(16u) : AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASS(0u);
#undef AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASS
        const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, (size_t)m.room[c]);
        const uint32_t blocks = m.items[c] < most ? (uint32_t)m.items[c] : most;
        uint64_t n = count;
        void* args[] = { &plan, &n, &steps, &overflowed };
        if (blocks != 0u) amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, (size_t)m.room[c]);
    }
    const uint64_t* rest = (const uint64_t*)(uintptr_t)(table->plan_at + (m.taken + AMD_ROCM_BASE__ZZPRIVATE_TYPED_CLASSES) * sizeof(amd_rocm_base__typed_record));
    const uint64_t* tiled = rest + m.rest + 1u;
    for (uint32_t c = 0u; c < AMD_ROCM_BASE__ZZPRIVATE_TILE_KINDS; ++c) {
        if (m.tiles[c] == 0u) continue;
        amd_rocm_base__zzprivate_tile_launch(c + 1u, entries, tiled, m.tiles[c], m.tile_rows[c], m.tile_columns[c], steps, overflowed);
        tiled += m.tiles[c];
    }
    if (m.rest != 0u) nn_base__vector__products_entries(entries, rest, m.rest, steps, matrices, overflowed);
    const uint64_t* soft = tiled;
    if (m.quantised) nn_base__vector__products_quantise(entries, 0, table->count, overflowed);
    if (table->softmax != 0u && m.soft_rows != 0u) {                 /* the softmax's pass: a wave a row */
        const uint32_t blocks = (uint32_t)((m.soft_rows + 3u) / 4u);
        uint64_t n = m.soft;
        void* args[] = { &entries, &soft, &n, &overflowed };
        const hipError_t e = hipLaunchKernel((const void*)amd_rocm_base__zzprivate_tile_softmax, dim3(blocks), dim3(256u), args, 0, 0);
        if (e != hipSuccess) {
            fprintf(stderr, AMD_ROCM_BASE__NAME ": the softmax's pass did not launch (%u blocks): %s\n", blocks, hipGetErrorString(e));
            amd_rocm_base__zzpackage_launch_refused();
        }
    }
}

/* ⭐ THE int8 GEMV at 4 bits; anything else is the generic door. */
static void nn_amd_rocm_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                            const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                            uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    if (bits != 4u || !amd_rocm_base__zzprivate_fits(weights, weights_room, scales_room, bits, rows, columns)) {
        nn_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed);
        return;
    }
    amd_rocm_base__zzprivate_launch4((const void*)amd_rocm_base__zzprivate_int8_4, "amd_rocm_base__zzprivate_int8_4",
                                        out, weights, scales, values, rows, columns, overflowed);
}

/* ── THE GROUPED GEMVS — the row kernels' shape over several matrices ──────────────────────────────────
 * nn's definitions: `nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16` is a gemv a group over one `x`; `nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16` is
 * `out[r] = residual[r] + Σ_i w[out_at[i]] · (W_i[r] · x_i)`. Here, as the single gemvs above: a wave a row, the levels
 * found as they are there — at 4 bits in registers by `v_perm_b32`, at 8 bits from nn's table in the L1 —
 * and a wave's sum a shuffle. What is new is only which matrix a row belongs to: a wave looks its row up in
 * the table, and the width is that group's. Covers groups at 4 and 8 bits over whole blocks of 32 columns
 * with an `x` the lanes can hold; anything else is the generic door. */

/* Where a wave's row is among the groups: a wave's rows only rise, so each is found from the last — the matrix it is in
 * (`at`), that matrix's first row and the fields a row needs, read again only when a row is past the matrix. Found from
 * the first matrix for every row, the matrix is a chain of scalar reads ahead of every row's codes. */
typedef struct amd_rocm_base__row_cursor { uint64_t at, first, rows, d, codes, luts, out_at; } amd_rocm_base__row_cursor;
static __device__ inline void amd_rocm_base__zzprivate_cursor_at(amd_rocm_base__row_cursor* c, const nn__matrix_groups* gate,
                                                                    uint64_t i, uint64_t first) {
    c->at = i; c->first = first; c->rows = gate->rows[i]; c->d = gate->d[i]; c->codes = gate->codes[i]; c->luts = gate->luts[i]; c->out_at = gate->out_at[i];
}
static __device__ inline void amd_rocm_base__zzprivate_seek(amd_rocm_base__row_cursor* c, const nn__matrix_groups* gate,
                                                               uint64_t t) {
    while (t - c->first >= c->rows) amd_rocm_base__zzprivate_cursor_at(c, gate, c->at + 1u, c->first + c->rows);
}

/* ⭐ THE GROUPS' ROWS, AS THE EXACT GEMV'S: `x` in shared memory word-major, the rows a wave takes its scalars, two rows
 *   at a time where both are 4-bit (part4x2, the last block shared where it fills half the wave), folded four at a time —
 *   and a lane's blocks a template count, so a row needs only the registers its width uses. A row's matrix is found from
 *   the wave's own row number, so the lookup and the matrix's codes, scales and width are scalar reads; each row keeps
 *   where its answer goes and its scale until the fold. An 8-bit group's codes are looked up in nn's table and paired in
 *   the same order, a row at a time. */
template <uint32_t HELD>
static __device__ inline void amd_rocm_base__zzprivate_groups_rows(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                       uint64_t columns, unsigned int* overflowed) {
    const uint32_t FOLD = AMD_ROCM_BASE__ZZPRIVATE_FOLD;
    extern __shared__ uint4 room[];
    uint4* xs = room;
    uint16_t* table8 = (uint16_t*)(room + 4u * HELD * AMD_ROCM_BASE__ZZPRIVATE_WAVE);   /* nn's 8-bit levels, read here
                                                                                              rather than gathered a code at a time */
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        table8[e] = nn_base__turboquant__levels(8u)[e];
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint64_t blocks = columns / 32u;
    amd_rocm_base__zzprivate_stage_x<HELD>(xs, values, columns);
    __syncthreads();
    /* a row alone: the lane's own last block; two rows: the same, or its half's where the last blocks fill half the wave */
    const bool own = lane + (HELD - 1u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE < blocks;
    const uint32_t own_last = own ? lane + (HELD - 1u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE : 0u;
    const uint32_t used = (uint32_t)(blocks - (uint64_t)(HELD - 1u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const bool split = used <= AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u;
    const uint32_t pos = split ? lane % (AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u) : lane;
    const bool real = pos < used;
    const uint32_t last = pos + (HELD - 1u) * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    uint64_t total = 0ull;
    for (uint64_t i = 0ull; i < gate.count; ++i) total += gate.rows[i];
    const uint64_t step = (uint64_t)nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    amd_rocm_base__row_cursor cur;
    amd_rocm_base__zzprivate_cursor_at(&cur, &gate, 0u, 0u);
    if (HELD > 1u)
    for (uint64_t t0 = (uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; t0 < total; t0 += FOLD * step) {
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        uint64_t o0 = 0ull, o1 = 0ull, o2 = 0ull, o3 = 0ull;                  /* each row's place in `out`, */
        amd_rocm_base__global_byte *s0 = 0, *s1 = 0, *s2 = 0, *s3 = 0;    /* and its scale: none past the last row */
#pragma unroll 1
        for (uint32_t a = 0u; a < FOLD; a += 2u) {
            float two[2] = { 0.0f, 0.0f };
            uint64_t o[2] = { 0ull, 0ull };
            amd_rocm_base__global_byte* s[2] = { 0, 0 };
            amd_rocm_base__global_byte* row[2] = { 0, 0 };
            uint32_t d[2] = { 0u, 0u };
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint64_t t = t0 + (a + j) * step;
                if (t < total) {
                    amd_rocm_base__zzprivate_seek(&cur, &gate, t);
                    const uint64_t r = t - cur.first;
                    d[j] = (uint32_t)cur.d;
                    row[j] = amd_rocm_base__zzprivate_global(cur.codes) + r * (columns * d[j] / 8u);
                    o[j] = cur.out_at + r;
                    s[j] = amd_rocm_base__zzprivate_global(cur.luts) + r * 2ull;
                }
            }
            if (d[0] == 4u && d[1] == 4u)
                amd_rocm_base__zzprivate_part4x2<HELD>(row[0], row[1], split, last, real, xs, lane, low, high, two);
            else {
#pragma unroll 1
                for (uint32_t j = 0u; j < 2u; ++j) {                     /* one body for both, the row chosen as a scalar */
                    amd_rocm_base__global_byte* rj = j == 0u ? row[0] : row[1];
                    const uint32_t dj = j == 0u ? d[0] : d[1];
                    float v = 0.0f;
                    if (dj == 4u) v = amd_rocm_base__zzprivate_part4<HELD>(rj, own_last * 16u, own, xs, lane, low, high);
                    else if (dj == 8u) v = amd_rocm_base__zzprivate_part8<HELD>(rj, own_last * 32u, own, xs, lane, table8);
                    if (j == 0u) two[0] = v; else two[1] = v;
                }
            }
            p3 = p1; p2 = p0; p1 = two[0]; p0 = two[1];
            o3 = o1; o2 = o0; o1 = o[0]; o0 = o[1];
            s3 = s1; s2 = s0; s1 = s[0]; s0 = s[1];
        }
        const uint32_t f = amd_rocm_base__zzprivate_fold_row(lane);
        const uint64_t at = f == 0u ? o3 : f == 1u ? o2 : f == 2u ? o1 : o0;
        amd_rocm_base__global_byte* s = f == 0u ? s3 : f == 1u ? s2 : f == 2u ? s1 : s0;
        const bool mine = (lane & 15u) == 0u && s != 0;
        uint32_t scale_bits = 0u;
        if (mine) scale_bits = (uint32_t)s[0] | ((uint32_t)s[1] << 8);
        const float sum = amd_rocm_base__zzprivate_fold4(p3, p2, p1, p0, lane);
        if (mine) out[at] = nn_base__half__from_float(sum * nn__silicon__half_to_float((uint16_t)scale_bits), overflowed);
    }
    /* ...and where a lane holds one block, a row is a kilobyte a wave at 4 bits: the four rows' matrices looked up at once,
     *   four 4-bit rows decoded together (two at 8 bits) */
    else
    for (uint64_t t0 = (uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; t0 < total; t0 += FOLD * step) {
        /* the four rows' matrices, their places in `out` and their scales — none past the last row */
        amd_rocm_base__global_byte* row[4] = { 0, 0, 0, 0 };
        amd_rocm_base__global_byte* sc[4] = { 0, 0, 0, 0 };
        uint64_t o[4] = { 0ull, 0ull, 0ull, 0ull };
        uint32_t d[4] = { 0u, 0u, 0u, 0u };
#pragma unroll
        for (uint32_t a = 0u; a < 4u; ++a) {
            const uint64_t t = t0 + a * step;
            if (t < total) {
                amd_rocm_base__zzprivate_seek(&cur, &gate, t);
                const uint64_t r = t - cur.first;
                d[a] = (uint32_t)cur.d;
                row[a] = amd_rocm_base__zzprivate_global(cur.codes) + r * (columns * d[a] / 8u);
                o[a] = cur.out_at + r;
                sc[a] = amd_rocm_base__zzprivate_global(cur.luts) + r * 2ull;
            }
        }
        float p[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (HELD == 1u && d[0] == 4u && d[1] == 4u && d[2] == 4u && d[3] == 4u)
            amd_rocm_base__zzprivate_part1xr<4u, 4u>(row, own ? lane * 16u : 0u, own, xs, lane, low, high, 0, p);
        else {
#pragma unroll 1
            for (uint32_t a = 0u; a < FOLD; a += 2u) {                   /* one body for both pairs, the rows chosen as scalars */
                amd_rocm_base__global_byte* pr[2] = { a == 0u ? row[0] : row[2], a == 0u ? row[1] : row[3] };
                const uint32_t d0 = a == 0u ? d[0] : d[2], d1 = a == 0u ? d[1] : d[3];
                float two[2] = { 0.0f, 0.0f };
                if (d0 == 4u && d1 == 4u)
                    amd_rocm_base__zzprivate_part4x2<HELD>(pr[0], pr[1], split, last, real, xs, lane, low, high, two);
                else if (HELD == 1u && d0 == 8u && d1 == 8u)
                    amd_rocm_base__zzprivate_part1xr<8u, 2u>(pr, own ? lane * 32u : 0u, own, xs, lane, 0, 0, table8, two);
                else {
#pragma unroll 1
                    for (uint32_t j = 0u; j < 2u; ++j) {                 /* one body for both, the row chosen as a scalar */
                        amd_rocm_base__global_byte* rj = j == 0u ? pr[0] : pr[1];
                        const uint32_t dj = j == 0u ? d0 : d1;
                        float v = 0.0f;
                        if (dj == 4u) v = amd_rocm_base__zzprivate_part4<HELD>(rj, own_last * 16u, own, xs, lane, low, high);
                        else if (dj == 8u) v = amd_rocm_base__zzprivate_part8<HELD>(rj, own_last * 32u, own, xs, lane, table8);
                        if (j == 0u) two[0] = v; else two[1] = v;
                    }
                }
                if (a == 0u) { p[0] = two[0]; p[1] = two[1]; } else { p[2] = two[0]; p[3] = two[1]; }
            }
        }
        const uint32_t f = amd_rocm_base__zzprivate_fold_row(lane);
        const uint64_t at = f == 0u ? o[0] : f == 1u ? o[1] : f == 2u ? o[2] : o[3];
        amd_rocm_base__global_byte* s = f == 0u ? sc[0] : f == 1u ? sc[1] : f == 2u ? sc[2] : sc[3];
        const bool mine = (lane & 15u) == 0u && s != 0;
        uint32_t scale_bits = 0u;
        if (mine) scale_bits = (uint32_t)s[0] | ((uint32_t)s[1] << 8);
        const float sum = amd_rocm_base__zzprivate_fold4(p[0], p[1], p[2], p[3], lane);
        if (mine) out[at] = nn_base__half__from_float(sum * nn__silicon__half_to_float((uint16_t)scale_bits), overflowed);
    }
}

/* `RW` sums across the wave at once, each a butterfly — partners `32, 16, …, 1` lanes apart, a lane's own part first. The
 *   first steps also trade halves of the set: a lane keeps the sums of half its rows and hands the other half to its
 *   partner, until it carries one, so `RW` rows cost `RW - 1 + log2(64 / RW)` exchanges, not `6 · RW`. A row's sum is its own
 *   butterfly's, the same pairs added in the same order, and it lands in every lane of row `a`'s slice, `64 / RW · a` on. */
/* …and eight rows at once, `sums`' halving carried one step further: 32 apart a lane keeps four rows' sums and hands
 * over four, 16 apart two, 8 apart one, then the butterfly over the last 8 lanes. Row `a`'s sum lands in lanes `8a` on,
 * the same pairs added as the one-row butterfly's. */
static __device__ inline float amd_rocm_base__zzprivate_sums8(float* part, uint32_t lane) {
    {
        const bool up = (lane & 32u) != 0u;
#pragma unroll
        for (uint32_t a = 0u; a < 4u; ++a) {
            const float give = up ? part[a] : part[a + 4u], keep = up ? part[a + 4u] : part[a];
            part[a] = keep + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give, 32);
        }
    }
    {
        const bool up = (lane & 16u) != 0u;
#pragma unroll
        for (uint32_t a = 0u; a < 2u; ++a) {
            const float give = up ? part[a] : part[a + 2u], keep = up ? part[a + 2u] : part[a];
            part[a] = keep + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give, 16);
        }
    }
    {
        const bool up = (lane & 8u) != 0u;
        const float give = up ? part[0] : part[1], keep = up ? part[1] : part[0];
        part[0] = keep + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give, 8);
    }
    for (uint32_t off = 4u; off > 0u; off >>= 1) part[0] += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(part[0], (int)off);
    return part[0];
}
template <uint32_t RW>
static __device__ inline float amd_rocm_base__zzprivate_sums(float* part, uint32_t lane) {
    static_assert(RW == 1u || RW == 2u || RW == 4u, "sums' exchanges are written for 1, 2 or 4 rows");
    if (RW == 4u) {
        const bool up = (lane & 32u) != 0u;
        const float give0 = up ? part[0] : part[2], give1 = up ? part[1] : part[3];
        const float keep0 = up ? part[2] : part[0], keep1 = up ? part[3] : part[1];
        part[0] = keep0 + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give0, 32);
        part[1] = keep1 + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give1, 32);
    }
    if (RW >= 2u) {
        const uint32_t m = AMD_ROCM_BASE__ZZPRIVATE_WAVE / RW;
        const bool up = (lane & m) != 0u;
        const float give = up ? part[0] : part[1], keep = up ? part[1] : part[0];
        part[0] = keep + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give, (int)m);
    }
    for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / RW / 2u; off > 0u; off >>= 1) part[0] += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(part[0], (int)off);
    return part[0];
}

/* ⭐ THE GROUPS' ROWS, SEVERAL A WAVE AT ONCE, WHERE A ROW IS ONE OR TWO BLOCKS A LANE — the 35B's projections at its
 *   hidden 2048 (the experts' gate and up, the DeltaNet's and attention's inputs, the head) and the 122B's at 3072. A row
 *   there is one 16-byte load a lane at 4 bits, and the kernel above asks for the next only once this one is summed across
 *   the wave and written. Here a wave takes a UNIT — four rows of a 4-bit group, two of an 8-bit one, the same 64 bytes a
 *   lane — asks for all of its codes at once, reads `x` from shared memory once for all its rows, and sums them across the
 *   wave together. `MEASURED` (test/src_gemv_27b_bench.cpp, MI50, back to back): the 35B's gate and up 38.7 -> 25.2 us,
 *   its DeltaNet inputs 74.0 -> 45.6, its attention q and k 55.1 -> 34.3, its head 1032 -> 880; the 122B's gate and up
 *   96.7 -> 62.6.
 *   ⛳ WHICH UNIT A WAVE TAKES IS ITS OWN, NOT ITS LANES': the wave's index is read as one value, so its group, the group's
 *   width and where its codes are come from the launch's arguments as scalar loads — by a lane's own index each would be a
 *   load through memory a lane at a time, waited on before the codes could be asked for.
 *   Each row's sum is the kernel above's — the same blocks to the same lanes, the same order, the same butterfly — so the
 *   answer is the same, bit for bit (`REASONED` so, and `MEASURED` identical in the bench's dumps on gfx906). */
#define AMD_ROCM_BASE__ZZPRIVATE_UNIT_ROWS 4u       /* a unit's rows at 4 bits; at 8 bits half as many */
static __host__ __device__ inline uint64_t amd_rocm_base__zzprivate_unit_rows(uint64_t d) {
    return d == 4u ? AMD_ROCM_BASE__ZZPRIVATE_UNIT_ROWS : AMD_ROCM_BASE__ZZPRIVATE_UNIT_ROWS / 2u;
}
/* One unit: `RU` rows of a `D`-bit group from `r0`, row `r` written at `out[r]` by the first lane of its slice of the wave.
 * ⛳ EVERY LANE SCALES ITS SLICE'S SUM, though one writes it: read with the codes the scale costs no wait; read by the
 *   writing lane alone it would be read after the sum, a second wait a unit. */
template <uint32_t HELD, uint32_t RU, uint32_t D, uint32_t NX = 1u>
static __device__ inline void amd_rocm_base__zzprivate_groups_unit(uint16_t* out, const uint8_t* codes, const uint8_t* lut, uint64_t rows,
                                                                      uint64_t r0, uint64_t cols, const uint4* xs, const uint16_t* table8,
                                                                      const uint32_t* low, const uint32_t* high, const uint32_t* at,
                                                                      const bool* real, uint32_t lane, unsigned int* overflowed,
                                                                      uint64_t out_stride = 0u) {
    const uint32_t slice = AMD_ROCM_BASE__ZZPRIVATE_WAVE / RU, mine = lane / slice;   /* the row whose sum this lane writes */
    const uint64_t row_bytes = cols * D / 8u, mrow = r0 + mine < rows ? r0 + mine : rows - 1u;
    uint64_t cur[RU][HELD][D / 2u];                                    /* a lane's block of a row: 16 bytes at 4 bits, 32 at 8 */
#pragma unroll
    for (uint32_t a = 0u; a < RU; ++a) {
        const uint8_t* row = codes + (r0 + a < rows ? r0 + a : rows - 1u) * row_bytes;
#pragma unroll
        for (uint32_t k = 0u; k < HELD; ++k) {
            const uint64_t* c = (const uint64_t*)(row + (uint64_t)at[k] * 4u * D);
#pragma unroll
            for (uint32_t w = 0u; w < D / 2u; ++w) cur[a][k][w] = c[w];
        }
    }
    const uint32_t lo = lut[mrow * 2ull], hi = lut[mrow * 2ull + 1ull];
    __builtin_amdgcn_sched_barrier(0);                                 /* the scale's loads stay with the codes' */
    const float scale = nn__silicon__half_to_float((uint16_t)(lo | (hi << 8)));
    /* ⭐ NX INPUTS, THE CODES DECODED ONCE: input `j`'s `x` at `xs + j · cols / 8`, its sums in `part[j]` — each its own
     *   blocks in the one-input order, so each output is the one-input kernel's to the bit */
    float part[NX][RU];
#pragma unroll
    for (uint32_t j = 0u; j < NX; ++j)
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) part[j][a] = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k) {
        float sub[NX][RU];
#pragma unroll
        for (uint32_t j = 0u; j < NX; ++j)
#pragma unroll
            for (uint32_t a = 0u; a < RU; ++a) sub[j][a] = 0.0f;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {                             /* eight columns at a time */
            uint4 xv[NX];
#pragma unroll
            for (uint32_t j = 0u; j < NX; ++j) xv[j] = xs[(uint64_t)j * (cols / 8u) + 4u * at[k] + q];
#pragma unroll
            for (uint32_t a = 0u; a < RU; ++a) {
                uint32_t pairs[4];
                if (D == 4u) {
                    amd_rocm_base__zzprivate_levels8(low, high, (uint32_t)(cur[a][k][q / 2u] >> (32u * (q % 2u))), pairs);
                } else {                                                 /* a word of eight codes, a byte each */
                    const uint64_t c = cur[a][k][q % (D / 2u)];
                    const uint32_t l0 = table8[c & 0xFFu], l1 = table8[(c >> 8) & 0xFFu], l2 = table8[(c >> 16) & 0xFFu];
                    const uint32_t l3 = table8[(c >> 24) & 0xFFu], l4 = table8[(c >> 32) & 0xFFu], l5 = table8[(c >> 40) & 0xFFu];
                    const uint32_t l6 = table8[(c >> 48) & 0xFFu], l7 = table8[(c >> 56) & 0xFFu];
                    pairs[0] = l0 | (l2 << 16); pairs[1] = l4 | (l6 << 16); pairs[2] = l1 | (l3 << 16); pairs[3] = l5 | (l7 << 16);
                }
#pragma unroll
                for (uint32_t j = 0u; j < NX; ++j) {
                    sub[j][a] = amd_rocm_base__zzpackage_dot2(pairs[0], xv[j].x, sub[j][a]);
                    sub[j][a] = amd_rocm_base__zzpackage_dot2(pairs[1], xv[j].y, sub[j][a]);
                    sub[j][a] = amd_rocm_base__zzpackage_dot2(pairs[2], xv[j].z, sub[j][a]);
                    sub[j][a] = amd_rocm_base__zzpackage_dot2(pairs[3], xv[j].w, sub[j][a]);
                }
            }
        }
#pragma unroll
        for (uint32_t j = 0u; j < NX; ++j)
#pragma unroll
            for (uint32_t a = 0u; a < RU; ++a) part[j][a] += real[k] ? sub[j][a] : 0.0f;
    }
#pragma unroll
    for (uint32_t j = 0u; j < NX; ++j) {
        const float v = amd_rocm_base__zzprivate_sums<RU>(part[j], lane) * scale;
        if (lane % slice == 0u && r0 + mine < rows) out[(uint64_t)j * out_stride + r0 + mine] = nn_base__half__from_float(v, overflowed);
    }
}
template <uint32_t HELD, uint32_t NX = 1u>
static __device__ inline void amd_rocm_base__zzprivate_groups_units(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                       uint64_t columns, unsigned int* overflowed, uint64_t out_stride = 0u) {
    extern __shared__ uint4 room[];
    uint4* xs = room;
    uint16_t* table8 = (uint16_t*)(room + NX * (columns / 8u));  /* nn's 8-bit levels, read here rather than gathered a code at a time */
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        table8[e] = nn_base__turboquant__levels(8u)[e];
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint64_t blocks = columns / 32u;
    for (uint64_t e = nn__silicon__lane(); e < NX * (columns / 8u); e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
        uint32_t v[4];
        amd_rocm_base__zzprivate_x8(values + 8u * e, v);                 /* the inputs one after another, `columns` apart */
        xs[e] = make_uint4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    uint32_t at[HELD];
    bool real[HELD];
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k) {
        const uint64_t b = lane + (uint64_t)k * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        real[k] = b < blocks;
        at[k] = real[k] ? (uint32_t)b : 0u;
    }
    /* the units of each group in turn, the last of a group's holding what is left of it; a wave's units rise, so the group
     * it is in only ever moves forward */
    uint64_t i = 0u, first = 0u, units = (gate.rows[0] + amd_rocm_base__zzprivate_unit_rows(gate.d[0]) - 1u) / amd_rocm_base__zzprivate_unit_rows(gate.d[0]);
    for (uint64_t u = nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; ; u += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
        while (u >= first + units && i < gate.count) {
            first += units;
            ++i;
            units = i < gate.count ? (gate.rows[i] + amd_rocm_base__zzprivate_unit_rows(gate.d[i]) - 1u) / amd_rocm_base__zzprivate_unit_rows(gate.d[i]) : 0u;
        }
        if (i >= gate.count) break;
        uint16_t* o = out + gate.out_at[i];
        const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[i];
        const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
        const uint64_t st = out_stride != 0u ? out_stride : gate.rows[i];   /* 0: a group's answers one input after another */
        if (gate.d[i] == 4u)
            amd_rocm_base__zzprivate_groups_unit<HELD, AMD_ROCM_BASE__ZZPRIVATE_UNIT_ROWS, 4u, NX>(
                o, codes, lut, gate.rows[i], (u - first) * AMD_ROCM_BASE__ZZPRIVATE_UNIT_ROWS, columns, xs, table8, low, high, at, real, lane, overflowed,
                st);
        else
            amd_rocm_base__zzprivate_groups_unit<HELD, AMD_ROCM_BASE__ZZPRIVATE_UNIT_ROWS / 2u, 8u, NX>(
                o, codes, lut, gate.rows[i], (u - first) * (AMD_ROCM_BASE__ZZPRIVATE_UNIT_ROWS / 2u), columns, xs, table8, low, high, at, real, lane, overflowed,
                st);
    }
}

/* ⭐ THE UNITS KERNEL WHERE A ROW IS 64 BLOCKS AND `T` MORE — 4 bits, rows of `64 + T` blocks of 32, `T` 8, 16 or 32
 *   (Inkling 2's 2,304 columns: 72 blocks). There the units kernel holds two blocks a lane and decodes the second in every
 *   lane, though only `T` have one: `MEASURED` (the door bench, one MI50, measurements/2026-11-24_nn207_inkling2_rates_node03.md
 *   ⑰) eight experts' gate and up at 2,304 columns 63.9 µs, where 2,048 take 40.0 and 4,096 72.7. Here a unit is `64 / T`
 *   rows: each lane takes its own block of every row — the rows' first 64 blocks — and the rows' rests are pooled, one
 *   block a lane: lane `l` takes block `64 + l % T` of the unit's row `l / T`. A rest's sum is then handed by one exchange to
 *   lane `l % T`, the lane that holds that block in the units kernel, and added there as the units kernel adds its second
 *   block: `(0 + first) + rest`, a lane with no rest `+ 0`. So every row's sum is the units kernel's — the same blocks'
 *   products in the same order, the same butterfly — to the bit, with 64 + T blocks decoded a unit for the units kernel's
 *   128 a row. `x` is staged word-major (word `q` of block `b` at `q · (64 + T) + b`), so a wave's lanes read consecutive
 *   16 bytes. Every group at 4 bits; anything else is the units kernel's. */
template <uint32_t T>
static __device__ inline void amd_rocm_base__zzprivate_groups_pooled(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t cols,
                                                                        unsigned int* overflowed) {
    constexpr uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE, B = W + T, RU = W / T;
    extern __shared__ uint4 room[];
    uint4* xs = room;
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 4u * B; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * W) {
        uint32_t v[4];
        amd_rocm_base__zzprivate_x8(values + 8u * e, v);
        xs[(e % 4u) * B + e / 4u] = make_uint4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % W);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(nn__silicon__lane() / W));
    const uint32_t rest_row = lane / T, rest_block = W + lane % T;               /* this lane's pooled block */
    const uint32_t slice = W / RU, mine = lane / slice;                          /* the row whose sum this lane writes */
    const uint64_t row_bytes = cols / 2u;
    uint64_t i = 0u, first = 0u, units = (gate.rows[0] + RU - 1u) / RU;
    for (uint64_t u = nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; ; u += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
        while (u >= first + units && i < gate.count) {
            first += units;
            ++i;
            units = i < gate.count ? (gate.rows[i] + RU - 1u) / RU : 0u;
        }
        if (i >= gate.count) break;
        const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[i];
        const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
        const uint64_t rows = gate.rows[i], r0 = (u - first) * RU;
        const uint64_t mrow = r0 + mine < rows ? r0 + mine : rows - 1u;
        uint64_t cur[RU][2], rest[2];                                            /* 16 bytes a block */
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) {
            const uint64_t* c = (const uint64_t*)(codes + (r0 + a < rows ? r0 + a : rows - 1u) * row_bytes + (uint64_t)lane * 16u);
            cur[a][0] = c[0]; cur[a][1] = c[1];
        }
        {
            const uint64_t* c = (const uint64_t*)(codes + (r0 + rest_row < rows ? r0 + rest_row : rows - 1u) * row_bytes
                                                  + (uint64_t)rest_block * 16u);
            rest[0] = c[0]; rest[1] = c[1];
        }
        const uint32_t lo = lut[mrow * 2ull], hi = lut[mrow * 2ull + 1ull];
        __builtin_amdgcn_sched_barrier(0);                                       /* the scale's loads stay with the codes' */
        const float scale = nn__silicon__half_to_float((uint16_t)(lo | (hi << 8)));
        float part[RU];
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) part[a] = 0.0f;
        float sub[RU];
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) sub[a] = 0.0f;
        float sub_rest = 0.0f;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {                                     /* eight columns at a time */
            const uint4 xv = xs[q * B + lane];
#pragma unroll
            for (uint32_t a = 0u; a < RU; ++a) {
                uint32_t pairs[4];
                amd_rocm_base__zzprivate_levels8(low, high, (uint32_t)(cur[a][q / 2u] >> (32u * (q % 2u))), pairs);
                sub[a] = amd_rocm_base__zzpackage_dot2(pairs[0], xv.x, sub[a]);
                sub[a] = amd_rocm_base__zzpackage_dot2(pairs[1], xv.y, sub[a]);
                sub[a] = amd_rocm_base__zzpackage_dot2(pairs[2], xv.z, sub[a]);
                sub[a] = amd_rocm_base__zzpackage_dot2(pairs[3], xv.w, sub[a]);
            }
            const uint4 xr = xs[q * B + rest_block];
            uint32_t pairs[4];
            amd_rocm_base__zzprivate_levels8(low, high, (uint32_t)(rest[q / 2u] >> (32u * (q % 2u))), pairs);
            sub_rest = amd_rocm_base__zzpackage_dot2(pairs[0], xr.x, sub_rest);
            sub_rest = amd_rocm_base__zzpackage_dot2(pairs[1], xr.y, sub_rest);
            sub_rest = amd_rocm_base__zzpackage_dot2(pairs[2], xr.z, sub_rest);
            sub_rest = amd_rocm_base__zzpackage_dot2(pairs[3], xr.w, sub_rest);
        }
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) {
            part[a] += sub[a];                                                   /* the first block: every lane has one */
            const float handed = AMD_ROCM_BASE__ZZPACKAGE_SHFL(sub_rest, (int)(a * T + lane % T));      /* row a's rest block 64 + lane, from its pool */
            part[a] += lane < T ? handed : 0.0f;
        }
        const float v = (RU == 8u ? amd_rocm_base__zzprivate_sums8(part, lane) : amd_rocm_base__zzprivate_sums<RU == 8u ? 4u : RU>(part, lane)) * scale;
        if (lane % slice == 0u && r0 + mine < rows) out[gate.out_at[i] + r0 + mine] = nn_base__half__from_float(v, overflowed);
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_pooled_8(uint16_t* out, nn__matrix_groups gate,
                                                                                                     const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_pooled<8u>(out, gate, values, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_pooled_16(uint16_t* out, nn__matrix_groups gate,
                                                                                                      const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_pooled<16u>(out, gate, values, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_pooled_32(uint16_t* out, nn__matrix_groups gate,
                                                                                                      const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_pooled<32u>(out, gate, values, columns, overflowed);
}
/* The rest a call's rows pool — `T` where every group is at 4 bits and a row is 64 blocks of 32 and `T` more, `T` 8, 16
 * or 32 — or 0, where the units kernel takes them as it is. */
static inline uint64_t amd_rocm_base__zzprivate_pooled_rest(const nn__matrix_groups& gate, uint64_t columns) {
    const uint64_t blocks = columns / 32u;
    if (columns % 32u != 0u || blocks <= AMD_ROCM_BASE__ZZPRIVATE_WAVE) return 0u;
    const uint64_t t = blocks - AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    if (t != 8u && t != 16u && t != 32u) return 0u;
    for (uint64_t i = 0u; i < gate.count; ++i)
        if (gate.d[i] != 4u) return 0u;
    return t;
}

/* ⭐ THE GROUPS' WEIGHTED SUM, FOUR ROWS A WAVE: each (group, block) pair's `x` — 32 halves, read from memory, since a
 *   row may be wider than shared memory would hold for this many waves — is read once and put in levels8's order
 *   with four `v_perm_b32`, then applied to four rows' codes, where each row read it again: the 27B's down reads
 *   34 KB of `x` a row, more than the L1 keeps. */
#define AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS  4u       /* rows a wave sums at once */
static __device__ inline void amd_rocm_base__zzprivate_x8_order(const uint4 vector, uint32_t* out) {
    out[0] = __builtin_amdgcn_perm(vector.y, vector.x, 0x05040100u);   /* (x0,x2) */
    out[1] = __builtin_amdgcn_perm(vector.w, vector.z, 0x05040100u);   /* (x4,x6) */
    out[2] = __builtin_amdgcn_perm(vector.y, vector.x, 0x07060302u);   /* (x1,x3) */
    out[3] = __builtin_amdgcn_perm(vector.w, vector.z, 0x07060302u);   /* (x5,x7) */
}
/* Four rows' sums over one block of 32 columns: `x`'s block in levels8's order (`xp`), row `rr[a]`'s codes `row_bytes` apart.
 *   At 4 bits every row's 16 bytes are loaded before the first is decoded, so the four loads are in flight together. */
static __device__ inline void amd_rocm_base__zzprivate_block_rows(uint32_t d, const uint8_t* codes, uint64_t row_bytes, const uint64_t* rr,
                                                                     uint64_t b, const uint32_t* xp,
                                                                     const uint32_t* low, const uint32_t* high, const uint16_t* table8,
                                                                     float* sub) {
    const uint32_t RW = AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS;
    if (d == 4u) {
        uint64_t c[AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS][2];
#pragma unroll
        for (uint32_t a = 0u; a < RW; ++a) {
            const uint64_t* cp = (const uint64_t*)(codes + rr[a] * row_bytes + b * 16u);
            c[a][0] = cp[0]; c[a][1] = cp[1];
        }
#pragma unroll
        for (uint32_t a = 0u; a < RW; ++a) {
            float s = 0.0f;
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                uint32_t pairs[4];
                amd_rocm_base__zzprivate_levels8(low, high, (uint32_t)(c[a][q / 2u] >> (32u * (q % 2u))), pairs);
#pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) s = amd_rocm_base__zzpackage_dot2(pairs[p], xp[4u * q + p], s);
            }
            sub[a] = s;
        }
    } else {
#pragma unroll 1
        for (uint32_t a = 0u; a < RW; ++a) {
            const uint64_t* cp = (const uint64_t*)(codes + rr[a] * row_bytes + b * 32u);
            float s = 0.0f;
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint64_t cw = cp[q];
                const uint32_t l0 = table8[cw & 0xFFu], l1 = table8[(cw >> 8) & 0xFFu], l2 = table8[(cw >> 16) & 0xFFu];
                const uint32_t l3 = table8[(cw >> 24) & 0xFFu], l4 = table8[(cw >> 32) & 0xFFu], l5 = table8[(cw >> 40) & 0xFFu];
                const uint32_t l6 = table8[(cw >> 48) & 0xFFu], l7 = table8[(cw >> 56) & 0xFFu];
                s = amd_rocm_base__zzpackage_dot2(l0 | (l2 << 16), xp[4u * q + 0u], s);
                s = amd_rocm_base__zzpackage_dot2(l4 | (l6 << 16), xp[4u * q + 1u], s);
                s = amd_rocm_base__zzpackage_dot2(l1 | (l3 << 16), xp[4u * q + 2u], s);
                s = amd_rocm_base__zzpackage_dot2(l5 | (l7 << 16), xp[4u * q + 3u], s);
            }
            sub[a] = s;
        }
    }
}
/* ⛳ EACH GROUP'S CODES, SCALES, WIDTH AND WEIGHT ARE STAGED WITH THE LEVELS, before the one barrier: a lane's group is its
 *   own, and read from the launch's arguments a lane at a time each would be a load through memory, waited on before the
 *   row's codes could be asked for. And the four rows' sums go across the wave together (`sums`), the same butterflies.
 *   `MEASURED` (test/src_gemv_27b_bench.cpp, MI50, back to back): the 27B's down 100.9 -> 91.0 us, every output the same. */
#define AMD_ROCM_BASE__ZZPRIVATE_SUM_ROOM  1024u    /* the levels' 512 bytes, then the groups' table */
static __device__ inline void amd_rocm_base__zzprivate_groups_sum_rows(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                           const uint16_t* w, const uint16_t* residual,
                                                                           uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    const uint32_t RW = AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS;
    extern __shared__ uint4 room[];
    uint16_t* table8 = (uint16_t*)room;   /* as groups' — the one barrier is before the first row */
    uint64_t* group_codes = (uint64_t*)(room + 32u);
    uint64_t* group_luts = group_codes + NN__MATRIX_GROUPS__MAX;
    float* group_weight = (float*)(group_luts + NN__MATRIX_GROUPS__MAX);
    uint32_t* group_d = (uint32_t*)(group_weight + NN__MATRIX_GROUPS__MAX);
    for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        table8[e] = nn_base__turboquant__levels(8u)[e];
    if (nn__silicon__lane() < gate.count) {
        const uint32_t i = (uint32_t)nn__silicon__lane();
        group_codes[i] = gate.codes[i];
        group_luts[i] = gate.luts[i];
        group_weight[i] = nn__silicon__half_to_float(w[gate.out_at[i]]);
        group_d[i] = (uint32_t)gate.d[i];
    }
    __syncthreads();
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t blocks = (uint32_t)(columns / 32u), spread = (uint32_t)gate.count * blocks;
    for (uint64_t r0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * RW; r0 < rows;
         r0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * RW) {
        float part[AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS];
        uint64_t rr[AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS];
#pragma unroll
        for (uint32_t a = 0u; a < RW; ++a) { part[a] = 0.0f; rr[a] = r0 + a < rows ? r0 + a : r0; }
#pragma unroll 1
        for (uint32_t j = lane; j < spread; j += AMD_ROCM_BASE__ZZPRIVATE_WAVE) {    /* (group, block) pairs */
            const uint32_t i = j / blocks, b = j - i * blocks;
            const uint32_t d = group_d[i];
            const uint64_t row_bytes = columns * d / 8u;
            const uint8_t* codes = (const uint8_t*)(uintptr_t)group_codes[i];
            const uint8_t* lut = (const uint8_t*)(uintptr_t)group_luts[i];
            const float weight = group_weight[i];
            const uint32_t* xw = (const uint32_t*)(values + (uint64_t)i * columns + (uint64_t)b * 32u);   /* `values` read in words: 4-byte aligned is enough */
            uint32_t xp[16];
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q)
                amd_rocm_base__zzprivate_x8_order(make_uint4(xw[4u * q], xw[4u * q + 1u], xw[4u * q + 2u], xw[4u * q + 3u]), &xp[4u * q]);
            float sub[AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS];
            amd_rocm_base__zzprivate_block_rows(d, codes, row_bytes, rr, b, xp, low, high, table8, sub);
#pragma unroll
            for (uint32_t a = 0u; a < RW; ++a)
                part[a] += sub[a] * (nn__silicon__half_to_float((uint16_t)((uint32_t)lut[rr[a] * 2ull] | ((uint32_t)lut[rr[a] * 2ull + 1ull] << 8))) * weight);
        }
        const float v = amd_rocm_base__zzprivate_sums<AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS>(part, lane);
        const uint32_t a = lane / (AMD_ROCM_BASE__ZZPRIVATE_WAVE / RW);
        if (lane % (AMD_ROCM_BASE__ZZPRIVATE_WAVE / RW) == 0u && r0 + a < rows)
            out[r0 + a] = nn_base__half__from_float(nn__silicon__half_to_float(residual[r0 + a]) + v, overflowed);
    }
}

/* ⭐ THE GROUPS' WEIGHTED SUM WHERE A ROW IS A FEW BLOCKS — the 35B's routed downs, nine groups of 512 columns, sixteen
 *   blocks a row. The kernel above deals a row's 144 (group, block) pairs to the wave's lanes, three rounds a row, the shared
 *   expert's 8 bits alone in the last with a quarter of the lanes, and a round's codes are asked for only once the round
 *   before is summed: `MEASURED` 27 us for 5 MB (test/src_gemv_27b_bench.cpp, MI50, back to back) whether a wave held one
 *   row, two or four, and 23 us here; the 122B's, 32 blocks a row, 44 and 39.
 *   Here the wave is cut in SLICES of `S` lanes, one row each, a lane a block of it — the same block of every group — and
 *   the groups go by in turn for the whole wave, so a group's width is the wave's to branch on, every lane is busy in every
 *   group, and `GB` groups' codes are asked for at once. Every group's `x` is staged in shared memory once a block, in
 *   levels8's order, with the levels and the groups' table before the one barrier. A row's parts are the same products as
 *   nn's, summed a block at a time across the groups and then across its slice: the order is this kernel's own. */
#define AMD_ROCM_BASE__ZZPRIVATE_SUM_GB 3u          /* groups whose codes a lane asks for at once */
template <uint32_t S>
static __device__ inline void amd_rocm_base__zzprivate_groups_sum_slices(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                             const uint16_t* weight, const uint16_t* residual,
                                                                             uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    const uint32_t R = AMD_ROCM_BASE__ZZPRIVATE_WAVE / S, GB = AMD_ROCM_BASE__ZZPRIVATE_SUM_GB;
    extern __shared__ uint4 room[];
    const uint32_t blocks = (uint32_t)(columns / 32u), count = (uint32_t)gate.count;
    uint4* xs = room;                                                      /* every group's `values`, four quads a block */
    uint16_t* table8 = (uint16_t*)(room + 4u * count * blocks);
    uint64_t* group_codes = (uint64_t*)(table8 + 256u);
    uint64_t* group_luts = group_codes + NN__MATRIX_GROUPS__MAX;
    float* group_weight = (float*)(group_luts + NN__MATRIX_GROUPS__MAX);
    uint32_t* group_d = (uint32_t*)(group_weight + NN__MATRIX_GROUPS__MAX);
    const uint32_t t = (uint32_t)nn__silicon__lane();
    for (uint32_t e = t; e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        table8[e] = nn_base__turboquant__levels(8u)[e];
    for (uint32_t e = t; e < 4u * count * blocks; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
        uint32_t v[4];
        amd_rocm_base__zzprivate_x8(values + 8u * (uint64_t)e, v);
        xs[e] = make_uint4(v[0], v[1], v[2], v[3]);
    }
    if (t < count) {
        group_codes[t] = gate.codes[t];
        group_luts[t] = gate.luts[t];
        group_weight[t] = nn__silicon__half_to_float(weight[gate.out_at[t]]);
        group_d[t] = (uint32_t)gate.d[t];
    }
    __syncthreads();
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE, wave = t / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t mine = lane / S, b = lane % S;                          /* the lane's row of the wave's, and its block */
    for (uint64_t r0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * R; r0 < rows;
         r0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * R) {
        const uint64_t r = r0 + mine < rows ? r0 + mine : rows - 1u;
        float part = 0.0f;
        for (uint32_t i0 = 0u; i0 < count; i0 += GB) {
            uint64_t c[AMD_ROCM_BASE__ZZPRIVATE_SUM_GB][4];
            uint32_t scale_bits[AMD_ROCM_BASE__ZZPRIVATE_SUM_GB];
            uint32_t d[AMD_ROCM_BASE__ZZPRIVATE_SUM_GB];
#pragma unroll
            for (uint32_t j = 0u; j < GB; ++j) {
                const uint32_t i = i0 + j < count ? i0 + j : i0;
                d[j] = (uint32_t)__builtin_amdgcn_readfirstlane((int)group_d[i]);
                const uint8_t* lut = (const uint8_t*)(uintptr_t)group_luts[i];
                const uint64_t* cp = (const uint64_t*)((const uint8_t*)(uintptr_t)group_codes[i] + r * (columns * d[j] / 8u) + (uint64_t)b * 4u * d[j]);
                c[j][0] = cp[0]; c[j][1] = cp[1];
                c[j][2] = d[j] == 8u ? cp[2] : 0u;
                c[j][3] = d[j] == 8u ? cp[3] : 0u;
                scale_bits[j] = (uint32_t)lut[r * 2ull] | ((uint32_t)lut[r * 2ull + 1ull] << 8);
            }
#pragma unroll
            for (uint32_t j = 0u; j < GB; ++j) {
                const uint32_t i = i0 + j;
                if (i >= count) continue;
                const uint4* xb = xs + 4u * ((uint64_t)i * blocks + b);
                float sub = 0.0f;
                if (d[j] == 4u) {
#pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        uint32_t pairs[4];
                        amd_rocm_base__zzprivate_levels8(low, high, (uint32_t)(c[j][q / 2u] >> (32u * (q % 2u))), pairs);
                        const uint4 xv = xb[q];
                        sub = amd_rocm_base__zzpackage_dot2(pairs[0], xv.x, sub);
                        sub = amd_rocm_base__zzpackage_dot2(pairs[1], xv.y, sub);
                        sub = amd_rocm_base__zzpackage_dot2(pairs[2], xv.z, sub);
                        sub = amd_rocm_base__zzpackage_dot2(pairs[3], xv.w, sub);
                    }
                } else {
#pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint64_t cw = c[j][q];
                        const uint32_t l0 = table8[cw & 0xFFu], l1 = table8[(cw >> 8) & 0xFFu], l2 = table8[(cw >> 16) & 0xFFu];
                        const uint32_t l3 = table8[(cw >> 24) & 0xFFu], l4 = table8[(cw >> 32) & 0xFFu], l5 = table8[(cw >> 40) & 0xFFu];
                        const uint32_t l6 = table8[(cw >> 48) & 0xFFu], l7 = table8[(cw >> 56) & 0xFFu];
                        const uint4 xv = xb[q];
                        sub = amd_rocm_base__zzpackage_dot2(l0 | (l2 << 16), xv.x, sub);
                        sub = amd_rocm_base__zzpackage_dot2(l4 | (l6 << 16), xv.y, sub);
                        sub = amd_rocm_base__zzpackage_dot2(l1 | (l3 << 16), xv.z, sub);
                        sub = amd_rocm_base__zzpackage_dot2(l5 | (l7 << 16), xv.w, sub);
                    }
                }
                part += sub * (nn__silicon__half_to_float((uint16_t)scale_bits[j]) * group_weight[i]);
            }
        }
        for (uint32_t off = S / 2u; off > 0u; off >>= 1) part += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(part, (int)off);
        if (b == 0u && r0 + mine < rows)
            out[r0 + mine] = nn_base__half__from_float(nn__silicon__half_to_float(residual[r0 + mine]) + part, overflowed);
    }
}


/* ⭐ ONE MATRIX'S WEIGHTED SUM — `groups_sum` with a single group, as a dense model's MLP down calls it — as a row kernel:
 *   the 4-row kernel above reads each block of `x` from memory once for four rows, through a table of matrices looked up
 *   a lane at a time (`MEASURED`, rocprof over the 27B's down: 1121 VALU instructions a row where its decoding is 748,
 *   three waves a SIMD at 76 registers). Here `x` is staged in shared memory once a block — 36 KB staged at the 27B's 17,408
 *   columns, so a block is sixteen waves and one fills a CU — and a row is a wave's, its matrix, scale and weight
 *   scalars. A lane's blocks are the 4-row kernel's — `lane`, `lane + 64`, … — each weighed by the row's scale times the
 *   group's weight and added in the same order, and the wave's sum is the same butterfly, so each row is that kernel's
 *   to the bit. The next block's codes are loaded while one is decoded.
 *   `x` is chunk-major: block `64n + l`'s word `q` at `xs[256n + 64q + l]`, so a wave's reads are consecutive and every
 *   offset but the chunk's is in the instruction. */
#define AMD_ROCM_BASE__ZZPRIVATE_DENSE_WAVES 16u     /* waves a block of the one-matrix sum */
/* Chunk `n`'s block of a row for this lane, D bits a code: its codes into `c`, the row's first block where it is past the
 * row's end. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_dense_load(uint64_t* c, amd_rocm_base__global_byte* row, uint32_t length,
                                                                     uint32_t chunks, bool real, uint32_t lane) {
    const bool in = length + 1u < chunks || (length + 1u == chunks && real);      /* a chunk past the last reads the first too */
    amd_rocm_base__global_word* p = (amd_rocm_base__global_word*)(row + (in ? (length * AMD_ROCM_BASE__ZZPRIVATE_WAVE + lane) * 4u * D : 0u));
#pragma unroll
    for (uint32_t h = 0u; h < D / 2u; ++h) c[h] = p[h];
}
/* ...and its sixteen products onto `part`, weighed by `sw` — the scale times the weight — in one rounding, as the 4-row
 * kernel's `part += sub * (scale * weight)` is compiled (`v_fmac_f32`); a block past the row's end is not added at all. */
template <uint32_t D>
static __device__ inline float amd_rocm_base__zzprivate_dense_block(const uint64_t* c, float part, float sw, bool in, const uint4* xb,
                                                                       const uint32_t* low, const uint32_t* high, const uint16_t* table8) {
    const uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    float sub = 0.0f;
    if (D == 4u) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            uint32_t pairs[4];
            amd_rocm_base__zzprivate_levels8(low, high, (uint32_t)(c[q / 2u] >> (32u * (q % 2u))), pairs);
            const uint4 xv = xb[q * W];
            sub = amd_rocm_base__zzpackage_dot2(pairs[0], xv.x, sub);
            sub = amd_rocm_base__zzpackage_dot2(pairs[1], xv.y, sub);
            sub = amd_rocm_base__zzpackage_dot2(pairs[2], xv.z, sub);
            sub = amd_rocm_base__zzpackage_dot2(pairs[3], xv.w, sub);
        }
    } else {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint64_t cw = c[q % (D / 2u)];
            const uint32_t l0 = table8[cw & 0xFFu], l1 = table8[(cw >> 8) & 0xFFu], l2 = table8[(cw >> 16) & 0xFFu];
            const uint32_t l3 = table8[(cw >> 24) & 0xFFu], l4 = table8[(cw >> 32) & 0xFFu], l5 = table8[(cw >> 40) & 0xFFu];
            const uint32_t l6 = table8[(cw >> 48) & 0xFFu], l7 = table8[(cw >> 56) & 0xFFu];
            const uint4 xv = xb[q * W];
            sub = amd_rocm_base__zzpackage_dot2(l0 | (l2 << 16), xv.x, sub);
            sub = amd_rocm_base__zzpackage_dot2(l4 | (l6 << 16), xv.y, sub);
            sub = amd_rocm_base__zzpackage_dot2(l1 | (l3 << 16), xv.z, sub);
            sub = amd_rocm_base__zzpackage_dot2(l5 | (l7 << 16), xv.w, sub);
        }
    }
    const float next = __builtin_fmaf(sub, sw, part);
    return in ? next : part;
}
/* A lane's part of a row: its blocks two at a time from two sets of registers taking turns, each the next block's load
 * issued before this one is decoded, and an odd last block after. A register a load is filling is never copied, a load
 * and its decode are on the same path, and the compiler is told not to move the load down to its use
 * (`sched_barrier`, an order for the compiler's scheduler, nothing at run time): a copy waits for the load, a load used
 * only under a branch is moved to it, and the scheduler moves it to just before its decode — `MEASURED` in the ISA,
 * each time a wait for the load a few instructions after it. */
template <uint32_t D>
static __device__ inline float amd_rocm_base__zzprivate_dense_part(amd_rocm_base__global_byte* row, float sw, uint32_t chunks,
                                                                      bool real, const uint4* xs, uint32_t lane, const uint32_t* low,
                                                                      const uint32_t* high, const uint16_t* table8) {
    const uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    uint64_t c0[D / 2u], c1[D / 2u];
    amd_rocm_base__zzprivate_dense_load<D>(c0, row, 0u, chunks, real, lane);
    float part = 0.0f;
    uint32_t n = 0u;
#pragma unroll 1
    for (; n + 1u < chunks; n += 2u) {
        amd_rocm_base__zzprivate_dense_load<D>(c1, row, n + 1u, chunks, real, lane);
        __builtin_amdgcn_sched_barrier(0);
        part = amd_rocm_base__zzprivate_dense_block<D>(c0, part, sw, true, xs + n * 4u * W + lane, low, high, table8);
        amd_rocm_base__zzprivate_dense_load<D>(c0, row, n + 2u, chunks, real, lane);
        __builtin_amdgcn_sched_barrier(0);
        part = amd_rocm_base__zzprivate_dense_block<D>(c1, part, sw, n + 2u < chunks || real, xs + (n + 1u) * 4u * W + lane, low,
                                                         high, table8);
    }
    if (n < chunks) part = amd_rocm_base__zzprivate_dense_block<D>(c0, part, sw, real, xs + n * 4u * W + lane, low, high, table8);
    return part;
}
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_dense_sum_rows(uint16_t* out, const uint8_t* codes, const uint8_t* scales,
                                                                          const uint16_t* w, uint64_t at, const uint16_t* values,
                                                                          const uint16_t* residual, uint64_t rows, uint64_t columns,
                                                                          unsigned int* overflowed) {
    const uint32_t FOLD = AMD_ROCM_BASE__ZZPRIVATE_FOLD, W = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_DENSE_WAVES * W;
    extern __shared__ uint4 room[];
    uint16_t* table8 = (uint16_t*)room;                                  /* nn's 8-bit levels, 512 bytes, then `values` */
    uint4* xs = room + 32u;
    for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += lanes) table8[e] = nn_base__turboquant__levels(8u)[e];
    const uint32_t blocks = (uint32_t)(columns / 32u), chunks = (blocks + W - 1u) / W;
    for (uint32_t e = (uint32_t)nn__silicon__lane(); e < chunks * 4u * W; e += lanes) {
        const uint32_t j = (e / (4u * W)) * W + e % W, q = (e / W) % 4u;
        uint32_t v[4] = { 0u, 0u, 0u, 0u };
        if (j < blocks) amd_rocm_base__zzprivate_x8(values + 32u * (uint64_t)j + 8u * q, v);
        xs[e] = make_uint4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % W);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(nn__silicon__lane() / W));
    const bool real = lane < blocks - (chunks - 1u) * W;                 /* the lane's block in the last chunk is in the row */
    const float weight = nn__silicon__half_to_float(w[at]);
    const uint64_t row_bytes = columns * D / 8u, step = (uint64_t)nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_DENSE_WAVES;
    for (uint64_t r0 = (uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_DENSE_WAVES + wave; r0 < rows; r0 += FOLD * step) {
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll 1
        for (uint32_t a = 0u; a < FOLD; ++a) {                           /* p3 ends as the first row's, p0 the last's */
            const uint64_t r = r0 + a * step;
            float part = 0.0f;
            if (r < rows) {
                const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
                part = amd_rocm_base__zzprivate_dense_part<D>((amd_rocm_base__global_byte*)(codes + r * row_bytes), scale * weight,
                                                                 chunks, real, xs, lane, low, high, table8);
            }
            p3 = p2; p2 = p1; p1 = p0; p0 = part;
        }
        const uint64_t r = r0 + amd_rocm_base__zzprivate_fold_row(lane) * step;
        const bool mine = (lane & 15u) == 0u && r < rows;
        float base = 0.0f;
        if (mine) base = nn__silicon__half_to_float(residual[r]);
        const float sum = amd_rocm_base__zzprivate_fold4(p3, p2, p1, p0, lane);
        if (mine) out[r] = nn_base__half__from_float(base + sum, overflowed);
    }
}
#define AMD_ROCM_BASE__ZZPRIVATE_DENSE_BOUNDS __launch_bounds__(1024)   /* AMD_ROCM_BASE__ZZPRIVATE_DENSE_WAVES waves */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_DENSE_BOUNDS void amd_rocm_base__zzprivate_dense_sum_4(uint16_t* out, const uint8_t* codes, const uint8_t* scales,
                                                                                                       const uint16_t* weight, uint64_t at, const uint16_t* values,
                                                                                                       const uint16_t* residual, uint64_t rows, uint64_t columns,
                                                                                                       unsigned int* overflowed) {
    amd_rocm_base__zzprivate_dense_sum_rows<4u>(out, codes, scales, weight, at, values, residual, rows, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_DENSE_BOUNDS void amd_rocm_base__zzprivate_dense_sum_8(uint16_t* out, const uint8_t* codes, const uint8_t* scales,
                                                                                                       const uint16_t* weight, uint64_t at, const uint16_t* values,
                                                                                                       const uint16_t* residual, uint64_t rows, uint64_t columns,
                                                                                                       unsigned int* overflowed) {
    amd_rocm_base__zzprivate_dense_sum_rows<8u>(out, codes, scales, weight, at, values, residual, rows, columns, overflowed);
}
/* ...over `length` inputs (NN-238): input `first + blockIdx.y` the one-matrix kernel's launch, its `out`, `x`, weight and
 *   residual each that many strides on — its blocks are the first dimension, as the one-input launch's are, so its answers
 *   are that launch's to the bit. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_dense_sum_input(uint16_t* out, uint64_t out_stride, const uint8_t* codes,
                                                                          const uint8_t* scales, const uint16_t* weight,
                                                                          uint64_t weight_stride, uint64_t at, const uint16_t* values,
                                                                          uint64_t values_stride, const uint16_t* residual,
                                                                          uint64_t residual_stride, uint64_t rows, uint64_t columns,
                                                                          uint64_t first, unsigned int* overflowed) {
    const uint64_t k = first + (uint64_t)blockIdx.y;
    amd_rocm_base__zzprivate_dense_sum_rows<D>(out + k * out_stride, codes, scales, weight + k * weight_stride, at,
                                                values + k * values_stride, residual + k * residual_stride, rows, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_DENSE_BOUNDS void amd_rocm_base__zzprivate_dense_sum_inputs_4(uint16_t* out, uint64_t out_stride, const uint8_t* codes,
                                                                                                              const uint8_t* scales, const uint16_t* weight,
                                                                                                              uint64_t weight_stride, uint64_t at, const uint16_t* values,
                                                                                                              uint64_t values_stride, const uint16_t* residual,
                                                                                                              uint64_t residual_stride, uint64_t rows, uint64_t columns,
                                                                                                              uint64_t first, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_dense_sum_input<4u>(out, out_stride, codes, scales, weight, weight_stride, at, values, values_stride, residual,
                                                 residual_stride, rows, columns, first, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_DENSE_BOUNDS void amd_rocm_base__zzprivate_dense_sum_inputs_8(uint16_t* out, uint64_t out_stride, const uint8_t* codes,
                                                                                                              const uint8_t* scales, const uint16_t* weight,
                                                                                                              uint64_t weight_stride, uint64_t at, const uint16_t* values,
                                                                                                              uint64_t values_stride, const uint16_t* residual,
                                                                                                              uint64_t residual_stride, uint64_t rows, uint64_t columns,
                                                                                                              uint64_t first, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_dense_sum_input<8u>(out, out_stride, codes, scales, weight, weight_stride, at, values, values_stride, residual,
                                                 residual_stride, rows, columns, first, overflowed);
}

static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_h1(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                                uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_rows<1u>(out, gate, values, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_h2(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                                uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_rows<2u>(out, gate, values, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_h3(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                                uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_rows<3u>(out, gate, values, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_h4(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                                uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_rows<4u>(out, gate, values, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_u1(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                                uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_units<1u>(out, gate, values, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_u2(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                                uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_units<2u>(out, gate, values, columns, overflowed);
}
/* ...and over two inputs at once, `cols` apart, their answers `out_stride` apart (▶ `override_gemv_groups_n`) */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_u1_x2(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                                   uint64_t columns, unsigned int* overflowed, uint64_t out_stride) {
    amd_rocm_base__zzprivate_groups_units<1u, 2u>(out, gate, values, columns, overflowed, out_stride);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_u2_x2(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                                   uint64_t columns, unsigned int* overflowed, uint64_t out_stride) {
    amd_rocm_base__zzprivate_groups_units<2u, 2u>(out, gate, values, columns, overflowed, out_stride);
}

/* ⭐ NARROW ROWS AT 8 BITS — a row of at most 32 blocks (1,024 columns), several rows a wave. The units kernel above gives
 *   a row a wave and a lane a block, so a row of 12 blocks — Flash-Next's gated residual's up map, 10,240 rows of 384 —
 *   leaves 52 of the wave's 64 lanes adding zeros: `MEASURED` 35 µs, ~112 GB/s (rocprof over a decode,
 *   measurements/2026-11-01_flash_next_card_side_node03.md). Here a row takes L lanes — the power of two its blocks fit,
 *   16 or 32 — and a wave 64 / L rows, a lane a block. A lane's block is the units kernel's: its codes, its `x` staged the
 *   same way, its products in the same order from zero. And the row's sum is the units kernel's to the bit: there the
 *   lanes past the row's blocks hold zeros, so the wave's halves exchanged and its butterfly's wider steps each add a zero
 *   — one `+ 0`, after which a zero changes nothing — and then the butterfly over L lanes is this one's (`REASONED` so;
 *   `MEASURED` byte for byte in the door bench's dumps). */
#define AMD_ROCM_BASE__ZZPRIVATE_NARROW_BLOCKS 32u   /* the widest row it takes, in blocks of 32 */
/* Row `mr`'s sum over the `x` staged in `xs`, lane `b` of the row's `L` holding its block `b` (`real` where the row has
 * one), folded across the `L` lanes as the units kernel folds it — before the row's scale. */
template <uint32_t L>
static __device__ inline float amd_rocm_base__zzpackage_narrow_sum8(const uint8_t* weights, const uint4* xs, const uint16_t* table8, uint64_t mr,
                                                                       uint64_t cols, uint32_t b, bool real) {
    float sub = 0.0f;
    if (real) {
        const uint64_t* c = (const uint64_t*)(weights + mr * cols + (uint64_t)b * 32u);
        uint64_t cur[4];
#pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) cur[w] = c[w];
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {                       /* eight columns at a time, as the units kernel */
            const uint4 xv = xs[4u * b + q];
            const uint64_t cw = cur[q];
            const uint32_t l0 = table8[cw & 0xFFu], l1 = table8[(cw >> 8) & 0xFFu], l2 = table8[(cw >> 16) & 0xFFu];
            const uint32_t l3 = table8[(cw >> 24) & 0xFFu], l4 = table8[(cw >> 32) & 0xFFu], l5 = table8[(cw >> 40) & 0xFFu];
            const uint32_t l6 = table8[(cw >> 48) & 0xFFu], l7 = table8[(cw >> 56) & 0xFFu];
            sub = amd_rocm_base__zzpackage_dot2(l0 | (l2 << 16), xv.x, sub);
            sub = amd_rocm_base__zzpackage_dot2(l4 | (l6 << 16), xv.y, sub);
            sub = amd_rocm_base__zzpackage_dot2(l1 | (l3 << 16), xv.z, sub);
            sub = amd_rocm_base__zzpackage_dot2(l5 | (l7 << 16), xv.w, sub);
        }
    }
    float v = 0.0f + (real ? sub : 0.0f);                           /* the units kernel's part: zero, then its block */
    v = v + 0.0f;                                                   /* its exchanges with the lanes past the row */
    for (uint32_t off = L / 2u; off > 0u; off >>= 1) v += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(v, (int)off);
    return v;
}
template <uint32_t L>
static __device__ inline void amd_rocm_base__zzprivate_narrow_rows8(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                        const uint16_t* values, uint64_t rows, uint64_t columns,
                                                                        unsigned int* overflowed) {
    extern __shared__ uint4 room[];
    uint4* xs = room;
    uint16_t* table8 = (uint16_t*)(room + columns / 8u);
    for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        table8[e] = nn_base__turboquant__levels(8u)[e];
    for (uint64_t e = nn__silicon__lane(); e < columns / 8u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
        uint32_t v[4];
        amd_rocm_base__zzprivate_x8(values + 8u * e, v);
        xs[e] = make_uint4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint32_t per = AMD_ROCM_BASE__ZZPRIVATE_WAVE / L, seat = lane / L, b = lane % L;   /* a wave's rows, this lane's */
    const uint64_t blocks = columns / 32u;
    const bool real = b < blocks;
    for (uint64_t r0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * per; r0 < rows;
         r0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * per) {
        const uint64_t r = r0 + seat, mr = r < rows ? r : rows - 1u;
        const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)scales[mr * 2ull] | ((uint32_t)scales[mr * 2ull + 1ull] << 8)));
        const float v = amd_rocm_base__zzpackage_narrow_sum8<L>(weights, xs, table8, mr, columns, b, real);
        if (b == 0u && r < rows) out[r] = nn_base__half__from_float(v * scale, overflowed);
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_narrow_8_16(uint16_t* out, const uint8_t* weights,
                                                                                                  const uint8_t* scales, const uint16_t* values,
                                                                                                  uint64_t rows, uint64_t columns,
                                                                                                  unsigned int* overflowed) {
    amd_rocm_base__zzprivate_narrow_rows8<16u>(out, weights, scales, values, rows, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_narrow_8_32(uint16_t* out, const uint8_t* weights,
                                                                                                  const uint8_t* scales, const uint16_t* values,
                                                                                                  uint64_t rows, uint64_t columns,
                                                                                                  unsigned int* overflowed) {
    amd_rocm_base__zzprivate_narrow_rows8<32u>(out, weights, scales, values, rows, columns, overflowed);
}
static bool amd_rocm_base__zzprivate_narrow(uint16_t* out, const uint8_t* weights, const uint8_t* scales, const uint16_t* values,
                                               uint64_t d, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    const uint64_t blocks = columns / 32u;
    if (d != 8u || blocks == 0u || blocks > AMD_ROCM_BASE__ZZPRIVATE_NARROW_BLOCKS || ((uint64_t)(uintptr_t)weights) % 8u != 0u)
        return false;
    const bool sixteen = blocks <= 16u;
    const void* kernel = sixteen ? (const void*)amd_rocm_base__zzprivate_narrow_8_16 : (const void*)amd_rocm_base__zzprivate_narrow_8_32;
    const uint64_t per = AMD_ROCM_BASE__ZZPRIVATE_WAVE / (sixteen ? 16u : 32u);
    const size_t room = (size_t)(columns / 8u) * 16u + 512u;
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, room);
    const uint64_t want = (rows + per * AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / (per * AMD_ROCM_BASE__ZZPRIVATE_ROWS);
    const uint32_t grid = want == 0u ? 1u : want < most ? (uint32_t)want : most;
    void* args[] = { &out, &weights, &scales, &values, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, grid, args, room);
    return true;
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_sum(uint16_t* out, nn__matrix_groups gate,
                                                                                                const uint16_t* values, const uint16_t* weight,
                                                                                                const uint16_t* residual, uint64_t rows,
                                                                                                uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_sum_rows(out, gate, values, weight, residual, rows, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_sum_s16(uint16_t* out, nn__matrix_groups gate,
                                                                                                    const uint16_t* values, const uint16_t* weight,
                                                                                                    const uint16_t* residual, uint64_t rows,
                                                                                                    uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_sum_slices<16u>(out, gate, values, weight, residual, rows, columns, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_sum_s32(uint16_t* out, nn__matrix_groups gate,
                                                                                                    const uint16_t* values, const uint16_t* weight,
                                                                                                    const uint16_t* residual, uint64_t rows,
                                                                                                    uint64_t columns, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_groups_sum_slices<32u>(out, gate, values, weight, residual, rows, columns, overflowed);
}

/* Whether every group is one the kernels here take: 4 or 8 bits, whole blocks, 8-byte aligned codes. */
static inline bool amd_rocm_base__zzprivate_groups_codes_fit(const nn__matrix_groups* gate, uint64_t columns) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % 32u != 0u) return false;
    for (uint64_t i = 0u; i < gate->count; ++i)
        if ((gate->d[i] != 4u && gate->d[i] != 8u) || gate->codes[i] % 8u != 0u || gate->rows[i] == 0u) return false;
    return true;
}
/* ...and, for `groups`, an `x` its lanes can hold. `groups_sum` reads `x` a block at a time instead, so a row of
 * any width fits it — the 27B's down projection is 17,408 columns. */
static inline bool amd_rocm_base__zzprivate_groups_fit(const nn__matrix_groups* gate, uint64_t columns) {
    return amd_rocm_base__zzprivate_groups_codes_fit(gate, columns)
        && columns <= 32u * AMD_ROCM_BASE__ZZPRIVATE_WAVE * AMD_ROCM_BASE__ZZPRIVATE_HELD;
}

/* A call whose rows are one or two blocks a lane, through the units kernel — when it has rows enough: for every wave the
 * row-a-wave kernel `per_row` would keep on the card, at least four rows where a row is one block a lane and eight where it
 * is two. Fewer, and a wave's unit leaves waves the card has room for unstarted: `MEASURED` (test/src_gemv_27b_bench.cpp,
 * MI50, back to back) the 35B's out-projection, 2048 rows, 23.6 us a row a wave and 27.7 in units, its attention v, 512
 * rows, 7.4 and 10.4, an 8-bit 4096 x 2048 22.0 and 22.4; its attention q and k, 8704 rows, 54.7 and 35.1. At two blocks a
 * lane four rows a wave was not enough: Ministral 3 14B D8's o_proj (5120 x 4096, 8 bits) 42.3 -> 43.1 us, 4-bit 6144 x
 * 4096 29.0 -> 31.0 and 8192 x 4096 33.3 -> 35.2, where the 122B's q, gate and k (16,896 rows) 158.9 -> 97.2 and GLM's
 * gate and up 196 -> 124 — every measured win there has 16,896 rows or more. False when it does not take the call. */
static bool amd_rocm_base__zzprivate_units(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns, unsigned int* overflowed,
                                              const void* per_row) {
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    const uint64_t held = (columns / 32u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t per_wave = held == 2u ? 8u : 4u;
    if (total < per_wave * AMD_ROCM_BASE__ZZPRIVATE_ROWS
                   * amd_rocm_base__zzpackage_resident(per_row, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE,
                                                          amd_rocm_base__zzprivate_room_bytes(columns)))
        return false;
    /* rows of 64 blocks and a rest: the pooled kernel, `64 / rest` rows a unit, `values` its only room */
    const uint64_t rest = amd_rocm_base__zzprivate_pooled_rest(gate, columns);
    const void* kernel = rest == 8u  ? (const void*)amd_rocm_base__zzprivate_groups_pooled_8
                       : rest == 16u ? (const void*)amd_rocm_base__zzprivate_groups_pooled_16
                       : rest == 32u ? (const void*)amd_rocm_base__zzprivate_groups_pooled_32
                       : held == 1u  ? (const void*)amd_rocm_base__zzprivate_groups_u1 : (const void*)amd_rocm_base__zzprivate_groups_u2;
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) {
        const uint64_t per = rest != 0u ? AMD_ROCM_BASE__ZZPRIVATE_WAVE / rest : amd_rocm_base__zzprivate_unit_rows(gate.d[i]);
        units += (gate.rows[i] + per - 1u) / per;
    }
    const size_t room = rest != 0u ? (size_t)columns * 2u : amd_rocm_base__zzprivate_room_bytes(columns);
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, units, room);
    void* args[] = { &out, &gate, &values, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
    return true;
}

/* A row's bytes at width `d` as nn's `nn__turboquant__row_bytes` counts them — 16-bit containers of `16 / d` codes — on the
 *   host's side, where nn's is a device function; a width nn does not know counts a code a container. */
static inline uint64_t amd_rocm_base__zzprivate_row_bytes(uint64_t d, uint64_t columns) {
    const uint32_t per = d >= 1u && d <= 16u ? 16u / (uint32_t)d : 1u;
    return (uint64_t)(((uint32_t)columns + per - 1u) / per) * 2ull;
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                   unsigned int* overflowed) {
    {
        uint32_t Q = 1u;
        const uint32_t P = amd_rocm_base__zzprivate_units_arm(&Q);
        if (P != 0u) {
            uint64_t rooms[2u * NN__MATRIX_GROUPS__MAX];
            for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
                rooms[2u * i] = gate.rows[i] * (columns * gate.d[i] / 8u); rooms[2u * i + 1u] = gate.rows[i] * 2u;
            }
            if (amd_rocm_base__zzprivate_unit_partials_groups(out, &gate, rooms, values, columns, 0, 0, overflowed, P, Q)) return;
            if (amd_rocm_base__zzprivate_unit_partials_widths(out, &gate, rooms, values, columns, overflowed, P, Q)) return;
        }
    }
    if (amd_rocm_base__zzprivate_blocked_on()) {
        uint64_t rooms[2u * NN__MATRIX_GROUPS__MAX];
        for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
            rooms[2u * i] = gate.rows[i] * (columns * gate.d[i] / 8u); rooms[2u * i + 1u] = gate.rows[i] * 2u;
        }
        if (amd_rocm_base__zzprivate_blocked_groups(out, &gate, rooms, values, columns, 0, 0, overflowed)) return;
    }
    /* a call the group kernels do not take — an `x` past what the lanes hold (8,192 columns), another width, codes off 8
     *   bytes: each group through the one-matrix door above, the wide kernel or nn's body as it chooses, so a group's
     *   answers are that door's bytes at every width — as nn's grouped body is its one-matrix body a group */
    if (!amd_rocm_base__zzprivate_groups_fit(&gate, columns)) {
        for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
            const uint64_t row_bytes = amd_rocm_base__zzprivate_row_bytes(gate.d[i], columns);
            nn_amd_rocm_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(out + gate.out_at[i], (const uint8_t*)(uintptr_t)gate.codes[i],
                                                                           gate.rows[i] * row_bytes, (const uint8_t*)(uintptr_t)gate.luts[i],
                                                                           gate.rows[i] * 2u, values, gate.d[i], gate.rows[i], columns, overflowed);
        }
        return;
    }
    const uint64_t held = (columns / 32u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const void* kernel = held == 1u ? (const void*)amd_rocm_base__zzprivate_groups_h1
                       : held == 2u ? (const void*)amd_rocm_base__zzprivate_groups_h2
                       : held == 3u ? (const void*)amd_rocm_base__zzprivate_groups_h3
                       :              (const void*)amd_rocm_base__zzprivate_groups_h4;
    bool eight = false;                                   /* an 8-bit group: the units kernel where its blocks are whole */
    for (uint64_t i = 0u; i < gate.count; ++i) eight = eight || gate.d[i] == 8u;
    if (held <= 2u && (!eight || amd_rocm_base__zzprivate_units_take8(columns))
        && amd_rocm_base__zzprivate_units(out, gate, values, columns, overflowed, kernel)) return;
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    const size_t room = amd_rocm_base__zzprivate_room_bytes(columns);
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, total, room);
    void* args[] = { &out, &gate, &values, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}

/* ⭐ THE GROUPS OVER `n` INPUTS — `x`'s rows `cols` apart, their answers `out_stride` apart, or with `out_stride` 0 each
 *   group's answers one input after another (the rows verbs' layout) — a draft's check: two positions through every matrix
 *   of a step at once. Where the units kernel takes the call, two inputs a launch, the codes read and
 *   decoded once for both; anything else, and an odd input left over, the one-input door an input at a time. Each answer
 *   is the one-input door's to the bit: the same blocks to the same lanes, the same order, the same butterfly. */
static void nn_amd_rocm_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                     uint64_t length, uint64_t out_stride, unsigned int* overflowed) {
    uint64_t k = 0u;
    const uint64_t held = (columns / 32u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    if (length >= 2u && held <= 2u && amd_rocm_base__zzprivate_groups_fit(&gate, columns) && ((uint64_t)(uintptr_t)values) % 16u == 0u
        && columns % 8u == 0u) {
        const void* kernel = held == 1u ? (const void*)amd_rocm_base__zzprivate_groups_u1_x2 : (const void*)amd_rocm_base__zzprivate_groups_u2_x2;
        uint64_t units = 0u;
        for (uint64_t i = 0u; i < gate.count; ++i)
            units += (gate.rows[i] + amd_rocm_base__zzprivate_unit_rows(gate.d[i]) - 1u) / amd_rocm_base__zzprivate_unit_rows(gate.d[i]);
        const size_t room = 2u * (size_t)amd_rocm_base__zzprivate_held(columns) * AMD_ROCM_BASE__ZZPRIVATE_WAVE * 64u + 512u;
        const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, units, room);
        for (; k + 2u <= length; k += 2u) {
            uint16_t* o = out;
            nn__matrix_groups gk = nn__matrix_groups__input(&gate, &o, k, out_stride);
            const uint16_t* xk = values + k * columns;
            void* args[] = { &o, &gk, &xk, &columns, &overflowed, &out_stride };
            amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
        }
    }
    for (; k < length; ++k) {
        uint16_t* o = out;
        const nn__matrix_groups gk = nn__matrix_groups__input(&gate, &o, k, out_stride);
        nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(o, gk, values + k * columns, columns, overflowed);
    }
}

/* ⛳ `x` NEEDS ONLY 4-BYTE ALIGNMENT here: the four-row kernel reads `x` a word at a time and the one-matrix kernel a half
 *   at a time; only the slices, which stage it 16 bytes at a time, ask for 16. `MEASURED` (test/src_gemv_27b_bench.cpp, one
 *   MI50): a 5120 x 17408 down whose `x` is 4 bytes off 16 runs in 85 us here against nn's generic body's 835. */
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                       const uint16_t* residual, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    {
        uint32_t Q = 1u;
        const uint32_t P = amd_rocm_base__zzprivate_units_arm(&Q);
        if (P != 0u) {
            nn__matrix_groups one = gate;
            one.rows[0] = rows;
            const uint64_t rooms[2] = { rows * (columns * gate.d[0] / 8u), rows * 2u };
            if (gate.count == 1u && amd_rocm_base__zzprivate_unit_partials_groups(out, &one, rooms, values, columns, weight, residual, overflowed, P, Q))
                return;
            if (amd_rocm_base__zzprivate_unit_partials_sum(out, &gate, values, weight, residual, rows, columns, overflowed, P)) return;
        }
    }
    if (amd_rocm_base__zzprivate_blocked_on() && gate.count == 1u) {
        nn__matrix_groups one = gate;
        one.rows[0] = rows;
        const uint64_t rooms[2] = { rows * (columns * gate.d[0] / 8u), rows * 2u };
        if (amd_rocm_base__zzprivate_blocked_groups(out, &one, rooms, values, columns, weight, residual, overflowed)) return;
    }
    if (!amd_rocm_base__zzprivate_groups_codes_fit(&gate, columns) || ((uint64_t)(uintptr_t)values) % 4u != 0u) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    /* one matrix whose `values` shared memory holds: the one-matrix kernel, a block a CU's sixteen waves */
    const uint64_t chunks = (columns / 32u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const size_t dense_room = 512u + (size_t)chunks * 4u * AMD_ROCM_BASE__ZZPRIVATE_WAVE * 16u;
    if (gate.count == 1u && dense_room <= 65536u) {
        const void* kernel = gate.d[0] == 4u ? (const void*)amd_rocm_base__zzprivate_dense_sum_4
                                          : (const void*)amd_rocm_base__zzprivate_dense_sum_8;
        const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_DENSE_WAVES * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        const uint64_t want = (rows + AMD_ROCM_BASE__ZZPRIVATE_DENSE_WAVES - 1u) / AMD_ROCM_BASE__ZZPRIVATE_DENSE_WAVES;
        const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, lanes, dense_room);
        const uint32_t blocks = want == 0u ? 1u : want < most ? (uint32_t)want : most;
        const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[0];
        const uint8_t* luts = (const uint8_t*)(uintptr_t)gate.luts[0];
        uint64_t at = gate.out_at[0];
        void* args[] = { &out, &codes, &luts, &weight, &at, &values, &residual, &rows, &columns, &overflowed };
        const hipError_t e = hipLaunchKernel(kernel, dim3(blocks), dim3(lanes), args, dense_room, 0);
        amd_rocm_base__zzpackage_queued = 1u;   /* the calling verb returns before the card has run it (▶ sys.cuh) */
        if (e != hipSuccess) {
            fprintf(stderr, AMD_ROCM_BASE__NAME ": the dense sum's kernel did not launch (%u blocks of %u): %s\n", blocks, lanes, hipGetErrorString(e));
            amd_rocm_base__zzpackage_launch_refused();
        }
        return;
    }
    /* a row of 16 or 32 blocks, every group's `values` within 32 KB of shared memory and on 16 bytes (the slices stage it 16
     * bytes at a time): the slices; else four rows a wave */
    const uint64_t blocks_a_row = columns / 32u;
    const void* kernel = (const void*)amd_rocm_base__zzprivate_groups_sum;
    uint32_t rw = AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS;
    size_t room = AMD_ROCM_BASE__ZZPRIVATE_SUM_ROOM;
    if ((blocks_a_row == 16u || blocks_a_row == 32u) && gate.count * columns * 2u <= 32768u && ((uint64_t)(uintptr_t)values) % 16u == 0u) {
        kernel = blocks_a_row == 16u ? (const void*)amd_rocm_base__zzprivate_groups_sum_s16 : (const void*)amd_rocm_base__zzprivate_groups_sum_s32;
        rw = (uint32_t)(AMD_ROCM_BASE__ZZPRIVATE_WAVE / blocks_a_row);
        room = (size_t)gate.count * columns * 2u + AMD_ROCM_BASE__ZZPRIVATE_SUM_ROOM;
    }
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, (rows + rw - 1u) / rw, room);
    void* args[] = { &out, &gate, &values, &weight, &residual, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}

/* ⭐ THE WEIGHTED SUM OVER `length` INPUTS (NN-238), a door a width — a chunk's rows through the Qwen MoE's shared down in
 *   one launch where they were a launch a row: where the one-input door takes the one-matrix kernel (one group, its room
 *   within 64 KB, `x` on 4 bytes), that kernel once an input along the grid's second dimension, each input's blocks the
 *   one-input door's — the same count, its `x` staged, its rows to the same waves, the same fold — so each input's answers
 *   are the one-input door's to the bit, the matrix read from the card's L2 after its first input. Anything else — another
 *   width than the door's, several groups, an `x` or a stride off 4 bytes — the one-input door an input at a time: the
 *   same bytes. */
#define AMD_ROCM_BASE__ZZPRIVATE_INPUTS_MOST 65535u        /* the grid's second dimension */
static void amd_rocm_base__zzprivate_grouped_sum_inputs(uint32_t width, uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                         const uint16_t* values, uint64_t values_stride, const uint16_t* weight,
                                                         uint64_t weight_stride, const uint16_t* residual, uint64_t residual_stride,
                                                         uint64_t rows, uint64_t columns, uint64_t length, unsigned int* overflowed) {
    const uint64_t chunks = (columns / 32u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const size_t dense_room = 512u + (size_t)chunks * 4u * AMD_ROCM_BASE__ZZPRIVATE_WAVE * 16u;
    const bool takes = length > 1u && gate.count == 1u && gate.d[0] == width && dense_room <= 65536u
                    && amd_rocm_base__zzprivate_groups_codes_fit(&gate, columns) && ((uint64_t)(uintptr_t)values) % 4u == 0u
                    && values_stride % 2u == 0u;
    if (!takes) {
        for (uint64_t k = 0u; k < length; ++k)
            nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out + k * out_stride, gate, values + k * values_stride,
                                                                                    weight + k * weight_stride, residual + k * residual_stride,
                                                                                    rows, columns, overflowed);
        return;
    }
    /* the one-input door's blocks: its kernel's count resident, the rows a block's sixteen waves */
    const void* one = width == 4u ? (const void*)amd_rocm_base__zzprivate_dense_sum_4 : (const void*)amd_rocm_base__zzprivate_dense_sum_8;
    const void* kernel = width == 4u ? (const void*)amd_rocm_base__zzprivate_dense_sum_inputs_4
                                     : (const void*)amd_rocm_base__zzprivate_dense_sum_inputs_8;
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_DENSE_WAVES * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t want = (rows + AMD_ROCM_BASE__ZZPRIVATE_DENSE_WAVES - 1u) / AMD_ROCM_BASE__ZZPRIVATE_DENSE_WAVES;
    const uint32_t most = amd_rocm_base__zzpackage_resident(one, lanes, dense_room);
    const uint32_t blocks = want == 0u ? 1u : want < most ? (uint32_t)want : most;
    const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[0];
    const uint8_t* luts = (const uint8_t*)(uintptr_t)gate.luts[0];
    uint64_t at = gate.out_at[0];
    for (uint64_t first = 0u; first < length; first += AMD_ROCM_BASE__ZZPRIVATE_INPUTS_MOST) {
        const uint64_t left = length - first;
        const uint32_t n = left < AMD_ROCM_BASE__ZZPRIVATE_INPUTS_MOST ? (uint32_t)left : AMD_ROCM_BASE__ZZPRIVATE_INPUTS_MOST;
        void* args[] = { &out, &out_stride, &codes, &luts, &weight, &weight_stride, &at, &values, &values_stride, &residual,
                         &residual_stride, &rows, &columns, &first, &overflowed };
        const hipError_t e = hipLaunchKernel(kernel, dim3(blocks, n), dim3(lanes), args, dense_room, 0);
        amd_rocm_base__zzpackage_queued = 1u;   /* the calling verb returns before the card has run it (▶ sys.cuh) */
        if (e != hipSuccess) {
            fprintf(stderr, AMD_ROCM_BASE__NAME ": the dense sum's kernel over %u inputs did not launch (%u blocks of %u): %s\n", n, blocks,
                    lanes, hipGetErrorString(e));
            amd_rocm_base__zzpackage_launch_refused();
            return;
        }
    }
}
static void nn_amd_rocm_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                              const uint16_t* values, uint64_t values_stride,
                                                                              const uint16_t* weight, uint64_t weight_stride,
                                                                              const uint16_t* residual, uint64_t residual_stride,
                                                                              uint64_t rows, uint64_t columns, uint64_t length,
                                                                              unsigned int* overflowed) {
    amd_rocm_base__zzprivate_grouped_sum_inputs(8u, out, out_stride, gate, values, values_stride, weight, weight_stride, residual,
                                                residual_stride, rows, columns, length, overflowed);
}
static void nn_amd_rocm_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                              const uint16_t* values, uint64_t values_stride,
                                                                              const uint16_t* weight, uint64_t weight_stride,
                                                                              const uint16_t* residual, uint64_t residual_stride,
                                                                              uint64_t rows, uint64_t columns, uint64_t length,
                                                                              unsigned int* overflowed) {
    amd_rocm_base__zzprivate_grouped_sum_inputs(4u, out, out_stride, gate, values, values_stride, weight, weight_stride, residual,
                                                residual_stride, rows, columns, length, overflowed);
}

/* ⭐ THE EXACT GEMV FOR AN `x` WIDER THAN THE LANES HOLD — GLM's attention output is 16,384 columns, where the row
 *   kernels above stop at 8,192 and nn's generic body read the 27B's down at 47 GB/s. Built as the groups' sum: four
 *   rows a wave, `x` read from memory a block at a time and used for all four. Each row's sum is taken whole and then
 *   scaled, as nn's body does; only the order of the sum differs.
 * ⛳ AT 8 BITS nn's levels are staged in shared memory, the block waiting once before its first row, as the groups' sum
 *   does; at 4 bits there is nothing to stage, and no wait. `MEASURED` (test/src_gemv_27b_bench.cpp, MI50 card 1, four
 *   interleaved rounds): the levels read from memory a code at a time held Ministral 3 14B D8's down (5120 x 16384) to
 *   404.8 us, staged 150.6 — the groups' sum reads it in 155.7 — every output the same; staged at 4 bits as well, GLM's
 *   4-bit attention output went 72.2 -> 73.1 us. */
#define AMD_ROCM_BASE__ZZPRIVATE_WIDE_ROOM 512u     /* the levels' 256 halves */
template <bool LEVELS_STAGED>
static __device__ inline void amd_rocm_base__zzprivate_wide_rows(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                    const uint16_t* values, uint64_t rows, uint64_t cols, uint64_t d,
                                                                    unsigned int* overflowed) {
    const uint32_t RW = AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS;
    const uint16_t* table8 = nn_base__turboquant__levels(8u);
    if (LEVELS_STAGED) {
        extern __shared__ uint4 room[];
        uint16_t* staged = (uint16_t*)room;
        for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            staged[e] = table8[e];
        __syncthreads();
        table8 = staged;
    }
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t blocks = cols / 32u, row_bytes = cols * d / 8u;
    for (uint64_t r0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * RW; r0 < rows;
         r0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * RW) {
        float part[AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS];
        uint64_t rr[AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS];
#pragma unroll
        for (uint32_t a = 0u; a < RW; ++a) { part[a] = 0.0f; rr[a] = r0 + a < rows ? r0 + a : r0; }
        /* each wave starts a wave's width further along its rows than the one before, and wraps: where rows are a power of
         * two apart every wave reading the same columns reads the same memory channels */
        const uint64_t turn = (r0 / RW * AMD_ROCM_BASE__ZZPRIVATE_WAVE) % blocks;
#pragma unroll 1
        for (uint64_t j = lane; j < blocks; j += AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
            const uint64_t b = j + turn < blocks ? j + turn : j + turn - blocks;
            const uint4* xw = (const uint4*)(values + b * 32u);
            uint32_t xp[16];
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) amd_rocm_base__zzprivate_x8_order(xw[q], &xp[4u * q]);
            float sub[AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS];
            amd_rocm_base__zzprivate_block_rows((uint32_t)d, weights, row_bytes, rr, b, xp, low, high, table8, sub);
#pragma unroll
            for (uint32_t a = 0u; a < RW; ++a) part[a] += sub[a];
        }
#pragma unroll
        for (uint32_t a = 0u; a < RW; ++a) {
            float v = part[a];
            for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; off > 0u; off >>= 1) v += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(v, (int)off);
            const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)scales[rr[a] * 2ull] | ((uint32_t)scales[rr[a] * 2ull + 1ull] << 8)));
            if (lane == 0u && r0 + a < rows) out[r0 + a] = nn_base__half__from_float(v * scale, overflowed);
        }
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_wide_4(uint16_t* out, const uint8_t* weights,
                                                                                             const uint8_t* scales, const uint16_t* values,
                                                                                             uint64_t rows, uint64_t columns, uint64_t d,
                                                                                             unsigned int* overflowed) {
    amd_rocm_base__zzprivate_wide_rows<false>(out, weights, scales, values, rows, columns, d, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_wide_8(uint16_t* out, const uint8_t* weights,
                                                                                             const uint8_t* scales, const uint16_t* values,
                                                                                             uint64_t rows, uint64_t columns, uint64_t d,
                                                                                             unsigned int* overflowed) {
    amd_rocm_base__zzprivate_wide_rows<true>(out, weights, scales, values, rows, columns, d, overflowed);
}
/* ⭐ …A ROW A WAVE, WHERE ROWS ARE FEW — the kernel above's four rows a wave give a matrix of few wide rows few waves:
 *   Flash-Next's gated residual's down map, 384 rows of 10,240, ran as 24 blocks on a card of 60 compute units —
 *   `MEASURED` 33 µs, ~119 GB/s (rocprof, measurements/2026-11-01_flash_next_card_side_node03.md). Here a wave takes one
 *   row, so the card holds four times the waves. Each row is the kernel above's to the bit: its blocks to the same lanes
 *   from the same turn — its group of four's, as the kernel above turns them — each block's products as `block_rows`
 *   makes them for that row, added in the same order, the same butterfly and scale (`REASONED` so; `MEASURED` byte for
 *   byte in the door bench's dumps). */
template <bool LEVELS_STAGED>
static __device__ inline void amd_rocm_base__zzprivate_wide_row(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                   const uint16_t* values, uint64_t rows, uint64_t columns, uint64_t d,
                                                                   unsigned int* overflowed) {
    const uint16_t* table8 = nn_base__turboquant__levels(8u);
    if (LEVELS_STAGED) {
        extern __shared__ uint4 room[];
        uint16_t* staged = (uint16_t*)room;
        for (uint32_t e = (uint32_t)nn__silicon__lane(); e < 256u; e += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            staged[e] = table8[e];
        __syncthreads();
        table8 = staged;
    }
    uint32_t low[2], high[2];
    amd_rocm_base__zzpackage_tables(low, high);
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t blocks = columns / 32u, row_bytes = columns * d / 8u;
    for (uint64_t r = nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; r < rows;
         r += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
        float part = 0.0f;
        const uint64_t turn = (r / AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) % blocks;
#pragma unroll 1
        for (uint64_t j = lane; j < blocks; j += AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
            const uint64_t b = j + turn < blocks ? j + turn : j + turn - blocks;
            const uint4* xw = (const uint4*)(values + b * 32u);
            uint32_t xp[16];
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) amd_rocm_base__zzprivate_x8_order(xw[q], &xp[4u * q]);
            float s = 0.0f;
            if (d == 4u) {
                const uint64_t* cp = (const uint64_t*)(weights + r * row_bytes + b * 16u);
                const uint64_t c[2] = { cp[0], cp[1] };
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    uint32_t pairs[4];
                    amd_rocm_base__zzprivate_levels8(low, high, (uint32_t)(c[q / 2u] >> (32u * (q % 2u))), pairs);
#pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) s = amd_rocm_base__zzpackage_dot2(pairs[p], xp[4u * q + p], s);
                }
            } else {
                const uint64_t* cp = (const uint64_t*)(weights + r * row_bytes + b * 32u);
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint64_t cw = cp[q];
                    const uint32_t l0 = table8[cw & 0xFFu], l1 = table8[(cw >> 8) & 0xFFu], l2 = table8[(cw >> 16) & 0xFFu];
                    const uint32_t l3 = table8[(cw >> 24) & 0xFFu], l4 = table8[(cw >> 32) & 0xFFu], l5 = table8[(cw >> 40) & 0xFFu];
                    const uint32_t l6 = table8[(cw >> 48) & 0xFFu], l7 = table8[(cw >> 56) & 0xFFu];
                    s = amd_rocm_base__zzpackage_dot2(l0 | (l2 << 16), xp[4u * q + 0u], s);
                    s = amd_rocm_base__zzpackage_dot2(l4 | (l6 << 16), xp[4u * q + 1u], s);
                    s = amd_rocm_base__zzpackage_dot2(l1 | (l3 << 16), xp[4u * q + 2u], s);
                    s = amd_rocm_base__zzpackage_dot2(l5 | (l7 << 16), xp[4u * q + 3u], s);
                }
            }
            part += s;
        }
        float v = part;
        for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; off > 0u; off >>= 1) v += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(v, (int)off);
        const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
        if (lane == 0u) out[r] = nn_base__half__from_float(v * scale, overflowed);
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_wide_row_4(uint16_t* out, const uint8_t* weights,
                                                                                                 const uint8_t* scales, const uint16_t* values,
                                                                                                 uint64_t rows, uint64_t columns, uint64_t d,
                                                                                                 unsigned int* overflowed) {
    amd_rocm_base__zzprivate_wide_row<false>(out, weights, scales, values, rows, columns, d, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_wide_row_8(uint16_t* out, const uint8_t* weights,
                                                                                                 const uint8_t* scales, const uint16_t* values,
                                                                                                 uint64_t rows, uint64_t columns, uint64_t d,
                                                                                                 unsigned int* overflowed) {
    amd_rocm_base__zzprivate_wide_row<true>(out, weights, scales, values, rows, columns, d, overflowed);
}

/* Whether the wide kernel takes the call, and its launch if so: 4 or 8 bits, whole blocks, rows 8-byte aligned, `x`
 * 16-byte aligned, and the rows and scales it names present — four rows a wave, or a row a wave where four leave the card
 * short of blocks and a row each still fits it at once. */
static bool amd_rocm_base__zzprivate_wide_gemv(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                  uint64_t scales_room, const uint16_t* values, uint64_t d, uint64_t rows, uint64_t columns,
                                                  unsigned int* overflowed) {
    if ((d != 4u && d != 8u) || columns == 0u || columns % 32u != 0u || ((uint64_t)(uintptr_t)weights) % 8u != 0u
        || ((uint64_t)(uintptr_t)values) % 16u != 0u || rows > weights_room / (columns * d / 8u) || rows > scales_room / 2u)
        return false;
    const void* kernel = d == 8u ? (const void*)amd_rocm_base__zzprivate_wide_8 : (const void*)amd_rocm_base__zzprivate_wide_4;
    const size_t room = d == 8u ? AMD_ROCM_BASE__ZZPRIVATE_WIDE_ROOM : 0u;
    const uint64_t fours = (rows + AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_SUM_ROWS;
    const uint32_t most = amd_rocm_base__zzpackage_resident(kernel, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, room);
    const uint64_t ones = (rows + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;   /* a row a wave's blocks */
    if ((fours + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS < most && ones <= most) {
        const void* one = d == 8u ? (const void*)amd_rocm_base__zzprivate_wide_row_8 : (const void*)amd_rocm_base__zzprivate_wide_row_4;
        void* args[] = { &out, &weights, &scales, &values, &rows, &columns, &d, &overflowed };
        amd_rocm_base__zzprivate_launch_room(one, (uint32_t)(ones == 0u ? 1u : ones), args, room);
        return true;
    }
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, fours, room);
    void* args[] = { &out, &weights, &scales, &values, &rows, &columns, &d, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
    return true;
}

/* ── ⭐ THE 4-BIT CODES AS int8 LEVELS — a word of codes at a time, for A's GEMVs below ─────────────────────────────── */
/* Four codes, a byte each, as their four int8 levels: a code's low three bits pick a byte of one pair of `lev`'s registers
 *   or the other (`v_perm_b32`), its top bit which pair — a mask made by a shift and a subtraction, where `levels4`
 *   multiplies (a quarter-rate instruction on gfx906). */
static __device__ inline uint32_t amd_rocm_base__zzprivate_levels_bytes(const uint32_t* lev, uint32_t v) {
    const uint32_t pick = v & 0x07070707u, top = v & 0x08080808u;
    const uint32_t mask = (top << 5) - (top >> 3);                  /* 0xFF in each byte whose code is 8 or more */
    const uint32_t low = __builtin_amdgcn_perm(lev[1], lev[0], pick), high = __builtin_amdgcn_perm(lev[3], lev[2], pick);
    return (low & ~mask) | (high & mask);
}

/* ══ ⭐⭐ A WAVE'S UNIT OF ROWS AS ONE LIST OF ITEMS — the shape A's downs take where their groups do not fit side by side ═══
 * The block finds its vectors' largest magnitudes and stages them once in shared memory — no launch of its own; a wave
 * takes a unit of `ITEMS_ROWS` rows, their blocks of 32 columns one list over its lanes, so no lane decodes a block it does
 * not use, each lane asking for all its items' codes at once. */
#define AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS 4u
#define AMD_ROCM_BASE__ZZPRIVATE_ITEMS_MOST 8u      /* a lane's items a unit at the most: rows · blocks ≤ 512, 4,096 columns */
/* The largest magnitude, as a half's bits less its sign, of `n` vectors of `columns` at `values`, each into `largest[i]`:
 *   the block's threads over the columns, each wave's by shuffles, the waves' through shared memory. */
static __device__ inline void amd_rocm_base__zzprivate_largest_magnitudes(const uint16_t* values, uint64_t n, uint64_t columns, uint32_t* largest,
                                                                          uint32_t* by_wave) {
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE, wave = t / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    for (uint64_t i = 0u; i < n; ++i) {
        uint32_t mx = 0u;
        for (uint64_t c = t; c < columns; c += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
            const uint32_t m = (uint32_t)values[i * columns + c] & 0x7FFFu;
            if (m > mx && m < 0x7C00u) mx = m;
        }
        for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; off > 0u; off >>= 1) {
            const uint32_t o = (uint32_t)AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR((int)mx, (int)off);
            mx = o > mx ? o : mx;
        }
        if (lane == 0u) by_wave[i * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave] = mx;
    }
    __syncthreads();
    for (uint64_t i = 0u; i < n; ++i) {
        uint32_t mx = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < AMD_ROCM_BASE__ZZPRIVATE_ROWS; ++w) mx = by_wave[i * AMD_ROCM_BASE__ZZPRIVATE_ROWS + w] > mx ? by_wave[i * AMD_ROCM_BASE__ZZPRIVATE_ROWS + w] : mx;
        largest[i] = mx;
    }
}
/* ⛳ A LANE'S ITEMS ARE THE SAME IN EVERY UNIT: item `t` of lane `l` is `l + 64·t` of the unit's `RU · blocks`, its row
 *   `k[t]` and block `b[t]` — found once a launch, not a division an item a unit. */
template <uint32_t ITEMS>
static __device__ inline void amd_rocm_base__zzprivate_unit_items(uint32_t* k, uint32_t* b, uint32_t blocks, uint32_t items, uint32_t lane) {
#pragma unroll
    for (uint32_t t = 0u; t < ITEMS; ++t) {
        const uint32_t it = lane + t * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        k[t] = it < items ? it / blocks : 0xFFFFFFFFu;
        b[t] = it < items ? it - (it / blocks) * blocks : 0u;
    }
}
/* A unit's codes: each item's block of its row (`row[k]`), asked for all at once. */
template <uint32_t RU, uint32_t ITEMS>
static __device__ inline void amd_rocm_base__zzprivate_unit_codes(uint64_t* c0, uint64_t* c1, amd_rocm_base__global_byte* const* row,
                                                                  const uint32_t* k, const uint32_t* b) {
#pragma unroll
    for (uint32_t t = 0u; t < ITEMS; ++t) {
        c0[t] = 0u; c1[t] = 0u;
        if (k[t] < RU) {
            amd_rocm_base__global_byte* r = row[0];
#pragma unroll
            for (uint32_t a = 1u; a < RU; ++a) r = k[t] == a ? row[a] : r;
            amd_rocm_base__global_word* at = (amd_rocm_base__global_word*)(r + (uint64_t)b[t] * 16u);
            c0[t] = at[0]; c1[t] = at[1];
        }
    }
}
/* Every group at 4 bits, its codes on 8 bytes, `columns` whole blocks of 32 with a unit's items within a lane's eight, and
 *   `inputs` vectors staged as int8 within 16 KB: their room in bytes, a byte a column, or 0 where the call is nn's generic
 *   body's. */
static inline size_t amd_rocm_base__zzprivate_groups_int8_room(const nn__matrix_groups* gate, uint64_t columns, uint64_t inputs) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % 32u != 0u
     || AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS * (columns / 32u) > AMD_ROCM_BASE__ZZPRIVATE_ITEMS_MOST * AMD_ROCM_BASE__ZZPRIVATE_WAVE) return 0u;
    for (uint64_t i = 0u; i < gate->count; ++i)
        if (gate->d[i] != 4u || gate->codes[i] % 8u != 0u || gate->rows[i] == 0u) return 0u;
    const uint64_t room = inputs * columns;
    return room <= 16384u ? (size_t)room : 0u;
}

/* ══ ⭐⭐ THE GROUPED GEMVS IN int8 WITH ONE SCALE A VECTOR — nn's A doors (`…_int8_tq4_…`) (NN-272's variant A, a prototype) ═══════
 * The int8 gemv's arithmetic with the whole vector its block: a vector staged once as int8 (8 columns two words, the even
 * columns' and the odd ones'), a block's 32 codes' int8 levels (`levels_bytes`) against it in two `v_dot4` a word, a row's
 * integer an int32 (nn's bound: 133,143 columns), summed across the wave. The gates and ups take the exact units kernel's
 * shape (`groups_units_int8`, below); the downs their groups side by side, or the unit's items above where those do not
 * fit. Every row's integer is nn's, its answer nn's function of it. */
static __device__ inline uint2 amd_rocm_base__zzprivate_stage_int8_vector(const uint16_t* at, float inverse) {
    uint32_t w[2] = { 0u, 0u };
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c)
        w[c & 1u] |= ((uint32_t)(uint8_t)(int8_t)nn_base__expert__int8_vector_quantise(at[c], inverse)) << (8u * (c >> 1));
    return make_uint2(w[0], w[1]);
}
static __device__ inline int32_t amd_rocm_base__zzprivate_block_int8_vector(uint64_t c0, uint64_t c1, const uint32_t* lev, const uint4* xb) {
    const uint32_t w[4] = { (uint32_t)c0, (uint32_t)(c0 >> 32), (uint32_t)c1, (uint32_t)(c1 >> 32) };
    const uint4 x01 = xb[0], x23 = xb[1];
    const uint32_t xe[4] = { x01.x, x01.z, x23.x, x23.z }, xo[4] = { x01.y, x01.w, x23.y, x23.w };
    int32_t acc = 0;
#pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        acc = amd_rocm_base__zzpackage_dot4(amd_rocm_base__zzprivate_levels_bytes(lev, w[g] & 0x0F0F0F0Fu), xe[g], acc);
        acc = amd_rocm_base__zzpackage_dot4(amd_rocm_base__zzprivate_levels_bytes(lev, (w[g] >> 4) & 0x0F0F0F0Fu), xo[g], acc);
    }
    return acc;
}
template <uint32_t RU, uint32_t ITEMS>
static __device__ inline void amd_rocm_base__zzprivate_compute_int8_vector(int32_t* part, const uint64_t* c0, const uint64_t* c1, const uint32_t* k,
                                                                            const uint32_t* b, const uint4* xs, const uint32_t* lev) {
#pragma unroll
    for (uint32_t a = 0u; a < RU; ++a) part[a] = 0;
#pragma unroll
    for (uint32_t t = 0u; t < ITEMS; ++t) {
        if (k[t] >= RU) continue;
        const int32_t v = amd_rocm_base__zzprivate_block_int8_vector(c0[t], c1[t], lev, xs + 2u * b[t]);
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) part[a] += k[t] == a ? v : 0;
    }
}
/* The wave's sums of a lane's `RU` int32s (each a row's, under 2^31 whole): each step halves the rows a lane holds, the
 *   lanes `m` apart exchanging the halves they give up, then the butterfly over a slice of `WAVE / RU` lanes — lane `l`
 *   answers row `l / (WAVE / RU)`'s, every lane of the slice the same integer. */
template <uint32_t RU>
static __device__ inline int32_t amd_rocm_base__zzprivate_sums_int32(int32_t* v, uint32_t lane) {
    static_assert(RU == 1u || RU == 2u || RU == 4u || RU == 8u, "the exchanges are written for 1, 2, 4 or 8 rows");
#pragma unroll
    for (uint32_t h = RU / 2u, m = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; h >= 1u; h /= 2u, m /= 2u) {
        const bool up = (lane & m) != 0u;
#pragma unroll
        for (uint32_t a = 0u; a < h; ++a) {
            const int32_t give = up ? v[a] : v[a + h], keep = up ? v[a + h] : v[a];
            v[a] = keep + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give, (int)m);
        }
    }
#pragma unroll
    for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / RU / 2u; off > 0u; off >>= 1) v[0] += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(v[0], (int)off);
    return v[0];
}
/* The downs weighted and summed — each pick's value onto a sum from 0, one fused multiply-add with its weight in the
 *   groups' order, then the residual, as nn's body — or, `APART`, each pick's value into its own slot of `products` (the
 *   hand's place `out_at[i]`) and its weight beside the `slots` slots, nn's products door. */
template <uint32_t ITEMS, bool APART>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_sum_int8_vector(uint16_t* out, float* products, nn__matrix_groups gate,
                                                                                                             const uint16_t* values, const uint16_t* weight,
                                                                                                             const uint16_t* residual, uint64_t slots, uint64_t rows,
                                                                                                             uint64_t columns, unsigned int* overflowed) {
    extern __shared__ uint4 room[];
    __shared__ uint32_t by_wave[NN__MATRIX_GROUPS__MAX * AMD_ROCM_BASE__ZZPRIVATE_ROWS];
    const uint32_t RU = AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS, WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t blocks = (uint32_t)(columns / 32u), t = (uint32_t)nn__silicon__lane(), lane = t % WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / WAVE));
    uint32_t largest[NN__MATRIX_GROUPS__MAX];
    amd_rocm_base__zzprivate_largest_magnitudes(values, gate.count, columns, largest, by_wave);
    float m[NN__MATRIX_GROUPS__MAX], inverse[NN__MATRIX_GROUPS__MAX];
    for (uint64_t i = 0u; i < gate.count; ++i) { m[i] = nn_base__expert__int8_vector_largest(largest[i]); inverse[i] = nn_base__expert__int8_vector_inverse(m[i]); }
    const uint64_t per = columns / 8u;                                   /* a vector's uint2s; a block's uint4s are per / 8 */
    uint2* staged = (uint2*)room;
    for (uint64_t g = t; g < gate.count * per; g += AMD_ROCM_BASE__ZZPRIVATE_ROWS * WAVE)
        staged[g] = amd_rocm_base__zzprivate_stage_int8_vector(values + 8u * g, inverse[g / per]);
    __syncthreads();
    uint32_t lev[4];
    amd_rocm_base__zzpackage_levels_int8(lev);
    const uint32_t slice = WAVE / RU, mine = lane / slice;
    if (APART && nn__silicon__block() == 0u && t == 0u)
        for (uint64_t i = 0u; i < gate.count; ++i) products[slots * rows + gate.out_at[i]] = nn__silicon__half_to_float(weight[gate.out_at[i]]);
    uint32_t k[ITEMS], b[ITEMS];
    amd_rocm_base__zzprivate_unit_items<ITEMS>(k, b, blocks, RU * blocks, lane);
    for (uint64_t r0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * RU; r0 < rows;
         r0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * RU) {
        const uint64_t me = r0 + mine < rows ? r0 + mine : rows - 1u;
        uint64_t at[AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS];
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) at[a] = (r0 + a < rows ? r0 + a : rows - 1u) * (columns / 2u);
        amd_rocm_base__global_byte* row[AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS];
        uint64_t c0[ITEMS], c1[ITEMS], n0[ITEMS], n1[ITEMS];
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) row[a] = amd_rocm_base__zzprivate_global(gate.codes[0]) + at[a];
        amd_rocm_base__zzprivate_unit_codes<AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS, ITEMS>(c0, c1, row, k, b);
        float acc = 0.0f;
        for (uint64_t i = 0u; i < gate.count; ++i) {
            if (i + 1u < gate.count) {
#pragma unroll
                for (uint32_t a = 0u; a < RU; ++a) row[a] = amd_rocm_base__zzprivate_global(gate.codes[i + 1u]) + at[a];
                amd_rocm_base__zzprivate_unit_codes<AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS, ITEMS>(n0, n1, row, k, b);
            }
            int32_t part[AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS];
            amd_rocm_base__zzprivate_compute_int8_vector<AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS, ITEMS>(part, c0, c1, k, b, room + i * (per / 2u), lev);
            const int32_t sum = amd_rocm_base__zzprivate_sums_int32<AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS>(part, lane);
            const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
            const uint16_t scale = (uint16_t)((uint32_t)lut[me * 2ull] | ((uint32_t)lut[me * 2ull + 1ull] << 8));
            const float value = nn_base__expert__int8_vector_value(sum, m[i], scale);
            if (APART) {
                if (lane % slice == 0u && r0 + mine < rows) products[gate.out_at[i] * rows + r0 + mine] = value;
            } else {
                acc = nn_base__float__multiply_add(value, nn__silicon__half_to_float(weight[gate.out_at[i]]), acc);
            }
#pragma unroll
            for (uint32_t t2 = 0u; t2 < ITEMS; ++t2) { c0[t2] = n0[t2]; c1[t2] = n1[t2]; }
        }
        if (!APART && lane % slice == 0u && r0 + mine < rows)
            out[r0 + mine] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(residual[r0 + mine]), acc), overflowed);
    }
}
/* ⛳ THE VECTORS' LARGEST AND THEIR STAGING FROM ONE READ: each thread loads its runs of eight values — run `g` of the vectors
 *   laid end to end is thread `g % threads`' — all of them at once, and keeps them; each vector's largest magnitude among
 *   them (a half's bits less its sign, infinities and NaNs left out, as `largest_magnitudes` takes it), the waves' through
 *   shared memory; then the runs staged as int8 from what the thread holds, as `stage_int8_vector` stages them. Two waits
 *   and the values read once, where `largest_magnitudes` reads the vectors one after another, a reduction each, and the staging
 *   reads them again — eight rounds of the memory's latency before the first row for the downs' eight picks. `m[i]` each
 *   vector's largest as a float, the bytes staged `largest_magnitudes`'s and `stage_int8_vector`'s.
 *   `RUNS` a thread's runs at the most and `GROUPS` the vectors at the most, each kernel's own: the side-by-side kernel's
 *   `GROUPS` groups of `LANES` lanes with `ITEMS` blocks a lane hold `GROUPS · LANES · ITEMS` blocks — 4 · `ITEMS` runs a
 *   lane of the wave, `ITEMS` runs a thread of the block — so its `ITEMS` runs a thread stage every vector it is given; the
 *   units kernel's one vector of `HELD` blocks a lane, and its rest, is `HELD` runs a thread and one more. Only those runs'
 *   values are held in registers. */
template <uint32_t RUNS, uint32_t GROUPS>
static __device__ inline void amd_rocm_base__zzprivate_stage_vectors_int8(const uint16_t* values, uint64_t n, uint64_t columns, uint32_t* by_wave,
                                                                         uint2* staged, float* m) {
    const uint32_t THREADS = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE, wave = t / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t per = columns / 8u, total = n * per;
    uint32_t held[RUNS][4], vector[RUNS];
#pragma unroll
    for (uint32_t k = 0u; k < RUNS; ++k) {
        const uint64_t g = t + (uint64_t)k * THREADS, at = g < total ? g : 0u;
        vector[k] = (uint32_t)(at / per);
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) held[k][c] = (uint32_t)values[8u * at + 2u * c] | ((uint32_t)values[8u * at + 2u * c + 1u] << 16);
    }
    uint32_t mx[GROUPS];
#pragma unroll
    for (uint32_t i = 0u; i < GROUPS; ++i) mx[i] = 0u;
#pragma unroll
    for (uint32_t k = 0u; k < RUNS; ++k) {
        if (t + (uint64_t)k * THREADS >= total) continue;
        uint32_t most = 0u;
#pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
            const uint32_t v = (held[k][c / 2u] >> (16u * (c & 1u))) & 0x7FFFu;
            if (v > most && v < 0x7C00u) most = v;
        }
#pragma unroll
        for (uint32_t i = 0u; i < GROUPS; ++i) if (i == vector[k] && most > mx[i]) mx[i] = most;
    }
#pragma unroll
    for (uint32_t i = 0u; i < GROUPS; ++i) {
        if (i >= n) break;
#pragma unroll
        for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; off > 0u; off >>= 1) {
            const uint32_t o = (uint32_t)AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR((int)mx[i], (int)off);
            mx[i] = o > mx[i] ? o : mx[i];
        }
        if (lane == 0u) by_wave[i * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave] = mx[i];
    }
    __syncthreads();
    float inverse[GROUPS];
#pragma unroll
    for (uint32_t i = 0u; i < GROUPS; ++i) {
        uint32_t most = 0u;
        if (i < n) {
#pragma unroll
            for (uint32_t w = 0u; w < AMD_ROCM_BASE__ZZPRIVATE_ROWS; ++w)
                most = by_wave[i * AMD_ROCM_BASE__ZZPRIVATE_ROWS + w] > most ? by_wave[i * AMD_ROCM_BASE__ZZPRIVATE_ROWS + w] : most;
        }
        m[i] = nn_base__expert__int8_vector_largest(most);
        inverse[i] = nn_base__expert__int8_vector_inverse(m[i]);
    }
#pragma unroll
    for (uint32_t k = 0u; k < RUNS; ++k) {
        const uint64_t g = t + (uint64_t)k * THREADS;
        if (g >= total) continue;
        float inv = inverse[0];
#pragma unroll
        for (uint32_t i = 1u; i < GROUPS; ++i) if (i == vector[k]) inv = inverse[i];
        uint32_t w[2] = { 0u, 0u };
#pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
            const uint16_t v = (uint16_t)(held[k][c / 2u] >> (16u * (c & 1u)));
            w[c & 1u] |= ((uint32_t)(uint8_t)(int8_t)nn_base__expert__int8_vector_quantise(v, inv)) << (8u * (c >> 1));
        }
        staged[g] = make_uint2(w[0], w[1]);
    }
    __syncthreads();
}
/* ⭐ THE GATES AND UPS IN A, IN THE UNITS KERNEL'S SHAPE (▶ `groups_units` and `groups_pooled`): the vector staged once as
 *   int8 (`stage_vectors_int8`), then each lane's blocks of it held in registers for every unit — block `lane + 64 · k` of
 *   a row, `HELD` of them, and, where a row is 64 blocks and `REST` more, block `64 + lane % REST` of the unit's row
 *   `lane / REST`, the pooled kernel's rest. A block past the row's end is held as zeros, so its products add nothing and
 *   its codes (the row's first) are loaded like any other. A wave takes a unit of `RU` rows of one group — which unit, its
 *   group and where its codes are come from the wave's index, as scalar values — asks for all of its codes at once, and
 *   sums each row's integer across the wave (`sums_int32`: lane `l` then holds row `l / (64 / RU)`'s); a rest's integer is
 *   summed over its `REST` lanes, `64 / RU` of them, which are that same row's lanes. A row's integer is all its blocks'
 *   products, the same in any order, and its answer nn's function of it (`int8_vector_value`): every answer is nn's. */
template <uint32_t HELD, uint32_t RU, uint32_t REST>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_units_int8(uint16_t* out, nn__matrix_groups gate,
                                                                                                        const uint16_t* values, uint64_t columns,
                                                                                                        unsigned int* overflowed) {
    constexpr uint32_t WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    static_assert(REST == 0u || (HELD == 1u && RU * REST == WAVE), "a rest is pooled over the unit's rows, a row's first 64 blocks a lane one");
    extern __shared__ uint4 room[];
    __shared__ uint32_t by_wave[AMD_ROCM_BASE__ZZPRIVATE_ROWS];
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / WAVE));
    float largest[1];
    amd_rocm_base__zzprivate_stage_vectors_int8<HELD + (REST != 0u ? 1u : 0u), 1u>(values, 1u, columns, by_wave, (uint2*)room, largest);
    const uint64_t blocks = columns / 32u, row_bytes = columns / 2u;
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);
    uint32_t at[HELD];
    uint4 x[HELD][2];                                                    /* a block's 32 values, the even columns' and the odd's */
#pragma unroll
    for (uint32_t k = 0u; k < HELD; ++k) {
        const uint64_t b = lane + (uint64_t)k * WAVE;
        const bool real = b < blocks;
        at[k] = real ? (uint32_t)b : 0u;
        x[k][0] = real ? room[2u * b] : none;
        x[k][1] = real ? room[2u * b + 1u] : none;
    }
    const uint32_t rest_row = REST != 0u ? lane / REST : 0u, rest_block = WAVE + (REST != 0u ? lane % REST : 0u);
    uint4 rest_x[2] = { none, none };
    if (REST != 0u) { rest_x[0] = room[2u * rest_block]; rest_x[1] = room[2u * rest_block + 1u]; }
    uint32_t lev[4];
    amd_rocm_base__zzpackage_levels_int8(lev);
    const uint32_t slice = WAVE / RU, mine = lane / slice;               /* the row whose answer this lane writes */
    /* the units of each group in turn, the last of a group's holding what is left of it; a wave's units rise, so the group
     * it is in only ever moves forward */
    uint64_t i = 0u, first = 0u, units = (gate.rows[0] + RU - 1u) / RU;
    for (uint64_t u = nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; ; u += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
        while (u >= first + units && i < gate.count) {
            first += units;
            ++i;
            units = i < gate.count ? (gate.rows[i] + RU - 1u) / RU : 0u;
        }
        if (i >= gate.count) break;
        amd_rocm_base__global_byte* codes = amd_rocm_base__zzprivate_global(gate.codes[i]);
        amd_rocm_base__global_byte* lut = amd_rocm_base__zzprivate_global(gate.luts[i]);
        const uint64_t rows = gate.rows[i], r0 = (u - first) * RU, written = r0 + mine < rows ? r0 + mine : rows - 1u;
        uint64_t row_codes[RU][HELD][2], rest_codes[2] = { 0u, 0u };     /* 16 bytes a block */
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) {
            amd_rocm_base__global_byte* row = codes + (r0 + a < rows ? r0 + a : rows - 1u) * row_bytes;
#pragma unroll
            for (uint32_t k = 0u; k < HELD; ++k) {
                const amd_rocm_base__global_word* c = (const amd_rocm_base__global_word*)(row + (uint64_t)at[k] * 16u);
                row_codes[a][k][0] = c[0]; row_codes[a][k][1] = c[1];
            }
        }
        if (REST != 0u) {
            const amd_rocm_base__global_word* c = (const amd_rocm_base__global_word*)(codes + (r0 + rest_row < rows ? r0 + rest_row : rows - 1u) * row_bytes
                                                                                      + (uint64_t)rest_block * 16u);
            rest_codes[0] = c[0]; rest_codes[1] = c[1];
        }
        const uint32_t scale_low = lut[written * 2ull], scale_high = lut[written * 2ull + 1ull];
        __builtin_amdgcn_sched_barrier(0);                                /* the scale's loads stay with the codes' */
        int32_t part[RU];
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) {
            part[a] = 0;
#pragma unroll
            for (uint32_t k = 0u; k < HELD; ++k) part[a] += amd_rocm_base__zzprivate_block_int8_vector(row_codes[a][k][0], row_codes[a][k][1], lev, x[k]);
        }
        int32_t sum = amd_rocm_base__zzprivate_sums_int32<RU>(part, lane);
        if (REST != 0u) {
            int32_t rest = amd_rocm_base__zzprivate_block_int8_vector(rest_codes[0], rest_codes[1], lev, rest_x);
#pragma unroll
            for (uint32_t off = REST / 2u; off > 0u; off >>= 1) rest += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(rest, (int)off);
            sum += rest;
        }
        if (lane % slice == 0u && r0 + mine < rows)
            out[gate.out_at[i] + r0 + mine] = nn_base__half__from_float(nn_base__expert__int8_vector_value(sum, largest[0], (uint16_t)(scale_low | (scale_high << 8))),
                                                                         overflowed);
    }
}
/* The units kernel in A for a call — every group at 4 bits, its codes on 8 bytes, a row whole blocks of 32 within 8,192
 *   columns: a row of 64 blocks and 8, 16 or 32 more pooled as the exact kernel pools them, else `HELD` blocks a lane, four
 *   rows a unit up to two and two rows past them — or 0, where the call is nn's generic body's; `rows` a unit's rows. */
static inline const void* amd_rocm_base__zzprivate_units_int8_kernel(const nn__matrix_groups* gate, uint64_t columns, uint64_t* rows) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % 32u != 0u
     || columns > 32u * AMD_ROCM_BASE__ZZPRIVATE_WAVE * 4u) return 0;
    for (uint64_t i = 0u; i < gate->count; ++i)
        if (gate->d[i] != 4u || gate->codes[i] % 8u != 0u || gate->rows[i] == 0u) return 0;
    const uint64_t rest = amd_rocm_base__zzprivate_pooled_rest(*gate, columns);
    const uint64_t held = (columns / 32u + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    *rows = rest != 0u ? AMD_ROCM_BASE__ZZPRIVATE_WAVE / rest : held <= 2u ? 4u : 2u;
    return rest == 8u  ? (const void*)amd_rocm_base__zzprivate_groups_units_int8<1u, 8u, 8u>
         : rest == 16u ? (const void*)amd_rocm_base__zzprivate_groups_units_int8<1u, 4u, 16u>
         : rest == 32u ? (const void*)amd_rocm_base__zzprivate_groups_units_int8<1u, 2u, 32u>
         : held == 1u  ? (const void*)amd_rocm_base__zzprivate_groups_units_int8<1u, 4u, 0u>
         : held == 2u  ? (const void*)amd_rocm_base__zzprivate_groups_units_int8<2u, 4u, 0u>
         : held == 3u  ? (const void*)amd_rocm_base__zzprivate_groups_units_int8<3u, 2u, 0u>
         :               (const void*)amd_rocm_base__zzprivate_groups_units_int8<4u, 2u, 0u>;
}
/* ⭐ THE DOWNS IN A, THE GROUPS SIDE BY SIDE: a wave's lanes are split among the groups, `LANES` a group — lane `l` group
 *   `l / LANES`, its blocks of 32 columns `l % LANES`, `l % LANES + LANES`, … — over four rows at a time, so every group's
 *   codes for a row are asked for at once, as the exact kernel spreads its (group, block) pairs over the wave. A group's
 *   integer for a row is its lanes' partials added in log2(`LANES`) shuffles (the integer is the same in any order); each
 *   lane turns its group's integer into the value, and each row's values are gathered into one lane a group at a time
 *   and added in the groups' order from 0, one fused multiply-add with the group's weight, as nn's body: the bytes are
 *   nn's. `ITEMS` blocks a lane at the most, those past the row's end left out. */
#define AMD_ROCM_BASE__ZZPRIVATE_SPREAD_ROWS 4u     /* rows a wave step */
template <uint32_t LANES, uint32_t ITEMS, bool APART>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_sum_int8_vector_spread(uint16_t* out, float* products, nn__matrix_groups gate,
                                                                                                                    const uint16_t* values, const uint16_t* weight,
                                                                                                                    const uint16_t* residual, uint64_t slots, uint64_t rows,
                                                                                                                    uint64_t columns, unsigned int* overflowed) {
    extern __shared__ uint4 room[];
    __shared__ uint32_t by_wave[NN__MATRIX_GROUPS__MAX * AMD_ROCM_BASE__ZZPRIVATE_ROWS];
    const uint32_t WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE, RW = AMD_ROCM_BASE__ZZPRIVATE_SPREAD_ROWS, GROUPS = AMD_ROCM_BASE__ZZPRIVATE_WAVE / LANES;
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / WAVE));
    float m[GROUPS];
    amd_rocm_base__zzprivate_stage_vectors_int8<ITEMS, GROUPS>(values, gate.count, columns, by_wave, (uint2*)room, m);
    const uint64_t per = columns / 8u;
    uint32_t lev[4];
    amd_rocm_base__zzpackage_levels_int8(lev);
    /* the lane's group, chosen from the arguments by comparison: a lane past the last group reads the first's, unused */
    const uint32_t group = lane / LANES, first = lane % LANES;
    float group_largest = m[0];
    uint64_t group_codes = gate.codes[0], group_luts = gate.luts[0], group_out_at = gate.out_at[0];
#pragma unroll
    for (uint32_t i = 0u; i < GROUPS && i < NN__MATRIX_GROUPS__MAX; ++i)
        if (i == group && i < gate.count) { group_largest = m[i]; group_codes = gate.codes[i]; group_luts = gate.luts[i]; group_out_at = gate.out_at[i]; }
    if (APART && nn__silicon__block() == 0u && t == 0u)
        for (uint64_t i = 0u; i < gate.count; ++i) products[slots * rows + gate.out_at[i]] = nn__silicon__half_to_float(weight[gate.out_at[i]]);
    const uint32_t staged_group = group < gate.count ? group : 0u;
    const uint4* xs = room + staged_group * (per / 2u);
    const uint64_t row_bytes = columns / 2u, blocks = columns / 32u;
    const uint8_t* scales = (const uint8_t*)(uintptr_t)group_luts;
    uint32_t at_block[ITEMS];
    bool on[ITEMS];
#pragma unroll
    for (uint32_t j = 0u; j < ITEMS; ++j) { on[j] = first + LANES * j < blocks; at_block[j] = on[j] ? first + LANES * j : 0u; }
    for (uint64_t r0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * RW; r0 < rows;
         r0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * RW) {
        int32_t sum[RW];
        uint16_t scale[RW];
#pragma unroll
        for (uint32_t a = 0u; a < RW; ++a) {
            const uint64_t r = r0 + a < rows ? r0 + a : rows - 1u;
            scale[a] = (uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8));
            sum[a] = 0;
        }
#pragma unroll
        for (uint32_t j = 0u; j < ITEMS; ++j) {
#pragma unroll
            for (uint32_t a = 0u; a < RW; ++a) {
                const uint64_t r = r0 + a < rows ? r0 + a : rows - 1u;
                const amd_rocm_base__global_word* at = (const amd_rocm_base__global_word*)(amd_rocm_base__zzprivate_global(group_codes) + r * row_bytes);
                const int32_t v = amd_rocm_base__zzprivate_block_int8_vector(at[2u * at_block[j]], at[2u * at_block[j] + 1u], lev, xs + 2u * at_block[j]);
                if (on[j]) sum[a] += v;
            }
        }
        float value[RW];
#pragma unroll
        for (uint32_t a = 0u; a < RW; ++a) {
#pragma unroll
            for (uint32_t s = LANES / 2u; s > 0u; s >>= 1) sum[a] += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(sum[a], (int)s);
            value[a] = nn_base__expert__int8_vector_value(sum[a], group_largest, scale[a]);
        }
        if (APART) {
            if (first == 0u && group < gate.count) {
#pragma unroll
                for (uint32_t a = 0u; a < RW; ++a) if (r0 + a < rows) products[group_out_at * rows + r0 + a] = value[a];
            }
        } else {
            /* every lane of a group holds its group's values after the butterfly, so a group's lane `first` gives row
             *   `first`'s, and the first group's lanes `0 … RW - 1` each gather their row's values, a group's lane
             *   `first` at a time, and add them in the groups' order, each one fused multiply-add with its weight */
            const uint32_t row = first < RW ? first : 0u;
            float row_value = value[0];
#pragma unroll
            for (uint32_t a = 1u; a < RW; ++a) if (row == a) row_value = value[a];
            float acc = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < GROUPS; ++i)
                if (i < gate.count)
                    acc = nn_base__float__multiply_add(__int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(row_value), (int)(i * LANES + row))),
                                                       nn__silicon__half_to_float(weight[gate.out_at[i]]), acc);
            if (group == 0u && first < RW && r0 + first < rows)
                out[r0 + first] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(residual[r0 + first]), acc), overflowed);
        }
    }
}
/* The side-by-side kernel for `count` groups — a group's lanes the wave over the groups' count rounded up to a power of two,
 *   4, 8 or 16 of them — where a lane's blocks fit the kept counts (a row of at most 64 blocks, 2,048 columns), else 0. */
static inline const void* amd_rocm_base__zzprivate_int8_vector_spread_kernel(uint64_t columns, uint64_t count, bool apart) {
    uint64_t round = 1u;
    while (round < count) round *= 2u;
    const uint64_t lanes = AMD_ROCM_BASE__ZZPRIVATE_WAVE / round, blocks = columns / 32u, items = lanes == 0u ? 0u : (blocks + lanes - 1u) / lanes;
    if (blocks == 0u || columns % 32u != 0u || blocks > 64u) return 0;
#define AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(L, N) \
    if (lanes == L && items <= N) return apart ? (const void*)amd_rocm_base__zzprivate_groups_sum_int8_vector_spread<L, N, true> \
                                               : (const void*)amd_rocm_base__zzprivate_groups_sum_int8_vector_spread<L, N, false>;
    AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(4u, 1u) AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(4u, 2u) AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(4u, 3u)
    AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(4u, 4u) AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(4u, 6u) AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(4u, 8u)
    AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(4u, 9u) AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(4u, 12u) AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(4u, 16u)
    AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(8u, 1u) AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(8u, 2u) AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(8u, 3u)
    AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(8u, 5u) AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(8u, 8u)
    AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(16u, 1u) AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(16u, 2u) AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(16u, 3u)
    AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK(16u, 4u)
#undef AMD_ROCM_BASE__ZZPRIVATE_SPREAD_PICK
    return 0;
}
/* The downs' kernel over a unit's items, for a call the side-by-side kernel does not take: `ITEMS` a lane's items. */
static inline const void* amd_rocm_base__zzprivate_int8_vector_kernel(uint64_t columns, bool apart) {
    const uint64_t items = (AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS * (columns / 32u) + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
#define AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(N) \
    if (items <= N) return apart ? (const void*)amd_rocm_base__zzprivate_groups_sum_int8_vector<N, true> \
                                 : (const void*)amd_rocm_base__zzprivate_groups_sum_int8_vector<N, false>;
    AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(1u) AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(2u) AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(3u)
    AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(4u) AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(5u) AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(6u)
    AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(8u)
#undef AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK
    return 0;
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                            uint64_t columns, unsigned int* overflowed) {
    uint64_t rows = 0u;
    const void* kernel = amd_rocm_base__zzprivate_units_int8_kernel(&gate, columns, &rows);
    if (kernel == 0 || ((uint64_t)(uintptr_t)values) % 2u != 0u) {
        nn_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(out, gate, values, columns, overflowed);
        return;
    }
    const size_t room = (size_t)columns;                                 /* the vector staged, a byte a column */
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) units += (gate.rows[i] + rows - 1u) / rows;
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, units, room);
    void* args[] = { &out, &gate, &values, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                                const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                                                uint64_t columns, unsigned int* overflowed) {
    const size_t room = amd_rocm_base__zzprivate_groups_int8_room(&gate, columns, gate.count);
    const void* spread = room == 0u ? 0 : amd_rocm_base__zzprivate_int8_vector_spread_kernel(columns, gate.count, false);
    const void* kernel = spread != 0 ? spread : room == 0u ? 0 : amd_rocm_base__zzprivate_int8_vector_kernel(columns, false);
    if (kernel == 0 || ((uint64_t)(uintptr_t)values) % 2u != 0u) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    const uint64_t per_step = spread != 0 ? AMD_ROCM_BASE__ZZPRIVATE_SPREAD_ROWS : AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS;
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, (rows + per_step - 1u) / per_step, room);
    float* products = 0;
    uint64_t slots = 0u;
    void* args[] = { &out, &products, &gate, &values, &weight, &residual, &slots, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(float* products, nn__matrix_groups gate, const uint16_t* values,
                                                                                                     const uint16_t* weight, uint64_t slots, uint64_t stride,
                                                                                                     uint64_t first, uint64_t rows, uint64_t columns) {
    const size_t room = amd_rocm_base__zzprivate_groups_int8_room(&gate, columns, gate.count);
    const void* spread = room == 0u ? 0 : amd_rocm_base__zzprivate_int8_vector_spread_kernel(columns, gate.count, true);
    const void* kernel = spread != 0 ? spread : room == 0u ? 0 : amd_rocm_base__zzprivate_int8_vector_kernel(columns, true);
    /* the kernels write whole slots: a part of every slot (`stride` past `rows`, or `first` past 0) is nn's body's */
    if (kernel == 0 || ((uint64_t)(uintptr_t)values) % 2u != 0u || stride != rows || first != 0u) {
        nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(products, gate, values, weight, slots, stride, first, rows, columns);
        return;
    }
    const uint64_t per_step = spread != 0 ? AMD_ROCM_BASE__ZZPRIVATE_SPREAD_ROWS : AMD_ROCM_BASE__ZZPRIVATE_ITEMS_ROWS;
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, (rows + per_step - 1u) / per_step, room);
    uint16_t* out = 0;
    const uint16_t* residual = 0;
    unsigned int* overflowed = 0;
    void* args[] = { &out, &products, &gate, &values, &weight, &residual, &slots, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_TURBOQUANT_CUH */
