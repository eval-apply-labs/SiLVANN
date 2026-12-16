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

/* ⭐ THE EXACT GEMV at 4 and 8 bits, and at 16; anything else is the generic door. */
static void nn_amd_rocm_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                       const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                       uint64_t d, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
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

/* ── ⭐ THE GROUPED GEMVS IN INTEGERS — the int8 gemv's arithmetic over several matrices ─────────────────────────────────
 * nn's definitions (`nn/gpu/kernels/kernels.cuh`, THE GROUPED GEMVS IN INTEGERS): `nn__vector__matrix_multiply_vector_grouped_int8_tq_tqfp16_fp16`
 * is the int8 gemv a group over one `x`, and `nn__vector__matrix_multiply_vector_grouped_sum_int8_tq_tqfp16_fp16` is
 * `out[r] = residual[r] + Σ_i w[out_at[i]] · (W_i[r] · x_i)` with each `x_i` quantised as the int8 gemv says — in blocks
 * of 32 columns by nn's own `quantise`, the levels as int8, a block's products summed exactly in int32 and then its scale,
 * the row's scale / 127 once its lanes are summed. Here: every block of the `x`s quantised once a block of the launch into
 * shared memory — eight words of int8 and the scale — and the block waiting for them once before its first row; then a
 * wave four rows at a time, their blocks of 32 columns one list over its lanes (▶ A WAVE'S ROWS A STEP), the levels by
 * `v_perm_b32` and four products at a time by `v_dot4_i32_i8`, a row's matrix looked up among the groups. The integer sums are nn's exactly;
 * the floats are added in another order. 4 bits over whole blocks of 32 columns, the quantised `x`s within 32 KB of shared
 * memory; anything else is the generic door. */
#define AMD_ROCM_BASE__ZZPRIVATE_INT8_BLOCK_ROOM 36u      /* a block of `x` staged: eight words of int8 and its scale */
/* `x`'s halves, the sums' weights and residual, said to be in the card's memory as the codes are (▶ `global_byte`): read
 *   with global loads, counted apart from shared memory's. */
typedef const __attribute__((address_space(1))) uint16_t amd_rocm_base__global_half;
/* Block `b` of 32 halves at `at` quantised as nn's `quantise` does — the largest magnitude, 127 over it, each value
 *   rounded half away from zero, in nn's order — into eight words in the order `codes_int8` reads them, its scale answered: read 8 bytes at a time where `at` is on 16
 *   bytes (`WIDE`), where nn's reads a half at a time; the same values either way. */
template <bool WIDE>
static __device__ inline float amd_rocm_base__zzprivate_quantise32(const uint16_t* at, uint32_t* w) {
    uint16_t h[32];
    if (WIDE) {
        amd_rocm_base__global_word* words = (amd_rocm_base__global_word*)(uintptr_t)at;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint64_t v = words[k];
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) h[4u * k + e] = (uint16_t)(v >> (16u * e));
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) h[i] = ((amd_rocm_base__global_half*)(uintptr_t)at)[i];
    }
    float mx = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float v = nn__silicon__half_to_float(h[i]);
        const float a = v < 0.0f ? -v : v;
        if (a > mx) mx = a;
    }
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    /* word 2g the even columns of the block's g-th eight, word 2g + 1 the odd: the order a word of codes splits into */
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t packed = 0u;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const float t = nn__silicon__half_to_float(h[8u * (k / 2u) + 2u * e + (k % 2u)]) * inv;
            const int32_t v = t >= 0.0f ? (int32_t)(t + 0.5f) : -(int32_t)(-t + 0.5f);
            packed |= ((uint32_t)(uint8_t)(int8_t)v) << (8u * e);
        }
        w[k] = packed;
    }
    return mx / 127.0f;
}
/* `n` blocks of 32 halves from `values` quantised into `q` (eight words each) and `scale`, a lane a block. */
static __device__ inline void amd_rocm_base__zzprivate_stage_int8(uint4* q, float* scale, const uint16_t* values, uint64_t n) {
    const bool wide = ((uint64_t)(uintptr_t)values) % 16u == 0u;
    for (uint64_t b = nn__silicon__lane(); b < n; b += nn__silicon__lanes()) {
        uint32_t w[8];
        scale[b] = wide ? amd_rocm_base__zzprivate_quantise32<true>(values + b * 32u, w) : amd_rocm_base__zzprivate_quantise32<false>(values + b * 32u, w);
        q[2u * b] = make_uint4(w[0], w[1], w[2], w[3]);
        q[2u * b + 1u] = make_uint4(w[4], w[5], w[6], w[7]);
    }
}
/* Four codes, a byte each, as their four int8 levels: a code's low three bits pick a byte of one pair of `lev`'s registers
 *   or the other (`v_perm_b32`), its top bit which pair — a mask made by a shift and a subtraction, where `levels4`
 *   multiplies (a quarter-rate instruction on gfx906). */
static __device__ inline uint32_t amd_rocm_base__zzprivate_levels_bytes(const uint32_t* lev, uint32_t v) {
    const uint32_t pick = v & 0x07070707u, top = v & 0x08080808u;
    const uint32_t mask = (top << 5) - (top >> 3);                  /* 0xFF in each byte whose code is 8 or more */
    const uint32_t low = __builtin_amdgcn_perm(lev[1], lev[0], pick), high = __builtin_amdgcn_perm(lev[3], lev[2], pick);
    return (low & ~mask) | (high & mask);
}
/* A block of a 4-bit row — 32 codes, its two words `c0` `c1` — against a staged block of `x` (`x0` `x1`, its even and odd
 *   columns a word each, as `quantise32` lays them): the products' exact sum. A word of codes is eight columns, the even
 *   ones its bytes' low nibbles and the odd their high ones. */
static __device__ inline int32_t amd_rocm_base__zzprivate_codes_int8(uint64_t c0, uint64_t c1, const uint32_t* lev, uint4 x0, uint4 x1) {
    const uint32_t w[4] = { (uint32_t)c0, (uint32_t)(c0 >> 32), (uint32_t)c1, (uint32_t)(c1 >> 32) };
    const uint32_t x[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
    int32_t acc = 0;
#pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        acc = amd_rocm_base__zzpackage_dot4(amd_rocm_base__zzprivate_levels_bytes(lev, w[g] & 0x0F0F0F0Fu), x[2u * g], acc);
        acc = amd_rocm_base__zzpackage_dot4(amd_rocm_base__zzprivate_levels_bytes(lev, (w[g] >> 4) & 0x0F0F0F0Fu), x[2u * g + 1u], acc);
    }
    return acc;
}

/* ⭐ A WAVE'S ROWS A STEP, THEIR BLOCKS ONE LIST: a step's rows — `RW` of them — times their blocks of 32 columns are the
 *   wave's items, a lane an item at a time (`lane`, `lane + 64`, …), so a row whose blocks are not a multiple of the wave's
 *   lanes — Inkling 2's 72 — leaves no lane idle but the step's last few; and each lane asks for its next item's codes
 *   before it multiplies the one it holds, so a load is in flight while the products are summed. A lane's item adds into
 *   its row's sum; the wave adds each row's sums across its lanes. */
#define AMD_ROCM_BASE__ZZPRIVATE_INT8_RW 4u
/* Item `k`'s row of a step's `RW` — the rows held in registers, chosen by comparison rather than an index into memory. */
static __device__ inline amd_rocm_base__global_byte* amd_rocm_base__zzprivate_row_of(amd_rocm_base__global_byte* const* row, uint32_t k) {
    amd_rocm_base__global_byte* at = row[0];
#pragma unroll
    for (uint32_t j = 1u; j < AMD_ROCM_BASE__ZZPRIVATE_INT8_RW; ++j) at = k == j ? row[j] : at;
    return at;
}
static __device__ inline void amd_rocm_base__zzprivate_add_to(float* part, uint32_t k, float v) {
#pragma unroll
    for (uint32_t j = 0u; j < AMD_ROCM_BASE__ZZPRIVATE_INT8_RW; ++j) part[j] = k == j ? part[j] + v : part[j];
}
/* The wave's sum of each row's sums. */
static __device__ inline void amd_rocm_base__zzprivate_rows_sum(float* part) {
#pragma unroll
    for (uint32_t j = 0u; j < AMD_ROCM_BASE__ZZPRIVATE_INT8_RW; ++j)
        for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; off > 0u; off >>= 1) part[j] += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(part[j], (int)off);
}

static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_int8(uint16_t* out, nn__matrix_groups gate,
                                                                                                  const uint16_t* values, uint64_t columns,
                                                                                                  unsigned int* overflowed) {
    extern __shared__ uint4 room[];
    const uint32_t RW = AMD_ROCM_BASE__ZZPRIVATE_INT8_RW, WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t blocks = (uint32_t)(columns / 32u);
    const uint64_t row_bytes = columns / 2u;
    uint4* q = room;
    float* scale_x = (float*)(q + 2u * blocks);
    amd_rocm_base__zzprivate_stage_int8(q, scale_x, values, blocks);
    __syncthreads();
    uint32_t lev[4];
    amd_rocm_base__zzpackage_levels_int8(lev);
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % WAVE), wave = (uint32_t)(nn__silicon__lane() / WAVE);
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    for (uint64_t t0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * RW; t0 < total;
         t0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * RW) {
        amd_rocm_base__global_byte* row[AMD_ROCM_BASE__ZZPRIVATE_INT8_RW];
        uint32_t gi[AMD_ROCM_BASE__ZZPRIVATE_INT8_RW], rr[AMD_ROCM_BASE__ZZPRIVATE_INT8_RW];
        float part[AMD_ROCM_BASE__ZZPRIVATE_INT8_RW];
#pragma unroll
        for (uint32_t k = 0u; k < RW; ++k) {                 /* a row past the last is the last again, its answer not written */
            uint64_t i = 0u, r = t0 + k < total ? t0 + k : total - 1u;
            while (r >= gate.rows[i]) { r -= gate.rows[i]; ++i; }
            row[k] = amd_rocm_base__zzprivate_global(gate.codes[i]) + r * row_bytes;
            gi[k] = (uint32_t)i; rr[k] = (uint32_t)r; part[k] = 0.0f;
        }
        const uint32_t items = RW * blocks;
        uint32_t k = 0u, b = lane;
        while (b >= blocks) { b -= blocks; ++k; }
        uint64_t c0 = 0u, c1 = 0u;
        if (lane < items) {
            amd_rocm_base__global_word* at = (amd_rocm_base__global_word*)(amd_rocm_base__zzprivate_row_of(row, k) + (uint64_t)b * 16u);
            c0 = at[0]; c1 = at[1];
        }
        for (uint32_t it = lane; it < items; it += WAVE) {
            const uint64_t d0 = c0, d1 = c1;
            const uint32_t dk = k, db = b;
            b += WAVE;
            while (b >= blocks) { b -= blocks; ++k; }
            if (it + WAVE < items) {
                amd_rocm_base__global_word* at = (amd_rocm_base__global_word*)(amd_rocm_base__zzprivate_row_of(row, k) + (uint64_t)b * 16u);
                c0 = at[0]; c1 = at[1];
            }
            const float v = (float)amd_rocm_base__zzprivate_codes_int8(d0, d1, lev, q[2u * db], q[2u * db + 1u]) * scale_x[db];
            amd_rocm_base__zzprivate_add_to(part, dk, v);
        }
        amd_rocm_base__zzprivate_rows_sum(part);
        if (lane == 0u)
#pragma unroll
            for (uint32_t j = 0u; j < RW; ++j) {
                if (t0 + j >= total) continue;
                const float scale = amd_rocm_base__zzpackage_row_scale(amd_rocm_base__zzprivate_global(gate.luts[gi[j]]), rr[j]);
                out[gate.out_at[gi[j]] + rr[j]] = nn_base__half__from_float(part[j] * scale / 127.0f, overflowed);
            }
    }
}

/* The sum: a step's rows times every group's blocks one list; an item's product weighted as nn weights a lane's — its
 *   block's scale, its row's scale, 1/127, the group's weight — and added into its row's sum. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_sum_int8(uint16_t* out, nn__matrix_groups gate,
                                                                                                      const uint16_t* values, const uint16_t* weight,
                                                                                                      const uint16_t* residual, uint64_t rows,
                                                                                                      uint64_t columns, unsigned int* overflowed) {
    extern __shared__ uint4 room[];
    const uint32_t RW = AMD_ROCM_BASE__ZZPRIVATE_INT8_RW, WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t blocks = (uint32_t)(columns / 32u), groups = (uint32_t)gate.count;
    const uint64_t row_bytes = columns / 2u;
    uint4* q = room;
    float* scale_x = (float*)(q + 2u * groups * blocks);
    amd_rocm_base__zzprivate_stage_int8(q, scale_x, values, (uint64_t)groups * blocks);   /* x_i at values + i·columns: its blocks i·blocks on */
    /* each group's codes, scales and weight where a lane's item reads them: shared memory, rather than the launch's table
     *   indexed by a lane's own group */
    __shared__ uint64_t group_codes[NN__MATRIX_GROUPS__MAX], group_luts[NN__MATRIX_GROUPS__MAX];
    __shared__ float group_weight[NN__MATRIX_GROUPS__MAX];
    if (nn__silicon__lane() < groups) {
        const uint32_t g = (uint32_t)nn__silicon__lane();
        group_codes[g] = gate.codes[g]; group_luts[g] = gate.luts[g];
        group_weight[g] = nn__silicon__half_to_float(((amd_rocm_base__global_half*)(uintptr_t)weight)[gate.out_at[g]]);
    }
    __syncthreads();
    uint32_t lev[4];
    amd_rocm_base__zzpackage_levels_int8(lev);
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % WAVE), wave = (uint32_t)(nn__silicon__lane() / WAVE);
    for (uint64_t r0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * RW; r0 < rows;
         r0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * RW) {
        float part[AMD_ROCM_BASE__ZZPRIVATE_INT8_RW];
#pragma unroll
        for (uint32_t j = 0u; j < RW; ++j) part[j] = 0.0f;
        const uint32_t per = groups * blocks, items = RW * per;
        /* an item: row k of the step, group i, block b — `it` = (k · groups + i) · blocks + b */
        uint32_t k = 0u, i = 0u, b = lane;
        while (b >= blocks) { b -= blocks; if (++i == groups) { i = 0u; ++k; } }
        uint64_t c0 = 0u, c1 = 0u;
        float scale = 0.0f;
        auto fetch = [&](uint32_t kk, uint32_t ii, uint32_t bb) {
            const uint64_t r = r0 + kk < rows ? r0 + kk : rows - 1u;
            amd_rocm_base__global_word* at = (amd_rocm_base__global_word*)(amd_rocm_base__zzprivate_global(group_codes[ii]) + r * row_bytes + (uint64_t)bb * 16u);
            c0 = at[0]; c1 = at[1];
            scale = amd_rocm_base__zzpackage_row_scale(amd_rocm_base__zzprivate_global(group_luts[ii]), r);
        };
        if (lane < items) fetch(k, i, b);
        for (uint32_t it = lane; it < items; it += WAVE) {
            const uint64_t d0 = c0, d1 = c1;
            const float ds = scale;
            const uint32_t dk = k, di = i, db = b;
            b += WAVE;
            while (b >= blocks) { b -= blocks; if (++i == groups) { i = 0u; ++k; } }
            if (it + WAVE < items) fetch(k, i, b);
            const float mine = (float)amd_rocm_base__zzprivate_codes_int8(d0, d1, lev, q[2u * (di * blocks + db)], q[2u * (di * blocks + db) + 1u])
                             * scale_x[di * blocks + db];
            amd_rocm_base__zzprivate_add_to(part, dk, mine * ds / 127.0f * group_weight[di]);
        }
        amd_rocm_base__zzprivate_rows_sum(part);
        if (lane == 0u)
#pragma unroll
            for (uint32_t j = 0u; j < RW; ++j)
                if (r0 + j < rows)
                    out[r0 + j] = nn_base__half__from_float(nn__silicon__half_to_float(((amd_rocm_base__global_half*)(uintptr_t)residual)[r0 + j]) + part[j],
                                                            overflowed);
    }
}

/* Every group at 4 bits with `least` rows or more, its codes on 8 bytes, over whole blocks of 32 columns, and `inputs`
 *   quantised `x`s within 32 KB of shared memory: their room in bytes, or 0 where the call is the generic door's. */
static inline size_t amd_rocm_base__zzprivate_groups_int8_room(const nn__matrix_groups* gate, uint64_t columns, uint64_t inputs,
                                                               uint64_t least) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % 32u != 0u) return 0u;
    for (uint64_t i = 0u; i < gate->count; ++i)
        if (gate->d[i] != 4u || gate->codes[i] % 8u != 0u || gate->rows[i] == 0u || gate->rows[i] < least) return 0u;
    const uint64_t room = inputs * (columns / 32u) * AMD_ROCM_BASE__ZZPRIVATE_INT8_BLOCK_ROOM;
    return room <= 32768u ? (size_t)room : 0u;
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                     uint64_t columns, unsigned int* overflowed) {
    const size_t room = amd_rocm_base__zzprivate_groups_int8_room(&gate, columns, 1u, 0u);
    if (room == 0u || ((uint64_t)(uintptr_t)values) % 2u != 0u) {
        nn_base__vector__matrix_multiply_vector_grouped_int8_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
        return;
    }
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    const void* kernel = (const void*)amd_rocm_base__zzprivate_groups_int8;
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, (total + AMD_ROCM_BASE__ZZPRIVATE_INT8_RW - 1u) / AMD_ROCM_BASE__ZZPRIVATE_INT8_RW, room);
    void* args[] = { &out, &gate, &values, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                         const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                                         uint64_t columns, unsigned int* overflowed) {
    const size_t room = amd_rocm_base__zzprivate_groups_int8_room(&gate, columns, gate.count, rows);
    if (room == 0u || ((uint64_t)(uintptr_t)values) % 2u != 0u) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    const void* kernel = (const void*)amd_rocm_base__zzprivate_groups_sum_int8;
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, (rows + AMD_ROCM_BASE__ZZPRIVATE_INT8_RW - 1u) / AMD_ROCM_BASE__ZZPRIVATE_INT8_RW, room);
    void* args[] = { &out, &gate, &values, &weight, &residual, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}

/* ══ ⭐⭐ THE GROUPED GEMVS IN INTEGERS WHOLE — nn's int16 doors (NN-272, a prototype) ═══════════════════════════════════════
 * nn's definition (▶ nn's kernels.cuh, "THE EXPERTS' PRODUCTS IN INTEGERS WHOLE"): `x` in int16 with one power-of-two scale,
 * a row one integer, its float steps nn's own function. What is this family's own:
 *   · the block finds its vectors' largest magnitudes and stages them once in shared memory — no launch of its own
 *   · each int16 `q` split into its high byte `h` and its low byte less 128, two int8 words, so the 4-bit codes' int8
 *     levels (`levels_bytes`, a word's even and odd codes) meet them in `v_dot4`: q·L = 256·(h·L) + (l − 128)·L + 128·L,
 *     the levels' sum a third `v_dot4` against ones
 *   · a wave's unit of `RU` rows, their blocks of 32 columns one list over its lanes, so no lane decodes a block it
 *     does not use; a lane's integers split at 2^16 and summed across the wave as two int32s — exact, so any order is
 *     nn's sum
 * Every row's integer is nn's, and its answer nn's function of it: the generic body's bits. */
#define AMD_ROCM_BASE__ZZPRIVATE_INT16_RU 4u
#define AMD_ROCM_BASE__ZZPRIVATE_INT16_ITEMS 8u     /* a lane's items a unit at the most: RU · blocks ≤ 512, 4,096 columns */
/* Eight columns of a vector of exponent `e`, as the four words the codes' halves meet: the even columns' high bytes, their
 *   low bytes less 128, the odd columns' the same. */
static __device__ inline uint4 amd_rocm_base__zzprivate_stage_int16(const uint16_t* at, int32_t e) {
    uint32_t w[4] = { 0u, 0u, 0u, 0u };
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        const int32_t q = nn_base__expert__int16_quantise(at[c], e);
        const uint32_t high = (uint32_t)(uint8_t)(int8_t)(q >> 8), low = ((uint32_t)q & 0xFFu) ^ 0x80u;
        const uint32_t odd = c & 1u, place = 8u * (c >> 1);
        w[2u * odd] |= high << place;
        w[2u * odd + 1u] |= low << place;
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}
/* A block of 32 codes — its two words of eight-code words — against a staged block: its integer. */
static __device__ inline int32_t amd_rocm_base__zzprivate_block_int16(uint64_t c0, uint64_t c1, const uint32_t* lev, const uint4* xb) {
    const uint32_t w[4] = { (uint32_t)c0, (uint32_t)(c0 >> 32), (uint32_t)c1, (uint32_t)(c1 >> 32) };
    int32_t high = 0, low = 0, sum = 0;
#pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint4 x = xb[g];
        const uint32_t even = amd_rocm_base__zzprivate_levels_bytes(lev, w[g] & 0x0F0F0F0Fu);
        const uint32_t odd = amd_rocm_base__zzprivate_levels_bytes(lev, (w[g] >> 4) & 0x0F0F0F0Fu);
        high = amd_rocm_base__zzpackage_dot4(even, x.x, high);
        low = amd_rocm_base__zzpackage_dot4(even, x.y, low);
        sum = amd_rocm_base__zzpackage_dot4(even, 0x01010101u, sum);
        high = amd_rocm_base__zzpackage_dot4(odd, x.z, high);
        low = amd_rocm_base__zzpackage_dot4(odd, x.w, low);
        sum = amd_rocm_base__zzpackage_dot4(odd, 0x01010101u, sum);
    }
    return 256 * high + low + 128 * sum;
}
/* The largest magnitude, as a half's bits less its sign, of `n` vectors of `columns` at `values`, each into `largest[i]`:
 *   the block's threads over the columns, each wave's by shuffles, the waves' through shared memory. */
static __device__ inline void amd_rocm_base__zzprivate_largest_int16(const uint16_t* values, uint64_t n, uint64_t columns, uint32_t* largest,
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
/* The wave's sums of a lane's `RU` integers, each split at 2^16: lane `l` answers row `l / (WAVE / RU)`'s whole. */
template <uint32_t RU>
static __device__ inline int64_t amd_rocm_base__zzprivate_sums_int16(const int32_t* part, uint32_t lane) {
    int32_t high[RU], low[RU];
#pragma unroll
    for (uint32_t a = 0u; a < RU; ++a) { high[a] = part[a] >> 16; low[a] = part[a] & 0xFFFF; }
#pragma unroll
    for (uint32_t step = 0u; step < 2u; ++step) {
        int32_t* v = step == 0u ? high : low;
        if (RU == 4u) {
            const bool up = (lane & 32u) != 0u;
            const int32_t give0 = up ? v[0] : v[2], give1 = up ? v[1] : v[3];
            const int32_t keep0 = up ? v[2] : v[0], keep1 = up ? v[3] : v[1];
            v[0] = keep0 + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give0, 32);
            v[1] = keep1 + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give1, 32);
        }
        if (RU >= 2u) {
            const uint32_t m = AMD_ROCM_BASE__ZZPRIVATE_WAVE / RU;
            const bool up = (lane & m) != 0u;
            const int32_t give = up ? v[0] : v[1], keep = up ? v[1] : v[0];
            v[0] = keep + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give, (int)m);
        }
        for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / RU / 2u; off > 0u; off >>= 1) v[0] += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(v[0], (int)off);
    }
    return (int64_t)high[0] * 65536 + (int64_t)low[0];
}
/* ⛳ A LANE'S ITEMS ARE THE SAME IN EVERY UNIT: item `t` of lane `l` is `l + 64·t` of the unit's `RU · blocks`, its row
 *   `k[t]` and block `b[t]` — found once a launch, not a division an item a unit. */
template <uint32_t ITEMS>
static __device__ inline void amd_rocm_base__zzprivate_items_int16(uint32_t* k, uint32_t* b, uint32_t blocks, uint32_t items, uint32_t lane) {
#pragma unroll
    for (uint32_t t = 0u; t < ITEMS; ++t) {
        const uint32_t it = lane + t * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        k[t] = it < items ? it / blocks : 0xFFFFFFFFu;
        b[t] = it < items ? it - (it / blocks) * blocks : 0u;
    }
}
/* A unit's codes: each item's block of its row (`row[k]`), asked for all at once. */
template <uint32_t RU, uint32_t ITEMS>
static __device__ inline void amd_rocm_base__zzprivate_load_int16(uint64_t* c0, uint64_t* c1, amd_rocm_base__global_byte* const* row,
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
/* The unit's codes against the staged vector `xs`: each lane's integer for each of the `RU` rows. */
template <uint32_t RU, uint32_t ITEMS>
static __device__ inline void amd_rocm_base__zzprivate_compute_int16(int32_t* part, const uint64_t* c0, const uint64_t* c1, const uint32_t* k,
                                                                      const uint32_t* b, const uint4* xs, const uint32_t* lev) {
#pragma unroll
    for (uint32_t a = 0u; a < RU; ++a) part[a] = 0;
#pragma unroll
    for (uint32_t t = 0u; t < ITEMS; ++t) {
        if (k[t] >= RU) continue;
        const int32_t v = amd_rocm_base__zzprivate_block_int16(c0[t], c1[t], lev, xs + 4u * b[t]);
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) part[a] += k[t] == a ? v : 0;
    }
}
/* A position's gates and ups: every group's rows one list, a wave `RU` of them at a time. */
template <uint32_t ITEMS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_int16(uint16_t* out, nn__matrix_groups gate,
                                                                                                   const uint16_t* values, uint64_t columns,
                                                                                                   unsigned int* overflowed) {
    extern __shared__ uint4 room[];
    __shared__ uint32_t by_wave[AMD_ROCM_BASE__ZZPRIVATE_ROWS];
    const uint32_t RU = AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t blocks = (uint32_t)(columns / 32u), t = (uint32_t)nn__silicon__lane(), lane = t % WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / WAVE));
    uint32_t largest = 0u;
    amd_rocm_base__zzprivate_largest_int16(values, 1u, columns, &largest, by_wave);
    const int32_t e = nn_base__expert__int16_exponent(largest);
    for (uint64_t g = t; g < columns / 8u; g += AMD_ROCM_BASE__ZZPRIVATE_ROWS * WAVE) room[g] = amd_rocm_base__zzprivate_stage_int16(values + 8u * g, e);
    __syncthreads();
    uint32_t lev[4];
    amd_rocm_base__zzpackage_levels_int8(lev);
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    const uint32_t slice = WAVE / RU, mine = lane / slice;
    uint32_t k[ITEMS], b[ITEMS];
    amd_rocm_base__zzprivate_items_int16<ITEMS>(k, b, blocks, RU * blocks, lane);
    for (uint64_t t0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * RU; t0 < total;
         t0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * RU) {
        amd_rocm_base__global_byte* row[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
        uint32_t gi[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU], rr[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) {                 /* a row past the last is the last again, its answer not written */
            uint64_t i = 0u, r = t0 + a < total ? t0 + a : total - 1u;
            while (r >= gate.rows[i]) { r -= gate.rows[i]; ++i; }
            row[a] = amd_rocm_base__zzprivate_global(gate.codes[i]) + r * (columns / 2u);
            gi[a] = (uint32_t)i; rr[a] = (uint32_t)r;
        }
        uint64_t c0[ITEMS], c1[ITEMS];
        amd_rocm_base__zzprivate_load_int16<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, ITEMS>(c0, c1, row, k, b);
        int32_t part[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
        amd_rocm_base__zzprivate_compute_int16<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, ITEMS>(part, c0, c1, k, b, room, lev);
        const int64_t sum = amd_rocm_base__zzprivate_sums_int16<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU>(part, lane);
        uint32_t my_g = gi[0], my_r = rr[0];
#pragma unroll
        for (uint32_t a = 1u; a < RU; ++a) { my_g = mine == a ? gi[a] : my_g; my_r = mine == a ? rr[a] : my_r; }
        if (lane % slice == 0u && t0 + mine < total) {
            const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[my_g];
            const uint16_t scale = (uint16_t)((uint32_t)lut[my_r * 2ull] | ((uint32_t)lut[my_r * 2ull + 1ull] << 8));
            out[gate.out_at[my_g] + my_r] = nn_base__half__from_float(nn_base__expert__int16_value(sum, e, scale), overflowed);
        }
    }
}
/* A position's downs: `out[r] = residual[r] + Σ_i w_i · (W_i[r] · x_i)`, a wave `RU` rows at a time, the groups in order, each
 *   its own staged vector — the weighted sum `fmaf` from 0 as nn's. */
template <uint32_t ITEMS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_sum_int16(uint16_t* out, nn__matrix_groups gate,
                                                                                                       const uint16_t* values, const uint16_t* weight,
                                                                                                       const uint16_t* residual, uint64_t rows,
                                                                                                       uint64_t columns, unsigned int* overflowed) {
    extern __shared__ uint4 room[];
    __shared__ uint32_t by_wave[NN__MATRIX_GROUPS__MAX * AMD_ROCM_BASE__ZZPRIVATE_ROWS];
    const uint32_t RU = AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t blocks = (uint32_t)(columns / 32u), t = (uint32_t)nn__silicon__lane(), lane = t % WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / WAVE));
    uint32_t largest[NN__MATRIX_GROUPS__MAX];
    amd_rocm_base__zzprivate_largest_int16(values, gate.count, columns, largest, by_wave);
    int32_t e[NN__MATRIX_GROUPS__MAX];
    for (uint64_t i = 0u; i < gate.count; ++i) e[i] = nn_base__expert__int16_exponent(largest[i]);
    const uint64_t per = columns / 8u;
    for (uint64_t g = t; g < gate.count * per; g += AMD_ROCM_BASE__ZZPRIVATE_ROWS * WAVE) {
        const uint64_t i = g / per;
        room[g] = amd_rocm_base__zzprivate_stage_int16(values + 8u * g, e[i]);
    }
    __syncthreads();
    uint32_t lev[4];
    amd_rocm_base__zzpackage_levels_int8(lev);
    const uint32_t slice = WAVE / RU, mine = lane / slice;
    uint32_t k[ITEMS], b[ITEMS];
    amd_rocm_base__zzprivate_items_int16<ITEMS>(k, b, blocks, RU * blocks, lane);
    for (uint64_t r0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * RU; r0 < rows;
         r0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * RU) {
        const uint64_t me = r0 + mine < rows ? r0 + mine : rows - 1u;
        uint64_t at[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) at[a] = (r0 + a < rows ? r0 + a : rows - 1u) * (columns / 2u);
        amd_rocm_base__global_byte* row[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
        uint64_t c0[ITEMS], c1[ITEMS], n0[ITEMS], n1[ITEMS];
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) row[a] = amd_rocm_base__zzprivate_global(gate.codes[0]) + at[a];
        amd_rocm_base__zzprivate_load_int16<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, ITEMS>(c0, c1, row, k, b);
        float acc = 0.0f;
        for (uint64_t i = 0u; i < gate.count; ++i) {
            if (i + 1u < gate.count) {                                       /* the next group's codes, asked for before these are used */
#pragma unroll
                for (uint32_t a = 0u; a < RU; ++a) row[a] = amd_rocm_base__zzprivate_global(gate.codes[i + 1u]) + at[a];
                amd_rocm_base__zzprivate_load_int16<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, ITEMS>(n0, n1, row, k, b);
            }
            int32_t part[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
            amd_rocm_base__zzprivate_compute_int16<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, ITEMS>(part, c0, c1, k, b, room + i * per, lev);
            const int64_t sum = amd_rocm_base__zzprivate_sums_int16<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU>(part, lane);
            const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
            const uint16_t scale = (uint16_t)((uint32_t)lut[me * 2ull] | ((uint32_t)lut[me * 2ull + 1ull] << 8));
            acc = __builtin_fmaf(nn_base__expert__int16_value(sum, e[i], scale), nn__silicon__half_to_float(weight[gate.out_at[i]]), acc);
#pragma unroll
            for (uint32_t t = 0u; t < ITEMS; ++t) { c0[t] = n0[t]; c1[t] = n1[t]; }
        }
        if (lane % slice == 0u && r0 + mine < rows)
            out[r0 + mine] = nn_base__half__from_float(nn__silicon__half_to_float(residual[r0 + mine]) + acc, overflowed);
    }
}
/* Every group at 4 bits, its codes on 8 bytes, `columns` whole blocks of 32 with a unit's items within a lane's eight, and
 *   `inputs` staged vectors within 32 KB: their room in bytes, or 0 where the call is nn's generic body's. */
static inline size_t amd_rocm_base__zzprivate_groups_int16_room(const nn__matrix_groups* gate, uint64_t columns, uint64_t inputs) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % 32u != 0u
     || AMD_ROCM_BASE__ZZPRIVATE_INT16_RU * (columns / 32u) > AMD_ROCM_BASE__ZZPRIVATE_INT16_ITEMS * AMD_ROCM_BASE__ZZPRIVATE_WAVE) return 0u;
    for (uint64_t i = 0u; i < gate->count; ++i)
        if (gate->d[i] != 4u || gate->codes[i] % 8u != 0u || gate->rows[i] == 0u) return 0u;
    const uint64_t room = inputs * (columns / 8u) * 16u;
    return room <= 32768u ? (size_t)room : 0u;
}
/* The kernel for a unit's items a lane — `RU · blocks` over the wave, rounded up. */
static inline const void* amd_rocm_base__zzprivate_int16_kernel(uint64_t columns, bool sum) {
    const uint64_t items = (AMD_ROCM_BASE__ZZPRIVATE_INT16_RU * (columns / 32u) + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
#define AMD_ROCM_BASE__ZZPRIVATE_INT16_PICK(N) \
    if (items <= N) return sum ? (const void*)amd_rocm_base__zzprivate_groups_sum_int16<N> : (const void*)amd_rocm_base__zzprivate_groups_int16<N>;
    AMD_ROCM_BASE__ZZPRIVATE_INT16_PICK(1u) AMD_ROCM_BASE__ZZPRIVATE_INT16_PICK(2u) AMD_ROCM_BASE__ZZPRIVATE_INT16_PICK(3u)
    AMD_ROCM_BASE__ZZPRIVATE_INT16_PICK(4u) AMD_ROCM_BASE__ZZPRIVATE_INT16_PICK(5u) AMD_ROCM_BASE__ZZPRIVATE_INT16_PICK(6u)
    AMD_ROCM_BASE__ZZPRIVATE_INT16_PICK(8u)
#undef AMD_ROCM_BASE__ZZPRIVATE_INT16_PICK
    return 0;
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_int16_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                      uint64_t columns, unsigned int* overflowed) {
    const size_t room = amd_rocm_base__zzprivate_groups_int16_room(&gate, columns, 1u);
    const void* kernel = room == 0u ? 0 : amd_rocm_base__zzprivate_int16_kernel(columns, false);
    if (kernel == 0 || ((uint64_t)(uintptr_t)values) % 2u != 0u) {
        nn_base__vector__matrix_multiply_vector_grouped_int16_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
        return;
    }
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, (total + AMD_ROCM_BASE__ZZPRIVATE_INT16_RU - 1u) / AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, room);
    void* args[] = { &out, &gate, &values, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_int16_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                          const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                                          uint64_t columns, unsigned int* overflowed) {
    const size_t room = amd_rocm_base__zzprivate_groups_int16_room(&gate, columns, gate.count);
    const void* kernel = room == 0u ? 0 : amd_rocm_base__zzprivate_int16_kernel(columns, true);
    if (kernel == 0 || ((uint64_t)(uintptr_t)values) % 2u != 0u) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_int16_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, (rows + AMD_ROCM_BASE__ZZPRIVATE_INT16_RU - 1u) / AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, room);
    void* args[] = { &out, &gate, &values, &weight, &residual, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}

/* ══ ⭐⭐ THE GROUPED GEMVS IN int8 WITH ONE SCALE A VECTOR — nn's A doors (`…_int8_tq4_…`) (NN-272's variant A, a prototype) ═══════
 * The int16 kernels' shape (their items, their loads, their units) with the int8 gemv's arithmetic and the whole vector
 * its block: a vector staged once as int8 (8 columns two words, the even columns' and the odd ones'), a block's 32 codes'
 * int8 levels (`levels_bytes`) against it in two `v_dot4` a word, a row's integer an int32 (nn's bound: 133,143 columns),
 * summed across the wave in one pass. Every row's integer is nn's, its answer nn's function of it. */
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
/* The wave's sums of a lane's `RU` int32s (each a row's, under 2^31 whole): lane `l` answers row `l / (WAVE / RU)`'s. */
template <uint32_t RU>
static __device__ inline int32_t amd_rocm_base__zzprivate_sums_int32(int32_t* v, uint32_t lane) {
    if (RU == 4u) {
        const bool up = (lane & 32u) != 0u;
        const int32_t give0 = up ? v[0] : v[2], give1 = up ? v[1] : v[3];
        const int32_t keep0 = up ? v[2] : v[0], keep1 = up ? v[3] : v[1];
        v[0] = keep0 + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give0, 32);
        v[1] = keep1 + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give1, 32);
    }
    if (RU >= 2u) {
        const uint32_t m = AMD_ROCM_BASE__ZZPRIVATE_WAVE / RU;
        const bool up = (lane & m) != 0u;
        const int32_t give = up ? v[0] : v[1], keep = up ? v[1] : v[0];
        v[0] = keep + AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(give, (int)m);
    }
    for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / RU / 2u; off > 0u; off >>= 1) v[0] += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(v[0], (int)off);
    return v[0];
}
template <uint32_t ITEMS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_int8_vector(uint16_t* out, nn__matrix_groups gate,
                                                                                                         const uint16_t* values, uint64_t columns,
                                                                                                         unsigned int* overflowed) {
    extern __shared__ uint4 room[];
    __shared__ uint32_t by_wave[AMD_ROCM_BASE__ZZPRIVATE_ROWS];
    const uint32_t RU = AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t blocks = (uint32_t)(columns / 32u), t = (uint32_t)nn__silicon__lane(), lane = t % WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / WAVE));
    uint32_t largest = 0u;
    amd_rocm_base__zzprivate_largest_int16(values, 1u, columns, &largest, by_wave);
    const float m = nn_base__expert__int8_vector_largest(largest), inverse = nn_base__expert__int8_vector_inverse(m);
    uint2* staged = (uint2*)room;
    for (uint64_t g = t; g < columns / 8u; g += AMD_ROCM_BASE__ZZPRIVATE_ROWS * WAVE) staged[g] = amd_rocm_base__zzprivate_stage_int8_vector(values + 8u * g, inverse);
    __syncthreads();
    uint32_t lev[4];
    amd_rocm_base__zzpackage_levels_int8(lev);
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    const uint32_t slice = WAVE / RU, mine = lane / slice;
    uint32_t k[ITEMS], b[ITEMS];
    amd_rocm_base__zzprivate_items_int16<ITEMS>(k, b, blocks, RU * blocks, lane);
    for (uint64_t t0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * RU; t0 < total;
         t0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * RU) {
        amd_rocm_base__global_byte* row[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
        uint32_t gi[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU], rr[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) {
            uint64_t i = 0u, r = t0 + a < total ? t0 + a : total - 1u;
            while (r >= gate.rows[i]) { r -= gate.rows[i]; ++i; }
            row[a] = amd_rocm_base__zzprivate_global(gate.codes[i]) + r * (columns / 2u);
            gi[a] = (uint32_t)i; rr[a] = (uint32_t)r;
        }
        uint64_t c0[ITEMS], c1[ITEMS];
        amd_rocm_base__zzprivate_load_int16<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, ITEMS>(c0, c1, row, k, b);
        int32_t part[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
        amd_rocm_base__zzprivate_compute_int8_vector<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, ITEMS>(part, c0, c1, k, b, room, lev);
        const int32_t sum = amd_rocm_base__zzprivate_sums_int32<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU>(part, lane);
        uint32_t my_g = gi[0], my_r = rr[0];
#pragma unroll
        for (uint32_t a = 1u; a < RU; ++a) { my_g = mine == a ? gi[a] : my_g; my_r = mine == a ? rr[a] : my_r; }
        if (lane % slice == 0u && t0 + mine < total) {
            const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[my_g];
            const uint16_t scale = (uint16_t)((uint32_t)lut[my_r * 2ull] | ((uint32_t)lut[my_r * 2ull + 1ull] << 8));
            out[gate.out_at[my_g] + my_r] = nn_base__half__from_float(nn_base__expert__int8_vector_value(sum, m, scale), overflowed);
        }
    }
}
/* The downs weighted and summed — each pick's product rounded, added in the groups' order from 0, then the residual, as
 *   nn's body — or, `APART`, each pick's product into its own slot of `products` (the hand's place `out_at[i]`), nn's
 *   products door. */
template <uint32_t ITEMS, bool APART>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_sum_int8_vector(uint16_t* out, float* products, nn__matrix_groups gate,
                                                                                                             const uint16_t* values, const uint16_t* weight,
                                                                                                             const uint16_t* residual, uint64_t rows,
                                                                                                             uint64_t columns, unsigned int* overflowed) {
    extern __shared__ uint4 room[];
    __shared__ uint32_t by_wave[NN__MATRIX_GROUPS__MAX * AMD_ROCM_BASE__ZZPRIVATE_ROWS];
    const uint32_t RU = AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t blocks = (uint32_t)(columns / 32u), t = (uint32_t)nn__silicon__lane(), lane = t % WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / WAVE));
    uint32_t largest[NN__MATRIX_GROUPS__MAX];
    amd_rocm_base__zzprivate_largest_int16(values, gate.count, columns, largest, by_wave);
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
    uint32_t k[ITEMS], b[ITEMS];
    amd_rocm_base__zzprivate_items_int16<ITEMS>(k, b, blocks, RU * blocks, lane);
    for (uint64_t r0 = (nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave) * RU; r0 < rows;
         r0 += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS * RU) {
        const uint64_t me = r0 + mine < rows ? r0 + mine : rows - 1u;
        uint64_t at[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) at[a] = (r0 + a < rows ? r0 + a : rows - 1u) * (columns / 2u);
        amd_rocm_base__global_byte* row[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
        uint64_t c0[ITEMS], c1[ITEMS], n0[ITEMS], n1[ITEMS];
#pragma unroll
        for (uint32_t a = 0u; a < RU; ++a) row[a] = amd_rocm_base__zzprivate_global(gate.codes[0]) + at[a];
        amd_rocm_base__zzprivate_load_int16<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, ITEMS>(c0, c1, row, k, b);
        float acc = 0.0f;
        for (uint64_t i = 0u; i < gate.count; ++i) {
            if (i + 1u < gate.count) {
#pragma unroll
                for (uint32_t a = 0u; a < RU; ++a) row[a] = amd_rocm_base__zzprivate_global(gate.codes[i + 1u]) + at[a];
                amd_rocm_base__zzprivate_load_int16<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, ITEMS>(n0, n1, row, k, b);
            }
            int32_t part[AMD_ROCM_BASE__ZZPRIVATE_INT16_RU];
            amd_rocm_base__zzprivate_compute_int8_vector<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, ITEMS>(part, c0, c1, k, b, room + i * (per / 2u), lev);
            const int32_t sum = amd_rocm_base__zzprivate_sums_int32<AMD_ROCM_BASE__ZZPRIVATE_INT16_RU>(part, lane);
            const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
            const uint16_t scale = (uint16_t)((uint32_t)lut[me * 2ull] | ((uint32_t)lut[me * 2ull + 1ull] << 8));
            const float product = nn_base__float__multiply(nn_base__expert__int8_vector_value(sum, m[i], scale), nn__silicon__half_to_float(weight[gate.out_at[i]]));
            if (APART) {
                if (lane % slice == 0u && r0 + mine < rows) products[gate.out_at[i] * rows + r0 + mine] = product;
            } else {
                acc = nn_base__float__add(acc, product);
            }
#pragma unroll
            for (uint32_t t2 = 0u; t2 < ITEMS; ++t2) { c0[t2] = n0[t2]; c1[t2] = n1[t2]; }
        }
        if (!APART && lane % slice == 0u && r0 + mine < rows)
            out[r0 + mine] = nn_base__half__from_float(nn__silicon__half_to_float(residual[r0 + mine]) + acc, overflowed);
    }
}
/* ⛳ THE VECTORS' LARGEST AND THEIR STAGING FROM ONE READ: each thread loads its runs of eight values — run `g` of the vectors
 *   laid end to end is thread `g % threads`' — all of them at once, and keeps them; each vector's largest magnitude among
 *   them (a half's bits less its sign, infinities and NaNs left out, as `largest_int16` takes it), the waves' through
 *   shared memory; then the runs staged as int8 from what the thread holds, as `stage_int8_vector` stages them. Two waits
 *   and the values read once, where `largest_int16` reads the vectors one after another, a reduction each, and the staging
 *   reads them again — eight rounds of the memory's latency before the first row for the downs' eight picks. `m[i]` each
 *   vector's largest as a float, the bytes staged `largest_int16`'s and `stage_int8_vector`'s. */
#define AMD_ROCM_BASE__ZZPRIVATE_STAGE_RUNS (NN__MATRIX_GROUPS__MAX * 256u / (AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE))
static __device__ inline void amd_rocm_base__zzprivate_stage_vectors_int8(const uint16_t* values, uint64_t n, uint64_t columns, uint32_t* by_wave,
                                                                         uint2* staged, float* m) {
    const uint32_t THREADS = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, RUNS = AMD_ROCM_BASE__ZZPRIVATE_STAGE_RUNS;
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
    uint32_t mx[NN__MATRIX_GROUPS__MAX];
#pragma unroll
    for (uint32_t i = 0u; i < NN__MATRIX_GROUPS__MAX; ++i) mx[i] = 0u;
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
        for (uint32_t i = 0u; i < NN__MATRIX_GROUPS__MAX; ++i) if (i == vector[k] && most > mx[i]) mx[i] = most;
    }
#pragma unroll
    for (uint32_t i = 0u; i < NN__MATRIX_GROUPS__MAX; ++i) {
        if (i >= n) break;
#pragma unroll
        for (uint32_t off = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; off > 0u; off >>= 1) {
            const uint32_t o = (uint32_t)AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR((int)mx[i], (int)off);
            mx[i] = o > mx[i] ? o : mx[i];
        }
        if (lane == 0u) by_wave[i * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave] = mx[i];
    }
    __syncthreads();
    float inverse[NN__MATRIX_GROUPS__MAX];
#pragma unroll
    for (uint32_t i = 0u; i < NN__MATRIX_GROUPS__MAX; ++i) {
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
        for (uint32_t i = 1u; i < NN__MATRIX_GROUPS__MAX; ++i) if (i == vector[k]) inv = inverse[i];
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
/* ⭐ THE DOWNS IN A, THE GROUPS SIDE BY SIDE: a wave's lanes are split among the groups, `LANES` a group — lane `l` group
 *   `l / LANES`, its blocks of 32 columns `l % LANES`, `l % LANES + LANES`, … — over four rows at a time, so every group's
 *   codes for a row are asked for at once, as the exact kernel spreads its (group, block) pairs over the wave. A group's
 *   integer for a row is its lanes' partials added in log2(`LANES`) shuffles (the integer is the same in any order); each
 *   lane turns its group's integer into the product, and each row's products are gathered into one lane a group at a
 *   time and added in the groups' order from 0, as nn's body: the bytes are nn's. `ITEMS` blocks a lane at the most,
 *   those past the row's end left out. */
#define AMD_ROCM_BASE__ZZPRIVATE_SPREAD_ROWS 4u     /* rows a wave step */
template <uint32_t LANES, uint32_t ITEMS, bool APART>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_groups_sum_int8_vector_spread(uint16_t* out, float* products, nn__matrix_groups gate,
                                                                                                                    const uint16_t* values, const uint16_t* weight,
                                                                                                                    const uint16_t* residual, uint64_t rows,
                                                                                                                    uint64_t columns, unsigned int* overflowed) {
    extern __shared__ uint4 room[];
    __shared__ uint32_t by_wave[NN__MATRIX_GROUPS__MAX * AMD_ROCM_BASE__ZZPRIVATE_ROWS];
    const uint32_t WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE, RW = AMD_ROCM_BASE__ZZPRIVATE_SPREAD_ROWS, GROUPS = AMD_ROCM_BASE__ZZPRIVATE_WAVE / LANES;
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % WAVE;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(t / WAVE));
    float m[NN__MATRIX_GROUPS__MAX];
    amd_rocm_base__zzprivate_stage_vectors_int8(values, gate.count, columns, by_wave, (uint2*)room, m);
    const uint64_t per = columns / 8u;
    uint32_t lev[4];
    amd_rocm_base__zzpackage_levels_int8(lev);
    /* the lane's group, chosen from the arguments by comparison: a lane past the last group reads the first's, unused */
    const uint32_t group = lane / LANES, first = lane % LANES;
    float group_largest = m[0], group_weight = 0.0f;
    uint64_t group_codes = gate.codes[0], group_luts = gate.luts[0], group_out_at = gate.out_at[0];
#pragma unroll
    for (uint32_t i = 0u; i < GROUPS && i < NN__MATRIX_GROUPS__MAX; ++i)
        if (i == group && i < gate.count) { group_largest = m[i]; group_codes = gate.codes[i]; group_luts = gate.luts[i]; group_out_at = gate.out_at[i]; }
    group_weight = nn__silicon__half_to_float(weight[group_out_at]);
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
        float product[RW];
#pragma unroll
        for (uint32_t a = 0u; a < RW; ++a) {
#pragma unroll
            for (uint32_t s = LANES / 2u; s > 0u; s >>= 1) sum[a] += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(sum[a], (int)s);
            product[a] = nn_base__float__multiply(nn_base__expert__int8_vector_value(sum[a], group_largest, scale[a]), group_weight);
        }
        if (APART) {
            if (first == 0u && group < gate.count) {
#pragma unroll
                for (uint32_t a = 0u; a < RW; ++a) if (r0 + a < rows) products[group_out_at * rows + r0 + a] = product[a];
            }
        } else {
            /* every lane of a group holds its group's products after the butterfly, so a group's lane `first` gives row
             *   `first`'s, and the first group's lanes `0 … RW - 1` each gather their row's products, a group's lane
             *   `first` at a time, and add them in the groups' order */
            const uint32_t row = first < RW ? first : 0u;
            float row_product = product[0];
#pragma unroll
            for (uint32_t a = 1u; a < RW; ++a) if (row == a) row_product = product[a];
            float acc = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < GROUPS; ++i)
                if (i < gate.count) acc = nn_base__float__add(acc, __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(row_product), (int)(i * LANES + row))));
            if (group == 0u && first < RW && r0 + first < rows)
                out[r0 + first] = nn_base__half__from_float(nn__silicon__half_to_float(residual[r0 + first]) + acc, overflowed);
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
static inline const void* amd_rocm_base__zzprivate_int8_vector_kernel(uint64_t columns, bool sum, bool apart) {
    const uint64_t items = (AMD_ROCM_BASE__ZZPRIVATE_INT16_RU * (columns / 32u) + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;
#define AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(N) \
    if (items <= N) return apart ? (const void*)amd_rocm_base__zzprivate_groups_sum_int8_vector<N, true> \
                         : sum ? (const void*)amd_rocm_base__zzprivate_groups_sum_int8_vector<N, false> : (const void*)amd_rocm_base__zzprivate_groups_int8_vector<N>;
    AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(1u) AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(2u) AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(3u)
    AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(4u) AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(5u) AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(6u)
    AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK(8u)
#undef AMD_ROCM_BASE__ZZPRIVATE_INT8_VECTOR_PICK
    return 0;
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                            uint64_t columns, unsigned int* overflowed) {
    const size_t room = amd_rocm_base__zzprivate_groups_int16_room(&gate, columns, 1u) / 2u;   /* a byte a column */
    const void* kernel = room == 0u ? 0 : amd_rocm_base__zzprivate_int8_vector_kernel(columns, false, false);
    if (kernel == 0 || ((uint64_t)(uintptr_t)values) % 2u != 0u) {
        nn_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(out, gate, values, columns, overflowed);
        return;
    }
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, (total + AMD_ROCM_BASE__ZZPRIVATE_INT16_RU - 1u) / AMD_ROCM_BASE__ZZPRIVATE_INT16_RU, room);
    void* args[] = { &out, &gate, &values, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                                const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                                                uint64_t columns, unsigned int* overflowed) {
    const size_t room = amd_rocm_base__zzprivate_groups_int16_room(&gate, columns, gate.count) / 2u;
    const void* spread = room == 0u ? 0 : amd_rocm_base__zzprivate_int8_vector_spread_kernel(columns, gate.count, false);
    const void* kernel = spread != 0 ? spread : room == 0u ? 0 : amd_rocm_base__zzprivate_int8_vector_kernel(columns, true, false);
    if (kernel == 0 || ((uint64_t)(uintptr_t)values) % 2u != 0u) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    const uint64_t per_step = spread != 0 ? AMD_ROCM_BASE__ZZPRIVATE_SPREAD_ROWS : AMD_ROCM_BASE__ZZPRIVATE_INT16_RU;
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, (rows + per_step - 1u) / per_step, room);
    float* products = 0;
    void* args[] = { &out, &products, &gate, &values, &weight, &residual, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(float* products, nn__matrix_groups gate, const uint16_t* values,
                                                                                                     const uint16_t* weight, uint64_t rows, uint64_t columns) {
    const size_t room = amd_rocm_base__zzprivate_groups_int16_room(&gate, columns, gate.count) / 2u;
    const void* spread = room == 0u ? 0 : amd_rocm_base__zzprivate_int8_vector_spread_kernel(columns, gate.count, true);
    const void* kernel = spread != 0 ? spread : room == 0u ? 0 : amd_rocm_base__zzprivate_int8_vector_kernel(columns, true, true);
    if (kernel == 0 || ((uint64_t)(uintptr_t)values) % 2u != 0u) {
        nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(products, gate, values, weight, rows, columns);
        return;
    }
    const uint64_t per_step = spread != 0 ? AMD_ROCM_BASE__ZZPRIVATE_SPREAD_ROWS : AMD_ROCM_BASE__ZZPRIVATE_INT16_RU;
    const uint32_t blocks = amd_rocm_base__zzprivate_blocks(kernel, (rows + per_step - 1u) / per_step, room);
    uint16_t* out = 0;
    const uint16_t* residual = 0;
    unsigned int* overflowed = 0;
    void* args[] = { &out, &products, &gate, &values, &weight, &residual, &rows, &columns, &overflowed };
    amd_rocm_base__zzprivate_launch_room(kernel, blocks, args, room);
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_TURBOQUANT_CUH */
