#ifndef SILVANN__SILICON_FAMILIES_ARM_GB10_OVERRIDES_INT8_MMLA_CUH
#define SILVANN__SILICON_FAMILIES_ARM_GB10_OVERRIDES_INT8_MMLA_CUH
/* ══ ⭐⭐ fastGEMMint8's TILE ON THE GB10 — `smmla` (i8mm) ═══════════════════════════════════════════════════════════════════
 * The GEMM of `arm_base` (▶ ../../arm_base/overrides/int8.cuh) with its tile by i8mm's matrix product: `smmla` multiplies two
 *   rows of eight int8s by two columns of eight into a 2 × 2 block of int32s, four lanes of eight products each where `sdot`
 *   gives four of four. A chunk of a matrix's rows is turned into its levels in the thread's scratch laid as `smmla` reads
 *   them — rows two by two, eight columns of the first row then the same eight of the second —, and each pair's integers are
 *   paired with the next pair's the same way in registers (`zip` of their 64-bit halves) as the tile reads them. The tile:
 *   eight rows by four pairs, eight blocks of 2 × 2 in registers over the whole row.
 * Every answer is nn's body's bytes: the integer is exact in any order, and the float steps after it are `arm_base`'s, nn's.
 * `MEASURED` against the `sdot` body in the record (measurements/2026-12-22_six_arm_gb10_rental.md, the bench's int8 modes). */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <arm_neon.h>
#include <stdint.h>
#include "../../arm_base/overrides/int8.cuh"   /* the call, the scratch, the levels, an answer's put */

#define ARM_GB10__ZZPRIVATE_MMLA_ROWS 8u        /* a tile's rows: four of `smmla`'s row pairs */

/* A chunk's `rows` rows (a multiple of 8, those past `live` zeros) turned into their levels as `smmla` reads them: rows `2p` and
 *   `2p + 1` at `out + 2p · columns`, eight columns of the first, then the same of the second, then the next eight. */
static inline void arm_gb10__zzprivate_mmla_expand(const arm_base__tqint8_matrix* m, uint64_t first, uint64_t live, uint64_t rows, uint64_t columns,
                                                   int8_t* row_room, int8_t* out, int8x16_t t4, const arm_base__int8_tables8* t8) {
    const uint64_t row_bytes = columns * m->d / 8u;
    for (uint64_t p = 0u; p < rows; p += 2u) {
        int8_t* two = out + p * columns;
        for (uint64_t h = 0u; h < 2u; ++h) {
            int8_t* one = row_room + h * columns;
            if (p + h < live) arm_base__tqint8_expand(m->d, m->codes + (first + p + h) * row_bytes, one, columns, t4, t8);
            else memset(one, 0, columns);
        }
        for (uint64_t k = 0u; k < columns; k += 16u) {
            const int64x2_t a = vreinterpretq_s64_s8(vld1q_s8(row_room + k)), b = vreinterpretq_s64_s8(vld1q_s8(row_room + columns + k));
            vst1q_s8(two + 2u * k, vreinterpretq_s8_s64(vzip1q_s64(a, b)));
            vst1q_s8(two + 2u * k + 16u, vreinterpretq_s8_s64(vzip2q_s64(a, b)));
        }
    }
}
/* ⭐ THE TILE: eight rows (four row pairs laid for `smmla`, `w` the first) against four pairs' integers, thirty-two int32 sums. */
static inline void arm_gb10__zzprivate_mmla_tile(const int8_t* w, const int8_t* const* x, uint64_t columns, int32_t* sums) {
    int32x4_t c00 = vdupq_n_s32(0), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00, c30 = c00, c31 = c00;
    const int8_t *w0 = w, *w1 = w + 2u * columns, *w2 = w + 4u * columns, *w3 = w + 6u * columns;
    const int8_t *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    for (uint64_t k = 0u; k < columns; k += 16u) {
        const int64x2_t p0 = vreinterpretq_s64_s8(vld1q_s8(x0 + k)), p1 = vreinterpretq_s64_s8(vld1q_s8(x1 + k));
        const int64x2_t p2 = vreinterpretq_s64_s8(vld1q_s8(x2 + k)), p3 = vreinterpretq_s64_s8(vld1q_s8(x3 + k));
        const int8x16_t b0 = vreinterpretq_s8_s64(vzip1q_s64(p0, p1)), b1 = vreinterpretq_s8_s64(vzip2q_s64(p0, p1));
        const int8x16_t b2 = vreinterpretq_s8_s64(vzip1q_s64(p2, p3)), b3 = vreinterpretq_s8_s64(vzip2q_s64(p2, p3));
        int8x16_t a = vld1q_s8(w0 + 2u * k), z = vld1q_s8(w0 + 2u * k + 16u);
        c00 = vmmlaq_s32(vmmlaq_s32(c00, a, b0), z, b1); c01 = vmmlaq_s32(vmmlaq_s32(c01, a, b2), z, b3);
        a = vld1q_s8(w1 + 2u * k); z = vld1q_s8(w1 + 2u * k + 16u);
        c10 = vmmlaq_s32(vmmlaq_s32(c10, a, b0), z, b1); c11 = vmmlaq_s32(vmmlaq_s32(c11, a, b2), z, b3);
        a = vld1q_s8(w2 + 2u * k); z = vld1q_s8(w2 + 2u * k + 16u);
        c20 = vmmlaq_s32(vmmlaq_s32(c20, a, b0), z, b1); c21 = vmmlaq_s32(vmmlaq_s32(c21, a, b2), z, b3);
        a = vld1q_s8(w3 + 2u * k); z = vld1q_s8(w3 + 2u * k + 16u);
        c30 = vmmlaq_s32(vmmlaq_s32(c30, a, b0), z, b1); c31 = vmmlaq_s32(vmmlaq_s32(c31, a, b2), z, b3);
    }
    /* a block's lanes: (row 2p, pair 2q), (2p, 2q + 1), (2p + 1, 2q), (2p + 1, 2q + 1) → sums[4 · row + pair] */
    const int32x4_t c[4][2] = { { c00, c01 }, { c10, c11 }, { c20, c21 }, { c30, c31 } };
    for (int p = 0; p < 4; ++p)
        for (int q = 0; q < 2; ++q) {
            int32_t lane[4]; vst1q_s32(lane, c[p][q]);
            sums[4 * (2 * p) + 2 * q] = lane[0]; sums[4 * (2 * p) + 2 * q + 1] = lane[1];
            sums[4 * (2 * p + 1) + 2 * q] = lane[2]; sums[4 * (2 * p + 1) + 2 * q + 1] = lane[3];
        }
}
/* ⭐ THE GEMM, A POOL BLOCK A RUN OF THE CALL'S ROWS (every matrix's, one after another), as `arm_base`'s `sdot` body takes it: a
 *   chunk of rows laid for `smmla` once in the thread's scratch, then the pairs a block of them at a time, eight rows by four
 *   pairs a tile. */
static void arm_gb10__zzpackage_tqint8_gemm_mmla(void* a) {
    const arm_base__tqint8_call* c = (const arm_base__tqint8_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), columns = c->cols, R = ARM_GB10__ZZPRIVATE_MMLA_ROWS;
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    const uint64_t chunk = (arm_base__tqint8_chunk(columns) + R - 1u) / R * R, block = arm_base__tqint8_pair_block(columns);
    const int8x16_t t4 = arm_base__int8_levels();
    const arm_base__int8_tables8 t8 = arm_base__int8_levels8();
    uint64_t base = 0u;
    for (uint64_t i = 0u; i < c->count; base += c->m[i].out_rows, ++i) {
        const arm_base__tqint8_matrix* m = &c->m[i];
        if (t1 <= base || t0 >= base + m->out_rows) continue;
        const uint64_t ra = t0 > base ? t0 - base : 0u, rb = t1 - base < m->out_rows ? t1 - base : m->out_rows;
        for (uint64_t ch = ra; ch < rb; ch += chunk) {
            const uint64_t live = rb - ch < chunk ? rb - ch : chunk, rows = (live + R - 1u) / R * R;
            int8_t* room = arm_base__tqint8_scratch((rows + 2u) * columns);
            if (room == 0) { arm_base__tqint8_rows_generic(c, m, ch, ch + live); continue; }
            int8_t* levels = room + 2u * columns;
            arm_gb10__zzprivate_mmla_expand(m, ch, live, rows, columns, room, levels, t4, &t8);
            int32_t sums[32];
            for (uint64_t pb = 0u; pb < m->pairs; pb += block) {
                const uint64_t pe = m->pairs - pb < block ? m->pairs : pb + block;
                for (uint64_t r = 0u; r < rows; r += R) {
                    const uint64_t live_rows = live - r < R ? live - r : R;
                    float scale[ARM_GB10__ZZPRIVATE_MMLA_ROWS];
                    for (uint64_t q = 0u; q < live_rows; ++q)
                        scale[q] = nn_base__matrix__fast_int8_row_scale(arm_base__tqint8_scale_bits(m->luts, ch + r + q));
                    for (uint64_t j = pb; j < pe; j += 4u) {
                        const uint64_t pairs = pe - j < 4u ? pe - j : 4u;
                        const int8_t* x[4];
                        for (uint64_t q = 0u; q < 4u; ++q) x[q] = c->xq + ((uint64_t)m->rows[2u * (j + (q < pairs ? q : 0u))] - c->x0) * columns;
                        arm_gb10__zzprivate_mmla_tile(levels + r * columns, x, columns, sums);
                        for (uint64_t ar = 0u; ar < live_rows; ++ar)
                            for (uint64_t q = 0u; q < pairs; ++q) arm_base__tqint8_put(c, m, j + q, ch + r + ar, sums[4u * ar + q], scale[ar]);
                    }
                }
            }
        }
    }
}

#endif /* SILVANN__SILICON_FAMILIES_ARM_GB10_OVERRIDES_INT8_MMLA_CUH */
