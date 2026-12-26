#ifndef SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_FAST_CUH
#define SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_FAST_CUH
/* ══ ⭐⭐ fastGEMMfloat ON THE ARM PROCESSORS (NN-311, NN-314) — nn's fast float doors on a tile of the family's own ══════════════
 * nn's fast contract: halves (the levels decoded as halves) multiplied exactly in fp32 and summed in fp32 in one fixed order a
 *   call, held to nn's fast body within `K · 2^-22 · Σ|a · b|` of its sum, times the row's scale, then a half's ulp.
 * The tile: sixteen matrix rows by four pairs, sixteen sums of four lanes in registers. A chunk of sixteen rows is decoded once
 *   a slice of 512 columns into a panel laid column by column (a column's sixteen levels in four registers), and every block of
 *   four pairs goes through it: four columns of each pair's `x` in a register, and each column's four loads of levels feed
 *   sixteen fused multiply-adds by lane (`fmla` by element). The sums are kept between slices in the thread's scratch, so each
 *   is one chain over the columns in ascending order from +0 — nn's fast body's own order, `fma(level, x, sum)` — and the
 *   answer its steps: `half(sum · s_r)`, or onto the running sum `acc + (sum · s_r) · w`. So the tile gives nn's fast body's
 *   bytes, inside the bound by none of it.
 * Why fp32 lanes and not the half or bfloat16 engines: the contract's products are exact in fp32 and its sums fp32. `fmla` on
 *   halves sums in halves; `bfmmla` rounds each half to a bfloat16 first, 8 bits of mantissa where a half has 11, far past
 *   the bound (`REASONED` from the formats).
 * The doors: `…_fast_tq8`, `…_fast_tq4`, the downs at either width, the grouped pairs (every group at 4 or 8 bits; nn's fast body
 *   writes nothing for another), and halves × halves (16 bits: a code is the weight as a half, the scale 1, `a`'s rows the pairs
 *   `(i, i)`). Columns in whole runs of 32 and 48 pairs or more; anything else the family's exact door (another fixed order of the
 *   same products, within the bound all the same), and past that nn's. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>
#include "int8.cuh"         /* the identity pairs, and the matrices of a call */

#define ARM_BASE__ZZPRIVATE_FAST_ROWS   16u     /* a chunk's rows: four registers of levels */
#define ARM_BASE__ZZPRIVATE_FAST_PAIRS  4u      /* a tile's pairs: sixteen sums, four of levels and four of `x` in 24 registers */
#define ARM_BASE__ZZPRIVATE_FAST_SLICE  512u    /* a panel's columns: 32 KB of levels */
/* ⛳ A CALL OF FEW PAIRS IS THE EXACT GEMM'S: a panel's decode and its laying out are paid a chunk of rows whatever the pairs, so
 *   under 48 pairs a matrix the exact GEMM (its row decoded once, read once a pair) takes it — one order a call either way.
 *   `REASONED` from x86_avx2's measured crossing (its fast.cuh: at 37 pairs its tile 0.78 – 0.86× the exact GEMM, at 64 pairs
 *   1.52×); `ASSUMED` to hold on the Arm cores, falsified by the bench's fast mode timing the two below 48 pairs. */
#define ARM_BASE__ZZPRIVATE_FAST_FEW    48u

/* A call: its matrices (the int8 call's matrices, read the same way: pair `j`'s answer of row `r` at `rows[2j + 1] · stride + r`),
 *   the pairs' rows of `x` as floats, the downs' weights. */
typedef struct arm_base__fast_call {
    arm_base__tqint8_matrix m[NN__EXPERT_GROUPS__MAX]; uint64_t count, units;     /* units: chunks of sixteen rows, all told */
    const float* xf; uint64_t x0, cols;
    float* room; uint64_t room_per;                                               /* each block's scratch: block `b`'s at `room + b · room_per` */
    const uint16_t* weight; unsigned int* over;
} arm_base__fast_call;

/* ── the call's scratch, a part a block: a panel, a decoded slice of a row, and the sums between slices — the caller's thread's,
 *   had before the launch, so no block runs without its own ─────────────────────────────────────────────────────────── */
static __thread float*   arm_base__zzprivate_fast_room = 0;
static __thread uint64_t arm_base__zzprivate_fast_room_n = 0;
static sys_os__key   arm_base__zzprivate_fast_key;
static sys_os__once arm_base__zzprivate_fast_once = SYS_OS__ONCE_INIT;
static void arm_base__zzprivate_fast_room_free(void* held) {
    (void)held;
    sys_os__memory__aligned_free(arm_base__zzprivate_fast_room);
    arm_base__zzprivate_fast_room = 0; arm_base__zzprivate_fast_room_n = 0;
}
static void arm_base__zzprivate_fast_key_make(void) {
    (void)sys_os__key__make(&arm_base__zzprivate_fast_key, arm_base__zzprivate_fast_room_free);
}
static inline float* arm_base__zzprivate_fast_scratch(uint64_t floats) {
    if (floats > arm_base__zzprivate_fast_room_n) {
        sys_os__once__run(&arm_base__zzprivate_fast_once, arm_base__zzprivate_fast_key_make);
        sys_os__key__set(arm_base__zzprivate_fast_key, (void*)1);
        sys_os__memory__aligned_free(arm_base__zzprivate_fast_room);
        arm_base__zzprivate_fast_room = (float*)sys_os__memory__aligned(64, ((floats * 4u + 63u) / 64u) * 64u);
        arm_base__zzprivate_fast_room_n = arm_base__zzprivate_fast_room ? floats : 0u;
    }
    return arm_base__zzprivate_fast_room;
}

/* ⭐ THE TILE: sixteen rows of the panel (`panel[k · 16 + q]`, `length` columns, whole fours) against four pairs' floats from
 *   `x[p]`, each sum carried in from `sums[p · 16 + q]` and back out to it; column `k`'s products go in before column `k + 1`'s. */
#define ARM_BASE__ZZPRIVATE_FAST_COLUMN(L)                                                                                     \
    do {                                                                                                                       \
        const float* at = panel + 16u * (k + (L));                                                                             \
        const float32x4_t w0 = vld1q_f32(at), w1 = vld1q_f32(at + 4u), w2 = vld1q_f32(at + 8u), w3 = vld1q_f32(at + 12u);      \
        s00 = vfmaq_laneq_f32(s00, w0, v0, L); s01 = vfmaq_laneq_f32(s01, w1, v0, L);                                         \
        s02 = vfmaq_laneq_f32(s02, w2, v0, L); s03 = vfmaq_laneq_f32(s03, w3, v0, L);                                         \
        s10 = vfmaq_laneq_f32(s10, w0, v1, L); s11 = vfmaq_laneq_f32(s11, w1, v1, L);                                         \
        s12 = vfmaq_laneq_f32(s12, w2, v1, L); s13 = vfmaq_laneq_f32(s13, w3, v1, L);                                         \
        s20 = vfmaq_laneq_f32(s20, w0, v2, L); s21 = vfmaq_laneq_f32(s21, w1, v2, L);                                         \
        s22 = vfmaq_laneq_f32(s22, w2, v2, L); s23 = vfmaq_laneq_f32(s23, w3, v2, L);                                         \
        s30 = vfmaq_laneq_f32(s30, w0, v3, L); s31 = vfmaq_laneq_f32(s31, w1, v3, L);                                         \
        s32 = vfmaq_laneq_f32(s32, w2, v3, L); s33 = vfmaq_laneq_f32(s33, w3, v3, L);                                         \
    } while (0)
static inline void arm_base__zzprivate_fast_tile(const float* panel, const float* const* x, uint64_t length, float* sums) {
    float32x4_t s00 = vld1q_f32(sums),       s01 = vld1q_f32(sums + 4u),  s02 = vld1q_f32(sums + 8u),  s03 = vld1q_f32(sums + 12u);
    float32x4_t s10 = vld1q_f32(sums + 16u), s11 = vld1q_f32(sums + 20u), s12 = vld1q_f32(sums + 24u), s13 = vld1q_f32(sums + 28u);
    float32x4_t s20 = vld1q_f32(sums + 32u), s21 = vld1q_f32(sums + 36u), s22 = vld1q_f32(sums + 40u), s23 = vld1q_f32(sums + 44u);
    float32x4_t s30 = vld1q_f32(sums + 48u), s31 = vld1q_f32(sums + 52u), s32 = vld1q_f32(sums + 56u), s33 = vld1q_f32(sums + 60u);
    const float *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    for (uint64_t k = 0u; k < length; k += 4u) {
        const float32x4_t v0 = vld1q_f32(x0 + k), v1 = vld1q_f32(x1 + k), v2 = vld1q_f32(x2 + k), v3 = vld1q_f32(x3 + k);
        ARM_BASE__ZZPRIVATE_FAST_COLUMN(0);
        ARM_BASE__ZZPRIVATE_FAST_COLUMN(1);
        ARM_BASE__ZZPRIVATE_FAST_COLUMN(2);
        ARM_BASE__ZZPRIVATE_FAST_COLUMN(3);
    }
    vst1q_f32(sums, s00);       vst1q_f32(sums + 4u, s01);  vst1q_f32(sums + 8u, s02);  vst1q_f32(sums + 12u, s03);
    vst1q_f32(sums + 16u, s10); vst1q_f32(sums + 20u, s11); vst1q_f32(sums + 24u, s12); vst1q_f32(sums + 28u, s13);
    vst1q_f32(sums + 32u, s20); vst1q_f32(sums + 36u, s21); vst1q_f32(sums + 40u, s22); vst1q_f32(sums + 44u, s23);
    vst1q_f32(sums + 48u, s30); vst1q_f32(sums + 52u, s31); vst1q_f32(sums + 56u, s32); vst1q_f32(sums + 60u, s33);
}
#undef ARM_BASE__ZZPRIVATE_FAST_COLUMN
/* A pool block: a run of the call's chunks of sixteen rows (every matrix's, one after another). */
static void arm_base__zzprivate_fast_rows(void* a) {
    const arm_base__fast_call* c = (const arm_base__fast_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), columns = c->cols;
    const uint64_t u0 = c->units * b / n, u1 = c->units * (b + 1u) / n;
    const uint64_t R = ARM_BASE__ZZPRIVATE_FAST_ROWS, S = ARM_BASE__ZZPRIVATE_FAST_SLICE, P = ARM_BASE__ZZPRIVATE_FAST_PAIRS;
    const arm_base__tables4 t = arm_base__zzpackage_tables4();
    uint64_t base = 0u;
    for (uint64_t i = 0u; i < c->count; ++i) {
        const arm_base__tqint8_matrix* m = &c->m[i];
        const uint64_t units = (m->out_rows + R - 1u) / R;
        if (u1 <= base || u0 >= base + units) { base += units; continue; }
        const uint64_t ua = u0 > base ? u0 - base : 0u, ub = u1 - base < units ? u1 - base : units;
        base += units;
        const uint64_t pairs = m->pairs, groups = (pairs + P - 1u) / P;
        float* room = c->room + b * c->room_per;
        float* panel = room, *slice = room + R * S, *sums = room + R * S + S;
        const uint64_t row_bytes = columns * m->d / 8u;
        for (uint64_t u = ua; u < ub; ++u) {
            const uint64_t r0 = u * R, live = m->out_rows - r0 < R ? m->out_rows - r0 : R;
            memset(sums, 0, groups * P * R * 4u);
            for (uint64_t k0 = 0u; k0 < columns; k0 += S) {
                const uint64_t length = columns - k0 < S ? columns - k0 : S;
                for (uint64_t q = 0u; q < R; ++q) {
                    if (q < live) arm_base__zzpackage_decode_row(m->d, m->codes + (r0 + q) * row_bytes + k0 * m->d / 8u, length, slice, t);
                    for (uint64_t k = 0u; k < length; ++k) panel[16u * k + q] = q < live ? slice[k] : 0.0f;
                }
                for (uint64_t g = 0u; g < groups; ++g) {
                    const uint64_t j = g * P, inside = pairs - j < P ? pairs - j : P;
                    const float* x[ARM_BASE__ZZPRIVATE_FAST_PAIRS];
                    for (uint64_t p = 0u; p < P; ++p)
                        x[p] = c->xf + ((uint64_t)m->rows[2u * (j + (p < inside ? p : 0u))] - c->x0) * columns + k0;
                    arm_base__zzprivate_fast_tile(panel, x, length, sums + g * P * R);
                }
            }
            for (uint64_t j = 0u; j < pairs; ++j)
                for (uint64_t q = 0u; q < live; ++q) {
                    const float scale = arm_base__zzpackage_gemm_scale(m->luts, m->d, r0 + q);
                    const float answer = nn_base__float__multiply(sums[j * R + q], scale);
                    const uint64_t at = (uint64_t)m->rows[2u * j + 1u] * m->stride + r0 + q;
                    if (m->out != 0) m->out[at] = nn_base__half__from_float(answer, c->over);
                    else m->acc[at] = nn_base__float__add(m->acc[at], nn_base__float__multiply(answer, nn__silicon__half_to_float(c->weight[m->rows[2u * j]])));
                }
        }
    }
}
/* Whether a matrix's rows fit the tile: 4, 8 or 16 bits, whole runs of 32 columns, the rows its codes and its scales hold. */
static inline bool arm_base__zzprivate_fast_fit(uint64_t d, uint64_t columns, uint64_t rows, uint64_t weights_room, uint64_t scales_room) {
    return (d == 4u || d == 8u || d == 16u) && columns != 0u && columns % 32u == 0u && columns <= ARM_BASE__ZZPRIVATE_GEMM_COLS
        && rows <= weights_room / (columns * d / 8u) && (d == 16u || rows <= scales_room / 2u);
}
/* ⭐ A CALL OF ONE OR MORE MATRICES, `c`'s matrices and weight filled: the pairs' rows of `x` widened once, the scratch every
 *   block needs had on the caller first (a block without it would write nothing), then the chunks on the pool. False where it
 *   cannot be run here, nothing written. */
static inline bool arm_base__zzpackage_fast_gemm(arm_base__fast_call* c, const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    c->cols = columns; c->over = overflowed; c->units = 0u;
    uint64_t lo = ~0ull, hi = 0u, most = 0u;
    for (uint64_t i = 0u; i < c->count; ++i) {
        c->units += (c->m[i].out_rows + ARM_BASE__ZZPRIVATE_FAST_ROWS - 1u) / ARM_BASE__ZZPRIVATE_FAST_ROWS;
        if (c->m[i].pairs > most) most = c->m[i].pairs;
        for (uint64_t j = 0u; j < c->m[i].pairs; ++j) {
            const uint64_t r = c->m[i].rows[2u * j];
            if (r < lo) lo = r;
            if (r + 1u > hi) hi = r + 1u;
        }
    }
    if (c->units == 0u || hi == 0u) return true;
    if (most < ARM_BASE__ZZPRIVATE_FAST_FEW) return false;
    if (!arm_base__zzpackage_x_room_for((hi - lo) * columns)) return false;
    arm_base__zzpackage_gemm_ready();
    arm_base__zzpackage_widen(values + lo * columns, arm_base__zzpackage_xf, (hi - lo) * columns);
    c->xf = arm_base__zzpackage_xf; c->x0 = lo;
    const uint64_t groups = (most + ARM_BASE__ZZPRIVATE_FAST_PAIRS - 1u) / ARM_BASE__ZZPRIVATE_FAST_PAIRS;
    const uint32_t blocks = arm_base__zzpackage_blocks_for(c->units);
    c->room_per = ARM_BASE__ZZPRIVATE_FAST_ROWS * ARM_BASE__ZZPRIVATE_FAST_SLICE + ARM_BASE__ZZPRIVATE_FAST_SLICE
                + groups * ARM_BASE__ZZPRIVATE_FAST_PAIRS * ARM_BASE__ZZPRIVATE_FAST_ROWS;
    c->room = arm_base__zzprivate_fast_scratch(c->room_per * blocks);
    if (c->room == 0) return false;
    arm_base__zzpackage_run(blocks, arm_base__zzprivate_fast_rows, c);
    return true;
}
static inline bool arm_base__zzprivate_fast_one(uint32_t D, uint16_t* out, float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count,
                                                uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    if (!arm_base__zzprivate_fast_fit(D, columns, out_rows, weights_room, scales_room)) return false;
    arm_base__fast_call c = {};
    arm_base__tqint8_matrix* m = &c.m[0];
    m->codes = weights; m->luts = scales; m->out_rows = out_rows; m->d = D; m->rows = rows; m->pairs = count; m->out = out; m->acc = acc; m->stride = out_rows;
    c.count = 1u; c.weight = weight;
    return arm_base__zzpackage_fast_gemm(&c, values, columns, overflowed);
}
static void nn_arm_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                     uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                     uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    if (arm_base__zzprivate_fast_one(8u, out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, overflowed)) return;
    arm_base__zzpackage_arm_say("fastGEMMfloat tq8", "the fit, or few pairs: the exact GEMM", 8u, out_rows, columns);
    nn_arm_base__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, 8u, out_rows, columns, overflowed);
}
static void nn_arm_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                     uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                     uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    if (arm_base__zzprivate_fast_one(4u, out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, overflowed)) return;
    arm_base__zzpackage_arm_say("fastGEMMfloat tq4", "the fit, or few pairs: the exact GEMM", 4u, out_rows, columns);
    nn_arm_base__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, 4u, out_rows, columns, overflowed);
}
static void nn_arm_base__expert__rows_sum_fast_tq8(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                  const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows,
                                                  uint64_t columns) {
    unsigned int unreported = 0u;
    if (arm_base__zzprivate_fast_one(8u, 0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, &unreported)) return;
    arm_base__zzpackage_arm_say("fastGEMMfloat tq8 onto a sum", "the fit, or few pairs: the exact GEMM", 8u, out_rows, columns);
    nn_arm_base__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 8u, out_rows, columns);
}
static void nn_arm_base__expert__rows_sum_fast_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                  const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows,
                                                  uint64_t columns) {
    unsigned int unreported = 0u;
    if (arm_base__zzprivate_fast_one(4u, 0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, &unreported)) return;
    arm_base__zzpackage_arm_say("fastGEMMfloat tq4 onto a sum", "the fit, or few pairs: the exact GEMM", 4u, out_rows, columns);
    nn_arm_base__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 4u, out_rows, columns);
}
/* A call's groups at 4 or 8 bits through the tile, each into `out + out_at[i]` at its own stride. */
static inline bool arm_base__zzpackage_fast_groups(uint16_t* out, const nn__expert_groups* gate, const uint16_t* values, const uint32_t* rows,
                                                   const uint64_t* stride, uint64_t columns, unsigned int* overflowed) {
    if (gate->count == 0u || gate->count > NN__EXPERT_GROUPS__MAX) return false;
    arm_base__fast_call c = {};
    for (uint64_t i = 0u; i < gate->count; ++i) {
        if ((gate->d[i] != 4u && gate->d[i] != 8u) || !arm_base__zzprivate_fast_fit(gate->d[i], columns, 0u, ~0ull, ~0ull)) return false;
        arm_base__tqint8_matrix* m = &c.m[i];
        m->codes = (const uint8_t*)(uintptr_t)gate->codes[i]; m->luts = (const uint8_t*)(uintptr_t)gate->luts[i]; m->out_rows = gate->out_rows[i];
        m->d = gate->d[i]; m->rows = rows + 2u * gate->pairs_at[i]; m->pairs = gate->pairs[i]; m->out = out + gate->out_at[i];
        m->stride = stride != 0 ? stride[i] : gate->out_rows[i];
    }
    c.count = gate->count;
    return arm_base__zzpackage_fast_gemm(&c, values, columns, overflowed);
}
static void nn_arm_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                                   const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    if (arm_base__zzpackage_fast_groups(out, &gate, values, rows, 0, columns, overflowed)) return;
    arm_base__zzpackage_arm_say("fastGEMMfloat grouped pairs", "the fit, or few pairs: the exact GEMM", gate.count ? gate.d[0] : 0u, gate.count ? gate.out_rows[0] : 0u, columns);
    bool widths = gate.count != 0u && gate.count <= NN__EXPERT_GROUPS__MAX;
    for (uint64_t i = 0u; widths && i < gate.count; ++i) widths = gate.d[i] == 4u || gate.d[i] == 8u;
    if (widths) nn_arm_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
    else nn_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
}
static void nn_arm_base__matrix__matrix_multiply_fast_fp16_fp16_fp16(uint16_t* out, const uint16_t* a, const uint16_t* b, uint64_t rows, uint64_t columns,
                                                                    uint64_t inner, unsigned int* overflowed) {
    const uint32_t* pairs = arm_base__zzpackage_identity_pairs(rows);
    if (pairs != 0 && rows != 0u
     && arm_base__zzprivate_fast_one(16u, out, 0, (const uint8_t*)(const void*)b, columns * inner * 2u, 0, 0u, a, pairs, 0, rows, columns, inner, overflowed)) return;
    arm_base__zzpackage_arm_say("fastGEMMfloat halves", "the fit, or few pairs: the exact GEMM", 16u, columns, inner);
    if (pairs != 0 && rows != 0u && arm_base__zzpackage_gemm_fit(16u, inner)) {
        nn_arm_base__expert__rows(out, (const uint8_t*)(const void*)b, columns * inner * 2u, 0, 0u, a, pairs, rows, 16u, columns, inner, overflowed);
        return;
    }
    nn_base__matrix__matrix_multiply_fast_fp16_fp16_fp16(out, a, b, rows, columns, inner, overflowed);
}

#endif /* SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_FAST_CUH */
