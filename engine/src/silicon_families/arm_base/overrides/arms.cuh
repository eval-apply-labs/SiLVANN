#ifndef SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_ARMS_CUH
#define SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_ARMS_CUH
/* ══ THE PRODUCT ARMS — the Arm families ════════════════════════════════════════════════════════════════════════════════
 * Internal switches in front of the exact product doors a model reaches, for measuring NN-314's three paths in a model, the
 *   same as x86_avx2's (the processors' families read one set of names):
 *   · `SILVANN_CPU_FAST_INT8=1` — every coded product at 4 or 8 bits, a site's rows (a prompt's) and its positions (a decode's)
 *     both, to nn's int8 doors (▶ int8.cuh), so a site is one arithmetic in its two forms (⚖ 2026-12-21, NN-314: the defun's
 *     choice per site, the same in both forms and on every worker);
 *   · `SILVANN_CPU_FAST_GEMM=1` — a site's rows to nn's fast float doors (▶ fast.cuh), its positions staying exact (⚖ 2026-12-21:
 *     decode never uses fast float).
 *   Off, each door is the exact one as it ships; `SILVANN_CPU_FAST_INT8` is taken over `SILVANN_CPU_FAST_GEMM`. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include <stdlib.h>
#include "int8.cuh"         /* fastGEMMint8 and fastGEMVint8 */
#include "fast.cuh"         /* fastGEMMfloat */

/* `SILVANN_CPU_FAST_INT8=1` (internal): whether a site's products go to the int8 doors. */
static inline bool arm_base__zzprivate_int8_arm(void) {
    static int int8 = 0;
    return int8 != 0;
}
/* `SILVANN_CPU_FAST_GEMM=1` (internal): whether a site's rows go to the fast float doors. */
static inline bool arm_base__zzprivate_fast_arm(void) {
    static int fast = 0;
    return fast != 0;
}
/* Whether every group is at 4 or 8 bits. */
static inline bool arm_base__zzprivate_int8_widths(const uint64_t* d, uint64_t count) {
    if (count == 0u || count > NN__EXPERT_GROUPS__MAX) return false;
    for (uint64_t i = 0u; i < count; ++i) if (d[i] != 4u && d[i] != 8u) return false;
    return true;
}

static void nn_arm_base__expert__rows_arm(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                          const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t d, uint64_t out_rows,
                                          uint64_t columns, unsigned int* overflowed) {
    if (arm_base__zzprivate_int8_arm() && (d == 4u || d == 8u)) {
        (d == 8u ? nn_arm_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16 : nn_arm_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16)(
            out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
        return;
    }
    if (arm_base__zzprivate_fast_arm() && (d == 4u || d == 8u)) {
        (d == 8u ? nn_arm_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16 : nn_arm_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16)(
            out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
        return;
    }
    nn_arm_base__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, d, out_rows, columns, overflowed);
}
static void nn_arm_base__expert__rows_sum_arm(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                              const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t d,
                                              uint64_t out_rows, uint64_t columns) {
    if (arm_base__zzprivate_int8_arm() && (d == 4u || d == 8u)) {
        (d == 8u ? nn_arm_base__expert__rows_sum_fast_int8_tq8 : nn_arm_base__expert__rows_sum_fast_int8_tq4)(
            acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
        return;
    }
    if (arm_base__zzprivate_fast_arm() && (d == 4u || d == 8u)) {
        (d == 8u ? nn_arm_base__expert__rows_sum_fast_tq8 : nn_arm_base__expert__rows_sum_fast_tq4)(
            acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
        return;
    }
    nn_arm_base__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns);
}
/* A layer's experts' gates and ups: every group at 4 or 8 bits to the int8 GEMM in one call; else nn's int8 door a group. */
static void nn_arm_base__matrix__matrix_multiply_grouped_pairs_arm(uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows,
                                                                   uint64_t columns, unsigned int* overflowed) {
    if (!arm_base__zzprivate_int8_arm() && arm_base__zzprivate_fast_arm() && arm_base__zzprivate_int8_widths(gate.d, gate.count)) {
        nn_arm_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
        return;
    }
    if (!arm_base__zzprivate_int8_arm() || !arm_base__zzprivate_int8_widths(gate.d, gate.count)) {
        nn_arm_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
        return;
    }
    arm_base__tqint8_call c = {};
    bool fit = true;
    for (uint64_t i = 0u; i < gate.count; ++i) {
        arm_base__tqint8_matrix* m = &c.m[i];
        m->codes = (const uint8_t*)(uintptr_t)gate.codes[i]; m->luts = (const uint8_t*)(uintptr_t)gate.luts[i]; m->out_rows = gate.out_rows[i];
        m->d = gate.d[i]; m->rows = rows + 2u * gate.pairs_at[i]; m->pairs = gate.pairs[i]; m->out = out + gate.out_at[i]; m->stride = gate.out_rows[i];
        fit = fit && arm_base__zzpackage_tqint8_fit(gate.d[i], columns, 0u, ~0ull, ~0ull);
    }
    c.count = gate.count;
    if (fit && arm_base__zzpackage_tqint8_gemm(&c, values, columns, overflowed)) return;
    arm_base__zzpackage_arm_say("the grouped pairs in int8", "the fit, or x not finite", gate.d[0], gate.out_rows[0], columns);
    for (uint64_t i = 0u; i < gate.count; ++i) {
        const uint64_t row_bytes = columns * gate.d[i] / 8u;
        (gate.d[i] == 8u ? nn_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16 : nn_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16)(
            out + gate.out_at[i], (const uint8_t*)(uintptr_t)gate.codes[i], gate.out_rows[i] * row_bytes, (const uint8_t*)(uintptr_t)gate.luts[i],
            gate.out_rows[i] * 2u, values, rows + 2u * gate.pairs_at[i], gate.pairs[i], gate.out_rows[i], columns, overflowed);
    }
}
/* The groups over `length` inputs through the fast float tile, input `k` the pair `(k, k)`, each group's answers `out_stride`
 *   apart or its inputs one after another. False where it cannot be run here, nothing written. */
static inline bool arm_base__zzprivate_fast_inputs(uint16_t* out, const nn__matrix_groups* gate, const uint16_t* values, uint64_t columns,
                                                   uint64_t length, uint64_t out_stride, unsigned int* overflowed) {
    const uint32_t* inputs = arm_base__zzpackage_identity_pairs(length);
    if (inputs == 0 || length == 0u) return length == 0u;
    nn__expert_groups g = {};
    uint64_t stride[NN__EXPERT_GROUPS__MAX];
    for (uint64_t i = 0u; i < gate->count && i < NN__EXPERT_GROUPS__MAX; ++i) {
        g.codes[i] = gate->codes[i]; g.luts[i] = gate->luts[i]; g.out_rows[i] = gate->rows[i]; g.d[i] = gate->d[i];
        g.out_at[i] = gate->out_at[i]; g.pairs_at[i] = 0u; g.pairs[i] = length;
        stride[i] = out_stride != 0u ? out_stride : gate->rows[i];
    }
    g.count = gate->count;
    return arm_base__zzpackage_fast_groups(out, &g, values, inputs, stride, columns, overflowed);
}
/* The groups over `length` inputs (a prompt's rows through a layer's projections): the inputs as the int8 GEMM's pairs, input `k`
 *   the pair `(k, k)`, its answers `out_stride` apart or each group's inputs one after another; else nn's int8 GEMV door an input. */
static void nn_arm_base__matrix__matrix_multiply_grouped_arm(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                             uint64_t length, uint64_t out_stride, unsigned int* overflowed) {
    if (!arm_base__zzprivate_int8_arm() && arm_base__zzprivate_fast_arm() && arm_base__zzprivate_int8_widths(gate.d, gate.count)
     && arm_base__zzprivate_fast_inputs(out, &gate, values, columns, length, out_stride, overflowed)) return;
    if (!arm_base__zzprivate_int8_arm() || !arm_base__zzprivate_int8_widths(gate.d, gate.count)) {
        nn_arm_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16(out, gate, values, columns, length, out_stride, overflowed);
        return;
    }
    if (length == 0u) return;
    const uint32_t* inputs = arm_base__zzpackage_identity_pairs(length);
    if (inputs != 0) {
        arm_base__tqint8_call c = {};
        bool fit = true;
        for (uint64_t i = 0u; i < gate.count; ++i) {
            arm_base__tqint8_matrix* m = &c.m[i];
            m->codes = (const uint8_t*)(uintptr_t)gate.codes[i]; m->luts = (const uint8_t*)(uintptr_t)gate.luts[i]; m->out_rows = gate.rows[i];
            m->d = gate.d[i]; m->rows = inputs; m->pairs = length; m->out = out + gate.out_at[i]; m->stride = out_stride != 0u ? out_stride : gate.rows[i];
            fit = fit && arm_base__zzpackage_tqint8_fit(gate.d[i], columns, 0u, ~0ull, ~0ull);
        }
        c.count = gate.count;
        if (fit && arm_base__zzpackage_tqint8_gemm(&c, values, columns, overflowed)) return;
    }
    arm_base__zzpackage_arm_say("the grouped GEMM over inputs in int8", "the fit, or x not finite", gate.d[0], gate.rows[0], columns);
    for (uint64_t k = 0u; k < length; ++k) {
        uint16_t* o = out;
        const nn__matrix_groups gk = nn__matrix_groups__input(&gate, &o, k, out_stride);
        nn_arm_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(o, gk, values + k * columns, columns, overflowed);
    }
}
static void nn_arm_base__vector__matrix_multiply_vector_arm(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                            uint64_t scales_room, const uint16_t* values, uint64_t d, uint64_t rows, uint64_t columns,
                                                            unsigned int* overflowed) {
    if (arm_base__zzprivate_int8_arm() && (d == 4u || d == 8u)) {
        nn_arm_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, d, rows, columns, overflowed);
        return;
    }
    nn_arm_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, d, rows, columns, overflowed);
}
static void nn_arm_base__vector__matrix_multiply_vector_grouped_arm(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                    unsigned int* overflowed) {
    if (arm_base__zzprivate_int8_arm() && arm_base__zzprivate_int8_widths(gate.d, gate.count)) {
        nn_arm_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
        return;
    }
    nn_arm_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
}
static void nn_arm_base__vector__matrix_multiply_vector_grouped_sum_arm(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                        const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                        uint64_t columns, unsigned int* overflowed) {
    if (arm_base__zzprivate_int8_arm() && arm_base__zzprivate_int8_widths(gate.d, gate.count)) {
        nn_arm_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    nn_arm_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
}
/* The weighted sum over `length` inputs (a shared expert's down over a chunk's rows): each input through the int8 sum's door, so
 *   the site's rows are the arithmetic its positions are. */
static void arm_base__zzprivate_groups_sum_inputs_arm(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                      uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride, const uint16_t* residual,
                                                      uint64_t residual_stride, uint64_t rows, uint64_t columns, uint64_t length, unsigned int* overflowed) {
    if (!arm_base__zzprivate_int8_arm() || !arm_base__zzprivate_int8_widths(gate.d, gate.count)) {
        arm_base__zzpackage_grouped_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual, residual_stride,
                                               rows, columns, length, overflowed);
        return;
    }
    for (uint64_t k = 0u; k < length; ++k)
        nn_arm_base__vector__matrix_multiply_vector_grouped_sum_arm(out + k * out_stride, gate, values + k * values_stride, weight + k * weight_stride,
                                                                    residual + k * residual_stride, rows, columns, overflowed);
}
static void nn_arm_base__matrix__matrix_multiply_grouped_sum_tq8_arm(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                                     uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                                     const uint16_t* residual, uint64_t residual_stride, uint64_t rows, uint64_t columns,
                                                                     uint64_t length, unsigned int* overflowed) {
    arm_base__zzprivate_groups_sum_inputs_arm(out, out_stride, gate, values, values_stride, weight, weight_stride, residual, residual_stride, rows,
                                              columns, length, overflowed);
}
static void nn_arm_base__matrix__matrix_multiply_grouped_sum_tq4_arm(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                                     uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                                     const uint16_t* residual, uint64_t residual_stride, uint64_t rows, uint64_t columns,
                                                                     uint64_t length, unsigned int* overflowed) {
    arm_base__zzprivate_groups_sum_inputs_arm(out, out_stride, gate, values, values_stride, weight, weight_stride, residual, residual_stride, rows,
                                              columns, length, overflowed);
}

#endif /* SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_ARMS_CUH */
