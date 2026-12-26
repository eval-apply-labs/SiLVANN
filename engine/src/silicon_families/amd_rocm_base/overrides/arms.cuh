#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_ARMS_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_ARMS_CUH
/* ══ THE PRODUCT ARMS — amd_rocm_base ═══════════════════════════════════════════════════════════════════════════════════
 * Two internal switches in front of the exact product doors a model reaches, for measuring NN-314's three paths in a model:
 *   · `SILVANN_AMD_FAST_INT8=1` — every coded product at 4 or 8 bits, a site's rows (a prompt's) and its positions (a
 *     decode's) both, to nn's int8 doors (▶ int8.cuh), so a site is one arithmetic in its two forms (⚖ 2026-12-21, NN-314:
 *     the defun's choice per site, the same in both forms and on every worker);
 *   · `SILVANN_AMD_FAST_GEMM=1` — a site's rows to nn's fast float doors (▶ fast.cuh), its positions staying exact (⚖ 2026-12-21:
 *     decode never uses fast float).
 *   Off, each door is the exact one as it ships. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "expert.cuh"       /* the exact GEMM doors */
#include "turboquant.cuh"   /* the exact GEMV doors */
#include "int8.cuh"         /* fastGEMMint8 and fastGEMVint8 */
#include "fast.cuh"         /* the fast float GEMM */

/* `SILVANN_AMD_FAST_GEMM=1` (internal): whether a site's rows go to the fast float doors. */
static inline bool amd_rocm_base__zzprivate_fast_arm(void) {
    static int fast = 0;
    return fast != 0;
}

static void nn_amd_rocm_base__expert__rows_arm(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                               const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t d, uint64_t out_rows,
                                               uint64_t columns, unsigned int* overflowed) {
    if (amd_rocm_base__zzpackage_int8_arm() && (d == 4u || d == 8u)) {
        (d == 8u ? nn_amd_rocm_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16 : nn_amd_rocm_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16)(
            out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
        return;
    }
    if (amd_rocm_base__zzprivate_fast_arm() && (d == 4u || d == 8u)) {
        (d == 8u ? nn_amd_rocm_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16 : nn_amd_rocm_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16)(
            out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
        return;
    }
    nn_amd_rocm_base__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, d, out_rows, columns, overflowed);
}
static void nn_amd_rocm_base__expert__rows_sum_arm(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                   const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t d,
                                                   uint64_t out_rows, uint64_t columns) {
    if (amd_rocm_base__zzpackage_int8_arm() && (d == 4u || d == 8u)) {
        (d == 8u ? nn_amd_rocm_base__expert__rows_sum_fast_int8_tq8 : nn_amd_rocm_base__expert__rows_sum_fast_int8_tq4)(
            acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
        return;
    }
    if (amd_rocm_base__zzprivate_fast_arm() && (d == 4u || d == 8u)) {
        (d == 8u ? nn_amd_rocm_base__expert__rows_sum_fast_tq8 : nn_amd_rocm_base__expert__rows_sum_fast_tq4)(
            acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
        return;
    }
    nn_amd_rocm_base__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns);
}
/* A layer's experts' gates and ups: every group at 4 or 8 bits to the int8 tile, a launch a width; else nn's int8 door a group. */
static void nn_amd_rocm_base__matrix__matrix_multiply_grouped_pairs_arm(uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows,
                                                                        uint64_t columns, unsigned int* overflowed) {
    bool widths = gate.count != 0u && gate.count <= NN__EXPERT_GROUPS__MAX;
    for (uint64_t i = 0u; widths && i < gate.count; ++i) widths = gate.d[i] == 4u || gate.d[i] == 8u;
    if (widths && !amd_rocm_base__zzpackage_int8_arm() && amd_rocm_base__zzprivate_fast_arm()) {
        nn_amd_rocm_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
        return;
    }
    if (!widths || !amd_rocm_base__zzpackage_int8_arm()) {
        nn_amd_rocm_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
        return;
    }
    if (amd_rocm_base__zzpackage_int8_gemm(out, 0, &gate, values, rows, 0, columns, 0u, overflowed)) return;
    for (uint64_t i = 0u; i < gate.count; ++i) {
        const uint64_t row_bytes = columns * gate.d[i] / 8u;
        (gate.d[i] == 8u ? nn_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16 : nn_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16)(
            out + gate.out_at[i], (const uint8_t*)(uintptr_t)gate.codes[i], gate.out_rows[i] * row_bytes, (const uint8_t*)(uintptr_t)gate.luts[i],
            gate.out_rows[i] * 2u, values, rows + 2u * gate.pairs_at[i], gate.pairs[i], gate.out_rows[i], columns, overflowed);
    }
}
/* The groups over `length` inputs (a prompt's rows through a layer's projections): the inputs as the tile's pairs, input `k`
 *   the pair `(k, k)`, its answers `out_stride` apart or each group's one input after another; else nn's int8 GEMV door an input. */
static void nn_amd_rocm_base__matrix__matrix_multiply_grouped_arm(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                  uint64_t length, uint64_t out_stride, unsigned int* overflowed) {
    const bool int8 = amd_rocm_base__zzpackage_int8_arm(), fast = !int8 && amd_rocm_base__zzprivate_fast_arm();
    if ((!int8 && !fast) || !amd_rocm_base__zzpackage_int8_widths(&gate)) {
        nn_amd_rocm_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16(out, gate, values, columns, length, out_stride, overflowed);
        return;
    }
    if (length == 0u) return;
    const uint32_t* inputs = length <= 0xFFFFFFFFull ? amd_rocm_base__zzpackage_int8_inputs(length) : 0;
    if (inputs != 0) {
        nn__expert_groups g = {};
        for (uint64_t i = 0u; i < gate.count; ++i) {
            g.codes[i] = gate.codes[i]; g.luts[i] = gate.luts[i]; g.out_rows[i] = gate.rows[i]; g.d[i] = gate.d[i];
            g.out_at[i] = gate.out_at[i]; g.pairs_at[i] = 0u; g.pairs[i] = length;
        }
        g.count = gate.count;
        if (fast ? amd_rocm_base__zzpackage_fast_gemm(out, 0, &g, values, inputs, 0, columns, out_stride, overflowed)
                 : amd_rocm_base__zzpackage_int8_gemm(out, 0, &g, values, inputs, 0, columns, out_stride, overflowed)) return;
    }
    if (fast) {                                              /* nn's fast body an input: the exact door's own */
        nn_amd_rocm_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16(out, gate, values, columns, length, out_stride, overflowed);
        return;
    }
    for (uint64_t k = 0u; k < length; ++k) {
        uint16_t* o = out;
        const nn__matrix_groups gk = nn__matrix_groups__input(&gate, &o, k, out_stride);
        nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(o, gk, values + k * columns, columns, overflowed);
    }
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_arm(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                 uint64_t scales_room, const uint16_t* values, uint64_t d, uint64_t rows, uint64_t columns,
                                                                 unsigned int* overflowed) {
    if (amd_rocm_base__zzpackage_int8_arm() && (d == 4u || d == 8u)) {
        nn_amd_rocm_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, d, rows, columns,
                                                                                  overflowed);
        return;
    }
    nn_amd_rocm_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, d, rows, columns, overflowed);
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_arm(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                         unsigned int* overflowed) {
    if (amd_rocm_base__zzpackage_int8_arm() && amd_rocm_base__zzpackage_int8_widths(&gate)) {
        nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
        return;
    }
    nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_arm(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                             const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                             uint64_t columns, unsigned int* overflowed) {
    if (amd_rocm_base__zzpackage_int8_arm() && amd_rocm_base__zzpackage_int8_widths(&gate)) {
        nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
}


#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_ARMS_CUH */
