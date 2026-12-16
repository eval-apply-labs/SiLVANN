#ifndef SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL2_BASE_OVERRIDES_NN_CUH
#define SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL2_BASE_OVERRIDES_NN_CUH
/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include <stdlib.h>                          /* getenv, for the shape asked for */
#include <string.h>                          /* memset, for a tile job built on the stack; strcmp */
/* ══ ⭐⭐ OVERRIDES — THE DOORS THIS FAMILY RUNS FASTER THAN THE GENERIC BODY ══════════════════════════
 * The host side of `kernels.cuh` beside this: each function has its door's signature, takes its place in nn's table
 * (`khronos_opencl2_base__override_doors`, called from `../../entry.cuh` once the table is built) and launches its kernel by
 * name. ⛳ EVERY ONE FALLS BACK TO nn's GENERIC DOOR for what it does not cover — another width, columns that are not
 * whole blocks of 32 or wider than a work-group holds, codes that are not 8-byte aligned — so an override can only ever
 * be faster, never different in what it accepts, and deleting this folder loses nothing but speed. ▶ the ROCm family's
 * own, which these follow in shape. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP      256u     /* lanes a work-group: four sub-groups of 64 on the MI50 */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROWS       4u       /* rows a work-group takes at a time, a sub-group each, where they are 64 */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_HOST_COLS  8192u    /* the kernels' `KHRONOS_OPENCL2_BASE__ZZPRIVATE_COLS_MAX` */

/* ⭐ THE WORK-GROUPS THE DEVICE RUNS AT ONCE — its compute units, a few each. A work-group stages `x` in local memory
 *   before its first row, so a grid larger than the device holds paid that again for every group that followed, for a
 *   row or two each (▶ the ROCm family's `zzpackage_resident`, where it measured 158 -> 73 us). Kept per thread. */
/* `MEASURED` on the MI50 (test/src_gemv_27b_bench.cpp, 1/2/3/4/8 a unit): three is the best for every 27B shape — the
 * out-projection 114/88/84/97/97 us. `ASSUMED` for other devices, an Intel iGPU's units among them: what would change it
 * is a device whose work-groups a unit differ, and a run of the bench there settles it. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_EACH  3u
static inline uint32_t khronos_opencl2_base__zzprivate_resident(void) {
    static __thread uint32_t seen_device = 0xFFFFFFFFu, seen = 0u;
    khronos_opencl2_base__state* s = khronos_opencl2_base__zzpackage_up();
    const uint32_t device = sys_khronos_opencl2_base__device__bound();
    if (s == 0 || device >= s->count) return NN__KERNELS__BLOCKS_MAX;
    if (device != seen_device) {
        cl_uint units = 0u;
        if (clGetDeviceInfo(s->device[device], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof units, &units, 0) != CL_SUCCESS || units == 0u) units = 1u;
        seen = (uint32_t)units * KHRONOS_OPENCL2_BASE__ZZPRIVATE_EACH; seen_device = device;
    }
    return seen;
}
/* As many work-groups as `rows` needs at four a group, up to what the device runs at once. */
static inline uint32_t khronos_opencl2_base__zzprivate_groups_for(uint64_t rows) {
    const uint64_t want = (rows + KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROWS - 1u) / KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROWS;
    const uint32_t most = khronos_opencl2_base__zzprivate_resident();
    return want == 0u ? 1u : want < most ? (uint32_t)want : most;
}

/* A width these kernels read: 4 or 8 bits, whole blocks of 32 columns no wider than a work-group holds. */
static inline bool khronos_opencl2_base__zzprivate_cols_fit(uint64_t d, uint64_t columns) {
    return (d == 4u || d == 8u) && columns != 0u && columns % 32u == 0u && columns <= KHRONOS_OPENCL2_BASE__ZZPRIVATE_HOST_COLS;
}

/* ⭐ THE GEMV at 4 and 8 bits; anything else is the generic door. */
static void nn_khronos_opencl2_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                      const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                      uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__gemv")
     || !khronos_opencl2_base__zzprivate_cols_fit(bits, columns) || ((uint64_t)(uintptr_t)weights) % 8u != 0u
     || rows > weights_room / (columns * bits / 8u) || rows > scales_room / 2u) {
        nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed);
        return;
    }
    void* args[] = { &out, &weights, &scales, &values, &bits, &rows, &columns, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof weights, sizeof scales, sizeof values, sizeof bits, sizeof rows, sizeof columns, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__gemv", khronos_opencl2_base__zzprivate_groups_for(rows), KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP,
                        args, sizes, 8u);
}

/* Every group one these kernels read: 4 or 8 bits, 8-byte aligned codes, some rows. */
static inline bool khronos_opencl2_base__zzprivate_groups_fit(const nn__matrix_groups* gate, uint64_t columns) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX) return false;
    for (uint64_t i = 0u; i < gate->count; ++i)
        if (!khronos_opencl2_base__zzprivate_cols_fit(gate->d[i], columns) || gate->codes[i] % 8u != 0u || gate->rows[i] == 0u) return false;
    return true;
}

/* ⭐ THE GROUPED GEMV; anything else is the generic door. */
static void nn_khronos_opencl2_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                  unsigned int* overflowed) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__gemv_groups") || !khronos_opencl2_base__zzprivate_groups_fit(&gate, columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
        return;
    }
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    void* args[] = { &out, &gate, &values, &columns, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof gate, sizeof values, sizeof columns, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__gemv_groups", khronos_opencl2_base__zzprivate_groups_for(total), KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP,
                        args, sizes, 5u);
}
/* The groups over `n` inputs: each input through the one-input door above, its own kernel or nn's as that door's fit finds
 * it, so each input's answers are that door's bytes. */
static void nn_khronos_opencl2_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                  uint64_t columns, uint64_t length, uint64_t out_stride,
                                                                                  unsigned int* overflowed) {
    for (uint64_t k = 0u; k < length; ++k) {
        uint16_t* o = out;
        const nn__matrix_groups gk = nn__matrix_groups__input(&gate, &o, k, out_stride);
        nn_khronos_opencl2_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(o, gk, values + k * columns, columns, overflowed);
    }
}

/* ⭐ THE GROUPED GEMV ONTO A RESIDUAL; anything else is the generic door. Its kernel reads each group's `x` from global
 *   memory and holds none of it, so no width is too wide for it — the 27B's down projection is 17,408 columns, which the
 *   work-group's cap sent to the generic door. */
static inline bool khronos_opencl2_base__zzprivate_sum_fit(const nn__matrix_groups* gate, uint64_t columns) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % 32u != 0u) return false;
    for (uint64_t i = 0u; i < gate->count; ++i)
        if ((gate->d[i] != 4u && gate->d[i] != 8u) || gate->codes[i] % 8u != 0u || gate->rows[i] == 0u) return false;
    return true;
}
static void nn_khronos_opencl2_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                      const uint16_t* residual, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__gemv_groups_sum") || !khronos_opencl2_base__zzprivate_sum_fit(&gate, columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    void* args[] = { &out, &gate, &values, &weight, &residual, &rows, &columns, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof gate, sizeof values, sizeof weight, sizeof residual, sizeof rows, sizeof columns, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__gemv_groups_sum", khronos_opencl2_base__zzprivate_groups_for(rows), KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP,
                        args, sizes, 8u);
}
/* ⭐ THE WEIGHTED SUM OVER `length` INPUTS (NN-238, the shared down over a chunk's rows), a door a width: each input through
 *   the one-input door above, `out`, `values`, `weight` and `residual` each `k` strides on (in halves), a `weight_stride` 0
 *   one weight for all — input `k` that door's bytes, its own kernel or nn's as that door's fit test finds it, as nn's
 *   contract asks, and `length` inputs the cost of `length` one-input launches. One body answers both widths' doors: the
 *   one-input door reads each group's width from the groups. */
static void khronos_opencl2_base__zzprivate_grouped_sum_inputs(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                               uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                               const uint16_t* residual, uint64_t residual_stride, uint64_t rows, uint64_t columns,
                                                               uint64_t length, unsigned int* overflowed) {
    for (uint64_t k = 0u; k < length; ++k)
        nn_khronos_opencl2_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out + k * out_stride, gate, values + k * values_stride,
                                                                                         weight + k * weight_stride, residual + k * residual_stride,
                                                                                         rows, columns, overflowed);
}
static void nn_khronos_opencl2_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                                      const uint16_t* values, uint64_t values_stride,
                                                                                      const uint16_t* weight, uint64_t weight_stride,
                                                                                      const uint16_t* residual, uint64_t residual_stride,
                                                                                      uint64_t rows, uint64_t columns, uint64_t length,
                                                                                      unsigned int* overflowed) {
    khronos_opencl2_base__zzprivate_grouped_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual,
                                                       residual_stride, rows, columns, length, overflowed);
}
static void nn_khronos_opencl2_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                                      const uint16_t* values, uint64_t values_stride,
                                                                                      const uint16_t* weight, uint64_t weight_stride,
                                                                                      const uint16_t* residual, uint64_t residual_stride,
                                                                                      uint64_t rows, uint64_t columns, uint64_t length,
                                                                                      unsigned int* overflowed) {
    khronos_opencl2_base__zzprivate_grouped_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual,
                                                       residual_stride, rows, columns, length, overflowed);
}

/* ⭐ THE ROTATION of whole 512-blocks, and of the widths nn's door ladders — 512-blocks, then a 256, then a 128 (Inkling 2's
 * 2,304) — `out` apart from `in`; anything else is the generic door. */
static void nn_khronos_opencl2_base__vector__hadamard_rotate(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t length,
                                                      unsigned int* overflowed) {
    const bool apart = out + length <= in || in + length <= out;
    const bool ladder = length % 512u != 0u && length % 128u == 0u && (length > 512u || length == 128u || length == 256u);
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__rotate") || length == 0u || (length % 512u != 0u && !ladder) || !apart) {
        nn_base__vector__hadamard_rotate(out, in, sign, length, overflowed);
        return;
    }
    const uint64_t whole = length / 512u, rest = length - whole * 512u;
    const uint64_t units = whole + (rest >= 256u ? 1u : 0u) + (rest % 256u != 0u ? 1u : 0u);
    const uint32_t groups = units < NN__KERNELS__BLOCKS_MAX ? (uint32_t)units : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &in, &sign, &length, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof in, sizeof sign, sizeof length, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__rotate", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 5u);
}

/* Whether `n` halves at `a` and `m` at `b` share none. */
static inline bool khronos_opencl2_base__zzprivate_apart(const uint16_t* first, uint64_t length, const uint16_t* second, uint64_t m) {
    return first + length <= second || second + m <= first;
}
/* Whether a row of `n` is one this family's rotation takes: whole 512-blocks, or the ladder's widths (▶ above). */
static inline bool khronos_opencl2_base__zzprivate_rotates(uint64_t length) {
    return length != 0u && (length % 512u == 0u || (length % 128u == 0u && (length > 512u || length == 128u || length == 256u)));
}

/* ⭐ THE ROTATION OF ROWS — each its own ladder, as the rotation of one — in one launch; anything else is the generic door. */
static void nn_khronos_opencl2_base__matrix__hadamard_ladder(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t columns,
                                                              uint64_t rows, unsigned int* overflowed) {
    const uint64_t n = columns * rows;
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__rotate_rows") || rows == 0u
     || !khronos_opencl2_base__zzprivate_rotates(columns) || !(out + n <= in || in + n <= out)) {
        nn_base__matrix__hadamard_ladder(out, in, sign, columns, rows, overflowed);
        return;
    }
    const uint64_t rest = columns % 512u, units = rows * (columns / 512u + (rest >= 256u ? 1u : 0u) + (rest % 256u != 0u ? 1u : 0u));
    const uint32_t groups = units < NN__KERNELS__BLOCKS_MAX ? (uint32_t)units : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &in, &sign, &columns, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof in, sizeof sign, sizeof columns, sizeof rows, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__rotate_rows", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 6u);
}

/* ⭐ THE NORM AND ITS ROTATION, AND TWO NORMS AND THEIR PAIR'S — ONE LAUNCH EACH, nn's bits (▶ kernels.cuh's
 *   `norm_rotate`): a row no wider than a lane's `HELD` take, a row (or a pair) this family's rotation takes, `o` and `rot`
 *   apart from each other and from everything the kernel reads — its work-groups each read the whole rows while the others
 *   write, so a row normed in place, which nn's one work-group allows, is nn's door here. Anything else is nn's door. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_HOST_NORM_HELD  16u    /* kernels.cuh's `NORM_HELD` */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_HOST        512u   /* the signs a block of the rotation reads, at most */
static inline bool khronos_opencl2_base__zzprivate_norm_rotate(uint16_t* rotated, uint16_t* out, const uint16_t* first, const uint16_t* second,
                                                              const uint16_t* weight, const uint16_t* sign, uint64_t length, uint64_t rows,
                                                              float epsilon, unsigned int* overflowed) {
    const uint64_t m = rows * length;
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__norm_rotate")
     || length > KHRONOS_OPENCL2_BASE__ZZPRIVATE_HOST_NORM_HELD * KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP
     || !khronos_opencl2_base__zzprivate_rotates(m) || !khronos_opencl2_base__zzprivate_apart(rotated, m, out, m))
        return false;
    const uint16_t* reads[4] = { first, weight, sign, second };
    const uint64_t lengths[4] = { length, length, KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_HOST, length };
    for (uint32_t i = 0u; i < (rows > 1u ? 4u : 3u); ++i)
        if (!khronos_opencl2_base__zzprivate_apart(rotated, m, reads[i], lengths[i]) || !khronos_opencl2_base__zzprivate_apart(out, m, reads[i], lengths[i]))
            return false;
    const uint64_t rest = m % 512u, units = m / 512u + (rest >= 256u ? 1u : 0u) + (rest % 256u != 0u ? 1u : 0u);
    const uint32_t groups = units < NN__KERNELS__BLOCKS_MAX ? (uint32_t)units : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &rotated, &out, &first, &second, &weight, &sign, &length, &rows, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof rotated, sizeof out, sizeof first, sizeof second, sizeof weight, sizeof sign, sizeof length, sizeof rows, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__norm_rotate", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 10u);
    return true;
}
static void nn_khronos_opencl2_base__vector__rmsnorm_hadamard_rotate(uint16_t* rotated, uint16_t* out, const uint16_t* values, const uint16_t* weight,
                                                        const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    if (!khronos_opencl2_base__zzprivate_norm_rotate(rotated, out, values, values, weight, sign, length, 1u, epsilon, overflowed))
        nn_base__vector__rmsnorm_hadamard_rotate(rotated, out, values, weight, sign, length, epsilon, overflowed);
}
static void nn_khronos_opencl2_base__vector__rmsnorm_pair_hadamard_rotate(uint16_t* rotated, uint16_t* out, const uint16_t* first, const uint16_t* second,
                                                             const uint16_t* weight, const uint16_t* sign, uint64_t length, float epsilon,
                                                             unsigned int* overflowed) {
    if (!khronos_opencl2_base__zzprivate_norm_rotate(rotated, out, first, second, weight, sign, length, 2u, epsilon, overflowed))
        nn_base__vector__rmsnorm_pair_hadamard_rotate(rotated, out, first, second, weight, sign, length, epsilon, overflowed);
}

/* ⭐ A LEARNED QUERY'S MIX (▶ kernels.cuh's `nn__vector__attention_states`): rows of whole groups of 8, no wider than a lane's groups
 *   hold, every row 16-byte aligned, `o` apart from what it reads, at most nn's states; anything else is the generic door. */
static void nn_khronos_opencl2_base__vector__attention_states(uint16_t* out, const uint16_t* q, const uint16_t* states, const uint16_t* current,
                                                          uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current,
                                                          float epsilon, unsigned int* overflowed) {
    const uint64_t count = rows + (with_current != 0u ? 1u : 0u), span = queries * width;
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__attention_states") || queries == 0u || width == 0u
     || width % 8u != 0u || width > 8u * 2u * KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP || count == 0u || count > NN__ATTENTION__STATES_MAX
     || ((uint64_t)(uintptr_t)out) % 16u != 0u || ((uint64_t)(uintptr_t)q) % 16u != 0u
     || (rows != 0u && ((uint64_t)(uintptr_t)states) % 16u != 0u) || (with_current != 0u && ((uint64_t)(uintptr_t)current) % 16u != 0u)
     || !khronos_opencl2_base__zzprivate_apart(out, span, q, span)
     || (rows != 0u && !khronos_opencl2_base__zzprivate_apart(out, span, states, rows * width))
     || (with_current != 0u && !khronos_opencl2_base__zzprivate_apart(out, span, current, width))) {
        nn_base__vector__attention_states(out, q, states, current, queries, width, rows, with_current, epsilon, overflowed);
        return;
    }
    /* each query's row in slices of 32 groups of 8, a work-group a slice: `MEASURED` on node03's MI50 at Inkling 2's three
     * shapes, 64 the same, 16 and a work-group a query slower (measurements/2026-11-24_nn207_inkling2_rates_node03.md ㉒) */
    uint64_t slices = (width / 8u + 31u) / 32u;
    const uint64_t tasks = queries * slices;
    const uint32_t groups = tasks < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tasks : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &q, &states, &current, &queries, &width, &rows, &with_current, &slices, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof q, sizeof states, sizeof current, sizeof queries, sizeof width, sizeof rows, sizeof with_current,
                             sizeof slices, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__attention_states", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 11u);
}

/* ⭐ ATTENTION'S RESIDUAL PASSES; anything a kernel cannot take is the generic door. */
static void nn_khronos_opencl2_base__vector__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                        uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__attention_weights") || key_value_heads == 0u || query_heads % key_value_heads != 0u
     || head_dimension == 0u) {
        nn_base__vector__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    void* args[] = { &scores, &residual, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &length };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length };
    const uint32_t groups = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    nn__silicon__launch(0, "khronos_opencl2_base__attention_weights", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 8u);
}
static void nn_khronos_opencl2_base__vector__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                             uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__attention_mix") || key_value_heads == 0u || query_heads % key_value_heads != 0u
     || head_dimension == 0u) {
        nn_base__vector__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    void* args[] = { &residual, &scores, &values, &query_heads, &key_value_heads, &head_dimension, &length };
    const size_t sizes[] = { sizeof residual, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length };
    const uint32_t groups = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    nn__silicon__launch(0, "khronos_opencl2_base__attention_mix", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 7u);
}

/* ⭐ A PROMPT'S ROWS AGAINST A MATRIX, IN TILES (`kernels.cuh`). Each matrix is checked as the generic body would — 4 or 8
 *   bits, whole slices of 32 columns, the rows its rooms hold — and the shape is the one its pairs want; false sends the
 *   caller to nn's generic door. */
static inline bool khronos_opencl2_base__zzprivate_tiles(nn__expert_groups* gate, uint16_t* out, float* acc, const uint16_t* values,
                                                    const uint32_t* rows, const uint16_t* weight, uint64_t columns, unsigned int* overflowed) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__tile_wide") || !khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__tile_few")
     || gate->count == 0u || gate->count > NN__EXPERT_GROUPS__MAX || columns == 0u || columns % 32u != 0u)
        return false;
    uint64_t most = 0u;
    for (uint64_t i = 0u; i < gate->count; ++i) {
        if ((gate->d[i] != 4u && gate->d[i] != 8u) || gate->out_rows[i] == 0u || gate->codes[i] % 2u != 0u) return false;
        if (gate->pairs[i] > most) most = gate->pairs[i];
    }
    const bool few = most <= 16u;
    const uint64_t TP = few ? 16u : 64u;
    uint64_t tiles = 0u;
    for (uint64_t i = 0u; i < gate->count; ++i) tiles += ((gate->out_rows[i] + 63u) / 64u) * ((gate->pairs[i] + TP - 1u) / TP);
    if (tiles == 0u) return true;
    const uint32_t groups = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { gate, &out, &acc, &values, &rows, &weight, &columns, &overflowed };
    const size_t sizes[] = { sizeof *gate, sizeof out, sizeof acc, sizeof values, sizeof rows, sizeof weight, sizeof columns, sizeof overflowed };
    nn__silicon__launch(0, few ? "khronos_opencl2_base__tile_few" : "khronos_opencl2_base__tile_wide", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP,
                        args, sizes, 8u);
    return true;
}
/* One matrix's call as a tile job, its rooms checked first. */
static inline bool khronos_opencl2_base__zzprivate_tiles_one(uint16_t* out, float* acc, const uint8_t* weights, uint64_t weights_room,
                                                        const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows,
                                                        const uint16_t* weight, uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns,
                                                        unsigned int* overflowed) {
    const uint64_t row_bytes = columns * d / 8u;
    if (count == 0u || row_bytes == 0u || out_rows > weights_room / row_bytes || out_rows > scales_room / 2u) return false;
    nn__expert_groups g;
    memset(&g, 0, sizeof g);
    g.codes[0] = (uint64_t)(uintptr_t)weights; g.luts[0] = (uint64_t)(uintptr_t)scales; g.out_rows[0] = out_rows; g.d[0] = d;
    g.pairs[0] = count; g.count = 1u;
    return khronos_opencl2_base__zzprivate_tiles(&g, out, acc, values, rows, weight, columns, overflowed);
}
static void nn_khronos_opencl2_base__expert__rows(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                  uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t d,
                                                  uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    if (khronos_opencl2_base__zzprivate_tiles_one(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, d, out_rows, columns, overflowed)) return;
    nn_base__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, d, out_rows, columns, overflowed);
}
static void nn_khronos_opencl2_base__expert__rows_sum(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                      uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                      uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns) {
    if (khronos_opencl2_base__zzprivate_tiles_one(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns, 0)) return;
    nn_base__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns);
}
static void nn_khronos_opencl2_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows,
                                                    uint64_t columns, unsigned int* overflowed) {
    if (khronos_opencl2_base__zzprivate_tiles(&gate, out, 0, values, rows, 0, columns, overflowed)) return;
    nn_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
}

/* ⭐ A SAMPLER'S TOP K over more than `TOP_K_SHORT` values, one to `NN__VECTOR__TOP_K_MAX` picks, each its own word
 *   (`stride` not 0); anything else — a router's few among them — is the generic door. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_TOP_K_SHORT 1024u
static void nn_khronos_opencl2_base__vector__top_k(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, uint64_t length,
                                                   uint64_t k) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__top_k_long") || length <= KHRONOS_OPENCL2_BASE__ZZPRIVATE_TOP_K_SHORT
     || length > NN__KERNELS__INDEX_EXACT || k == 0u || k > NN__VECTOR__TOP_K_MAX || stride == 0u) {
        nn_base__vector__top_k(values, stride, weights, x, length, k);
        return;
    }
    void* args[] = { &values, &stride, &weights, &x, &length, &k };
    const size_t sizes[] = { sizeof values, sizeof stride, sizeof weights, sizeof x, sizeof length, sizeof k };
    nn__silicon__launch(0, "khronos_opencl2_base__top_k_long", 1u, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 6u);
}

/* ══ ⭐ A PROMPT'S ROWS THROUGH A LATENT'S ATTENTION AND KDA — `kernels.cuh`'s last section, nn's outputs to the bit ════════
 * ⛳ AN INTEGRATED GPU OR A DISCRETE CARD — the two shapes there: integrated where the device says its memory is the host's
 *   (`CL_DEVICE_HOST_UNIFIED_MEMORY`, asked once a card), and `SILVANN_OPENCL2_SHAPE=igpu` or `=discrete` asks for either —
 *   to check both shapes on one device. */
static inline bool khronos_opencl2_base__zzprivate_integrated(void) {
    static int kind[KHRONOS_OPENCL2_BASE__DEVICES_MAX];   /* 0 not yet asked, 1 discrete, 2 integrated */
    const char* say = getenv("SILVANN_OPENCL2_SHAPE");
    if (say && strcmp(say, "igpu") == 0) return true;
    if (say && strcmp(say, "discrete") == 0) return false;
    khronos_opencl2_base__state* s = khronos_opencl2_base__zzpackage_up();
    const uint32_t card = sys_khronos_opencl2_base__device__bound();
    if (s == 0 || card >= s->count) return false;
    if (kind[card] == 0) {
        cl_bool unified = CL_FALSE;
        kind[card] = clGetDeviceInfo(s->device[card], CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof unified, &unified, 0) == CL_SUCCESS
                  && unified == CL_TRUE ? 2 : 1;
    }
    return kind[card] == 2;
}
static inline uint32_t khronos_opencl2_base__zzprivate_blocks(uint64_t items) {
    return items == 0u ? 1u : items < NN__KERNELS__BLOCKS_MAX ? (uint32_t)items : NN__KERNELS__BLOCKS_MAX;
}

/* KDA's steps: a head of 128, `out` and the state apart from what the steps read. */
static void nn_khronos_opencl2_base__matrix__attention_kimi_delta_step_decayed(float* state, const uint16_t* convolved, const float* eg, const uint16_t* b,
                                                        const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads,
                                                        uint64_t head_dimension, float epsilon, uint64_t rows, unsigned int* overflowed) {
    const uint64_t width = heads * head_dimension;
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + 3u * rows * width * 2u;
    const uint64_t e0 = (uint64_t)(uintptr_t)eg, e1 = e0 + rows * width * 4u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * width * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0) && (o1 <= e0 || e1 <= o0) && (s1 <= e0 || e1 <= s0);
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__kda_steps") || head_dimension != 128u || heads == 0u || !apart) {
        nn_base__matrix__attention_kimi_delta_step_decayed(state, convolved, eg, b, gate, weight, out, heads, head_dimension, epsilon, rows, overflowed);
        return;
    }
    void* args[] = { &state, &convolved, &eg, &b, &gate, &weight, &out, &heads, &epsilon, &rows, &overflowed };
    const size_t sizes[] = { sizeof state, sizeof convolved, sizeof eg, sizeof b, sizeof gate, sizeof weight, sizeof out, sizeof heads, sizeof epsilon,
                             sizeof rows, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__kda_steps", khronos_opencl2_base__zzprivate_blocks(heads), 128u, args, sizes, 11u);
}

/* MLA's absorb: `out` apart from the queries, and the rows' queries of a head within what a work-group stages. One row is
 * its own kernel; rows take 8 a work-group on a discrete card and 16 on an integrated GPU. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_HOST_ABSORB_STAGE 4096u   /* the kernels' `KHRONOS_OPENCL2_BASE__ZZPRIVATE_ABSORB_STAGE` */
static bool khronos_opencl2_base__zzprivate_absorb_launch(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                              uint64_t latent, uint64_t stride, float scale, uint64_t rows, unsigned int* overflowed) {
    const uint64_t R = rows == 1u ? 1u : khronos_opencl2_base__zzprivate_integrated() ? 16u : 8u;
    const char* name = R == 1u ? "khronos_opencl2_base__absorb1" : R == 8u ? "khronos_opencl2_base__absorb8" : "khronos_opencl2_base__absorb16";
    const uint64_t q0 = (uint64_t)(uintptr_t)query, q1 = q0 + rows * heads * nope * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * heads * latent * 2u;
    if (heads == 0u || rows == 0u || nope == 0u || latent == 0u || R * nope > KHRONOS_OPENCL2_BASE__ZZPRIVATE_HOST_ABSORB_STAGE
     || !(o1 <= q0 || q1 <= o0) || !khronos_opencl2_base__zzpackage_has_kernel(name))
        return false;
    const uint64_t items = heads * ((latent + KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP - 1u) / KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP) * ((rows + R - 1u) / R);
    void* args[] = { &out, &query, &weights, &heads, &nope, &latent, &stride, &scale, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof query, sizeof weights, sizeof heads, sizeof nope, sizeof latent, sizeof stride, sizeof scale,
                             sizeof rows, sizeof overflowed };
    nn__silicon__launch(0, name, khronos_opencl2_base__zzprivate_blocks(items), KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 10u);
    return true;
}
static void nn_khronos_opencl2_base__vector__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                       uint64_t latent, uint64_t stride, float scale, unsigned int* overflowed) {
    if (khronos_opencl2_base__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, 1u, overflowed)) return;
    nn_base__vector__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, overflowed);
}
static void nn_khronos_opencl2_base__matrix__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads,
                                                            uint64_t nope, uint64_t latent, uint64_t stride, float scale, uint64_t rows,
                                                            unsigned int* overflowed) {
    if (khronos_opencl2_base__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed)) return;
    nn_base__matrix__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed);
}

/* MLA's expand: a latent of at most 512 (nn's 256 lanes two columns each at most), outputs in whole eights, and more than one
 * row — one row's eight outputs share no loads, and a work-group making eight is only an eighth as many of them (`MEASURED`,
 * the bench's 37 rows a launch a row on the MI50: 3992.5 us against nn's 3525.7); 16 rows a work-group on a discrete card,
 * 32 on an integrated GPU. */
static bool khronos_opencl2_base__zzprivate_expand_launch(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                              uint64_t latent, uint64_t stride, uint64_t offset, uint64_t rows, unsigned int* overflowed) {
    const uint64_t R = khronos_opencl2_base__zzprivate_integrated() ? 32u : 16u;
    const char* name = R == 16u ? "khronos_opencl2_base__expand16" : "khronos_opencl2_base__expand32";
    if (latent == 0u || latent > 2u * KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP || heads == 0u || width == 0u || rows < 2u || width % 8u != 0u
     || !khronos_opencl2_base__zzpackage_has_kernel(name))
        return false;
    const uint64_t items = heads * (width / 8u) * ((rows + R - 1u) / R);
    void* args[] = { &out, &o, &weights, &heads, &width, &latent, &stride, &offset, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o, sizeof weights, sizeof heads, sizeof width, sizeof latent, sizeof stride, sizeof offset,
                             sizeof rows, sizeof overflowed };
    nn__silicon__launch(0, name, khronos_opencl2_base__zzprivate_blocks(items), KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 10u);
    return true;
}
static void nn_khronos_opencl2_base__vector__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                       uint64_t latent, uint64_t stride, uint64_t offset, unsigned int* overflowed) {
    if (khronos_opencl2_base__zzprivate_expand_launch(out, o, weights, heads, width, latent, stride, offset, 1u, overflowed)) return;
    nn_base__vector__attention_expand(out, o, weights, heads, width, latent, stride, offset, overflowed);
}
static void nn_khronos_opencl2_base__matrix__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads,
                                                            uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset,
                                                            uint64_t rows, unsigned int* overflowed) {
    if (khronos_opencl2_base__zzprivate_expand_launch(out, o, weights, heads, width, latent, stride, offset, rows, overflowed)) return;
    nn_base__matrix__attention_expand(out, o, weights, heads, width, latent, stride, offset, rows, overflowed);
}

/* The latent's grouped scores in tiles: at least 32 query heads a kv head, the width whole slices of 64, every query and key
 * row on 4 bytes for the slices' reads. */
static inline bool khronos_opencl2_base__zzprivate_latent_scores_fit(const uint16_t* query, const uint16_t* key, uint64_t query_heads, uint64_t key_value_heads,
                                                               uint64_t head_dimension) {
    return key_value_heads != 0u && query_heads % key_value_heads == 0u && query_heads / key_value_heads >= 32u && head_dimension != 0u && head_dimension % 64u == 0u
        && ((uint64_t)(uintptr_t)query) % 4u == 0u && ((uint64_t)(uintptr_t)key) % 4u == 0u;
}
/* …and any other shape a work-item a (query head, position), nn's bits (Inkling 2's 24 heads over 8, and its position
 * bias's 24 over 1 at a rank of 16). */
static void nn_khronos_opencl2_base__vector__attention_score(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                               uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (length == 0u || !khronos_opencl2_base__zzprivate_latent_scores_fit(query, keys, query_heads, key_value_heads, head_dimension)
     || !khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__latent_scores")) {
        if (length == 0u || head_dimension == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u
         || !khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__scores_grouped")) {
            nn_base__vector__attention_score(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
            return;
        }
        const uint64_t want = (query_heads * length + KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP - 1u) / KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP;
        const uint32_t groups = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &length };
        const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length };
        nn__silicon__launch(0, "khronos_opencl2_base__scores_grouped", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 7u);
        return;
    }
    const uint64_t tiles = key_value_heads * ((query_heads / key_value_heads + 63u) / 64u) * ((length + 63u) / 64u);
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &length };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length };
    nn__silicon__launch(0, "khronos_opencl2_base__latent_scores", khronos_opencl2_base__zzprivate_blocks(tiles), KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP,
                        args, sizes, 7u);
}
static void nn_khronos_opencl2_base__matrix__attention_score(float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row,
                                                                    const uint16_t* keys, uint64_t k_row, const uint32_t* lens, uint64_t query_heads,
                                                                    uint64_t key_value_heads, uint64_t head_dimension, uint64_t most, uint64_t rows) {
    if (rows == 0u || most == 0u || q_row % 2u != 0u || k_row % 2u != 0u
     || !khronos_opencl2_base__zzprivate_latent_scores_fit(query, keys, query_heads, key_value_heads, head_dimension)
     || !khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__latent_scores_rows")) {
        nn_base__matrix__attention_score(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, head_dimension, most, rows);
        return;
    }
    const uint64_t tiles = rows * key_value_heads * ((query_heads / key_value_heads + 63u) / 64u) * ((most + 63u) / 64u);
    void* args[] = { &scores, &p_row, &query, &q_row, &keys, &k_row, &lens, &query_heads, &key_value_heads, &head_dimension, &most, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof q_row, sizeof keys, sizeof k_row, sizeof lens, sizeof query_heads,
                             sizeof key_value_heads, sizeof head_dimension, sizeof most, sizeof rows };
    nn__silicon__launch(0, "khronos_opencl2_base__latent_scores_rows", khronos_opencl2_base__zzprivate_blocks(tiles), KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP,
                        args, sizes, 12u);
}

/* The mix over rows of their own: whole groups; 8 heads a work-group on a discrete card, 16 on an integrated GPU. */
static void nn_khronos_opencl2_base__matrix__attention_mix(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                         uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
                                                         uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    const uint64_t Q = khronos_opencl2_base__zzprivate_integrated() ? 16u : 8u;
    const char* name = Q == 8u ? "khronos_opencl2_base__mix_rows8" : "khronos_opencl2_base__mix_rows16";
    if (rows == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension == 0u || !khronos_opencl2_base__zzpackage_has_kernel(name)) {
        nn_base__matrix__attention_mix(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, head_dimension, rows, overflowed);
        return;
    }
    const uint64_t items = rows * key_value_heads * ((query_heads / key_value_heads + Q - 1u) / Q)
                         * ((head_dimension + KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP - 1u) / KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP);
    void* args[] = { &out, &o_row, &scores, &p_row, &values, &v_row, &lens, &query_heads, &key_value_heads, &head_dimension, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o_row, sizeof scores, sizeof p_row, sizeof values, sizeof v_row, sizeof lens, sizeof query_heads,
                             sizeof key_value_heads, sizeof head_dimension, sizeof rows, sizeof overflowed };
    nn__silicon__launch(0, name, khronos_opencl2_base__zzprivate_blocks(items), KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 12u);
}

/* The indexer's pool scores: at most 64 heads, nn's lanes for them; 8 pools a work-group on a discrete card, 16 on an
 * integrated GPU. */
static bool khronos_opencl2_base__zzprivate_index_scores_launch(float* scores, uint64_t scores_row, const uint16_t* query, const uint16_t* weight,
                                                    const uint16_t* pooled, uint64_t heads, uint64_t dim, uint64_t len0, uint64_t kpool,
                                                    uint64_t rows, float scale) {
    const uint64_t G = khronos_opencl2_base__zzprivate_integrated() ? 16u : 8u;
    const char* name = G == 8u ? "khronos_opencl2_base__index_scores8" : "khronos_opencl2_base__index_scores16";
    if (rows == 0u || kpool == 0u || (len0 + rows - 1u) / kpool == 0u || heads == 0u || heads > 64u
     || !khronos_opencl2_base__zzpackage_has_kernel(name))
        return false;
    const uint64_t items = rows * (((len0 + rows - 1u) / kpool + G - 1u) / G);
    void* args[] = { &scores, &scores_row, &query, &weight, &pooled, &heads, &dim, &len0, &kpool, &rows, &scale };
    const size_t sizes[] = { sizeof scores, sizeof scores_row, sizeof query, sizeof weight, sizeof pooled, sizeof heads, sizeof dim, sizeof len0,
                             sizeof kpool, sizeof rows, sizeof scale };
    nn__silicon__launch(0, name, khronos_opencl2_base__zzprivate_blocks(items), 64u, args, sizes, 11u);
    return true;
}
/* one row's pools a work-group each on a discrete card, as nn's: a row's few hundred pools eight a work-group leave it idle
 * (`MEASURED`, the bench's sparse rows a launch a row on the MI50: 5096.7 us against nn's 3637.1) */
static void nn_khronos_opencl2_base__vector__attention_index_scores(float* scores, const uint16_t* query, const uint16_t* weight, const uint16_t* pooled,
                                                   uint64_t heads, uint64_t dim, uint64_t pools, float scale) {
    if (pools != 0u && khronos_opencl2_base__zzprivate_integrated()
     && khronos_opencl2_base__zzprivate_index_scores_launch(scores, 0u, query, weight, pooled, heads, dim, pools, 1u, 1u, scale)) return;
    nn_base__vector__attention_index_scores(scores, query, weight, pooled, heads, dim, pools, scale);
}
static void nn_khronos_opencl2_base__matrix__attention_index_scores(float* scores, uint64_t scores_row, const uint16_t* query, const uint16_t* weight,
                                                        const uint16_t* pooled, uint64_t heads, uint64_t dim, uint64_t len0,
                                                        uint64_t kpool, uint64_t rows, float scale) {
    if (khronos_opencl2_base__zzprivate_index_scores_launch(scores, scores_row, query, weight, pooled, heads, dim, len0, kpool, rows, scale)) return;
    nn_base__matrix__attention_index_scores(scores, scores_row, query, weight, pooled, heads, dim, len0, kpool, rows, scale);
}

/* The indexer's choice: its counts in 32 bits. */
static void nn_khronos_opencl2_base__vector__attention_index_select(uint32_t* index, uint32_t* count, const float* scores, uint64_t pools, uint64_t keys,
                                                   uint64_t kpool, uint64_t tail_first, uint64_t tail) {
    if (pools > 0xFFFFFFFFu || keys > 0xFFFFFFFFu || !khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__index_select")) {
        nn_base__vector__attention_index_select(index, count, scores, pools, keys, kpool, tail_first, tail);
        return;
    }
    void* args[] = { &index, &count, &scores, &pools, &keys, &kpool, &tail_first, &tail };
    const size_t sizes[] = { sizeof index, sizeof count, sizeof scores, sizeof pools, sizeof keys, sizeof kpool, sizeof tail_first, sizeof tail };
    nn__silicon__launch(0, "khronos_opencl2_base__index_select", 1u, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 8u);
}
static void nn_khronos_opencl2_base__matrix__attention_index_select(uint32_t* index, uint64_t index_row, uint32_t* counts, const float* scores,
                                                        uint64_t scores_row, uint64_t keys, uint64_t kpool, uint64_t len0, uint64_t rows) {
    if (rows == 0u || kpool == 0u || (len0 + rows) / kpool > 0xFFFFFFFFu || keys > 0xFFFFFFFFu
     || !khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__index_select_rows")) {
        nn_base__matrix__attention_index_select(index, index_row, counts, scores, scores_row, keys, kpool, len0, rows);
        return;
    }
    void* args[] = { &index, &index_row, &counts, &scores, &scores_row, &keys, &kpool, &len0, &rows };
    const size_t sizes[] = { sizeof index, sizeof index_row, sizeof counts, sizeof scores, sizeof scores_row, sizeof keys, sizeof kpool,
                             sizeof len0, sizeof rows };
    nn__silicon__launch(0, "khronos_opencl2_base__index_select_rows", khronos_opencl2_base__zzprivate_blocks(rows), KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP,
                        args, sizes, 9u);
}

/* ⭐ A TOKEN'S SMALL DOORS (▶ kernels.cuh's): each nn's door's work-groups and lanes, so a sum's fold is nn's; whatever a
 *   kernel does not cover is nn's door, and a driver whose program lacks the kernel too. */
/* KDA's step a row: a head of 128, `out` and the state apart from the `q`, `k` and `v` the step reads. */
static void nn_khronos_opencl2_base__vector__attention_kimi_delta_step(float* state, const uint16_t* convolved, const uint16_t* f, const uint16_t* b, const uint16_t* dt,
                                               const uint16_t* a_log, const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads,
                                               uint64_t head_dimension, float lower, float epsilon, unsigned int* overflowed) {
    const uint64_t width = heads * head_dimension;
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + 3u * width * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + width * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0) && (s1 <= o0 || o1 <= s0);
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__kda_step") || head_dimension != 128u || heads == 0u || !apart) {
        nn_base__vector__attention_kimi_delta_step(state, convolved, f, b, dt, a_log, gate, weight, out, heads, head_dimension, lower, epsilon, overflowed);
        return;
    }
    void* args[] = { &state, &convolved, &f, &b, &dt, &a_log, &gate, &weight, &out, &heads, &lower, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof state, sizeof convolved, sizeof f, sizeof b, sizeof dt, sizeof a_log, sizeof gate, sizeof weight, sizeof out,
                             sizeof heads, sizeof lower, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__kda_step", khronos_opencl2_base__zzprivate_blocks(heads), 128u, args, sizes, 13u);
}

/* A site's map's logits, over halves and over floats: any count of streams. */
static void nn_khronos_opencl2_base__vector__attention_hyper_connection_logits(float* lg, const uint16_t* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult,
                                                   float norm_eps) {
    const uint64_t rows = NN__HYPER__MIX(mult);
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__hyper_logits") || rows == 0u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_logits(lg, streams, fn, hidden, mult, norm_eps);
        return;
    }
    void* args[] = { &lg, &streams, &fn, &hidden, &mult, &norm_eps };
    const size_t sizes[] = { sizeof lg, sizeof streams, sizeof fn, sizeof hidden, sizeof mult, sizeof norm_eps };
    nn__silicon__launch(0, "khronos_opencl2_base__hyper_logits", khronos_opencl2_base__zzprivate_blocks(rows), KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP,
                        args, sizes, 6u);
}
static void nn_khronos_opencl2_base__vector__attention_hyper_connection_logits_fp32(float* lg, const float* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult,
                                                        float norm_eps) {
    const uint64_t rows = NN__HYPER__MIX(mult);
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__hyper_logits_fp32") || rows == 0u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_logits_fp32(lg, streams, fn, hidden, mult, norm_eps);
        return;
    }
    void* args[] = { &lg, &streams, &fn, &hidden, &mult, &norm_eps };
    const size_t sizes[] = { sizeof lg, sizeof streams, sizeof fn, sizeof hidden, sizeof mult, sizeof norm_eps };
    nn__silicon__launch(0, "khronos_opencl2_base__hyper_logits_fp32", khronos_opencl2_base__zzprivate_blocks(rows), KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP,
                        args, sizes, 6u);
}

/* The scored router: up to four scores a lane of 256, one to `NN__VECTOR__ROUTER_K_MAX` picks. */
static void nn_khronos_opencl2_base__vector__top_k_scored(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x,
                                                          const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__top_k_scored") || length == 0u || length > 4u * KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP
     || k == 0u || k > NN__VECTOR__ROUTER_K_MAX) {
        nn_base__vector__top_k_scored(values, stride, weights, x, bias, length, k, scale, score);
        return;
    }
    void* args[] = { &values, &stride, &weights, &x, &bias, &length, &k, &scale, &score };
    const size_t sizes[] = { sizeof values, sizeof stride, sizeof weights, sizeof x, sizeof bias, sizeof length, sizeof k, sizeof scale,
                             sizeof score };
    nn__silicon__launch(0, "khronos_opencl2_base__top_k_scored", 1u, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 9u);
}

/* A site's `pre` at four streams, over halves and over floats; any other count is nn's. */
static void nn_khronos_opencl2_base__vector__attention_hyper_connection_pre(uint16_t* out, float* mix, const uint16_t* streams, const uint16_t* base,
                                                const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters, float epsilon,
                                                unsigned int* overflowed) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__hyper_pre4") || mult != 4u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_pre(out, mix, streams, base, scale, hidden, mult, iters, epsilon, overflowed);
        return;
    }
    void* args[] = { &out, &mix, &streams, &base, &scale, &hidden, &iters, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof mix, sizeof streams, sizeof base, sizeof scale, sizeof hidden, sizeof iters, sizeof epsilon,
                             sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__hyper_pre4", khronos_opencl2_base__zzprivate_blocks((hidden + 255u) / 256u),
                        KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 9u);
}
static void nn_khronos_opencl2_base__vector__attention_hyper_connection_pre_fp32(float* out, float* mix, const float* streams, const uint16_t* base,
                                                     const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters, float epsilon) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__hyper_pre4_fp32") || mult != 4u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_pre_fp32(out, mix, streams, base, scale, hidden, mult, iters, epsilon);
        return;
    }
    void* args[] = { &out, &mix, &streams, &base, &scale, &hidden, &iters, &epsilon };
    const size_t sizes[] = { sizeof out, sizeof mix, sizeof streams, sizeof base, sizeof scale, sizeof hidden, sizeof iters, sizeof epsilon };
    nn__silicon__launch(0, "khronos_opencl2_base__hyper_pre4_fp32", khronos_opencl2_base__zzprivate_blocks((hidden + 255u) / 256u),
                        KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 8u);
}

/* ⭐ THE NIGHT'S ROWS DOORS (`kernels.cuh`'s last block, NN-236, NN-237, NN-239, NN-240) — each where its kernel and its
 *   fit are the AMD base's, else nn's generic door. */
static void nn_khronos_opencl2_base__matrix__attention_index_gather(uint16_t* out, uint64_t out_row, const uint16_t* source, const uint32_t* index,
                                                             uint64_t index_row, const uint32_t* counts, uint64_t most, uint64_t row,
                                                             uint64_t rows) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__gather_rows") || rows == 0u || most == 0u || row == 0u
     || row % 8u != 0u || out_row % 8u != 0u || ((uint64_t)(uintptr_t)out) % 16u != 0u || ((uint64_t)(uintptr_t)source) % 16u != 0u) {
        nn_base__matrix__attention_index_gather(out, out_row, source, index, index_row, counts, most, row, rows);
        return;
    }
    const uint64_t want = (rows * most + 3u) / 4u;                     /* four rows a work-group */
    const uint32_t most_groups = khronos_opencl2_base__zzprivate_resident();
    const uint32_t groups = want < most_groups ? (uint32_t)want : most_groups;
    void* args[] = { &out, &out_row, &source, &index, &index_row, &counts, &most, &row, &rows };
    const size_t sizes[] = { sizeof out, sizeof out_row, sizeof source, sizeof index, sizeof index_row, sizeof counts, sizeof most, sizeof row,
                             sizeof rows };
    nn__silicon__launch(0, "khronos_opencl2_base__gather_rows", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 9u);
}
static void nn_khronos_opencl2_base__convolution__step_rows(uint16_t* out, uint16_t* sum, uint16_t* window, const uint16_t* weight, const uint16_t* made,
                                                             const uint16_t* values, const uint16_t* add, uint64_t width, uint64_t count,
                                                             uint64_t group, float scale, uint64_t length, uint64_t made_stride, unsigned int* overflowed) {
    const uint64_t all = length * width;
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__convolution_steps")
     || !khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__convolution_history")
     || length == 0u || width == 0u || count == 0u || all >= (1ull << 31) || count * width >= (1ull << 31) || group >= (1ull << 31)
     || !khronos_opencl2_base__zzprivate_apart(out, all, values, all) || (sum != 0 && !khronos_opencl2_base__zzprivate_apart(sum, all, values, all))
     || (count > 1u && !khronos_opencl2_base__zzprivate_apart(window, (count - 1u) * width, values, all))) {
        nn_base__convolution__step_rows(out, sum, window, weight, made, values, add, width, count, group, scale, length, made_stride, overflowed);
        return;
    }
    uint32_t w32 = (uint32_t)width, c32 = (uint32_t)count, g32 = (uint32_t)group, n32 = (uint32_t)length;
    void* args[] = { &out, &sum, &window, (void*)&weight, (void*)&made, (void*)&values, (void*)&add, &w32, &c32, &g32, &scale, &n32, &made_stride, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof sum, sizeof window, sizeof weight, sizeof made, sizeof values, sizeof add, sizeof w32, sizeof c32, sizeof g32,
                             sizeof scale, sizeof n32, sizeof made_stride, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__convolution_steps", khronos_opencl2_base__zzprivate_blocks((all + 255u) / 256u),
                        KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 14u);
    if (count < 2u) return;
    void* hargs[] = { &window, (void*)&values, &w32, &c32, &n32 };
    const size_t hsizes[] = { sizeof window, sizeof values, sizeof w32, sizeof c32, sizeof n32 };
    nn__silicon__launch(0, "khronos_opencl2_base__convolution_history", khronos_opencl2_base__zzprivate_blocks((width + 255u) / 256u),
                        KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, hargs, hsizes, 5u);
}
static void nn_khronos_opencl2_base__matrix__attention_window_scores(float* scores, uint64_t p_row, const uint16_t* query, const uint16_t* k,
                                                                   uint64_t k_row, const uint16_t* bq, const uint16_t* table, uint64_t last,
                                                                   uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads,
                                                                   uint64_t head_dimension, uint64_t rank, uint64_t rows) {
    const uint64_t row = key_value_heads * head_dimension, kr = row != 0u && k_row == row ? 1u : 0u;
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__window_scores_tile")
     || rows == 0u || len0 == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension % 64u != 0u || (k_row != 0u && k_row != row)
     || kr + step > 1u || rank == 0u || rank % 2u != 0u || rank / 2u > 16u || last + 1u < len0 + (rows - 1u) * step
     || ((uint64_t)(uintptr_t)query) % 16u != 0u || ((uint64_t)(uintptr_t)k) % 16u != 0u
     || ((uint64_t)(uintptr_t)bq) % 4u != 0u || ((uint64_t)(uintptr_t)table) % 4u != 0u) {
        nn_base__matrix__attention_window_scores(scores, p_row, query, k, k_row, bq, table, last, len0, step, query_heads, key_value_heads, head_dimension, rank, rows);
        return;
    }
    const uint64_t keys = (rows - 1u) * kr + len0 + (rows - 1u) * step;
    const uint64_t tiles = key_value_heads * ((rows * (query_heads / key_value_heads) + 63u) / 64u) * ((keys + 63u) / 64u);
    void* args[] = { &scores, &p_row, &query, &k, (void*)&kr, &bq, &table, &last, &len0, &step, &query_heads, &key_value_heads, &head_dimension, &rank, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof k, sizeof kr, sizeof bq, sizeof table, sizeof last, sizeof len0,
                             sizeof step, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof rank, sizeof rows };
    nn__silicon__launch(0, "khronos_opencl2_base__window_scores_tile", khronos_opencl2_base__zzprivate_blocks(tiles),
                        KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 15u);
}
static void nn_khronos_opencl2_base__matrix__attention_window_mix(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                                uint64_t v_row, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads,
                                                                uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    const uint64_t row = key_value_heads * head_dimension, kr = row != 0u && v_row == row ? 1u : 0u;
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__window_mix_tile")
     || rows == 0u || len0 == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension % 64u != 0u || (v_row != 0u && v_row != row)) {
        nn_base__matrix__attention_window_mix(out, o_row, scores, p_row, values, v_row, len0, step, query_heads, key_value_heads, head_dimension, rows, overflowed);
        return;
    }
    const uint64_t tiles = key_value_heads * ((rows * (query_heads / key_value_heads) + 63u) / 64u) * (head_dimension / 64u);
    void* args[] = { &out, &o_row, &scores, &p_row, &values, (void*)&kr, &len0, &step, &query_heads, &key_value_heads, &head_dimension, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o_row, sizeof scores, sizeof p_row, sizeof values, sizeof kr, sizeof len0, sizeof step, sizeof query_heads,
                             sizeof key_value_heads, sizeof head_dimension, sizeof rows, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl2_base__window_mix_tile", khronos_opencl2_base__zzprivate_blocks(tiles),
                        KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 13u);
}
static void nn_khronos_opencl2_base__matrix__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                                  uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__attention_weights_rows") || rows == 0u || key_value_heads == 0u
     || query_heads % key_value_heads != 0u || head_dimension == 0u) {
        nn_base__matrix__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    void* args[] = { &scores, &residual, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &first, &rows };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof first, sizeof rows };
    nn__silicon__launch(0, "khronos_opencl2_base__attention_weights_rows", khronos_opencl2_base__zzprivate_blocks(rows * query_heads),
                        KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 9u);
}
static void nn_khronos_opencl2_base__matrix__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                                       uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__attention_mix_rows_residual") || rows == 0u || key_value_heads == 0u
     || query_heads % key_value_heads != 0u || head_dimension == 0u) {
        nn_base__matrix__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    void* args[] = { &residual, &scores, &values, &query_heads, &key_value_heads, &head_dimension, &first, &rows };
    const size_t sizes[] = { sizeof residual, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof first, sizeof rows };
    nn__silicon__launch(0, "khronos_opencl2_base__attention_mix_rows_residual", khronos_opencl2_base__zzprivate_blocks(rows * query_heads),
                        KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 8u);
}

/* ⭐ nn'S SOFTMAXES WITH A SINK, a work-group a row (`kernels.cuh`); a device without the kernels, nn's generic door. */
static void nn_khronos_opencl2_base__vector__attention_softmax_sink_bias(float* scores, const float* bias, const uint16_t* sink, uint64_t rows,
                                                                         uint64_t length) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__softmax_sink_bias") || rows == 0u || length == 0u) {
        nn_base__vector__attention_softmax_sink_bias(scores, bias, sink, rows, length);
        return;
    }
    void* args[] = { &scores, &bias, &sink, &rows, &length };
    const size_t sizes[] = { sizeof scores, sizeof bias, sizeof sink, sizeof rows, sizeof length };
    const uint32_t groups = rows < NN__KERNELS__BLOCKS_MAX ? (uint32_t)rows : NN__KERNELS__BLOCKS_MAX;
    nn__silicon__launch(0, "khronos_opencl2_base__softmax_sink_bias", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 5u);
}
static void nn_khronos_opencl2_base__matrix__attention_window_softmax(float* scores, uint64_t p_row, const uint16_t* sink, uint64_t sink_row,
                                                                      uint64_t len0, uint64_t step, uint64_t heads, uint64_t rows) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__window_softmax") || rows == 0u || heads == 0u) {
        nn_base__matrix__attention_window_softmax(scores, p_row, sink, sink_row, len0, step, heads, rows);
        return;
    }
    void* args[] = { &scores, &p_row, &sink, &sink_row, &len0, &step, &heads, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof sink, sizeof sink_row, sizeof len0, sizeof step, sizeof heads, sizeof rows };
    const uint64_t items = rows * heads;
    const uint32_t groups = items < NN__KERNELS__BLOCKS_MAX ? (uint32_t)items : NN__KERNELS__BLOCKS_MAX;
    nn__silicon__launch(0, "khronos_opencl2_base__window_softmax", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 8u);
}
static void nn_khronos_opencl2_base__vector__attention_residual_sink_bias(float* scores, float* residual, const float* bias, const uint16_t* sink,
                                                                          uint64_t query_heads, uint64_t head_dimension, uint64_t first, uint64_t length) {
    if (!khronos_opencl2_base__zzpackage_has_kernel("khronos_opencl2_base__residual_sink_bias") || query_heads == 0u || length == 0u || first > length) {
        nn_base__vector__attention_residual_sink_bias(scores, residual, bias, sink, query_heads, head_dimension, first, length);
        return;
    }
    void* args[] = { &scores, &residual, &bias, &sink, &query_heads, &head_dimension, &first, &length };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof bias, sizeof sink, sizeof query_heads, sizeof head_dimension, sizeof first,
                             sizeof length };
    const uint32_t groups = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    nn__silicon__launch(0, "khronos_opencl2_base__residual_sink_bias", groups, KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP, args, sizes, 8u);
}
static inline void khronos_opencl2_base__override_doors(nn__dispatcher* nn) {
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16            = nn_khronos_opencl2_base__vector__matrix_multiply_vector_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16     = nn_khronos_opencl2_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16           = nn_khronos_opencl2_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16 = nn_khronos_opencl2_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16 = nn_khronos_opencl2_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16 = nn_khronos_opencl2_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16;
    nn->nn__matrix__hadamard_ladder       = nn_khronos_opencl2_base__matrix__hadamard_ladder;
    nn->nn__vector__rmsnorm_hadamard_rotate             = nn_khronos_opencl2_base__vector__rmsnorm_hadamard_rotate;
    nn->nn__vector__rmsnorm_pair_hadamard_rotate        = nn_khronos_opencl2_base__vector__rmsnorm_pair_hadamard_rotate;
    nn->nn__vector__attention_states           = nn_khronos_opencl2_base__vector__attention_states;
    nn->nn__vector__hadamard_rotate            = nn_khronos_opencl2_base__vector__hadamard_rotate;
    nn->nn__vector__attention_weights          = nn_khronos_opencl2_base__vector__attention_weights;
    nn->nn__vector__attention_residual_mix     = nn_khronos_opencl2_base__vector__attention_residual_mix;
    nn->nn__expert__rows                = nn_khronos_opencl2_base__expert__rows;
    nn->nn__expert__rows_sum            = nn_khronos_opencl2_base__expert__rows_sum;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16              = nn_khronos_opencl2_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16;
    nn->nn__vector__top_k               = nn_khronos_opencl2_base__vector__top_k;
    nn->nn__matrix__attention_kimi_delta_step_decayed             = nn_khronos_opencl2_base__matrix__attention_kimi_delta_step_decayed;
    nn->nn__vector__attention_absorb              = nn_khronos_opencl2_base__vector__attention_absorb;
    nn->nn__matrix__attention_absorb         = nn_khronos_opencl2_base__matrix__attention_absorb;
    nn->nn__vector__attention_expand              = nn_khronos_opencl2_base__vector__attention_expand;
    nn->nn__matrix__attention_expand         = nn_khronos_opencl2_base__matrix__attention_expand;
    nn->nn__vector__attention_score      = nn_khronos_opencl2_base__vector__attention_score;
    nn->nn__matrix__attention_score = nn_khronos_opencl2_base__matrix__attention_score;
    nn->nn__matrix__attention_mix            = nn_khronos_opencl2_base__matrix__attention_mix;
    nn->nn__vector__attention_index_scores                  = nn_khronos_opencl2_base__vector__attention_index_scores;
    nn->nn__matrix__attention_index_scores             = nn_khronos_opencl2_base__matrix__attention_index_scores;
    nn->nn__vector__attention_index_select                  = nn_khronos_opencl2_base__vector__attention_index_select;
    nn->nn__matrix__attention_index_select             = nn_khronos_opencl2_base__matrix__attention_index_select;
    nn->nn__vector__attention_kimi_delta_step                      = nn_khronos_opencl2_base__vector__attention_kimi_delta_step;
    nn->nn__vector__attention_hyper_connection_logits                  = nn_khronos_opencl2_base__vector__attention_hyper_connection_logits;
    nn->nn__vector__attention_hyper_connection_logits_fp32             = nn_khronos_opencl2_base__vector__attention_hyper_connection_logits_fp32;
    nn->nn__vector__attention_hyper_connection_pre                     = nn_khronos_opencl2_base__vector__attention_hyper_connection_pre;
    nn->nn__vector__attention_hyper_connection_pre_fp32                = nn_khronos_opencl2_base__vector__attention_hyper_connection_pre_fp32;
    nn->nn__vector__top_k_scored           = nn_khronos_opencl2_base__vector__top_k_scored;
    nn->nn__matrix__attention_index_gather             = nn_khronos_opencl2_base__matrix__attention_index_gather;
    nn->nn__convolution__step_rows             = nn_khronos_opencl2_base__convolution__step_rows;
    nn->nn__matrix__attention_window_scores       = nn_khronos_opencl2_base__matrix__attention_window_scores;
    nn->nn__matrix__attention_window_mix          = nn_khronos_opencl2_base__matrix__attention_window_mix;
    nn->nn__matrix__attention_weights        = nn_khronos_opencl2_base__matrix__attention_weights;
    nn->nn__matrix__attention_residual_mix   = nn_khronos_opencl2_base__matrix__attention_residual_mix;
    nn->nn__vector__attention_softmax_sink_bias  = nn_khronos_opencl2_base__vector__attention_softmax_sink_bias;
    nn->nn__vector__attention_residual_sink_bias = nn_khronos_opencl2_base__vector__attention_residual_sink_bias;
    nn->nn__matrix__attention_window_softmax     = nn_khronos_opencl2_base__matrix__attention_window_softmax;
}

#endif /* SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL2_BASE_OVERRIDES_NN_CUH */
