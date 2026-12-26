#ifndef SILVANN__PACKAGES_NN_GPU_DOORS_CUH
#define SILVANN__PACKAGES_NN_GPU_DOORS_CUH
/* ══ ⭐⭐⭐ nn's DOORS — WHERE A VERB STOPS BEING CODE AND BECOMES A LAUNCH ════════════════════════════
 */

/* ⚖ *"do the rearrangement, sys and the evaluator go host."*
 *
 * `kernels/kernels.cuh` holds the compute bodies with the language taken out of them. This file is the only
 * thing that knows they run on a card: for every row of nn's door list (`contracts/abi/gpu.cuh`) it makes
 * one `__global__` kernel that runs the row's body, and one `extern "C"` door that launches it.
 *
 * ⭐⭐ WRITTEN ONCE, FOR EVERY SILICON FAMILY. ⚖ *"i wanted more like the wrapper over hiplaunchkernelGGL and
 * let the general code be in nn, just using the wrapped silicon specific translation path."* A door starts
 * its kernel through `nn__silicon__launch` — the kernel's address, the blocks and threads, and a pointer to
 * each argument — which each family answers with its runtime's own launch-by-pointer (`hipLaunchKernel`,
 * `cudaLaunchKernel`). `__global__` is spelled the same in both, and a body asks which lane and block it
 * is through `nn__silicon__lane` / `block`, so nothing here names a vendor, and a family's folder holds
 * only what differs.
 *
 * ⭐ THE SIGNATURE IS THE CONTRACT ROW'S, AND ONLY THE CONTRACT ROW'S. The kernel and the door both take
 * the row's parameters, so a launch by pointer — which copies each argument at the kernel's own width —
 * cannot be handed a wrong one: the compiler checks the program's call against the same list.
 *
 * ── WHAT EACH DOOR RUNS, AND HOW WIDE ─────────────────────────────────────────────────────────────────
 * One line per door, named after it. A door in the contract with no line here does not compile.
 *
 *   the form     WIDE       the body divides its work by lane and block and every lane runs it; a body that
 *                           answers (the two TurboQuant refusals, decided by the verb on the CPU before
 *                           launching) is discarded
 *                PLAIN      the body runs on one lane of one block
 *                AS_INT     the body answers a value, on every lane it is started with, and the first lane
 *                AS_FLOAT   writes it into `out` as the call's `stamp` in the top half and the value's 32
 *                           bits in the bottom — one store, so the program never sees half an answer.
 *                           ▶ `nn/contracts/objects/result.cuh`.
 *                BY_ROW     no kernel: the door runs its body on the host, and the body calls the family's own
 *                           one-row door once a row (▶ the many-row residuals, below the list); its width is `1u, 1u`
 *   the body     in `kernels/kernels.cuh`, or for BY_ROW below the list
 *   the width    blocks, then threads per block — what `nn__silicon__launch` starts. Threads per block
 *                may not pass `NN__SILICON__LANES_MAX` (256), and the compiler refuses a door that does.
 *                ⛳ THE BLOCKS MAY BE AN EXPRESSION OF THE DOOR'S OWN ARGUMENTS — the columns are pasted
 *                into the door's body, where they are in scope — so a matvec starts one block per row
 *   the names    the row's parameter names, in order: the door's arguments, and for AS_INT / AS_FLOAT
 *                `out` and `stamp` first, which the body does not take
 *
 * ⛔ EVERY SERIAL BODY'S WIDTH IS `1u, 1u` AND THAT IS DELIBERATE. A serial body is a loop, and every lane
 * but one would either leave at once or repeat the same work, so a wider launch changes nothing but the cost. Widening is a
 * change to the BODY — each lane taking its own share of the loop, and a combine step for the reductions
 * — and a body is widened on its own, against the host. ⇒ ★ MOVE IT, THEN MAKE IT PARALLEL — never both
 * in one step.
 * ⭐ WHERE `out` LIVES DECIDES WHAT A VALUE COSTS. `MEASURED` on gfx906
 * (`measurements/2026-09-25_S108_readback_split.md`): launch and read the value back with a copy, 27 µs;
 * launch with `out` in MAPPED PINNED RAM and let the CPU watch it land, 4.7 µs. A bare 8-byte copy with
 * the card idle is already 7.8 — so `vector__at` stays a kernel: it is cheaper than a read-back AND
 * ordered behind whatever wrote the buffer.
 */

#include "kernels/kernels.cuh"
#include "../../sys/contracts/abi/silicon_family.cuh"   /* the family's own tables, which the BY_ROW doors call */

/* One block per item of `n`, and one even when there are none: a launch of no blocks is refused. */
#define NN__GPU__ZZPRIVATE_ONE_PER(n)  ((n) == 0ull ? 1u : (uint32_t)(n))
/* One block per item of `n`, up to `cap`: past it, each block walks several items. */
/* A pointwise door's blocks: enough for one item a lane, up to the most a wide door starts. */
#define NN__GPU__ZZPRIVATE_EACH(n)  NN__GPU__ZZPRIVATE_UP_TO(((n) + (uint64_t)NN__SILICON__LANES_MAX - 1ull) / (uint64_t)NN__SILICON__LANES_MAX, NN__KERNELS__BLOCKS_MAX)
#define NN__GPU__ZZPRIVATE_UP_TO(n, cap)  ((n) == 0ull ? 1u : (n) < (uint64_t)(cap) ? (uint32_t)(n) : (uint32_t)(cap))

/*      door                                              form                         body                                      width   names */
#define nn_base__vector__zero__RUNS               NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__zero_body,              NN__GPU__ZZPRIVATE_EACH(length), 256u, (vector, length)
#define nn_base__vector__exp_fp16_fp16__RUNS                NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__exp_fp16_fp16_body,               NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, values, length, overflowed)
#define nn_base__vector__softplus_fp16_fp16__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__softplus_fp16_fp16_body,          NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, values, length, overflowed)
#define nn_base__vector__scale_fp16_fp16__RUNS              NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__scale_fp16_fp16_body,             NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, values, length, factor, overflowed)
#define nn_base__vector__add_fp16_fp16_fp16__RUNS                NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__add_fp16_fp16_fp16_body,               NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, first, second, length, overflowed)
#define nn_base__vector__sum__RUNS                NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__sum_body,               NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, parts, length, overflowed)
#define nn_base__vector__pointwise_multiply_fp16_fp16_fp16__RUNS      NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__pointwise_multiply_fp16_fp16_fp16_body,     NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, first, second, length, overflowed)
#define nn_base__vector__rmsnorm_fp16_fp16_fp16__RUNS                   NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__rmsnorm_fp16_fp16_fp16_body,                  1u, 256u, (out, values, weight, length, epsilon, overflowed)
#define nn_base__vector__l2_normalize_fp16_fp16__RUNS             NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__l2_normalize_fp16_fp16_body,            1u, 256u, (out, values, length, overflowed)
#define nn_base__vector__softmax_fp16_fp16__RUNS                   NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__softmax_fp16_fp16_body,                  1u, 256u, (out, values, length, overflowed)
#define nn_base__vector__sigmoid_fp16_fp16__RUNS                   NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__sigmoid_fp16_fp16_body,                  NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, values, length, overflowed)
#define nn_base__vector__scale_by_element_fp16_fp16_fp16__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__scale_by_element_fp16_fp16_fp16_body,          NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, values, factors, element, length, overflowed)
#define nn_base__matrix__scale_by_element__RUNS         NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__scale_by_element_body,        NN__GPU__ZZPRIVATE_EACH(rows * length), 256u, (out, values, a, length, rows, overflowed)
#define nn_base__matrix__transpose__RUNS          NN__GPU__ZZPRIVATE_PLAIN,    nn_base__matrix__transpose_body,         1u, 1u, (out, source, rows, columns)
#define nn_base__matrix__row_mark__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__row_mark_body,          NN__GPU__ZZPRIVATE_EACH(rows), 256u, (mark, places, order, rows, overflowed)
#define nn_base__matrix__row_check__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__row_check_body,         NN__GPU__ZZPRIVATE_EACH(rows), 256u, (mark, places, order, rows, overflowed)
#define nn_base__matrix__row_place__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__row_place_body,         NN__GPU__ZZPRIVATE_EACH(places * row), 256u, (out, source, mark, places, row)
#define nn_base__matrix__row_put__RUNS            NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__row_put_body,           NN__GPU__ZZPRIVATE_EACH(places * row), 256u, (out, source, mark, places, row)
#define nn_base__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16__RUNS  NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16_body, NN__GPU__ZZPRIVATE_EACH(columns), 256u, (out, weights, values, rows, columns, overflowed)
#define nn_base__result__argmax_fp16__RUNS                    NN__GPU__ZZPRIVATE_AS_INT,   nn_base__result__argmax_fp16_body,                   1u, 256u, (out, stamp, values, length)
#define nn_base__result__dot_product_fp16_fp16__RUNS        NN__GPU__ZZPRIVATE_AS_FLOAT, nn_base__result__dot_product_fp16_fp16_body,       1u, 256u, (out, stamp, first, second, length)
#define nn_base__result__element_at__RUNS                 NN__GPU__ZZPRIVATE_AS_FLOAT, nn_base__result__element_at_body,                1u, 1u, (out, stamp, values, index)
#define nn_base__vector__silu_multiply__RUNS            NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__silu_multiply_body,           NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, gate, up, length, overflowed)
#define nn_base__matrix__decay_add_outer__RUNS    NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__decay_add_outer_body,   NN__GPU__ZZPRIVATE_EACH(key_dimension * value_dimension), 256u, (state, key, delta, decay, key_dimension, value_dimension)
#define nn_base__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16_body,         NN__GPU__ZZPRIVATE_EACH(value_dimension), 256u, (out, state, values, key_dimension, value_dimension, overflowed)
#define nn_base__deltanet__conv_step__RUNS        NN__GPU__ZZPRIVATE_WIDE,     nn_base__deltanet__conv_step_body,       NN__GPU__ZZPRIVATE_EACH(channels), 256u, (out, window, weight, values, channels, overflowed)
#define nn_base__expert__multiply_fp16__RUNS      NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__multiply_fp16_body,     NN__GPU__ZZPRIVATE_UP_TO((rows + 7ull) / 8ull, 4u * NN__KERNELS__BLOCKS_MAX), 64u, (out, weights, values, rows, columns, overflowed)
#define nn_base__matrix__convert_tq_tqfp16__RUNS         NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__convert_tq_tqfp16_body,        NN__GPU__ZZPRIVATE_EACH(rows * columns), 256u, (out, weights, weights_room, scales, scales_room, bits, rows, columns, overflowed)
#define nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16_body,          NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed)
#define nn_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16__RUNS      NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16_body,     NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed)
#define nn_base__vector__hadamard_rotate__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__hadamard_rotate_body,          NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, in, sign, length, overflowed)
#define nn_base__vector__rotate_halves__RUNS                      NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__rotate_halves_body,                     NN__GPU__ZZPRIVATE_EACH(heads * (head_dimension / 2ull)), 256u, (out, values, angles, heads, head_dimension, overflowed)
#define nn_base__vector__attention_scores__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_scores_body,         NN__GPU__ZZPRIVATE_UP_TO(query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (scores, query, keys, query_heads, key_value_heads, head_dimension, length)
#define nn_base__vector__attention_mix__RUNS             NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_mix_body,            NN__GPU__ZZPRIVATE_UP_TO(query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (out, scores, values, query_heads, key_value_heads, head_dimension, length, overflowed)
#define nn_base__vector__rope_angles__RUNS               NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__rope_angles_body,              NN__GPU__ZZPRIVATE_EACH(head_dimension / 2ull), 256u, (angles, position, theta, head_dimension)
#define nn_base__vector__attention_weights__RUNS         NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_weights_body,        NN__GPU__ZZPRIVATE_UP_TO(query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (scores, residual, query, keys, query_heads, key_value_heads, head_dimension, length)
#define nn_base__vector__attention_residual_mix__RUNS    NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_residual_mix_body,   NN__GPU__ZZPRIVATE_UP_TO(query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (residual, scores, values, query_heads, key_value_heads, head_dimension, length)
#define nn_base__vector__attention_merge__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_merge_body,          NN__GPU__ZZPRIVATE_EACH(query_heads), 256u, (into, first, second, query_heads, head_dimension)
#define nn_base__vector__attention_finish__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_finish_body,         NN__GPU__ZZPRIVATE_EACH(query_heads * head_dimension), 256u, (out, residual, query_heads, head_dimension, overflowed)
#define nn_base__vector__top_k__RUNS              NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__top_k_body,             1u, 256u, (values, stride, weights, x, length, k)
#define nn_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16__RUNS    NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16_body,   NN__KERNELS__BLOCKS_MAX, 256u, (out, gate, values, columns, overflowed)
#define nn_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,   nn_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, gate, values, weight, residual, rows, columns, overflowed)
#define nn_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE, nn_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16_body, NN__KERNELS__BLOCKS_MAX, 256u, (out, gate, values, columns, overflowed)
#define nn_base__vector__matrix_multiply_vector_grouped_int8_tq8_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE, nn_base__vector__matrix_multiply_vector_grouped_int8_tq8_tqfp16_fp16_body, NN__KERNELS__BLOCKS_MAX, 256u, (out, gate, values, columns, overflowed)
#define nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE, nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, gate, values, weight, residual, rows, columns, overflowed)
#define nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq8_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE, nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq8_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, gate, values, weight, residual, rows, columns, overflowed)
#define nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE, nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, gate, values, weight, slots, stride, first, rows, columns)
#define nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq8_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE, nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq8_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, gate, values, weight, slots, stride, first, rows, columns)
#define nn_base__expert__products_sum__RUNS       NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__products_sum_body,      NN__GPU__ZZPRIVATE_EACH(rows), 256u, (out, products, others, order, count, residual, rows, overflowed)
#define nn_base__matrix__silu_multiply__RUNS               NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__silu_multiply_body,             NN__GPU__ZZPRIVATE_EACH(pairs * length), 256u, (out, gu, pairs, length, overflowed)
#define nn_base__vector__delta_update_readout_rmsnorm_gate__RUNS             NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__delta_update_readout_rmsnorm_gate_body,            NN__GPU__ZZPRIVATE_UP_TO(value_heads, NN__KERNELS__BLOCKS_MAX), 256u, (state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, overflowed)
#define nn_base__expert__rows__RUNS               NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__rows_body,              NN__GPU__ZZPRIVATE_UP_TO(out_rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, weights, weights_room, scales, scales_room, values, rows, count, d, out_rows, columns, overflowed)
#define nn_base__expert__rows_sum__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__rows_sum_body,          NN__GPU__ZZPRIVATE_UP_TO(out_rows, NN__KERNELS__BLOCKS_MAX), 256u, (acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns)
#define nn_base__expert__rows_sum_grouped__RUNS   NN__GPU__ZZPRIVATE_BY_ROW,   nn__expert__zzprivate_rows_sum_by_group, 1u, 1u, (acc, down, values, rows, weight, columns)
#define nn_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16__RUNS             NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16_body,            NN__KERNELS__BLOCKS_MAX, 256u, (out, gate, values, rows, columns, overflowed)
#define nn_base__expert__rows_finish__RUNS        NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__rows_finish_body,       NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, acc, residual, length, overflowed)
#define nn_base__expert__rows_reduce__RUNS        NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__rows_reduce_body,       NN__GPU__ZZPRIVATE_EACH(length * columns), 256u, (out, acc, residual, length, key, columns, overflowed)
#define nn_base__matrix__rmsnorm_fp16_fp16_fp16__RUNS              NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__rmsnorm_fp16_fp16_fp16_body,             NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, values, weight, length, rows, x_stride, o_stride, epsilon, overflowed)
#define nn_base__matrix__rotate_halves__RUNS                 NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__rotate_halves_body,                NN__GPU__ZZPRIVATE_EACH(rows * heads * (rotated / 2ull)), 256u, (out, values, angles, rows, heads, head_stride, row_stride, rotated, overflowed)
#define nn_base__matrix__rope_angles__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__rope_angles_body,         NN__GPU__ZZPRIVATE_EACH(rows * (head_dimension / 2ull)), 256u, (angles, first, theta, head_dimension, rows)
#define nn_base__matrix__rope_angles_multimodal__RUNS    NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__rope_angles_multimodal_body,   NN__GPU__ZZPRIVATE_EACH(rows * (head_dimension / 2ull)), 256u, (angles, positions, theta, head_dimension, rows, sections)
#define nn_base__matrix__rope_angles_axial__RUNS    NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__rope_angles_axial_body,   NN__GPU__ZZPRIVATE_EACH(rows * (head_dimension / 2ull)), 256u, (angles, positions, theta, head_dimension, rows)
#define nn_base__matrix__layernorm__RUNS            NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__layernorm_body,           NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, values, weight, b, length, rows, x_stride, o_stride, epsilon, overflowed)
#define nn_base__matrix__add_bias__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__add_bias_body,         NN__GPU__ZZPRIVATE_EACH(length * rows), 256u, (out, values, b, length, rows, overflowed)
#define nn_base__vector__gelu__RUNS               NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__gelu_body,              NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, values, length, exact, overflowed)
#define nn_base__matrix__attention_set__RUNS             NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_set_body,            NN__GPU__ZZPRIVATE_UP_TO(rows * heads, NN__KERNELS__BLOCKS_MAX), 256u, (out, qkv, rows, heads, head_dimension, overflowed)
#define nn_base__matrix__attention_limits__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_limits_body,         NN__GPU__ZZPRIVATE_UP_TO(rows * heads, NN__KERNELS__BLOCKS_MAX), 256u, (out, query, keys, values, limits, rows, heads, head_dimension, q_stride, kv_stride, overflowed)
#define nn_base__matrix__gated_add__RUNS     NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__gated_add_body,    NN__GPU__ZZPRIVATE_EACH(length * rows), 256u, (out, first, second, gate, length, rows, overflowed)
#define nn_base__vector__tanh_fp16_fp16__RUNS               NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__tanh_fp16_fp16_body,              NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, values, length, overflowed)
#define nn_base__vector__silu__RUNS               NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__silu_body,              NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, values, length, overflowed)
#define nn_base__convolution__unfold_rows__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__convolution__unfold_rows_body,         NN__GPU__ZZPRIVATE_EACH(rows * kh * kw * C), 256u, (out, values, H, weights, C, kh, kw, stride, pad_top, pad_left, up, Wo, r0, rows)
#define nn_base__convolution__depth_to_space_rows__RUNS  NN__GPU__ZZPRIVATE_WIDE,     nn_base__convolution__depth_to_space_rows_body, NN__GPU__ZZPRIVATE_EACH(H * f * weights * f * C), 256u, (out, values, H, weights, C, f)
#define nn_base__matrix__hadamard_ladder__RUNS      NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__hadamard_ladder_body,     NN__GPU__ZZPRIVATE_EACH(rows * columns), 256u, (out, in, sign, columns, rows, overflowed)
#define nn_base__matrix__attention_causal_scores__RUNS   NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_causal_scores_body,  NN__GPU__ZZPRIVATE_UP_TO(rows * query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows)
#define nn_base__matrix__attention_causal_mix__RUNS      NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_causal_mix_body,     NN__GPU__ZZPRIVATE_UP_TO(rows * query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (out, scores, values, query_heads, key_value_heads, head_dimension, first, rows, overflowed)
#define nn_base__matrix__attention_gate__RUNS       NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_gate_body,      NN__GPU__ZZPRIVATE_EACH(heads * head_dimension), 256u, (out, att, qg, heads, head_dimension, overflowed)
#define nn_base__matrix__deltanet_gates__RUNS       NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__deltanet_gates_body,      NN__GPU__ZZPRIVATE_EACH(heads * rows), 256u, (beta, gate, first, second, a_log, dt_bias, heads, rows, overflowed)
#define nn_base__deltanet__conv_step_rows__RUNS       NN__GPU__ZZPRIVATE_WIDE,     nn_base__deltanet__conv_step_rows_body,      NN__GPU__ZZPRIVATE_EACH(channels), 256u, (out, window, weight, values, channels, rows, overflowed)
#define nn_base__matrix__delta_update_readout_rmsnorm_gate_silu__RUNS            NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__delta_update_readout_rmsnorm_gate_silu_body,           NN__GPU__ZZPRIVATE_UP_TO(value_heads, NN__KERNELS__BLOCKS_MAX), 256u, (state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, rows, overflowed)
#define nn_base__matrix__delta_update_readout_rmsnorm_gate__RUNS       NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__delta_update_readout_rmsnorm_gate_body,      NN__GPU__ZZPRIVATE_UP_TO(value_heads, NN__KERNELS__BLOCKS_MAX), 256u, (state, convolved, z, beta, g, weight, out, key_heads, value_heads, head_dimension, rows, gate, overflowed)
#define nn_base__vector__hadamard_blocks__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__hadamard_blocks_body,          NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, in, sign, length, block, inverse, overflowed)
#define nn_base__matrix__convert_tqfp16_tq__RUNS    NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__convert_tqfp16_tq_body,   NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (codes, scales, values, rows, columns, bits, overflowed)
#define nn_base__vector__attention_weights_tq__RUNS      NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_weights_tq_body,     NN__GPU__ZZPRIVATE_UP_TO(query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d)
#define nn_base__vector__attention_residual_mix_tq__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_residual_mix_tq_body, NN__GPU__ZZPRIVATE_UP_TO(query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d)
#define nn_base__vector__attention_hyper_connection_logits__RUNS              NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_hyper_connection_logits_body,             NN__GPU__ZZPRIVATE_UP_TO(NN__HYPER__MIX(mult), NN__KERNELS__BLOCKS_MAX), 256u, (lg, streams, fn, hidden, mult, norm_eps)
#define nn_base__vector__attention_hyper_connection_pre__RUNS                 NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_hyper_connection_pre_body,                NN__GPU__ZZPRIVATE_EACH(hidden), 256u, (out, mix, streams, base, scale, hidden, mult, iters, epsilon, overflowed)
#define nn_base__vector__attention_hyper_connection_post__RUNS                NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_hyper_connection_post_body,               NN__GPU__ZZPRIVATE_EACH(hidden), 256u, (out, streams, y, mix, hidden, mult, overflowed)
#define nn_base__vector__top_k_biased__RUNS       NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__top_k_biased_body,      1u, 256u, (values, stride, weights, x, bias, length, k, scale)
#define nn_base__vector__clamp_silu_multiply__RUNS            NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__clamp_silu_multiply_body,           NN__GPU__ZZPRIVATE_EACH(pairs * length), 256u, (act, gu, pairs, length, limit, overflowed)
#define nn_base__vector__attention_kimi_delta_step__RUNS                  NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_kimi_delta_step_body,                 NN__GPU__ZZPRIVATE_UP_TO(heads, NN__KERNELS__BLOCKS_MAX), 256u, (state, convolved, f, b, dt, a_log, gate, weight, out, heads, head_dimension, lower, epsilon, overflowed)
#define nn_base__vector__attention_absorb__RUNS         NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_absorb_body,         NN__GPU__ZZPRIVATE_UP_TO(heads, NN__KERNELS__BLOCKS_MAX), 256u, (out, query, weights, heads, nope, latent, stride, scale, overflowed)
#define nn_base__vector__attention_expand__RUNS         NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_expand_body,         NN__GPU__ZZPRIVATE_UP_TO(heads * width, NN__KERNELS__BLOCKS_MAX), 256u, (out, o, weights, heads, width, latent, stride, offset, overflowed)
#define nn_base__vector__layernorm__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__layernorm_body,          1u, 256u, (out, values, weight, b, length, epsilon, overflowed)
#define nn_base__vector__attention_index_pool__RUNS               NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_index_pool_body,               NN__GPU__ZZPRIVATE_EACH(pools * dim), 256u, (pooled, keys, gates, ape, first, pools, dim, kpool, overflowed)
#define nn_base__vector__attention_index_scores__RUNS             NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_index_scores_body,             NN__GPU__ZZPRIVATE_UP_TO(pools, NN__KERNELS__BLOCKS_MAX), 64u, (scores, query, weight, pooled, heads, dim, pools, scale)
#define nn_base__vector__attention_index_select__RUNS             NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_index_select_body,             1u, 256u, (index, count, scores, pools, keys, kpool, tail_first, tail)
#define nn_base__vector__attention_index_gather__RUNS             NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_index_gather_body,             NN__GPU__ZZPRIVATE_EACH(length * row), 256u, (out, source, index, length, row)
#define nn_base__vector__attention_index_blocks__RUNS             NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_index_blocks_body,             NN__GPU__ZZPRIVATE_EACH((pools + block - 1u) / block), 256u, (out, scores, pools, block)
#define nn_base__vector__copy__RUNS              NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__copy_body,              NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, in, length)
#define nn_base__matrix__attention_hyper_connection_logits__RUNS        NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_hyper_connection_logits_body,        NN__GPU__ZZPRIVATE_UP_TO(rows * NN__HYPER__MIX(mult), NN__KERNELS__BLOCKS_MAX), 256u, (lg, streams, fn, hidden, mult, norm_eps, rows, lg_stride)
#define nn_base__matrix__attention_hyper_connection_pre__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_hyper_connection_pre_body,           NN__GPU__ZZPRIVATE_EACH(rows * hidden), 256u, (out, mix, streams, base, scale, hidden, mult, iters, epsilon, rows, mix_stride, overflowed)
#define nn_base__matrix__attention_hyper_connection_post__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_hyper_connection_post_body,          NN__GPU__ZZPRIVATE_EACH(rows * hidden), 256u, (out, streams, y, mix, hidden, mult, rows, mix_stride, overflowed)
#define nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16_body, NN__KERNELS__BLOCKS_MAX, 256u, (out, gate, values, rows, columns, overflowed)
#define nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq8_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq8_tqfp16_fp16_body, NN__KERNELS__BLOCKS_MAX, 256u, (out, gate, values, rows, columns, overflowed)
#define nn_base__expert__rows_sum_int8_tq4__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__rows_sum_int8_tq4_body, NN__GPU__ZZPRIVATE_UP_TO(out_rows, NN__KERNELS__BLOCKS_MAX), 256u, (acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns)
#define nn_base__expert__rows_sum_int8_tq8__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__rows_sum_int8_tq8_body, NN__GPU__ZZPRIVATE_UP_TO(out_rows, NN__KERNELS__BLOCKS_MAX), 256u, (acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns)
#define nn_base__matrix__attention_kimi_delta_step__RUNS                NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_kimi_delta_step_body,                NN__GPU__ZZPRIVATE_UP_TO(heads, NN__KERNELS__BLOCKS_MAX), 256u, (state, convolved, f, b, dt, a_log, gate, weight, out, heads, head_dimension, lower, epsilon, rows, overflowed)
#define nn_base__vector__rank_1_dots__RUNS               NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__rank_1_dots_body,               NN__GPU__ZZPRIVATE_UP_TO(length, NN__KERNELS__BLOCKS_MAX), 256u, (s, vector, element, values, weight, w_at, length, columns, x_stride, w_stride)
#define nn_base__matrix__rank_1_add__RUNS                NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__rank_1_add_body,                NN__GPU__ZZPRIVATE_EACH(length * rows), 256u, (out, r, s, length, per, rows, out_stride, overflowed)
#define nn_base__matrix__rank_1_spread__RUNS             NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__rank_1_spread_body,             NN__GPU__ZZPRIVATE_EACH(rows), 256u, (acc, r, s, row_of, length, rows, row_stride)
#define nn_base__vector__attention_score__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_score_body, NN__GPU__ZZPRIVATE_EACH(query_heads * ((length + NN__ATTENTION__GROUP_SPAN - 1u) / NN__ATTENTION__GROUP_SPAN)), 256u, (scores, query, keys, query_heads, key_value_heads, head_dimension, length)
#define nn_base__matrix__attention_softmax__RUNS   NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_softmax_body,   NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (scores, rows, length)
#define nn_base__vector__rotate_adjacent_pairs__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__rotate_adjacent_pairs_body,         NN__GPU__ZZPRIVATE_EACH(heads * (rotated / 2ull)), 256u, (out, values, angles, heads, head_stride, rotated, inverse, overflowed)
#define nn_base__vector__attention_softmax_sink__RUNS    NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_softmax_sink_body,   NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (scores, sink, rows, length)
#define nn_base__vector__attention_hyper_connection_collapse_fp32__RUNS       NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_hyper_connection_collapse_fp32_body,      NN__GPU__ZZPRIVATE_EACH(hidden), 256u, (out, mix, streams, hidden, mult)
#define nn_base__vector__top_k_scored__RUNS       NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__top_k_scored_body,      1u, 256u, (values, stride, weights, x, bias, length, k, scale, score)
#define nn_base__vector__engram_gate_fp32__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__engram_gate_fp32_body,         NN__GPU__ZZPRIVATE_UP_TO(mult, NN__KERNELS__BLOCKS_MAX), 256u, (streams, kv, weight, hidden, mult, epsilon)
#define nn_base__vector__rmsnorm_hadamard_rotate__RUNS            NN__GPU__ZZPRIVATE_BY_ROW,   nn__rmsnorm__zzprivate_rotate_by_two,     1u, 1u, (rotated, out, values, weight, sign, length, epsilon, overflowed)
#define nn_base__vector__attention_hyper_connection_logits_fp32__RUNS         NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_hyper_connection_logits_fp32_body,        NN__GPU__ZZPRIVATE_UP_TO(NN__HYPER__MIX(mult), NN__KERNELS__BLOCKS_MAX), 256u, (lg, streams, fn, hidden, mult, norm_eps)
#define nn_base__vector__attention_hyper_connection_pre_fp32__RUNS            NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_hyper_connection_pre_fp32_body,           NN__GPU__ZZPRIVATE_EACH(hidden), 256u, (out, mix, streams, base, scale, hidden, mult, iters, epsilon)
#define nn_base__vector__attention_hyper_connection_post_fp32__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_hyper_connection_post_fp32_body,          NN__GPU__ZZPRIVATE_EACH(hidden), 256u, (out, streams, y, mix, hidden, mult)
#define nn_base__matrix__attention_hyper_connection_post_fp32__RUNS      NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_hyper_connection_post_fp32_body,     NN__GPU__ZZPRIVATE_EACH(rows * hidden), 256u, (out, streams, y, post, post_row, comb, comb_row, hidden, mult, rows)
#define nn_base__vector__rmsnorm_fp32_fp16_fp16__RUNS              NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__rmsnorm_fp32_fp16_fp16_body,             1u, 256u, (out, values, weight, length, epsilon, overflowed)
#define nn_base__matrix__rmsnorm_fp32_fp16_fp16__RUNS         NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__rmsnorm_fp32_fp16_fp16_body,        NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, values, weight, length, rows, period, epsilon, overflowed)
#define nn_base__vector__scale_silu_hadamard_rotate__RUNS                NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__scale_silu_hadamard_rotate_body,               NN__GPU__ZZPRIVATE_EACH(rank), 256u, (rotated, act, a, sign, rank, scale, overflowed)
#define nn_base__vector__gate_sigmoid_mean__RUNS                NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__gate_sigmoid_mean_body,               NN__GPU__ZZPRIVATE_EACH(hidden), 256u, (into, inj, gt, an, ij, hidden, streams, mean, overflowed)
#define nn_base__vector__softcap_silu_multiply__RUNS         NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__softcap_silu_multiply_body,        NN__GPU__ZZPRIVATE_EACH(pairs * length), 256u, (act, gu, pairs, length, gate_cap, up_cap, overflowed)
#define nn_base__matrix__l2_clip__RUNS             NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__l2_clip_body,            NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, values, rows, length, limit, overflowed)
#define nn_base__vector__add_fp32_fp32_fp32__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__add_fp32_fp32_fp32_body,          NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, first, second, length)
#define nn_base__vector__add_float__RUNS                    NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__add_float_body,                   NN__GPU__ZZPRIVATE_EACH(length), 256u, (out_halves, out_floats, first_halves, first_floats, second_halves, second_floats, length, overflowed)
#define nn_base__kv_cache__write__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__kv_cache__write_body,            NN__GPU__ZZPRIVATE_EACH(width), 256u, (keys_row, values_row, key, value, width, length_at, length)
#define nn_base__convolution__step__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__convolution__step_body,         NN__GPU__ZZPRIVATE_EACH(width), 256u, (out, window, weight, made, values, width, count, group, scale, overflowed)
#define nn_base__vector__gate_tanh__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__gate_tanh_body,         NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, first, second, forget, gain, length, overflowed)
#define nn_base__vector__attention_states__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__attention_states_body,         NN__GPU__ZZPRIVATE_UP_TO(queries, NN__KERNELS__BLOCKS_MAX), 256u, (out, query, states, current, queries, width, rows, with_current, epsilon, overflowed)
#define nn_base__matrix__pointwise_multiply_l2_clip_scale__RUNS       NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__pointwise_multiply_l2_clip_scale_body,      NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, values, scale, rows, length, limit, factor, overflowed)
#define nn_base__vector__gate_sigmoid__RUNS       NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__gate_sigmoid_body,      NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, values, gate, length, overflowed)
#define nn_base__vector__attention_softmax_sink_bias__RUNS NN__GPU__ZZPRIVATE_WIDE,   nn_base__vector__attention_softmax_sink_bias_body, NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (scores, bias, sink, rows, length)
#define nn_base__vector__rmsnorm_pair_hadamard_rotate__RUNS       NN__GPU__ZZPRIVATE_BY_ROW,   nn__rmsnorm__zzprivate_pair_rotate_by_three, 1u, 1u, (rotated, out, first, second, weight, sign, length, epsilon, overflowed)
#define nn_base__convolution__step_add__RUNS      NN__GPU__ZZPRIVATE_WIDE,     nn_base__convolution__step_add_body,     NN__GPU__ZZPRIVATE_EACH(width), 256u, (out, sum, window, weight, made, values, add, width, count, group, scale, overflowed)
#define nn_base__matrix__attention_states__RUNS     NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_states_body,    NN__GPU__ZZPRIVATE_UP_TO(length * queries, NN__KERNELS__BLOCKS_MAX), 256u, (out, query, states, current, queries, width, rows, with_current, epsilon, length, states_stride, current_stride, o_stride, overflowed)
#define nn_base__convolution__step_rows__RUNS         NN__GPU__ZZPRIVATE_WIDE,     nn_base__convolution__step_rows_body,        NN__GPU__ZZPRIVATE_EACH(width), 256u, (out, sum, window, weight, made, values, add, width, count, group, scale, length, made_stride, overflowed)
#define nn_base__matrix__attention_window_scores__RUNS   NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_window_scores_body,  NN__GPU__ZZPRIVATE_EACH(rows * query_heads * ((len0 + (rows - 1ull) * step + NN__ATTENTION__GROUP_SPAN - 1u) / NN__ATTENTION__GROUP_SPAN)), 256u, (scores, p_row, query, keys, k_row, bq, table, last, len0, step, query_heads, key_value_heads, head_dimension, rank, rows)
#define nn_base__matrix__attention_window_softmax__RUNS  NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_window_softmax_body, NN__GPU__ZZPRIVATE_UP_TO(rows * heads, NN__KERNELS__BLOCKS_MAX), 256u, (scores, p_row, sink, sink_row, len0, step, heads, rows)
#define nn_base__matrix__attention_window_mix__RUNS      NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_window_mix_body,     NN__GPU__ZZPRIVATE_UP_TO(rows * query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (out, o_row, scores, p_row, values, v_row, len0, step, query_heads, key_value_heads, head_dimension, rows, overflowed)
#define nn_base__vector__attention_residual_sink_bias__RUNS NN__GPU__ZZPRIVATE_WIDE, nn_base__vector__attention_residual_sink_bias_body, NN__GPU__ZZPRIVATE_UP_TO(query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (scores, residual, bias, sink, query_heads, head_dimension, first, length)
#define nn_base__vector__hadamard_rotate_multiply_gate_tanh__RUNS     NN__GPU__ZZPRIVATE_BY_ROW,   nn__vector__zzprivate_gate_tanh_rank_by_three, 1u, 1u, (out, rotated, products, first, second, rank, sign, codes, codes_room, scales, scales_room, d, length, width, overflowed)
#define nn_base__vector__convert_fp16_fp32__RUNS              NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__convert_fp16_fp32_body,             NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, values, length)
#define nn_base__matrix__copy__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__copy_body,         NN__GPU__ZZPRIVATE_EACH(rows * width), 256u, (out, out_row, in, in_row, width, rows)
#define nn_base__expert__multiply_fp16_rows__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__multiply_fp16_rows_body, NN__GPU__ZZPRIVATE_UP_TO(length * ((rows + 7ull) / 8ull), 4u * NN__KERNELS__BLOCKS_MAX), 64u, (out, weights, values, rows, columns, length, overflowed)
#define nn_base__matrix__top_k_biased__RUNS  NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__top_k_biased_body, NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (values, stride, values_row, weights, weights_row, x, bias, length, k, scale, rows)
#define nn_base__matrix__attention_absorb__RUNS     NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_absorb_body,    NN__GPU__ZZPRIVATE_UP_TO(rows * heads, NN__KERNELS__BLOCKS_MAX), 256u, (out, query, weights, heads, nope, latent, stride, scale, rows, overflowed)
#define nn_base__matrix__attention_expand__RUNS     NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_expand_body,    NN__GPU__ZZPRIVATE_UP_TO(rows * heads * width, NN__KERNELS__BLOCKS_MAX), 256u, (out, o, weights, heads, width, latent, stride, offset, rows, overflowed)
#define nn_base__matrix__attention_kimi_delta_decays__RUNS                NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_kimi_delta_decays_body,               NN__GPU__ZZPRIVATE_EACH(rows * heads * head_dimension), 256u, (eg, f, dt, a_log, heads, head_dimension, lower, rows)
#define nn_base__matrix__attention_kimi_delta_step_decayed__RUNS         NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_kimi_delta_step_decayed_body,        NN__GPU__ZZPRIVATE_UP_TO(heads, NN__KERNELS__BLOCKS_MAX), 256u, (state, convolved, eg, b, gate, weight, out, heads, head_dimension, epsilon, rows, overflowed)
#define nn_base__matrix__attention_index_scores__RUNS        NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_index_scores_body,        NN__GPU__ZZPRIVATE_UP_TO(rows * ((len0 + rows - 1u) / kpool), NN__KERNELS__BLOCKS_MAX), 64u, (scores, scores_row, query, weight, pooled, heads, dim, len0, kpool, rows, scale)
#define nn_base__matrix__attention_index_select__RUNS        NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_index_select_body,        NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (index, index_row, counts, scores, scores_row, keys, kpool, len0, rows, tail)
#define nn_base__matrix__attention_index_gather__RUNS        NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_index_gather_body,        NN__GPU__ZZPRIVATE_EACH(rows * most * row), 256u, (out, out_row, source, index, index_row, counts, most, row, rows)
#define nn_base__matrix__attention_score__RUNS NN__GPU__ZZPRIVATE_WIDE, nn_base__matrix__attention_score_body, NN__GPU__ZZPRIVATE_EACH(rows * query_heads * ((most + NN__ATTENTION__GROUP_SPAN - 1u) / NN__ATTENTION__GROUP_SPAN)), 256u, (scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, head_dimension, most, rows)
#define nn_base__matrix__attention_softmax_lengths__RUNS   NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_softmax_lengths_body,   NN__GPU__ZZPRIVATE_UP_TO(rows * heads, NN__KERNELS__BLOCKS_MAX), 256u, (scores, p_row, lens, heads, rows)
#define nn_base__matrix__attention_softmax_sink__RUNS   NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_softmax_sink_body,   NN__GPU__ZZPRIVATE_UP_TO(rows * heads, NN__KERNELS__BLOCKS_MAX), 256u, (scores, p_row, lens, sink, heads, rows)
#define nn_base__matrix__attention_ring_gather__RUNS    NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_ring_gather_body,    NN__GPU__ZZPRIVATE_EACH(rows * most * width), 256u, (out, out_row, lens, ring, fresh, pooled, window, ratio, width, first, from, most, rows)
#define nn_base__matrix__attention_mix__RUNS       NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_mix_body,       NN__GPU__ZZPRIVATE_UP_TO(rows * query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, head_dimension, rows, overflowed)
#define nn_base__matrix__top_k__RUNS         NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__top_k_body,        NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (values, stride, values_row, weights, weights_row, x, length, k, rows)
#define nn_base__expert__pairs_rows__RUNS        NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__pairs_rows_body,        NN__GPU__ZZPRIVATE_EACH(length), 256u, (pairs, length, x_step, x_at, out_step, out_at)
#define nn_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,   nn_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16_body, NN__KERNELS__BLOCKS_MAX, 256u, (out, gate, values, columns, length, out_stride, overflowed)
#define nn_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE, nn_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_UP_TO(length * rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, out_stride, gate, values, values_stride, weight, weight_stride, residual, residual_stride, rows, columns, length, overflowed)
#define nn_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE, nn_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_UP_TO(length * rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, out_stride, gate, values, values_stride, weight, weight_stride, residual, residual_stride, rows, columns, length, overflowed)
#define nn_base__matrix__attention_causal_scores_grouped__RUNS NN__GPU__ZZPRIVATE_WIDE, nn_base__matrix__attention_causal_scores_grouped_body, NN__GPU__ZZPRIVATE_EACH((rows + NN__ATTENTION__CAUSAL_ROWS - 1u) / NN__ATTENTION__CAUSAL_ROWS * query_heads * ((first + rows + NN__ATTENTION__GROUP_SPAN - 1u) / NN__ATTENTION__GROUP_SPAN)), 256u, (scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows)
#define nn_base__matrix__attention_causal_softmax__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_causal_softmax_body, NN__GPU__ZZPRIVATE_UP_TO(rows * query_heads, NN__KERNELS__BLOCKS_MAX), 256u, (scores, query_heads, first, rows)
#define nn_base__vector__penalize__RUNS          NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__penalize_body,          NN__GPU__ZZPRIVATE_EACH(count), 256u, (values, length, ids, stride, count, penalty, overflowed)
#define nn_base__result__draw__RUNS              NN__GPU__ZZPRIVATE_AS_INT,   nn_base__result__draw_body,              1u, 1u, (out, stamp, weight, k, top_p, seed, position)
#define nn_base__matrix__attention_weights__RUNS   NN__GPU__ZZPRIVATE_BY_ROW,   nn__attention__zzprivate_weights_by_row,  1u, 1u, (scores, residual, query, keys, query_heads, key_value_heads, head_dimension, first, rows)
#define nn_base__matrix__attention_residual_mix__RUNS NN__GPU__ZZPRIVATE_BY_ROW, nn__attention__zzprivate_residual_mix_by_row, 1u, 1u, (residual, scores, values, query_heads, key_value_heads, head_dimension, first, rows)
#define nn_base__matrix__attention_weights_tq__RUNS NN__GPU__ZZPRIVATE_BY_ROW,  nn__attention__zzprivate_weights_tq_by_row, 1u, 1u, (scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows)
#define nn_base__matrix__attention_residual_mix_tq__RUNS NN__GPU__ZZPRIVATE_BY_ROW, nn__attention__zzprivate_residual_mix_tq_by_row, 1u, 1u, (residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows)
#define nn_base__vector__rmsnorm_hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16__RUNS      NN__GPU__ZZPRIVATE_BY_ROW, nn__rmsnorm__zzprivate_rotate_gemv_groups_by_two,      1u, 1u, (out, rotated, o, values, weight, sign, gate, length, epsilon, overflowed)
#define nn_base__vector__rmsnorm_pair_hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_BY_ROW, nn__rmsnorm__zzprivate_pair_rotate_gemv_groups_by_two, 1u, 1u, (out, rotated, o, first, second, weight, sign, gate, length, epsilon, overflowed)
#define nn_base__vector__hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16__RUNS     NN__GPU__ZZPRIVATE_BY_ROW, nn__hadamard__zzprivate_rotate_gemv_groups_by_two,     1u, 1u, (out, rotated, values, sign, gate, length, overflowed)
#define nn_base__matrix__multiply_transpose_tq_tqfp16_fp16__RUNS     NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__multiply_transpose_tq_tqfp16_fp16_body,     NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (out, weights, weights_room, scales, scales_room, values, bits, rows, values_rows, columns, overflowed)
#define nn_base__vector__matrix_transpose_multiply_vector_tq_fp16_tqfp16__RUNS     NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__matrix_transpose_multiply_vector_tq_fp16_tqfp16_body, NN__GPU__ZZPRIVATE_EACH(columns), 256u, (out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed)
#define nn_base__vector__top_k_scored_pair__RUNS  NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__top_k_scored_pair_body, 1u, 256u, (values, stride, weights, x, bias, factor, length, k, score)
#define nn_base__matrix__top_k_scored_pair__RUNS  NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__top_k_scored_pair_body, NN__GPU__ZZPRIVATE_UP_TO(rows, NN__KERNELS__BLOCKS_MAX), 256u, (values, stride, values_row, weights, weights_row, x, bias, factor, length, k, score, rows)
#define nn_base__vector__multimax__RUNS           NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__multimax_body,          NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, values, knees, length, overflowed)
#define nn_base__matrix__attention_hyper_connection_logits_fp32__RUNS   NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_hyper_connection_logits_fp32_body,   NN__GPU__ZZPRIVATE_UP_TO(rows * ((NN__HYPER__MIX(mult) + 6ull) / 7ull), 4u * NN__KERNELS__BLOCKS_MAX), 64u, (lg, streams, fn, hidden, mult, norm_eps, rows, lg_stride)
#define nn_base__matrix__attention_hyper_connection_pre_fp32__RUNS      NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__attention_hyper_connection_pre_fp32_body,      NN__GPU__ZZPRIVATE_EACH(rows * hidden), 256u, (out, mix, streams, base, scale, hidden, mult, iters, epsilon, rows, mix_stride)
#define nn_base__matrix__rotate_adjacent_pairs__RUNS     NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__rotate_adjacent_pairs_body,    NN__GPU__ZZPRIVATE_EACH(rows * heads * (rotated / 2ull)), 256u, (out, values, angles, rows, heads, head_stride, row_stride, rotated, inverse, overflowed)
#define nn_base__vector__quotient_int32_int32_int32__RUNS    NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__quotient_int32_int32_int32_body,   NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, first, second, divisor, length, overflowed)
#define nn_base__vector__remainder_int32_int32_int32__RUNS   NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__remainder_int32_int32_int32_body,  NN__GPU__ZZPRIVATE_EACH(length), 256u, (out, first, second, divisor, length, overflowed)
#define nn_base__matrix__matrix_multiply_fast_fp16_fp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__matrix_multiply_fast_fp16_fp16_fp16_body, NN__GPU__ZZPRIVATE_EACH(rows * columns), 256u, (out, a, b, rows, columns, inner, overflowed)
#define nn_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_EACH(count * out_rows), 256u, (out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed)
#define nn_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_EACH(count * out_rows), 256u, (out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed)
#define nn_base__expert__rows_sum_fast_tq8__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__rows_sum_fast_tq8_body, NN__GPU__ZZPRIVATE_EACH(count * out_rows), 256u, (acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns)
#define nn_base__expert__rows_sum_fast_tq4__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__rows_sum_fast_tq4_body, NN__GPU__ZZPRIVATE_EACH(count * out_rows), 256u, (acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns)
#define nn_base__expert__rows_sum_grouped_fast_tq__RUNS NN__GPU__ZZPRIVATE_BY_ROW, nn__expert__zzprivate_rows_sum_fast_by_group, 1u, 1u, (acc, down, values, rows, weight, columns)
#define nn_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16_body, NN__KERNELS__BLOCKS_MAX, 256u, (out, gate, values, rows, columns, overflowed)
#define nn_base__vector__products_tq_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__products_tq_tqfp16_fp16_body, NN__KERNELS__BLOCKS_MAX, 256u, (list, overflowed)
#define nn_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_EACH(count * out_rows), 256u, (out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed)
#define nn_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_EACH(count * out_rows), 256u, (out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed)
#define nn_base__expert__rows_sum_fast_int8_tq8__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__rows_sum_fast_int8_tq8_body, NN__GPU__ZZPRIVATE_EACH(count * out_rows), 256u, (acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns)
#define nn_base__expert__rows_sum_fast_int8_tq4__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__expert__rows_sum_fast_int8_tq4_body, NN__GPU__ZZPRIVATE_EACH(count * out_rows), 256u, (acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns)
#define nn_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_EACH(rows), 256u, (out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed)
#define nn_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16_body, NN__KERNELS__BLOCKS_MAX, 256u, (out, gate, values, columns, overflowed)
#define nn_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16_body, NN__GPU__ZZPRIVATE_EACH(rows), 256u, (out, gate, values, weight, residual, rows, columns, overflowed)
#define nn_base__vector__products__RUNS          NN__GPU__ZZPRIVATE_BY_ROW,   nn__products__zzprivate_run,             1u, 1u, (table, overflowed)
#define nn_base__vector__products_entries__RUNS  NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__products_entries_body,  NN__KERNELS__BLOCKS_MAX, 256u, (entries, chosen, count, steps, matrices, overflowed)
#define nn_base__vector__products_quantise__RUNS NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__products_quantise_body, NN__KERNELS__BLOCKS_MAX, 256u, (entries, chosen, count, overflowed)
#define nn_base__vector__products_softmax__RUNS  NN__GPU__ZZPRIVATE_WIDE,     nn_base__vector__products_softmax_body,  NN__KERNELS__BLOCKS_MAX, 256u, (entries, chosen, count, overflowed)

/* ── EVERY ROW BECOMES A KERNEL AND A DOOR ─────────────────────────────────────────────────────────────── */
/* ⛳ A SERIAL BODY RUNS ON ONE LANE OF ONE BLOCK, so PLAIN sends every other lane home first; a WIDE body
 *   divides its work by lane and block itself (`contracts/abi/gpu.cuh`) and every lane runs it — which is
 *   also what its combine step needs, since that waits for every lane.
 * ⛳ THE TWO VALUE FORMS RUN THE BODY ON EVERY LANE AND LET THE FIRST ONE WRITE, so a value body may be
 *   wide and end in the combine step, which hands every lane the same answer. A serial value body is
 *   started one lane wide, so for it the two are the same thing. */
#define NN__GPU__ZZPRIVATE_ONE_LANE    if (nn__silicon__lane() != 0u || nn__silicon__block() != 0u) return;
#define NN__GPU__ZZPRIVATE_WIDE(BODY, NAMES)      (void)BODY NAMES;
#define NN__GPU__ZZPRIVATE_PLAIN(BODY, NAMES)     NN__GPU__ZZPRIVATE_ONE_LANE (void)BODY NAMES;
#define NN__GPU__ZZPRIVATE_FIRST_LANE  (nn__silicon__lane() == 0u && nn__silicon__block() == 0u)
#define NN__GPU__ZZPRIVATE_AS_INT(BODY, NAMES)                                                              \
    const uint64_t answer = (uint64_t)(uint32_t)BODY NN__GPU__ZZPRIVATE_AFTER_STAMP NAMES;                 \
    if (NN__GPU__ZZPRIVATE_FIRST_LANE)                                                                      \
        NN__GPU__ZZPRIVATE_OUT NAMES = NN__GPU__ZZPRIVATE_STAMP NAMES | answer;
#define NN__GPU__ZZPRIVATE_AS_FLOAT(BODY, NAMES)                                                            \
    const uint64_t answer = (uint64_t)nn__result__zzpackage_float_bits(                                     \
                                (float)BODY NN__GPU__ZZPRIVATE_AFTER_STAMP NAMES);                          \
    if (NN__GPU__ZZPRIVATE_FIRST_LANE)                                                                      \
        NN__GPU__ZZPRIVATE_OUT NAMES = NN__GPU__ZZPRIVATE_STAMP NAMES | answer;
#define NN__GPU__ZZPRIVATE_OUT(out, stamp, ...)          *out
#define NN__GPU__ZZPRIVATE_STAMP(out, stamp, ...)        stamp
#define NN__GPU__ZZPRIVATE_AFTER_STAMP(out, stamp, ...)  (__VA_ARGS__)

/* `(a, b, c)` -> `&a, &b, &c`: the pointer to each argument a launch by pointer takes; `SIZES` gives each
 * one's width and `COUNT` how many, for a launch that sets arguments one at a time. Twelve is the widest
 * a row may be — a verb's own operand limit. */
#define NN__GPU__ZZPRIVATE_NTH(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, N, ...)  N
#define NN__GPU__ZZPRIVATE_ADDRESSES(...)                                                                   \
    NN__GPU__ZZPRIVATE_NTH(__VA_ARGS__, NN__GPU__ZZPRIVATE_A16, NN__GPU__ZZPRIVATE_A15, NN__GPU__ZZPRIVATE_A14, NN__GPU__ZZPRIVATE_A13, NN__GPU__ZZPRIVATE_A12, NN__GPU__ZZPRIVATE_A11, NN__GPU__ZZPRIVATE_A10, NN__GPU__ZZPRIVATE_A9, NN__GPU__ZZPRIVATE_A8, \
                           NN__GPU__ZZPRIVATE_A7, NN__GPU__ZZPRIVATE_A6, NN__GPU__ZZPRIVATE_A5,             \
                           NN__GPU__ZZPRIVATE_A4, NN__GPU__ZZPRIVATE_A3, NN__GPU__ZZPRIVATE_A2,             \
                           NN__GPU__ZZPRIVATE_A1)(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A1(a)       &a
#define NN__GPU__ZZPRIVATE_A2(a, ...)  &a, NN__GPU__ZZPRIVATE_A1(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A3(a, ...)  &a, NN__GPU__ZZPRIVATE_A2(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A4(a, ...)  &a, NN__GPU__ZZPRIVATE_A3(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A5(a, ...)  &a, NN__GPU__ZZPRIVATE_A4(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A6(a, ...)  &a, NN__GPU__ZZPRIVATE_A5(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A7(a, ...)  &a, NN__GPU__ZZPRIVATE_A6(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A8(a, ...)  &a, NN__GPU__ZZPRIVATE_A7(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A9(a, ...)  &a, NN__GPU__ZZPRIVATE_A8(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A10(a, ...) &a, NN__GPU__ZZPRIVATE_A9(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A11(a, ...) &a, NN__GPU__ZZPRIVATE_A10(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A12(a, ...) &a, NN__GPU__ZZPRIVATE_A11(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A13(a, ...) &a, NN__GPU__ZZPRIVATE_A12(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A14(a, ...) &a, NN__GPU__ZZPRIVATE_A13(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A15(a, ...) &a, NN__GPU__ZZPRIVATE_A14(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_A16(a, ...) &a, NN__GPU__ZZPRIVATE_A15(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_SIZES(...)                                                                       \
    NN__GPU__ZZPRIVATE_NTH(__VA_ARGS__, NN__GPU__ZZPRIVATE_S16, NN__GPU__ZZPRIVATE_S15, NN__GPU__ZZPRIVATE_S14, NN__GPU__ZZPRIVATE_S13, NN__GPU__ZZPRIVATE_S12, NN__GPU__ZZPRIVATE_S11, NN__GPU__ZZPRIVATE_S10, NN__GPU__ZZPRIVATE_S9, NN__GPU__ZZPRIVATE_S8, \
                           NN__GPU__ZZPRIVATE_S7, NN__GPU__ZZPRIVATE_S6, NN__GPU__ZZPRIVATE_S5,             \
                           NN__GPU__ZZPRIVATE_S4, NN__GPU__ZZPRIVATE_S3, NN__GPU__ZZPRIVATE_S2,             \
                           NN__GPU__ZZPRIVATE_S1)(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S1(a)       sizeof(a)
#define NN__GPU__ZZPRIVATE_S2(a, ...)  sizeof(a), NN__GPU__ZZPRIVATE_S1(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S3(a, ...)  sizeof(a), NN__GPU__ZZPRIVATE_S2(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S4(a, ...)  sizeof(a), NN__GPU__ZZPRIVATE_S3(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S5(a, ...)  sizeof(a), NN__GPU__ZZPRIVATE_S4(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S6(a, ...)  sizeof(a), NN__GPU__ZZPRIVATE_S5(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S7(a, ...)  sizeof(a), NN__GPU__ZZPRIVATE_S6(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S8(a, ...)  sizeof(a), NN__GPU__ZZPRIVATE_S7(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S9(a, ...)  sizeof(a), NN__GPU__ZZPRIVATE_S8(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S10(a, ...) sizeof(a), NN__GPU__ZZPRIVATE_S9(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S11(a, ...) sizeof(a), NN__GPU__ZZPRIVATE_S10(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S12(a, ...) sizeof(a), NN__GPU__ZZPRIVATE_S11(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S13(a, ...) sizeof(a), NN__GPU__ZZPRIVATE_S12(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S14(a, ...) sizeof(a), NN__GPU__ZZPRIVATE_S13(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S15(a, ...) sizeof(a), NN__GPU__ZZPRIVATE_S14(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_S16(a, ...) sizeof(a), NN__GPU__ZZPRIVATE_S15(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_COUNT(...)                                                                       \
    NN__GPU__ZZPRIVATE_NTH(__VA_ARGS__, 16u, 15u, 14u, 13u, 12u, 11u, 10u, 9u, 8u, 7u, 6u, 5u, 4u, 3u, 2u, 1u)

/* The row's `FN##__RUNS` line is pasted and expanded into its five columns before the last step reads them.
 * Every door is expanded inside one `extern "C"` block below: the doors are nn's C interface, and the block
 * is how the C-subset gate knows which definitions escape on purpose. */
#define NN__GPU__ZZPRIVATE_ROW(PKG, RET, NAME, FN, PARAMS)   NN__GPU__ZZPRIVATE_SPREAD(FN, PARAMS, FN##__RUNS)
#define NN__GPU__ZZPRIVATE_SPREAD(FN, PARAMS, ...)          NN__GPU__ZZPRIVATE_EMIT(FN, PARAMS, __VA_ARGS__)
/* A row's arguments as a struct and as locals of the same names: `FIELDS` the struct's members from the row's
 * parameters, `LOCALS` each taken back out of `zz` under its own name — for a body run where the door's own
 * arguments are not in scope (the host's threads, and a by-name family's host body, below). */
#define NN__GPU__ZZPRIVATE_F1(p)       p;
#define NN__GPU__ZZPRIVATE_F2(p, ...)  p; NN__GPU__ZZPRIVATE_F1(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F3(p, ...)  p; NN__GPU__ZZPRIVATE_F2(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F4(p, ...)  p; NN__GPU__ZZPRIVATE_F3(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F5(p, ...)  p; NN__GPU__ZZPRIVATE_F4(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F6(p, ...)  p; NN__GPU__ZZPRIVATE_F5(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F7(p, ...)  p; NN__GPU__ZZPRIVATE_F6(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F8(p, ...)  p; NN__GPU__ZZPRIVATE_F7(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F9(p, ...)  p; NN__GPU__ZZPRIVATE_F8(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F10(p, ...) p; NN__GPU__ZZPRIVATE_F9(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F11(p, ...) p; NN__GPU__ZZPRIVATE_F10(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F12(p, ...) p; NN__GPU__ZZPRIVATE_F11(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F13(p, ...) p; NN__GPU__ZZPRIVATE_F12(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F14(p, ...) p; NN__GPU__ZZPRIVATE_F13(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F15(p, ...) p; NN__GPU__ZZPRIVATE_F14(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_F16(p, ...) p; NN__GPU__ZZPRIVATE_F15(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_FIELDS(...)                                                                      \
    NN__GPU__ZZPRIVATE_NTH(__VA_ARGS__, NN__GPU__ZZPRIVATE_F16, NN__GPU__ZZPRIVATE_F15, NN__GPU__ZZPRIVATE_F14, NN__GPU__ZZPRIVATE_F13, NN__GPU__ZZPRIVATE_F12, NN__GPU__ZZPRIVATE_F11, NN__GPU__ZZPRIVATE_F10, NN__GPU__ZZPRIVATE_F9, NN__GPU__ZZPRIVATE_F8, \
                           NN__GPU__ZZPRIVATE_F7, NN__GPU__ZZPRIVATE_F6, NN__GPU__ZZPRIVATE_F5,             \
                           NN__GPU__ZZPRIVATE_F4, NN__GPU__ZZPRIVATE_F3, NN__GPU__ZZPRIVATE_F2,             \
                           NN__GPU__ZZPRIVATE_F1)(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L1(a)       __typeof__(zz->a) a = zz->a;
#define NN__GPU__ZZPRIVATE_L2(a, ...)  NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L1(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L3(a, ...)  NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L2(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L4(a, ...)  NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L3(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L5(a, ...)  NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L4(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L6(a, ...)  NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L5(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L7(a, ...)  NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L6(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L8(a, ...)  NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L7(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L9(a, ...)  NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L8(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L10(a, ...) NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L9(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L11(a, ...) NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L10(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L12(a, ...) NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L11(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L13(a, ...) NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L12(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L14(a, ...) NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L13(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L15(a, ...) NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L14(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_L16(a, ...) NN__GPU__ZZPRIVATE_L1(a) NN__GPU__ZZPRIVATE_L15(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_LOCALS(...)                                                                      \
    NN__GPU__ZZPRIVATE_NTH(__VA_ARGS__, NN__GPU__ZZPRIVATE_L16, NN__GPU__ZZPRIVATE_L15, NN__GPU__ZZPRIVATE_L14, NN__GPU__ZZPRIVATE_L13, NN__GPU__ZZPRIVATE_L12, NN__GPU__ZZPRIVATE_L11, NN__GPU__ZZPRIVATE_L10, NN__GPU__ZZPRIVATE_L9, NN__GPU__ZZPRIVATE_L8, \
                           NN__GPU__ZZPRIVATE_L7, NN__GPU__ZZPRIVATE_L6, NN__GPU__ZZPRIVATE_L5,             \
                           NN__GPU__ZZPRIVATE_L4, NN__GPU__ZZPRIVATE_L3, NN__GPU__ZZPRIVATE_L2,             \
                           NN__GPU__ZZPRIVATE_L1)(__VA_ARGS__)
#define NN__GPU__ZZPRIVATE_UNPAREN(...)  __VA_ARGS__
/* ⛳ A FAMILY THAT FINDS KERNELS BY NAME (`SYS__SILICON_FAMILY__KERNELS_BY_NAME`, OpenCL) compiles its
 * kernels from these same rows in its own language, so no kernel is emitted here; the door passes instead the row's
 * host body and its arguments (`nn__silicon__host_body`), which the family runs where its device's compiler did not
 * build the kernel — the body on one lane of one block, the serial loop it is on any host. */
#ifndef SYS__SILICON_FAMILY__KERNELS_BY_NAME
/* ⛔⛔ EVERY KERNEL DECLARES THE MOST LANES IT CAN BE STARTED WITH, AND IT IS NOT A HINT. A kernel that
 *   declares nothing is compiled for 1,024 lanes a block, and a card that must hold 1,024 lanes' registers
 *   gives each one a quarter of what 256 would get. `MEASURED` on gfx906: the wide fp16 matvec
 *   compiled to exactly 64 VGPRs — the undeclared ceiling — with 16 spilled to scratch. No door here
 *   starts more than `NN__SILICON__LANES_MAX`, and the compiler refuses one that tries, so the
 *   declaration is the truth and not a promise. */
#define NN__GPU__ZZPRIVATE_BOUNDS  __launch_bounds__(NN__SILICON__LANES_MAX)
#define NN__GPU__ZZPRIVATE_KERNEL(FN, PARAMS, FORM, BODY, NAMES)                                            \
    static __global__ NN__GPU__ZZPRIVATE_BOUNDS void FN##__kernel PARAMS {                                  \
        FORM(BODY, NAMES)                                                                                   \
    }
#define NN__GPU__ZZPRIVATE_ADDRESS(FN)  ((const void*)FN##__kernel)
#define NN__GPU__ZZPRIVATE_HOST_BODY(FN, NAMES)
#else
#define NN__GPU__ZZPRIVATE_KERNEL(FN, PARAMS, FORM, BODY, NAMES)                                            \
    struct FN##__args { NN__GPU__ZZPRIVATE_FIELDS PARAMS };                                                 \
    static void FN##__host(void* zzargs) {                                                                  \
        const struct FN##__args* zz = (const struct FN##__args*)zzargs;                                     \
        NN__GPU__ZZPRIVATE_LOCALS NAMES                                                                     \
        FORM(BODY, NAMES)                                                                                   \
    }
#define NN__GPU__ZZPRIVATE_HOST_BODY(FN, NAMES)                                                             \
    struct FN##__args zzhost_args = { NN__GPU__ZZPRIVATE_UNPAREN NAMES };                                   \
    const nn__silicon__host_body zzhost = { FN##__host, &zzhost_args };
#define NN__GPU__ZZPRIVATE_ADDRESS(FN)  ((const void*)&zzhost)
#endif
#ifndef SYS__SILICON_FAMILY__RUNS_ON_HOST_THREADS
/* ⛔ A FAMILY WHOSE DOORS ARE KERNELS ANSWERS LAUNCH: only its runtime starts a kernel, so nn has no base for it here
 *   (▶ `silicon.cuh`), and a family that names none does not build. */
#ifndef NN__SILICON__LAUNCH__ANSWER
#error "a family whose doors are kernels answers nn__silicon__launch: #define NN__SILICON__LAUNCH__ANSWER to its own"
#endif
#define NN__GPU__ZZPRIVATE_LAUNCHED(FN, PARAMS, FORM, BODY, BLOCKS, THREADS, NAMES)                        \
    static_assert((THREADS) >= 1u && (THREADS) <= NN__SILICON__LANES_MAX,                                   \
                  #FN " starts more lanes in a block than every family can run");                          \
    NN__GPU__ZZPRIVATE_KERNEL(FN, PARAMS, FORM, BODY, NAMES)                                                \
    void FN PARAMS {                                                                                        \
        void* args[] = { NN__GPU__ZZPRIVATE_ADDRESSES NAMES };                                              \
        const size_t sizes[] = { NN__GPU__ZZPRIVATE_SIZES NAMES };                                          \
        NN__GPU__ZZPRIVATE_HOST_BODY(FN, NAMES)                                                             \
        nn__silicon__launch(NN__GPU__ZZPRIVATE_ADDRESS(FN), #FN "__kernel", BLOCKS, THREADS, args, sizes,   \
                            NN__GPU__ZZPRIVATE_COUNT NAMES);                                                \
    }
#else
/* ⭐ A FAMILY WHOSE BLOCKS ARE THREADS OF THIS PROCESS (`SYS__SILICON_FAMILY__RUNS_ON_HOST_THREADS`, the CPU)
 *   has no kernel to launch by pointer, so each door's arguments travel as one struct: the door fills it,
 *   and the block function — what the family's launch runs once for every block — takes each argument
 *   back out under its own name and runs the row's form exactly as a kernel would. The launch is handed
 *   the block function as the kernel and the struct as its one argument. */
#define NN__GPU__ZZPRIVATE_LAUNCHED(FN, PARAMS, FORM, BODY, BLOCKS, THREADS, NAMES)                        \
    static_assert((THREADS) >= 1u && (THREADS) <= NN__SILICON__LANES_MAX,                                   \
                  #FN " starts more lanes in a block than every family can run");                          \
    struct FN##__args { NN__GPU__ZZPRIVATE_FIELDS PARAMS };                                                 \
    static void FN##__block(void* zzargs) {                                                                 \
        const struct FN##__args* zz = (const struct FN##__args*)zzargs;                                     \
        NN__GPU__ZZPRIVATE_LOCALS NAMES                                                                     \
        FORM(BODY, NAMES)                                                                                   \
    }                                                                                                       \
    void FN PARAMS {                                                                                        \
        struct FN##__args zzs = { NN__GPU__ZZPRIVATE_UNPAREN NAMES };                                       \
        void* args[] = { &zzs };                                                                            \
        const size_t sizes[] = { sizeof zzs };                                                              \
        nn__silicon__launch((const void*)FN##__block, #FN "__block", BLOCKS, THREADS, args, sizes, 1u);     \
    }
#endif
/* ⛳ THE FORM SAYS HOW A ROW'S DOOR IS MADE: the four that run a body on the card, as a kernel the door launches;
 *   BY_ROW, as a door that calls its body on the host and launches nothing of its own. */
#define NN__GPU__ZZPRIVATE_EMIT(FN, PARAMS, FORM, BODY, BLOCKS, THREADS, NAMES)                            \
    FORM##__EMIT(FN, PARAMS, FORM, BODY, BLOCKS, THREADS, NAMES)
#define NN__GPU__ZZPRIVATE_WIDE__EMIT      NN__GPU__ZZPRIVATE_LAUNCHED
#define NN__GPU__ZZPRIVATE_PLAIN__EMIT     NN__GPU__ZZPRIVATE_LAUNCHED
#define NN__GPU__ZZPRIVATE_AS_INT__EMIT    NN__GPU__ZZPRIVATE_LAUNCHED
#define NN__GPU__ZZPRIVATE_AS_FLOAT__EMIT  NN__GPU__ZZPRIVATE_LAUNCHED
#define NN__GPU__ZZPRIVATE_BY_ROW__EMIT(FN, PARAMS, FORM, BODY, BLOCKS, THREADS, NAMES)                    \
    void FN PARAMS { BODY NAMES; }

/* ── ⭐ THE MANY-ROW RESIDUALS: THE FAMILY'S ONE-ROW DOOR, A ROW AT A TIME ─────────────────────────────────────────
 * nn's definition of `nn__matrix__attention_weights` and the three beside it is their one-row door run once a row: row `r`'s
 * query at `q + r · q_heads · head_dim`, its residual at `res + r · q_heads · (head_dim + 2)`, its weights at
 * `p + r · q_heads · span`, laid out there as the one-row door lays them — `span` the longest row's length, `first + rows`
 * over the window (row `r` scores `first + r + 1` positions) and `length` over a TurboQuant tier (every row all of it).
 * So a family that has no many-row kernel of its own runs, through these, the launches and the bits a position at a time
 * runs; one that has answers the door with its own launch and the same bits a row. Each calls the family's own table
 * (`sys__silicon__own_dispatcher`), where a door the family overrides is its own. */
static inline const nn__dispatcher* nn__attention__zzprivate_own(void) {
    return (const nn__dispatcher*)sys__silicon__own_dispatcher(nn_pkg_id);
}
static void nn__attention__zzprivate_weights_by_row(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                    uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    const nn__dispatcher* nn = nn__attention__zzprivate_own();
    const uint64_t span = first + rows, rf = NN__ATTENTION__RESIDUAL_FLOATS(head_dimension);
    for (uint64_t r = 0u; r < rows; ++r)
        nn->nn__vector__attention_weights(scores + r * query_heads * span, residual + r * query_heads * rf, query + r * query_heads * head_dimension, keys, query_heads,
                                 key_value_heads, head_dimension, first + r + 1u);
}
static void nn__attention__zzprivate_residual_mix_by_row(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                         uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    const nn__dispatcher* nn = nn__attention__zzprivate_own();
    const uint64_t span = first + rows, rf = NN__ATTENTION__RESIDUAL_FLOATS(head_dimension);
    for (uint64_t r = 0u; r < rows; ++r)
        nn->nn__vector__attention_residual_mix(residual + r * query_heads * rf, scores + r * query_heads * span, values, query_heads, key_value_heads, head_dimension,
                                      first + r + 1u);
}
static void nn__attention__zzprivate_weights_tq_by_row(float* scores, float* residual, const uint16_t* query, const uint8_t* codes,
                                                       const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                       uint64_t head_dimension, uint64_t length, uint64_t d, uint64_t rows) {
    const nn__dispatcher* nn = nn__attention__zzprivate_own();
    const uint64_t rf = NN__ATTENTION__RESIDUAL_FLOATS(head_dimension);
    for (uint64_t r = 0u; r < rows; ++r)
        nn->nn__vector__attention_weights_tq(scores + r * query_heads * length, residual + r * query_heads * rf, query + r * query_heads * head_dimension, codes, scales,
                                    query_heads, key_value_heads, head_dimension, length, d);
}
static void nn__attention__zzprivate_residual_mix_tq_by_row(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                            uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                            uint64_t d, uint64_t rows) {
    const nn__dispatcher* nn = nn__attention__zzprivate_own();
    const uint64_t rf = NN__ATTENTION__RESIDUAL_FLOATS(head_dimension);
    for (uint64_t r = 0u; r < rows; ++r)
        nn->nn__vector__attention_residual_mix_tq(residual + r * query_heads * rf, scores + r * query_heads * length, codes, scales, query_heads, key_value_heads,
                                         head_dimension, length, d);
}

/* ── ⭐ A ROUTED LAYER'S DOWNS, SEVERAL EXPERTS A CALL: THE FAMILY'S ONE-EXPERT DOOR, A GROUP AT A TIME ───────────────────────
 * nn's definition of `nn__expert__rows_sum_grouped`: group `i` is `nn__expert__rows_sum` of its matrix (`codes[i]`, `luts[i]`,
 * `out_rows[i]` rows at width `d[i]`) over its pairs (`pairs[i]` of `rows` from pair `pairs_at[i]`), onto `acc + out_at[i]`, the
 * groups in their order. A call's pairs name distinct out rows across every group (the MoE's downs: a pick's slot its own), so
 * every element of `acc` has one writer and the groups need no order between them; a token's picks are added by
 * `nn__expert__rows_reduce`, in their top-k order. A family with no answer of its own runs, through this, the launches and the
 * bits it ran an expert a call; one that has answers with one launch and the same bits a group. `…_fast_tq` the same under
 * NN-311's fast contract, a group at widths 4 and 8 through the family's own fast doors. */
static inline const nn__dispatcher* nn__expert__zzprivate_own(void) {
    return (const nn__dispatcher*)sys__silicon__own_dispatcher(nn_pkg_id);
}
static void nn__expert__zzprivate_rows_sum_by_group(float* acc, nn__expert_groups down, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                     uint64_t columns) {
    const nn__dispatcher* nn = nn__expert__zzprivate_own();
    for (uint64_t i = 0u; i < down.count && i < NN__EXPERT_GROUPS__MAX; ++i) {
        const uint64_t per = 16u / down.d[i], row_bytes = ((columns + per - 1u) / per) * 2u;   /* `nn__turboquant__row_bytes`, on the host */
        nn->nn__expert__rows_sum(acc + down.out_at[i], (const uint8_t*)(uintptr_t)down.codes[i], down.out_rows[i] * row_bytes,
                                 (const uint8_t*)(uintptr_t)down.luts[i], down.out_rows[i] * 2u, values, rows + 2u * down.pairs_at[i], weight,
                                 down.pairs[i], down.d[i], down.out_rows[i], columns);
    }
}
static void nn__expert__zzprivate_rows_sum_fast_by_group(float* acc, nn__expert_groups down, const uint16_t* values, const uint32_t* rows,
                                                          const uint16_t* weight, uint64_t columns) {
    const nn__dispatcher* nn = nn__expert__zzprivate_own();
    for (uint64_t i = 0u; i < down.count && i < NN__EXPERT_GROUPS__MAX; ++i) {
        const uint64_t per = 16u / down.d[i], row_bytes = ((columns + per - 1u) / per) * 2u;   /* `nn__turboquant__row_bytes`, on the host */
        (down.d[i] == 8u ? nn->nn__expert__rows_sum_fast_tq8 : nn->nn__expert__rows_sum_fast_tq4)(
            acc + down.out_at[i], (const uint8_t*)(uintptr_t)down.codes[i], down.out_rows[i] * row_bytes, (const uint8_t*)(uintptr_t)down.luts[i],
            down.out_rows[i] * 2u, values, rows + 2u * down.pairs_at[i], weight, down.pairs[i], down.out_rows[i], columns);
    }
}

/* ── ⭐ THE NORM AND ITS ROTATION: THE FAMILY'S TWO DOORS, ONE AFTER THE OTHER ────────────────────────────────────────────
 * nn's definition of `nn__vector__rmsnorm_hadamard_rotate`: `o = rmsnorm(x, w)`, then `rot = hadamard_rotate(o, sign)` over `n` — the two doors
 * a layer calls before a TurboQuant gemv, `o` kept for a reader of the unrotated row (a router). A family with no kernel of
 * its own runs, through this, those two launches and their bits; one that has answers it in one launch, the same bits. */
static void nn__rmsnorm__zzprivate_rotate_by_two(uint16_t* rotated, uint16_t* out, const uint16_t* values, const uint16_t* weight, const uint16_t* sign,
                                                 uint64_t length, float epsilon, unsigned int* overflowed) {
    const nn__dispatcher* nn = nn__attention__zzprivate_own();
    nn->nn__vector__rmsnorm_fp16_fp16_fp16(out, values, weight, length, epsilon, overflowed);
    nn->nn__vector__hadamard_rotate(rotated, out, sign, length, overflowed);
}

/* ── ⭐ TWO NORMS AND THEIR PAIR'S ROTATION: THE FAMILY'S THREE DOORS, ONE AFTER ANOTHER ──────────────────────────────────
 * nn's definition of `nn__vector__rmsnorm_pair_hadamard_rotate`: `o = rmsnorm(x, w)` and `o + n = rmsnorm(y, w)`, each row its own scale, then
 * `rot = hadamard_rotate(o, sign)` over the pair's `2n` — what a gate reading two vectors, each normed, hands one
 * TurboQuant gemv. A family with no kernel of its own runs, through this, those three launches and their bits; one that
 * has answers it in one launch, the same bits. */
static void nn__rmsnorm__zzprivate_pair_rotate_by_three(uint16_t* rotated, uint16_t* out, const uint16_t* first, const uint16_t* second, const uint16_t* weight,
                                                        const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed) {
    const nn__dispatcher* nn = nn__attention__zzprivate_own();
    nn->nn__vector__rmsnorm_fp16_fp16_fp16(out, first, weight, length, epsilon, overflowed);
    nn->nn__vector__rmsnorm_fp16_fp16_fp16(out + length, second, weight, length, epsilon, overflowed);
    nn->nn__vector__hadamard_rotate(rotated, out, sign, 2u * length, overflowed);
}

/* ── ⭐ A GATE'S END: THE RANK ROTATED, TWO PRODUCTS OVER IT, THE GATE — THE FAMILY'S THREE DOORS, ONE AFTER ANOTHER ──────
 * nn's definition of `nn__vector__hadamard_rotate_multiply_gate_tanh`: `rotated = hadamard_blocks(rank, sign)` in one block of `width`; `products`
 * = the TurboQuant gemv of `codes`' `2n` rows — forget's `n`, then gain's — over `rotated` (over `rank` itself at 16
 * bits, which is not rotated); then `o = gate_tanh(x, y, forget, gain)`. A message gate's end after its controller's
 * product down to the rank. A family with no kernel of its own runs, through this, those three launches and their bits,
 * `rotated` and `products` its scratch; one that has answers it in one launch, the same bits, and may leave them unwritten. */
static void nn__vector__zzprivate_gate_tanh_rank_by_three(uint16_t* out, uint16_t* rotated, uint16_t* products, const uint16_t* first, const uint16_t* second,
                                                          const uint16_t* rank, const uint16_t* sign, const uint8_t* codes, uint64_t codes_room,
                                                          const uint8_t* scales, uint64_t scales_room, uint64_t d, uint64_t length, uint64_t width,
                                                          unsigned int* overflowed) {
    const nn__dispatcher* nn = nn__attention__zzprivate_own();
    nn->nn__vector__hadamard_blocks(rotated, rank, sign, width, width, 0u, overflowed);
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16(products, codes, codes_room, scales, scales_room, d == 16u ? rank : rotated, d, 2u * length, width, overflowed);
    nn->nn__vector__gate_tanh(out, first, second, products, products + length, length, overflowed);
}

/* ── ⭐ A GEMV WHOSE INPUT IS NORMED AND ROTATED FIRST — THE FAMILY'S TWO DOORS, ONE AFTER THE OTHER (NN-247) ───────────
 * nn's definition of `nn__vector__rmsnorm_hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16`: `nn__vector__rmsnorm_hadamard_rotate(rot, o, x, w, sign, n, eps)`, then
 * `nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, g, rot, n)`; of `nn__vector__rmsnorm_pair_hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16`: `nn__vector__rmsnorm_pair_hadamard_rotate(rot, o, x, y, w, sign,
 * n, eps)`, then the groups over the pair's `2n`; of `nn__vector__hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16`: `nn__vector__hadamard_rotate(rot, x, sign, n)`, then
 * the groups over `rot`. What every model's quantised projection does after its norm — the rotated row written by one
 * launch and read back by every block of the next. A family with no kernel of its own runs, through these, those two
 * launches and their bits; one that has answers the door in one launch with the same bits — `out`, `rot` and `o` each the
 * two doors' — and writes `rot` and `o` as the first door does, for a reader after (the experts' hand reads `rot`). */
static void nn__rmsnorm__zzprivate_rotate_gemv_groups_by_two(uint16_t* out, uint16_t* rotated, uint16_t* o, const uint16_t* values,
                                                             const uint16_t* weight, const uint16_t* sign, nn__matrix_groups gate,
                                                             uint64_t length, float epsilon, unsigned int* overflowed) {
    const nn__dispatcher* nn = nn__attention__zzprivate_own();
    nn->nn__vector__rmsnorm_hadamard_rotate(rotated, o, values, weight, sign, length, epsilon, overflowed);
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, gate, rotated, length, overflowed);
}
static void nn__rmsnorm__zzprivate_pair_rotate_gemv_groups_by_two(uint16_t* out, uint16_t* rotated, uint16_t* o, const uint16_t* first,
                                                                  const uint16_t* second, const uint16_t* weight, const uint16_t* sign,
                                                                  nn__matrix_groups gate, uint64_t length, float epsilon,
                                                                  unsigned int* overflowed) {
    const nn__dispatcher* nn = nn__attention__zzprivate_own();
    nn->nn__vector__rmsnorm_pair_hadamard_rotate(rotated, o, first, second, weight, sign, length, epsilon, overflowed);
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, gate, rotated, 2u * length, overflowed);
}
static void nn__hadamard__zzprivate_rotate_gemv_groups_by_two(uint16_t* out, uint16_t* rotated, const uint16_t* values, const uint16_t* sign,
                                                              nn__matrix_groups gate, uint64_t length, unsigned int* overflowed) {
    const nn__dispatcher* nn = nn__attention__zzprivate_own();
    nn->nn__vector__hadamard_rotate(rotated, values, sign, length, overflowed);
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, gate, rotated, length, overflowed);
}

extern "C" {
/* ── ⭐ THE TYPED LIST: ITS ENTRIES, THEN ITS SECOND PASSES ──────────────────────────────────────────────────────────────
 * nn's definition of `nn__vector__products`: the family's own entries door over every entry of the table, then — where an
 * entry's out is tqint8 or tq8 — its quantising pass, read from the RAM mirror, and where an entry has a softmax's state its
 * softmax's pass (block 1). A family with its own answer plans its
 * launches from the same mirror and keeps its plan in the table's slot. */
static void nn__products__zzprivate_run(nn__products_table* table, unsigned int* overflowed) {
    const nn__dispatcher* nn = nn__attention__zzprivate_own();
    if (table == 0 || table->count == 0ull) return;
    nn->nn__vector__products_entries((const nn__products_entry*)(uintptr_t)table->entries, 0, table->count, (const nn__products_step*)(uintptr_t)table->steps,
                                     (const nn__operand*)(uintptr_t)table->matrices, overflowed);
    for (uint64_t k = 0ull; k < table->count; ++k) {
        const uint64_t format = ((const nn__products_entry*)(uintptr_t)table->entries_ram)[k].out.format;
        if (format == NN__DATATYPE_TQINT8 || format == NN__DATATYPE_TQ4 || format == NN__DATATYPE_TQ8) {
            nn->nn__vector__products_quantise((const nn__products_entry*)(uintptr_t)table->entries, 0, table->count, overflowed);
            break;
        }
    }
    if (table->softmax != 0ull) nn->nn__vector__products_softmax((const nn__products_entry*)(uintptr_t)table->entries, 0, table->count, overflowed);
}

nn__CONTRACT__DOORS(NN__GPU__ZZPRIVATE_ROW, nn)
}

#endif /* SILVANN__PACKAGES_NN_GPU_DOORS_CUH */
