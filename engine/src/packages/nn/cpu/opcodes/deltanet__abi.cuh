#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_DELTANET__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_DELTANET__ABI_CUH
/* ══ THE DeltaNet STATE'S VERBS, ON THE PROGRAM'S SIDE ═════════════════════════════════════════════════
 * The checks are their bodies' in `deltanet__impl.cuh`, sharing its two shape helpers so the bounds
 * cannot differ between the two roads; the arithmetic is the door's. ▶ `vector__abi.cuh`. */

#include "../doors.cuh"

/* ══ THE DeltaNet STATE'S MATH, THE MATRIX'S METHODS ════════════════════════════════════════════════════════════════════
 * ⚖ 2026-12-06 *"ok and we can also have nn__deltanet which is a child of matrix so we can defun the deltanets function
 * from the base matrix functions"* · *"keep the step fused, just name its arguments. if it is a matrix operand make it
 * also a matrix method with its own operation list, as what i am using here for a deltanet step might be used by a
 * different setup for a different usecase or with different parameters over the same base primitive"*. The verbs are the
 * math over a matrix of floats; DeltaNet's words, which name the action, are defuns over them in nn's init.lisp. */

/* An fp32 matrix operand read: 0, or the refusal — not a matrix (NMNO), another datatype (NMDT). */
static inline uint64_t nn__deltanet__zzprivate_state(const sys__heap_node* operand, nn__matrix__read_out* state) {
    const uint64_t fault_reason = nn__matrix__read(operand, state);
    if (fault_reason != 0ull) return fault_reason;
    if (state->vector) return NN__MATRIX__FAULT_NOT;
    return state->datatype == NN__DATATYPE_FP32 ? 0ull : NN__MATRIX__FAULT_DATATYPE;
}

/* `(nn__matrix__decay_add_outer matrix log_decay left right)` — `matrix ← e^log_decay · matrix + left · rightᵀ`, in place:
 * an fp32 matrix of `left`'s length in rows and `right`'s in columns, the two fp16 vectors; answers the matrix. The decay
 * is taken to its exponential here, on the host, so the door receives the factor itself; nothing in it rounds to a half,
 * so it has no fault word. Refused: vectors of other lengths (NPLN). */
static sys__heap_node nn_abi__matrix__decay_add_outer(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[1].dtype != SYS__KIND__VALUE_FLOAT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    nn__matrix__read_out matrix;
    uint64_t fault_reason = nn__deltanet__zzprivate_state(&argv[0], &matrix);
    const unsigned left_index[1] = { 2u }, right_index[1] = { 3u };
    uint64_t left_at[1] = { 0ull }, right_at[1] = { 0ull }, left_length = 0ull, right_length = 0ull;
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, left_index, 1u, NN__DATATYPE_FP16, left_at, &left_length);
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, right_index, 1u, NN__DATATYPE_FP16, right_at, &right_length);
    if (fault_reason == 0ull && (left_length != matrix.rows || right_length != matrix.cols))
        fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const float decay = nn__silicon__expf((float)sys__heap_node__real(argv[1].args[0]));
    nn->nn__matrix__decay_add_outer((float*)(uintptr_t)matrix.data_at, (const uint16_t*)(uintptr_t)left_at[0],
                                  (const uint16_t*)(uintptr_t)right_at[0], decay, matrix.rows, matrix.cols);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(nn__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16 weights in out)` — an fp32 matrix's transpose times an fp16 vector,
 * into out, fp16: `out[c] = Σ_r weights[r][c]·in[r]`, the sums in fp32 — a DeltaNet state read out by a query or a key.
 * Refused: an input or out of another length (NPLN). */
static sys__heap_node nn_abi__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                                 sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out weights;
    uint64_t fault_reason = nn__deltanet__zzprivate_state(&argv[0], &weights);
    const unsigned in_index[1] = { 1u }, out_index[1] = { 2u };
    uint64_t in_at[1] = { 0ull }, out_at[1] = { 0ull }, in_length = 0ull, out_length = 0ull;
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, in_index, 1u, NN__DATATYPE_FP16, in_at, &in_length);
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, out_index, 1u, NN__DATATYPE_FP16, out_at, &out_length);
    if (fault_reason == 0ull && (in_length != weights.rows || out_length != weights.cols))
        fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16((uint16_t*)(uintptr_t)out_at[0], (const float*)(uintptr_t)weights.data_at,
                            (const uint16_t*)(uintptr_t)in_at[0], weights.rows, weights.cols, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* ── THE CAUSAL CONV — one token, every channel, and the window rolled forward ─────────────────────── */
/* `(nn__deltanet__conv_step w s x out ch)` — one step of the causal convolution: the window `s` shifts in
 * `x`, and `out` is the tap-weighted sum. */
static sys__heap_node nn_abi__deltanet__conv_step(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t w_at = 0, s_at = 0, x_at = 0, o_at = 0, w_room = 0, s_room = 0, x_room = 0, o_room = 0;
    if (argv[4].dtype != SYS__KIND__VALUE_INT
     || !nn__primitives__room(&argv[0], &w_at, &w_room)
     || !nn__primitives__room(&argv[1], &s_at, &s_room)
     || !nn__primitives__room(&argv[2], &x_at, &x_room)
     || !nn__primitives__room(&argv[3], &o_at, &o_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t ch = argv[4].args[0];
    if (ch == 0ull || ch > 0xFFFFFFFFFFFFFFFFull / NN__DELTANET__CONV_TAPS)
        return sys__engine__abi__error(NN__DELTANET__FAULT_BOUNDS);
    if (!nn__primitives__fits(ch * NN__DELTANET__CONV_TAPS, w_room)
     || !nn__primitives__fits(ch * NN__DELTANET__CONV_WINDOW, s_room)
     || !nn__primitives__fits(ch, x_room)
     || !nn__primitives__fits(ch, o_room)) return sys__engine__abi__error(NN__DELTANET__FAULT_BOUNDS);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__deltanet__conv_step((uint16_t*)(uintptr_t)o_at, (uint16_t*)(uintptr_t)s_at, (const uint16_t*)(uintptr_t)w_at,
                              (const uint16_t*)(uintptr_t)x_at, ch, ctx->fault_word);
    return nn_abi__answer__operand(&argv[3]);
}

/* ── ⭐⭐ THE STEP, EVERY HEAD IN ONE LAUNCH — fused because the state is read once and written once ──────────────────────
 * `(nn__vector__delta_update_readout_rmsnorm_gate state query_key_value gate beta log_decay norm_weight out
 * gate_function)` — every value head's recurrence at one token, its operations in their order: the query and the key
 * l2-normalized; the delta `(value − e^g · stateᵀ·key) · beta`; the state decayed and the key's outer product with the
 * delta added; the readout `stateᵀ·query`; rmsnorm'd, times `norm_weight`, times the gate function of `gate`. `state` an
 * fp32 matrix of `value_heads · head_dimension` rows of `head_dimension` — a head's own square each — read and written
 * in place; `query_key_value` an fp16 vector, the queries then the keys (`key_heads` each) then the values; `gate` and
 * `out` fp16 of `value_heads · head_dimension`; `beta` and `log_decay` fp16 of `value_heads`; `norm_weight` fp16 of
 * `head_dimension`; `gate_function` 'silu (Qwen 3.5's) or 'sigmoid (Flash-Next's). The heads come from the shapes.
 * Answers out. Refused: lengths the heads do not make (NPLN), key heads that do not divide the value heads (DNBN),
 * another gate function (OPCL). ▶ `kernels.cuh` for the arithmetic. */
static sys__heap_node nn_abi__vector__delta_update_readout_rmsnorm_gate(const sys__heap_node* argv, unsigned argc,
                                                                               sys__engine__ctx* ctx) {
    if (argc != 8u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out state;
    uint64_t fault_reason = nn__deltanet__zzprivate_state(&argv[0], &state);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const uint64_t head_dimension = state.cols;
    if (head_dimension == 0ull || state.rows % head_dimension != 0ull) return sys__engine__abi__error(NN__MATRIX__FAULT_SHAPE);
    const uint64_t value_heads = state.rows / head_dimension;
    const unsigned index[6] = { 1u, 2u, 3u, 4u, 5u, 6u };
    uint64_t at[6] = { 0ull, 0ull, 0ull, 0ull, 0ull, 0ull }, length[6] = { 0ull, 0ull, 0ull, 0ull, 0ull, 0ull };
    for (unsigned i = 0u; i < 6u && fault_reason == 0ull; ++i)
        fault_reason = nn__vector__zzpackage_operands(argv, &index[i], 1u, NN__DATATYPE_FP16, &at[i], &length[i]);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const uint64_t columns = length[0] / head_dimension;          /* the query, key and value rows of a head's width */
    if (length[0] % head_dimension != 0ull || columns <= value_heads || (columns - value_heads) % 2ull != 0ull
     || length[1] != value_heads * head_dimension || length[2] != value_heads || length[3] != value_heads
     || length[4] != head_dimension || length[5] != value_heads * head_dimension)
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_LENGTH);
    const uint64_t key_heads = (columns - value_heads) / 2ull;
    if (value_heads % key_heads != 0ull || value_heads > 0xFFFFFFFFull) return sys__engine__abi__error(NN__DELTANET__FAULT_BOUNDS);
    unsigned int gate_function = 2u;
    const char* const spellings[2] = { "silu", "sigmoid" };
    for (unsigned g = 0u; g < 2u; ++g) {
        uint64_t spelled = 0ull;
        while (spellings[g][spelled] != '\0') ++spelled;
        sys__heap_node name;
        if (!sys__closure_bindings__quoted_name(ctx->base, (const uint8_t*)spellings[g], spelled, &name))
            return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
        if (name.dtype == argv[7].dtype && name.args[0] == argv[7].args[0]) gate_function = g;
    }
    if (gate_function == 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_NOT_LISTED);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    if (gate_function == NN__DELTANET__GATE_SILU)
        nn->nn__vector__delta_update_readout_rmsnorm_gate((float*)(uintptr_t)state.data_at, (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                             (const uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[3], (const uint16_t*)(uintptr_t)at[4],
                             (uint16_t*)(uintptr_t)at[5], key_heads, value_heads, head_dimension, ctx->fault_word);
    else
        nn->nn__matrix__delta_update_readout_rmsnorm_gate((float*)(uintptr_t)state.data_at, (const uint16_t*)(uintptr_t)at[0],
                                   (const uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[2],
                                   (const uint16_t*)(uintptr_t)at[3], (const uint16_t*)(uintptr_t)at[4],
                                   (uint16_t*)(uintptr_t)at[5], key_heads, value_heads, head_dimension, 1u, gate_function,
                                   ctx->fault_word);
    return nn_abi__answer__operand(&argv[6]);
}

SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__decay_add_outer)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__delta_update_readout_rmsnorm_gate)
SYS__ENGINE__ABI__ENTRY(nn_abi__deltanet__conv_step)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_DELTANET__ABI_CUH */
