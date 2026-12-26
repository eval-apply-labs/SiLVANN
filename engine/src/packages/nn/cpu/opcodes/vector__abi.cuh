#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_VECTOR__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_VECTOR__ABI_CUH
/* ══ THE ADAPTER'S BODY. ▶ `vector__abi__header.cuh` for what it is and why it is scaffolding. ══════ */

#include "../doors.cuh"   /* the doors this verb launches through, on the worker's silicon */

/* ══ A VECTOR'S OPERANDS — ⚖ 2026-12-06 *"i also still see the n in the vector functions"* · *"build the typed operators too
 * in the nightly session, basically the point is to be able to reimplement these functions in the silicon specific doors
 * so they have to be typed"*. A verb reads its count from its vectors, a part of one given through its view
 * (`nn__vector__view`); a buffer nobody typed is no vector, and is refused (NPDT). Each arithmetic verb is a generic over
 * typed operators named for their operands' datatypes (`nn__vector__scale_fp16_fp16`), each one door a family can answer. */

/* A vector operand read: where its values are, its datatype and its length. 0, or the refusal. */
static inline uint64_t nn__vector__zzpackage_operand(const sys__heap_node* operand, uint64_t* values_at, uint64_t* datatype,
                                                     uint64_t* length) {
    uint64_t room = 0ull;
    if (!nn__primitives__room(operand, values_at, &room)) return nn__primitives__room_refusal(operand, SYS__OPCODES__FAULT_TYPE);
    if (!nn__primitives__shape(operand, datatype, length)) return SYS__OPCODES__FAULT_TYPE;
    return *datatype == NN__DATATYPE_NONE ? NN__PRIMITIVES__FAULT_DATATYPE : 0ull;
}

/* `count` vector operands of `datatype` and one length read: their values' addresses into `values_at` and the length.
 * 0, or the refusal — another datatype (NPDT), another length (NPLN). */
static inline uint64_t nn__vector__zzpackage_operands(const sys__heap_node* argv, const unsigned* element, unsigned count,
                                                      uint64_t datatype, uint64_t* values_at, uint64_t* length) {
    for (unsigned i = 0u; i < count; ++i) {
        uint64_t own_datatype = 0ull, own_length = 0ull;
        const uint64_t fault_reason = nn__vector__zzpackage_operand(&argv[element[i]], &values_at[i], &own_datatype, &own_length);
        if (fault_reason != 0ull) return fault_reason;
        if (own_datatype != datatype) return NN__PRIMITIVES__FAULT_DATATYPE;
        if (i == 0u) *length = own_length;
        else if (own_length != *length) return NN__PRIMITIVES__FAULT_LENGTH;
    }
    return 0ull;
}

/* The bytes of a vector of an element datatype and `length` elements, counted in the 2-byte units the copying doors
 * move: 0, or the refusal — a datatype no element has (NPDT), bytes an odd count (NPLN). */
static inline uint64_t nn__vector__zzprivate_halves(uint64_t datatype, uint64_t length, uint64_t* halves) {
    if (!NN__DATATYPE_IS_ELEMENT(datatype)) return NN__PRIMITIVES__FAULT_DATATYPE;
    const uint64_t bytes = length * NN__DATATYPE_WIDTH(datatype);
    if (bytes % 2ull != 0ull) return NN__PRIMITIVES__FAULT_LENGTH;
    *halves = bytes / 2ull;
    return 0ull;
}

/* `(nn__vector__zero vector)` — every element of the vector set to zero, answering it: any element datatype, the one
 * verb here with nothing to overflow, so it launches with no fault word. A vector of bytes an odd count long is refused
 * (NPLN): the door clears halves. */
static sys__heap_node nn_abi__vector__zero(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 1u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t values_at = 0ull, datatype = 0ull, length = 0ull, halves = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operand(&argv[0], &values_at, &datatype, &length);
    if (fault_reason == 0ull) fault_reason = nn__vector__zzprivate_halves(datatype, length, &halves);
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__zero((uint16_t*)(uintptr_t)values_at, halves);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(nn__vector__copy source out)` — the source's elements into out, answering it, bit for bit — a float's two halves as they
 * lie — so a state of floats is kept and given back whole; a part of a vector is copied through its view. The two of one
 * datatype (NPDT) and one length (NPLN), and apart (NPBN where they overlap). ⛳ ON THE DEVICE, QUEUED: not
 * `nn__buffer__copy`, which is a crossing between workers — it waits for the card and goes through RAM. ⚖ 2026-10-19: a
 * draft's check keeps each KDA layer's state after its first position, to give it back if the draft is refused. */
static sys__heap_node nn_abi__vector__copy(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t source_at = 0ull, source_datatype = 0ull, source_length = 0ull, halves = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operand(&argv[0], &source_at, &source_datatype, &source_length);
    if (fault_reason == 0ull) fault_reason = nn__vector__zzprivate_halves(source_datatype, source_length, &halves);
    const unsigned out_index[1] = { 1u };
    uint64_t out_at[1] = { 0ull }, out_length = 0ull;
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, out_index, 1u, source_datatype, out_at, &out_length);
    if (fault_reason == 0ull && out_length != source_length) fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason == 0ull && source_at < out_at[0] + 2ull * halves && out_at[0] < source_at + 2ull * halves)
        fault_reason = NN__PRIMITIVES__FAULT_BOUNDS;
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__copy((uint16_t*)(uintptr_t)out_at[0], (const uint16_t*)(uintptr_t)source_at, halves);
    return nn_abi__answer__operand(&argv[1]);
}

/* One value of a list as a vector: a name, read where the verb runs, or the value itself. Where its values are, its
 * datatype and its length, and the hold a name's read left in `held` for the caller to give back. 0, or the refusal. */
static inline uint64_t nn__vector__zzprivate_listed(const sys__engine__ctx* ctx, sys__heap_node value,
                                                    sys__heap_node* held, uint64_t* values_at, uint64_t* datatype,
                                                    uint64_t* length) {
    *held = sys__heap_node__nothing();
    /* ⛳ A NAME MENTIONED READS AS THE SAME NAME QUOTED: a list the program wrote arrives unevaluated, its names as
     * written. */
    if (value.dtype == SYS__KIND__BINDING_REFERENCE)        value.dtype = SYS__KIND__QUOTED_NAME;
    if (value.dtype == SYS__KIND__STRING_BINDING_REFERENCE) value.dtype = SYS__KIND__QUOTED_STRING_NAME;
    if (sys__closure_bindings__numbered(value.dtype) || sys__closure_bindings__spelled(value.dtype)) {
        *held = sys__closure_bindings__get(ctx->base->args[SYS__COMPUTING_BASE__BINDINGS], &value);
        value = *held;
    }
    return nn__vector__zzpackage_operand(&value, values_at, datatype, length);
}

/* A hold a name's read left, given back. */
static inline void nn__vector__zzprivate_let_go(const sys__heap_node* held) {
    if (sys__heap_node__carries_reference(held->dtype) && held->args[0] != 0ull)
        (void)sys__heap_object__release(held->args[0]);
}

/* `(nn__matrix__from_vectors vectors out)` — a list of vectors, wherever each lies, copied in its order into the
 * rows of out, a matrix of their datatype with a row for each and their length for its columns; answers out. ⚖
 * 2026-12-07 *"actually the function is nn__matrix__from_vectors, if the setup works. because in theory they might
 * not be contiguous... otherwise if we want to restrict it to a contiguous slice we can do an attention specific
 * verb"*. The list is the vectors' names as the program writes it, `'(first second third)`, each read where the verb
 * runs, or a list of vectors something computed. A vector already in its own row stays where it is; each other is
 * the copy verb's door, bit for bit. Every vector is read before the first is copied, so a refusal leaves out as it
 * was. Refused: a list that is not out's rows or a vector that is not its columns (NMSH), a buffer nobody typed or a
 * vector of another datatype (NPDT), a vector over out's bytes that is not its own row (NPBN), and a list that is no
 * list or a name bound to no vector (OPCT). */
static sys__heap_node nn_abi__matrix__from_vectors(const sys__heap_node* argv, unsigned argc,
                                                             sys__engine__ctx* ctx) {
    if (argc != 2u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    const sys__heap_node list = argv[0];
    if (ctx == 0 || (list.dtype != SYS__KIND__OBJECT_REFERENCE && list.dtype != SYS__KIND__QUOTED_LIST)
        || !sys__sublist__is(list.args[0]))
        return nn_abi__vector__error(SYS__OPCODES__FAULT_TYPE);
    nn__matrix__read_out out;
    uint64_t fault_reason = nn__matrix__read(&argv[1], &out);
    if (fault_reason == 0ull && out.vector) fault_reason = NN__MATRIX__FAULT_NOT;
    if (fault_reason == 0ull && out.datatype != NN__DATATYPE_FP16 && out.datatype != NN__DATATYPE_TQFP16
        && out.datatype != NN__DATATYPE_FP32)
        fault_reason = NN__MATRIX__FAULT_DATATYPE;
    const uint64_t count = sys__sublist__length(list.args[0]);
    if (fault_reason == 0ull && count != out.rows) fault_reason = NN__MATRIX__FAULT_SHAPE;
    const uint64_t row_bytes = out.cols * NN__DATATYPE_WIDTH(out.datatype);
    const uint64_t out_end = out.data_at + out.rows * row_bytes;
    for (uint64_t row = 0ull; fault_reason == 0ull && row < count; ++row) {
        sys__heap_node held;
        uint64_t values_at = 0ull, datatype = 0ull, length = 0ull;
        fault_reason = nn__vector__zzprivate_listed(ctx, sys__sublist__nth(list.args[0], row), &held, &values_at,
                                                    &datatype, &length);
        nn__vector__zzprivate_let_go(&held);
        if (fault_reason == 0ull && datatype != out.datatype) fault_reason = NN__PRIMITIVES__FAULT_DATATYPE;
        if (fault_reason == 0ull && length != out.cols) fault_reason = NN__MATRIX__FAULT_SHAPE;
        const uint64_t row_at = out.data_at + row * row_bytes;
        if (fault_reason == 0ull && values_at != row_at && values_at < out_end && out.data_at < values_at + row_bytes)
            fault_reason = NN__PRIMITIVES__FAULT_BOUNDS;
    }
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    for (uint64_t row = 0ull; row < count; ++row) {
        sys__heap_node held;
        uint64_t values_at = 0ull, datatype = 0ull, length = 0ull;
        (void)nn__vector__zzprivate_listed(ctx, sys__sublist__nth(list.args[0], row), &held, &values_at, &datatype,
                                           &length);
        const uint64_t row_at = out.data_at + row * row_bytes;
        if (values_at != row_at)
            nn->nn__vector__copy((uint16_t*)(uintptr_t)row_at, (const uint16_t*)(uintptr_t)values_at, row_bytes / 2ull);
        nn__vector__zzprivate_let_go(&held);
    }
    return nn_abi__answer__operand(&argv[1]);
}

/* `(nn__vector__convert_fp16_fp32 vector out)` — an fp16 vector into an fp32 vector of its length, each
 * element exactly — a vector into a residual kept as floats (DeepSeek-V4's streams, ▶
 * nn__vector__attention_hyper_connection_pre_fp32), the conversion `nn__vector__convert` names for the pair. The two apart. */
static sys__heap_node nn_abi__vector__convert_fp16_fp32(const sys__heap_node* argv, unsigned argc,
                                                                  sys__engine__ctx* ctx) {
    if (argc != 2u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    const unsigned in_index[1] = { 0u }, out_index[1] = { 1u };
    uint64_t in_at[1] = { 0ull }, out_at[1] = { 0ull }, length = 0ull, out_length = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, in_index, 1u, NN__DATATYPE_FP16, in_at, &length);
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, out_index, 1u, NN__DATATYPE_FP32, out_at, &out_length);
    if (fault_reason == 0ull && out_length != length) fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason == 0ull && (length > (1ull << 32) || (in_at[0] < out_at[0] + 4ull * length && out_at[0] < in_at[0] + 2ull * length)))
        fault_reason = NN__PRIMITIVES__FAULT_BOUNDS;
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__convert_fp16_fp32((float*)(uintptr_t)out_at[0], (const uint16_t*)(uintptr_t)in_at[0], length);
    return nn_abi__answer__operand(&argv[1]);
}

/* One fp16 vector in and one out of its length, the door `which` names: 0 exp, 1 softplus, 2 tanh, 3 the softmax, 4
 * sigmoid, 5 l2_normalize. A length of zero is refused where the door reduces (the softmax and the norm: no mean, no
 * norm). */
static inline sys__heap_node nn__vector__zzprivate_unary(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                         unsigned element) {
    if (argc != 2u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    const unsigned index[2] = { 0u, 1u };
    uint64_t at[2] = { 0ull, 0ull }, length = 0ull;
    const uint64_t fault_reason = nn__vector__zzpackage_operands(argv, index, 2u, NN__DATATYPE_FP16, at, &length);
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    if (length == 0ull && (element == 3u || element == 5u)) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    if (element == 0u) nn->nn__vector__exp_fp16_fp16((uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[0], length, ctx->fault_word);
    else if (element == 1u)
        nn->nn__vector__softplus_fp16_fp16((uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[0], length, ctx->fault_word);
    else if (element == 2u) nn->nn__vector__tanh_fp16_fp16((uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[0], length, ctx->fault_word);
    else if (element == 3u) nn->nn__vector__softmax_fp16_fp16((uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[0], length, ctx->fault_word);
    else if (element == 4u) nn->nn__vector__sigmoid_fp16_fp16((uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[0], length, ctx->fault_word);
    else nn->nn__vector__l2_normalize_fp16_fp16((uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[0], length, ctx->fault_word);
    return nn_abi__answer__operand(&argv[1]);
}
/* `(nn__vector__exp values out)` — `out[i] = exp(values[i])`; `nn__vector__exp_fp16_fp16` its typed operator, fp16 in and out. */
static sys__heap_node nn_abi__vector__exp(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 0u);
}
/* `(nn__vector__exp_fp16_fp16 values out)` — an fp16 vector's exponentials into an fp16 vector of its length. */
static sys__heap_node nn_abi__vector__exp_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 0u);
}
/* `(nn__vector__softplus values out)` — `out[i] = log(1 + exp(values[i]))`, in the form that is total: `max(x, 0) +
 * log1p(exp(−|x|))`, the exponent never positive. */
static sys__heap_node nn_abi__vector__softplus(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 1u);
}
/* `(nn__vector__softplus_fp16_fp16 values out)` — an fp16 vector's softplus into an fp16 vector of its length. */
static sys__heap_node nn_abi__vector__softplus_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 1u);
}
/* `(nn__vector__tanh values out)` — `out[i] = tanh(values[i])`. */
static sys__heap_node nn_abi__vector__tanh(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 2u);
}
/* `(nn__vector__tanh_fp16_fp16 values out)` — an fp16 vector's tanh into an fp16 vector of its length. */
static sys__heap_node nn_abi__vector__tanh_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 2u);
}
/* `(nn__vector__softmax values out)` — `out[i] = exp(values[i] − max) / Σ_j exp(values[j] − max)`: a reduction, a second
 * reduction, then a broadcast, three passes kept where a reader can follow why they are right. A vector of no elements
 * is refused. ⚖ 2026-12-06 *"also isnt 2.11 a vector method?"*. */
static sys__heap_node nn_abi__vector__softmax(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 3u);
}
/* `(nn__vector__softmax_fp16_fp16 values out)` — an fp16 vector's softmax into an fp16 vector of its length. */
static sys__heap_node nn_abi__vector__softmax_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 3u);
}
/* `(nn__vector__sigmoid values out)` — `out[i] = 1 / (1 + exp(−values[i]))`, elementwise. */
static sys__heap_node nn_abi__vector__sigmoid(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 4u);
}
/* `(nn__vector__sigmoid_fp16_fp16 values out)` — an fp16 vector's sigmoid into an fp16 vector of its length. */
static sys__heap_node nn_abi__vector__sigmoid_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 4u);
}
/* `(nn__vector__l2_normalize values out)` — `out[i] = values[i] · rsqrt(Σ_j values[j]² + 1e-6)`: ⛔ a SUM, not a mean —
 * rmsnorm divides by the length and this does not, a factor of 11.3 on a 128-wide head. Two passes, the sum complete
 * before the first write, so `out` may be `values`. A vector of no elements has no norm, and is refused. */
static sys__heap_node nn_abi__vector__l2_normalize(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 5u);
}
/* `(nn__vector__l2_normalize_fp16_fp16 values out)` — an fp16 vector normalized into an fp16 vector of its length. */
static sys__heap_node nn_abi__vector__l2_normalize_fp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                               sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_unary(argv, argc, ctx, 5u);
}

/* `(nn__matrix__l2_clip matrix limit out)` — each row of an fp16 matrix held to the length `limit`: a row longer than it
 * scaled down to it, a shorter one as it is (`x · min(limit / (‖x‖ + 1e-6), 1)`), into out, an fp16 matrix of its shape
 * (it may be the matrix). A limit that is not above zero is refused. */
static sys__heap_node nn_abi__matrix__l2_clip(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[1].dtype != SYS__KIND__VALUE_FLOAT) return nn_abi__vector__error(SYS__OPCODES__FAULT_TYPE);
    nn__matrix__read_out matrix, out;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &matrix);
    if (fault_reason == 0ull) fault_reason = nn__matrix__read(&argv[2], &out);
    if (fault_reason == 0ull && (matrix.vector || out.vector)) fault_reason = NN__MATRIX__FAULT_NOT;
    if (fault_reason == 0ull && (matrix.datatype != NN__DATATYPE_FP16 || out.datatype != NN__DATATYPE_FP16))
        fault_reason = NN__MATRIX__FAULT_DATATYPE;
    if (fault_reason == 0ull && (out.rows != matrix.rows || out.cols != matrix.cols)) fault_reason = NN__MATRIX__FAULT_SHAPE;
    const float limit = (float)sys__heap_node__real(argv[1].args[0]);
    if (fault_reason == 0ull && (!(limit > 0.0f) || matrix.rows > (1ull << 32) || matrix.cols > (1ull << 32)))
        fault_reason = NN__PRIMITIVES__FAULT_BOUNDS;
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__matrix__l2_clip((uint16_t*)(uintptr_t)out.data_at, (const uint16_t*)(uintptr_t)matrix.data_at, matrix.rows,
                         matrix.cols, limit, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* Two vectors of `datatype` and an out of theirs, one length, the door `which` names: 0 add, 1 the pointwise product, 2
 * add over floats. */
static inline sys__heap_node nn__vector__zzprivate_binary(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                          uint64_t datatype, unsigned element) {
    if (argc != 3u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    const unsigned index[3] = { 0u, 1u, 2u };
    uint64_t at[3] = { 0ull, 0ull, 0ull }, length = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, index, 3u, datatype, at, &length);
    if (fault_reason == 0ull && length > (1ull << 32)) fault_reason = NN__PRIMITIVES__FAULT_BOUNDS;
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    if (element == 2u)
        nn->nn__vector__add_fp32_fp32_fp32((float*)(uintptr_t)at[2], (const float*)(uintptr_t)at[0], (const float*)(uintptr_t)at[1], length);
    else if (element == 1u)
        nn->nn__vector__pointwise_multiply_fp16_fp16_fp16((uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[0],
                                    (const uint16_t*)(uintptr_t)at[1], length, ctx->fault_word);
    else
        nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                          length, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}
/* `(nn__vector__add first second out)` — `out[i] = first[i] + second[i]`, answering out so a program can chain it: the
 * typed operator the three vectors' datatype names, fp16's or fp32's; out may be either. Another datatype refused (NPDT).
 * ⛔ NO FAMILY FOR THE VERB'S SILICON IS A REFUSAL AND NOT A CRASH: a program run where no worker has bound a card must
 * learn that from an error value it can read. */
static sys__heap_node nn_abi__vector__add(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at = 0ull, datatype = 0ull, length = 0ull;
    const uint64_t fault_reason = nn__vector__zzpackage_operand(&argv[0], &at, &datatype, &length);
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    if (datatype == NN__DATATYPE_FP32) return nn__vector__zzprivate_binary(argv, argc, ctx, NN__DATATYPE_FP32, 2u);
    return nn__vector__zzprivate_binary(argv, argc, ctx, NN__DATATYPE_FP16, 0u);
}
/* `(nn__vector__add_float first second out)` — two vectors of one length, each fp16 or fp32, added into out, fp16 or fp32:
 * each element read as the float it is, the two added in float, the sum written once in out's datatype (⚖ 2026-12-23 *"so
 * it is nn__vector__add_float"*, as the products' doors convert their operands). Three fp16 vectors take the typed operator
 * `nn__vector__add_fp16_fp16_fp16`'s door and three fp32 ones `add_fp32_fp32_fp32`'s — a family's own answer where it has
 * one, the same arithmetic — and any other mix nn's `nn__vector__add_float` door. Another datatype NPDT, lengths that
 * differ NPLN. Answers out. */
static sys__heap_node nn_abi__vector__add_float(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[3] = { 0ull, 0ull, 0ull }, datatype[3] = { 0ull, 0ull, 0ull }, length[3] = { 0ull, 0ull, 0ull };
    uint64_t fault_reason = 0ull;
    for (unsigned k = 0u; k < 3u && fault_reason == 0ull; ++k) {
        fault_reason = nn__vector__zzpackage_operand(&argv[k], &at[k], &datatype[k], &length[k]);
        if (fault_reason == 0ull && datatype[k] != NN__DATATYPE_FP16 && datatype[k] != NN__DATATYPE_FP32)
            fault_reason = NN__PRIMITIVES__FAULT_DATATYPE;
    }
    if (fault_reason == 0ull && (length[1] != length[0] || length[2] != length[0])) fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason == 0ull && length[0] > (1ull << 32)) fault_reason = NN__PRIMITIVES__FAULT_BOUNDS;
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    if (datatype[0] == datatype[1] && datatype[1] == datatype[2])
        return nn__vector__zzprivate_binary(argv, argc, ctx, datatype[0], datatype[0] == NN__DATATYPE_FP32 ? 2u : 0u);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const bool half[3] = { datatype[0] == NN__DATATYPE_FP16, datatype[1] == NN__DATATYPE_FP16, datatype[2] == NN__DATATYPE_FP16 };
    nn->nn__vector__add_float(half[2] ? (uint16_t*)(uintptr_t)at[2] : 0, half[2] ? 0 : (float*)(uintptr_t)at[2],
                              half[0] ? (const uint16_t*)(uintptr_t)at[0] : 0, half[0] ? 0 : (const float*)(uintptr_t)at[0],
                              half[1] ? (const uint16_t*)(uintptr_t)at[1] : 0, half[1] ? 0 : (const float*)(uintptr_t)at[1],
                              length[0], ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}
/* `(nn__vector__add_fp32_fp32_fp32 first second out)` — two fp32 vectors summed into an fp32 vector of their length, which
 * may be either: what a program adds to an attention's scores between `nn__vector__attention_score` and their softmax. */
static sys__heap_node nn_abi__vector__add_fp32_fp32_fp32(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_binary(argv, argc, ctx, NN__DATATYPE_FP32, 2u);
}
/* `(nn__vector__pointwise_multiply first second out)` — `out[i] = first[i] · second[i]`, the elementwise product: a
 * multiplication of two vectors is elementwise, a dot product or an outer product, and the name says which.
 * ⚖ 2026-12-06 *"i see nn__vector__pointwise_mul instead of nn__vector__pointwise_multiply"*. */
static sys__heap_node nn_abi__vector__pointwise_multiply(const sys__heap_node* argv, unsigned argc,
                                                                sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_binary(argv, argc, ctx, NN__DATATYPE_FP16, 1u);
}
/* `(nn__vector__pointwise_multiply_fp16_fp16_fp16 first second out)` — two fp16 vectors' elementwise product into an fp16
 * vector of their length. */
static sys__heap_node nn_abi__vector__pointwise_multiply_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                          sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_binary(argv, argc, ctx, NN__DATATYPE_FP16, 1u);
}

/* `(nn__convolution__step x history taps made out width count group scale)` — a short causal convolution's step, a
 * channel its own taps: `out[c] = scale · (x[c] + Σ tap[lag][c] · x_lag[c])` over this position's input and the
 * `count − 1` before it. `taps` is a row a lag, this position's first; `history` the inputs before this one, a row a lag,
 * the newest first — the step slides it, this input in and the oldest out. With `group` not zero, each run of `group`
 * channels has `count` taps of its own in `made` that join the layer's; with `group` zero `made` is any buffer, not
 * read. `out` and `x` are not `history`. Refused: a `count` under 2 or over 16, a `group` that does not divide `width`. */
static sys__heap_node nn_abi__convolution__step(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 9u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t x_at = 0, x_room = 0, h_at = 0, h_room = 0, t_at = 0, t_room = 0, m_at = 0, m_room = 0, o_at = 0, o_room = 0;
    if (argv[5].dtype != SYS__KIND__VALUE_INT || argv[6].dtype != SYS__KIND__VALUE_INT || argv[7].dtype != SYS__KIND__VALUE_INT
     || argv[8].dtype != SYS__KIND__VALUE_FLOAT
     || !nn__primitives__room(&argv[0], &x_at, &x_room) || !nn__primitives__room(&argv[1], &h_at, &h_room)
     || !nn__primitives__room(&argv[2], &t_at, &t_room) || !nn__primitives__room(&argv[3], &m_at, &m_room)
     || !nn__primitives__room(&argv[4], &o_at, &o_room)) return nn_abi__vector__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t width = argv[5].args[0], count = argv[6].args[0], group = argv[7].args[0];
    if (width == 0ull || width > (1ull << 24) || count < 2ull || count > 16ull || (group != 0ull && width % group != 0ull)
     || !nn__primitives__fits(width, x_room) || !nn__primitives__fits(width, o_room)
     || !nn__primitives__fits((count - 1ull) * width, h_room) || !nn__primitives__fits(count * width, t_room)
     || (group != 0ull && !nn__primitives__fits((width / group) * count, m_room))
     || o_at == h_at || x_at == h_at) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_BOUNDS);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__convolution__step((uint16_t*)(uintptr_t)o_at, (uint16_t*)(uintptr_t)h_at, (const uint16_t*)(uintptr_t)t_at,
                            (const uint16_t*)(uintptr_t)m_at, (const uint16_t*)(uintptr_t)x_at, width, count, group,
                            (float)sys__heap_node__real(argv[8].args[0]), ctx->fault_word);
    return nn_abi__answer__operand(&argv[4]);
}

/* `(nn__vector__gate_tanh first second forget gain out)` — RETIRED ONCE COMPOSABLE (→ tanh, pointwise_multiply and add,
 * the macro composing them): a gate between two vectors, each side its own tanh: `out[i] = (1 − tanh(forget[i]))·first[i]
 * + tanh(gain[i])·second[i]`, five fp16 vectors of one length. `out` may be `first` or `second`. */
static sys__heap_node nn_abi__vector__gate_tanh(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    const unsigned index[5] = { 0u, 1u, 2u, 3u, 4u };
    uint64_t at[5] = { 0ull, 0ull, 0ull, 0ull, 0ull }, length = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, index, 5u, NN__DATATYPE_FP16, at, &length);
    if (fault_reason == 0ull && (length == 0ull || length > (1ull << 32))) fault_reason = NN__PRIMITIVES__FAULT_BOUNDS;
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__gate_tanh((uint16_t*)(uintptr_t)at[4], (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                            (const uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[3], length, ctx->fault_word);
    return nn_abi__answer__operand(&argv[4]);
}

/* ══ ⭐⭐ SCALE — a vector by a number the program holds, or by one it must read ══════════════════════════════════════
 * ⚖ *"get the scalar version too."* Both stay — one for a factor a program HAS, the other for one it must READ.
 * ⛳ THE ELEMENT'S FACTOR IS READ ONCE, BEFORE THE LOOP, which is what makes `factors` safe to alias `out`: by the time
 *   anything is written the scalar is already in a register. */
static inline sys__heap_node nn__vector__zzprivate_scale(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[1].dtype != SYS__KIND__VALUE_FLOAT) return nn_abi__vector__error(SYS__OPCODES__FAULT_TYPE);
    const unsigned index[2] = { 0u, 2u };
    uint64_t at[2] = { 0ull, 0ull }, length = 0ull;
    const uint64_t fault_reason = nn__vector__zzpackage_operands(argv, index, 2u, NN__DATATYPE_FP16, at, &length);
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__scale_fp16_fp16((uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[0], length,
                        (float)sys__heap_node__real(argv[1].args[0]), ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}
/* `(nn__vector__scale values factor out)` — `out[i] = values[i] · factor`, the factor a float the program holds, so it
 * crosses the door as a value and not as a buffer. */
static sys__heap_node nn_abi__vector__scale(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_scale(argv, argc, ctx);
}
/* `(nn__vector__scale_fp16_fp16 values factor out)` — an fp16 vector times a float into an fp16 vector of its length. */
static sys__heap_node nn_abi__vector__scale_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_scale(argv, argc, ctx);
}
static inline sys__heap_node nn__vector__zzprivate_scale_by_element(const sys__heap_node* argv, unsigned argc,
                                                                    sys__engine__ctx* ctx) {
    if (argc != 4u) return nn_abi__vector__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[2].dtype != SYS__KIND__VALUE_INT) return nn_abi__vector__error(SYS__OPCODES__FAULT_TYPE);
    const unsigned index[2] = { 0u, 3u }, factors_index[1] = { 1u };
    uint64_t at[2] = { 0ull, 0ull }, factors_at[1] = { 0ull }, length = 0ull, factors_length = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, index, 2u, NN__DATATYPE_FP16, at, &length);
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, factors_index, 1u, NN__DATATYPE_FP16, factors_at, &factors_length);
    const uint64_t element = argv[2].args[0];
    if (fault_reason == 0ull && element >= factors_length) fault_reason = NN__PRIMITIVES__FAULT_BOUNDS;
    if (fault_reason != 0ull) return nn_abi__vector__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return nn_abi__vector__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__scale_by_element_fp16_fp16_fp16((uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)factors_at[0],
                           element, length, ctx->fault_word);
    return nn_abi__answer__operand(&argv[3]);
}
/* `(nn__vector__scale_by_element values factors element out)` — `out[i] = values[i] · factors[element]`: the factor an
 * element of an fp16 vector, so a loop over experts scales by each one's score with nothing copied; the element past the
 * factors' length is refused (NPBN). */
static sys__heap_node nn_abi__vector__scale_by_element(const sys__heap_node* argv, unsigned argc,
                                                              sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_scale_by_element(argv, argc, ctx);
}
/* `(nn__vector__scale_by_element_fp16_fp16_fp16 values factors element out)` — an fp16 vector times an element of an fp16 vector,
 * into an fp16 vector of its length. */
static sys__heap_node nn_abi__vector__scale_by_element_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_scale_by_element(argv, argc, ctx);
}

/* The same bridge every `sys` verb goes through, so the operand limit, the refusal of a malformed form
 * and the hand-back of the verb's hold are written once, in `sys/verb_abi.cuh`, and this adapter cannot
 * drift from them. */
/* `(nn__vector__datatype vector)` — the vector's datatype as a name, the one a program writes after
 * `nn__vector__datatype__`: 'fp16, 'fp32, 'byte, 'turboquant_4bit … A buffer nobody typed is no vector, and is refused
 * (NPDT). */
static sys__heap_node nn_abi__vector__datatype(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at = 0ull, room = 0ull, datatype = 0ull, length = 0ull;
    if (!nn__primitives__room(&argv[0], &at, &room) || !nn__primitives__shape(&argv[0], &datatype, &length))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (datatype == NN__DATATYPE_NONE) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_DATATYPE);
    return nn__primitives__zzpackage_datatype_name(datatype, ctx);
}
/* `(nn__vector__length vector)` — how many elements the vector holds, as an int: a typed vector's, or a TurboQuant
 * vector's weights. A buffer nobody typed is no vector, and is refused as `nn__vector__datatype` refuses it (NPDT). */
static sys__heap_node nn_abi__vector__length(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at = 0ull, room = 0ull, datatype = 0ull, length = 0ull;
    if (!nn__primitives__room(&argv[0], &at, &room) || !nn__primitives__shape(&argv[0], &datatype, &length))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (datatype == NN__DATATYPE_NONE) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_DATATYPE);
    sys__heap_node answer = sys__heap_node__nothing();
    answer.dtype = SYS__KIND__VALUE_INT; answer.num_args = 0u; answer.op_code = 0ull;
    answer.args[0] = length;
    return answer;
}

SYS__ENGINE__ABI__ENTRY(nn_abi__vector__add)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__datatype)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__length)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__zero)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__copy)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__exp)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__softplus)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__tanh)
SYS__ENGINE__ABI__ENTRY(nn_abi__convolution__step)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__gate_tanh)
/* The top-k's body, the plain softmax's or — `bias_at` not zero — the biased sigmoid router's: `values` an fp16 vector
 * (argument 0), `k` (1), `picks` a node array (2) and `weights` an fp16 vector of at least `k` (3); the picks into the
 * node array's value words (written on the card where the heap is registered with it, landed and copied otherwise),
 * the weights into `weights`. */
static sys__heap_node nn__vector__zzprivate_top_k(const sys__heap_node* argv, sys__engine__ctx* ctx, uint64_t bias_at,
                                                  float scale, uint64_t score) {
    const unsigned values_index[1] = { 0u }, weights_index[1] = { 3u };
    uint64_t values_at[1] = { 0ull }, weights_at[1] = { 0ull }, length = 0ull, weights_length = 0ull;
    if (argv[1].dtype != SYS__KIND__VALUE_INT || !sys__heap_node__carries_reference(argv[2].dtype)
     || !sys__node_array__is(argv[2].args[0])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, values_index, 1u, NN__DATATYPE_FP16, values_at, &length);
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, weights_index, 1u, NN__DATATYPE_FP16, weights_at, &weights_length);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const uint64_t k = argv[1].args[0], picks = argv[2].args[0];
    /* ⛳ THE LENGTH STOPS AT 2^24 because the lowest index of a tie is found as the largest of negated indices in a
     *   float, which holds an integer exactly up to there. */
    if (length == 0ull || length > (1ull << 24) || k == 0ull || k > NN__VECTOR__TOP_K_MAX || k > length
     || (bias_at != 0ull && k > NN__VECTOR__ROUTER_K_MAX) || sys__node_array__length(picks) < k || weights_length < k)
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t fault = nn__routed__top_k_scored(ctx, nn, picks, weights_at[0], values_at[0], bias_at, scale, length, k,
                                                    score, 0);
    if (fault != 0u) return sys__engine__abi__error(fault);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__vector__top_k values k picks weights)` — the `k` largest of an fp16 vector's values: their indices into the first
 * `k` elements of `picks`, a node array the program made, and their softmax into the first `k` of `weights`, an fp16
 * vector; answers `picks`. ⚖ *"i can allocate the return nodes beforehand and send the node array base address as an
 * object so the gpu has a base to compute its output slots"*. ⛳ THE CARD WRITES THE NODES ITSELF when the boot
 * registered the heap with it — `ctx->heap_card` — and the verb copies them in from a card buffer otherwise (OpenCL on
 * the MI50 cannot register the heap). ⛔ ONLY VALUE WORDS ARE WRITTEN, AND ONLY INTO ELEMENTS THAT HOLD NO REFERENCE:
 * each of the `k` is asked its kind first, an int is written over, a null becomes an int here, and anything else is
 * refused — so no hold is made or lost behind the array's back. ⛳ IT WAITS FOR ITS KERNEL BEFORE ANSWERING, so a program
 * reading `picks` next reads the answer. */
static sys__heap_node nn_abi__vector__top_k(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    return nn__vector__zzprivate_top_k(argv, ctx, 0ull, 1.0f, NN__ROUTED__BIASED);
}

/* The router's bias (argument 4), an fp16 vector as long as the logits, read: its address, or 0 for a refusal. */
static inline uint64_t nn__vector__zzprivate_bias(const sys__heap_node* argv) {
    const unsigned index[2] = { 0u, 4u };
    uint64_t at[2] = { 0ull, 0ull }, length = 0ull;
    return nn__vector__zzpackage_operands(argv, index, 2u, NN__DATATYPE_FP16, at, &length) == 0ull ? at[1] : 0ull;
}

/* `(nn__vector__top_k_biased logits k picks weights bias scale)` — GLM 5.3's and DeepSeek V3's router: the `k` experts
 * whose σ(logit) + bias is largest into `picks`, their σ(logit) — without the bias — normalised to one and times `scale`
 * into `weights`. The operands are `nn__vector__top_k`'s, with the bias (an fp16 vector as long as the logits) and the
 * scale (a real) after them. */
static sys__heap_node nn_abi__vector__top_k_biased(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const uint64_t bias_at = nn__vector__zzprivate_bias(argv);
    if (bias_at == 0ull || argv[5].dtype != SYS__KIND__VALUE_FLOAT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return nn__vector__zzprivate_top_k(argv, ctx, bias_at, (float)sys__heap_node__real(argv[5].args[0]), NN__ROUTED__BIASED);
}

/* `(nn__vector__top_k_scored logits k picks weights bias scale score)` — `top_k_biased` with the router's score a choice:
 * `score` 0 the logit as it is, 1 its sigmoid, 2 √softplus (DeepSeek-V4's) — ▶ `NN__VECTOR__SCORE_*`. */
static sys__heap_node nn_abi__vector__top_k_scored(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 7u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const uint64_t bias_at = nn__vector__zzprivate_bias(argv);
    if (bias_at == 0ull || argv[5].dtype != SYS__KIND__VALUE_FLOAT || argv[6].dtype != SYS__KIND__VALUE_INT
     || argv[6].args[0] > NN__VECTOR__SCORE_SQRT_SOFTPLUS) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return nn__vector__zzprivate_top_k(argv, ctx, bias_at, (float)sys__heap_node__real(argv[5].args[0]), argv[6].args[0]);
}

/* `(nn__matrix__top_k values k out picks_at weights_at row_bytes)` — `nn__vector__top_k` over each row of an fp16
 * matrix, into a buffer of rows `row_bytes` apart rather than a node array: each row's `k` largest, the largest first, as
 * 8-byte words at byte `picks_at` of its row of `out`, their softmax as halves at byte `weights_at` — a chunk's router
 * picks written into its hand rows, which a CPU worker reads in one copy (▶ ai_qwen_3's `experts_rows`). Answers `out`.
 * Refused: a row's words or halves off their alignment, a row's picks or weights past its bytes. */
static sys__heap_node nn_abi__matrix__top_k(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    for (unsigned a = 1u; a < 6u; ++a)
        if (a != 2u && argv[a].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    nn__matrix__read_out values;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &values);
    if (fault_reason == 0ull && values.vector) fault_reason = NN__MATRIX__FAULT_NOT;
    if (fault_reason == 0ull && values.datatype != NN__DATATYPE_FP16) fault_reason = NN__MATRIX__FAULT_DATATYPE;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    uint64_t out_at = 0ull, out_room = 0ull;
    if (!nn__primitives__room(&argv[2], &out_at, &out_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t length = values.cols, k = argv[1].args[0], rows = values.rows;
    const uint64_t picks_at = argv[3].args[0], weights_at = argv[4].args[0], row = argv[5].args[0];
    if (length == 0ull || length > (1ull << 24) || k == 0ull || k > NN__VECTOR__TOP_K_MAX || k > length || rows == 0ull
     || rows > (1ull << 24) || row == 0ull || row % 8ull != 0ull || picks_at % 8ull != 0ull || weights_at % 2ull != 0ull
     || picks_at + 8ull * k > row || weights_at + 2ull * k > row || (picks_at < weights_at + 2ull * k && weights_at < picks_at + 8ull * k)
     || row > 0xFFFFFFFFFFFFull / rows || rows * row > out_room)
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__matrix__top_k((uint64_t*)(uintptr_t)(out_at + picks_at), 1ull, row / 8ull, (uint16_t*)(uintptr_t)(out_at + weights_at),
                             row / 2ull, (const uint16_t*)(uintptr_t)values.data_at, length, k, rows);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__vector__penalize logits seen penalty)` — the repetition penalty over an fp16 vector of logits, in place: each
 * token among `seen`, a node array of integers, has its logit divided by `penalty` when positive and multiplied by it
 * otherwise, once however often it appears; an entry below zero — a place the ring has not filled — is skipped. Answers
 * `logits`. ⚖ 2026-12-06 *"drop it, fill the ring with -1. it also makes sense that since the system prompt is at least
 * 256 tokens this should not be an in practice problem..."*: the count is the ring's own length. ⛳ THE CARD READS THE IDS
 * FROM THE NODES THEMSELVES where the heap is registered with it, as `top_k` writes them, and from a copy in a card buffer
 * otherwise — whose release waits for the kernel. An id below zero reads as one past every logit there, which the door
 * skips. */
static sys__heap_node nn_abi__vector__penalize(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[2].dtype != SYS__KIND__VALUE_FLOAT || !sys__heap_node__carries_reference(argv[1].dtype)
     || !sys__node_array__is(argv[1].args[0])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const unsigned logits_index[1] = { 0u };
    uint64_t logits_at[1] = { 0ull }, length = 0ull;
    const uint64_t fault_reason = nn__vector__zzpackage_operands(argv, logits_index, 1u, NN__DATATYPE_FP16, logits_at, &length);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const uint64_t ids = argv[1].args[0], count = sys__node_array__length(ids);
    const float penalty = (float)sys__heap_node__real(argv[2].args[0]);
    if (length == 0ull || !(penalty > 0.0f)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    if (count == 0ull) return nn_abi__answer__operand(&argv[0]);
    sys__node_array_walk walk;
    if (!sys__node_array__walk(ids, 0ull, &walk)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    for (uint64_t j = 0ull; j < count; ++j, sys__node_array__next(&walk)) {
        const sys__heap_node* cell = sys__node_array__walk_cell(&walk);
        if (cell == 0 || cell->dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    }
    const sys__heap_node* cells = sys__node_array__cells(ids, count);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (cells == 0) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t words = count > 1ull ? (uint64_t)(&cells[1].args[0] - &cells[0].args[0]) : 1ull;
    if (ctx->heap_card != 0 && cells >= ctx->heap_host && (uint64_t)(cells - ctx->heap_host) + count <= ctx->heap_nodes) {
        const sys__heap_node* card = ctx->heap_card + (cells - ctx->heap_host);
        nn->nn__vector__penalize((uint16_t*)(uintptr_t)logits_at[0], length, &card[0].args[0], words, count, penalty, ctx->fault_word);
        return nn_abi__answer__operand(&argv[0]);
    }
    uint64_t* held = (uint64_t*)malloc((size_t)(count * sizeof(uint64_t)));
    void* landing = 0;
    if (held == 0 || !sys__memory__allocate(ctx->family, &landing, count * sizeof(uint64_t))) {
        free(held);
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    }
    for (uint64_t j = 0ull; j < count; ++j) held[j] = cells[j].args[0];
    bool written = sys__memory__write(ctx->family, landing, held, count * sizeof(uint64_t));
    if (written)
        nn->nn__vector__penalize((uint16_t*)(uintptr_t)logits_at[0], length, (const uint64_t*)landing, 1ull, count, penalty,
                               ctx->fault_word);
    written = written && sys__device__completed(ctx->family);
    sys__memory__free(ctx->family, landing);
    free(held);
    if (!written) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    return nn_abi__answer__operand(&argv[0]);
}

SYS__ENGINE__ABI__ENTRY(nn_abi__vector__top_k)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__top_k_biased)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__top_k_scored)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__penalize)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__scale)

SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert_fp16_fp32)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__exp_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__softplus_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__tanh_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__softmax)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__softmax_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__sigmoid)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__sigmoid_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__l2_normalize)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__l2_normalize_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__l2_clip)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__from_vectors)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__add_float)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__add_fp32_fp32_fp32)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__pointwise_multiply)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__pointwise_multiply_fp16_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__scale_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__scale_by_element)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__scale_by_element_fp16_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__top_k)

/* `(nn__vector__top_k_scored_pair logits k picks weights bias factor score)` — a router of two: `logits` an fp16 vector
 * of two routers' logits over the same experts, one router's after the other's; an expert's score the sum of its two
 * (`score` as `top_k_scored` names it: 0 the logit, 1 its sigmoid, 2 √softplus) plus its `bias`; the `k` highest into
 * `picks`, a node array, their sums — without the bias — normalised to one and each times its expert's `factor` into
 * `weights`. The bias and the factor are fp16 vectors of half the logits' length. Answers `picks`; it waits for its
 * kernel, as `top_k` does. */
static sys__heap_node nn_abi__vector__top_k_scored_pair(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 7u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[1].dtype != SYS__KIND__VALUE_INT || !sys__heap_node__carries_reference(argv[2].dtype) || !sys__node_array__is(argv[2].args[0])
     || argv[6].dtype != SYS__KIND__VALUE_INT || argv[6].args[0] > NN__VECTOR__SCORE_SQRT_SOFTPLUS)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const unsigned logits_index[1] = { 0u }, weights_index[1] = { 3u }, planes_index[2] = { 4u, 5u };
    uint64_t logits_at[1] = { 0ull }, weights_at[1] = { 0ull }, planes_at[2] = { 0ull, 0ull }, length = 0ull, weights_length = 0ull, experts = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, logits_index, 1u, NN__DATATYPE_FP16, logits_at, &length);
    if (fault_reason == 0ull) fault_reason = nn__vector__zzpackage_operands(argv, weights_index, 1u, NN__DATATYPE_FP16, weights_at, &weights_length);
    if (fault_reason == 0ull) fault_reason = nn__vector__zzpackage_operands(argv, planes_index, 2u, NN__DATATYPE_FP16, planes_at, &experts);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const uint64_t k = argv[1].args[0], picks = argv[2].args[0];
    if (experts == 0ull || length != 2ull * experts || experts > (1ull << 24) || k == 0ull || k > NN__VECTOR__ROUTER_K_MAX || k > experts
     || sys__node_array__length(picks) < k || weights_length < k)
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t fault = nn__routed__top_k_scored_pair(ctx, nn, picks, weights_at[0], logits_at[0], planes_at[0], planes_at[1], experts, k,
                                                         argv[6].args[0], 0);
    return fault != 0u ? sys__engine__abi__error(fault) : nn_abi__answer__operand(&argv[2]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__top_k_scored_pair)

/* `(nn__matrix__top_k_scored_pair logits k out picks_at weights_at row_bytes bias factor score)` — `top_k_scored_pair`
 * over each row of an fp16 matrix of logits, into a buffer of rows `row_bytes` apart as `nn__matrix__top_k` writes
 * them: a row's picks as 8-byte words at byte `picks_at` of its row of `out`, its weights as halves at byte
 * `weights_at` — a chunk's hands. Answers `out`. */
static sys__heap_node nn_abi__matrix__top_k_scored_pair(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 9u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    for (unsigned a = 1u; a < 6u; ++a)
        if (a != 2u && argv[a].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[8].dtype != SYS__KIND__VALUE_INT || argv[8].args[0] > NN__VECTOR__SCORE_SQRT_SOFTPLUS) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    nn__matrix__read_out values;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &values);
    if (fault_reason == 0ull && values.vector) fault_reason = NN__MATRIX__FAULT_NOT;
    if (fault_reason == 0ull && values.datatype != NN__DATATYPE_FP16) fault_reason = NN__MATRIX__FAULT_DATATYPE;
    const unsigned planes_index[2] = { 6u, 7u };
    uint64_t planes_at[2] = { 0ull, 0ull }, experts = 0ull;
    if (fault_reason == 0ull) fault_reason = nn__vector__zzpackage_operands(argv, planes_index, 2u, NN__DATATYPE_FP16, planes_at, &experts);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    uint64_t out_at = 0ull, out_room = 0ull;
    if (!nn__primitives__room(&argv[2], &out_at, &out_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t k = argv[1].args[0], rows = values.rows;
    const uint64_t picks_at = argv[3].args[0], weights_at = argv[4].args[0], row = argv[5].args[0];
    if (experts == 0ull || values.cols != 2ull * experts || experts > (1ull << 24) || k == 0ull || k > NN__VECTOR__ROUTER_K_MAX || k > experts
     || rows == 0ull || rows > (1ull << 24) || row == 0ull || row % 8ull != 0ull || picks_at % 8ull != 0ull || weights_at % 2ull != 0ull
     || picks_at + 8ull * k > row || weights_at + 2ull * k > row || (picks_at < weights_at + 2ull * k && weights_at < picks_at + 8ull * k)
     || row > 0xFFFFFFFFFFFFull / rows || rows * row > out_room)
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    for (uint64_t r = 0ull; r < rows; ++r)
        nn->nn__vector__top_k_scored_pair((uint64_t*)(uintptr_t)(out_at + r * row + picks_at), 1ull, (uint16_t*)(uintptr_t)(out_at + r * row + weights_at),
                                        (const uint16_t*)(uintptr_t)(values.data_at + 4ull * r * experts), (const uint16_t*)(uintptr_t)planes_at[0],
                                        (const uint16_t*)(uintptr_t)planes_at[1], experts, k, argv[8].args[0]);
    return nn_abi__answer__operand(&argv[2]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__top_k_scored_pair)

/* `(nn__vector__attention_index_pool keys gates places out pools dimension count)` — `pools` groups of `count`
 * positions pooled into one row each: channel `c` of a pool the softmax over its positions of `gates` plus `places`,
 * weighing their `keys` — `keys` and `gates` a row of `dimension` halves a position, `places` a row a place in the
 * group, `out` a row a pool. Answers `out`. */
static sys__heap_node nn_abi__vector__attention_index_pool(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 7u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[4] = { 0ull, 0ull, 0ull, 0ull }, room[4] = { 0ull, 0ull, 0ull, 0ull };
    for (unsigned a = 0u; a < 4u; ++a)
        if (!nn__primitives__room(&argv[a], &at[a], &room[a])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    for (unsigned a = 4u; a < 7u; ++a)
        if (argv[a].dtype != SYS__KIND__VALUE_INT || argv[a].args[0] == 0ull || argv[a].args[0] > (1ull << 20)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t pools = argv[4].args[0], dimension = argv[5].args[0], count = argv[6].args[0];
    if (!nn__primitives__fits(pools * count * dimension, room[0]) || !nn__primitives__fits(pools * count * dimension, room[1])
     || !nn__primitives__fits(count * dimension, room[2]) || !nn__primitives__fits(pools * dimension, room[3]))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_index_pool((uint16_t*)(uintptr_t)at[3], (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                                       (const uint16_t*)(uintptr_t)at[2], 0ull, pools, dimension, count, ctx->fault_word);
    return nn_abi__answer__operand(&argv[3]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_index_pool)

/* `(nn__vector__multimax values knees out)` — each value bent at four knees: y + t0·relu(r0 − y) + t1·relu(y − r1)
 * + t2·relu(r2 − y)² + t3·relu(y − r3)², `knees` the four knees r then the four slopes t, halves; `values` and `out`
 * fp16 vectors of one length, which may be one vector. Answers `out`. */
static sys__heap_node nn_abi__vector__multimax(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const unsigned index[2] = { 0u, 2u };
    uint64_t at[2] = { 0ull, 0ull }, length = 0ull, knees_at = 0ull, knees_room = 0ull;
    const uint64_t fault_reason = nn__vector__zzpackage_operands(argv, index, 2u, NN__DATATYPE_FP16, at, &length);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!nn__primitives__room(&argv[1], &knees_at, &knees_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (length == 0ull || !nn__primitives__fits(8ull, knees_room)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__multimax((uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)knees_at, length, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__multimax)

/* `(nn__matrix__rmsnorm values weight epsilon out)` — `nn__vector__rmsnorm` over each row of a matrix, fp16 or fp32,
 * every row by the same `weight` (halves, a row's columns at the least), into `out`, an fp16 matrix of its shape, which
 * may be an fp16 `values`: a chunk's rows normed, or a position's heads each by its own size. An fp16 `values` wider
 * than `out` gives each row's first columns, `out`'s count, normed: a part of each row of a wider record. Answers
 * `out`. */
static sys__heap_node nn_abi__matrix__rmsnorm(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[2].dtype != SYS__KIND__VALUE_FLOAT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    nn__matrix__read_out values, out;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &values);
    if (fault_reason == 0ull) fault_reason = nn__matrix__read(&argv[3], &out);
    if (fault_reason == 0ull && (values.vector || out.vector)) fault_reason = NN__MATRIX__FAULT_NOT;
    if (fault_reason == 0ull && ((values.datatype != NN__DATATYPE_FP16 && values.datatype != NN__DATATYPE_FP32) || out.datatype != NN__DATATYPE_FP16))
        fault_reason = NN__MATRIX__FAULT_DATATYPE;
    if (fault_reason == 0ull && (values.rows != out.rows || values.cols < out.cols
                                 || (values.cols != out.cols && values.datatype != NN__DATATYPE_FP16)))
        fault_reason = NN__MATRIX__FAULT_SHAPE;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    uint64_t weight_at = 0ull, weight_room = 0ull;
    if (!nn__primitives__room(&argv[1], &weight_at, &weight_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (!nn__primitives__fits(out.cols, weight_room)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    if (values.datatype == NN__DATATYPE_FP32) {
        nn->nn__matrix__rmsnorm_fp32_fp16_fp16((uint16_t*)(uintptr_t)out.data_at, (const float*)(uintptr_t)values.data_at, (const uint16_t*)(uintptr_t)weight_at,
                                               values.cols, values.rows, 1ull, (float)sys__heap_node__real(argv[2].args[0]), ctx->fault_word);
        return nn_abi__answer__operand(&argv[3]);
    }
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)out.data_at, (const uint16_t*)(uintptr_t)values.data_at, (const uint16_t*)(uintptr_t)weight_at,
                                         out.cols, values.rows, values.cols, out.cols, (float)sys__heap_node__real(argv[2].args[0]), ctx->fault_word);
    return nn_abi__answer__operand(&argv[3]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__rmsnorm)

/* The operands of `nn__vector__quotient` and `nn__vector__remainder`: `values` and `out` int32 vectors of one length,
 * the divisor an int32 vector of that length — `second_at` its address — or an int that fits 32 bits, not 0 —
 * `second_at` 0 and `divisor` it. 0, or the fault to answer with. */
static inline uint64_t nn__vector__zzprivate_division(const sys__heap_node* argv, unsigned argc, uint64_t* at, uint64_t* second_at,
                                                      int32_t* divisor, uint64_t* length) {
    if (argc != 3u) return SYS__OPCODES__FAULT_ARITY;
    const unsigned ends[2] = { 0u, 2u }, middle[1] = { 1u };
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, ends, 2u, NN__DATATYPE_INT32, at, length);
    if (fault_reason != 0ull) return fault_reason;
    *second_at = 0ull; *divisor = 0;
    if (argv[1].dtype == SYS__KIND__VALUE_INT) {
        const int64_t by = (int64_t)argv[1].args[0];
        if (by == 0 || by < -2147483648ll || by > 2147483647ll) return NN__PRIMITIVES__FAULT_BOUNDS;
        *divisor = (int32_t)by;
        return 0ull;
    }
    uint64_t second_length = 0ull;
    fault_reason = nn__vector__zzpackage_operands(argv, middle, 1u, NN__DATATYPE_INT32, second_at, &second_length);
    if (fault_reason == 0ull && second_length != *length) fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    return fault_reason;
}

/* `(nn__vector__quotient values divisor out)` — each element of an int32 vector divided, rounded toward zero as
 * `sys__int__quotient` rounds: `divisor` an int32 vector of its length, an element each, or an int, every element's;
 * `out` int32 of its length, which may be `values`. Answers `out`. An int divisor of 0 refused (NPBN); a vector's
 * element of 0 gives 0 and is the card's fault, raised when the program ends. */
static sys__heap_node nn_abi__vector__quotient(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    uint64_t at[2] = {0}, second_at = 0ull, length = 0ull;
    int32_t divisor = 0;
    const uint64_t fault_reason = nn__vector__zzprivate_division(argv, argc, at, &second_at, &divisor, &length);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__quotient_int32_int32_int32((int32_t*)(uintptr_t)at[1], (const int32_t*)(uintptr_t)at[0], (const int32_t*)(uintptr_t)second_at, divisor,
                                               length, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__quotient)

/* `(nn__vector__remainder values divisor out)` — what `nn__vector__quotient` leaves an element, its sign the element's,
 * as `sys__int__remainder`: the operands and the refusals `nn__vector__quotient`'s. Answers `out`. */
static sys__heap_node nn_abi__vector__remainder(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    uint64_t at[2] = {0}, second_at = 0ull, length = 0ull;
    int32_t divisor = 0;
    const uint64_t fault_reason = nn__vector__zzprivate_division(argv, argc, at, &second_at, &divisor, &length);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__remainder_int32_int32_int32((int32_t*)(uintptr_t)at[1], (const int32_t*)(uintptr_t)at[0], (const int32_t*)(uintptr_t)second_at, divisor,
                                                length, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__remainder)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_VECTOR__ABI_CUH */
