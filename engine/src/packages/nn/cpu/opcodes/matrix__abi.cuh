#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_MATRIX__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_MATRIX__ABI_CUH
/* ══ A MATRIX CONVERTED, DECODED AND ENCODED, ON THE PROGRAM'S SIDE ═══════════════════════════════════════
 * ⚖ 2026-12-05 *"should this actually be nn__matrix__decode matrix out, and turboquant just being one of the determined
 * ways to decode it? this would mean having the generic nn__matrix__decode, and then the specialized
 * nn__matrix__decode__turboquant_to_fp16 and nn__matrix__encode__fp16_to_turboquant"*, spelled `convert` (⚖ the same day's
 * defun below), and *"if turboquant needs to be expressed as turboquant_4bit and turboquant_8bit … it should have the
 * same data types as the vector"*: a conversion a pair of datatypes, `nn__matrix__convert_<from>_to_<to>` — the
 * primitives, each a word of its own, a TurboQuant width each. The arithmetic is the doors'.
 * ⚖ *"the way i plan to make it macro-able is to (defun (nn__matrix__decode matrix out)
 * (nn__matrix__convert__turboquant_to_fp16)) and then run the macro c generator, so this becomes a highly optimized
 * single method with no branching"*: the generic verbs here (decode, encode) pick the conversion by the two datatypes,
 * and take the place that defun is the source of once the generator writes it. ▶ BACKLOG NN-244.
 * ⛳ A MATRIX VERB IS GIVEN MATRICES AND A VECTOR VERB VECTORS — ⚖ 2026-12-05 *"should vector operators exist at all if
 * they can be considered 1xn matrices? i think so because of type safety"*: `nn__matrix__convert_…` reads a matrix into a
 * matrix of its shape, `nn__vector__convert_…` a vector (a TurboQuant vector, the matrix's layout) into a vector of its
 * length — the embedding's row, `(nn__vector__matrix_row table token)`, into the residual. The bodies are one each way.
 * ⚖ *"when converting between matrices if there is no direct conversion let's pass through float instead of fp16, it is
 * less risky and in most situation there has to be the direct conversion anyway"*: every pair here converts directly; a
 * pair with none goes through fp32, once the conversions into and out of fp32 exist. ▶ `vector__abi.cuh` for the
 * refusals' shape. */
#include "../doors.cuh"
#include "../../../sys/contracts/objects/computing_base.cuh"   /* where a verb finds the names its program bound */
#include "../../../sys/cpu/closure_bindings__header.cuh"         /* and reads one: the pack's rotation signs */

/* The datatype of an operand: a matrix's own (`vector` false), a vector's — typed, or a TurboQuant vector — (`vector`
 * true); NONE for anything else, the other kind included. */
static inline uint64_t nn__matrix__zzprivate_datatype_of(const sys__heap_node* operand, bool vector) {
    nn__matrix__read_out matrix;
    if (nn__matrix__read(operand, &matrix) == 0ull && !matrix.vector)
        return vector ? NN__DATATYPE_NONE : matrix.datatype;
    if (!vector) return NN__DATATYPE_NONE;
    uint64_t datatype = 0ull, length = 0ull;
    return nn__primitives__shape(operand, &datatype, &length) ? datatype : NN__DATATYPE_NONE;
}

/* The values an operand holds as halves of `datatype` — fp16 or tqfp16 — read: a matrix's (`vector` false), or a typed
 * vector's (`vector` true, one row of its length); its rows, its columns and its values' address. 0, or the refusal. */
static inline uint64_t nn__matrix__zzprivate_read_halves(const sys__heap_node* operand, uint64_t datatype, bool vector,
                                                         uint64_t* rows, uint64_t* columns, uint64_t* values_at) {
    if (!vector) {
        nn__matrix__read_out matrix;
        const uint64_t fault_reason = nn__matrix__read(operand, &matrix);
        if (fault_reason != 0ull) return fault_reason;
        if (matrix.vector) return NN__MATRIX__FAULT_NOT;
        if (matrix.datatype != datatype) return NN__MATRIX__FAULT_DATATYPE;
        *rows = matrix.rows; *columns = matrix.cols; *values_at = matrix.data_at;
        return 0ull;
    }
    uint64_t room = 0ull, vector_datatype = 0ull, length = 0ull;
    if (!nn__primitives__room(operand, values_at, &room) || !nn__primitives__shape(operand, &vector_datatype, &length))
        return SYS__OPCODES__FAULT_TYPE;
    if (vector_datatype != datatype) return NN__PRIMITIVES__FAULT_DATATYPE;
    *rows = 1ull; *columns = length;
    return 0ull;
}

/* The same, of a shape the caller already knows: `rows` × `cols`, else NMSH. */
static inline uint64_t nn__matrix__zzprivate_halves(const sys__heap_node* operand, uint64_t datatype, uint64_t rows,
                                                    uint64_t columns, bool vector, uint64_t* values_at) {
    uint64_t own_rows = 0ull, own_cols = 0ull;
    const uint64_t fault_reason = nn__matrix__zzprivate_read_halves(operand, datatype, vector, &own_rows, &own_cols, values_at);
    if (fault_reason != 0ull) return fault_reason;
    return own_rows == rows && own_cols == columns ? 0ull : NN__MATRIX__FAULT_SHAPE;
}

/* A hold a binding's read left, given back. */
static inline void nn__matrix__zzprivate_let_go(const sys__heap_node* held) {
    if (sys__heap_node__carries_reference(held->dtype) && held->args[0] != 0ull) (void)sys__heap_object__release(held->args[0]);
}

/* The pack's rotation signs: `nn__rotation__signs` where the verb runs, an fp16 vector of at least `count` — the loader
 * binds it, and nn's init will — its address into `signs_at`, its hold into `held` for the caller to give back. 0, or
 * NMSG: unbound, not an fp16 vector, or fewer than `count`. */
static inline uint64_t nn__matrix__zzprivate_signs(sys__engine__ctx* ctx, uint64_t count, uint64_t* signs_at,
                                                   sys__heap_node* held) {
    static const char spelled[] = "nn__rotation__signs";
    *held = sys__heap_node__nothing();
    sys__heap_node name;
    if (ctx == 0 || !sys__closure_bindings__quoted_name(ctx->base, (const uint8_t*)spelled, sizeof spelled - 1ull, &name))
        return NN__MATRIX__FAULT_SIGNS;
    *held = sys__closure_bindings__get(ctx->base->args[SYS__COMPUTING_BASE__BINDINGS], &name);
    uint64_t datatype = 0ull, length = 0ull, room = 0ull;
    if (!nn__primitives__shape(held, &datatype, &length) || !nn__primitives__room(held, signs_at, &room)
        || datatype != NN__DATATYPE_FP16 || length < count) return NN__MATRIX__FAULT_SIGNS;
    return 0ull;
}

/* ⭐ THE PACK'S ROTATION, A ROW AT A TIME, AS THE CODEC TURNED ITS MATRICES (`nn_compressor.blocked_rotate`) — `rows`
 * rows of `cols` halves from `in_at` into `out_at`: a row as wide as a power of two up to 512 one block of its width (a
 * head of the KV cache), a wider row blocks of 512, and a row of 512s and a remainder of 256 and 128 the ladder's
 * blocks; each block `R = H·(S ⊙ u)` with the first `block` of the pack's signs, or with `inverse` `Rᵀ = S ⊙ H·u`.
 * `out` and `in` must not overlap: a lane reads the whole block it writes into. 0, or the refusal: a width with no
 * blocks (NMSH — not a multiple of 128, or a laddered matrix turned back, which waits for an inverse ladder door), or
 * no signs (NMSG). */
static uint64_t nn__matrix__zzprivate_rotate(sys__engine__ctx* ctx, const nn__dispatcher* nn, uint64_t out_at,
                                             uint64_t in_at, uint64_t rows, uint64_t columns, bool inverse) {
    const bool power_of_two = columns != 0ull && (columns & (columns - 1ull)) == 0ull;
    uint64_t block = 0ull;
    if (power_of_two && columns <= 512ull) block = columns;
    else if (columns % 512ull == 0ull) block = 512ull;
    else if (columns % 128ull != 0ull || (inverse && rows != 1ull)) return NN__MATRIX__FAULT_SHAPE;
    uint64_t signs_at = 0ull;
    sys__heap_node signs;
    const uint64_t fault_reason = nn__matrix__zzprivate_signs(ctx, block != 0ull ? block : 512ull, &signs_at, &signs);
    if (fault_reason != 0ull) { nn__matrix__zzprivate_let_go(&signs); return fault_reason; }
    if (block != 0ull) {
        nn->nn__vector__hadamard_blocks((uint16_t*)(uintptr_t)out_at, (const uint16_t*)(uintptr_t)in_at,
                               (const uint16_t*)(uintptr_t)signs_at, rows * columns, block, inverse ? 1ull : 0ull,
                               ctx->fault_word);
    } else if (!inverse) {
        nn->nn__matrix__hadamard_ladder((uint16_t*)(uintptr_t)out_at, (const uint16_t*)(uintptr_t)in_at,
                                    (const uint16_t*)(uintptr_t)signs_at, columns, rows, ctx->fault_word);
    } else {
        /* ⛳ ONE ROW TURNED BACK BLOCK BY BLOCK, as the ladder lays it: its 512s, then a 256 and a 128 of what is left —
         *   each block from its own offset, `at` halves along. */
        const uint64_t whole = columns - columns % 512ull;
        uint64_t at = 0ull, rest = columns - whole;
        while (at < columns) {
            const uint64_t block_here = at < whole ? whole : rest >= 256ull ? 256ull : rest;
            const uint64_t width = at < whole ? 512ull : block_here;
            nn->nn__vector__hadamard_blocks((uint16_t*)(uintptr_t)(out_at + at * 2ull), (const uint16_t*)(uintptr_t)(in_at + at * 2ull),
                                   (const uint16_t*)(uintptr_t)signs_at, block_here, width, 1ull, ctx->fault_word);
            if (at >= whole) rest -= block_here;
            at += block_here;
        }
    }
    nn__matrix__zzprivate_let_go(&signs);
    return 0ull;
}

/* Scratch of the pool's for `bytes`, its address into `at`. 0, or the refusal; the caller gives it back once the work
 * that reads it is queued — the work runs in order. */
static inline uint64_t nn__matrix__zzprivate_scratch(uint64_t bytes, sys__heap_node* scratch, uint64_t* at) {
    const uint64_t fault_reason = nn__buffer__zzpackage_take_scratch(bytes, scratch);
    if (fault_reason != 0ull) return fault_reason;
    uint64_t room = 0ull;
    if (nn__primitives__room(scratch, at, &room)) return 0ull;
    (void)sys__heap_object__release(scratch->args[0]);
    return SYS__OPCODES__FAULT_TYPE;
}

/* A matrix (a TurboQuant vector) of `from_datatype` decoded into halves at `out_at` through the decode door: TurboQuant's
 * weights `levels[code] · scale` at the width — the values in the pack's rotated basis, as the codec left them — and an
 * fp16 or tqfp16 matrix at 16 bits, where the code is the half: a copy. */
static inline void nn__matrix__zzprivate_decode_into(sys__engine__ctx* ctx, const nn__dispatcher* nn,
                                                     const nn__matrix__read_out* matrix, uint64_t out_at) {
    const uint64_t bits = NN__DATATYPE_IS_TURBOQUANT(matrix->datatype) ? NN__DATATYPE_TURBOQUANT_BITS(matrix->datatype) : 16ull;
    /* ⛳ A MATRIX OF HALVES HAS NO SCALE PLANE, AND THE ROW WALKER READS NONE AT 16 BITS: its values' address stands in. */
    const uint64_t scales_at = matrix->lut_at != 0ull ? matrix->lut_at : matrix->data_at;
    nn->nn__matrix__convert_tq_tqfp16((uint16_t*)(uintptr_t)out_at, (const uint8_t*)(uintptr_t)matrix->data_at, matrix->data_room,
                             (const uint8_t*)(uintptr_t)scales_at, matrix->lut_room, bits, matrix->rows, matrix->cols,
                             ctx->fault_word);
}

/* ⭐ ROWS CONVERTED — `from`'s rows (a matrix's, or a vector's one) into `to_datatype` at `data_at`, and a TurboQuant
 * destination's row scales at `scales_at`: TurboQuant into tqfp16 decoded (the rows as the codec left them) and into fp16
 * decoded and turned back; tqfp16 into fp16 turned back and fp16 into tqfp16 turned; tqfp16 into TurboQuant at 4 or 8
 * bits encoded, and fp16 turned first. A chain's middle in scratch of the pool's, given back once the work that reads it
 * is queued — the work runs in order. 0, or the refusal: a pair with no conversion (NMDT), a turn's (NMSH, NMSG), the
 * pool's. */
static uint64_t nn__matrix__zzprivate_convert_rows(sys__engine__ctx* ctx, const nn__dispatcher* nn,
                                                   const nn__matrix__read_out* from, uint64_t to_datatype,
                                                   uint64_t data_at, uint64_t scales_at) {
    const uint64_t rows = from->rows, cols = from->cols;
    const bool coded = NN__DATATYPE_IS_TURBOQUANT(from->datatype);
    const bool to_coded = to_datatype == NN__DATATYPE_TQ4 || to_datatype == NN__DATATYPE_TQ8;
    if (coded && to_datatype == NN__DATATYPE_TQFP16) { nn__matrix__zzprivate_decode_into(ctx, nn, from, data_at); return 0ull; }
    if (from->datatype == NN__DATATYPE_TQFP16 && to_datatype == NN__DATATYPE_FP16)
        return nn__matrix__zzprivate_rotate(ctx, nn, data_at, from->data_at, rows, cols, true);
    if (from->datatype == NN__DATATYPE_FP16 && to_datatype == NN__DATATYPE_TQFP16)
        return nn__matrix__zzprivate_rotate(ctx, nn, data_at, from->data_at, rows, cols, false);
    const bool decoded_middle = coded && to_datatype == NN__DATATYPE_FP16;
    const bool turned_middle = from->datatype == NN__DATATYPE_FP16 && to_coded;
    if (!decoded_middle && !turned_middle && !(from->datatype == NN__DATATYPE_TQFP16 && to_coded))
        return NN__MATRIX__FAULT_DATATYPE;
    sys__heap_node scratch = sys__heap_node__nothing();
    uint64_t middle_at = from->data_at, fault_reason = 0ull;
    if (decoded_middle || turned_middle) {
        fault_reason = nn__matrix__zzprivate_scratch(rows * cols * 2ull, &scratch, &middle_at);
        if (fault_reason != 0ull) return fault_reason;
        if (decoded_middle) nn__matrix__zzprivate_decode_into(ctx, nn, from, middle_at);
        else fault_reason = nn__matrix__zzprivate_rotate(ctx, nn, middle_at, from->data_at, rows, cols, false);
    }
    if (fault_reason == 0ull && decoded_middle)
        fault_reason = nn__matrix__zzprivate_rotate(ctx, nn, data_at, middle_at, rows, cols, true);
    else if (fault_reason == 0ull)
        nn->nn__matrix__convert_tqfp16_tq((uint8_t*)(uintptr_t)data_at, (uint16_t*)(uintptr_t)scales_at,
                                      (const uint16_t*)(uintptr_t)middle_at, rows, cols,
                                      NN__DATATYPE_TURBOQUANT_BITS(to_datatype), ctx->fault_word);
    if (sys__heap_node__carries_reference(scratch.dtype) && scratch.args[0] != 0ull) (void)sys__heap_object__release(scratch.args[0]);
    return fault_reason;
}

/* `from_datatype` into `to_datatype`: TurboQuant into tqfp16 or fp16 (▶ `convert_rows`). Answers out. */
static sys__heap_node nn__matrix__zzprivate_unpack(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                   uint64_t from_datatype, uint64_t to_datatype, bool vector) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out matrix;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &matrix);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (matrix.vector != vector) return sys__engine__abi__error(NN__MATRIX__FAULT_NOT);
    if (matrix.datatype != from_datatype) return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
    uint64_t out_at = 0ull;
    fault_reason = nn__matrix__zzprivate_halves(&argv[1], to_datatype, matrix.rows, matrix.cols, vector, &out_at);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    fault_reason = nn__matrix__zzprivate_convert_rows(ctx, nn, &matrix, to_datatype, out_at, 0ull);
    return fault_reason != 0ull ? sys__engine__abi__error(fault_reason) : nn_abi__answer__operand(&argv[1]);
}

/* Halves into out's TurboQuant rows at out's width `to_datatype` (4 or 8 bits): the codes a row after another, a half
 * scale a row — from tqfp16 as they lie, from fp16 (`turn`) turned into the pack's basis first (▶ `convert_rows`).
 * Answers out. The KV cache's cooling. */
static sys__heap_node nn__matrix__zzprivate_pack_from(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                      uint64_t to_datatype, bool vector, bool turn) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out out;
    uint64_t fault_reason = nn__matrix__read(&argv[1], &out);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (out.vector != vector) return sys__engine__abi__error(NN__MATRIX__FAULT_NOT);
    if (out.datatype != to_datatype) return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
    if (out.cols > (1ull << 24)) return sys__engine__abi__error(NN__MATRIX__FAULT_SHAPE);
    nn__matrix__read_out source = {};
    source.rows = out.rows; source.cols = out.cols;
    source.datatype = turn ? NN__DATATYPE_FP16 : NN__DATATYPE_TQFP16;
    fault_reason = nn__matrix__zzprivate_halves(&argv[0], source.datatype, out.rows, out.cols, vector, &source.data_at);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    fault_reason = nn__matrix__zzprivate_convert_rows(ctx, nn, &source, to_datatype, out.data_at, out.lut_at);
    return fault_reason != 0ull ? sys__engine__abi__error(fault_reason) : nn_abi__answer__operand(&argv[1]);
}
static sys__heap_node nn__matrix__zzprivate_pack(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                 uint64_t to_datatype, bool vector) {
    return nn__matrix__zzprivate_pack_from(argv, argc, ctx, to_datatype, vector, false);
}

/* ⭐ INTO THE PACK'S BASIS AND OUT OF IT — `fp16 → tqfp16` turns each row by the pack's rotation, `tqfp16 → fp16` turns it
 * back: a matrix (a vector, one row) into out of its shape, over another plane. ⚖ 2026-12-06 the two conversions, *"the
 * conversions make sense"*. Answers out. */
static sys__heap_node nn__matrix__zzprivate_turn(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                 uint64_t from_datatype, uint64_t to_datatype, bool vector) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t rows = 0ull, cols = 0ull, in_at = 0ull, out_at = 0ull;
    uint64_t fault_reason = nn__matrix__zzprivate_read_halves(&argv[0], from_datatype, vector, &rows, &cols, &in_at);
    if (fault_reason == 0ull) fault_reason = nn__matrix__zzprivate_halves(&argv[1], to_datatype, rows, cols, vector, &out_at);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (in_at == out_at) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    fault_reason = nn__matrix__zzprivate_rotate(ctx, nn, out_at, in_at, rows, cols, to_datatype == NN__DATATYPE_FP16);
    return fault_reason != 0ull ? sys__engine__abi__error(fault_reason) : nn_abi__answer__operand(&argv[1]);
}

/* ⭐ THE CONVERSIONS, A WORD A PAIR — ⚖ 2026-12-06 *"go with tq1…tq8, double underscore before the typed part"*:
 * `nn__matrix__convert_tq4_tqfp16` and the rest (▶ the header, a line each); a matrix of another datatype refused
 * (NMDT). TurboQuant decodes into tqfp16 and encodes from it, as the codec left its rows; fp16 and tqfp16 are a turn
 * apart. */
static sys__heap_node nn_abi__matrix__convert_tq1_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ1, NN__DATATYPE_TQFP16, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq1_tqfp16)
static sys__heap_node nn_abi__matrix__convert_tq2_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ2, NN__DATATYPE_TQFP16, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq2_tqfp16)
static sys__heap_node nn_abi__matrix__convert_tq3_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ3, NN__DATATYPE_TQFP16, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq3_tqfp16)
static sys__heap_node nn_abi__matrix__convert_tq4_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ4, NN__DATATYPE_TQFP16, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq4_tqfp16)
static sys__heap_node nn_abi__matrix__convert_tq5_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ5, NN__DATATYPE_TQFP16, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq5_tqfp16)
static sys__heap_node nn_abi__matrix__convert_tq8_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ8, NN__DATATYPE_TQFP16, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq8_tqfp16)
static sys__heap_node nn_abi__matrix__convert_tqfp16_tq4(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_pack(argv, argc, ctx, NN__DATATYPE_TQ4, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tqfp16_tq4)
static sys__heap_node nn_abi__matrix__convert_tqfp16_tq8(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_pack(argv, argc, ctx, NN__DATATYPE_TQ8, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tqfp16_tq8)
static sys__heap_node nn_abi__matrix__convert_fp16_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                           sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_turn(argv, argc, ctx, NN__DATATYPE_FP16, NN__DATATYPE_TQFP16, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_fp16_tqfp16)
static sys__heap_node nn_abi__matrix__convert_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                           sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_turn(argv, argc, ctx, NN__DATATYPE_TQFP16, NN__DATATYPE_FP16, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tqfp16_fp16)
static sys__heap_node nn_abi__vector__convert_tq1_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ1, NN__DATATYPE_TQFP16, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert_tq1_tqfp16)
static sys__heap_node nn_abi__vector__convert_tq2_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ2, NN__DATATYPE_TQFP16, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert_tq2_tqfp16)
static sys__heap_node nn_abi__vector__convert_tq3_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ3, NN__DATATYPE_TQFP16, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert_tq3_tqfp16)
static sys__heap_node nn_abi__vector__convert_tq4_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ4, NN__DATATYPE_TQFP16, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert_tq4_tqfp16)
static sys__heap_node nn_abi__vector__convert_tq5_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ5, NN__DATATYPE_TQFP16, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert_tq5_tqfp16)
static sys__heap_node nn_abi__vector__convert_tq8_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_unpack(argv, argc, ctx, NN__DATATYPE_TQ8, NN__DATATYPE_TQFP16, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert_tq8_tqfp16)
static sys__heap_node nn_abi__vector__convert_tqfp16_tq4(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_pack(argv, argc, ctx, NN__DATATYPE_TQ4, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert_tqfp16_tq4)
static sys__heap_node nn_abi__vector__convert_tqfp16_tq8(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_pack(argv, argc, ctx, NN__DATATYPE_TQ8, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert_tqfp16_tq8)
static sys__heap_node nn_abi__vector__convert_fp16_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                           sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_turn(argv, argc, ctx, NN__DATATYPE_FP16, NN__DATATYPE_TQFP16, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert_fp16_tqfp16)
static sys__heap_node nn_abi__vector__convert_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                           sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_turn(argv, argc, ctx, NN__DATATYPE_TQFP16, NN__DATATYPE_FP16, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert_tqfp16_fp16)

/* ══ THE GENERIC CONVERSION OF A VECTOR ═══════════════════════════════════════════════════════════════════════════════
 * ⚖ 2026-12-06 *"should nn__matrix__decode be nn__matrix__convert?"* · *"do it now, send me the diff"*: the generic over the
 * typed conversions is named for their method, and one verb serves both directions, out's datatype saying which. A
 * matrix's, `nn__matrix__convert`, is nn's defun (▶ `init.lisp`): it builds its typed word's name and calls it.
 * The pairs that decode: TurboQuant into tqfp16 (decoded) or into fp16 (decoded, then turned back), and tqfp16 into
 * fp16 (turned back). */
static sys__heap_node nn__matrix__zzprivate_decode(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                   bool vector) {
    const uint64_t from_datatype = nn__matrix__zzprivate_datatype_of(&argv[0], vector);
    const uint64_t to_datatype = nn__matrix__zzprivate_datatype_of(&argv[1], vector);
    const bool halves = to_datatype == NN__DATATYPE_FP16 || to_datatype == NN__DATATYPE_TQFP16;
    if (halves && NN__DATATYPE_IS_TURBOQUANT(from_datatype))
        return nn__matrix__zzprivate_unpack(argv, argc, ctx, from_datatype, to_datatype, vector);
    if (from_datatype == NN__DATATYPE_TQFP16 && to_datatype == NN__DATATYPE_FP16)
        return nn__matrix__zzprivate_turn(argv, argc, ctx, from_datatype, to_datatype, vector);
    return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
}
/* The pairs that encode: tqfp16, or fp16 turned into the pack's basis first, into TurboQuant at 4 or 8 bits. */
static sys__heap_node nn__matrix__zzprivate_encode(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                   bool vector) {
    const uint64_t from_datatype = nn__matrix__zzprivate_datatype_of(&argv[0], vector);
    const uint64_t to_datatype = nn__matrix__zzprivate_datatype_of(&argv[1], vector);
    const bool coded = to_datatype == NN__DATATYPE_TQ4 || to_datatype == NN__DATATYPE_TQ8;
    if (coded && (from_datatype == NN__DATATYPE_TQFP16 || from_datatype == NN__DATATYPE_FP16))
        return nn__matrix__zzprivate_pack_from(argv, argc, ctx, to_datatype, vector, from_datatype == NN__DATATYPE_FP16);
    return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
}
/* A datatype into itself, copied into out (⚖ 2026-12-08 *"a conversion between a type and itself is just a copy in
 * out"*): a vector of elements as `nn__vector__copy` copies it; a matrix, or a TurboQuant vector (the matrix's layout),
 * plane by plane — its values, and a TurboQuant one's row scales after them — into out's, which has its shape (NMSH).
 * Answers out. */
static sys__heap_node nn__matrix__zzprivate_copy(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                 bool vector) {
    nn__matrix__read_out source, out;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &source);
    if (fault_reason != 0ull) return vector ? nn_abi__vector__copy(argv, argc, ctx) : sys__engine__abi__error(fault_reason);
    fault_reason = nn__matrix__read(&argv[1], &out);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (source.vector != vector || out.vector != vector) return sys__engine__abi__error(NN__MATRIX__FAULT_NOT);
    if (out.rows != source.rows || out.cols != source.cols) return sys__engine__abi__error(NN__MATRIX__FAULT_SHAPE);
    const uint64_t data = source.rows * nn__matrix__row_bytes(source.datatype, source.cols);
    const uint64_t scales = NN__DATATYPE_IS_TURBOQUANT(source.datatype) ? 2ull * source.rows : 0ull;
    if (data % 2ull != 0ull || data > source.data_room || data > out.data_room || scales > source.lut_room
        || scales > out.lut_room) return sys__engine__abi__error(NN__MATRIX__FAULT_SHAPE);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__copy((uint16_t*)(uintptr_t)out.data_at, (const uint16_t*)(uintptr_t)source.data_at, data / 2ull);
    if (scales != 0ull)
        nn->nn__vector__copy((uint16_t*)(uintptr_t)out.lut_at, (const uint16_t*)(uintptr_t)source.lut_at, scales / 2ull);
    return nn_abi__answer__operand(&argv[1]);
}
/* Every pair: a datatype into itself a copy, a vector of fp16 into fp32 widened, into TurboQuant an encode, fp16 into
 * tqfp16 a turn, anything else a decode. */
static sys__heap_node nn__matrix__zzprivate_convert(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                    bool vector) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const uint64_t from_datatype = nn__matrix__zzprivate_datatype_of(&argv[0], vector);
    const uint64_t to_datatype = nn__matrix__zzprivate_datatype_of(&argv[1], vector);
    if (from_datatype == to_datatype && from_datatype != NN__DATATYPE_NONE) return nn__matrix__zzprivate_copy(argv, argc, ctx, vector);
    if (vector && from_datatype == NN__DATATYPE_FP16 && to_datatype == NN__DATATYPE_FP32)
        return nn_abi__vector__convert_fp16_fp32(argv, argc, ctx);
    if (NN__DATATYPE_IS_TURBOQUANT(to_datatype)) return nn__matrix__zzprivate_encode(argv, argc, ctx, vector);
    if (from_datatype == NN__DATATYPE_FP16 && to_datatype == NN__DATATYPE_TQFP16)
        return nn__matrix__zzprivate_turn(argv, argc, ctx, from_datatype, to_datatype, vector);
    return nn__matrix__zzprivate_decode(argv, argc, ctx, vector);
}
/* `(nn__vector__convert vector out)` — the vector into out, a vector of its length, in out's datatype: the conversion the
 * pair of datatypes names, as for a matrix — and fp16 into fp32, each element exactly; a vector into its own datatype
 * copied. */
static sys__heap_node nn_abi__vector__convert(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_convert(argv, argc, ctx, true);
}

/* ⭐ A DATATYPE INTO ITSELF, A WORD EACH — ⚖ 2026-12-10 *"go with b"*, the typed identity copies, so the name
 * `nn__matrix__convert` builds from two datatypes is a word for every pair it takes, the same pair too:
 * `nn__matrix__convert_tq8_tq8` and the rest (▶ the header, a line each) — the matrix copied into out, a matrix of its
 * shape and datatype (▶ `copy` above); a vector given (NMNO), or a matrix of another datatype (NMDT), refused. */
static sys__heap_node nn__matrix__zzprivate_copy_typed(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                       uint64_t datatype) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out source, out;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &source);
    if (fault_reason == 0ull) fault_reason = nn__matrix__read(&argv[1], &out);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (source.vector || out.vector) return sys__engine__abi__error(NN__MATRIX__FAULT_NOT);
    if (source.datatype != datatype || out.datatype != datatype) return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
    return nn__matrix__zzprivate_copy(argv, argc, ctx, false);
}
static sys__heap_node nn_abi__matrix__convert_fp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                        sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_copy_typed(argv, argc, ctx, NN__DATATYPE_FP16);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_fp16_fp16)
static sys__heap_node nn_abi__matrix__convert_fp32_fp32(const sys__heap_node* argv, unsigned argc,
                                                        sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_copy_typed(argv, argc, ctx, NN__DATATYPE_FP32);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_fp32_fp32)
static sys__heap_node nn_abi__matrix__convert_tqfp16_tqfp16(const sys__heap_node* argv, unsigned argc,
                                                            sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_copy_typed(argv, argc, ctx, NN__DATATYPE_TQFP16);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tqfp16_tqfp16)
static sys__heap_node nn_abi__matrix__convert_tq1_tq1(const sys__heap_node* argv, unsigned argc,
                                                      sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_copy_typed(argv, argc, ctx, NN__DATATYPE_TQ1);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq1_tq1)
static sys__heap_node nn_abi__matrix__convert_tq2_tq2(const sys__heap_node* argv, unsigned argc,
                                                      sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_copy_typed(argv, argc, ctx, NN__DATATYPE_TQ2);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq2_tq2)
static sys__heap_node nn_abi__matrix__convert_tq3_tq3(const sys__heap_node* argv, unsigned argc,
                                                      sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_copy_typed(argv, argc, ctx, NN__DATATYPE_TQ3);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq3_tq3)
static sys__heap_node nn_abi__matrix__convert_tq4_tq4(const sys__heap_node* argv, unsigned argc,
                                                      sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_copy_typed(argv, argc, ctx, NN__DATATYPE_TQ4);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq4_tq4)
static sys__heap_node nn_abi__matrix__convert_tq5_tq5(const sys__heap_node* argv, unsigned argc,
                                                      sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_copy_typed(argv, argc, ctx, NN__DATATYPE_TQ5);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq5_tq5)
static sys__heap_node nn_abi__matrix__convert_tq8_tq8(const sys__heap_node* argv, unsigned argc,
                                                      sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_copy_typed(argv, argc, ctx, NN__DATATYPE_TQ8);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__convert_tq8_tq8)

/* ══ A MATRIX'S ROWS IN A NEW ORDER, INTO ANOTHER ════════════════════════════════════════════════════════
 * ⚖ 2026-12-05 *"i think a method to extract a subspace could be interesting"* · *"rows with 0 are simply not exported"* ·
 * the value a row's place (chosen the same day) · *"i thought a gap would be a line of zeroes, for example i can reorder a
 * matrix and then add it to a different one"* · *"so we dont need to move to the host (important if we want to chain
 * it)"* · out a matrix the program shapes (`nn__matrix__getnew`), chosen the same day · 2026-12-06 *"validate the
 * uniqueness of every value except 0"* · *"go with option 2, in the verb"*.
 * `(nn__matrix__row_reorder matrix order out)` — `order` an int32 vector a value a row of the matrix: that row's place in
 * out, counted from 1, 0 a row not exported, each place named by one row at most. Out's row `p` is the row naming `p`, a
 * row no row names zeros; out has the matrix's columns and datatype, and as many rows as the program gave it. A row of any
 * datatype moves whole — TurboQuant's codes and its own scale — and nothing is decoded. Answers out.
 * ⛳ NOTHING COMES BACK TO THE HOST, so it chains: the marks are made, checked and the rows placed from them on the card,
 * each pass wide. A place below 0 (NMOR), past out's rows (NMPL) or named twice (NMDU) is the card's fault, raised when the
 * program ends — found late, the form already answered. ▶ `gpu/kernels/kernels.cuh`'s `row_mark`, `row_check` and
 * `row_place`. */
static sys__heap_node nn_abi__matrix__row_reorder(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out matrix, out;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &matrix);
    if (fault_reason == 0ull) fault_reason = nn__matrix__read(&argv[2], &out);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (matrix.vector || out.vector) return sys__engine__abi__error(NN__MATRIX__FAULT_NOT);
    if (out.datatype != matrix.datatype) return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
    if (out.cols != matrix.cols) return sys__engine__abi__error(NN__MATRIX__FAULT_SHAPE);
    uint64_t order_datatype = 0ull, order_length = 0ull, order_at = 0ull, order_room = 0ull;
    if (!nn__primitives__shape(&argv[1], &order_datatype, &order_length)
        || !nn__primitives__room(&argv[1], &order_at, &order_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (order_datatype != NN__DATATYPE_INT32) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_DATATYPE);
    if (order_length != matrix.rows || matrix.rows > 0xFFFFFFFEull)
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_LENGTH);
    const uint64_t row_bytes = nn__matrix__row_bytes(matrix.datatype, matrix.cols);
    const bool scaled = NN__DATATYPE_IS_TURBOQUANT(matrix.datatype);
    if (out.data_room < out.rows * row_bytes || (scaled && out.lut_room < out.rows * 2ull))
        return sys__engine__abi__error(NN__MATRIX__FAULT_PLANE);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    /* ⭐ THE MARKS IN SCRATCH OF THE POOL'S, CLEARED, MADE, CHECKED, READ — and the scratch given back with the work queued. */
    sys__heap_node scratch;
    fault_reason = nn__buffer__zzpackage_take_scratch(out.rows * 4ull, &scratch);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    uint64_t scratch_at = 0ull, scratch_room = 0ull;
    if (!nn__primitives__room(&scratch, &scratch_at, &scratch_room)) {
        (void)sys__heap_object__release(scratch.args[0]);
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    }
    nn->nn__vector__zero((uint16_t*)(uintptr_t)scratch_at, out.rows * 2ull);
    nn->nn__matrix__row_mark((uint32_t*)(uintptr_t)scratch_at, out.rows, (const int32_t*)(uintptr_t)order_at, matrix.rows,
                           ctx->fault_word);
    nn->nn__matrix__row_check((const uint32_t*)(uintptr_t)scratch_at, out.rows, (const int32_t*)(uintptr_t)order_at,
                            matrix.rows, ctx->fault_word);
    nn->nn__matrix__row_place((uint16_t*)(uintptr_t)out.data_at, (const uint16_t*)(uintptr_t)matrix.data_at,
                            (const uint32_t*)(uintptr_t)scratch_at, out.rows, row_bytes / 2ull);
    if (scaled)
        nn->nn__matrix__row_place((uint16_t*)(uintptr_t)out.lut_at, (const uint16_t*)(uintptr_t)matrix.lut_at,
                                (const uint32_t*)(uintptr_t)scratch_at, out.rows, 1ull);
    (void)sys__heap_object__release(scratch.args[0]);
    return nn_abi__answer__operand(&argv[2]);
}

/* ══ A MATRIX'S ROWS WRITTEN INTO CHOSEN ROWS OF ANOTHER ════════════════════════════════════════════════════════
 * ⚖ 2026-12-06 *"i could do the matrix reordering as nn__matrix__row_replace in:matrix vector:positions out:matrix which
 * writes the in position matrix row i to the position specified in vector[i] in the matrix out, converted to the out
 * datatype"* · *"yes, add row_replace to this branch"*. `(nn__matrix__row_replace matrix positions out)` — `positions` an
 * int32 vector a value a row of the matrix: the row of out it is written into, counted from 1, 0 a row not written, each
 * row of out named by one row at most; the row converted into out's datatype on the way (▶ `convert_rows`). A row of out
 * no row names is left as it is — a KV cache's rows written a step at a time, tqfp16 heads into its tq8 tier.
 * `row_reorder` is the same with out cleared first. Answers out.
 * ⛳ NOTHING COMES BACK TO THE HOST, so it chains: the marks are made and checked as `row_reorder`'s are, and only the
 * marked rows put. A place below 0 (NMOR), past out's rows (NMPL) or named twice (NMDU) is the card's fault, raised when
 * the program ends. ▶ `gpu/kernels/kernels.cuh`'s `row_mark`, `row_check` and `row_put`. */
static sys__heap_node nn_abi__matrix__row_replace(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out matrix, out;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &matrix);
    if (fault_reason == 0ull) fault_reason = nn__matrix__read(&argv[2], &out);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (matrix.vector || out.vector) return sys__engine__abi__error(NN__MATRIX__FAULT_NOT);
    if (out.cols != matrix.cols || out.cols > (1ull << 24)) return sys__engine__abi__error(NN__MATRIX__FAULT_SHAPE);
    uint64_t positions_datatype = 0ull, positions_length = 0ull, positions_at = 0ull, positions_room = 0ull;
    if (!nn__primitives__shape(&argv[1], &positions_datatype, &positions_length)
        || !nn__primitives__room(&argv[1], &positions_at, &positions_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (positions_datatype != NN__DATATYPE_INT32) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_DATATYPE);
    if (positions_length != matrix.rows || matrix.rows > 0xFFFFFFFEull)
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_LENGTH);
    const uint64_t row_bytes = nn__matrix__row_bytes(out.datatype, out.cols);
    const bool scaled = NN__DATATYPE_IS_TURBOQUANT(out.datatype);
    if (row_bytes == 0ull || out.data_room < out.rows * row_bytes || (scaled && out.lut_room < out.rows * 2ull))
        return sys__engine__abi__error(NN__MATRIX__FAULT_PLANE);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    /* ⭐ THE ROWS IN OUT'S DATATYPE: the matrix's own planes where the datatypes agree, else converted into scratch — its
     *   values, then a TurboQuant destination's scales after them. */
    sys__heap_node converted = sys__heap_node__nothing(), scratch = sys__heap_node__nothing();
    uint64_t source_at = matrix.data_at, source_scales_at = matrix.lut_at;
    if (matrix.datatype != out.datatype) {
        fault_reason = nn__matrix__zzprivate_scratch(matrix.rows * (row_bytes + (scaled ? 2ull : 0ull)), &converted, &source_at);
        if (fault_reason == 0ull) {
            source_scales_at = source_at + matrix.rows * row_bytes;
            fault_reason = nn__matrix__zzprivate_convert_rows(ctx, nn, &matrix, out.datatype, source_at, source_scales_at);
        }
    }
    /* ⭐ THE MARKS IN SCRATCH OF THE POOL'S, CLEARED, MADE, CHECKED, READ — and only the marked rows put. */
    uint64_t marks_at = 0ull;
    if (fault_reason == 0ull) fault_reason = nn__matrix__zzprivate_scratch(out.rows * 4ull, &scratch, &marks_at);
    if (fault_reason == 0ull) {
        nn->nn__vector__zero((uint16_t*)(uintptr_t)marks_at, out.rows * 2ull);
        nn->nn__matrix__row_mark((uint32_t*)(uintptr_t)marks_at, out.rows, (const int32_t*)(uintptr_t)positions_at, matrix.rows,
                               ctx->fault_word);
        nn->nn__matrix__row_check((const uint32_t*)(uintptr_t)marks_at, out.rows, (const int32_t*)(uintptr_t)positions_at,
                                matrix.rows, ctx->fault_word);
        nn->nn__matrix__row_put((uint16_t*)(uintptr_t)out.data_at, (const uint16_t*)(uintptr_t)source_at,
                              (const uint32_t*)(uintptr_t)marks_at, out.rows, row_bytes / 2ull);
        if (scaled)
            nn->nn__matrix__row_put((uint16_t*)(uintptr_t)out.lut_at, (const uint16_t*)(uintptr_t)source_scales_at,
                                  (const uint32_t*)(uintptr_t)marks_at, out.rows, 1ull);
    }
    if (sys__heap_node__carries_reference(converted.dtype) && converted.args[0] != 0ull) (void)sys__heap_object__release(converted.args[0]);
    if (sys__heap_node__carries_reference(scratch.dtype) && scratch.args[0] != 0ull) (void)sys__heap_object__release(scratch.args[0]);
    return fault_reason != 0ull ? sys__engine__abi__error(fault_reason) : nn_abi__answer__operand(&argv[2]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__row_replace)

/* ══ A MATRIX'S ROW COPIED INTO A VECTOR ═══════════════════════════════════════════════════════════════════
 * ⚖ 2026-12-05 *"(nn__vector__copy_matrix_row matrix row_id:int out)"*. `(nn__vector__copy_matrix_row matrix row out)` — the
 * matrix's row `row` into out, a vector of its columns, in out's datatype: the same datatype copied (a TurboQuant row its
 * codes and its scale, into a TurboQuant vector of its width), a TurboQuant row into tqfp16 is decoded, and into fp16
 * decoded and turned back out of the pack's basis. Where `nn__vector__matrix_row` is a view of the matrix, this is out's own
 * copy. Answers out. */
static sys__heap_node nn_abi__vector__copy_matrix_row(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out matrix;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &matrix);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (matrix.vector) return sys__engine__abi__error(NN__MATRIX__FAULT_NOT);
    if (argv[1].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t row_index = argv[1].args[0];
    if (row_index >= matrix.rows) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    uint64_t out_datatype = 0ull, out_length = 0ull;
    if (!nn__primitives__shape(&argv[2], &out_datatype, &out_length))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_DATATYPE);
    if (out_length != matrix.cols) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_LENGTH);
    const uint64_t row_bytes = nn__matrix__row_bytes(matrix.datatype, matrix.cols);
    const uint64_t row_at = matrix.data_at + row_index * row_bytes;
    const uint64_t scale_at = matrix.lut_at + row_index * 2ull;   /* a TurboQuant row's scale */
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    if (out_datatype == matrix.datatype && NN__DATATYPE_IS_TURBOQUANT(out_datatype)) {
        nn__matrix__read_out out;                          /* a TurboQuant vector: its codes and its scale */
        fault_reason = nn__matrix__read(&argv[2], &out);
        if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
        if (out.data_room < row_bytes || out.lut_room < 2ull) return sys__engine__abi__error(NN__MATRIX__FAULT_PLANE);
        nn->nn__vector__copy((uint16_t*)(uintptr_t)out.data_at, (const uint16_t*)(uintptr_t)row_at, row_bytes / 2ull);
        nn->nn__vector__copy((uint16_t*)(uintptr_t)out.lut_at, (const uint16_t*)(uintptr_t)scale_at, 1ull);
        return nn_abi__answer__operand(&argv[2]);
    }
    uint64_t out_at = 0ull, out_room = 0ull;
    if (!nn__primitives__room(&argv[2], &out_at, &out_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (out_datatype == matrix.datatype) {                 /* fp16, tqfp16 or fp32: the row's bytes */
        nn->nn__vector__copy((uint16_t*)(uintptr_t)out_at, (const uint16_t*)(uintptr_t)row_at, row_bytes / 2ull);
        return nn_abi__answer__operand(&argv[2]);
    }
    if (out_datatype == NN__DATATYPE_TQFP16 && NN__DATATYPE_IS_TURBOQUANT(matrix.datatype)) {
        nn->nn__matrix__convert_tq_tqfp16((uint16_t*)(uintptr_t)out_at, (const uint8_t*)(uintptr_t)row_at, row_bytes,
                                 (const uint8_t*)(uintptr_t)scale_at, 2ull,
                                 NN__DATATYPE_TURBOQUANT_BITS(matrix.datatype), 1ull, matrix.cols, ctx->fault_word);
        return nn_abi__answer__operand(&argv[2]);
    }
    if (out_datatype == NN__DATATYPE_FP16 && NN__DATATYPE_IS_TURBOQUANT(matrix.datatype)) {
        sys__heap_node scratch;
        uint64_t scratch_at = 0ull;
        fault_reason = nn__matrix__zzprivate_scratch(matrix.cols * 2ull, &scratch, &scratch_at);
        if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
        nn->nn__matrix__convert_tq_tqfp16((uint16_t*)(uintptr_t)scratch_at, (const uint8_t*)(uintptr_t)row_at, row_bytes,
                                 (const uint8_t*)(uintptr_t)scale_at, 2ull,
                                 NN__DATATYPE_TURBOQUANT_BITS(matrix.datatype), 1ull, matrix.cols, ctx->fault_word);
        fault_reason = nn__matrix__zzprivate_rotate(ctx, nn, out_at, scratch_at, 1ull, matrix.cols, true);
        (void)sys__heap_object__release(scratch.args[0]);
        return fault_reason != 0ull ? sys__engine__abi__error(fault_reason) : nn_abi__answer__operand(&argv[2]);
    }
    return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
}

/* ══ ⭐⭐ TRANSPOSE — `out[c][r] = matrix[r][c]` ═══════════════════════════════════════════════════════════
 * ⚖ *"a transpose method in nn where you pass a table and it gives you its transposed one."* · 2026-12-05
 * *"(nn__matrix__transpose matrix out)"*. `(nn__matrix__transpose matrix out)` — an fp16 matrix of rows × columns into
 * out, an fp16 matrix of columns × rows over another plane. Answers out.
 * ⛔ fp16 ONLY: the door moves halves. An fp32 matrix waits for a door of four bytes; a TurboQuant one cannot be moved at
 * all — its rows' scale and rotation run along the other axis — so a program decodes it, un-rotates it with the
 * model's rotation, transposes, and rotates and encodes again (NMDT here).
 * ⛔ IT REFUSES TO WORK IN PLACE, AND THAT IS A CONTRACT RATHER THAN A LIMITATION. A square matrix transposes in place
 * by swapping pairs; a rectangular one needs a permutation-cycle walk, a different algorithm. Offering in-place only
 * when rows == cols would make the verb's behaviour depend on numbers a reader cannot see at the call site.
 * ⛳ THE WALK IS OVER THE DESTINATION IN ORDER: writes are sequential and the reads strided. ⛔ NO SPEED IS CLAIMED: the
 * door is serial (`gpu/doors.cuh`), and nothing has timed it. */
static sys__heap_node nn_abi__matrix__transpose(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out matrix, out;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &matrix);
    if (fault_reason == 0ull) fault_reason = nn__matrix__read(&argv[1], &out);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (matrix.vector || out.vector) return sys__engine__abi__error(NN__MATRIX__FAULT_NOT);
    if (matrix.datatype != NN__DATATYPE_FP16 || out.datatype != NN__DATATYPE_FP16)
        return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
    if (out.rows != matrix.cols || out.cols != matrix.rows) return sys__engine__abi__error(NN__MATRIX__FAULT_SHAPE);
    if (matrix.data_at == out.data_at) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__matrix__transpose((uint16_t*)(uintptr_t)out.data_at, (const uint16_t*)(uintptr_t)matrix.data_at, matrix.rows,
                            matrix.cols);
    return nn_abi__answer__operand(&argv[1]);
}

/* ══ ⭐⭐ THE PRODUCTS — A MATRIX TIMES VECTORS ════════════════════════════════════════════════════════════════
 * ⚖ 2026-12-06 *"nn__vector__matrix_multiply_vector is good for gemv"* · *"multiply_vector will rotate each vector to fp16 or
 * float if there is no direct multiplication and then convert to the desired output value. also multiply_vector_tq8_tq8
 * or multiply_vector_tq4_tqfp16 remain as the base operations so we can compute them with the same trick we did with
 * the vectors, and then we can do the same with nn__matrix__matrix_multiply with the gemm, where we have the main verb
 * and then the typed operators"*. A typed operator is a word a pair of datatypes — the weights' and the input's — and
 * answers fp16: a TurboQuant matrix times tqfp16 (the codec turned the matrix's rows, so its input is turned the same
 * way: `(W·Rᵀ)·(R·x) = W·x`), an fp16 matrix times fp16. `out[r] = Σ_c weights[r][c]·in[c]`, a TurboQuant row decoded
 * as it is read and never expanded, the sum in fp32. A matrix of inputs is a row an input, out a row a product. The
 * generic verbs, `nn__vector__matrix_multiply_vector` and `nn__matrix__matrix_multiply`, are nn's defuns (▶ `init.lisp`,
 * ⚖ 2026-12-10 *"we want the method to call the function by string construction"*): each builds its typed operator's
 * name and calls it, an input the operator does not take converted first, the product converted into out's datatype.
 * ▶ `gpu/kernels/kernels.cuh`'s gemv, its groups and the fp16 matvec. */

/* `inputs` rows of `weights.cols` halves at `in_at` — the input the weights take — each times the weights, into `inputs`
 * rows of `weights.rows` halves at `out_at`, fp16: one input through the gemv door, more through its groups four inputs a
 * launch (each the one-input door's to the bit); an fp16 matrix through the fp16 matvec, one input or many. */
static inline void nn__matrix__zzprivate_product(sys__engine__ctx* ctx, const nn__dispatcher* nn,
                                                 const nn__matrix__read_out* weights, uint64_t in_at, uint64_t out_at,
                                                 uint64_t inputs, bool integers) {
    if (weights->datatype == NN__DATATYPE_FP16) {
        if (inputs == 1ull)
            nn->nn__expert__multiply_fp16((uint16_t*)(uintptr_t)out_at, (const uint16_t*)(uintptr_t)weights->data_at,
                                        (const uint16_t*)(uintptr_t)in_at, weights->rows, weights->cols, ctx->fault_word);
        else
            nn->nn__expert__multiply_fp16_rows((uint16_t*)(uintptr_t)out_at, (const uint16_t*)(uintptr_t)weights->data_at,
                                             (const uint16_t*)(uintptr_t)in_at, weights->rows, weights->cols, inputs,
                                             ctx->fault_word);
        return;
    }
    const uint64_t bits = NN__DATATYPE_TURBOQUANT_BITS(weights->datatype);
    if (integers) {
        nn->nn__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16((uint16_t*)(uintptr_t)out_at, (const uint8_t*)(uintptr_t)weights->data_at,
                                    weights->data_room, (const uint8_t*)(uintptr_t)weights->lut_at, weights->lut_room,
                                    (const uint16_t*)(uintptr_t)in_at, bits, weights->rows, weights->cols, ctx->fault_word);
        return;
    }
    if (inputs == 1ull) {
        nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)out_at, (const uint8_t*)(uintptr_t)weights->data_at, weights->data_room,
                               (const uint8_t*)(uintptr_t)weights->lut_at, weights->lut_room,
                               (const uint16_t*)(uintptr_t)in_at, bits, weights->rows, weights->cols, ctx->fault_word);
        return;
    }
    nn__matrix_groups group = {};
    group.codes[0] = weights->data_at; group.luts[0] = weights->lut_at; group.rows[0] = weights->rows;
    group.d[0] = bits; group.out_at[0] = 0u; group.count = 1u;
    for (uint64_t first = 0ull; first < inputs; first += 4ull) {
        const uint64_t chunk = inputs - first < 4ull ? inputs - first : 4ull;
        nn->nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(out_at + first * weights->rows * 2ull), group,
                                        (const uint16_t*)(uintptr_t)(in_at + first * weights->cols * 2ull), weights->cols,
                                        chunk, weights->rows, ctx->fault_word);
    }
}

/* The weights a product reads: a matrix, not a vector. 0, or the refusal. */
static inline uint64_t nn__matrix__zzprivate_weights(const sys__heap_node* operand, nn__matrix__read_out* weights) {
    const uint64_t fault_reason = nn__matrix__read(operand, weights);
    if (fault_reason != 0ull) return fault_reason;
    return weights->vector ? NN__MATRIX__FAULT_NOT : 0ull;
}

/* ⭐ A TYPED OPERATOR — the weights of `weights_datatype`, the input of `input_datatype`, out fp16: one vector in and one
 * out, or (`rows`) a matrix of inputs a row each and out a matrix of a product a row. Anything else refused: weights of
 * another datatype (NMDT), an input of another (NPDT, a matrix NMDT), of another width (NPLN, a matrix NMSH), an out
 * of another shape (NMSH). Answers out. */
static sys__heap_node nn__matrix__zzprivate_multiply_typed(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                           uint64_t weights_datatype, uint64_t input_datatype, bool rows,
                                                           bool integers) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out weights;
    uint64_t fault_reason = nn__matrix__zzprivate_weights(&argv[0], &weights);
    if (fault_reason == 0ull && weights.datatype != weights_datatype) fault_reason = NN__MATRIX__FAULT_DATATYPE;
    uint64_t inputs = 0ull, input_width = 0ull, in_at = 0ull, out_at = 0ull;
    if (fault_reason == 0ull)
        fault_reason = nn__matrix__zzprivate_read_halves(&argv[1], input_datatype, !rows, &inputs, &input_width, &in_at);
    if (fault_reason == 0ull && input_width != weights.cols)
        fault_reason = rows ? NN__MATRIX__FAULT_SHAPE : NN__PRIMITIVES__FAULT_LENGTH;
    /* ⛳ IN INTEGERS THE INPUT IS QUANTISED A BLOCK OF 32 AT A TIME, so its width is whole blocks. */
    if (fault_reason == 0ull && integers && weights.cols % NN__TURBOQUANT__INT8_BLOCK != 0ull) fault_reason = NN__MATRIX__FAULT_SHAPE;
    if (fault_reason == 0ull)
        fault_reason = nn__matrix__zzprivate_halves(&argv[2], NN__DATATYPE_FP16, inputs, weights.rows, !rows, &out_at);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn__matrix__zzprivate_product(ctx, nn, &weights, in_at, out_at, inputs, integers);
    return nn_abi__answer__operand(&argv[2]);
}

/* ⭐ A·Bᵀ — `(nn__matrix__multiply_transpose A B out)`, ⚖ 2026-12-08 *"that operand can be nn__matrix__multiply_transpose
 * and it will be the way a gemm is done between the attention head matrices and the kv cache vectors turned into a matrix
 * by stacking them"* · *"yes as fp16 if we need to enlarge we will do once we hit some clipping point"*: `out[i][j] =
 * ⟨row i of A, row j of B⟩`, row against row — A a TurboQuant matrix (its codes through their levels and its row scales,
 * never decoded) or a tqfp16 one, and B tqfp16, the pack's basis both, which the dot product cancels; or both fp16. out
 * an fp16 matrix of A's rows by B's: called with a cache's rows and a group's heads, a row a token and a column a head.
 * Another pair refused (NMDT), B not as wide as A (NMSH), an out of another shape (NMSH). Answers out. */
static sys__heap_node nn_abi__matrix__multiply_transpose(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out a;
    uint64_t fault_reason = nn__matrix__zzprivate_weights(&argv[0], &a);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const uint64_t b_datatype = nn__matrix__zzprivate_datatype_of(&argv[1], false);
    const bool turned = NN__DATATYPE_IS_TURBOQUANT(a.datatype) || a.datatype == NN__DATATYPE_TQFP16;
    if (turned ? b_datatype != NN__DATATYPE_TQFP16 : (a.datatype != NN__DATATYPE_FP16 || b_datatype != NN__DATATYPE_FP16))
        return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
    uint64_t b_rows = 0ull, b_width = 0ull, b_at = 0ull, out_at = 0ull;
    fault_reason = nn__matrix__zzprivate_read_halves(&argv[1], b_datatype, false, &b_rows, &b_width, &b_at);
    if (fault_reason == 0ull && b_width != a.cols) fault_reason = NN__MATRIX__FAULT_SHAPE;
    if (fault_reason == 0ull)
        fault_reason = nn__matrix__zzprivate_halves(&argv[2], NN__DATATYPE_FP16, a.rows, b_rows, false, &out_at);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t bits = NN__DATATYPE_IS_TURBOQUANT(a.datatype) ? NN__DATATYPE_TURBOQUANT_BITS(a.datatype) : 16ull;
    nn->nn__matrix__multiply_transpose_tq_tqfp16_fp16((uint16_t*)(uintptr_t)out_at, (const uint8_t*)(uintptr_t)a.data_at,
                                                    a.data_room, (const uint8_t*)(uintptr_t)a.lut_at, a.lut_room,
                                                    (const uint16_t*)(uintptr_t)b_at, bits, a.rows, b_rows, a.cols,
                                                    ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__multiply_transpose)

/* The typed operators, a word a pair: `nn__vector__matrix_multiply_vector_tq4_tqfp16_fp16` and the rest (▶ the header, a line each). */
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq1_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ1, NN__DATATYPE_TQFP16, false, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_tq1_tqfp16_fp16)
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq2_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ2, NN__DATATYPE_TQFP16, false, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_tq2_tqfp16_fp16)
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq3_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ3, NN__DATATYPE_TQFP16, false, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_tq3_tqfp16_fp16)
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq4_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ4, NN__DATATYPE_TQFP16, false, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_tq4_tqfp16_fp16)
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq5_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ5, NN__DATATYPE_TQFP16, false, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_tq5_tqfp16_fp16)
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq8_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ8, NN__DATATYPE_TQFP16, false, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_tq8_tqfp16_fp16)
static sys__heap_node nn_abi__vector__matrix_multiply_vector_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                  sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_FP16, NN__DATATYPE_FP16, false, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_fp16_fp16_fp16)

/* ══ THE WEIGHTS' TRANSPOSE TIMES A VECTOR ══════════════════════════════════════════════════════════════════════════════
 * ⚖ 2026-12-06 *"ok and we can also have nn__deltanet which is a child of matrix so we can defun the deltanets function
 * from the base matrix functions"* — the base verb DeltaNet's readout is a defun over — · *"explain to me matevec_transposed
 * so you can do that in the same block"*. out[c] = Σ_r weights[r][c]·in[r]: the weights as stored, read down their
 * columns and never transposed in memory, the sums in fp32 (the `nn__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16` door). An fp16 matrix of rows ×
 * columns, an fp16 input of its rows, out an fp16 vector of its columns; anything else refused — weights of another
 * datatype (NMDT), an input or out of another (NPDT) or length (NPLN). Answers out. */
static sys__heap_node nn__matrix__zzprivate_transpose_multiply(const sys__heap_node* argv, unsigned argc,
                                                               sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out weights;
    uint64_t fault_reason = nn__matrix__zzprivate_weights(&argv[0], &weights);
    if (fault_reason == 0ull && weights.datatype != NN__DATATYPE_FP16) fault_reason = NN__MATRIX__FAULT_DATATYPE;
    uint64_t inputs = 0ull, input_length = 0ull, in_at = 0ull, outputs = 0ull, out_length = 0ull, out_at = 0ull;
    if (fault_reason == 0ull)
        fault_reason = nn__matrix__zzprivate_read_halves(&argv[1], NN__DATATYPE_FP16, true, &inputs, &input_length, &in_at);
    if (fault_reason == 0ull)
        fault_reason = nn__matrix__zzprivate_read_halves(&argv[2], NN__DATATYPE_FP16, true, &outputs, &out_length, &out_at);
    if (fault_reason == 0ull && (input_length != weights.rows || out_length != weights.cols))
        fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16((uint16_t*)(uintptr_t)out_at, (const uint16_t*)(uintptr_t)weights.data_at,
                                    (const uint16_t*)(uintptr_t)in_at, weights.rows, weights.cols, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}
/* ══ ⭐⭐⭐ THE TRANSPOSED MATVEC — `out[c] = Σ_r W[r][c]·x[r]`, WITH NO TRANSPOSE ═════════════════
 * ⚖ *"i want it to have the option to multiply a vector for a matrix and then multiply it for its
 * transposed matrix."* ⭐ `W` is read in the layout it is already stored in; only the ACCUMULATION
 * changes. ⇒ ★ A TRANSPOSE IS A CHANGE OF TRAVERSAL BEFORE IT IS A CHANGE OF STORAGE.
 * ⛔ A TURBOQUANT TABLE'S ROWS MIX INTO THE PRODUCT TURNED — out tqfp16, turned back once (▶ `cpu/primitives__header.cuh`:
 * the "132%" is that answer read unturned).
 *
 * ⛳ THE LOOP IS COLUMN-OUTER AND ROW-INNER, WHICH IS THE SLOWER TRAVERSAL AND THE RIGHT ONE. The
 * other order — walk rows, scatter into `out` — would accumulate into fp16 STORAGE `cols` times over,
 * losing the fp32 accumulator this package rules for every reduction. ⇒ ★★ PICKING THE ACCESS PATTERN
 * BY CACHE BEHAVIOUR WOULD HAVE COST THE ACCUMULATOR, and the accumulator is the ruling. The door runs
 * one block of one thread and nothing here is parallel, so there is no speed claim either way. */
/* `(nn__vector__matrix_transpose_multiply_vector weights in out)` — the weights' transpose times a vector, into out: the typed
 * operator the weights' and the input's datatypes name — fp16 weights and an fp16 input, or fp32 weights (a DeltaNet
 * state) and an fp16 input; another pair refused (NMDT). */
/* ⭐ A TURBOQUANT TABLE'S ROWS MIXED — ⚖ 2026-12-08 NN-262's value mix: out[c] = Σ_r in[r]·scale_r·level(code_r,c), the
 * rows as stored and never decoded, an fp16 input of the table's rows (the attention's weights), out a tqfp16 vector of
 * its columns: the answer is in the pack's basis, Σ_r in_r · R·w_r = R·(Wᵀ·in) — turned back once (`nn__vector__convert`
 * into fp16), or kept turned where the next product takes a turned input. An input or out of another datatype refused
 * (NPDT) or length (NPLN). Answers out. */
static sys__heap_node nn__matrix__zzprivate_transpose_multiply_tq(const sys__heap_node* argv, const nn__matrix__read_out* weights,
                                                                  sys__engine__ctx* ctx) {
    uint64_t inputs = 0ull, input_length = 0ull, in_at = 0ull, outputs = 0ull, out_length = 0ull, out_at = 0ull;
    uint64_t fault_reason = nn__matrix__zzprivate_read_halves(&argv[1], NN__DATATYPE_FP16, true, &inputs, &input_length, &in_at);
    if (fault_reason == 0ull)
        fault_reason = nn__matrix__zzprivate_read_halves(&argv[2], NN__DATATYPE_TQFP16, true, &outputs, &out_length, &out_at);
    if (fault_reason == 0ull && (input_length != weights->rows || out_length != weights->cols))
        fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__matrix_transpose_multiply_vector_tq_fp16_tqfp16((uint16_t*)(uintptr_t)out_at, (const uint8_t*)(uintptr_t)weights->data_at,
                                                                  weights->data_room, (const uint8_t*)(uintptr_t)weights->lut_at,
                                                                  weights->lut_room, (const uint16_t*)(uintptr_t)in_at,
                                                                  NN__DATATYPE_TURBOQUANT_BITS(weights->datatype), weights->rows,
                                                                  weights->cols, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}
static sys__heap_node nn_abi__vector__matrix_transpose_multiply_vector(const sys__heap_node* argv, unsigned argc,
                                                                       sys__engine__ctx* ctx) {
    nn__matrix__read_out weights;
    if (argc == 3u && nn__matrix__read(&argv[0], &weights) == 0ull && !weights.vector && weights.datatype == NN__DATATYPE_FP32)
        return nn_abi__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16(argv, argc, ctx);
    if (argc == 3u && nn__matrix__read(&argv[0], &weights) == 0ull && !weights.vector && NN__DATATYPE_IS_TURBOQUANT(weights.datatype))
        return nn__matrix__zzprivate_transpose_multiply_tq(argv, &weights, ctx);
    return nn__matrix__zzprivate_transpose_multiply(argv, argc, ctx);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_transpose_multiply_vector)
/* `(nn__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16 weights in out)` — an fp16 matrix's transpose times an fp16 vector,
 * into out, fp16: out[c] = Σ_r weights[r][c]·in[r]. */
static sys__heap_node nn_abi__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                                 sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_transpose_multiply(argv, argc, ctx);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16)
static sys__heap_node nn_abi__matrix__matrix_multiply_tq1_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ1, NN__DATATYPE_TQFP16, true, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__matrix_multiply_tq1_tqfp16_fp16)
static sys__heap_node nn_abi__matrix__matrix_multiply_tq2_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ2, NN__DATATYPE_TQFP16, true, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__matrix_multiply_tq2_tqfp16_fp16)
static sys__heap_node nn_abi__matrix__matrix_multiply_tq3_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ3, NN__DATATYPE_TQFP16, true, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__matrix_multiply_tq3_tqfp16_fp16)
static sys__heap_node nn_abi__matrix__matrix_multiply_tq4_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ4, NN__DATATYPE_TQFP16, true, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__matrix_multiply_tq4_tqfp16_fp16)
static sys__heap_node nn_abi__matrix__matrix_multiply_tq5_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ5, NN__DATATYPE_TQFP16, true, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__matrix_multiply_tq5_tqfp16_fp16)
static sys__heap_node nn_abi__matrix__matrix_multiply_tq8_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ8, NN__DATATYPE_TQFP16, true, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__matrix_multiply_tq8_tqfp16_fp16)
static sys__heap_node nn_abi__matrix__matrix_multiply_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                  sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_FP16, NN__DATATYPE_FP16, true, false);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__matrix_multiply_fp16_fp16_fp16)

/* ⭐ THE SAME PRODUCT IN INTEGERS — ⚖ *"two different instructions so at boot time the lisp can decide how to write its
 * defun"* · 2026-12-06 *"int8 suffix is fine"*: the pair __tqN_tqfp16 names, the input and the levels in int8 (a block of
 * 32 at a time) and the products in integers, about 1% of the rows' rms from the exact product. One input; its width
 * whole blocks of 32 (NMSH). ▶ the header, a line each. */
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq1_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                        sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ1, NN__DATATYPE_TQFP16, false, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_int8_tq1_tqfp16_fp16)
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq2_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                        sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ2, NN__DATATYPE_TQFP16, false, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_int8_tq2_tqfp16_fp16)
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq3_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                        sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ3, NN__DATATYPE_TQFP16, false, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_int8_tq3_tqfp16_fp16)
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq4_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                        sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ4, NN__DATATYPE_TQFP16, false, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_int8_tq4_tqfp16_fp16)
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq5_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                        sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ5, NN__DATATYPE_TQFP16, false, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_int8_tq5_tqfp16_fp16)
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq8_tqfp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                        sys__engine__ctx* ctx) {
    return nn__matrix__zzprivate_multiply_typed(argv, argc, ctx, NN__DATATYPE_TQ8, NN__DATATYPE_TQFP16, false, true);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__matrix_multiply_vector_int8_tq8_tqfp16_fp16)

/* `(nn__matrix__data_bytes rows columns datatype)` — the bytes a matrix of that shape and datatype keeps its values in: a
 * TurboQuant matrix's codes (its row scales after them are `rows` × 2 more), an fp16 or tqfp16 matrix's halves, an fp32
 * matrix's floats. What nn's init defun `nn__element_cache__matrix` reads a slot's scales past. A datatype no matrix has
 * refused (NMDT), a shape of no rows or no columns (NMSH). */
static sys__heap_node nn_abi__matrix__data_bytes(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT || argv[1].dtype != SYS__KIND__VALUE_INT || argv[2].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t rows = argv[0].args[0], columns = argv[1].args[0];
    const uint64_t row_bytes = nn__matrix__row_bytes(argv[2].args[0], columns);
    if (row_bytes == 0ull && columns != 0ull) return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
    if (rows == 0ull || columns == 0ull || rows > 0xFFFFFFFFull || columns > (1ull << 24))
        return sys__engine__abi__error(NN__MATRIX__FAULT_SHAPE);
    sys__heap_node bytes = sys__heap_node__nothing();
    bytes.dtype = SYS__KIND__VALUE_INT; bytes.num_args = 0u; bytes.op_code = 0ull;
    bytes.args[0] = rows * row_bytes;
    return bytes;
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__data_bytes)

/* `(nn__matrix__datatype matrix)` — the matrix's datatype as a name, the one a program writes after
 * `nn__matrix__datatype__`: 'fp16, 'tq4, 'tqfp16 … — what a generic verb builds a conversion's name from. */
static sys__heap_node nn_abi__matrix__datatype(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out matrix;
    const uint64_t fault_reason = nn__matrix__read(&argv[0], &matrix);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (matrix.vector) return sys__engine__abi__error(NN__MATRIX__FAULT_NOT);
    return nn__primitives__zzpackage_datatype_name(matrix.datatype, ctx);
}

/* `(nn__matrix__dimensions matrix)` — the matrix's rows and columns, a list of two ints: `(rows columns)`. A vector is
 * refused as `nn__matrix__datatype` refuses it (NMNO). */
static sys__heap_node nn_abi__matrix__dimensions(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__matrix__read_out matrix;
    const uint64_t fault_reason = nn__matrix__read(&argv[0], &matrix);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (matrix.vector) return sys__engine__abi__error(NN__MATRIX__FAULT_NOT);
    const uint64_t list = sys__list__create();
    if (list == 0ull) return sys__heap_node__nothing();             /* the making already raised */
    sys__heap_node cell = sys__heap_node__nothing();
    cell.dtype = SYS__KIND__VALUE_INT; cell.num_args = 0u; cell.op_code = 0ull;
    cell.args[0] = matrix.rows;
    bool ok = sys__sublist__append(list, &cell);
    cell.args[0] = matrix.cols;
    ok = ok && sys__sublist__append(list, &cell);
    if (!ok) {
        (void)sys__heap_object__release(list);
        return sys__heap_node__nothing();                          /* the append already raised */
    }
    /* ⛳ A LIST ANSWERED AS DATA, `QUOTED_LIST`, so the evaluator does not run it (▶ `nn__vector__elements_at`); the
     *   maker's hold is the answer's, and the bridge gives it back after publishing. */
    sys__heap_node answer = sys__heap_node__nothing();
    answer.dtype = SYS__KIND__QUOTED_LIST; answer.num_args = 0u; answer.op_code = 0ull;
    answer.args[0] = list;
    return answer;
}

SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__row_reorder)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__copy_matrix_row)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__transpose)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__convert)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__datatype)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__dimensions)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_MATRIX__ABI_CUH */
