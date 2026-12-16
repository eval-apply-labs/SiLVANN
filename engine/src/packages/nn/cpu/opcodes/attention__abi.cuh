#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_ATTENTION__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_ATTENTION__ABI_CUH
/* ══ RoPE AND ATTENTION, ON THE PROGRAM'S SIDE ═══════════════════════════════════════════════════════
 * One position at a time: the rotation of every head, and one query's attention over the positions a
 * cache holds. The checks are here; the arithmetic is the doors'. ▶ `vector__abi.cuh` for the shape and
 * the refusals, and `gpu/kernels/kernels.cuh` for the bodies.
 *
 * ⚖ PROPOSED FOR THE ARCHITECT — RoPE, attention and the KV cache were his to design, and each
 * choice here is the simplest one that is correct:
 *   P1  THE CACHE IS TWO fp16 PLANES A LAYER, `[position][kv_head][head_dim]`, whatever holds them — the
 *       7B's driver keeps them as one more slot type in the weight arena. The cartridge's tiers (fp32 hot
 *       window, TurboQuant tail) are not used by these verbs.
 *   P2  THE CACHE HAS NO WRITER VERB. A program points `v_proj`'s output, and RoPE's output for `k`, at
 *       the cache's row for the position (`nn__vector__view`), so each lands where it is kept.
 *   P3  COS AND SIN ARE A BUFFER, filled once a position by `nn__vector__rope_angles` and read by every layer's
 *       `nn__vector__rope_apply`, as HF's rotary computes them once a forward. ⚖ *"yes add cos and sin"* — the
 *       seam has `cosf`/`sinf`.
 *   P4  ONE QUERY AT A TIME, OVER A RANGE OF KEYS `[from, to)` — ⚖ ruled the range. A prompt is fed a
 *       position at a time; queries over a range of positions (a prefill) come with batched projections.
 *       Today a program attends `0` to the current token; several ranges are one `residual` call each,
 *       merged — ▶ RESIDUALS below. */

#include "../doors.cuh"
#include "../../contracts/objects/attention.cuh"

/* The most a head count, a head width or a length may be. Past it a product of three could wrap, and
 * no model has a dimension near it. */
#define NN__ATTENTION__DIM_MAX (1ull << 20)

static inline bool nn__attention__zzprivate_dim(const sys__heap_node* values, uint64_t* out) {
    if (values->dtype != SYS__KIND__VALUE_INT || values->args[0] == 0ull || values->args[0] > NN__ATTENTION__DIM_MAX) return false;
    *out = values->args[0];
    return true;
}

/* ══ THE ROTATIONS ROPE IS — ⚖ 2026-12-06 *"2.13 and 2.14 we can probably maintain some defuns for deltanet and rope that
 * name the action rather than the math"*: the math the vector's verbs, RoPE's words defuns over them in nn's init.lisp. */

/* `(nn__vector__rotate_halves values angles out head_dimension)` — each head of `head_dimension` halves of an fp16 vector
 * turned pairwise, its first half's element `i` with its second half's, by the angles: an fp32 vector of `head_dimension`,
 * the cosines then the sines. Into `out`, fp16 of its length; it may be `values`. The heads are the length's. Refused: a
 * length the heads do not make, an odd head (NPLN). */
static sys__heap_node nn_abi__vector__rotate_halves(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t head_dimension = 0ull;
    if (!nn__attention__zzprivate_dim(&argv[3], &head_dimension)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const unsigned halves_index[2] = { 0u, 2u }, angles_index[1] = { 1u };
    uint64_t halves_at[2] = { 0ull, 0ull }, angles_at[1] = { 0ull }, length = 0ull, angles_length = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, halves_index, 2u, NN__DATATYPE_FP16, halves_at, &length);
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, angles_index, 1u, NN__DATATYPE_FP32, angles_at, &angles_length);
    if (fault_reason == 0ull && (head_dimension % 2ull != 0ull || length % head_dimension != 0ull || length == 0ull
                                 || angles_length != head_dimension))
        fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__rotate_halves((uint16_t*)(uintptr_t)halves_at[1], (const uint16_t*)(uintptr_t)halves_at[0], (const float*)(uintptr_t)angles_at[0],
                length / head_dimension, head_dimension, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__vector__rotate_adjacent_pairs values angles out head_stride rotated inverse)` — the first `rotated` halves of each
 * head, a head `head_stride` halves on, turned on adjacent pairs — element `2i` with `2i + 1` — by the angles: an fp32
 * vector of `rotated`, the cosines then the sines; `inverse` 1 turns them back. `values` begins at head 0's first turned
 * half and ends with the last head's last one, so the heads are its length's; `out` fp16 of its length, which may be
 * `values`. Refused: a length the heads do not make, an odd `rotated` or one past the stride (NPLN), `inverse` neither 0
 * nor 1. */
static sys__heap_node nn_abi__vector__rotate_adjacent_pairs(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t head_stride = 0ull, rotated = 0ull;
    if (!nn__attention__zzprivate_dim(&argv[3], &head_stride) || !nn__attention__zzprivate_dim(&argv[4], &rotated)
     || argv[5].dtype != SYS__KIND__VALUE_INT || argv[5].args[0] > 1ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const unsigned halves_index[2] = { 0u, 2u }, angles_index[1] = { 1u };
    uint64_t halves_at[2] = { 0ull, 0ull }, angles_at[1] = { 0ull }, length = 0ull, angles_length = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, halves_index, 2u, NN__DATATYPE_FP16, halves_at, &length);
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, angles_index, 1u, NN__DATATYPE_FP32, angles_at, &angles_length);
    if (fault_reason == 0ull && (rotated % 2ull != 0ull || rotated > head_stride || length < rotated
                                 || (length - rotated) % head_stride != 0ull || angles_length != rotated))
        fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__rotate_adjacent_pairs((uint16_t*)(uintptr_t)halves_at[1], (const uint16_t*)(uintptr_t)halves_at[0],
                            (const float*)(uintptr_t)angles_at[0], (length - rotated) / head_stride + 1ull, head_stride, rotated,
                            argv[5].args[0], ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__matrix__rotate_adjacent_pairs values angles out rows heads row_stride head_stride rotated inverse)` —
 * `nn__vector__rotate_adjacent_pairs` for `rows` rows in one launch, each by its own angles: row `r`'s first turned half
 * `row_stride` halves on in `values` and `out`, its `heads` heads `head_stride` apart, its angles `rotated` floats on in
 * `angles` (the cosines then the sines). `out` may be `values`. Refused: an odd `rotated` or one past the stride, heads
 * past a row (NPLN), a room the rows pass (NPBN), `inverse` neither 0 nor 1. */
static sys__heap_node nn_abi__matrix__rotate_adjacent_pairs(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 9u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[3] = {0}, room[3] = {0}, dims[5] = {0};
    for (unsigned i = 0u; i < 3u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    for (unsigned i = 0u; i < 5u; ++i)
        if (!nn__attention__zzprivate_dim(&argv[3u + i], &dims[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[8].dtype != SYS__KIND__VALUE_INT || argv[8].args[0] > 1ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t rows = dims[0], heads = dims[1], row_stride = dims[2], head_stride = dims[3], rotated = dims[4];
    if (rotated % 2ull != 0ull || rotated > head_stride || (heads - 1ull) * head_stride + rotated > row_stride)
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_LENGTH);
    const uint64_t halves = (rows - 1ull) * row_stride + (heads - 1ull) * head_stride + rotated;
    if (!nn__primitives__fits(halves, room[0]) || !nn__primitives__fits(halves, room[2]) || 4ull * rows * rotated > room[1])
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__matrix__rotate_adjacent_pairs((uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[0], (const float*)(uintptr_t)at[1], rows, heads,
                                          head_stride, row_stride, rotated, argv[8].args[0], ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__matrix__attention_absorb query weights out heads nope latent stride scale rows)` — `nn__vector__attention_absorb`
 * for `rows` rows in one launch: row `t`'s queries `heads · nope` halves on, its absorbed latents `heads · latent` on. */
static sys__heap_node nn_abi__matrix__attention_absorb(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 9u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[3] = {0}, room[3] = {0}, heads = 0, nope = 0, latent = 0, stride = 0, rows = 0;
    if (argv[7].dtype != SYS__KIND__VALUE_FLOAT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    for (unsigned i = 0u; i < 3u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (!nn__attention__zzprivate_dim(&argv[3], &heads) || !nn__attention__zzprivate_dim(&argv[4], &nope)
     || !nn__attention__zzprivate_dim(&argv[5], &latent) || !nn__attention__zzprivate_dim(&argv[6], &stride)
     || !nn__attention__zzprivate_dim(&argv[8], &rows))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (nope > stride || !nn__primitives__fits(rows * heads * nope, room[0]) || !nn__primitives__fits(heads * stride * latent, room[1])
     || !nn__primitives__fits(rows * heads * latent, room[2])) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__matrix__attention_absorb((uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1], heads, nope, latent,
                                     stride, (float)sys__heap_node__real(argv[7].args[0]), rows, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__matrix__attention_expand answer weights out heads width latent stride offset rows)` —
 * `nn__vector__attention_expand` for `rows` rows in one launch: row `t`'s latents `heads · latent` halves on, its
 * expanded answers `heads · width` on. */
static sys__heap_node nn_abi__matrix__attention_expand(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 9u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[3] = {0}, room[3] = {0}, heads = 0, width = 0, latent = 0, stride = 0, rows = 0;
    for (unsigned i = 0u; i < 3u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (!nn__attention__zzprivate_dim(&argv[3], &heads) || !nn__attention__zzprivate_dim(&argv[4], &width)
     || !nn__attention__zzprivate_dim(&argv[5], &latent) || !nn__attention__zzprivate_dim(&argv[6], &stride)
     || argv[7].dtype != SYS__KIND__VALUE_INT || !nn__attention__zzprivate_dim(&argv[8], &rows))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t offset = argv[7].args[0];
    if (offset > stride || width > stride - offset || !nn__primitives__fits(rows * heads * latent, room[0])
     || !nn__primitives__fits(heads * stride * latent, room[1]) || !nn__primitives__fits(rows * heads * width, room[2]))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__matrix__attention_expand((uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1], heads, width, latent,
                                     stride, offset, rows, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__matrix__copy_rows in in_stride out out_stride width rows)` — `rows` rows of `width` halves, `in_stride` halves
 * apart in `in`, written `out_stride` apart in `out`, in one launch: a part of each row of a wider record into rows of
 * its own, or a chunk's rows into the rows of a wider record. `in` and `out` do not overlap. Answers `out`. */
static sys__heap_node nn_abi__matrix__copy_rows(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t in_at = 0, in_room = 0, out_at = 0, out_room = 0, in_stride = 0, out_stride = 0, width = 0, rows = 0;
    if (!nn__primitives__room(&argv[0], &in_at, &in_room) || !nn__primitives__room(&argv[2], &out_at, &out_room)
     || !nn__attention__zzprivate_dim(&argv[1], &in_stride) || !nn__attention__zzprivate_dim(&argv[3], &out_stride)
     || !nn__attention__zzprivate_dim(&argv[4], &width) || !nn__attention__zzprivate_dim(&argv[5], &rows))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (width > in_stride || width > out_stride) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_LENGTH);
    if (!nn__primitives__fits((rows - 1ull) * in_stride + width, in_room) || !nn__primitives__fits((rows - 1ull) * out_stride + width, out_room))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const uint64_t in_end = in_at + 2ull * ((rows - 1ull) * in_stride + width), out_end = out_at + 2ull * ((rows - 1ull) * out_stride + width);
    if (in_at < out_end && out_at < in_end) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__matrix__copy((uint16_t*)(uintptr_t)out_at, out_stride, (const uint16_t*)(uintptr_t)in_at, in_stride, width, rows);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__vector__attention_softmax_sink scores sink rows length)` — each of `rows` rows of `length` scores (fp32) made weights,
 * its sum taking one more term `exp(sink[r])` (`sink` rows halves): DeepSeek-V4's attention sink. In place. */
static sys__heap_node nn_abi__vector__attention_softmax_sink(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t p_at = 0, p_room = 0, s_at = 0, s_room = 0, rows = 0, length = 0;
    if (!nn__primitives__room(&argv[0], &p_at, &p_room) || !nn__primitives__room(&argv[1], &s_at, &s_room)
     || !nn__attention__zzprivate_dim(&argv[2], &rows) || !nn__attention__zzprivate_dim(&argv[3], &length))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (!nn__primitives__fits(2ull * rows * length, p_room) || !nn__primitives__fits(rows, s_room))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_softmax_sink((float*)(uintptr_t)p_at, (const uint16_t*)(uintptr_t)s_at, rows, length);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(nn__vector__rope_angles cs position theta head_dim)` — the cosines and sines of one position into `cs`, fp32:
 * `head_dim/2` cosines then `head_dim/2` sines, which is what `nn__vector__rope_apply` reads. One call a position
 * serves every layer, as HF's rotary does once a forward. `theta` is an integer or a float — every base in
 * use is a whole number, and a program has no float literal to write one with. */
static sys__heap_node nn_abi__vector__rope_angles(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t c_at = 0, c_room = 0, head_dim = 0;
    if (argv[1].dtype != SYS__KIND__VALUE_INT
     || (argv[2].dtype != SYS__KIND__VALUE_INT && argv[2].dtype != SYS__KIND__VALUE_FLOAT)
     || !nn__primitives__room(&argv[0], &c_at, &c_room)
     || !nn__attention__zzprivate_dim(&argv[3], &head_dim)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const float theta = argv[2].dtype == SYS__KIND__VALUE_INT ? (float)argv[2].args[0]
                                                              : (float)sys__heap_node__real(argv[2].args[0]);
    if (head_dim % 2ull != 0ull || !(theta > 1.0f)
     || !nn__primitives__fits(2ull * head_dim, c_room)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__rope_angles((float*)(uintptr_t)c_at, argv[1].args[0], theta, head_dim);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(nn__vector__attention_decode query keys values scores out query_heads key_value_heads head_dimension from to)` — RETIRED
 * ONCE COMPOSABLE (→ its scores with their softmax, then its mix, the macro composing them): one query's attention over
 * positions `from` up to but not including `to` of a cache. `keys` and `values` are
 * `[position][key_value_head][head_dimension]`; query head `h` reads key-value head `h / (query_heads /
 * key_value_heads)`. `scores` is `query_heads * (to - from)` floats the two doors pass between them — each head's
 * weights, which the first writes and the second reads.
 * ⭐ THE RANGE IS WHAT LETS A SENTENCE BE A RANGE OF ONE CACHE — ⚖ *"by having a from-to method we can do
 *   the sentences without having to make it into the pages"*. A sentence is `[start, end)` of the token
 *   axis, and attending to it is attending to that range; nothing is copied or paged to make it one.
 * ⛳ AND IT COSTS THE DOORS NOTHING: the window is where `k` and `v` start, so the doors are handed the
 *   cache from row `from` and a length, exactly as for a cache that begins there. */
static sys__heap_node nn_abi__vector__attention_decode(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 10u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t q_at = 0, k_at = 0, v_at = 0, p_at = 0, o_at = 0, q_room = 0, k_room = 0, v_room = 0, p_room = 0, o_room = 0;
    uint64_t q_heads = 0, kv_heads = 0, head_dim = 0, to = 0;
    if (!nn__primitives__room(&argv[0], &q_at, &q_room)
     || !nn__primitives__room(&argv[1], &k_at, &k_room)
     || !nn__primitives__room(&argv[2], &v_at, &v_room)
     || !nn__primitives__room(&argv[3], &p_at, &p_room)
     || !nn__primitives__room(&argv[4], &o_at, &o_room)
     || !nn__attention__zzprivate_dim(&argv[5], &q_heads)
     || !nn__attention__zzprivate_dim(&argv[6], &kv_heads)
     || !nn__attention__zzprivate_dim(&argv[7], &head_dim)
     || argv[8].dtype != SYS__KIND__VALUE_INT
     || !nn__attention__zzprivate_dim(&argv[9], &to)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    /* an empty range has no softmax, so `from` must be below `to` */
    const uint64_t from = argv[8].args[0], row = kv_heads * head_dim;
    if (from >= to) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const uint64_t length = to - from, cached = to * row;
    if (q_heads % kv_heads != 0ull
     || !nn__primitives__fits(q_heads * head_dim, q_room) || !nn__primitives__fits(q_heads * head_dim, o_room)
     || !nn__primitives__fits(cached, k_room) || !nn__primitives__fits(cached, v_room)
     || !nn__primitives__fits(2ull * q_heads * length, p_room)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t skip = from * row * NN__PRIMITIVES__ELEMENT_BYTES;
    nn->nn__vector__attention_scores((float*)(uintptr_t)p_at, (const uint16_t*)(uintptr_t)q_at,
                            (const uint16_t*)(uintptr_t)(k_at + skip), q_heads, kv_heads, head_dim, length);
    nn->nn__vector__attention_mix((uint16_t*)(uintptr_t)o_at, (const float*)(uintptr_t)p_at,
                         (const uint16_t*)(uintptr_t)(v_at + skip), q_heads, kv_heads, head_dim, length, ctx->fault_word);
    return nn_abi__answer__operand(&argv[4]);
}

/* The operands the two halves of an attention share, checked as `nn__vector__attention_decode` checks its own: the cache `c` (keys
 * or values) from `from` up to but not including `to`, the scores `p` a row a query head. Answers the fault, or 0. */
static inline uint64_t nn__attention__zzprivate_half(const sys__heap_node* cache, const sys__heap_node* scores, const sys__heap_node* argv,
                                                     uint64_t* c_at, uint64_t* p_at, uint64_t* query_heads, uint64_t* key_value_heads,
                                                     uint64_t* head_dimension, uint64_t* length) {
    uint64_t c_room = 0, p_room = 0, to = 0;
    if (!nn__primitives__room(cache, c_at, &c_room) || !nn__primitives__room(scores, p_at, &p_room)
     || !nn__attention__zzprivate_dim(&argv[3], query_heads) || !nn__attention__zzprivate_dim(&argv[4], key_value_heads)
     || !nn__attention__zzprivate_dim(&argv[5], head_dimension) || argv[6].dtype != SYS__KIND__VALUE_INT
     || !nn__attention__zzprivate_dim(&argv[7], &to)) return SYS__OPCODES__FAULT_TYPE;
    const uint64_t from = argv[6].args[0], row = *key_value_heads * *head_dimension;
    if (from >= to) return NN__PRIMITIVES__FAULT_BOUNDS;                 /* an empty range has no softmax */
    *length = to - from;
    if (*query_heads % *key_value_heads != 0ull || !nn__primitives__fits(to * row, c_room)
     || !nn__primitives__fits(2ull * *query_heads * *length, p_room)) return NN__PRIMITIVES__FAULT_BOUNDS;
    *c_at += from * row * NN__PRIMITIVES__ELEMENT_BYTES;
    return 0ull;
}

/* `(nn__vector__attention_score query keys scores query_heads key_value_heads head_dimension from to)` — one query's scores
 * over positions `from` up to but not including `to` of a cache, as they are before a softmax: `query·key /
 * √head_dimension`, a row of `to − from` floats a query head. `keys` is `[position][key_value_head][head_dimension]`;
 * query head `h` reads key-value head `h / (query_heads / key_value_heads)`. The first half of `nn__vector__attention_decode`,
 * for a model that puts something of its own between the two: a program adds its bias (`nn__vector__add_fp32_fp32_fp32`), takes
 * the softmax its model takes (`nn__vector__attention_softmax_sink`) and mixes the values with `nn__vector__attention_mix`. */
static sys__heap_node nn_abi__vector__attention_score(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 8u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t q_at = 0, q_room = 0, k_at = 0, p_at = 0, q_heads = 0, kv_heads = 0, head_dim = 0, length = 0;
    if (!nn__primitives__room(&argv[0], &q_at, &q_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t fault = nn__attention__zzprivate_half(&argv[1], &argv[2], argv, &k_at, &p_at, &q_heads, &kv_heads, &head_dim, &length);
    if (fault != 0ull) return sys__engine__abi__error(fault);
    if (!nn__primitives__fits(q_heads * head_dim, q_room)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_score((float*)(uintptr_t)p_at, (const uint16_t*)(uintptr_t)q_at, (const uint16_t*)(uintptr_t)k_at,
                                    q_heads, kv_heads, head_dim, length);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__vector__attention_mix scores values out query_heads key_value_heads head_dimension from to)` — the values of positions
 * `from` up to but not including `to` weighed by each query head's row of `scores`, into `out`, `query_heads ·
 * head_dimension` halves: the second half of `nn__vector__attention_decode`. The rows are weights by then — the program's
 * softmax made them so. */
static sys__heap_node nn_abi__vector__attention_mix(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 8u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t o_at = 0, o_room = 0, v_at = 0, p_at = 0, q_heads = 0, kv_heads = 0, head_dim = 0, length = 0;
    if (!nn__primitives__room(&argv[2], &o_at, &o_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t fault = nn__attention__zzprivate_half(&argv[1], &argv[0], argv, &v_at, &p_at, &q_heads, &kv_heads, &head_dim, &length);
    if (fault != 0ull) return sys__engine__abi__error(fault);
    if (!nn__primitives__fits(q_heads * head_dim, o_room)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_mix((uint16_t*)(uintptr_t)o_at, (const float*)(uintptr_t)p_at, (const uint16_t*)(uintptr_t)v_at,
                         q_heads, kv_heads, head_dim, length, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* ── RESIDUALS — SEVERAL RANGES, ONE SOFTMAX ────────────────────────────────────────────────────────
 * ⚖ *"in the future we can add residuals"*. A sentence evicted from the middle of a conversation leaves
 * two ranges, and each is one call: `residual` over a range, `merge` to fold two residuals into one, and
 * `finish` for the answer. ▶ `gpu/kernels/kernels.cuh` for what a residual holds and why the merge is
 * exact. A residual is `q_heads * (head_dim + 2)` floats. */
static inline bool nn__attention__zzprivate_residual_room(const sys__heap_node* values, uint64_t query_heads, uint64_t head_dimension,
                                                          uint64_t* at) {
    uint64_t room = 0;
    return nn__primitives__room(values, at, &room)
        && nn__primitives__fits(2ull * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension), room);
}

/* `(nn__vector__attention_residual query keys values scores residual query_heads key_value_heads head_dimension from to)` —
 * RETIRED ONCE COMPOSABLE (→ its weights, then the residual's mix, the macro composing them): the residual of one query
 * over positions `from` up to but not including `to`, into `residual`. The operands and refusals are
 * `nn__vector__attention_decode`'s, with `residual` where that verb has `out`. */
static sys__heap_node nn_abi__vector__attention_residual(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 10u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t q_at = 0, k_at = 0, v_at = 0, p_at = 0, r_at = 0, q_room = 0, k_room = 0, v_room = 0, p_room = 0, r_room = 0;
    uint64_t q_heads = 0, kv_heads = 0, head_dim = 0, to = 0;
    if (!nn__primitives__room(&argv[0], &q_at, &q_room)
     || !nn__primitives__room(&argv[1], &k_at, &k_room)
     || !nn__primitives__room(&argv[2], &v_at, &v_room)
     || !nn__primitives__room(&argv[3], &p_at, &p_room)
     || !nn__primitives__room(&argv[4], &r_at, &r_room)
     || !nn__attention__zzprivate_dim(&argv[5], &q_heads)
     || !nn__attention__zzprivate_dim(&argv[6], &kv_heads)
     || !nn__attention__zzprivate_dim(&argv[7], &head_dim)
     || argv[8].dtype != SYS__KIND__VALUE_INT
     || !nn__attention__zzprivate_dim(&argv[9], &to)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t from = argv[8].args[0], row = kv_heads * head_dim;
    if (from >= to) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const uint64_t length = to - from, cached = to * row;
    if (q_heads % kv_heads != 0ull || !nn__primitives__fits(q_heads * head_dim, q_room)
     || !nn__primitives__fits(cached, k_room) || !nn__primitives__fits(cached, v_room)
     || !nn__primitives__fits(2ull * q_heads * length, p_room)
     || !nn__primitives__fits(2ull * q_heads * NN__ATTENTION__RESIDUAL_FLOATS(head_dim), r_room))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t skip = from * row * NN__PRIMITIVES__ELEMENT_BYTES;
    nn->nn__vector__attention_weights((float*)(uintptr_t)p_at, (float*)(uintptr_t)r_at, (const uint16_t*)(uintptr_t)q_at,
                             (const uint16_t*)(uintptr_t)(k_at + skip), q_heads, kv_heads, head_dim, length);
    nn->nn__vector__attention_residual_mix((float*)(uintptr_t)r_at, (const float*)(uintptr_t)p_at,
                                  (const uint16_t*)(uintptr_t)(v_at + skip), q_heads, kv_heads, head_dim, length);
    return nn_abi__answer__operand(&argv[4]);
}

/* `(nn__vector__attention_merge first second into query_heads head_dimension)` — two residuals as one, into `into`, which may
 * be `first` or `second`; answers `into`, so merges chain. */
static sys__heap_node nn_abi__vector__attention_merge(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t q_heads = 0, head_dim = 0, a_at = 0, b_at = 0, i_at = 0;
    if (!nn__attention__zzprivate_dim(&argv[3], &q_heads)
     || !nn__attention__zzprivate_dim(&argv[4], &head_dim)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (!nn__attention__zzprivate_residual_room(&argv[0], q_heads, head_dim, &a_at)
     || !nn__attention__zzprivate_residual_room(&argv[1], q_heads, head_dim, &b_at)
     || !nn__attention__zzprivate_residual_room(&argv[2], q_heads, head_dim, &i_at))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_merge((float*)(uintptr_t)i_at, (const float*)(uintptr_t)a_at, (const float*)(uintptr_t)b_at,
                           q_heads, head_dim);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__vector__attention_finish residual out query_heads head_dimension)` — the attention a residual stands for, as halves.
 */
static sys__heap_node nn_abi__vector__attention_finish(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t q_heads = 0, head_dim = 0, r_at = 0, o_at = 0, o_room = 0;
    if (!nn__primitives__room(&argv[1], &o_at, &o_room)
     || !nn__attention__zzprivate_dim(&argv[2], &q_heads)
     || !nn__attention__zzprivate_dim(&argv[3], &head_dim)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (!nn__attention__zzprivate_residual_room(&argv[0], q_heads, head_dim, &r_at)
     || !nn__primitives__fits(q_heads * head_dim, o_room)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_finish((uint16_t*)(uintptr_t)o_at, (const float*)(uintptr_t)r_at, q_heads, head_dim, ctx->fault_word);
    return nn_abi__answer__operand(&argv[1]);
}

/* `(nn__vector__attention_residual_tq query key_codes key_scales value_codes value_scales scores residual query_heads
 * key_value_heads head_dimension bits count)` — RETIRED ONCE COMPOSABLE (→ its weights, then the residual's mix, the
 * macro composing them): the residual of one query over `count` positions of a TurboQuant tier of the cache: key and
 * value rows `t · key_value_heads + g`, each `head_dimension` wide at `bits` a weight, both rotated as `query` is.
 * `residual` as `nn__vector__attention_residual` leaves it, so the tiers' residuals merge as any other. */
static sys__heap_node nn_abi__vector__attention_residual_tq(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 12u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[7] = {0}, room[7] = {0};
    for (unsigned i = 0u; i < 7u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t q_heads = 0, kv_heads = 0, head_dim = 0, d = 0, count = 0;
    if (!nn__attention__zzprivate_dim(&argv[7], &q_heads) || !nn__attention__zzprivate_dim(&argv[8], &kv_heads)
     || !nn__attention__zzprivate_dim(&argv[9], &head_dim) || !nn__attention__zzprivate_dim(&argv[10], &d)
     || !nn__attention__zzprivate_dim(&argv[11], &count)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if ((d != 4ull && d != 8ull) || q_heads % kv_heads != 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t rows = count * kv_heads, code_bytes = rows * nn__turboquant__row_bytes(d, head_dim);
    if (!nn__primitives__fits(q_heads * head_dim, room[0]) || code_bytes > room[1] || !nn__primitives__fits(rows, room[2])
     || code_bytes > room[3] || !nn__primitives__fits(rows, room[4]) || !nn__primitives__fits(2ull * q_heads * count, room[5])
     || !nn__primitives__fits(2ull * q_heads * NN__ATTENTION__RESIDUAL_FLOATS(head_dim), room[6]))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_weights_tq((float*)(uintptr_t)at[5], (float*)(uintptr_t)at[6], (const uint16_t*)(uintptr_t)at[0],
                                (const uint8_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[2], q_heads, kv_heads, head_dim,
                                count, d);
    nn->nn__vector__attention_residual_mix_tq((float*)(uintptr_t)at[6], (const float*)(uintptr_t)at[5], (const uint8_t*)(uintptr_t)at[3],
                                     (const uint16_t*)(uintptr_t)at[4], q_heads, kv_heads, head_dim, count, d);
    return nn_abi__answer__operand(&argv[6]);
}

/* `(nn__vector__attention_states queries states current out how_many width rows with_current epsilon)` — a few queries' mix
 * over a few states, each as wide as the model, in one launch: query `h`'s scores over `rows` states of `width` halves
 * and — `with_current` 1 — `current` normed with no weight; the scores over √width, their softmax, the states weighed
 * by it into `out`, a row a query. With `with_current` 0, `current` is any buffer, not read. Refused: no state at all,
 * or more than the door's `NN__ATTENTION__STATES_MAX`. `out` is none of the others. */
static sys__heap_node nn_abi__vector__attention_states(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 9u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t q_at = 0, q_room = 0, s_at = 0, s_room = 0, c_at = 0, c_room = 0, o_at = 0, o_room = 0;
    for (unsigned a = 4u; a < 8u; ++a)
        if (argv[a].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[8].dtype != SYS__KIND__VALUE_FLOAT
     || !nn__primitives__room(&argv[0], &q_at, &q_room) || !nn__primitives__room(&argv[1], &s_at, &s_room)
     || !nn__primitives__room(&argv[2], &c_at, &c_room) || !nn__primitives__room(&argv[3], &o_at, &o_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t queries = argv[4].args[0], width = argv[5].args[0], rows = argv[6].args[0], with_current = argv[7].args[0];
    if (queries == 0ull || queries > 4096ull || width == 0ull || width > (1ull << 24) || with_current > 1ull
     || rows + with_current == 0ull || rows + with_current > NN__ATTENTION__STATES_MAX
     || !nn__primitives__fits(queries * width, q_room) || !nn__primitives__fits(queries * width, o_room)
     || !nn__primitives__fits(rows * width, s_room) || (with_current == 1ull && !nn__primitives__fits(width, c_room))
     || o_at == q_at || o_at == s_at || (with_current == 1ull && o_at == c_at))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_states((uint16_t*)(uintptr_t)o_at, (const uint16_t*)(uintptr_t)q_at, (const uint16_t*)(uintptr_t)s_at,
                            (const uint16_t*)(uintptr_t)c_at, queries, width, rows, with_current,
                            (float)sys__heap_node__real(argv[8].args[0]), ctx->fault_word);
    return nn_abi__answer__operand(&argv[3]);
}

SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_residual_tq)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__rotate_halves)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_decode)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__rope_angles)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__rotate_adjacent_pairs)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__rotate_adjacent_pairs)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__attention_absorb)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__attention_expand)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__copy_rows)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_softmax_sink)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_score)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_mix)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_states)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_residual)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_merge)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_finish)

/* ── MULTI-HEAD LATENT ATTENTION ────────────────────────────────────────────────────────────────────────
 * The cache holds one latent a position, `latent` halves, and it is both the keys and the values: a head's key is
 * its key rows of `W` times the latent, its value its value rows times it. So a query is absorbed into the latent
 * first, `nn__vector__attention_decode` attends with every head over the latent as ONE kv head, and the answer — a latent a
 * head — is expanded by the head's value rows. `W` is `heads · stride` rows of `latent` halves: a head's key rows
 * from its first, its value rows from `offset`. */

/* `(nn__vector__attention_absorb query weights out heads nope latent stride scale)` — each head's `nope` query halves absorbed
 * into the latent: `out[h] = scale · W_hᵀ q_h`, `latent` halves a head. `scale` is a float; the attention's own
 * `1/√latent` and the model's `1/√nope` differ by it. */
static sys__heap_node nn_abi__vector__attention_absorb(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 8u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[3] = {0}, room[3] = {0}, heads = 0, nope = 0, latent = 0, stride = 0;
    if (argv[7].dtype != SYS__KIND__VALUE_FLOAT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    for (unsigned i = 0u; i < 3u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (!nn__attention__zzprivate_dim(&argv[3], &heads) || !nn__attention__zzprivate_dim(&argv[4], &nope)
     || !nn__attention__zzprivate_dim(&argv[5], &latent) || !nn__attention__zzprivate_dim(&argv[6], &stride))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (nope > stride || !nn__primitives__fits(heads * nope, room[0]) || !nn__primitives__fits(heads * stride * latent, room[1])
     || !nn__primitives__fits(heads * latent, room[2])) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_absorb((uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                            heads, nope, latent, stride, (float)sys__heap_node__real(argv[7].args[0]), ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__vector__attention_expand answer weights out heads width latent stride offset)` — each head's latent answer expanded by
 * its `width` value rows, those from row `offset` of its `stride`: `out[h] = W_h,v · o_h`, `width` halves a head. */
static sys__heap_node nn_abi__vector__attention_expand(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 8u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[3] = {0}, room[3] = {0}, heads = 0, width = 0, latent = 0, stride = 0;
    for (unsigned i = 0u; i < 3u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (!nn__attention__zzprivate_dim(&argv[3], &heads) || !nn__attention__zzprivate_dim(&argv[4], &width)
     || !nn__attention__zzprivate_dim(&argv[5], &latent) || !nn__attention__zzprivate_dim(&argv[6], &stride)
     || argv[7].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t offset = argv[7].args[0];
    if (offset > stride || width > stride - offset || !nn__primitives__fits(heads * latent, room[0])
     || !nn__primitives__fits(heads * stride * latent, room[1]) || !nn__primitives__fits(heads * width, room[2]))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_expand((uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                            heads, width, latent, stride, offset, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_absorb)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_expand)

/* ══ ⭐ A PROMPT'S ROWS THROUGH A GROUPED-QUERY ATTENTION — nn's word over a plane table (▶ `contracts/objects/attention.cuh`) ══
 * `(nn__matrix__attention_layer xs table first h1s rows)` -> `h1s`: positions `first .. first + rows`, a row of `xs` each — the
 * norm, the queries and keys in one grouped launch and the values straight into their cache rows, RoPE on the queries and
 * on the keys into theirs, every key and value of the chunk written before any query reads them, row `r` attending the
 * cache's rows `0 .. first + r` — as many rows at a time as the scores' room holds — the answers rotated and through the
 * out projection, the residual added. Each step is
 * the many-row form of the one a model's one-position program takes (Ministral's), so the two agree as those doors do.
 * The scratch starts with the two lists of pairs (each row onto itself; each row onto its position), then in halves
 * h · hrot · [q · k] · att · attr · ao. */
static sys__heap_node nn_abi__matrix__attention_layer(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t x = 0, x_room = 0, h1 = 0, h1_room = 0;
    if (!sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || argv[2].dtype != SYS__KIND__VALUE_INT || argv[4].dtype != SYS__KIND__VALUE_INT
     || !nn__primitives__room(&argv[0], &x, &x_room) || !nn__primitives__room(&argv[3], &h1, &h1_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[NN__ATTENTION__TABLE], room[NN__ATTENTION__TABLE], v[NN__ATTENTION__TABLE];
    float r[NN__ATTENTION__TABLE];
    if (!nn__primitives__table(argv[1].args[0], NN__ATTENTION__HIDDEN, NN__ATTENTION__EPS, NN__ATTENTION__TABLE, at, room, v, r))
        return sys__engine__abi__error(NN__ATTENTION__FAULT_TABLE);
    const uint64_t H = v[NN__ATTENTION__HIDDEN], qh = v[NN__ATTENTION__Q_HEADS], kvh = v[NN__ATTENTION__KV_HEADS];
    const uint64_t hd = v[NN__ATTENTION__HEAD_DIM], first = argv[2].args[0], T = argv[4].args[0];
    const uint64_t qw = qh * hd, kvw = kvh * hd, to = first + T;
    const bool rows_tq8 = v[NN__ATTENTION__D_CACHE] == 8u;
    /* the residual and the heads' widths whole blocks of 512, so a rotation over the rows is each row's; a tq8 cache's
     * heads turned whole, a power of two to 512 */
    if (H == 0u || qh == 0u || kvh == 0u || hd == 0u || hd % 2u != 0u || qh % kvh != 0u || H > (1ull << 24)
     || qh > (1ull << 12) || hd > (1ull << 12) || H % 512u != 0u || qw % 512u != 0u || first >= (1ull << 32)
     || T == 0u || T > NN__ATTENTION__ROWS_MAX || !nn__primitives__fits(T * H, x_room) || !nn__primitives__fits(T * H, h1_room)
     || (v[NN__ATTENTION__D_CACHE] != 16u && !rows_tq8) || (rows_tq8 && (hd > 512u || (hd & (hd - 1u)) != 0u)))
        return sys__engine__abi__error(NN__ATTENTION__FAULT_TABLE);
    /* the cache to the chunk's last position: halves, or a tq8 row's codes (a byte a value) and its scale a row */
    const bool cache_fits = rows_tq8
        ? to * kvw <= room[NN__ATTENTION__KEYS] && to * kvw <= room[NN__ATTENTION__VALUES]
          && nn__primitives__fits(to * kvh, room[NN__ATTENTION__KEY_SCALES]) && nn__primitives__fits(to * kvh, room[NN__ATTENTION__VALUE_SCALES])
        : nn__primitives__fits(to * kvw, room[NN__ATTENTION__KEYS]) && nn__primitives__fits(to * kvw, room[NN__ATTENTION__VALUES]);
    if (!nn__primitives__fits(H, room[NN__ATTENTION__NORM]) || !cache_fits || room[NN__ATTENTION__ANGLES_Q] / 4u < to * hd
     || room[NN__ATTENTION__ANGLES_K] / 4u < to * hd || room[NN__ATTENTION__SCORES] / 4u < qh * to
     || !nn__primitives__fits(512u, room[NN__ATTENTION__SIGNS]))
        return sys__engine__abi__error(NN__ATTENTION__FAULT_ROOM);
    /* the rows attend as many at a time as the scores' room holds — the last of them spans the most — at least one */
    const uint64_t pass = room[NN__ATTENTION__SCORES] / 4u / (qh * to) < T ? room[NN__ATTENTION__SCORES] / 4u / (qh * to) : T;
    const uint64_t pairs = at[NN__ATTENTION__SCRATCH], vpairs = pairs + 8u * NN__ATTENTION__ROWS_MAX, h = vpairs + 8u * NN__ATTENTION__ROWS_MAX;
    const uint64_t hrot = h + 2u * T * H, q = hrot + 2u * T * H, k = q + 2u * T * qw, att = k + 2u * T * kvw;
    const uint64_t attr = att + 2u * T * qw, ao = attr + 2u * T * qw;
    /* and with a tq8 cache: the chunk's values, its queries, keys and values turned a head at a time, the heads' answers
     * turned, and two residuals a row and query head — over the positions before the chunk, and over its own */
    const uint64_t rf = NN__ATTENTION__RESIDUAL_FLOATS(hd), chunk_values = ao + 2u * T * H, queries_turned = chunk_values + 2u * T * kvw;
    const uint64_t keys_turned = queries_turned + 2u * T * qw, values_turned = keys_turned + 2u * T * kvw;
    const uint64_t answers = values_turned + 2u * T * kvw, before = answers + 2u * T * qw, own = before + 4u * T * qh * rf;
    const uint64_t scratch_end = rows_tq8 ? own + 4u * T * qh * rf : ao + 2u * T * H;
    if (room[NN__ATTENTION__SCRATCH] < scratch_end - pairs) return sys__engine__abi__error(NN__ATTENTION__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    /* row j's input and output both row j; and row j's value onto the cache's row `first + j` */
    uint32_t each[2u * NN__ATTENTION__ROWS_MAX], onto[2u * NN__ATTENTION__ROWS_MAX];
    for (uint64_t j = 0u; j < T; ++j) {
        each[2u * j] = (uint32_t)j; each[2u * j + 1u] = (uint32_t)j;
        onto[2u * j] = (uint32_t)j; onto[2u * j + 1u] = (uint32_t)(first + j);
    }
    if (!sys__memory__write(ctx->family, (void*)(uintptr_t)pairs, each, (size_t)(8u * T))
     || !sys__memory__write(ctx->family, (void*)(uintptr_t)vpairs, onto, (size_t)(8u * T)))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    const uint64_t signs = at[NN__ATTENTION__SIGNS], keys = at[NN__ATTENTION__KEYS], values = at[NN__ATTENTION__VALUES];
    const uint64_t kfirst = keys + 2u * first * kvw;

    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)h, (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)at[NN__ATTENTION__NORM],
                        H, T, H, H, r[NN__ATTENTION__EPS], over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)hrot, (const uint16_t*)(uintptr_t)h, (const uint16_t*)(uintptr_t)signs, T * H, over);
    nn__expert_groups gr = {};
    gr.codes[0] = at[NN__ATTENTION__Q]; gr.luts[0] = at[NN__ATTENTION__Q_SCALES]; gr.out_rows[0] = qw;  gr.d[0] = v[NN__ATTENTION__D_Q];
    gr.codes[1] = at[NN__ATTENTION__K]; gr.luts[1] = at[NN__ATTENTION__K_SCALES]; gr.out_rows[1] = kvw; gr.d[1] = v[NN__ATTENTION__D_K];
    gr.out_at[0] = 0u; gr.out_at[1] = T * qw;
    gr.pairs[0] = gr.pairs[1] = T;
    gr.count = 2u;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16((uint16_t*)(uintptr_t)q, gr, (const uint16_t*)(uintptr_t)hrot, (const uint32_t*)(uintptr_t)pairs, H, over);
    /* the values straight into their cache rows in halves; a tq8 cache's into the chunk's, encoded at the end */
    nn->nn__expert__rows((uint16_t*)(uintptr_t)(rows_tq8 ? chunk_values : values), (const uint8_t*)(uintptr_t)at[NN__ATTENTION__V],
                       room[NN__ATTENTION__V], (const uint8_t*)(uintptr_t)at[NN__ATTENTION__V_SCALES], room[NN__ATTENTION__V_SCALES],
                       (const uint16_t*)(uintptr_t)hrot, (const uint32_t*)(uintptr_t)(rows_tq8 ? pairs : vpairs), T,
                       v[NN__ATTENTION__D_V], kvw, H, over);
    nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)q, (const uint16_t*)(uintptr_t)q, (const float*)(uintptr_t)(at[NN__ATTENTION__ANGLES_Q] + 4u * first * hd),
                     T, qh, hd, qw, hd, over);
    nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)(rows_tq8 ? k : kfirst), (const uint16_t*)(uintptr_t)k,
                     (const float*)(uintptr_t)(at[NN__ATTENTION__ANGLES_K] + 4u * first * hd), T, kvh, hd, kvw, hd, over);
    if (rows_tq8) {
        /* ⭐ OVER tq8 ROWS: the chunk's queries, keys and values turned a head at a time, as the cache's rows were — a score
         *   is a dot product, which the turn leaves as it is, and a mix of turned rows is the turned mix. Each row attends
         *   the positions before the chunk through the cache's rows (none for the first chunk) and its chunk's up to its
         *   own through the turned halves; the two residuals merged and finished, the answers turned back. */
        nn->nn__vector__hadamard_blocks((uint16_t*)(uintptr_t)queries_turned, (const uint16_t*)(uintptr_t)q, (const uint16_t*)(uintptr_t)signs, T * qw, hd, 0u, over);
        nn->nn__vector__hadamard_blocks((uint16_t*)(uintptr_t)keys_turned, (const uint16_t*)(uintptr_t)k, (const uint16_t*)(uintptr_t)signs, T * kvw, hd, 0u, over);
        nn->nn__vector__hadamard_blocks((uint16_t*)(uintptr_t)values_turned, (const uint16_t*)(uintptr_t)chunk_values, (const uint16_t*)(uintptr_t)signs, T * kvw, hd, 0u, over);
        const uint64_t key_scales = at[NN__ATTENTION__KEY_SCALES], value_scales = at[NN__ATTENTION__VALUE_SCALES];
        for (uint64_t r0 = 0u; r0 < T; r0 += pass) {
            const uint64_t n = T - r0 < pass ? T - r0 : pass, from_row = queries_turned + 2u * r0 * qw;
            if (first != 0u) {
                nn->nn__matrix__attention_weights_tq((float*)(uintptr_t)at[NN__ATTENTION__SCORES], (float*)(uintptr_t)(before + 4u * r0 * qh * rf),
                                                 (const uint16_t*)(uintptr_t)from_row, (const uint8_t*)(uintptr_t)keys,
                                                 (const uint16_t*)(uintptr_t)key_scales, qh, kvh, hd, first, 8u, n);
                nn->nn__matrix__attention_residual_mix_tq((float*)(uintptr_t)(before + 4u * r0 * qh * rf), (const float*)(uintptr_t)at[NN__ATTENTION__SCORES],
                                                      (const uint8_t*)(uintptr_t)values, (const uint16_t*)(uintptr_t)value_scales,
                                                      qh, kvh, hd, first, 8u, n);
            }
            nn->nn__matrix__attention_weights((float*)(uintptr_t)at[NN__ATTENTION__SCORES], (float*)(uintptr_t)(own + 4u * r0 * qh * rf),
                                          (const uint16_t*)(uintptr_t)from_row, (const uint16_t*)(uintptr_t)keys_turned, qh, kvh, hd, r0, n);
            nn->nn__matrix__attention_residual_mix((float*)(uintptr_t)(own + 4u * r0 * qh * rf), (const float*)(uintptr_t)at[NN__ATTENTION__SCORES],
                                               (const uint16_t*)(uintptr_t)values_turned, qh, kvh, hd, r0, n);
        }
        if (first != 0u)
            nn->nn__vector__attention_merge((float*)(uintptr_t)own, (const float*)(uintptr_t)own, (const float*)(uintptr_t)before, T * qh, hd);
        nn->nn__vector__attention_finish((uint16_t*)(uintptr_t)answers, (const float*)(uintptr_t)own, T * qh, hd, over);
        nn->nn__vector__hadamard_blocks((uint16_t*)(uintptr_t)att, (const uint16_t*)(uintptr_t)answers, (const uint16_t*)(uintptr_t)signs, T * qw, hd, 1u, over);
    }
    for (uint64_t r0 = 0u; r0 < T && !rows_tq8; r0 += pass) {
        const uint64_t n = T - r0 < pass ? T - r0 : pass;
        nn->nn__matrix__attention_causal_scores_grouped((float*)(uintptr_t)at[NN__ATTENTION__SCORES], (const uint16_t*)(uintptr_t)(q + 2u * r0 * qw),
                                               (const uint16_t*)(uintptr_t)keys, qh, kvh, hd, first + r0, n);
        nn->nn__matrix__attention_causal_softmax((float*)(uintptr_t)at[NN__ATTENTION__SCORES], qh, first + r0, n);
        nn->nn__matrix__attention_causal_mix((uint16_t*)(uintptr_t)(att + 2u * r0 * qw), (const float*)(uintptr_t)at[NN__ATTENTION__SCORES],
                                    (const uint16_t*)(uintptr_t)values, qh, kvh, hd, first + r0, n, over);
    }
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)attr, (const uint16_t*)(uintptr_t)att, (const uint16_t*)(uintptr_t)signs, T * qw, over);
    nn->nn__expert__rows((uint16_t*)(uintptr_t)ao, (const uint8_t*)(uintptr_t)at[NN__ATTENTION__O], room[NN__ATTENTION__O],
                       (const uint8_t*)(uintptr_t)at[NN__ATTENTION__O_SCALES], room[NN__ATTENTION__O_SCALES], (const uint16_t*)(uintptr_t)attr,
                       (const uint32_t*)(uintptr_t)pairs, T, v[NN__ATTENTION__D_O], H, qw, over);
    nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)h1, (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)ao, T * H, over);
    if (rows_tq8) {
        /* the chunk's keys and values, turned, encoded into their rows — after every read of the cache above */
        nn->nn__matrix__convert_tqfp16_tq((uint8_t*)(uintptr_t)(keys + first * kvw), (uint16_t*)(uintptr_t)(at[NN__ATTENTION__KEY_SCALES] + 2u * first * kvh),
                                      (const uint16_t*)(uintptr_t)keys_turned, T * kvh, hd, 8u, over);
        nn->nn__matrix__convert_tqfp16_tq((uint8_t*)(uintptr_t)(values + first * kvw), (uint16_t*)(uintptr_t)(at[NN__ATTENTION__VALUE_SCALES] + 2u * first * kvh),
                                      (const uint16_t*)(uintptr_t)values_turned, T * kvh, hd, 8u, over);
    }
    return nn_abi__answer__operand(&argv[3]);
}

SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__attention_layer)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_ATTENTION__ABI_CUH */
