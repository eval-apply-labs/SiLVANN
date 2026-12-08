#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_MLP__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_MLP__ABI_CUH
/* ══ A DENSE MLP, ITS NORM AND ITS RESIDUAL, ON THE PROGRAM'S SIDE ══════════════════════════════════════════════════
 * The half of a dense model's layer after its mixer, as one word over a plane table (▶ `contracts/objects/mlp.cuh`):
 * the norm, gate and up in one grouped launch, their SwiGLU, the activation rotated, the down with the residual added.
 * The arithmetic is the doors'; here the table is read and the operands checked. */

#include "../doors.cuh"
#include "../../contracts/objects/mlp.cuh"

/* `(nn__vector__mlp h1 table out [residual [group]])` -> `out`: `out = residual + down(swiglu(gate, up)(rmsnorm(h1)))`, the
 * residual `h1` when none is named. ⭐ With a tensor-parallel `group` (`contracts/objects/partials.cuh`) this card's
 * product is a partial, and `out` is the group's reduce of every card's: the residual added once, on rank 0. */
static sys__heap_node nn_abi__vector__mlp(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u && argc != 4u && argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argc == 5u && argv[4].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t h1 = 0, h1_room = 0, out = 0, out_room = 0, res = 0, res_room = 0;
    if (!sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || !nn__primitives__room(&argv[0], &h1, &h1_room) || !nn__primitives__room(&argv[2], &out, &out_room)
     || !nn__primitives__room(&argv[argc >= 4u ? 3u : 0u], &res, &res_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[NN__MLP__TABLE], room[NN__MLP__TABLE], v[NN__MLP__TABLE];
    float r[NN__MLP__TABLE];
    if (!nn__primitives__table(argv[1].args[0], NN__MLP__HIDDEN, NN__MLP__EPS, NN__MLP__TABLE, at, room, v, r))
        return sys__engine__abi__error(NN__MLP__FAULT_TABLE);
    const uint64_t H = v[NN__MLP__HIDDEN], I = v[NN__MLP__INTER];
    /* a matrix at 16 bits (unrotated) is read by the rows form; this one rotates its input for every matrix */
    if (v[NN__MLP__D_GATE] == 16u || v[NN__MLP__D_UP] == 16u || v[NN__MLP__D_DOWN] == 16u)
        return sys__engine__abi__error(NN__MLP__FAULT_TABLE);
    if (H == 0u || I == 0u || H > (1ull << 24) || I > (1ull << 24)
     || !nn__primitives__fits(H, h1_room) || !nn__primitives__fits(H, out_room) || !nn__primitives__fits(H, res_room)
     || !nn__primitives__fits(H, room[NN__MLP__NORM]) || !nn__primitives__fits(1u, room[NN__MLP__ONE]))
        return sys__engine__abi__error(NN__MLP__FAULT_TABLE);
    /* scratch, in halves: h · hrot · [gate · up] · act · actr */
    if (!nn__primitives__fits(2u * H + 4u * I, room[NN__MLP__SCRATCH])) return sys__engine__abi__error(NN__MLP__FAULT_ROOM);
    const uint64_t h = at[NN__MLP__SCRATCH], hrot = h + 2u * H, gu = hrot + 2u * H, act = gu + 2u * 2u * I, actr = act + 2u * I;
    const uint64_t signs = at[NN__MLP__SIGNS];
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;

    const bool rotated = nn__primitives__table_flag(argv[1].args[0], NN__MLP__RESIDUAL_ROTATED);
    nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)h, (const uint16_t*)(uintptr_t)h1, (const uint16_t*)(uintptr_t)at[NN__MLP__NORM], H, r[NN__MLP__EPS], over);
    if (!rotated) nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)hrot, (const uint16_t*)(uintptr_t)h, (const uint16_t*)(uintptr_t)signs, H, over);
    nn__matrix_groups g = {};
    g.codes[0] = at[NN__MLP__GATE]; g.luts[0] = at[NN__MLP__GATE_SCALES]; g.rows[0] = I; g.d[0] = v[NN__MLP__D_GATE]; g.out_at[0] = 0u;
    g.codes[1] = at[NN__MLP__UP];   g.luts[1] = at[NN__MLP__UP_SCALES];   g.rows[1] = I; g.d[1] = v[NN__MLP__D_UP];   g.out_at[1] = I;
    g.count = 2u;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu, g, (const uint16_t*)(uintptr_t)(rotated ? h : hrot), H, over);
    nn->nn__matrix__silu_multiply((uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)gu, 1u, I, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)signs, I, over);
    nn__matrix_groups dn = {};
    dn.codes[0] = at[NN__MLP__DOWN]; dn.luts[0] = at[NN__MLP__DOWN_SCALES]; dn.rows[0] = H; dn.d[0] = v[NN__MLP__D_DOWN];
    dn.out_at[0] = 0u; dn.count = 1u;
    if (argc == 5u) {
        /* the partial lands where the norm's answer was, onto zeros where its rotation was — nothing reads either any more.
         * ⛳ THE SUM FORM, NOT `nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16`: a family's long-row kernel is the sum's (`MEASURED` 2026-10-16 on
         *   gtasanandrea, the 27B on two MI50s: the plain form fell back to nn's body at 8,704 columns, 426 us a call
         *   against the sum form's ~55, 27 ms of a 48 ms token). */
        nn->nn__vector__zero((uint16_t*)(uintptr_t)hrot, H);
        nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16((uint16_t*)(uintptr_t)h, dn, (const uint16_t*)(uintptr_t)actr,
                                          (const uint16_t*)(uintptr_t)at[NN__MLP__ONE], (const uint16_t*)(uintptr_t)hrot, H, I, over);
        const uint64_t fault = nn__partials__reduce_onto(ctx, nn, argv[4].args[0], h, out, H, res);
        if (fault != 0u) return sys__engine__abi__error(fault);
        return nn_abi__answer__operand(&argv[2]);
    }
    nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16((uint16_t*)(uintptr_t)out, dn, (const uint16_t*)(uintptr_t)actr,
                                      (const uint16_t*)(uintptr_t)at[NN__MLP__ONE], (const uint16_t*)(uintptr_t)res, H, I, over);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__matrix__mlp h1 table out rows [group])` -> `out`: `out = h1 + mlp(rmsnorm(h1))` for `rows` rows, each row's output
 * where its input is. Gate and up of every row in one grouped launch, their SwiGLU, the rotation, the down rows, the
 * residual. The scratch starts with the rows' pairs (▶ `NN__MLP__ROWS_MAX`). ⭐ With a tensor-parallel `group` the down
 * rows are this card's partials, and `out` the group's reduce of every card's, the residual added once, on rank 0. */
static sys__heap_node nn_abi__matrix__mlp(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u && argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argc == 5u && argv[4].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t x = 0, x_room = 0, out = 0, out_room = 0;
    if (!sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || argv[3].dtype != SYS__KIND__VALUE_INT
     || !nn__primitives__room(&argv[0], &x, &x_room) || !nn__primitives__room(&argv[2], &out, &out_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[NN__MLP__TABLE], room[NN__MLP__TABLE], v[NN__MLP__TABLE];
    float r[NN__MLP__TABLE];
    if (!nn__primitives__table(argv[1].args[0], NN__MLP__HIDDEN, NN__MLP__EPS, NN__MLP__TABLE, at, room, v, r))
        return sys__engine__abi__error(NN__MLP__FAULT_TABLE);
    const uint64_t H = v[NN__MLP__HIDDEN], I = v[NN__MLP__INTER], T = argv[3].args[0];
    if (H == 0u || I == 0u || H > (1ull << 24) || I > (1ull << 24) || T == 0u || T > NN__MLP__ROWS_MAX
     || !nn__primitives__fits(T * H, x_room) || !nn__primitives__fits(T * H, out_room) || !nn__primitives__fits(H, room[NN__MLP__NORM]))
        return sys__engine__abi__error(NN__MLP__FAULT_TABLE);
    /* scratch: the pairs, then in halves h · hrot · [gates · ups] · act · actr · ao */
    const uint64_t pairs = at[NN__MLP__SCRATCH], h = pairs + 8u * NN__MLP__ROWS_MAX, hrot = h + 2u * T * H;
    const uint64_t gu = hrot + 2u * T * H, act = gu + 2u * 2u * T * I, actr = act + 2u * T * I, ao = actr + 2u * T * I;
    if (room[NN__MLP__SCRATCH] < ao + 2u * T * H - pairs) return sys__engine__abi__error(NN__MLP__FAULT_ROOM);
    const uint64_t signs = at[NN__MLP__SIGNS];
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    /* each row its own pair: row j's input and output both row j */
    uint32_t each[2u * NN__MLP__ROWS_MAX];
    for (uint64_t j = 0u; j < T; ++j) { each[2u * j] = (uint32_t)j; each[2u * j + 1u] = (uint32_t)j; }
    if (!sys__memory__write(ctx->family, (void*)(uintptr_t)pairs, each, (size_t)(8u * T)))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;

    const bool rotated = nn__primitives__table_flag(argv[1].args[0], NN__MLP__RESIDUAL_ROTATED);
    /* ⭐ A MATRIX AT 16 BITS IS AS THE MODEL HAS IT, NOT ROTATED: it multiplies the rows as they are. Gate and up share one
     *   launch, so one width; a pack whose residual stays rotated has no such matrix */
    const bool exact = v[NN__MLP__D_GATE] == 16u, exact_down = v[NN__MLP__D_DOWN] == 16u;
    if (exact != (v[NN__MLP__D_UP] == 16u) || (rotated && (exact || exact_down))) return sys__engine__abi__error(NN__MLP__FAULT_TABLE);
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(rotated ? hrot : h), (const uint16_t*)(uintptr_t)x,
                        (const uint16_t*)(uintptr_t)at[NN__MLP__NORM], H, T, H, H, r[NN__MLP__EPS], over);
    if (!rotated && !exact) nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)hrot, (const uint16_t*)(uintptr_t)h, (const uint16_t*)(uintptr_t)signs, T * H, over);
    nn__expert_groups gr = {};
    gr.codes[0] = at[NN__MLP__GATE]; gr.luts[0] = at[NN__MLP__GATE_SCALES]; gr.out_rows[0] = I; gr.d[0] = v[NN__MLP__D_GATE];
    gr.codes[1] = at[NN__MLP__UP];   gr.luts[1] = at[NN__MLP__UP_SCALES];   gr.out_rows[1] = I; gr.d[1] = v[NN__MLP__D_UP];
    gr.out_at[0] = 0u; gr.out_at[1] = T * I;
    gr.pairs[0] = gr.pairs[1] = T;
    gr.count = 2u;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu, gr, (const uint16_t*)(uintptr_t)(exact ? h : hrot), (const uint32_t*)(uintptr_t)pairs, H, over);
    nn->nn__vector__silu_multiply((uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)gu, (const uint16_t*)(uintptr_t)(gu + 2u * T * I), T * I, over);
    if (!exact_down)
        nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)signs, T * I, over);
    nn->nn__expert__rows((uint16_t*)(uintptr_t)ao, (const uint8_t*)(uintptr_t)at[NN__MLP__DOWN], room[NN__MLP__DOWN],
                       (const uint8_t*)(uintptr_t)at[NN__MLP__DOWN_SCALES], room[NN__MLP__DOWN_SCALES],
                       (const uint16_t*)(uintptr_t)(exact_down ? act : actr),
                       (const uint32_t*)(uintptr_t)pairs, T, v[NN__MLP__D_DOWN], H, I, over);
    if (argc == 5u) {
        const uint64_t fault = nn__partials__reduce_onto(ctx, nn, argv[4].args[0], ao, out, T * H, x);
        return fault != 0u ? sys__engine__abi__error(fault) : nn_abi__answer__operand(&argv[2]);
    }
    nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)out, (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)ao, T * H, over);
    return nn_abi__answer__operand(&argv[2]);
}

SYS__ENGINE__ABI__ENTRY(nn_abi__vector__mlp)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__mlp)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_MLP__ABI_CUH */
