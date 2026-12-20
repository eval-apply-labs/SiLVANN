#ifndef SILVANN__PACKAGES_AI_QWEN_3_CPU_OPCODES_MOE__ABI_CUH
#define SILVANN__PACKAGES_AI_QWEN_3_CPU_OPCODES_MOE__ABI_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "../../../nn/cpu/doors.cuh"            /* nn's doors, launched on the worker's silicon */
#include "../../../nn/cpu/expert__header.cuh"   /* where a routed expert's slot is */
#include "../../../nn/cpu/routed__header.cuh"   /* the routed experts, as nn runs them */
#include "../../contracts/objects/moe.cuh"      /* the plane tables' places and these verbs' faults */
#include "../../contracts/objects/mixer.cuh"    /* the norms' epsilon */
#include "../table.cuh"                          /* reading a table */
#include <stdlib.h>                              /* a chunk's picks, inverted on the host: malloc, free */

/* ══ ⭐⭐ THE SPARSE MoE BLOCK AS ONE VERB ═════════════════════════════════════════════════════════════════
 * `(ai_qwen_3__moe h1 planes out)` — `out = h1 + MoE(h1)`, the layer's second residual included (⚖ ruled).
 * `planes` is the layer's plane table (`contracts/objects/moe.cuh`); `out` may be `h1`.
 *
 * Nine launches of nn's doors, where the verbs a program writes for the same block make sixty-two:
 *   rmsnorm · the router's gemv · top_k — the host WAITS here and reads the picks · the rotation of the
 *   normed input · every gate_up in one grouped gemv (the routed experts', the shared expert's gate and up,
 *   its gate logit) · every swiglu in one · every activation's rotation in one · the shared gate's sigmoid,
 *   into the weights beside the router's · every down in one grouped gemv, weighted, onto `h1`.
 * ⛳ THE WAIT FOR THE PICKS IS THE ONE PLACE THE HOST MUST SEE THE CARD'S ANSWER: which experts, and so
 *   which slots. In a disjoint setup it is also where the activation would leave for the experts' device.
 * ⛳ The arithmetic is nn's, door for door; what changes from the verbs a program writes is only where a
 *   half is rounded between them. */

/* ⭐ THE SHARED EXPERT'S MASK, when the table carries one at `first`: for each of `n` rows, `out_t += r · w_t (v · x_t)`,
 * `x_t` its rotated activation and `w_t` its gate, each `stride` halves after the last row's. 0, or the fault. */
static uint64_t ai_qwen_3__moe__zzprivate_mask_shared(const nn__dispatcher* nn, unsigned int* over, uint64_t table, unsigned first,
                                                      uint64_t out, uint64_t x, uint64_t w, uint64_t n, uint64_t stride,
                                                      uint64_t H, uint64_t I) {
    uint64_t mk[3], mroom[3];
    bool present = false;
    if (!ai_qwen_3__table__zzpackage_mask(table, first, mk, mroom, &present)) return AI_QWEN_3__MOE__FAULT_TABLE;
    if (!present) return 0u;
    if (!nn__primitives__fits(H, mroom[0]) || !nn__primitives__fits(I, mroom[1]) || mroom[2] < 4u * n) return AI_QWEN_3__MOE__FAULT_TABLE;
    nn->nn__vector__rank_1_dots((float*)(uintptr_t)mk[2], (const uint16_t*)(uintptr_t)mk[1], 0, (const uint16_t*)(uintptr_t)x,
                      (const uint16_t*)(uintptr_t)w, 0, n, I, stride, stride);
    nn->nn__matrix__rank_1_add((uint16_t*)(uintptr_t)out, (const uint16_t*)(uintptr_t)mk[0], (const float*)(uintptr_t)mk[2], n, 1u, H, H, over);
    return 0u;
}

/* ⭐ A POSITION'S DOWNS IN ASCENDING EXPERT INDEX (NN-290, ⚖ 2026-12-18, as nn's routed path lays them): `order[k]` the
 * pick whose expert is the `k`th smallest of the `K` in `ids`, and `place[j]` pick `j`'s `k` — where its gate-and-up,
 * its activation and its down go, so the grouped sum reads each pick's activation at its own group. */
static void ai_qwen_3__moe__zzprivate_ascending(const uint64_t* ids, uint64_t K, uint64_t* order, uint64_t* place) {
    for (uint64_t j = 0u; j < K; ++j) {
        uint64_t k = j;
        while (k > 0u && ids[order[k - 1u]] > ids[j]) { order[k] = order[k - 1u]; --k; }
        order[k] = j;
    }
    for (uint64_t k = 0u; k < K; ++k) place[order[k]] = k;
}

static sys__heap_node ai_qwen_3__moe__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t h1_at = 0, h1_room = 0, out_at = 0, out_room = 0;
    if (!sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || !nn__primitives__room(&argv[0], &h1_at, &h1_room) || !nn__primitives__room(&argv[2], &out_at, &out_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t table = argv[1].args[0];
    uint64_t at[AI_QWEN_3__MOE__TABLE], room[AI_QWEN_3__MOE__TABLE], v[AI_QWEN_3__MOE__TABLE];
    if (!ai_qwen_3__table__zzpackage_read(table, AI_QWEN_3__MOE__LAYER, AI_QWEN_3__MOE__TABLE, at, room, v))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const uint64_t H = v[AI_QWEN_3__MOE__HIDDEN], I = v[AI_QWEN_3__MOE__INTER], E = v[AI_QWEN_3__MOE__EXPERTS];
    const uint64_t K = v[AI_QWEN_3__MOE__TOP_K], layer = v[AI_QWEN_3__MOE__LAYER], type = v[AI_QWEN_3__MOE__EXPERT_TYPE];
    /* K routed + the shared gate, up and logit are one table of groups; K routed + the shared down another */
    if (H == 0u || I == 0u || E == 0u || K == 0u || K > E || K > AI_QWEN_3__TOP_K_MAX || K + 3u > NN__MATRIX_GROUPS__MAX
     || H > (1ull << 24) || I > (1ull << 24) || E > (1ull << 24)
     || !nn__primitives__fits(H, h1_room) || !nn__primitives__fits(H, out_room) || !nn__primitives__fits(H, room[AI_QWEN_3__MOE__NORM]))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);

    /* the scratch, cut in halves: hm · hmrot · logits · weights · gate_ups · activations · rotated ones
     * ⛳ every cut on 8 halves, so each part starts on 16 bytes: a family's grouped kernels read `x` 16 bytes at a time and
     *   take a call whose `x` is not so aligned to nn's generic body. `MEASURED` on the 35B: the gate_ups' 2 halves for the
     *   shared logit left the rotated activations 4 bytes off, and every routed down ran the generic body, 186 us a layer. */
    const uint64_t n_hm = (H + 7u) / 8u * 8u, n_logits = (E + 7u) / 8u * 8u, n_w = 16u;
    const uint64_t n_gu = (K + 1u) * 2u * I + 8u, n_act = ((K + 1u) * I + 7u) / 8u * 8u;
    const uint64_t need = 2u * n_hm + n_logits + n_w + n_gu + 2u * n_act;
    if (!nn__primitives__fits(need, room[AI_QWEN_3__MOE__SCRATCH])) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_ROOM);
    /* ⛳ CARD ADDRESSES STAY NUMBERS HERE and become pointers only as a door's arguments: nothing on this side
     *   reads them. */
    const uint64_t hm = at[AI_QWEN_3__MOE__SCRATCH], hmrot = hm + 2u * n_hm, logits = hmrot + 2u * n_hm;
    const uint64_t w = logits + 2u * n_logits, gu = w + 2u * n_w, act = gu + 2u * n_gu, actr = act + 2u * n_act;
    const uint64_t signs = at[AI_QWEN_3__MOE__SIGNS];
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;

    /* ① the norm and the router, ② its eight — into a node array made here, which the host then reads. With the
     *   residual rotated the normed input is already what every gate_up reads, so it lands where the rotation would */
    const bool rotated = ai_qwen_3__table__zzpackage_flag(table, AI_QWEN_3__MOE__RESIDUAL_ROTATED);
    const uint64_t normed = rotated ? hmrot : hm;
    if (rotated) nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)normed, (const uint16_t*)(uintptr_t)h1_at, (const uint16_t*)(uintptr_t)at[AI_QWEN_3__MOE__NORM], H, AI_QWEN_3__RMS_NORM_EPS, over);
    else nn->nn__vector__rmsnorm_hadamard_rotate((uint16_t*)(uintptr_t)hmrot, (uint16_t*)(uintptr_t)hm, (const uint16_t*)(uintptr_t)h1_at,       /* ③ with ① */
                               (const uint16_t*)(uintptr_t)at[AI_QWEN_3__MOE__NORM], (const uint16_t*)(uintptr_t)signs, H, AI_QWEN_3__RMS_NORM_EPS, over);
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)logits, (const uint8_t*)(uintptr_t)at[AI_QWEN_3__MOE__ROUTER], room[AI_QWEN_3__MOE__ROUTER],
                           (const uint8_t*)(uintptr_t)at[AI_QWEN_3__MOE__ROUTER_LUT], room[AI_QWEN_3__MOE__ROUTER_LUT],
                           (const uint16_t*)(uintptr_t)normed, v[AI_QWEN_3__MOE__ROUTER_D], E, H, over);
    const uint64_t picks = sys__node_array__create(K);
    if (picks == 0ull) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_ROOM);
    uint64_t chosen[AI_QWEN_3__TOP_K_MAX], order[AI_QWEN_3__TOP_K_MAX], place[AI_QWEN_3__TOP_K_MAX];
    uint32_t ids[AI_QWEN_3__TOP_K_MAX], weight_at[AI_QWEN_3__TOP_K_MAX];
    const uint64_t landed = nn__routed__top_k(ctx, nn, picks, w, logits, 0u, 1.0f, E, K, chosen);
    (void)sys__heap_object__release(picks);
    if (landed != 0u) return sys__engine__abi__error(landed);
    for (uint64_t j = 0u; j < K; ++j) if (chosen[j] >= E) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_EXPERT);
    ai_qwen_3__moe__zzprivate_ascending(chosen, K, order, place);

    /* ③ the normed input rotated once, for every gate_up — by ①'s door, with the norm; ④ every gate_up in one launch,
     *   each pick's at its place */
    nn__matrix_groups up = {};
    for (uint64_t j = 0u; j < K; ++j) {
        sys__heap_node me;
        if (chosen[j] >= E || !nn__expert__slot(layer, type, chosen[j], &me) || me.args[NN__EXPERT__SLOT_AT] == 0ull
         || me.args[NN__EXPERT__SLOT_TYPE] != type) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_EXPERT);
        const uint64_t slot = me.args[NN__EXPERT__SLOT_AT];
        up.codes[j] = slot;
        up.luts[j] = slot + v[AI_QWEN_3__MOE__EXPERT_UP_LUT];
        up.rows[j] = 2u * I; up.d[j] = v[AI_QWEN_3__MOE__EXPERT_D]; up.out_at[j] = place[j] * 2u * I;
        ids[place[j]] = (uint32_t)chosen[j];
        weight_at[place[j]] = (uint32_t)j;
        chosen[j] = slot;                              /* from here on, the slot: the downs need it too */
    }
    const uint64_t sd = v[AI_QWEN_3__MOE__SHARED_D];
    up.codes[K] = at[AI_QWEN_3__MOE__SHARED_GATE];      up.luts[K] = at[AI_QWEN_3__MOE__SHARED_GATE_LUT];
    up.rows[K] = I; up.d[K] = sd; up.out_at[K] = K * 2u * I;
    up.codes[K + 1u] = at[AI_QWEN_3__MOE__SHARED_UP];   up.luts[K + 1u] = at[AI_QWEN_3__MOE__SHARED_UP_LUT];
    up.rows[K + 1u] = I; up.d[K + 1u] = sd; up.out_at[K + 1u] = K * 2u * I + I;
    up.codes[K + 2u] = at[AI_QWEN_3__MOE__SHARED_LOGIT]; up.luts[K + 2u] = at[AI_QWEN_3__MOE__SHARED_LOGIT_LUT];
    up.rows[K + 2u] = 1u; up.d[K + 2u] = sd; up.out_at[K + 2u] = (K + 1u) * 2u * I;
    up.count = K + 3u;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu, up, (const uint16_t*)(uintptr_t)hmrot, H, over);

    /* ⑤ every swiglu, ⑥ every activation rotated, ⑦ the shared gate's sigmoid beside the router's weights */
    nn->nn__matrix__silu_multiply((uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)gu, K + 1u, I, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)signs, (K + 1u) * I, over);
    nn->nn__vector__sigmoid_fp16_fp16((uint16_t*)(uintptr_t)(w + 2u * K), (const uint16_t*)(uintptr_t)(gu + 2u * (K + 1u) * 2u * I), 1u, over);

    /* ⑧ every down in one launch, weighted, onto h1 — the picks in ascending expert index, the shared expert last */
    nn__matrix_groups down = {};
    for (uint64_t k = 0u; k < K; ++k) {
        const uint64_t j = order[k];
        down.codes[k] = chosen[j] + v[AI_QWEN_3__MOE__EXPERT_DOWN];
        down.luts[k] = chosen[j] + v[AI_QWEN_3__MOE__EXPERT_DOWN_LUT];
        down.rows[k] = H; down.d[k] = v[AI_QWEN_3__MOE__EXPERT_D]; down.out_at[k] = j;   /* its weight, the router's `j`th */
    }
    down.codes[K] = at[AI_QWEN_3__MOE__SHARED_DOWN]; down.luts[K] = at[AI_QWEN_3__MOE__SHARED_DOWN_LUT];
    down.rows[K] = H; down.d[K] = sd; down.out_at[K] = K;
    down.count = K + 1u;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16((uint16_t*)(uintptr_t)out_at, down, (const uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)w,
                                      (const uint16_t*)(uintptr_t)h1_at, H, I, over);
    /* ⑨ the masks, when the table carries them: the routed experts' (one `r`, a `v` each), then the shared expert's — the
     *   picks at their places, each its expert and its weight's place (laid in the router's logits, read already) */
    uint64_t mk[3], mroom[3];
    bool masked = false;
    if (!ai_qwen_3__table__zzpackage_mask(table, AI_QWEN_3__MOE__MASK, mk, mroom, &masked)) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    if (masked) {
        if (!nn__primitives__fits(H, mroom[0]) || !nn__primitives__fits(E * I, mroom[1]) || mroom[2] < 8u * K || 2u * n_logits < 4u * K)
            return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
        if (!sys__memory__write(ctx->family, (void*)(uintptr_t)mk[2], ids, 4u * K)
         || !sys__memory__write(ctx->family, (void*)(uintptr_t)logits, weight_at, 4u * K)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
        nn->nn__vector__rank_1_dots((float*)(uintptr_t)(mk[2] + 4u * K), (const uint16_t*)(uintptr_t)mk[1], (const uint32_t*)(uintptr_t)mk[2],
                          (const uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)w, (const uint32_t*)(uintptr_t)logits, K, I, I, 1u);
        nn->nn__matrix__rank_1_add((uint16_t*)(uintptr_t)out_at, (const uint16_t*)(uintptr_t)mk[0], (const float*)(uintptr_t)(mk[2] + 4u * K),
                         1u, K, H, 0u, over);
    }
    const uint64_t f = ai_qwen_3__moe__zzprivate_mask_shared(nn, over, table, AI_QWEN_3__MOE__SHARED_MASK, out_at, actr + 2u * K * I,
                                                             w + 2u * K, 1u, 0u, H, I);
    if (f != 0u) return sys__engine__abi__error(f);
    return nn_abi__answer__operand(&argv[2]);
}

SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__moe__zzabi_adapter, ai_qwen_3__moe__zzabi_apply)

/* `(ai_qwen_3__moe_n h1s planes outs n)` -> `outs`: `ai_qwen_3__moe` for `n` positions (1 … 4), their rows `HIDDEN` apart — a
 * draft's check. ⭐ EACH ROW IS THE ONE-POSITION VERB'S TO THE BIT, in fewer launches and ONE wait: the norm over every row,
 *   each row's router and top k, then one read of every row's picks; the rotation, the swiglus, the activations' rotation
 *   and the shared gate's sigmoid over every row at once; each row's gate_ups and downs as the one-position verb groups
 *   them (its own experts). A table with a mask is refused (a draft's check has none). */
static sys__heap_node ai_qwen_3__moe_n__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t h1_at = 0, h1_room = 0, out_at = 0, out_room = 0;
    if (!sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0]) || argv[3].dtype != SYS__KIND__VALUE_INT
     || !nn__primitives__room(&argv[0], &h1_at, &h1_room) || !nn__primitives__room(&argv[2], &out_at, &out_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t table = argv[1].args[0], T = argv[3].args[0];
    uint64_t at[AI_QWEN_3__MOE__TABLE], room[AI_QWEN_3__MOE__TABLE], v[AI_QWEN_3__MOE__TABLE];
    if (!ai_qwen_3__table__zzpackage_read(table, AI_QWEN_3__MOE__LAYER, AI_QWEN_3__MOE__TABLE, at, room, v))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const uint64_t H = v[AI_QWEN_3__MOE__HIDDEN], I = v[AI_QWEN_3__MOE__INTER], E = v[AI_QWEN_3__MOE__EXPERTS];
    const uint64_t K = v[AI_QWEN_3__MOE__TOP_K], layer = v[AI_QWEN_3__MOE__LAYER], type = v[AI_QWEN_3__MOE__EXPERT_TYPE];
    if (H == 0u || I == 0u || E == 0u || K == 0u || K > E || K > AI_QWEN_3__TOP_K_MAX || K + 3u > NN__MATRIX_GROUPS__MAX
     || H > (1ull << 24) || I > (1ull << 24) || E > (1ull << 24) || I % 8u != 0u || T == 0u || T > 4u
     || !nn__primitives__fits(T * H, h1_room) || !nn__primitives__fits(T * H, out_room) || !nn__primitives__fits(H, room[AI_QWEN_3__MOE__NORM]))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    uint64_t mk[3], mroom[3];
    bool masked = false, shared_masked = false;
    if (!ai_qwen_3__table__zzpackage_mask(table, AI_QWEN_3__MOE__MASK, mk, mroom, &masked)
     || !ai_qwen_3__table__zzpackage_mask(table, AI_QWEN_3__MOE__SHARED_MASK, mk, mroom, &shared_masked) || masked || shared_masked)
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    /* the scratch, in halves, `T` rows each: hm · hmrot · logits · weights · gate_ups (each row's K + 1 pairs together) ·
     * the shared logits (8 a row) · activations · rotated ones · the picks' landing (4 halves a pick). Every cut on 8 halves */
    const uint64_t n_hm = (H + 7u) / 8u * 8u, n_logits = (E + 7u) / 8u * 8u, n_w = 16u, n_gu = (K + 1u) * 2u * I, n_act = (K + 1u) * I;
    const uint64_t need = T * (2u * n_hm + n_logits + n_w + n_gu + 8u + 2u * n_act + 4u * K);
    if (!nn__primitives__fits(need, room[AI_QWEN_3__MOE__SCRATCH])) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_ROOM);
    const uint64_t hm = at[AI_QWEN_3__MOE__SCRATCH], hmrot = hm + 2u * T * n_hm, logits = hmrot + 2u * T * n_hm;
    const uint64_t w = logits + 2u * T * n_logits, gu = w + 2u * T * n_w, lg = gu + 2u * T * n_gu, act = lg + 2u * T * 8u;
    const uint64_t actr = act + 2u * T * n_act, landing = actr + 2u * T * n_act;
    const uint64_t signs = at[AI_QWEN_3__MOE__SIGNS], sd = v[AI_QWEN_3__MOE__SHARED_D];
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;

    const bool rotated = ai_qwen_3__table__zzpackage_flag(table, AI_QWEN_3__MOE__RESIDUAL_ROTATED);
    const uint64_t normed = rotated ? hmrot : hm;
    const bool each = !rotated && H % NN__HADAMARD__WHOLE_BELOW == 0u;     /* each row normed and rotated in one door */
    for (uint64_t r = 0u; r < T; ++r) {
        if (each) nn->nn__vector__rmsnorm_hadamard_rotate((uint16_t*)(uintptr_t)(hmrot + 2u * r * n_hm), (uint16_t*)(uintptr_t)(hm + 2u * r * n_hm),
                                        (const uint16_t*)(uintptr_t)(h1_at + 2u * r * H), (const uint16_t*)(uintptr_t)at[AI_QWEN_3__MOE__NORM],
                                        (const uint16_t*)(uintptr_t)signs, H, AI_QWEN_3__RMS_NORM_EPS, over);
        else nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(normed + 2u * r * n_hm), (const uint16_t*)(uintptr_t)(h1_at + 2u * r * H),
                            (const uint16_t*)(uintptr_t)at[AI_QWEN_3__MOE__NORM], H, AI_QWEN_3__RMS_NORM_EPS, over);
    }
    for (uint64_t r = 0u; r < T; ++r)
        nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(logits + 2u * r * n_logits), (const uint8_t*)(uintptr_t)at[AI_QWEN_3__MOE__ROUTER],
                               room[AI_QWEN_3__MOE__ROUTER], (const uint8_t*)(uintptr_t)at[AI_QWEN_3__MOE__ROUTER_LUT],
                               room[AI_QWEN_3__MOE__ROUTER_LUT], (const uint16_t*)(uintptr_t)(normed + 2u * r * n_hm),
                               v[AI_QWEN_3__MOE__ROUTER_D], E, H, over);
    /* every row's picks, one wait: each row's top k into the landing, its weights at `w + r·n_w` */
    uint64_t chosen[4u * AI_QWEN_3__TOP_K_MAX];
    for (uint64_t r = 0u; r < T; ++r)
        nn->nn__vector__top_k((uint64_t*)(uintptr_t)(landing + 8u * r * K), 1ull, (uint16_t*)(uintptr_t)(w + 2u * r * n_w),
                            (const uint16_t*)(uintptr_t)(logits + 2u * r * n_logits), E, K);
    if (!sys__memory__read(ctx->family, chosen, (const void*)(uintptr_t)landing, (size_t)(8u * T * K)))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);

    if (!rotated && !each) nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)hmrot, (const uint16_t*)(uintptr_t)hm, (const uint16_t*)(uintptr_t)signs, T * n_hm, over);
    /* each row's gate_ups: its experts, each at its place (▶ `ai_qwen_3__moe__zzprivate_ascending`), and the shared gate
     *   and up into its K + 1 pairs, the shared logit into `lg` */
    uint64_t order[4u * AI_QWEN_3__TOP_K_MAX], place[AI_QWEN_3__TOP_K_MAX];
    for (uint64_t r = 0u; r < T; ++r) {
        nn__matrix_groups up = {};
        const uint64_t gu_r = gu + 2u * r * n_gu;
        for (uint64_t j = 0u; j < K; ++j) if (chosen[r * K + j] >= E) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_EXPERT);
        ai_qwen_3__moe__zzprivate_ascending(chosen + r * K, K, order + r * K, place);
        for (uint64_t j = 0u; j < K; ++j) {
            sys__heap_node me;
            const uint64_t e = chosen[r * K + j];
            if (e >= E || !nn__expert__slot(layer, type, e, &me) || me.args[NN__EXPERT__SLOT_AT] == 0ull
             || me.args[NN__EXPERT__SLOT_TYPE] != type) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_EXPERT);
            const uint64_t slot = me.args[NN__EXPERT__SLOT_AT];
            up.codes[j] = slot; up.luts[j] = slot + v[AI_QWEN_3__MOE__EXPERT_UP_LUT];
            up.rows[j] = 2u * I; up.d[j] = v[AI_QWEN_3__MOE__EXPERT_D]; up.out_at[j] = place[j] * 2u * I;
            chosen[r * K + j] = slot;                    /* from here on, the slot: the downs need it too */
        }
        up.codes[K] = at[AI_QWEN_3__MOE__SHARED_GATE];      up.luts[K] = at[AI_QWEN_3__MOE__SHARED_GATE_LUT];
        up.rows[K] = I; up.d[K] = sd; up.out_at[K] = K * 2u * I;
        up.codes[K + 1u] = at[AI_QWEN_3__MOE__SHARED_UP];   up.luts[K + 1u] = at[AI_QWEN_3__MOE__SHARED_UP_LUT];
        up.rows[K + 1u] = I; up.d[K + 1u] = sd; up.out_at[K + 1u] = K * 2u * I + I;
        up.codes[K + 2u] = at[AI_QWEN_3__MOE__SHARED_LOGIT]; up.luts[K + 2u] = at[AI_QWEN_3__MOE__SHARED_LOGIT_LUT];
        up.rows[K + 2u] = 1u; up.d[K + 2u] = sd; up.out_at[K + 2u] = (lg + 2u * r * 8u - gu_r) / 2u;
        up.count = K + 3u;
        nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu_r, up, (const uint16_t*)(uintptr_t)(hmrot + 2u * r * n_hm), H, over);
    }
    /* every row's swiglus, activations' rotation and shared gate at once: each row's pairs follow the last row's */
    nn->nn__matrix__silu_multiply((uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)gu, T * (K + 1u), I, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)signs, T * n_act, over);
    for (uint64_t r = 0u; r < T; ++r)
        nn->nn__vector__sigmoid_fp16_fp16((uint16_t*)(uintptr_t)(w + 2u * (r * n_w + K)), (const uint16_t*)(uintptr_t)(lg + 2u * r * 8u), 1u, over);
    for (uint64_t r = 0u; r < T; ++r) {
        nn__matrix_groups down = {};
        for (uint64_t k = 0u; k < K; ++k) {
            const uint64_t j = order[r * K + k];
            down.codes[k] = chosen[r * K + j] + v[AI_QWEN_3__MOE__EXPERT_DOWN];
            down.luts[k] = chosen[r * K + j] + v[AI_QWEN_3__MOE__EXPERT_DOWN_LUT];
            down.rows[k] = H; down.d[k] = v[AI_QWEN_3__MOE__EXPERT_D]; down.out_at[k] = j;
        }
        down.codes[K] = at[AI_QWEN_3__MOE__SHARED_DOWN]; down.luts[K] = at[AI_QWEN_3__MOE__SHARED_DOWN_LUT];
        down.rows[K] = H; down.d[K] = sd; down.out_at[K] = K;
        down.count = K + 1u;
        nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(out_at + 2u * r * H), down, (const uint16_t*)(uintptr_t)(actr + 2u * r * n_act),
                                          (const uint16_t*)(uintptr_t)(w + 2u * r * n_w), (const uint16_t*)(uintptr_t)(h1_at + 2u * r * H), H, I, over);
    }
    return nn_abi__answer__operand(&argv[2]);
}
SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__moe_n__zzabi_adapter, ai_qwen_3__moe_n__zzabi_apply)

/* ══ ⭐⭐ THE SAME BLOCK CUT AT THE DEVICE SEAMS — ⚖ *"a single word opcode for … the expert, the part before
 * the expert and the part after. this way we can do the disjointed setup for models that are too big"* ═════
 *   pre_expert    the norm, the router, its picks and weights, the normed input rotated, the whole shared
 *                 expert up to its rotated activation — the dense weights every token uses
 *   experts       the routed experts: from the hand-off and the picks to their weighted sum — the sparse
 *                 weights, which can live where there is room for them
 *   post_expert   the shared expert's down, its gate, both sums onto the residual
 * What crosses is the hand-off buffer (`AI_QWEN_3__HAND__HALVES`), the picks and the routed sum: a few KB. */

/* `(ai_qwen_3__pre_expert h1 planes hand picks [next guess])` -> `hand` — and, given the next MoE layer's planes, its router on
 * this input: that layer's likeliest picks into `guess` (NN-138). */
/* ⭐ THE ROUTER'S FORM AND THE SHARED EXPERT'S GATE, from a PRE table's optional cells (▶ moe.cuh): `bias` 0 and `scale` 1
 * the softmax; else the bias's E halves and the weights' scale for nn's `top_k_biased`; `ungated` where the shared expert
 * has no gate. False on a cell that is not what its place says. */
static bool ai_qwen_3__moe__zzprivate_router(uint64_t table, uint64_t E, uint64_t* bias, float* scale, bool* ungated) {
    *bias = 0u; *scale = 1.0f; *ungated = false;
    const uint64_t n = sys__node_array__length(table);
    if (n > AI_QWEN_3__PRE__ROUTER_BIAS) {
        const sys__heap_node b = sys__node_array__borrow(table, AI_QWEN_3__PRE__ROUTER_BIAS);
        if (!(b.dtype == SYS__KIND__VALUE_INT && b.args[0] == 0u)) {
            uint64_t room = 0u;
            if (!nn__primitives__room(&b, bias, &room) || *bias == 0u || !nn__primitives__fits(E, room)
             || n <= AI_QWEN_3__PRE__ROUTER_SCALE)
                return false;
            const sys__heap_node f = sys__node_array__borrow(table, AI_QWEN_3__PRE__ROUTER_SCALE);
            if (f.dtype != SYS__KIND__VALUE_FLOAT) return false;
            *scale = (float)sys__heap_node__real(f.args[0]);
        }
    }
    *ungated = n > AI_QWEN_3__PRE__SHARED_UNGATED && ai_qwen_3__table__zzpackage_flag(table, AI_QWEN_3__PRE__SHARED_UNGATED);
    return true;
}

/* A POST table's weight for its shared expert: the half 1 its optional cell holds where the shared expert has no gate
 * (▶ AI_QWEN_3__POST__SHARED_ONE), else 0 — the hand's gate. False on a cell that is not a plane, or with a mask. */
static bool ai_qwen_3__moe__zzprivate_shared_one(uint64_t table, uint64_t* one) {
    *one = 0u;
    if (sys__node_array__length(table) <= AI_QWEN_3__POST__SHARED_ONE) return true;
    uint64_t mk[3], mroom[3], room = 0u;
    bool masked = false;
    const sys__heap_node c = sys__node_array__borrow(table, AI_QWEN_3__POST__SHARED_ONE);
    if (c.dtype == SYS__KIND__VALUE_INT && c.args[0] == 0u) return true;
    return nn__primitives__room(&c, one, &room) && *one != 0u && room >= 2u
        && ai_qwen_3__table__zzpackage_mask(table, AI_QWEN_3__POST__MASK, mk, mroom, &masked) && !masked;
}

static sys__heap_node ai_qwen_3__pre_expert__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u && argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t h1_at = 0, h1_room = 0, hand = 0, hand_room = 0;
    if (!sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || !sys__heap_node__carries_reference(argv[3].dtype) || !sys__node_array__is(argv[3].args[0])
     || !nn__primitives__room(&argv[0], &h1_at, &h1_room) || !nn__primitives__room(&argv[2], &hand, &hand_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_QWEN_3__PRE__TABLE], room[AI_QWEN_3__PRE__TABLE], v[AI_QWEN_3__PRE__TABLE];
    if (!ai_qwen_3__table__zzpackage_read(argv[1].args[0], AI_QWEN_3__PRE__HIDDEN, AI_QWEN_3__PRE__TABLE, at, room, v))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const uint64_t H = v[AI_QWEN_3__PRE__HIDDEN], I = v[AI_QWEN_3__PRE__INTER], E = v[AI_QWEN_3__PRE__EXPERTS];
    const uint64_t K = v[AI_QWEN_3__PRE__TOP_K], sd = v[AI_QWEN_3__PRE__SHARED_D];
    if (H == 0u || I == 0u || E == 0u || K == 0u || K > E || K > AI_QWEN_3__HAND__WEIGHTS || K > AI_QWEN_3__TOP_K_MAX
     || H > (1ull << 24) || I > (1ull << 24) || E > (1ull << 24)
     || !nn__primitives__fits(H, h1_room) || !nn__primitives__fits(H, room[AI_QWEN_3__PRE__NORM])
     || !nn__primitives__fits(AI_QWEN_3__HAND__HALVES(H, I), hand_room))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    uint64_t bias = 0u;
    float scale = 1.0f;
    bool ungated = false;
    if (!ai_qwen_3__moe__zzprivate_router(argv[1].args[0], E, &bias, &scale, &ungated)
     || (!ungated && K == AI_QWEN_3__HAND__WEIGHTS))                  /* a gate needs its place after the picks */
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    /* scratch, in halves: hm · logits · the shared gate, up and logit · its activation */
    const uint64_t need = H + E + 2u * I + 2u + I;
    if (!nn__primitives__fits(need, room[AI_QWEN_3__PRE__SCRATCH])) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_ROOM);
    const uint64_t hm = at[AI_QWEN_3__PRE__SCRATCH], logits = hm + 2u * H, sgu = logits + 2u * E, sact = sgu + 2u * (2u * I + 2u);
    const uint64_t hmrot = hand, w = hand + 2u * H, sactr = w + 2u * AI_QWEN_3__HAND__WEIGHTS;
    const uint64_t signs = at[AI_QWEN_3__PRE__SIGNS];
    /* WITH THE NEXT MoE LAYER'S TABLE AND A GUESS AFTER THE PICKS (NN-138): that layer's router on this one's normed input,
     *   its likeliest picks into the guess, the likeliest first — launched before this layer's own, whose wait covers both;
     *   its logits and weights in the scratch after the shared expert's activation */
    const bool guess = argc == 6u;
    uint64_t gat[AI_QWEN_3__PRE__TABLE], groom[AI_QWEN_3__PRE__TABLE], gv[AI_QWEN_3__PRE__TABLE], G = 0u, gbias = 0u;
    float gscale = 1.0f;
    bool gungated = false;
    const uint64_t glogits = sact + 2u * I, gweights = glogits + 2u * E;
    if (guess) {
        if (!sys__heap_node__carries_reference(argv[4].dtype) || !sys__node_array__is(argv[4].args[0])
         || !sys__heap_node__carries_reference(argv[5].dtype) || !sys__node_array__is(argv[5].args[0]))
            return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
        G = sys__node_array__length(argv[5].args[0]);
        if (!ai_qwen_3__table__zzpackage_read(argv[4].args[0], AI_QWEN_3__PRE__HIDDEN, AI_QWEN_3__PRE__TABLE, gat, groom, gv)
         || gv[AI_QWEN_3__PRE__HIDDEN] != H || gv[AI_QWEN_3__PRE__EXPERTS] != E || G == 0u || G > NN__ROUTED__GUESS_MAX || G > E
         || !ai_qwen_3__moe__zzprivate_router(argv[4].args[0], E, &gbias, &gscale, &gungated))
            return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
        if (!nn__primitives__fits(need + E + G, room[AI_QWEN_3__PRE__SCRATCH])) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_ROOM);
    }
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;

    /* ⭐ THE RESIDUAL ROTATED: the normed input goes straight into the hand-off, where the rotated one would have */
    const bool rotated = ai_qwen_3__table__zzpackage_flag(argv[1].args[0], AI_QWEN_3__PRE__RESIDUAL_ROTATED);
    const uint64_t normed = rotated ? hmrot : hm;
    if (rotated) nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)normed, (const uint16_t*)(uintptr_t)h1_at, (const uint16_t*)(uintptr_t)at[AI_QWEN_3__PRE__NORM], H, AI_QWEN_3__RMS_NORM_EPS, over);
    else nn->nn__vector__rmsnorm_hadamard_rotate((uint16_t*)(uintptr_t)hmrot, (uint16_t*)(uintptr_t)hm, (const uint16_t*)(uintptr_t)h1_at,   /* the rotation with the norm */
                               (const uint16_t*)(uintptr_t)at[AI_QWEN_3__PRE__NORM], (const uint16_t*)(uintptr_t)signs, H, AI_QWEN_3__RMS_NORM_EPS, over);
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)logits, (const uint8_t*)(uintptr_t)at[AI_QWEN_3__PRE__ROUTER], room[AI_QWEN_3__PRE__ROUTER],
                           (const uint8_t*)(uintptr_t)at[AI_QWEN_3__PRE__ROUTER_LUT], room[AI_QWEN_3__PRE__ROUTER_LUT],
                           (const uint16_t*)(uintptr_t)normed, v[AI_QWEN_3__PRE__ROUTER_D], E, H, over);
    if (guess) {
        nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)glogits, (const uint8_t*)(uintptr_t)gat[AI_QWEN_3__PRE__ROUTER], groom[AI_QWEN_3__PRE__ROUTER],
                               (const uint8_t*)(uintptr_t)gat[AI_QWEN_3__PRE__ROUTER_LUT], groom[AI_QWEN_3__PRE__ROUTER_LUT],
                               (const uint16_t*)(uintptr_t)normed, gv[AI_QWEN_3__PRE__ROUTER_D], E, H, over);
        const uint64_t gf = nn__routed__guess(ctx, nn, argv[5].args[0], gweights, glogits, gbias, gscale, E, G, 0u);
        if (gf != 0u) return sys__engine__abi__error(gf);
    }
    uint64_t chosen[AI_QWEN_3__TOP_K_MAX];
    const uint64_t landed = nn__routed__top_k(ctx, nn, argv[3].args[0], w, logits, bias, scale, E, K, chosen);
    if (landed != 0u) return sys__engine__abi__error(landed);
    nn__matrix_groups sh = {};
    sh.codes[0] = at[AI_QWEN_3__PRE__SHARED_GATE];  sh.luts[0] = at[AI_QWEN_3__PRE__SHARED_GATE_LUT];  sh.rows[0] = I; sh.d[0] = sd; sh.out_at[0] = 0u;
    sh.codes[1] = at[AI_QWEN_3__PRE__SHARED_UP];    sh.luts[1] = at[AI_QWEN_3__PRE__SHARED_UP_LUT];    sh.rows[1] = I; sh.d[1] = sd; sh.out_at[1] = I;
    sh.codes[2] = at[AI_QWEN_3__PRE__SHARED_LOGIT]; sh.luts[2] = at[AI_QWEN_3__PRE__SHARED_LOGIT_LUT]; sh.rows[2] = 1u; sh.d[2] = sd; sh.out_at[2] = 2u * I;
    sh.count = ungated ? 2u : 3u;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)sgu, sh, (const uint16_t*)(uintptr_t)hmrot, H, over);
    nn->nn__matrix__silu_multiply((uint16_t*)(uintptr_t)sact, (const uint16_t*)(uintptr_t)sgu, 1u, I, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)sactr, (const uint16_t*)(uintptr_t)sact, (const uint16_t*)(uintptr_t)signs, I, over);
    if (!ungated) nn->nn__vector__sigmoid_fp16_fp16((uint16_t*)(uintptr_t)(w + 2u * K), (const uint16_t*)(uintptr_t)(sgu + 2u * 2u * I), 1u, over);
    return nn_abi__answer__operand(&argv[2]);
}

/* The experts table's disk backing — nn's node array at its place, read into what the loader takes — or none:
 * a zero there says every expert is resident. False on anything else. */
static bool ai_qwen_3__moe__zzprivate_backing(uint64_t table, nn__expert__backing* backing) {
    const nn__expert__backing none = {};
    *backing = none;
    const sys__heap_node n = sys__node_array__borrow(table, AI_QWEN_3__EXP__BACKING);
    if (n.dtype == SYS__KIND__VALUE_INT && n.args[0] == 0ull) return true;
    return sys__heap_node__carries_reference(n.dtype) && nn__expert__backing_of(n.args[0], backing);
}

/* A card's tier (▶ nn's `nn__expert_tier`): true with `tier` read as layer `layer` reads it where the verb was handed the
 * binding as its last argument (`argv[at]`), false where it was not; `ok` false when it was and holds no tier for this
 * worker. */
static bool ai_qwen_3__moe__zzprivate_tier(const sys__heap_node* argv, unsigned argc, unsigned at, uint64_t layer, nn__expert_tier* tier, bool* ok) {
    *ok = true;
    if (argc <= at) return false;
    *ok = sys__heap_node__carries_reference(argv[at].dtype) && nn__expert_tier__of(argv[at].args[0], layer, tier);
    return *ok;
}

/* The routed experts as nn runs them (▶ nn's `nn__routed`), out of an experts table: its shape, its planes' places in a
 * slot, its scratch and its backing; `arithmetic` the products' — the table's cell's numbers (▶ AI_QWEN_3__EXP__INT8). False
 * when the backing cell is not one. */
static bool ai_qwen_3__moe__zzprivate_routed(uint64_t table, const uint64_t* at, const uint64_t* room, const uint64_t* v, uint64_t arithmetic,
                                             nn__routed* r) {
    const nn__routed none = {};
    *r = none;
    const uint64_t H = v[AI_QWEN_3__EXP__HIDDEN], I = v[AI_QWEN_3__EXP__INTER], K = v[AI_QWEN_3__EXP__TOP_K];
    r->layer = v[AI_QWEN_3__EXP__LAYER]; r->type = v[AI_QWEN_3__EXP__EXPERT_TYPE];
    r->hidden = H; r->inter = I; r->experts = v[AI_QWEN_3__EXP__EXPERTS]; r->top_k = K; r->bits = v[AI_QWEN_3__EXP__EXPERT_D];
    r->up_lut = v[AI_QWEN_3__EXP__UP_LUT]; r->down = v[AI_QWEN_3__EXP__DOWN]; r->down_lut = v[AI_QWEN_3__EXP__DOWN_LUT];
    r->first = 0u; r->count = r->experts; r->limit = 0.0f;                                /* every expert; SwiGLU as it is */
    r->int8_vector = arithmetic == 3u || arithmetic == 4u; r->apart = arithmetic == 4u;
    r->signs = at[AI_QWEN_3__EXP__SIGNS]; r->zero = at[AI_QWEN_3__EXP__ZERO];
    r->scratch = at[AI_QWEN_3__EXP__SCRATCH]; r->scratch_room = room[AI_QWEN_3__EXP__SCRATCH];
    r->hand_bytes = AI_QWEN_3__HAND__ROW(H, I, K); r->picks_at = AI_QWEN_3__HAND__PICKS(H, I); r->batch = AI_QWEN_3__EXP__BATCH;
    return ai_qwen_3__moe__zzprivate_backing(table, &r->backing);
}

/* ⭐ THE MASK ON THE ROUTED EXPERTS' DOWNS, for the `n` nn just summed into `routed` (▶ `nn__routed__done`: pick
 * `which[i]`, expert `ids[which[i]]`): `routed += r · Σ_i w_i (V[expert] · actr_i)`. The experts and the weights' places go
 * to the mask's scratch — `2n` words — and the dots after them. 0, or the fault to answer with. */
static uint64_t ai_qwen_3__moe__zzprivate_mask_picks(sys__engine__ctx* ctx, const nn__dispatcher* nn, unsigned int* over,
                                                     const uint64_t* mk, const uint64_t* mroom, const nn__routed* r,
                                                     uint64_t hand, uint64_t routed, const nn__routed__done* done) {
    const uint64_t H = r->hidden, I = r->inter, E = r->experts, n = done->n;
    const uint64_t w = hand + 2u * H, s = mk[2] + 8u * n;
    if (!nn__primitives__fits(H, mroom[0]) || !nn__primitives__fits(E * I, mroom[1]) || mroom[2] < 12u * n)
        return AI_QWEN_3__MOE__FAULT_TABLE;
    uint32_t idx[2u * AI_QWEN_3__HAND__WEIGHTS];
    for (uint64_t i = 0u; i < n; ++i) { idx[i] = (uint32_t)done->ids[done->which[i]]; idx[n + i] = (uint32_t)done->which[i]; }
    if (!sys__memory__write(ctx->family, (void*)(uintptr_t)mk[2], idx, 8u * n)) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    nn->nn__vector__rank_1_dots((float*)(uintptr_t)s, (const uint16_t*)(uintptr_t)mk[1], (const uint32_t*)(uintptr_t)mk[2],
                      (const uint16_t*)(uintptr_t)done->actr, (const uint16_t*)(uintptr_t)w, (const uint32_t*)(uintptr_t)(mk[2] + 4u * n),
                      n, I, I, 0u);
    nn->nn__matrix__rank_1_add((uint16_t*)(uintptr_t)routed, (const uint16_t*)(uintptr_t)mk[0], (const float*)(uintptr_t)s, 1u, n, H, 0u, over);
    return 0u;
}

/* `(ai_qwen_3__experts hand picks planes routed [nn__expert_tier [1] | guess next count parts])` -> `routed`:
 * Σ_j w[j] · down_j(swiglu(gate_up_j(hm))), as nn runs a position's routed experts (▶ nn's `nn__routed__position`): an
 * expert not in memory read while the others compute, a card's tier's picks computed and marked held — and the mask added
 * after, where the table carries one. With a guess of the next MoE layer's picks and that layer's table, the guess read
 * ahead (NN-138).
 * ⭐ WITH 1 AFTER THE TIER, ITS VISIT ALONE (▶ nn's `nn__routed__visit`): the picks marked and the card waited for — the
 *   hand `pre_expert` queued is whole — and nothing computed; the next call without it computes the card's picks. In
 *   between the CPUs start on theirs, so they run beside the card's (▶ lisp/qwen3_5.lisp ⑤). It answers how many picks
 *   it left the CPUs, so a position whose every pick the card holds hands them nothing (▶ lisp/qwen4_exp.lisp `close`).
 * ⭐ WITH THE TABLE'S CELL 4, A's VALUES APART (▶ AI_QWEN_3__EXP__INT8): `routed` K·H floats and K more, each pick this
 *   worker computes its `down` in its own slot and its weight `w` beside the slots, every other slot and weight 0 —
 *   summed once every worker's are in, by `experts_sum`. */
static sys__heap_node ai_qwen_3__experts__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u && argc != 5u && argc != 6u && argc != 8u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const bool visit_only = argc == 6u;
    if (visit_only && (argv[5].dtype != SYS__KIND__VALUE_INT || argv[5].args[0] != 1u))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    /* WITH A GUESS, THE NEXT MoE LAYER'S EXPERTS TABLE, A COUNT AND THE PARTS AFTER `routed` (NN-138): the guess's likeliest
     *   experts not in memory read ahead — `count` of them, or 0 as many as the disk reads while a layer computes, an expert
     *   `parts` reads; with no tier */
    const bool ahead = argc == 8u;
    if (ahead && (!sys__heap_node__carries_reference(argv[4].dtype) || !sys__node_array__is(argv[4].args[0])
               || !sys__heap_node__carries_reference(argv[5].dtype) || !sys__node_array__is(argv[5].args[0])
               || argv[6].dtype != SYS__KIND__VALUE_INT || argv[7].dtype != SYS__KIND__VALUE_INT || argv[7].args[0] == 0u))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t hand = 0, hand_room = 0, routed = 0, routed_room = 0;
    if (!sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || !sys__heap_node__carries_reference(argv[2].dtype) || !sys__node_array__is(argv[2].args[0])
     || !nn__primitives__room(&argv[0], &hand, &hand_room) || !nn__primitives__room(&argv[3], &routed, &routed_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t table = argv[2].args[0];
    uint64_t at[AI_QWEN_3__EXP__TABLE], room[AI_QWEN_3__EXP__TABLE], v[AI_QWEN_3__EXP__TABLE];
    if (!ai_qwen_3__table__zzpackage_read(table, AI_QWEN_3__EXP__LAYER, AI_QWEN_3__EXP__BACKING, at, room, v))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const uint64_t H = v[AI_QWEN_3__EXP__HIDDEN], I = v[AI_QWEN_3__EXP__INTER], E = v[AI_QWEN_3__EXP__EXPERTS];
    const uint64_t K = v[AI_QWEN_3__EXP__TOP_K];
    if (H == 0u || I == 0u || K == 0u || K > E || K > AI_QWEN_3__HAND__WEIGHTS || K > NN__ROUTED__PICKS_MAX
     || H > (1ull << 24) || I > (1ull << 24)
     || !nn__primitives__fits(AI_QWEN_3__HAND__HALVES(H, I), hand_room) || !nn__primitives__fits(H, room[AI_QWEN_3__EXP__ZERO]))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    uint64_t mk[3], mroom[3];
    bool masked = false;
    if (!ai_qwen_3__table__zzpackage_mask(table, AI_QWEN_3__EXP__MASK, mk, mroom, &masked))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    /* the products' arithmetic where the table says it (▶ AI_QWEN_3__EXP__INT8): exact, A, or A with each
     *   pick's value apart — `routed` then K·H floats, a slot a pick, and the K weights after them, and no mask (its terms
     *   are halves onto a sum) */
    uint64_t arithmetic = 0u;
    if (sys__node_array__length(table) > AI_QWEN_3__EXP__INT8) {
        const sys__heap_node f = sys__node_array__borrow(table, AI_QWEN_3__EXP__INT8);
        if (f.dtype != SYS__KIND__VALUE_INT || (f.args[0] != 0u && f.args[0] != 3u && f.args[0] != 4u))
            return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
        arithmetic = f.args[0];
    }
    if (!nn__primitives__fits(arithmetic == 4u ? 2u * K * (H + 1u) : H, routed_room) || (arithmetic == 4u && masked))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    nn__routed r;
    if (!ai_qwen_3__moe__zzprivate_routed(table, at, room, v, arithmetic, &r)) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    /* ⭐ A CARD'S TIER: the picks it holds computed here and marked held; the CPU's skip them. With a mask each side adds
     *   its own picks' terms — the card's tier table carries the card's copy of the routed `r` and `V` — and the sums add */
    nn__expert_tier tier;
    bool tier_ok = true;
    const bool holds = !ahead && ai_qwen_3__moe__zzprivate_tier(argv, argc, 4u, r.layer, &tier, &tier_ok);
    if (!tier_ok) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    nn__routed next;
    if (ahead) {
        uint64_t nat[AI_QWEN_3__EXP__TABLE], nroom[AI_QWEN_3__EXP__TABLE], nv[AI_QWEN_3__EXP__TABLE];
        if (!ai_qwen_3__table__zzpackage_read(argv[5].args[0], AI_QWEN_3__EXP__LAYER, AI_QWEN_3__EXP__BACKING, nat, nroom, nv)
         || !ai_qwen_3__moe__zzprivate_routed(argv[5].args[0], nat, nroom, nv, arithmetic, &next))
            return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
        r.ahead_next = &next; r.ahead_guess = argv[4].args[0];
        r.ahead_count = argv[6].args[0]; r.ahead_parts = argv[7].args[0];
    }
    if (visit_only) {
        if (!holds) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
        const uint64_t f = nn__routed__visit(ctx, &r, argv[1].args[0], &tier);
        if (f != 0u) return sys__engine__abi__error(f);
        if (!sys__device__completed(ctx->family)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
        uint64_t left = 0u;                                /* the picks not marked held: the CPUs' (▶ nn's `nn__routed__visit`) */
        for (uint64_t j = 0u; j < K; ++j) {
            const sys__heap_node n = sys__node_array__borrow(argv[1].args[0], j);
            if (n.dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
            left += n.args[0] < E ? 1u : 0u;
        }
        sys__heap_node answer = sys__heap_node__nothing();
        answer.dtype = SYS__KIND__VALUE_INT;
        answer.args[0] = left;
        return answer;
    }
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn__routed__done done;
    uint64_t f = nn__routed__position(ctx, nn, &r, hand, argv[1].args[0], holds ? &tier : 0, routed, &done);
    if (f == 0u && masked && done.n != 0u)
        f = ai_qwen_3__moe__zzprivate_mask_picks(ctx, nn, ctx->fault_word, mk, mroom, &r, hand, routed, &done);
    if (f != 0u) return sys__engine__abi__error(f);
    return nn_abi__answer__operand(&argv[3]);
}

/* `(ai_qwen_3__experts_sum products [others] picks planes routed)` -> `routed`: a position's picks' values and weights,
 * which each worker computing them left apart (its experts table's cell 4), added once in ascending expert index into
 * `routed` — `others`, where it is handed, another worker's slots added in, each slot one worker's and the other's 0. The answer is
 * the one a worker computing every pick gives with cell 3, to the bit (▶ nn's `nn__routed__sum`): where an expert ran
 * changes nothing. `planes` is an experts table of the worker that sums — its shape and its zeros; its products A's (cell 3
 * or 4), the only ones kept apart. */
static sys__heap_node ai_qwen_3__experts_sum__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u && argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const unsigned at = argc - 4u;                         /* 1 where `others` is handed */
    uint64_t products = 0, p_room = 0, others = 0, o_room = 0, routed = 0, r_room = 0;
    if (!nn__primitives__room(&argv[0], &products, &p_room) || (at == 1u && !nn__primitives__room(&argv[1], &others, &o_room))
     || !nn__primitives__room(&argv[3u + at], &routed, &r_room)
     || !sys__heap_node__carries_reference(argv[1u + at].dtype) || !sys__node_array__is(argv[1u + at].args[0])
     || !sys__heap_node__carries_reference(argv[2u + at].dtype) || !sys__node_array__is(argv[2u + at].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t table = argv[2u + at].args[0];
    uint64_t cells[AI_QWEN_3__EXP__TABLE], room[AI_QWEN_3__EXP__TABLE], v[AI_QWEN_3__EXP__TABLE];
    if (!ai_qwen_3__table__zzpackage_read(table, AI_QWEN_3__EXP__LAYER, AI_QWEN_3__EXP__BACKING, cells, room, v)
     || sys__node_array__length(table) <= AI_QWEN_3__EXP__INT8)
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const sys__heap_node f = sys__node_array__borrow(table, AI_QWEN_3__EXP__INT8);
    const uint64_t H = v[AI_QWEN_3__EXP__HIDDEN], K = v[AI_QWEN_3__EXP__TOP_K], E = v[AI_QWEN_3__EXP__EXPERTS];
    if (f.dtype != SYS__KIND__VALUE_INT || (f.args[0] != 3u && f.args[0] != 4u)
     || H == 0u || K == 0u || K > E || K > AI_QWEN_3__HAND__WEIGHTS || K > NN__ROUTED__PICKS_MAX || H > (1ull << 24)
     || !nn__primitives__fits(2u * K * (H + 1u), p_room) || (at == 1u && !nn__primitives__fits(2u * K * (H + 1u), o_room))
     || !nn__primitives__fits(H, r_room) || !nn__primitives__fits(H, room[AI_QWEN_3__EXP__ZERO]))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    nn__routed r;
    if (!ai_qwen_3__moe__zzprivate_routed(table, cells, room, v, f.args[0], &r)) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t fault = nn__routed__sum(ctx, nn, &r, products, others, argv[1u + at].args[0], routed);
    return fault != 0u ? sys__engine__abi__error(fault) : nn_abi__answer__operand(&argv[3u + at]);
}

/* `(ai_qwen_3__prefetch x pre_planes ex_planes)` -> `x`. ⭐ THE READS OF THE EXPERTS A LAYER WILL PROBABLY PICK,
 * queued before it picks them (⚖ *"and prefetch"*): the layer's router run on `x` — its own input, or an
 * earlier layer's output — and every predicted expert that is not in memory given a slot and a queued read.
 * A predicted one that is resident is touched, so it is not the next to go. Where the program calls it
 * decides the lead and the staleness; the layer's own experts verb settles what it queued. */
static sys__heap_node ai_qwen_3__prefetch__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t x = 0, x_room = 0;
    if (!sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || !sys__heap_node__carries_reference(argv[2].dtype) || !sys__node_array__is(argv[2].args[0])
     || !nn__primitives__room(&argv[0], &x, &x_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t pat[AI_QWEN_3__PRE__TABLE], proom[AI_QWEN_3__PRE__TABLE], pv[AI_QWEN_3__PRE__TABLE];
    uint64_t eat[AI_QWEN_3__EXP__TABLE], eroom[AI_QWEN_3__EXP__TABLE], ev[AI_QWEN_3__EXP__TABLE];
    if (!ai_qwen_3__table__zzpackage_read(argv[1].args[0], AI_QWEN_3__PRE__HIDDEN, AI_QWEN_3__PRE__TABLE, pat, proom, pv)
     || !ai_qwen_3__table__zzpackage_read(argv[2].args[0], AI_QWEN_3__EXP__LAYER, AI_QWEN_3__EXP__BACKING, eat, eroom, ev))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    nn__expert__backing backing = {};
    if (!ai_qwen_3__moe__zzprivate_backing(argv[2].args[0], &backing)) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const uint64_t H = pv[AI_QWEN_3__PRE__HIDDEN], E = pv[AI_QWEN_3__PRE__EXPERTS], K = pv[AI_QWEN_3__PRE__TOP_K];
    if (H == 0u || E == 0u || K == 0u || K > E || K > AI_QWEN_3__TOP_K_MAX || H > (1ull << 24) || E > (1ull << 24)
     || !nn__primitives__fits(H, x_room) || !nn__primitives__fits(H + E + 16u, proom[AI_QWEN_3__PRE__SCRATCH]))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    if (backing.file == 0ull) return nn_abi__answer__operand(&argv[0]);            /* all resident: nothing to read */
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    const uint64_t hm = pat[AI_QWEN_3__PRE__SCRATCH], logits = hm + 2u * H, w = logits + 2u * E;
    nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)hm, (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)pat[AI_QWEN_3__PRE__NORM], H, AI_QWEN_3__RMS_NORM_EPS, over);
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)logits, (const uint8_t*)(uintptr_t)pat[AI_QWEN_3__PRE__ROUTER], proom[AI_QWEN_3__PRE__ROUTER],
                           (const uint8_t*)(uintptr_t)pat[AI_QWEN_3__PRE__ROUTER_LUT], proom[AI_QWEN_3__PRE__ROUTER_LUT],
                           (const uint16_t*)(uintptr_t)hm, pv[AI_QWEN_3__PRE__ROUTER_D], E, H, over);
    uint64_t bias = 0u;
    float scale = 1.0f;
    bool ungated = false;
    if (!ai_qwen_3__moe__zzprivate_router(argv[1].args[0], E, &bias, &scale, &ungated))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const uint64_t guess = sys__node_array__create(K);
    if (guess == 0ull) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_ROOM);
    uint64_t chosen[AI_QWEN_3__TOP_K_MAX];
    const uint64_t landed = nn__routed__top_k(ctx, nn, guess, w, logits, bias, scale, E, K, chosen);
    (void)sys__heap_object__release(guess);
    if (landed != 0u) return sys__engine__abi__error(landed);
    const uint64_t layer = ev[AI_QWEN_3__EXP__LAYER], type = ev[AI_QWEN_3__EXP__EXPERT_TYPE];
    for (uint64_t j = 0u; j < K; ++j)
        if (chosen[j] < E) (void)nn__expert__request(ctx->family, layer, type, chosen[j], &backing, true, chosen, (unsigned)K, 0);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(ai_qwen_3__post_expert h1 hand routed planes out)` -> `out = h1 + routed + gate · shared_down(act)`. */
static sys__heap_node ai_qwen_3__post_expert__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t h1 = 0, h1_room = 0, hand = 0, hand_room = 0, routed = 0, routed_room = 0, out = 0, out_room = 0;
    if (!sys__heap_node__carries_reference(argv[3].dtype) || !sys__node_array__is(argv[3].args[0])
     || !nn__primitives__room(&argv[0], &h1, &h1_room) || !nn__primitives__room(&argv[1], &hand, &hand_room)
     || !nn__primitives__room(&argv[2], &routed, &routed_room) || !nn__primitives__room(&argv[4], &out, &out_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_QWEN_3__POST__TABLE], room[AI_QWEN_3__POST__TABLE], v[AI_QWEN_3__POST__TABLE];
    if (!ai_qwen_3__table__zzpackage_read(argv[3].args[0], AI_QWEN_3__POST__HIDDEN, AI_QWEN_3__POST__TABLE, at, room, v))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const uint64_t H = v[AI_QWEN_3__POST__HIDDEN], I = v[AI_QWEN_3__POST__INTER], K = v[AI_QWEN_3__POST__TOP_K];
    uint64_t one = 0u;
    if (H == 0u || I == 0u || K > AI_QWEN_3__HAND__WEIGHTS || H > (1ull << 24) || I > (1ull << 24)
     || !nn__primitives__fits(H, h1_room) || !nn__primitives__fits(H, routed_room) || !nn__primitives__fits(H, out_room)
     || !nn__primitives__fits(AI_QWEN_3__HAND__HALVES(H, I), hand_room)
     || !ai_qwen_3__moe__zzprivate_shared_one(argv[3].args[0], &one) || (one == 0u && K == AI_QWEN_3__HAND__WEIGHTS))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    const uint64_t w = hand + 2u * H, sactr = w + 2u * AI_QWEN_3__HAND__WEIGHTS, sw = one != 0u ? one : w + 2u * K;
    nn__matrix_groups sh = {};
    sh.codes[0] = at[AI_QWEN_3__POST__SHARED_DOWN]; sh.luts[0] = at[AI_QWEN_3__POST__SHARED_DOWN_LUT];
    sh.rows[0] = H; sh.d[0] = v[AI_QWEN_3__POST__SHARED_D]; sh.count = 1u;
    nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)out, (const uint16_t*)(uintptr_t)h1, (const uint16_t*)(uintptr_t)routed, H, over);
    nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16((uint16_t*)(uintptr_t)out, sh, (const uint16_t*)(uintptr_t)sactr, (const uint16_t*)(uintptr_t)sw,
                                      (const uint16_t*)(uintptr_t)out, H, I, over);
    /* the shared expert's mask, weighted by its gate as its down is */
    const uint64_t f = ai_qwen_3__moe__zzprivate_mask_shared(nn, over, argv[3].args[0], AI_QWEN_3__POST__MASK, out, sactr, sw,
                                                             1u, 0u, H, I);
    if (f != 0u) return sys__engine__abi__error(f);
    return nn_abi__answer__operand(&argv[4]);
}

/* ══ ⭐⭐ THE ROUTED EXPERTS SPLIT BY OUTPUT ROWS — ⚖ *"ok go ahead with the output row split"* ═══════════════════
 * Part `s` of `P` holds, of every expert, I/P of its gate_up's pairs and H/P of its down's rows (▶ `EXP__PART`).
 * The down cannot split its input: it reads the activation rotated over all of I, so every part needs every part's
 * activations. Two verbs, and between them the program moves this part's activations to the others:
 *   experts_up     `(ai_qwen_3__experts_up hand picks planes act)` -> `act`: K × I halves, this part's I/P of each
 *                  expert's activations in their places and ZERO everywhere else
 *   experts_down   `(ai_qwen_3__experts_down hand picks planes act other routed)` -> `routed`: H halves, this
 *                  part's H/P rows of Σ_j w[j] · down_j(rotate(act + other)) in their places and ZERO elsewhere — or,
 *                  A's values apart (▶ AI_QWEN_3__EXP__PART_INT8's 4), K·H floats and K more, each pick's rows of
 *                  its value in its slot and, from the part that holds the first row, its weight beside the slots
 * ⭐ THE ZEROS ARE THE GATHER: the parts' activations are added rather than interleaved, and the parts' routed sums
 *   too, so every crossing is a whole buffer. Adding a zero is exact, and every row is the row the one-worker verb
 *   computes, so the parts together give its answer bit for bit — each weight too, one part's and the others' 0.
 * ⭐ A PICK A CARD'S TIER HOLDS — marked by its visit, numbered `experts` past its expert (▶ nn's `nn__routed__visit`)
 *   — is the card's: both verbs leave it out, its activations zero and its rows of the sum not added, so the parts
 *   together give the sum of the picks the tier left them, in their order.
 * ⛳ Every pick must be resident: the split is for experts held in memory (the loader's reads are one pool). */
typedef struct ai_qwen_3__moe__part {
    uint64_t H, I, K, P, s, n, d;               /* n = I / P */
    bool     a;                                 /* A's products (▶ AI_QWEN_3__EXP__PART_INT8), else exact */
    bool     apart;                             /* ...each pick's kept apart, `routed` K·H floats (its 4) */
    uint64_t up_lut, down, down_lut;            /* offsets inside a part's slot */
    uint64_t scratch, scratch_room, signs, zero;
    uint64_t live;                              /* the picks no card's tier holds */
    uint64_t pick[AI_QWEN_3__HAND__WEIGHTS];    /* ...each one's place among the K, in ascending expert index */
    uint64_t slot[AI_QWEN_3__HAND__WEIGHTS];    /* ...and its slot */
    uint64_t place[AI_QWEN_3__HAND__WEIGHTS];   /* pick `j`'s place among all K by expert index (▶ `ascending`) */
} ai_qwen_3__moe__part;

/* The part's table and picks read, and every pick's slot found. Zero when all is well, else the fault. */
static uint64_t ai_qwen_3__moe__zzprivate_part(const sys__heap_node* argv, ai_qwen_3__moe__part* p) {
    if (!sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || !sys__heap_node__carries_reference(argv[2].dtype) || !sys__node_array__is(argv[2].args[0]))
        return SYS__OPCODES__FAULT_TYPE;
    uint64_t at[AI_QWEN_3__EXP__PART_TABLE], room[AI_QWEN_3__EXP__PART_TABLE], v[AI_QWEN_3__EXP__PART_TABLE];
    /* ⛳ BACKING IS READ AS AN INTEGER HERE, AND MUST BE 0: every expert resident */
    if (!ai_qwen_3__table__zzpackage_read(argv[2].args[0], AI_QWEN_3__EXP__LAYER, AI_QWEN_3__EXP__PART_TABLE, at, room, v))
        return AI_QWEN_3__MOE__FAULT_TABLE;
    p->H = v[AI_QWEN_3__EXP__HIDDEN]; p->I = v[AI_QWEN_3__EXP__INTER]; p->K = v[AI_QWEN_3__EXP__TOP_K];
    p->P = v[AI_QWEN_3__EXP__PARTS]; p->s = v[AI_QWEN_3__EXP__PART]; p->d = v[AI_QWEN_3__EXP__EXPERT_D];
    p->up_lut = v[AI_QWEN_3__EXP__UP_LUT]; p->down = v[AI_QWEN_3__EXP__DOWN]; p->down_lut = v[AI_QWEN_3__EXP__DOWN_LUT];
    const uint64_t E = v[AI_QWEN_3__EXP__EXPERTS], layer = v[AI_QWEN_3__EXP__LAYER], type = v[AI_QWEN_3__EXP__EXPERT_TYPE];
    const uint64_t picks = argv[1].args[0];
    if (v[AI_QWEN_3__EXP__BACKING] != 0ull
     || p->H == 0u || p->I == 0u || p->K == 0u || p->K > E || p->K >= AI_QWEN_3__HAND__WEIGHTS || p->K > NN__MATRIX_GROUPS__MAX
     || p->H > (1ull << 24) || p->I > (1ull << 24) || p->P == 0u || p->s >= p->P || p->I % p->P != 0u || p->H % p->P != 0u
     || sys__node_array__length(picks) < p->K || !nn__primitives__fits(p->H, room[AI_QWEN_3__EXP__ZERO]))
        return AI_QWEN_3__MOE__FAULT_TABLE;
    p->n = p->I / p->P;
    p->a = p->apart = false;
    if (sys__node_array__length(argv[2].args[0]) > AI_QWEN_3__EXP__PART_INT8) {
        const sys__heap_node f = sys__node_array__borrow(argv[2].args[0], AI_QWEN_3__EXP__PART_INT8);
        if (f.dtype != SYS__KIND__VALUE_INT || (f.args[0] != 0u && f.args[0] != 3u && f.args[0] != 4u)) return AI_QWEN_3__MOE__FAULT_TABLE;
        p->a = f.args[0] == 3u || f.args[0] == 4u;
        p->apart = f.args[0] == 4u;
    }
    /* A's doors take whole 32s of columns, at 4 or 8 bits */
    if (p->a && ((p->d != 4u && p->d != 8u) || p->H % 32u != 0u || p->I % 32u != 0u)) return AI_QWEN_3__MOE__FAULT_TABLE;
    p->scratch = at[AI_QWEN_3__EXP__SCRATCH]; p->scratch_room = room[AI_QWEN_3__EXP__SCRATCH];
    p->signs = at[AI_QWEN_3__EXP__SIGNS]; p->zero = at[AI_QWEN_3__EXP__ZERO];
    sys__node_array_walk pw;
    if (!sys__node_array__walk(picks, 0ull, &pw)) return AI_QWEN_3__MOE__FAULT_EXPERT;
    uint64_t ids[AI_QWEN_3__HAND__WEIGHTS], slot_of[AI_QWEN_3__HAND__WEIGHTS], order[AI_QWEN_3__HAND__WEIGHTS];
    bool     held[AI_QWEN_3__HAND__WEIGHTS];
    for (uint64_t j = 0u; j < p->K; ++j, sys__node_array__next(&pw)) {
        const sys__heap_node* pick = sys__node_array__walk_cell(&pw);
        if (pick == 0 || pick->dtype != SYS__KIND__VALUE_INT || pick->args[0] >= 2u * E) return AI_QWEN_3__MOE__FAULT_EXPERT;
        held[j] = pick->args[0] >= E;                     /* a card's tier holds it (▶ the marks above) */
        ids[j] = held[j] ? pick->args[0] - E : pick->args[0];
        if (held[j]) continue;
        sys__heap_node me;
        if (!nn__expert__slot(layer, type, pick->args[0], &me)
         || me.args[NN__EXPERT__SLOT_AT] == 0ull || me.args[NN__EXPERT__SLOT_TYPE] != type)
            return AI_QWEN_3__MOE__FAULT_EXPERT;
        slot_of[j] = me.args[NN__EXPERT__SLOT_AT];
    }
    /* every pick's place by its expert, the tier's among them, and the live picks in that order: so each part's sum, and
     *   each pick's activation row, follow ascending expert index (NN-290) */
    ai_qwen_3__moe__zzprivate_ascending(ids, p->K, order, p->place);
    p->live = 0u;
    for (uint64_t k = 0u; k < p->K; ++k) {
        const uint64_t j = order[k];
        if (held[j]) continue;
        p->pick[p->live] = j;
        p->slot[p->live++] = slot_of[j];
    }
    return 0ull;
}

static sys__heap_node ai_qwen_3__experts_up__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t hand = 0, hand_room = 0, act = 0, act_room = 0;
    if (!nn__primitives__room(&argv[0], &hand, &hand_room) || !nn__primitives__room(&argv[3], &act, &act_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_3__moe__part p;
    const uint64_t fault_reason = ai_qwen_3__moe__zzprivate_part(argv, &p);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!nn__primitives__fits(AI_QWEN_3__HAND__HALVES(p.H, p.I), hand_room) || !nn__primitives__fits(p.K * p.I, act_room))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    if (!nn__primitives__fits(p.K * 2u * p.I, p.scratch_room)) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    /* every expert's gate_up laid out as P pairs of (I/P gates, I/P ups), this part's pair written and the rest zero —
     * so one swiglu over K·P pairs puts each activation where the whole expert's would be */
    const uint64_t gu = p.scratch;
    nn->nn__vector__zero((uint16_t*)(uintptr_t)gu, p.K * 2u * p.I);
    nn__matrix_groups up = {};
    for (uint64_t g = 0u; g < p.live; ++g) {             /* a pick a card's tier holds keeps its zeros */
        up.codes[g] = p.slot[g]; up.luts[g] = p.slot[g] + p.up_lut;
        up.rows[g] = 2u * p.n; up.d[g] = p.d; up.out_at[g] = p.place[p.pick[g]] * 2u * p.I + p.s * 2u * p.n;
    }
    up.count = p.live;
    if (p.live == 0u)
        ;
    else if (p.a && p.d == 4u)
        nn->nn__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16((uint16_t*)(uintptr_t)gu, up, (const uint16_t*)(uintptr_t)hand, p.H, over);
    else if (p.a)
        nn->nn__vector__matrix_multiply_vector_grouped_int8_tq8_tqfp16_fp16((uint16_t*)(uintptr_t)gu, up, (const uint16_t*)(uintptr_t)hand, p.H, over);
    else
        nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu, up, (const uint16_t*)(uintptr_t)hand, p.H, over);
    nn->nn__matrix__silu_multiply((uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)gu, p.K * p.P, p.n, over);
    return nn_abi__answer__operand(&argv[3]);
}

static sys__heap_node ai_qwen_3__experts_down__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t hand = 0, hand_room = 0, act = 0, act_room = 0, other = 0, other_room = 0, routed = 0, routed_room = 0;
    if (!nn__primitives__room(&argv[0], &hand, &hand_room) || !nn__primitives__room(&argv[3], &act, &act_room)
     || !nn__primitives__room(&argv[4], &other, &other_room) || !nn__primitives__room(&argv[5], &routed, &routed_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_3__moe__part p;
    const uint64_t fault_reason = ai_qwen_3__moe__zzprivate_part(argv, &p);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!nn__primitives__fits(AI_QWEN_3__HAND__HALVES(p.H, p.I), hand_room) || !nn__primitives__fits(p.K * p.I, act_room)
     || !nn__primitives__fits(p.K * p.I, other_room) || !nn__primitives__fits(p.apart ? 2u * p.K * (p.H + 1u) : p.H, routed_room))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    if (!nn__primitives__fits(2u * p.K * p.I, p.scratch_room)) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    const uint64_t whole = p.scratch, actr = whole + 2u * p.K * p.I, w = hand + 2u * p.H;
    const uint64_t rows = p.H / p.P, first = p.s * rows, L = p.live;
    nn->nn__vector__zero((uint16_t*)(uintptr_t)routed, p.apart ? 2u * p.K * (p.H + 1u) : p.H);
    if (L == 0u) return nn_abi__answer__operand(&argv[5]);
    /* ⛳ With more than two parts `other` is the others' activations already summed — the program adds them. `act` and
     *   `other` hold each pick's row at its place by expert index; the picks a card's tier holds left out, each live pick's
     *   rows added into its place among the live picks, in the same order */
    if (L == p.K)
        nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)whole, (const uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)other, p.K * p.I, over);
    else
        for (uint64_t g = 0u; g < L; ++g)
            nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)(whole + 2u * g * p.I), (const uint16_t*)(uintptr_t)(act + 2u * p.place[p.pick[g]] * p.I),
                                               (const uint16_t*)(uintptr_t)(other + 2u * p.place[p.pick[g]] * p.I), p.I, over);
    /* ⛔ each pick's activations are rotated as its own I, in the ladder of 512s, a 256 and a 128 that I alone makes: one
     *   launch over every pick where I is whole 512s, so no block straddles two picks, one launch of the ladder a row a
     *   pick where I is whole 128s, and a launch a pick otherwise — as nn's routed experts rotate theirs
     *   (`nn__routed__zzprivate_rotate`). Over all K·I at once, Qwen3.8-Flash-Next's I of 640 (512 and 128) took the
     *   ladder of 6,400 instead, and its answer was another model's: MEASURED node03 2026-10-31, the first token 264 where
     *   HF's is 11751 (measurements/2026-10-31_nn141_flash_next_node03.md). */
    if (p.I % 512u == 0u)
        nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)whole, (const uint16_t*)(uintptr_t)p.signs,
                               L * p.I, over);
    else if (p.I % 128u == 0u)
        nn->nn__matrix__hadamard_ladder((uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)whole, (const uint16_t*)(uintptr_t)p.signs,
                                    p.I, L, over);
    else
        for (uint64_t j = 0u; j < L; ++j)
            nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(actr + 2u * j * p.I), (const uint16_t*)(uintptr_t)(whole + 2u * j * p.I),
                                   (const uint16_t*)(uintptr_t)p.signs, p.I, over);
    if (p.apart) {
        /* ⭐ A's VALUES APART: each live pick's rows of its value into its own slot of H, at this part's rows, and its
         *   weight beside the K slots from the part that holds the first row — the others' zero, so the parts' slots
         *   added give each weight once (▶ AI_QWEN_3__EXP__PART_INT8's 4) */
        nn__matrix_groups one = {};
        for (uint64_t g = 0u; g < L; ++g) {
            one.codes[g] = p.slot[g] + p.down; one.luts[g] = p.slot[g] + p.down_lut;
            one.rows[g] = rows; one.d[g] = p.d; one.out_at[g] = p.pick[g];
        }
        one.count = L;
        (p.d == 4u ? nn->nn__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16
                   : nn->nn__vector__matrix_multiply_vector_grouped_products_int8_tq8_tqfp16_fp16)(
            (float*)(uintptr_t)routed, one, (const uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)(p.s == 0u ? w : p.zero),
            p.K, p.H, first, rows, p.I);
        return nn_abi__answer__operand(&argv[5]);
    }
    nn__matrix_groups down = {};
    for (uint64_t g = 0u; g < L; ++g) {
        down.codes[g] = p.slot[g] + p.down; down.luts[g] = p.slot[g] + p.down_lut;
        down.rows[g] = rows; down.d[g] = p.d; down.out_at[g] = p.pick[g];   /* its pick's weight */
    }
    down.count = L;
    if (p.a && p.d == 4u)
        nn->nn__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16((uint16_t*)(uintptr_t)(routed + 2u * first), down,
                                      (const uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)w,
                                      (const uint16_t*)(uintptr_t)(p.zero + 2u * first), rows, p.I, over);
    else if (p.a)
        nn->nn__vector__matrix_multiply_vector_grouped_sum_int8_tq8_tqfp16_fp16((uint16_t*)(uintptr_t)(routed + 2u * first), down,
                                      (const uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)w,
                                      (const uint16_t*)(uintptr_t)(p.zero + 2u * first), rows, p.I, over);
    else
        nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(routed + 2u * first), down,
                                      (const uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)w,
                                      (const uint16_t*)(uintptr_t)(p.zero + 2u * first), rows, p.I, over);
    return nn_abi__answer__operand(&argv[5]);
}


/* ══ ⭐⭐ A PROMPT AS ROWS WITH THE EXPERTS ON THE CPU — the three words over a chunk ═════════════════════════════
 * The card routes every row into its hand row (`AI_QWEN_3__HAND__ROW`: the hand, then its picks as words) and runs its
 * shared expert's gate and up; the CPU runs each expert the chunk used ONCE over every row that picked it, reading its
 * weights once a chunk, in integers; the card closes every row. ▶ ai_z__glm_5_3's `experts_rows`, which this follows. */

/* `(ai_qwen_3__pre_expert_rows h1s planes hands n)` -> `hands`: `pre_expert` for each of `n` rows, its picks into its
 * hand row. */
static sys__heap_node ai_qwen_3__pre_expert_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t h1s = 0, h1_room = 0, hands = 0, hands_room = 0;
    if (!sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || argv[3].dtype != SYS__KIND__VALUE_INT
     || !nn__primitives__room(&argv[0], &h1s, &h1_room) || !nn__primitives__room(&argv[2], &hands, &hands_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_QWEN_3__PRE__TABLE], room[AI_QWEN_3__PRE__TABLE], v[AI_QWEN_3__PRE__TABLE];
    if (!ai_qwen_3__table__zzpackage_read(argv[1].args[0], AI_QWEN_3__PRE__HIDDEN, AI_QWEN_3__PRE__TABLE, at, room, v))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const uint64_t H = v[AI_QWEN_3__PRE__HIDDEN], I = v[AI_QWEN_3__PRE__INTER], E = v[AI_QWEN_3__PRE__EXPERTS];
    const uint64_t K = v[AI_QWEN_3__PRE__TOP_K], sd = v[AI_QWEN_3__PRE__SHARED_D], n = argv[3].args[0];
    const uint64_t row = AI_QWEN_3__HAND__ROW(H, I, K);
    if (H == 0u || I == 0u || E == 0u || K == 0u || K > E || K > AI_QWEN_3__HAND__WEIGHTS || K > AI_QWEN_3__TOP_K_MAX
     || H > (1ull << 24) || I > (1ull << 24) || E > (1ull << 24) || n == 0u || n > AI_QWEN_3__ROWS_MAX
     || !nn__primitives__fits(n * H, h1_room) || !nn__primitives__fits(H, room[AI_QWEN_3__PRE__NORM]) || hands_room / row < n)
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const uint64_t need = H + E + 2u * I + 2u + I;
    if (!nn__primitives__fits(need, room[AI_QWEN_3__PRE__SCRATCH])) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_ROOM);
    const uint64_t hm = at[AI_QWEN_3__PRE__SCRATCH], logits = hm + 2u * H, sgu = logits + 2u * E, sact = sgu + 2u * (2u * I + 2u);
    const uint64_t signs = at[AI_QWEN_3__PRE__SIGNS];
    const bool rotated = ai_qwen_3__table__zzpackage_flag(argv[1].args[0], AI_QWEN_3__PRE__RESIDUAL_ROTATED);
    uint64_t bias = 0u;
    float scale = 1.0f;
    bool ungated = false;
    if (!ai_qwen_3__moe__zzprivate_router(argv[1].args[0], E, &bias, &scale, &ungated)
     || (!ungated && K == AI_QWEN_3__HAND__WEIGHTS))                  /* a gate needs its place after the picks */
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    nn__matrix_groups sh = {};
    sh.codes[0] = at[AI_QWEN_3__PRE__SHARED_GATE];  sh.luts[0] = at[AI_QWEN_3__PRE__SHARED_GATE_LUT];  sh.rows[0] = I; sh.d[0] = sd; sh.out_at[0] = 0u;
    sh.codes[1] = at[AI_QWEN_3__PRE__SHARED_UP];    sh.luts[1] = at[AI_QWEN_3__PRE__SHARED_UP_LUT];    sh.rows[1] = I; sh.d[1] = sd; sh.out_at[1] = I;
    sh.codes[2] = at[AI_QWEN_3__PRE__SHARED_LOGIT]; sh.luts[2] = at[AI_QWEN_3__PRE__SHARED_LOGIT_LUT]; sh.rows[2] = 1u; sh.d[2] = sd; sh.out_at[2] = 2u * I;
    sh.count = ungated ? 2u : 3u;
    /* ⭐ THE CHUNK AT ONCE where the scratch holds its rows (NN-115 ③), as the card's `moe_rows` reads its chunk: the norm
     *   over every row, the router and the shared expert's gate, up and logit as GEMMs over them, every row's picks a
     *   block each, the swiglu, rotation and gate once — then each row's rotated input, activation and gate copied into its
     *   hand. Its GEMMs sum in their own order, a prompt's rows' bound and not a position's bits (CLAUDE.md, two forms).
     *   A scratch of one row's: a row at a time, below. */
    uint64_t cut = at[AI_QWEN_3__PRE__SCRATCH];
    const uint64_t p_id = cut;     cut = (cut + 8u * 3u * n + 255u) & ~255ull;      /* the pairs: identity, gate, up */
    const uint64_t hm_r = cut;     cut = (cut + 2u * n * H + 255u) & ~255ull;
    const uint64_t hmrot_r = cut;  cut = (cut + 2u * n * H + 255u) & ~255ull;
    const uint64_t logits_r = cut; cut = (cut + 2u * n * E + 255u) & ~255ull;
    const uint64_t gu_r = cut;     cut = (cut + 2u * (n * 2u * I + n) + 255u) & ~255ull;   /* n pairs of 2I, then n logits */
    const uint64_t act_r = cut;    cut = (cut + 2u * n * I + 255u) & ~255ull;
    const uint64_t actr_r = cut;   cut = (cut + 2u * n * I + 255u) & ~255ull;
    const uint64_t sig_r = cut;    cut = (cut + 2u * n + 255u) & ~255ull;
    if (n >= 2u && cut - at[AI_QWEN_3__PRE__SCRATCH] <= room[AI_QWEN_3__PRE__SCRATCH]) {
        uint32_t pr[2u * 3u * AI_QWEN_3__ROWS_MAX];
        for (uint64_t r = 0u; r < n; ++r) {
            pr[2u * r] = (uint32_t)r;                pr[2u * r + 1u] = (uint32_t)r;
            pr[2u * (n + r)] = (uint32_t)r;          pr[2u * (n + r) + 1u] = (uint32_t)(2u * r);          /* gate: a pair's first half */
            pr[2u * (2u * n + r)] = (uint32_t)r;     pr[2u * (2u * n + r) + 1u] = (uint32_t)(2u * r + 1u); /* up: its second */
        }
        if (!sys__memory__write(ctx->family, (void*)(uintptr_t)p_id, pr, (size_t)(8u * 3u * n)))
            return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
        const uint64_t normed_r = rotated ? hmrot_r : hm_r;
        nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)normed_r, (const uint16_t*)(uintptr_t)h1s, (const uint16_t*)(uintptr_t)at[AI_QWEN_3__PRE__NORM],
                            H, n, H, H, AI_QWEN_3__RMS_NORM_EPS, over);
        if (!rotated) nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)hmrot_r, (const uint16_t*)(uintptr_t)hm_r, (const uint16_t*)(uintptr_t)signs, n * H, over);
        nn->nn__expert__rows((uint16_t*)(uintptr_t)logits_r, (const uint8_t*)(uintptr_t)at[AI_QWEN_3__PRE__ROUTER], room[AI_QWEN_3__PRE__ROUTER],
                           (const uint8_t*)(uintptr_t)at[AI_QWEN_3__PRE__ROUTER_LUT], room[AI_QWEN_3__PRE__ROUTER_LUT],
                           (const uint16_t*)(uintptr_t)normed_r, (const uint32_t*)(uintptr_t)p_id, n, v[AI_QWEN_3__PRE__ROUTER_D], E, H, over);
        if (bias != 0u)
            nn->nn__matrix__top_k_biased((uint64_t*)(uintptr_t)(hands + AI_QWEN_3__HAND__PICKS(H, I)), 1ull, row / 8u,
                                            (uint16_t*)(uintptr_t)(hands + 2u * H), row / 2u, (const uint16_t*)(uintptr_t)logits_r,
                                            (const uint16_t*)(uintptr_t)bias, E, K, scale, n);
        else
            nn->nn__matrix__top_k((uint64_t*)(uintptr_t)(hands + AI_QWEN_3__HAND__PICKS(H, I)), 1ull, row / 8u,
                                     (uint16_t*)(uintptr_t)(hands + 2u * H), row / 2u, (const uint16_t*)(uintptr_t)logits_r, E, K, n);
        nn__expert_groups g = {};
        const uint64_t part[3] = {AI_QWEN_3__PRE__SHARED_GATE, AI_QWEN_3__PRE__SHARED_UP, AI_QWEN_3__PRE__SHARED_LOGIT};
        for (uint64_t q = 0u; q < 3u; ++q) {
            g.codes[q] = at[part[q]]; g.luts[q] = at[part[q] + 1u]; g.d[q] = sd;
            g.out_rows[q] = q == 2u ? 1u : I;
            g.out_at[q] = q == 2u ? n * 2u * I : 0u;
            g.pairs_at[q] = q == 2u ? 0u : (q + 1u) * n; g.pairs[q] = n;
        }
        g.count = ungated ? 2u : 3u;
        nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu_r, g, (const uint16_t*)(uintptr_t)hmrot_r, (const uint32_t*)(uintptr_t)p_id, H, over);
        nn->nn__matrix__silu_multiply((uint16_t*)(uintptr_t)act_r, (const uint16_t*)(uintptr_t)gu_r, n, I, over);
        nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)actr_r, (const uint16_t*)(uintptr_t)act_r, (const uint16_t*)(uintptr_t)signs, n * I, over);
        if (!ungated) nn->nn__vector__sigmoid_fp16_fp16((uint16_t*)(uintptr_t)sig_r, (const uint16_t*)(uintptr_t)(gu_r + 2u * n * 2u * I), n, over);
        nn->nn__matrix__copy((uint16_t*)(uintptr_t)hands, row / 2u, (const uint16_t*)(uintptr_t)hmrot_r, H, H, n);
        nn->nn__matrix__copy((uint16_t*)(uintptr_t)(hands + 2u * H + 2u * AI_QWEN_3__HAND__WEIGHTS), row / 2u,
                                (const uint16_t*)(uintptr_t)actr_r, I, I, n);
        if (!ungated)
            nn->nn__matrix__copy((uint16_t*)(uintptr_t)(hands + 2u * H + 2u * K), row / 2u, (const uint16_t*)(uintptr_t)sig_r, 1u, 1u, n);
        return nn_abi__answer__operand(&argv[2]);
    }
    for (uint64_t t = 0u; t < n; ++t) {
        const uint64_t h1 = h1s + 2u * t * H, hand = hands + t * row;
        const uint64_t hmrot = hand, w = hand + 2u * H, sactr = w + 2u * AI_QWEN_3__HAND__WEIGHTS;
        const uint64_t normed = rotated ? hmrot : hm;
        if (rotated) nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)normed, (const uint16_t*)(uintptr_t)h1, (const uint16_t*)(uintptr_t)at[AI_QWEN_3__PRE__NORM], H, AI_QWEN_3__RMS_NORM_EPS, over);
        else nn->nn__vector__rmsnorm_hadamard_rotate((uint16_t*)(uintptr_t)hmrot, (uint16_t*)(uintptr_t)hm, (const uint16_t*)(uintptr_t)h1,   /* the rotation with the norm */
                                   (const uint16_t*)(uintptr_t)at[AI_QWEN_3__PRE__NORM], (const uint16_t*)(uintptr_t)signs, H, AI_QWEN_3__RMS_NORM_EPS, over);
        nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)logits, (const uint8_t*)(uintptr_t)at[AI_QWEN_3__PRE__ROUTER], room[AI_QWEN_3__PRE__ROUTER],
                               (const uint8_t*)(uintptr_t)at[AI_QWEN_3__PRE__ROUTER_LUT], room[AI_QWEN_3__PRE__ROUTER_LUT],
                               (const uint16_t*)(uintptr_t)normed, v[AI_QWEN_3__PRE__ROUTER_D], E, H, over);
        if (bias != 0u)
            nn->nn__vector__top_k_biased((uint64_t*)(uintptr_t)(hand + AI_QWEN_3__HAND__PICKS(H, I)), 1ull, (uint16_t*)(uintptr_t)w,
                                       (const uint16_t*)(uintptr_t)logits, (const uint16_t*)(uintptr_t)bias, E, K, scale);
        else
            nn->nn__vector__top_k((uint64_t*)(uintptr_t)(hand + AI_QWEN_3__HAND__PICKS(H, I)), 1ull, (uint16_t*)(uintptr_t)w,
                                (const uint16_t*)(uintptr_t)logits, E, K);
        nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)sgu, sh, (const uint16_t*)(uintptr_t)hmrot, H, over);
        nn->nn__matrix__silu_multiply((uint16_t*)(uintptr_t)sact, (const uint16_t*)(uintptr_t)sgu, 1u, I, over);
        nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)sactr, (const uint16_t*)(uintptr_t)sact, (const uint16_t*)(uintptr_t)signs, I, over);
        if (!ungated) nn->nn__vector__sigmoid_fp16_fp16((uint16_t*)(uintptr_t)(w + 2u * K), (const uint16_t*)(uintptr_t)(sgu + 2u * 2u * I), 1u, over);
    }
    return nn_abi__answer__operand(&argv[2]);
}

/* `(ai_qwen_3__post_expert_rows h1s hands routed planes outs n)` -> `outs`: `post_expert` for each of `n` rows. */
static sys__heap_node ai_qwen_3__post_expert_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t h1s = 0, h1_room = 0, hands = 0, hands_room = 0, routed = 0, routed_room = 0, outs = 0, out_room = 0;
    if (!sys__heap_node__carries_reference(argv[3].dtype) || !sys__node_array__is(argv[3].args[0]) || argv[5].dtype != SYS__KIND__VALUE_INT
     || !nn__primitives__room(&argv[0], &h1s, &h1_room) || !nn__primitives__room(&argv[1], &hands, &hands_room)
     || !nn__primitives__room(&argv[2], &routed, &routed_room) || !nn__primitives__room(&argv[4], &outs, &out_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_QWEN_3__POST__TABLE], room[AI_QWEN_3__POST__TABLE], v[AI_QWEN_3__POST__TABLE];
    if (!ai_qwen_3__table__zzpackage_read(argv[3].args[0], AI_QWEN_3__POST__HIDDEN, AI_QWEN_3__POST__TABLE, at, room, v))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const uint64_t H = v[AI_QWEN_3__POST__HIDDEN], I = v[AI_QWEN_3__POST__INTER], K = v[AI_QWEN_3__POST__TOP_K], n = argv[5].args[0];
    const uint64_t row = AI_QWEN_3__HAND__ROW(H, I, K);
    uint64_t one = 0u;
    if (H == 0u || I == 0u || K > AI_QWEN_3__HAND__WEIGHTS || H > (1ull << 24) || I > (1ull << 24) || n == 0u || n > AI_QWEN_3__ROWS_MAX
     || !nn__primitives__fits(n * H, h1_room) || !nn__primitives__fits(n * H, routed_room) || !nn__primitives__fits(n * H, out_room)
     || hands_room / row < n
     || !ai_qwen_3__moe__zzprivate_shared_one(argv[3].args[0], &one) || (one == 0u && K == AI_QWEN_3__HAND__WEIGHTS))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    nn__matrix_groups sh = {};
    sh.codes[0] = at[AI_QWEN_3__POST__SHARED_DOWN]; sh.luts[0] = at[AI_QWEN_3__POST__SHARED_DOWN_LUT];
    sh.rows[0] = H; sh.d[0] = v[AI_QWEN_3__POST__SHARED_D]; sh.count = 1u;
    nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)outs, (const uint16_t*)(uintptr_t)h1s, (const uint16_t*)(uintptr_t)routed, n * H, over);
    /* the shared expert's down over every row in one launch (NN-238): a row's activation and gate a hand row after the last's
     *   (a hand row is 8-byte whole, so its stride in halves is whole), the constant one a single weight for all; each row the
     *   one-row door's answer. A width with no rows door, a launch a row. */
    const uint64_t w0 = hands + 2u * H, sactr0 = w0 + 2u * AI_QWEN_3__HAND__WEIGHTS, gate0 = one != 0u ? one : w0 + 2u * K;
    const uint64_t gate_stride = one != 0u ? 0u : row / 2u;
    if (sh.d[0] == 8u)
        nn->nn__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16((uint16_t*)(uintptr_t)outs, H, sh, (const uint16_t*)(uintptr_t)sactr0, row / 2u,
                                                                    (const uint16_t*)(uintptr_t)gate0, gate_stride, (const uint16_t*)(uintptr_t)outs, H, H, I, n, over);
    else if (sh.d[0] == 4u)
        nn->nn__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16((uint16_t*)(uintptr_t)outs, H, sh, (const uint16_t*)(uintptr_t)sactr0, row / 2u,
                                                                    (const uint16_t*)(uintptr_t)gate0, gate_stride, (const uint16_t*)(uintptr_t)outs, H, H, I, n, over);
    else
        for (uint64_t t = 0u; t < n; ++t) {
            const uint64_t out = outs + 2u * t * H, hand = hands + t * row, w = hand + 2u * H, sactr = w + 2u * AI_QWEN_3__HAND__WEIGHTS;
            nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16((uint16_t*)(uintptr_t)out, sh, (const uint16_t*)(uintptr_t)sactr,
                                              (const uint16_t*)(uintptr_t)(one != 0u ? one : w + 2u * K), (const uint16_t*)(uintptr_t)out, H, I, over);
        }
    /* the shared expert's mask over every row: a row's activation and gate are a hand row after the last's */
    const uint64_t f = ai_qwen_3__moe__zzprivate_mask_shared(nn, over, argv[3].args[0], AI_QWEN_3__POST__MASK, outs,
                                                             w0 + 2u * AI_QWEN_3__HAND__WEIGHTS, w0 + 2u * K, n, row / 2u, H, I);
    if (f != 0u) return sys__engine__abi__error(f);
    return nn_abi__answer__operand(&argv[4]);
}

/* The routed experts' mask over a chunk's picks (▶ nn's `nn__routed__rows_mask`): a dot each, in the picks' order, spread
 * onto its pick's sum through the down pairs. */
typedef struct ai_qwen_3__moe__rows_mask { uint64_t mk[3], mroom[3], H, I, E; } ai_qwen_3__moe__rows_mask;
static uint64_t ai_qwen_3__moe__zzprivate_rows_mask(void* model, sys__engine__ctx* ctx, uint64_t P, const uint32_t* expert_of,
                                                    uint64_t actr, uint64_t weights, uint64_t down_pairs, uint64_t sums) {
    const ai_qwen_3__moe__rows_mask* m = (const ai_qwen_3__moe__rows_mask*)model;
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    if (!nn__primitives__fits(m->H, m->mroom[0]) || !nn__primitives__fits(m->E * m->I, m->mroom[1]) || m->mroom[2] < 8u * P)
        return AI_QWEN_3__MOE__FAULT_TABLE;
    if (!sys__memory__write(ctx->family, (void*)(uintptr_t)m->mk[2], expert_of, 4u * P)) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    const uint64_t s = m->mk[2] + 4u * P;
    nn->nn__vector__rank_1_dots((float*)(uintptr_t)s, (const uint16_t*)(uintptr_t)m->mk[1], (const uint32_t*)(uintptr_t)m->mk[2],
                      (const uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)weights, 0, P, m->I, m->I, 1u);
    nn->nn__matrix__rank_1_spread((float*)(uintptr_t)sums, (const uint16_t*)(uintptr_t)m->mk[0], (const float*)(uintptr_t)s,
                        (const uint32_t*)(uintptr_t)(down_pairs + 4u), P, m->H, 2u);
    return 0u;
}

/* `(ai_qwen_3__experts_rows hands planes routed n [nn__expert_tier])` -> `routed`: for each of `n` hand rows, Σ_j w_j · down_j(
 * swiglu(gate_up_j(x))) over its picks, a row of `routed` each, as nn runs a chunk's routed experts (▶ nn's
 * `nn__routed__rows`): EXPERT-MAJOR, each expert the chunk used run once over the rows that picked it — on the CPU in
 * integers, a card's tier's exactly. `planes` is the experts table with the chunk's scratch in place of a position's. */
static sys__heap_node ai_qwen_3__experts_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u && argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t hands = 0, h_room = 0, routed = 0, r_room = 0;
    if (!nn__primitives__room(&argv[0], &hands, &h_room) || !nn__primitives__room(&argv[2], &routed, &r_room)
     || !sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0]) || argv[3].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t table = argv[1].args[0];
    uint64_t at[AI_QWEN_3__EXP__TABLE], room[AI_QWEN_3__EXP__TABLE], v[AI_QWEN_3__EXP__TABLE];
    if (!ai_qwen_3__table__zzpackage_read(table, AI_QWEN_3__EXP__LAYER, AI_QWEN_3__EXP__BACKING, at, room, v))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const uint64_t H = v[AI_QWEN_3__EXP__HIDDEN], I = v[AI_QWEN_3__EXP__INTER], E = v[AI_QWEN_3__EXP__EXPERTS];
    const uint64_t K = v[AI_QWEN_3__EXP__TOP_K], n = argv[3].args[0], row = AI_QWEN_3__HAND__ROW(H, I, K);
    if (H == 0u || I == 0u || K == 0u || K > E || K > AI_QWEN_3__HAND__WEIGHTS || H > (1ull << 24) || I > (1ull << 24)
     || n == 0u || n > AI_QWEN_3__SLICE_ROWS_MAX || h_room / row < n || !nn__primitives__fits(n * H, r_room))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    ai_qwen_3__moe__rows_mask mask = {};
    bool masked = false;
    if (!ai_qwen_3__table__zzpackage_mask(table, AI_QWEN_3__EXP__MASK, mask.mk, mask.mroom, &masked))
        return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    mask.H = H; mask.I = I; mask.E = E;
    nn__expert_tier tier;
    bool tier_ok = true;
    const bool holds = ai_qwen_3__moe__zzprivate_tier(argv, argc, 4u, v[AI_QWEN_3__EXP__LAYER], &tier, &tier_ok);
    if (!tier_ok) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    /* a prompt's rows exact, or A on either side where the table says A (▶ AI_QWEN_3__EXP__INT8) */
    uint64_t arithmetic = 0u;
    if (sys__node_array__length(table) > AI_QWEN_3__EXP__INT8) {
        const sys__heap_node f = sys__node_array__borrow(table, AI_QWEN_3__EXP__INT8);
        if (f.dtype != SYS__KIND__VALUE_INT || (f.args[0] != 0u && f.args[0] != 3u))
            return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
        arithmetic = f.args[0];
    }
    nn__routed r;
    if (!ai_qwen_3__moe__zzprivate_routed(table, at, room, v, arithmetic, &r)) return sys__engine__abi__error(AI_QWEN_3__MOE__FAULT_TABLE);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t f = nn__routed__rows(ctx, nn, &r, hands, n, holds ? &tier : 0, routed,
                                        masked ? ai_qwen_3__moe__zzprivate_rows_mask : 0, &mask);
    return f != 0u ? sys__engine__abi__error(f) : nn_abi__answer__operand(&argv[2]);
}

SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__pre_expert__zzabi_adapter,  ai_qwen_3__pre_expert__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__experts__zzabi_adapter,     ai_qwen_3__experts__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__experts_sum__zzabi_adapter, ai_qwen_3__experts_sum__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__post_expert__zzabi_adapter, ai_qwen_3__post_expert__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__prefetch__zzabi_adapter,    ai_qwen_3__prefetch__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__experts_up__zzabi_adapter,   ai_qwen_3__experts_up__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__experts_down__zzabi_adapter, ai_qwen_3__experts_down__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__pre_expert_rows__zzabi_adapter,  ai_qwen_3__pre_expert_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__experts_rows__zzabi_adapter,     ai_qwen_3__experts_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_3__post_expert_rows__zzabi_adapter, ai_qwen_3__post_expert_rows__zzabi_apply)

#endif /* SILVANN__PACKAGES_AI_QWEN_3_CPU_OPCODES_MOE__ABI_CUH */
