#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_HYPER__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_HYPER__ABI_CUH
/* ══ THE HYPER-CONNECTION, ON THE PROGRAM'S SIDE ═════════════════════════════════════════════════════
 * A residual of `mult` streams, collapsed into a sublayer's input and mixed again after it — GLM 5.3 Flash's, its streams
 * halves, and DeepSeek V4's, its streams floats (the `_fp32` words: a sink token's pass fp16's range). The arithmetic is
 * the door's (`gpu/kernels/kernels.cuh`); here the operands are checked. */

#include "../doors.cuh"

/* The operands of `nn__vector__attention_hyper_connection_pre` and `nn__vector__attention_hyper_connection_pre_fp32`, the streams and
 * `out` `width` bytes an element, into `at` and `room` (six each), and the widths: 0, or the fault to answer with. */
static inline uint64_t nn__hyper__zzprivate_pre_operands(const sys__heap_node* argv, unsigned argc, uint64_t width, uint64_t* at,
                                                         uint64_t* room, uint64_t* hidden, uint64_t* mult, uint64_t* iters) {
    if (argc != 11u) return SYS__OPCODES__FAULT_ARITY;
    for (unsigned i = 0u; i < 6u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return nn__primitives__room_refusal(&argv[i], SYS__OPCODES__FAULT_TYPE);
    if (argv[6].dtype != SYS__KIND__VALUE_INT || argv[7].dtype != SYS__KIND__VALUE_INT || argv[8].dtype != SYS__KIND__VALUE_INT
     || argv[9].dtype != SYS__KIND__VALUE_FLOAT || argv[10].dtype != SYS__KIND__VALUE_FLOAT)
        return SYS__OPCODES__FAULT_TYPE;
    *hidden = argv[6].args[0]; *mult = argv[7].args[0]; *iters = argv[8].args[0];
    if (*hidden == 0ull || *hidden > (1ull << 24) || *mult == 0ull || *mult > NN__HYPER__MULT_MAX || *iters == 0ull || *iters > 256ull)
        return SYS__OPCODES__FAULT_TYPE;
    const uint64_t mix = NN__HYPER__MIX(*mult), n = *mult * *hidden;
    if (width * n > room[0] || !nn__primitives__fits(mix * n, room[1]) || !nn__primitives__fits(mix, room[2])
     || !nn__primitives__fits(3ull, room[3]) || width * *hidden > room[4] || 2ull * mix * 4ull > room[5])
        return NN__PRIMITIVES__FAULT_BOUNDS;
    return 0u;
}

/* `(nn__vector__attention_hyper_connection_pre streams map biases scales out mix hidden stream_count iterations norm_epsilon
 * epsilon)` — RETIRED ONCE COMPOSABLE (→ its logits, then pre, the macro composing them): the sublayer's input into
 * `out` (hidden halves), and `pre`, `post` and `comb` into `mix` for `nn__vector__attention_hyper_connection_post` — twice (2
 * + stream_count)·stream_count floats, the map's logits passing through its second half between the door's two
 * launches. `map` is the map, (2 + stream_count)·stream_count rows of stream_count·hidden halves; `biases` its (2 +
 * stream_count)·stream_count biases; `scales` its three scales. */
static sys__heap_node nn_abi__vector__attention_hyper_connection_pre(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    uint64_t at[6] = {0}, room[6] = {0}, hidden = 0, mult = 0, iters = 0;
    const uint64_t f = nn__hyper__zzprivate_pre_operands(argv, argc, 2ull, at, room, &hidden, &mult, &iters);
    if (f != 0u) return sys__engine__abi__error(f);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_hyper_connection_logits((float*)(uintptr_t)at[5] + NN__HYPER__MIX(mult), (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                        hidden, mult, (float)sys__heap_node__real(argv[9].args[0]));
    nn->nn__vector__attention_hyper_connection_pre((uint16_t*)(uintptr_t)at[4], (float*)(uintptr_t)at[5], (const uint16_t*)(uintptr_t)at[0],
                     (const uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[3], hidden, mult, iters,
                     (float)sys__heap_node__real(argv[10].args[0]), ctx->fault_word);
    return nn_abi__answer__operand(&argv[4]);
}

/* `(nn__vector__attention_hyper_connection_pre_fp32 streams map biases scales out mix hidden stream_count iterations
 * norm_epsilon epsilon)` — RETIRED ONCE COMPOSABLE (→ its logits, then pre, the macro composing them): the same, the
 * streams floats and the sublayer's input into `out` as floats (hidden of them): a sink token's collapse is as large as
 * its streams until it is normed (`nn__vector__rmsnorm_fp32_fp16_fp16`). */
static sys__heap_node nn_abi__vector__attention_hyper_connection_pre_fp32(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    uint64_t at[6] = {0}, room[6] = {0}, hidden = 0, mult = 0, iters = 0;
    const uint64_t f = nn__hyper__zzprivate_pre_operands(argv, argc, 4ull, at, room, &hidden, &mult, &iters);
    if (f != 0u) return sys__engine__abi__error(f);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_hyper_connection_logits_fp32((float*)(uintptr_t)at[5] + NN__HYPER__MIX(mult), (const float*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                             hidden, mult, (float)sys__heap_node__real(argv[9].args[0]));
    nn->nn__vector__attention_hyper_connection_pre_fp32((float*)(uintptr_t)at[4], (float*)(uintptr_t)at[5], (const float*)(uintptr_t)at[0],
                          (const uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[3], hidden, mult, iters,
                          (float)sys__heap_node__real(argv[10].args[0]));
    return nn_abi__answer__operand(&argv[4]);
}

/* The operands of `nn__vector__attention_hyper_connection_post` and `nn__vector__attention_hyper_connection_post_fp32`, the streams
 * and `out` `width` bytes an element: 0, or the fault to answer with. */
static inline uint64_t nn__hyper__zzprivate_post_operands(const sys__heap_node* argv, unsigned argc, uint64_t width, uint64_t* at,
                                                          uint64_t* room, uint64_t* hidden, uint64_t* mult) {
    if (argc != 6u) return SYS__OPCODES__FAULT_ARITY;
    for (unsigned i = 0u; i < 4u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return nn__primitives__room_refusal(&argv[i], SYS__OPCODES__FAULT_TYPE);
    if (argv[4].dtype != SYS__KIND__VALUE_INT || argv[5].dtype != SYS__KIND__VALUE_INT) return SYS__OPCODES__FAULT_TYPE;
    *hidden = argv[4].args[0]; *mult = argv[5].args[0];
    if (*hidden == 0ull || *hidden > (1ull << 24) || *mult == 0ull || *mult > NN__HYPER__MULT_MAX) return SYS__OPCODES__FAULT_TYPE;
    if (width * *mult * *hidden > room[0] || !nn__primitives__fits(*hidden, room[1])
     || NN__HYPER__MIX(*mult) * 4ull > room[2] || width * *mult * *hidden > room[3])
        return NN__PRIMITIVES__FAULT_BOUNDS;
    return 0u;
}

/* `(nn__vector__attention_hyper_connection_post streams sublayer_output mix out hidden stream_count)` — stream j becomes
 * `post_j · sublayer_output + Σ_i comb_ij · stream_i`, into `out`, which may be `streams`. */
static sys__heap_node nn_abi__vector__attention_hyper_connection_post(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    uint64_t at[4] = {0}, room[4] = {0}, hidden = 0, mult = 0;
    const uint64_t f = nn__hyper__zzprivate_post_operands(argv, argc, 2ull, at, room, &hidden, &mult);
    if (f != 0u) return sys__engine__abi__error(f);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_hyper_connection_post((uint16_t*)(uintptr_t)at[3], (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                      (const float*)(uintptr_t)at[2], hidden, mult, ctx->fault_word);
    return nn_abi__answer__operand(&argv[3]);
}

/* `(nn__vector__attention_hyper_connection_post_fp32 streams sublayer_output mix out hidden stream_count)` — the same, the
 * streams and `out` floats, `sublayer_output` halves. */
static sys__heap_node nn_abi__vector__attention_hyper_connection_post_fp32(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    uint64_t at[4] = {0}, room[4] = {0}, hidden = 0, mult = 0;
    const uint64_t f = nn__hyper__zzprivate_post_operands(argv, argc, 4ull, at, room, &hidden, &mult);
    if (f != 0u) return sys__engine__abi__error(f);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_hyper_connection_post_fp32((float*)(uintptr_t)at[3], (const float*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                           (const float*)(uintptr_t)at[2], hidden, mult);
    return nn_abi__answer__operand(&argv[3]);
}

/* `(nn__vector__attention_hyper_connection_collapse_fp32 streams mix out hidden stream_count)` — the streams (floats)
 * collapsed into `out` (floats) by the `pre` weights `mix` already holds (its first `stream_count` floats):
 * DeepSeek-V4's sites, each collapsing by the weights its previous site computed. */
static sys__heap_node nn_abi__vector__attention_hyper_connection_collapse_fp32(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[3] = {0}, room[3] = {0};
    for (unsigned i = 0u; i < 3u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[3].dtype != SYS__KIND__VALUE_INT || argv[4].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t hidden = argv[3].args[0], mult = argv[4].args[0];
    if (hidden == 0ull || hidden > (1ull << 24) || mult == 0ull || mult > NN__HYPER__MULT_MAX) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (4ull * mult * hidden > room[0] || mult * 4ull > room[1] || 4ull * hidden > room[2])
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_hyper_connection_collapse_fp32((float*)(uintptr_t)at[2], (const float*)(uintptr_t)at[1], (const float*)(uintptr_t)at[0], hidden, mult);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__matrix__attention_hyper_connection_pre_fp32 streams map biases scales out mix hidden stream_count iterations
 * norm_epsilon epsilon rows)` — `nn__vector__attention_hyper_connection_pre_fp32` for `rows` rows in two launches: row
 * `t`'s streams `stream_count · hidden` floats on, its collapse `hidden` floats on in `out`, its weights a record of
 * twice (2 + stream_count)·stream_count floats on in `mix` — what `nn__matrix__attention_hyper_connection_post_fp32`
 * reads. The map, its biases and its scales are every row's. */
static sys__heap_node nn_abi__matrix__attention_hyper_connection_pre_fp32(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 12u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[6] = {0}, room[6] = {0};
    for (unsigned i = 0u; i < 6u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[6].dtype != SYS__KIND__VALUE_INT || argv[7].dtype != SYS__KIND__VALUE_INT || argv[8].dtype != SYS__KIND__VALUE_INT
     || argv[9].dtype != SYS__KIND__VALUE_FLOAT || argv[10].dtype != SYS__KIND__VALUE_FLOAT || argv[11].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t hidden = argv[6].args[0], mult = argv[7].args[0], iters = argv[8].args[0], rows = argv[11].args[0];
    if (hidden == 0ull || hidden > (1ull << 24) || mult == 0ull || mult > NN__HYPER__MULT_MAX || iters == 0ull || iters > 256ull
     || rows == 0ull || rows > (1ull << 24))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t mix = NN__HYPER__MIX(mult), n = mult * hidden;
    if (4ull * rows * n > room[0] || !nn__primitives__fits(mix * n, room[1]) || !nn__primitives__fits(mix, room[2])
     || !nn__primitives__fits(3ull, room[3]) || 4ull * rows * hidden > room[4] || rows * 2ull * mix * 4ull > room[5])
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__matrix__attention_hyper_connection_logits_fp32((float*)(uintptr_t)at[5] + mix, (const float*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                                                           hidden, mult, (float)sys__heap_node__real(argv[9].args[0]), rows, 2ull * mix);
    nn->nn__matrix__attention_hyper_connection_pre_fp32((float*)(uintptr_t)at[4], (float*)(uintptr_t)at[5], (const float*)(uintptr_t)at[0],
                                                        (const uint16_t*)(uintptr_t)at[2], (const uint16_t*)(uintptr_t)at[3], hidden, mult, iters,
                                                        (float)sys__heap_node__real(argv[10].args[0]), rows, 2ull * mix);
    return nn_abi__answer__operand(&argv[4]);
}

/* `(nn__matrix__attention_hyper_connection_post_fp32 streams sublayer_output mix out hidden stream_count rows)` —
 * `nn__vector__attention_hyper_connection_post_fp32` for `rows` rows in one launch: row `t`'s streams and `out`
 * `stream_count · hidden` floats on, its sublayer's output `hidden` halves on, its weights the record
 * `nn__matrix__attention_hyper_connection_pre_fp32` left in `mix`. `out` may be `streams`. */
static sys__heap_node nn_abi__matrix__attention_hyper_connection_post_fp32(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 7u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[4] = {0}, room[4] = {0};
    for (unsigned i = 0u; i < 4u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[4].dtype != SYS__KIND__VALUE_INT || argv[5].dtype != SYS__KIND__VALUE_INT || argv[6].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t hidden = argv[4].args[0], mult = argv[5].args[0], rows = argv[6].args[0];
    if (hidden == 0ull || hidden > (1ull << 24) || mult == 0ull || mult > NN__HYPER__MULT_MAX || rows == 0ull || rows > (1ull << 24))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t mix = NN__HYPER__MIX(mult);
    if (4ull * rows * mult * hidden > room[0] || !nn__primitives__fits(rows * hidden, room[1]) || rows * 2ull * mix * 4ull > room[2]
     || 4ull * rows * mult * hidden > room[3])
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__matrix__attention_hyper_connection_post_fp32((float*)(uintptr_t)at[3], (const float*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                                                         (const float*)(uintptr_t)at[2] + mult, 2ull * mix, (const float*)(uintptr_t)at[2] + 2ull * mult,
                                                         2ull * mix, hidden, mult, rows);
    return nn_abi__answer__operand(&argv[3]);
}

/* `(nn__vector__engram_gate_fp32 streams key_value weights hidden stream_count epsilon)` — DeepSeek-V4's n-gram memory's
 * write: each of the `stream_count` streams (floats) takes the value (`key_value`'s last `hidden` halves) gated by how
 * well it matches its key (`key_value`'s first `stream_count · hidden`), `weights` the gate's maps' product a row a
 * stream. In place. ▶ the door in `gpu/kernels/kernels.cuh`. */
static sys__heap_node nn_abi__vector__engram_gate_fp32(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[3] = {0}, room[3] = {0};
    for (unsigned i = 0u; i < 3u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[3].dtype != SYS__KIND__VALUE_INT || argv[4].dtype != SYS__KIND__VALUE_INT || argv[5].dtype != SYS__KIND__VALUE_FLOAT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t hidden = argv[3].args[0], mult = argv[4].args[0];
    if (hidden == 0ull || hidden > (1ull << 24) || mult == 0ull || mult > NN__HYPER__MULT_MAX) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (4ull * mult * hidden > room[0] || !nn__primitives__fits((mult + 1ull) * hidden, room[1])
     || !nn__primitives__fits(mult * hidden, room[2]))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__engram_gate_fp32((float*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[2], hidden, mult,
                            (float)sys__heap_node__real(argv[5].args[0]));
    return nn_abi__answer__operand(&argv[0]);
}

/* `(nn__vector__attention_kimi_delta_step state convolved forget_beta dt_bias a_log gate norm_weight out heads head_dimension
 * forget_lower_bound epsilon)` — one step of Kimi Delta Attention, every head: `convolved` is q · k · v after their
 * conv, `forget_beta` the forget gate's projection (heads·head_dim) then the β logits (heads) — the two gemvs' outputs
 * side by side, which keeps the verb inside the bridge's twelve arguments — `dt_bias` and `a_log` the gate's
 * parameters, `gate` the output gate's projection, `norm_weight` the gated norm's weight (head_dim). The state (heads ·
 * head_dim² floats) is read and written in place. ▶ the door in `gpu/kernels/kernels.cuh`. */
static sys__heap_node nn_abi__vector__attention_kimi_delta_step(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 12u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at[8] = {0}, room[8] = {0};
    for (unsigned i = 0u; i < 8u; ++i)
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[8].dtype != SYS__KIND__VALUE_INT || argv[9].dtype != SYS__KIND__VALUE_INT
     || argv[10].dtype != SYS__KIND__VALUE_FLOAT || argv[11].dtype != SYS__KIND__VALUE_FLOAT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t heads = argv[8].args[0], d = argv[9].args[0];
    if (heads == 0ull || heads > (1ull << 16) || d == 0ull || d > 1024ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t n = heads * d;
    if (heads * d * d * 4ull > room[0] || !nn__primitives__fits(3ull * n, room[1]) || !nn__primitives__fits(n + heads, room[2])
     || !nn__primitives__fits(n, room[3]) || !nn__primitives__fits(heads, room[4]) || !nn__primitives__fits(n, room[5])
     || !nn__primitives__fits(d, room[6]) || !nn__primitives__fits(n, room[7]))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__attention_kimi_delta_step((float*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1], (const uint16_t*)(uintptr_t)at[2],
                    (const uint16_t*)(uintptr_t)(at[2] + 2ull * n), (const uint16_t*)(uintptr_t)at[3], (const uint16_t*)(uintptr_t)at[4],
                    (const uint16_t*)(uintptr_t)at[5], (const uint16_t*)(uintptr_t)at[6], (uint16_t*)(uintptr_t)at[7], heads, d,
                    (float)sys__heap_node__real(argv[10].args[0]), (float)sys__heap_node__real(argv[11].args[0]), ctx->fault_word);
    return nn_abi__answer__operand(&argv[7]);
}

SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_kimi_delta_step)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_hyper_connection_pre)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_hyper_connection_post)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_hyper_connection_pre_fp32)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_hyper_connection_post_fp32)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_hyper_connection_collapse_fp32)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__attention_hyper_connection_pre_fp32)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__attention_hyper_connection_post_fp32)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__engram_gate_fp32)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_HYPER__ABI_CUH */
