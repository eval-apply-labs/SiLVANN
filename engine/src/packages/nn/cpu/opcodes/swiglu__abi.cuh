#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_SWIGLU__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_SWIGLU__ABI_CUH
/* ══ THE SwiGLU COMBINE, ON THE PROGRAM'S SIDE ═══════════════════════════════════════════════════════
 * The checks are its body's in `swiglu__impl.cuh`, with its own fault word; the arithmetic is the door's.
 * ▶ `vector__abi.cuh` for the shape and the refusals. */

#include "../doors.cuh"

/* `out[i] = silu(gate[i]) · up[i]` over three fp16 vectors of one length — the body `nn__vector__silu_multiply` and
 * `nn__swiglu__combine` share. */
static sys__heap_node nn__swiglu__zzprivate_silu_multiply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t g_at = 0, u_at = 0, o_at = 0, g_room = 0, u_room = 0, o_room = 0;
    if (!nn__primitives__room(&argv[0], &g_at, &g_room)
     || !nn__primitives__room(&argv[1], &u_at, &u_room)
     || !nn__primitives__room(&argv[2], &o_at, &o_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const sys__heap_node* vectors[3] = { &argv[0], &argv[1], &argv[2] };
    uint64_t n = 0ull;
    const uint64_t fault_reason = nn__primitives__same_length(vectors, 3u, NN__DATATYPE_FP16, &n);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__silu_multiply((uint16_t*)(uintptr_t)o_at, (const uint16_t*)(uintptr_t)g_at, (const uint16_t*)(uintptr_t)u_at, n,
                          ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__vector__silu_multiply gate:vector up:vector out:vector)` — RETIRED ONCE COMPOSABLE (→ silu, then
 * pointwise_multiply, the macro composing them): `out[i] = silu(gate[i]) · up[i]`, silu(x) = x / (1 + exp(−x)), over
 * three fp16 vectors of one length: a SwiGLU MLP's activation, named as the chain of its operations; answers out. ⚖
 * 2026-12-06 *"retire combine for silu__multiply"* · *"make it so it respects the order of the actions"*: the chain one
 * method word, its operations in the order they happen. */
static sys__heap_node nn_abi__vector__silu_multiply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__swiglu__zzprivate_silu_multiply(argv, argc, ctx);
}

/* `(nn__swiglu__combine gate up out)` — MARKED FOR RETIREMENT (→ nn__vector__silu_multiply): `out[i] = silu(gate[i]) *
 * up[i]` over three fp16 vectors of one length, answering OUT. */
static sys__heap_node nn_abi__swiglu__combine(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__swiglu__zzprivate_silu_multiply(argv, argc, ctx);
}

/* An fp16 vector of gates then ups, and out an fp16 vector half its length: their addresses and out's length. 0, or the
 * refusal — another datatype (NPDT), gates and ups not twice out's length (NPLN). */
static inline uint64_t nn__swiglu__zzprivate_gate_up(const sys__heap_node* gate_up, const sys__heap_node* out,
                                                     uint64_t* gate_up_at, uint64_t* out_at, uint64_t* length) {
    uint64_t gate_up_datatype = 0ull, gate_up_length = 0ull, out_datatype = 0ull, room = 0ull;
    if (!nn__primitives__shape(gate_up, &gate_up_datatype, &gate_up_length) || !nn__primitives__room(gate_up, gate_up_at, &room)
        || !nn__primitives__shape(out, &out_datatype, length) || !nn__primitives__room(out, out_at, &room))
        return SYS__OPCODES__FAULT_TYPE;
    if (gate_up_datatype != NN__DATATYPE_FP16 || out_datatype != NN__DATATYPE_FP16) return NN__PRIMITIVES__FAULT_DATATYPE;
    if (*length == 0ull || gate_up_length != 2ull * *length) return NN__PRIMITIVES__FAULT_LENGTH;
    return 0ull;
}

/* `(nn__vector__clamp_silu_multiply gate_up:vector limit:float out:vector)` — RETIRED ONCE COMPOSABLE (→ clamp, silu,
 * then pointwise_multiply, the macro composing them): GLM's activation, named as the chain of its operations:
 * `silu(min(gate, limit)) · clamp(up, −limit, limit)`, `gate_up` the gates then the ups, each as long as out; answers
 * out. ⚖ 2026-12-06 *"rename the other two ones in the same way as a chain of operations"*. */
static sys__heap_node nn_abi__vector__clamp_silu_multiply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[1].dtype != SYS__KIND__VALUE_FLOAT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t gate_up_at = 0ull, out_at = 0ull, n = 0ull;
    const uint64_t fault_reason = nn__swiglu__zzprivate_gate_up(&argv[0], &argv[2], &gate_up_at, &out_at, &n);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__clamp_silu_multiply((uint16_t*)(uintptr_t)out_at, (const uint16_t*)(uintptr_t)gate_up_at, 1ull, n,
                          (float)sys__heap_node__real(argv[1].args[0]), ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__vector__softcap_silu_multiply gate_up:vector gate_cap:float up_cap:float out:vector)` — RETIRED ONCE COMPOSABLE
 * (→ scale, tanh, sigmoid, then pointwise_multiply, the macro composing them): Inkling 2's activation, named as the
 * chain of its operations: `gate_cap·tanh(gate / gate_cap) · σ(gate) · up_cap·tanh(up / up_cap)`, `gate_up` the gates
 * then the ups, each as long as out; answers out. What nn's routed experts compute where a model's `nn__routed` has
 * caps: the same door, for a program and for its check. A cap not above 0 refused (NPBN). */
static sys__heap_node nn_abi__vector__softcap_silu_multiply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[1].dtype != SYS__KIND__VALUE_FLOAT || argv[2].dtype != SYS__KIND__VALUE_FLOAT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const float gate_cap = (float)sys__heap_node__real(argv[1].args[0]), up_cap = (float)sys__heap_node__real(argv[2].args[0]);
    if (!(gate_cap > 0.0f) || !(up_cap > 0.0f)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    uint64_t gate_up_at = 0ull, out_at = 0ull, n = 0ull;
    const uint64_t fault_reason = nn__swiglu__zzprivate_gate_up(&argv[0], &argv[3], &gate_up_at, &out_at, &n);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__softcap_silu_multiply((uint16_t*)(uintptr_t)out_at, (const uint16_t*)(uintptr_t)gate_up_at, 1ull, n, gate_cap, up_cap,
                             ctx->fault_word);
    return nn_abi__answer__operand(&argv[3]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__swiglu__combine)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__silu_multiply)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__softcap_silu_multiply)

/* `(nn__matrix__softcap_silu_multiply gate_up gate_cap up_cap out)` — `nn__vector__softcap_silu_multiply` over each row
 * of an fp16 matrix in one launch: a row of `gate_up` its gates then its ups, each as long as a row of `out`, an fp16
 * matrix of its rows. Answers `out`. A cap not above 0 refused (NPBN). */
static sys__heap_node nn_abi__matrix__softcap_silu_multiply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[1].dtype != SYS__KIND__VALUE_FLOAT || argv[2].dtype != SYS__KIND__VALUE_FLOAT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const float gate_cap = (float)sys__heap_node__real(argv[1].args[0]), up_cap = (float)sys__heap_node__real(argv[2].args[0]);
    if (!(gate_cap > 0.0f) || !(up_cap > 0.0f)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    nn__matrix__read_out gate_up, out;
    uint64_t fault_reason = nn__matrix__read(&argv[0], &gate_up);
    if (fault_reason == 0ull) fault_reason = nn__matrix__read(&argv[3], &out);
    if (fault_reason == 0ull && (gate_up.vector || out.vector)) fault_reason = NN__MATRIX__FAULT_NOT;
    if (fault_reason == 0ull && (gate_up.datatype != NN__DATATYPE_FP16 || out.datatype != NN__DATATYPE_FP16)) fault_reason = NN__MATRIX__FAULT_DATATYPE;
    if (fault_reason == 0ull && (gate_up.rows != out.rows || gate_up.cols != 2ull * out.cols)) fault_reason = NN__MATRIX__FAULT_SHAPE;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__softcap_silu_multiply((uint16_t*)(uintptr_t)out.data_at, (const uint16_t*)(uintptr_t)gate_up.data_at, out.rows, out.cols, gate_cap,
                                          up_cap, ctx->fault_word);
    return nn_abi__answer__operand(&argv[3]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__softcap_silu_multiply)

SYS__ENGINE__ABI__ENTRY(nn_abi__vector__clamp_silu_multiply)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_SWIGLU__ABI_CUH */
