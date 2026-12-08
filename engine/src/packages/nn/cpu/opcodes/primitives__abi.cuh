#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_PRIMITIVES__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_PRIMITIVES__ABI_CUH
/* ══ THE NORMALISATIONS, ON THE PROGRAM'S SIDE ════════════════════════════════════════════════════════
 * Each checks its operands exactly as its body in `primitives__impl.cuh` did and hands the arithmetic to
 * its door, on the calling worker's silicon. ▶ `vector__abi.cuh` for the shape and the refusals. */

#include "../doors.cuh"

/* ── `out[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]` ────────────────────────────────────────────
 * ⛔⛔ THE SUM IS TAKEN IN ONE PASS BEFORE ANYTHING IS WRITTEN, AND THAT ORDER IS LOAD-BEARING WHEN THE
 * CALLER ALIASES `x` AND `out` — which it will, because normalising in place is what a model does.
 * Writing as it went would fold already-scaled elements back into a sum that is still being taken, and
 * the answer would be wrong by an amount that depends on the length. ⇒ ★ A FUSED LOOP IS NOT A FASTER
 * TWO-PASS LOOP WHEN ONE OF ITS OPERANDS IS ITS OWN OUTPUT.
 * ⛳ THE ACCUMULATOR IS `float` AND NOT `double`, DELIBERATELY: the reference this is checked against
 * reduces in fp32 too, and a wider accumulator here would make the oracle disagree with the thing it is
 * supposed to agree with. ⚠ It is also the less accurate choice, and that is a real trade — a model's
 * hidden dim is thousands of terms. It is what the old tree does. */
/* The norm's operands: `values` of `datatype` (argument 0), `weight` (1) and `out` (3) fp16 of its length, `epsilon` a
 * real (2) — fp16 values through the `rmsnorm` door, fp32 ones through `nn__vector__rmsnorm_fp32_fp16_fp16`. A length of zero has no mean. */
static inline sys__heap_node nn__vector__zzprivate_rmsnorm(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx,
                                                           uint64_t datatype) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[2].dtype != SYS__KIND__VALUE_FLOAT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const unsigned values_index[1] = { 0u }, halves_index[2] = { 1u, 3u };
    uint64_t values_at[1] = { 0ull }, halves_at[2] = { 0ull, 0ull }, length = 0ull, halves_length = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, values_index, 1u, datatype, values_at, &length);
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, halves_index, 2u, NN__DATATYPE_FP16, halves_at, &halves_length);
    if (fault_reason == 0ull && halves_length != length) fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason == 0ull && (length == 0ull || length > (1ull << 32))) fault_reason = NN__PRIMITIVES__FAULT_BOUNDS;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const float epsilon = (float)sys__heap_node__real(argv[2].args[0]);
    if (datatype == NN__DATATYPE_FP32)
        nn->nn__vector__rmsnorm_fp32_fp16_fp16((uint16_t*)(uintptr_t)halves_at[1], (const float*)(uintptr_t)values_at[0],
                            (const uint16_t*)(uintptr_t)halves_at[0], length, epsilon, ctx->fault_word);
    else
        nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)halves_at[1], (const uint16_t*)(uintptr_t)values_at[0],
                       (const uint16_t*)(uintptr_t)halves_at[0], length, epsilon, ctx->fault_word);
    return nn_abi__answer__operand(&argv[3]);
}
/* `(nn__vector__rmsnorm values weight epsilon out)` — `out[i] = values[i] * rsqrt(mean(values^2) + epsilon) *
 * weight[i]`, the typed operator the values' datatype names: fp16 or fp32 values, the weight and out fp16 of their
 * length. `epsilon` is the small number added to the mean of the squares before the root, so a vector of zeros does not
 * divide by zero: the model's own, its config's rms_norm_eps, a real and not defaulted — a default would be one model's
 * number standing in for every other's. A length of zero has no mean, and is refused. */
static sys__heap_node nn_abi__vector__rmsnorm(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    uint64_t at = 0ull, datatype = 0ull, length = 0ull;
    if (argc == 4u && nn__vector__zzpackage_operand(&argv[0], &at, &datatype, &length) == 0ull && datatype == NN__DATATYPE_FP32)
        return nn__vector__zzprivate_rmsnorm(argv, argc, ctx, NN__DATATYPE_FP32);
    return nn__vector__zzprivate_rmsnorm(argv, argc, ctx, NN__DATATYPE_FP16);
}
/* `(nn__vector__rmsnorm_fp16_fp16_fp16 values weight epsilon out)` — an fp16 vector normed into an fp16 vector of its length. */
static sys__heap_node nn_abi__vector__rmsnorm_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_rmsnorm(argv, argc, ctx, NN__DATATYPE_FP16);
}
/* `(nn__vector__rmsnorm_fp32_fp16_fp16 values weight epsilon out)` — an fp32 vector normed into an fp16 vector of its length: a
 * hyper-connection's collapse, as large as its streams until it is normed (▶ nn__vector__attention_hyper_connection_pre_fp32). */
static sys__heap_node nn_abi__vector__rmsnorm_fp32_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_rmsnorm(argv, argc, ctx, NN__DATATYPE_FP32);
}

SYS__ENGINE__ABI__ENTRY(nn_abi__vector__rmsnorm)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__rmsnorm_fp16_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__rmsnorm_fp32_fp16_fp16)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_PRIMITIVES__ABI_CUH */
