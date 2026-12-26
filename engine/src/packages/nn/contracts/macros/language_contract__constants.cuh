#ifndef SILVANN__PACKAGES_NN_CONTRACTS_MACROS_LANGUAGE_CONTRACT__CONSTANTS_CUH
#define SILVANN__PACKAGES_NN_CONTRACTS_MACROS_LANGUAGE_CONTRACT__CONSTANTS_CUH

/* This file needs nothing: a macro body names nothing until something expands it.
 * ══ THE NAMES A PROGRAM WRITES FOR nn's NUMBERS ══════════════════════════════════════════════════════
 * A row a name and the number it stands for; the composer writes the number where a program writes the name. ⚖
 * 2026-12-05 *"it should be nn__vector__datatype__fp16 tho so it reads javalike, and so is nn__buffer__datatype__vector"*:
 * a buffer's datatype, and a vector's and a matrix's — one list, ⚖ *"it should have the same data types as the vector"*;
 * ⚖ 2026-12-06 *"go with tq1…tq8, double underscore before the typed part"* — TurboQuant's widths spelled tq1 … tq8.
 * ▶ `contracts/objects/primitives.cuh`.
 * ⚖ 2026-12-10 *"keep NMDT"*: and a fault word, where nn's own defuns raise it —
 * `(sys__object__create sys__error nn__matrix__fault__datatype)`, a generic's refusal of a pair with no typed word. */
#define nn__LANGUAGE_CONTRACT__CONSTANTS(X, PKG)                                                     \
    X(PKG, "nn__buffer__datatype__vector", NN__BUFFER__DATATYPE_VECTOR)                              \
    X(PKG, "nn__buffer__class__resid", NN__BUFFER__RESID) \
    X(PKG, "nn__buffer__class__main", NN__BUFFER__MAIN) \
    X(PKG, "nn__buffer__class__attn_out", NN__BUFFER__ATTN_OUT) \
    X(PKG, "nn__buffer__class__logits", NN__BUFFER__LOGITS) \
    X(PKG, "nn__buffer__class__partials", NN__BUFFER__PARTIALS) \
    X(PKG, "nn__buffer__class__result", NN__BUFFER__RESULT) \
    X(PKG, "nn__buffer__class__experts", NN__BUFFER__EXPERTS) \
    X(PKG, "nn__buffer__class__table", NN__BUFFER__TABLE) \
    X(PKG, "nn__element_cache__mode__pipeline", NN__ELEMENT_CACHE__MODE_PIPELINE) \
    X(PKG, "nn__element_cache__mode__tensor", NN__ELEMENT_CACHE__MODE_TENSOR) \
    X(PKG, "nn__vector__datatype__fp16", NN__DATATYPE_FP16) \
    X(PKG, "nn__vector__datatype__fp32", NN__DATATYPE_FP32) \
    X(PKG, "nn__vector__datatype__byte", NN__DATATYPE_BYTE) \
    X(PKG, "nn__vector__datatype__int32", NN__DATATYPE_INT32) \
    X(PKG, "nn__vector__datatype__tq1", NN__DATATYPE_TQ1) \
    X(PKG, "nn__vector__datatype__tq2", NN__DATATYPE_TQ2) \
    X(PKG, "nn__vector__datatype__tq3", NN__DATATYPE_TQ3) \
    X(PKG, "nn__vector__datatype__tq4", NN__DATATYPE_TQ4) \
    X(PKG, "nn__vector__datatype__tq5", NN__DATATYPE_TQ5) \
    X(PKG, "nn__vector__datatype__tq8", NN__DATATYPE_TQ8) \
    X(PKG, "nn__vector__datatype__tqfp16", NN__DATATYPE_TQFP16) \
    X(PKG, "nn__vector__datatype__tqint8", NN__DATATYPE_TQINT8) \
    X(PKG, "nn__matrix__datatype__fp16", NN__DATATYPE_FP16) \
    X(PKG, "nn__matrix__datatype__fp32", NN__DATATYPE_FP32) \
    X(PKG, "nn__matrix__datatype__tq1", NN__DATATYPE_TQ1) \
    X(PKG, "nn__matrix__datatype__tq2", NN__DATATYPE_TQ2) \
    X(PKG, "nn__matrix__datatype__tq3", NN__DATATYPE_TQ3) \
    X(PKG, "nn__matrix__datatype__tq4", NN__DATATYPE_TQ4) \
    X(PKG, "nn__matrix__datatype__tq5", NN__DATATYPE_TQ5) \
    X(PKG, "nn__matrix__datatype__tq8", NN__DATATYPE_TQ8) \
    X(PKG, "nn__matrix__datatype__tqfp16", NN__DATATYPE_TQFP16) \
    X(PKG, "nn__matrix__datatype__tqint8", NN__DATATYPE_TQINT8) \
    X(PKG, "nn__matrix__fault__datatype", NN__MATRIX__FAULT_DATATYPE) \
    X(PKG, "nn__products__exact", NN__PRODUCTS__CONTRACT_EXACT) \
    X(PKG, "nn__products__step__round", NN__PRODUCTS__STEP_ROUND) \
    X(PKG, "nn__products__step__bias", NN__PRODUCTS__STEP_BIAS) \
    X(PKG, "nn__products__step__scale_feature", NN__PRODUCTS__STEP_SCALE_FEATURE) \
    X(PKG, "nn__products__step__scale_position", NN__PRODUCTS__STEP_SCALE_POSITION) \
    X(PKG, "nn__products__step__softplus", NN__PRODUCTS__STEP_SOFTPLUS) \
    X(PKG, "nn__products__step__sigmoid", NN__PRODUCTS__STEP_SIGMOID) \
    X(PKG, "nn__products__fastfloat", NN__PRODUCTS__CONTRACT_FAST_FLOAT) \
    X(PKG, "nn__products__fastint8", NN__PRODUCTS__CONTRACT_FAST_INT8) \
    X(PKG, "nn__products__step__scale", NN__PRODUCTS__STEP_SCALE) \
    X(PKG, "nn__products__step__silu", NN__PRODUCTS__STEP_SILU) \
    X(PKG, "nn__products__step__tanh", NN__PRODUCTS__STEP_TANH) \
    X(PKG, "nn__products__step__softcap", NN__PRODUCTS__STEP_SOFTCAP) \
    X(PKG, "nn__products__step__accumulate", NN__PRODUCTS__STEP_ACCUMULATE) \
    X(PKG, "nn__products__step__decay", NN__PRODUCTS__STEP_DECAY) \
    X(PKG, "nn__products__step__gate_sigmoid", NN__PRODUCTS__STEP_GATE_SIGMOID) \
    X(PKG, "nn__products__step__gate_silu", NN__PRODUCTS__STEP_GATE_SILU) \
    X(PKG, "nn__products__step__gate", NN__PRODUCTS__STEP_GATE) \
    X(PKG, "nn__products__step__softmax_partial", NN__PRODUCTS__STEP_SOFTMAX_PARTIAL) \
    X(PKG, "nn__products__mode__causal", NN__PRODUCTS__MODE_CAUSAL) \
    X(PKG, "nn__products__mode__transposed", NN__PRODUCTS__MODE_TRANSPOSED)

#endif /* SILVANN__PACKAGES_NN_CONTRACTS_MACROS_LANGUAGE_CONTRACT__CONSTANTS_CUH */
