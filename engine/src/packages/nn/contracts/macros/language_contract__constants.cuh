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
    X(PKG, "nn__matrix__datatype__fp16", NN__DATATYPE_FP16) \
    X(PKG, "nn__matrix__datatype__fp32", NN__DATATYPE_FP32) \
    X(PKG, "nn__matrix__datatype__tq1", NN__DATATYPE_TQ1) \
    X(PKG, "nn__matrix__datatype__tq2", NN__DATATYPE_TQ2) \
    X(PKG, "nn__matrix__datatype__tq3", NN__DATATYPE_TQ3) \
    X(PKG, "nn__matrix__datatype__tq4", NN__DATATYPE_TQ4) \
    X(PKG, "nn__matrix__datatype__tq5", NN__DATATYPE_TQ5) \
    X(PKG, "nn__matrix__datatype__tq8", NN__DATATYPE_TQ8) \
    X(PKG, "nn__matrix__datatype__tqfp16", NN__DATATYPE_TQFP16) \
    X(PKG, "nn__matrix__fault__datatype", NN__MATRIX__FAULT_DATATYPE)

#endif /* SILVANN__PACKAGES_NN_CONTRACTS_MACROS_LANGUAGE_CONTRACT__CONSTANTS_CUH */
