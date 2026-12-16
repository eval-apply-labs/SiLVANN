#ifndef SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CONTRACTS_MACROS_LANGUAGE_CONTRACT__VERBS_CUH
#define SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CONTRACTS_MACROS_LANGUAGE_CONTRACT__VERBS_CUH
/* This file needs nothing: a macro body names nothing until something expands it. */
/* ══ ai_baidu__ernie_5_5's VERBS — ERNIE 5.5's own ════════════════════════════════════════════════════════════════
 * A layer's application is two verbs around its experts', the one place it hands the evaluator a choice: where they
 * run (▶ `contracts/objects/layer.cuh`). The routed experts are nn's routine; the verb is this model's: its table, its
 * handed input, its activation's caps (▶ `contracts/objects/experts.cuh`). */
/* The function the dispatch runs for one of these rows: the adapter the row names. */
#define ai_baidu__ernie_5_5__LANGUAGE_CONTRACT__ADAPTER(ADAPTER)  ADAPTER
#define ai_baidu__ernie_5_5__LANGUAGE_CONTRACT__VERBS(X, PKG)                                                      \
    X(PKG, 0, "ai_baidu__ernie_5_5__experts", ai_baidu__ernie_5_5__experts__zzabi_adapter, AI_BAIDU__ERNIE_5_5__EXPERTS) \
    X(PKG, 1, "ai_baidu__ernie_5_5__before_experts", ai_baidu__ernie_5_5__before_experts__zzabi_adapter, AI_BAIDU__ERNIE_5_5__BEFORE_EXPERTS) \
    X(PKG, 2, "ai_baidu__ernie_5_5__after_experts", ai_baidu__ernie_5_5__after_experts__zzabi_adapter, AI_BAIDU__ERNIE_5_5__AFTER_EXPERTS) \
    X(PKG, 3, "ai_baidu__ernie_5_5__experts_rows", ai_baidu__ernie_5_5__experts_rows__zzabi_adapter, AI_BAIDU__ERNIE_5_5__EXPERTS_ROWS) \
    X(PKG, 4, "ai_baidu__ernie_5_5__dense_layer", ai_baidu__ernie_5_5__dense_layer__zzabi_adapter, AI_BAIDU__ERNIE_5_5__DENSE_LAYER) \
    X(PKG, 5, "ai_baidu__ernie_5_5__head", ai_baidu__ernie_5_5__head__zzabi_adapter, AI_BAIDU__ERNIE_5_5__HEAD) \
    X(PKG, 6, "ai_baidu__ernie_5_5__before_experts_rows", ai_baidu__ernie_5_5__before_experts_rows__zzabi_adapter, AI_BAIDU__ERNIE_5_5__BEFORE_EXPERTS_ROWS) \
    X(PKG, 7, "ai_baidu__ernie_5_5__after_experts_rows", ai_baidu__ernie_5_5__after_experts_rows__zzabi_adapter, AI_BAIDU__ERNIE_5_5__AFTER_EXPERTS_ROWS) \
    X(PKG, 8, "ai_baidu__ernie_5_5__dense_layer_rows", ai_baidu__ernie_5_5__dense_layer_rows__zzabi_adapter, AI_BAIDU__ERNIE_5_5__DENSE_LAYER_ROWS) \
    X(PKG, 9, "ai_baidu__ernie_5_5__experts_sum", ai_baidu__ernie_5_5__experts_sum__zzabi_adapter, AI_BAIDU__ERNIE_5_5__EXPERTS_SUM) \
    X(PKG, 10, "ai_baidu__ernie_5_5__experts_rows_sum", ai_baidu__ernie_5_5__experts_rows_sum__zzabi_adapter, AI_BAIDU__ERNIE_5_5__EXPERTS_ROWS_SUM)

#endif /* SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CONTRACTS_MACROS_LANGUAGE_CONTRACT__VERBS_CUH */
