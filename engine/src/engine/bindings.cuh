#ifndef SILVANN__ENGINE_BINDINGS_CUH
#define SILVANN__ENGINE_BINDINGS_CUH
/* ══ THE BINDINGS OBJECT — "the environment becomes simply a pointer" (architect) ═══════════════════════
 * ⭐ THE ENVIRONMENT IS ONE OBJECT, NOT LOOSE LOCALS: it is `sys__closure_bindings`, an object in the package with
 *   its own header, its own rows and its own verbs, and the evaluator is handed a reference to it.
 * ⭐ AND THE EVALUATOR'S ARGUMENT COUNT IS HELD DOWN. It is
 *   `engine__eval(uint64_t bindings, uint64_t program, sys__heap_node* computing_base)`: three, and the
 *   third is the computing base the worker is running on, handed straight through to `apply` so a verb can
 *   reach it. HOLD IT THERE — a field added to the bindings object reaches every verb for nothing, while
 *   an argument added to the evaluator is carried through every step of every program (`REASONED`).
 *   ⛳ The signature IS the claim, so re-derive it: `grep -n 'engine__eval(' engine/eval.cuh`.
 * ⛔⛔ NOTHING NAMES THE STRUCT BELOW. `grep -rn engine__bindings` over the tree finds its definition and
 *   nothing else; `engine__eval_paged_arm` has two hits, both in this file.
 * ⛳ IT IS LEFT STANDING BECAUSE THE ARGUMENT IN IT IS WORTH READING — the argument-count discipline and
 *   the absent return address are decisions about the evaluator, not about this type, and they outlive
 *   their carrier. The struct itself is a question for the architect and not a thing to remove
 *   unattended. */
struct engine__eval_paged_arm;

struct engine__bindings {
    engine__eval_paged_arm* arm;    /* the environment is `sys__closure_bindings` — see above              */
    /* ⛳ the RETURN ADDRESS is deliberately ABSENT: the caller places the returned value, which is the
     *   architect's *"this prevents us randomly trusting a return address."* */
};

#endif /* SILVANN__ENGINE_BINDINGS_CUH */
