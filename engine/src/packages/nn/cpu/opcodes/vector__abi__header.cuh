#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_VECTOR__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_VECTOR__ABI__HEADER_CUH
/* ══ THE ADAPTER — HOW A PROGRAM REACHES A NEW-ABI VERB THROUGH THE EVALUATOR ════════════════════════
 */

/* The ruled ABI is
 *     sys__heap_node verb(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
 * and the evaluator's dispatch calls `APPLY(base, form)` — a generated switch in
 * `sys__heap_object__apply` in `sys/cpu/heap_object__impl.cuh`. This file is the bridge between the two shapes.
 *
 * ⛳ THE ADAPTER IS SCAFFOLDING AND SHOULD NOT SURVIVE. It exists so ONE verb can be moved at a time
 * while the other 64 keep working — if the evaluator's dispatch were changed to the new shape wholesale,
 * every verb would have to move in one commit and a failure would have 65 candidate causes. When the
 * last verb has moved, the dispatch calls the new shape directly and this file is deleted.
 */

/* ⛳ `sys__engine__ctx` AND `sys__engine__ctx_current` ARE NOT DECLARED HERE — they live in `sys/verb_abi.cuh`, which
 * is where the verb BOUNDARY lives. ⇒ ★ the boundary belongs to the language, not to the package that
 * happened to need it first; a second copy here is "typedef redefinition with different types". */

#define nn_abi__vector__error sys__engine__abi__error   /* sys/verb_abi.cuh owns it */

/* The verbs, in the ruled shape, and their adapters.
 * ⛳ THE ADAPTER IS DECLARED IN THE HEADER PHASE AND DEFINED IN THE BODY PHASE, like every verb here.
 * ⛔ IT HAS TO BE: the dispatch switch is expanded inside `sys/cpu/heap_object__impl.cuh`, which the
 * registry includes BEFORE nn's bodies — so a definition alone is "use of undeclared identifier" at a
 * line in somebody else's package. */
static sys__heap_node nn_abi__vector__add(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__add);
static sys__heap_node nn_abi__vector__add_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__add_fp16_fp16_fp16);
static sys__heap_node nn_abi__vector__add_fp32_fp32_fp32(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__add_fp32_fp32_fp32);
static sys__heap_node nn_abi__vector__datatype(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__datatype);
static sys__heap_node nn_abi__vector__length(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__length);
static sys__heap_node nn_abi__vector__zero(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__zero);
static sys__heap_node nn_abi__vector__copy(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__copy);
static sys__heap_node nn_abi__vector__convert_fp16_fp32(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert_fp16_fp32);
static sys__heap_node nn_abi__vector__exp(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__exp);
static sys__heap_node nn_abi__vector__exp_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__exp_fp16_fp16);
static sys__heap_node nn_abi__vector__softplus(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__softplus);
static sys__heap_node nn_abi__vector__softplus_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__softplus_fp16_fp16);
static sys__heap_node nn_abi__vector__tanh(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__tanh);
static sys__heap_node nn_abi__vector__tanh_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__tanh_fp16_fp16);
static sys__heap_node nn_abi__vector__softmax(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__softmax);
static sys__heap_node nn_abi__vector__softmax_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__softmax_fp16_fp16);
static sys__heap_node nn_abi__vector__sigmoid(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__sigmoid);
static sys__heap_node nn_abi__vector__sigmoid_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__sigmoid_fp16_fp16);
static sys__heap_node nn_abi__vector__l2_normalize(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__l2_normalize);
static sys__heap_node nn_abi__vector__l2_normalize_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__l2_normalize_fp16_fp16);
static sys__heap_node nn_abi__convolution__step(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__convolution__step);
static sys__heap_node nn_abi__vector__gate_tanh(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__gate_tanh);
static sys__heap_node nn_abi__vector__pointwise_multiply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__pointwise_multiply);
static sys__heap_node nn_abi__vector__pointwise_multiply_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__pointwise_multiply_fp16_fp16_fp16);
static sys__heap_node nn_abi__vector__scale(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__scale);
static sys__heap_node nn_abi__vector__scale_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__scale_fp16_fp16);
static sys__heap_node nn_abi__vector__scale_by_element(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__scale_by_element);
static sys__heap_node nn_abi__vector__scale_by_element_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__scale_by_element_fp16_fp16_fp16);
static sys__heap_node nn_abi__vector__top_k(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__top_k);
static sys__heap_node nn_abi__vector__top_k_biased(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__top_k_biased);
static sys__heap_node nn_abi__vector__top_k_scored(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__top_k_scored);
static sys__heap_node nn_abi__vector__top_k_scored_pair(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__top_k_scored_pair);
static sys__heap_node nn_abi__matrix__top_k_scored_pair(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__top_k_scored_pair);
static sys__heap_node nn_abi__vector__attention_index_pool(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_index_pool);
static sys__heap_node nn_abi__vector__multimax(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__multimax);
static sys__heap_node nn_abi__matrix__rmsnorm(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__rmsnorm);
static sys__heap_node nn_abi__vector__penalize(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__penalize);
static sys__heap_node nn_abi__matrix__l2_clip(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__l2_clip);
static sys__heap_node nn_abi__matrix__from_vectors(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__from_vectors);
static sys__heap_node nn_abi__matrix__top_k(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__top_k);

static sys__heap_node nn_abi__vector__quotient(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__quotient);
static sys__heap_node nn_abi__vector__remainder(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__remainder);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_VECTOR__ABI__HEADER_CUH */
