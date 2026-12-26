#ifndef SILVANN__PACKAGES_NN_CONTRACTS_MACROS_LANGUAGE_CONTRACT__VERBS_CUH
#define SILVANN__PACKAGES_NN_CONTRACTS_MACROS_LANGUAGE_CONTRACT__VERBS_CUH

/* This file needs nothing: a macro body names nothing until something expands it. */
/* The function the dispatch runs for one of these rows: the adapter the bridge made beside the entry the row names
 * (▶ `SYS__ENGINE__ABI__ENTRY`, `SYS__ENGINE__FORM__ENTRY`). */
#define nn__LANGUAGE_CONTRACT__ADAPTER(ENTRY)  ENTRY##_adapter
#define nn__LANGUAGE_CONTRACT__VERBS(X, PKG)                                                       \
    /* Standing this package up. It is a published word rather than a C entry point the boot knows the */ \
    /* name of, because the boot does not call it — it builds a list of these and evaluates it, which  */ \
    /* is what lets a package decide for itself when among the others it wants to run.                */ \
    X(PKG,  0, "nn__package__init",   nn_abi__package__init,             NN__PACKAGE__INIT)  \
    /* ⭐ THE FIRST WORD A MODEL PROGRAM WILL ACTUALLY CALL. It takes a size and answers a buffer or an \
     * error; which class that size lands in is the pool's business and never the caller's.             */ \
    X(PKG,  1, "nn__buffer__getnew",  nn_abi__buffer__getnew,            NN__BUFFER__GETNEW)  \
    /* ⭐ `cache[layer][token]`, SPELLED WHERE A PROGRAM READS IT. Three integers in — layer, token,     */ \
    /* plane — and a `nn__kv_ref` out. ⚖ *"shielded by an opcode so the deltanet can be masked"*: a     */ \
    /* layer with no KV cache is one arm in here rather than something every caller has to know.       */ \
    X(PKG,  2, "nn__kv__reference",   nn_abi__kv__reference,      NN__KV__REFERENCE)                                                                                                        \
    /* ⭐⭐ THE FIRST ARITHMETIC THIS LANGUAGE HAS EVER PUBLISHED: swiglu's combine, over gate, up and out */ \
    /* — three vectors of one length, answering the out vector so a program can chain it. ⚖ *"let's    */ \
    /* test it with swiglu combine."* It is the middle of the oracle: the two ends are ABI doors and    */ \
    /* this is the only part a reference implementation has to agree with.                              */ \
    X(PKG,  3, "nn__swiglu__combine", nn_abi__swiglu__combine,           NN__SWIGLU__COMBINE)                                             \
    /* THE VECTOR — one position's values, all its heads, its length and its datatype recorded: a verb */ \
    /* that answers one is the vector's. ⚖ *"lets go ahead with the simple opcodes."*: an elementwise  */ \
    /* and a reduction that broadcasts back.                                                           */ \
    X(PKG,  4, "nn__vector__add",  nn_abi__vector__add,                NN__VECTOR__ADD) \
    X(PKG,  5, "nn__vector__rmsnorm", nn_abi__vector__rmsnorm,           NN__VECTOR__RMSNORM) \
    /* THE RESULT — a number a verb writes into a result buffer as one stamped word, read by         */ \
    /* nn__result__read: the largest element's index, a dot product, an element, a draw. ▶           */ \
    /* `contracts/objects/result.cuh`.                                                               */ \
    X(PKG,  6, "nn__result__argmax",  nn_abi__result__argmax,            NN__RESULT__ARGMAX)  \
    /* THE MATRIX — nn's object for a two-dimensional tensor, its shape and its datatype recorded, and   */ \
    /* its verbs: its conversions, its products and its rows. ▶ `contracts/objects/matrix.cuh`.          */ \
    /* ⭐ AND THE ONE THAT MAKES THE COMPRESSION PAY — the matrix is never expanded; each weight is   */ \
    /* decoded into a register and consumed in the same expression.                                     */ \
    X(PKG,  8, "nn__turboquant__gemv",       nn_abi__turboquant__gemv,                 NN__TURBOQUANT__GEMV)     \
    /* ⭐⭐ THE LOAD PROTOCOL — ⚖ *"an abi method that loads an expert is what is needed … the host asks  */ \
    /* for space, the device finds the appropriate slot and hands him a pointer and adds that pointer   */ \
    /* to the pending list, the host writes with DMA and then calls the completion."* THEY ARE VERBS    */ \
    /* AND NOT RAW DOORS because the page index lives in the device heap, so anything that walks it     */ \
    /* runs on the card — the choice was made for us rather than taken.                                 */ \
    /* ⚖ `reserve` TAKES THE TYPE and `assign` takes neither — the type comes out of the   */ \
    /* handed row, put there by the reservation. ⛳ The old argument, that a class was a CONSEQUENCE of  */ \
    /* an expert's bytes and so not the host's to supply, was right while a page held several sizes;    */ \
    /* every expert of a collection is one size now, so bytes determine nothing and the caller must say.*/ \
    X(PKG,  9, "nn__element_cache__reserve", nn_abi__element_cache__reserve,           NN__ELEMENT_CACHE__RESERVE) \
    X(PKG, 10, "nn__element_cache__assign_address",  nn_abi__element_cache__assign_address,            NN__ELEMENT_CACHE__ASSIGN_ADDRESS) \
    X(PKG, 11, "nn__element_cache__revoke",  nn_abi__element_cache__revoke,            NN__ELEMENT_CACHE__REVOKE) \
    /* ⭐ AND THE LIST IS ONLY WORTH HAVING IF SOMEBODY CAN ASK IT — zero means everything reserved was  */ \
    /* published, which is one number standing in for a leak hunt.                                       */ \
    X(PKG, 12, "nn__element_cache__pending",  nn_abi__element_cache__pending,            NN__ELEMENT_CACHE__PENDING) \
    /* ⭐⭐ AND THE ONE THE PROTOCOL NEEDED AND DID NOT HAVE. The index is SPARSE — the boot stands the   */ \
    /* outer array from the model's layer count and the inner arrays are made ON DEMAND, and nothing     */ \
    /* made them. `assign` refused every expert on a freshly booted card. ⇒ ★ A SPARSE INDEX NEEDS A     */ \
    /* WORD THAT SAYS HOW WIDE A LAYER IS, and only the loader knows: the count is in the model's file.  */ \
    X(PKG, 13, "nn__element_cache__layer_create",   nn_abi__element_cache__layer_create,             NN__ELEMENT_CACHE__LAYER_CREATE) \
    /* ⭐⭐ THE JOIN — WHAT LETS AN ARITHMETIC VERB READ A WEIGHT WITHOUT A SECOND COPY OF IT. Until    */ \
    /* this existed the load path put weights in PAGES and every compute verb took an `nn__buffer`      */ \
    /* whose bytes come from the POOL, so a real weight had to be loaded twice to be used once.         */ \
    /* ⛔ IT IS MINTED FROM THE INDEX AND NEVER FROM A RAW ADDRESS: the view looks the element UP at         */ \
    /* `[layer][type][element]` and checks the span lies                                                */ \
    /* inside that expert's OWN slot, so a program can never name memory it was not given.              */ \
    /* ⇒ ★ THE BOUND IS CHECKED BY THE THING THAT KNOWS THE SLOT WIDTH — the same argument that makes   */ \
    /* `assign` take no class.                                                                          */ \
    X(PKG, 14, "nn__element_cache__view",   nn_abi__element_cache__view,             NN__ELEMENT_CACHE__VIEW) \
    /* ⭐⭐ THE ROTATION — `R(v) = H·(S⊙v)`, and it is the GAUSSIAN family's PRECONDITION rather than an */ \
    /* optimisation beside it. A fixed codebook is only correct if every row is Gaussian; a row of      */ \
    /* trained weights is not, and this is what makes it one. ⚖ *"build that quant format with the      */ \
    /* global nf table, fwht row scaler and no block scaler."*                                          */ \
    /* ⛔ THE SIGN FLIP IS FUSED IN AND IS NOT OFFERED SEPARATELY: `H` on its own is also a rotation,    */ \
    /* and a bad one — it maps a Hadamard basis vector to a spike. A caller who can apply half a        */ \
    /* transform gets no error, just a worse distribution that still decodes.                           */ \
    /* ⚖ WHERE `S` COMES FROM IS NOT DECIDED — it arrives as a buffer, so this verb takes no position.  */ \
    X(PKG, 15, "nn__hadamard__rotate", nn_abi__hadamard__rotate,         NN__HADAMARD__ROTATE) \
    /* ⭐⭐⭐ THE MATVEC AT FULL PRECISION — ⚖ *"nn__expert__multiply_fp16 is the verb you are looking  */ \
    /* for."* `(… weights x out rows cols)`, every operand fp16, the accumulator fp32, answering the  */ \
    /* out buffer so a program can chain it. ⛳ IT TAKES NO `lut` AND NO WIDTH, because it has         */ \
    /* neither — which is the whole reason it is a verb of its own rather than the codec at `d == 16`. */ \
    /* ⚖ AND A TABLE WAS TO CHOOSE IT, AND THAT IS v2: *"nn__expert__multiply will be a lisp defun     */ \
    /* that is published by nn and then reworked by nn_tq to add its option … nn will publish a let    */ \
    /* list of key/val that contains the enum and the function that handles it so nn_tq by modifying   */ \
    /* that list can do code injection"*. ⚖ *"let's publish turboquant directly on the     */ \
    /* list and this becomes a v2 concern"*. So the codec's verbs are rows of this list like this one  */ \
    /* (`nn__matrix__convert_tq4_tqfp16`, `nn__turboquant__gemv`), and a program names the verb it means. ⛳      */ \
    /* What the table would wait on when it comes back: its key exists (an expert's type,              */ \
    /* `contracts/objects/expert.cuh`) and its value does not — a type records its bytes, slots and    */ \
    /* anchoring, not whether its slots hold fp16 or a Gaussian width. ▶                               */ \
    /* the archive's `docs/next_release_backlog.md`.                                                   */ \
    X(PKG, 16, "nn__expert__multiply_fp16", nn_abi__expert__multiply_fp16,                 \
      NN__EXPERT__MULTIPLY_FP16)                                                                                  \
    /* ⭐⭐ THE TWO THE ROUTER NEEDS, AND THEY ARE THE LAST TWO THAT CARRY NO DESIGN. A softmax and a  */ \
    /* sigmoid have one definition each and numpy checks them outright — which is exactly why they   */ \
    /* are here and `top-k` is not: top-k has to say WHAT SHAPE its answer takes, and that is a      */ \
    /* ruling. ⇒ ★ "UNAMBIGUOUS" IS A PROPERTY OF THE OUTPUT TYPE, NOT OF THE MATHEMATICS.           */ \
    X(PKG, 17, "nn__vector__softmax", nn_abi__vector__softmax,           NN__VECTOR__SOFTMAX) \
    /* ⛳ `shared_expert_gate` IS WHAT WANTS THIS ONE — `sigmoid(gate) * shared_out`, which `swiglu`  */ \
    /* cannot serve because it fuses its activation into a product of its own.                       */ \
    X(PKG, 18, "nn__vector__sigmoid", nn_abi__vector__sigmoid,           NN__VECTOR__SIGMOID)                                                                                  \
    /* ⭐⭐ THE ELEMENTWISE PRODUCT, AND IT HAS NO CALLER IN THE BUILT MODEL. The MoE block's        */ \
    /* `sigmoid(shared_expert_gate(h)) * shared_expert_output` is a SCALAR times a vector — that      */ \
    /* gate is `nn.Linear(hidden, 1)`, so the `*` is a broadcast and `nn__vector__scale` serves it.   */ \
    /* ⇒ ★ A PYTORCH `*` IS NOT EVIDENCE OF AN ELEMENTWISE OPERATION. ⚖ Kept and flagged.             */ \
    /* ▶ the archive's `docs_history_internal/nn_retired_symbols.md`.                                 */ \
    X(PKG, 19, "nn__vector__pointwise_multiply", nn_abi__vector__pointwise_multiply,       \
      NN__VECTOR__POINTWISE_MULTIPLY)                                                                   \
    /* ⭐⭐ AND THE DOT PRODUCT IS A DIFFERENT VERB, NOT A SECOND NAME. The pointwise product answers */ \
    /* `n` values; this answers ONE. ⇒ ★ TWO OPERATIONS THAT DIFFER IN THE SHAPE OF THEIR ANSWER ARE */ \
    /* TWO VERBS. ⛳ It answers a `sys__value_float`, which a day ago it could not have.              */ \
    X(PKG, 23, "nn__result__dot_product", nn_abi__result__dot_product,                      \
      NN__RESULT__DOT_PRODUCT)                                                                          \
    /* ⭐⭐ ⚖ *"nn__vector__scale is the right verb."* — RULED, and it closes `NN-8`. The  */ \
    /* routed sum is `out += w_j * y_j` with a SCALAR, which `mul` could only do by filling a whole */ \
    /* buffer with one repeated number. ⛔ THE FACTOR COMES FROM A BUFFER because this language has */ \
    /* NO FLOAT LITERAL — `int`, `true`, `false`, `null`, `error` and nothing else.                 */ \
    X(PKG, 20, "nn__vector__scale_by_element", nn_abi__vector__scale_by_element, NN__VECTOR__SCALE_BY_ELEMENT) \
    /* ⭐⭐ AND THE SCALAR FORM, WHICH ONLY BECAME EXPRESSIBLE WHEN `sys` GREW A FLOAT — ⚖ *"get the   */ \
    /* scalar version too."* The two are not redundant: this is for a factor a PROGRAM knows, `_at`   */ \
    /* for one it must READ out of a buffer something upstream computed.                              */ \
    X(PKG, 21, "nn__vector__scale",   nn_abi__vector__scale,             NN__VECTOR__SCALE)   \
    /* ⭐⭐ ⚖ *"a transpose method in nn where you pass a table and it gives you its transposed one."*  */ \
    /* ⛔ IT REFUSES TO WORK IN PLACE — a square matrix swaps pairs and a rectangular one needs a      */ \
    /* cycle walk, so allowing the square case would make the algorithm depend on numbers the call    */ \
    /* site does not show. A matrix verb, fp16 → fp16: ▶ `cpu/opcodes/matrix__abi.cuh`.               */ \
    X(PKG, 22, "nn__matrix__transpose", nn_abi__matrix__transpose,       NN__MATRIX__TRANSPOSE) \
    /* ⭐ THE GATE CHAIN — the three DeltaNet needs and nothing else does yet. ▶ `primitives__header`  */ \
    /* for the transcription of `modeling_qwen3_5_moe.py:621` these three come from.                  */ \
    X(PKG, 25, "nn__vector__softplus", nn_abi__vector__softplus,         NN__VECTOR__SOFTPLUS) \
    X(PKG, 26, "nn__vector__exp",      nn_abi__vector__exp,              NN__VECTOR__EXP)      \
    /* ⛔ A **SUM** OF SQUARES, NOT A MEAN — `nn__vector__rmsnorm` divides by `n` and this does not,    */ \
    /* which on a 128-wide head is a factor of 11.3. HF's own source carries a comment about exactly  */ \
    /* this divergence, which is evidence it catches people.                                          */ \
    X(PKG, 27, "nn__vector__l2_normalize", nn_abi__vector__l2_normalize, NN__VECTOR__L2_NORMALIZE)   \
    /* ⭐⭐ ⚖ *"your at (buf,i) also works, we can have both."* — RULED alongside `top_k`'s  */ \
    /* answer. A verb that hands back INDICES is half an answer until something can spend them, and   */ \
    /* nothing in this package read one element of a buffer. ⚖ *"the return values will be the value  */ \
    /* type of the vector"* ⇒ both answer floats, and the fp16 widening is EXACT.                     */ \
    X(PKG, 28, "nn__result__element_at", nn_abi__result__element_at,             NN__RESULT__ELEMENT_AT)       \
    X(PKG, 29, "nn__vector__elements_at", nn_abi__vector__elements_at,                       \
                                                                          NN__VECTOR__ELEMENTS_AT)         \
    /* ⭐⭐⭐ DELTANET — ⚖ *"i think b is reasonable"*, so the head loop and the five steps live in the */ \
    /* PROGRAM and only what the language cannot express is here. ② and ⑤ are ONE operation called    */ \
    /* twice; ③ is already `scale`+`add`+`scale`; ① and ④ are one fused pass over the state.          */ \
    /* ⛔ THE STATE IS fp32 — the first wide array in `nn` — which is why `matvec_transposed` could    */ \
    /* not serve ⑤: it moves halfwords, and a halfword is not an element of this matrix.              */ \
    X(PKG, 30, "nn__matrix__decay_add_outer", nn_abi__matrix__decay_add_outer,                 \
                                                                          NN__MATRIX__DECAY_ADD_OUTER)     \
    X(PKG, 31, "nn__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16",                                        \
      nn_abi__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16, NN__VECTOR__MATRIX_TRANSPOSE_MULTIPLY_VECTOR_FP32_FP16_FP16) \
    /* ⭐ THE CAUSAL CONV AND ITS ROLLING WINDOW — ⚖ *"the conv state also looks like it is a special */ \
    /* table so let's treat it like one."* Depthwise, 4 taps, 3 columns retained, `silu` fused in     */ \
    /* because the reference's own function takes the activation as an argument and the caller passes */ \
    /* `config.hidden_act`. ⛔ `F.conv1d` IS A CROSS-CORRELATION: `w[0]` multiplies the OLDEST sample. */ \
    X(PKG, 32, "nn__deltanet__conv_step", nn_abi__deltanet__conv_step,                         \
                                                                          NN__DELTANET__CONV_STEP)         \
    /* ⭐⭐⭐ A VIEW INTO A BUFFER — ⚖ *"nn-12 looks like it needs nn__vector__range(vector, start,     */ \
    /* end) to return a vector view."* It is what lets a layer be written as a PROGRAM: the head loop  */ \
    /* cuts one 8192-wide buffer 32 ways and nothing could offset into one. ⛳ NO NEW KIND — it mints   */ \
    /* an `nn__weights`, which `nn__primitives__room` already accepts, so every verb takes it unchanged.*/ \
    X(PKG, 33, "nn__vector__view",    nn_abi__vector__view,             NN__VECTOR__VIEW)   \
    /* ⭐⭐⭐ ⚖ *"now add the zero verb so the boot is a program too."* A conversation's FIRST token    */ \
    /* needs a zeroed state and a zeroed conv window, and `getnew` hands back whatever the pool last  */ \
    /* held. ⛳ ZERO IS THE ONE FILL THAT NEEDS NO WIDTH — all-zero bits are zero at every width, so   */ \
    /* this fp16-counting verb zeroes the fp32 state correctly. `fill(value)` could not.              */ \
    X(PKG, 34, "nn__vector__zero",    nn_abi__vector__zero,              NN__VECTOR__ZERO)    \
    /* ⭐⭐ ⚖ RULED: a value verb answers the BUFFER it wrote its value into, and this is the */ \
    /* one word that turns that into a value — only when the program truly needs the number, as the    */ \
    /* router's expert list does once a layer. ▶ `contracts/objects/result.cuh`.                         */ \
    X(PKG, 35, "nn__result__read",    nn_abi__result__read,              NN__RESULT__READ)    \
    /* ⭐ A BUFFER IN PINNED RAM THE CARD CAN WRITE — where a value verb's `out` belongs, so the read above  */ \
    /* watches it land instead of waiting on the card. ▶ `NN__BUFFER_RAM_CLASS_LIST`.                    */ \
    X(PKG, 36, "nn__buffer__getnew_ram", nn_abi__buffer__getnew_ram,   NN__BUFFER__GETNEW_RAM) \
    /* ⭐ THE ROTATIONS ROPE IS: a head's halves turned pairwise, or its adjacent pairs, by angles. RoPE's own words    */ \
    /* are defuns over them in nn's init.lisp. ▶ `cpu/opcodes/attention__abi.cuh`.                                    */ \
    X(PKG, 37, "nn__vector__rotate_halves", nn_abi__vector__rotate_halves, NN__VECTOR__ROTATE_HALVES) \
    /* ⭐⭐ THE ATTENTION — a query over the positions a cache holds, grouped-query (its scores, their softmax and    */ \
    /* its mix, or a residual a tier at a time), the linear attention that keeps a state in their place (Kimi Delta */ \
    /* Attention's step), and the hyper-connection's mixes of a residual's streams around a sublayer. ⚖ 2026-12-06  */ \
    /* *"add kda and hyperconnection as attention methods, and expand the attention's arguments"*. ▶                */ \
    /* `cpu/opcodes/attention__abi.cuh`, `hyper__abi.cuh`.                                                          */ \
    X(PKG, 38, "nn__vector__attention_decode", nn_abi__vector__attention_decode,       NN__VECTOR__ATTENTION_DECODE) \
    /* ⭐⭐ ROPE — every head of a query or a key rotated at its position, from the cosines and sines its angles make for   */ \
    /* that position: these the angles, its rotations defuns over the vector's (▶ init.lisp).                          */ \
    X(PKG, 39, "nn__vector__rope_angles",    nn_abi__vector__rope_angles,              NN__VECTOR__ROPE_ANGLES) \
    /* ⭐⭐ ⚖ *"in the future we can add residuals"* — attention over several ranges of a cache as one      */ \
    /* softmax: a residual per range, merged two at a time, finished into halves. ▶ the verbs' file.      */ \
    X(PKG, 40, "nn__vector__attention_residual", nn_abi__vector__attention_residual,   NN__VECTOR__ATTENTION_RESIDUAL) \
    X(PKG, 41, "nn__vector__attention_merge",  nn_abi__vector__attention_merge,        NN__VECTOR__ATTENTION_MERGE)  \
    X(PKG, 42, "nn__vector__attention_finish", nn_abi__vector__attention_finish,       NN__VECTOR__ATTENTION_FINISH) \
    /* ⭐⭐ THE ROUTER'S CHOICE — ⚖ *"we need to have a list of some sort, which can give us the top k"*: the */ \
    /* `k` largest into the value words of a node array the program made, their softmax into halves.      */ \
    X(PKG, 43, "nn__vector__top_k",   nn_abi__vector__top_k,             NN__VECTOR__TOP_K) \
    /* ⭐⭐ ONE DELTANET STEP, EVERY HEAD — ⚖ *"i thought we would do a single opcode for the deltanet to     */ \
    /* reduce fragmentation"*: the head loop's eleven verbs a head as one launch, the decay read on the card. */ \
    X(PKG, 45, "nn__vector__delta_update_readout_rmsnorm_gate", nn_abi__vector__delta_update_readout_rmsnorm_gate, \
      NN__VECTOR__DELTA_UPDATE_READOUT_RMSNORM_GATE) \
    /* The loader's counts: reads picks asked for, reads predictions queued, and those a pick then wanted. */ \
    X(PKG, 46, "nn__element_cache__counter", nn_abi__element_cache__counter,   NN__ELEMENT_CACHE__COUNTER)  \
    /* ⭐⭐ THE LRU'S WORDS — ⚖ *"the prefetch and this part should be all nn verbs"*: ask for a node array of   */ \
    /* experts (the missing ones' reads queued on the loader threads), the same as a prediction, and settle  */ \
    /* a layer — wait for its reads and admit them. A `backing` is where the experts are on disk.            */ \
    X(PKG, 47, "nn__element_cache__request", nn_abi__element_cache__request,           NN__ELEMENT_CACHE__REQUEST) \
    X(PKG, 48, "nn__element_cache__prefetch", nn_abi__element_cache__prefetch,         NN__ELEMENT_CACHE__PREFETCH) \
    X(PKG, 49, "nn__element_cache__settle",  nn_abi__element_cache__settle,            NN__ELEMENT_CACHE__SETTLE) \
    /* ⭐ A BUFFER FROM ANOTHER WORKER — ⚖ *"adding a buffer roster on the host so we can move around data between */ \
    /* the cards"*: `(nn__buffer__copy from to bytes)` runs on the worker that receives, `from` read where its    */ \
    /* bytes are — the memory it records — through RAM, after that memory's worker is done.                     */ \
    X(PKG, 50, "nn__buffer__copy",    nn_abi__buffer__copy,              NN__BUFFER__COPY) \
    /* ⭐⭐ THE KV CACHE IN TIERS — ⚖ *"rotated from the start, tq8 for the warm tier … and tq4 for the cold"*: the   */ \
    /* rotation a head at a time, a rotated row quantised as the codec would, and a residual over TurboQuant rows.  */ \
    X(PKG, 51, "nn__hadamard__blocks", nn_abi__hadamard__blocks,         NN__HADAMARD__BLOCKS) \
    X(PKG, 53, "nn__vector__attention_residual_tq", nn_abi__vector__attention_residual_tq, NN__VECTOR__ATTENTION_RESIDUAL_TQ) \
    /* ⭐⭐ THE HYPER-CONNECTION — a residual of several streams (GLM 5.3 Flash, DeepSeek V4): collapsed into a       */ \
    /* sublayer's                                                                                                   */ \
    /* input by a small map of the streams, and mixed again after it. ▶ `cpu/opcodes/hyper__abi.cuh`.               */ \
    X(PKG, 54, "nn__vector__attention_hyper_connection_pre",      nn_abi__vector__attention_hyper_connection_pre,                NN__VECTOR__ATTENTION_HYPER_CONNECTION_PRE) \
    X(PKG, 55, "nn__vector__attention_hyper_connection_post",     nn_abi__vector__attention_hyper_connection_post,               NN__VECTOR__ATTENTION_HYPER_CONNECTION_POST) \
    /* ⭐⭐ KIMI DELTA ATTENTION, ONE STEP (GLM 5.3 Flash's linear attention) — DeltaNet's recurrence with a decay a  */ \
    /* key channel, its forget gate and β made inside, the output gated-rms-normed with a sigmoid. ▶                */ \
    /* `hyper__abi.cuh`.                                                                                            */ \
    X(PKG, 56, "nn__vector__attention_kimi_delta_step",       nn_abi__vector__attention_kimi_delta_step,                 NN__VECTOR__ATTENTION_KIMI_DELTA_STEP) \
    /* ⭐ GLM 5.3's MoE: the router choosing by σ + bias and weighing by σ alone, and the swiglu clamped at a limit. */ \
    X(PKG, 57, "nn__vector__top_k_biased", nn_abi__vector__top_k_biased, NN__VECTOR__TOP_K_BIASED) \
    X(PKG, 58, "nn__vector__clamp_silu_multiply", nn_abi__vector__clamp_silu_multiply,           NN__VECTOR__CLAMP_SILU_MULTIPLY) \
    /* ⭐ MULTI-HEAD LATENT ATTENTION (GLM 5.3, DeepSeek): the query absorbed into the cached latent, the answer     */ \
    /* expanded by each head's value rows — so the cache holds the latent alone and `nn__vector__attention_decode` attends */ \
    /* over it.                                                                                                     */ \
    X(PKG, 59, "nn__vector__attention_absorb", nn_abi__vector__attention_absorb,       NN__VECTOR__ATTENTION_ABSORB) \
    X(PKG, 60, "nn__vector__attention_expand", nn_abi__vector__attention_expand,       NN__VECTOR__ATTENTION_EXPAND) \
    /* A card's tier of experts given its share of a prompt chunk: the rows' picks it takes marked held, for the    */ \
    /* CPUs to skip. ▶ `cpu/opcodes/expert__abi.cuh`.                                                               */ \
    X(PKG, 61, "nn__expert_tier__note", nn_abi__expert_tier__note,      NN__EXPERT_TIER__NOTE) \
    /* 62 is a retired number: a card's tier fed from a disk's cache is one way, and no copy comes back to measure. */ \
    /* The CPUs done with a layer: the promotions held until then go now.                                           */ \
    X(PKG, 63, "nn__expert_tier__written", nn_abi__expert_tier__written, NN__EXPERT_TIER__WRITTEN) \
    /* ⭐ A SAMPLER'S TWO WORDS — the repetition penalty over the logits, in place, and one draw from `top_k`'s      */ \
    /* weights after the top-p cut, its place among them answered as an integer: with `scale` and `top_k` between,  */ \
    /* a program.                                                                                                   */ \
    X(PKG, 64, "nn__vector__penalize", nn_abi__vector__penalize,         NN__VECTOR__PENALIZE) \
    X(PKG, 65, "nn__result__draw",    nn_abi__result__draw,              NN__RESULT__DRAW) \
    /* ⭐ A DENSE MLP, ITS NORM AND ITS RESIDUAL, OVER A PLANE TABLE — a position, and a prompt's rows. A model's    */ \
    /* MLP site when it is SwiGLU behind an RMS norm: Qwen's dense models and Ministral. ▶                          */ \
    /* `cpu/opcodes/mlp__abi.cuh`.                                                                                  */ \
    X(PKG, 66, "nn__vector__mlp",      nn_abi__vector__mlp,                      NN__VECTOR__MLP) \
    X(PKG, 67, "nn__matrix__mlp",       nn_abi__matrix__mlp,                 NN__MATRIX__MLP) \
    /* ⭐ A PROMPT'S ROWS THROUGH A GROUPED-QUERY ATTENTION, ITS NORM AND ITS RESIDUAL, OVER A PLANE TABLE — the     */ \
    /* many-row form of a plain attention's one-position words: Ministral's. ▶ `cpu/opcodes/attention__abi.cuh`.    */ \
    X(PKG, 68, "nn__matrix__attention_layer", nn_abi__matrix__attention_layer,           NN__MATRIX__ATTENTION_LAYER) \
    /* ⭐ A TENSOR-PARALLEL GROUP'S PARTIAL SUMS — a worker joins a group as one of its ranks, and every rank's      */ \
    /* partial is added up a tree onto rank 0 and the sum sent back down it, over the cards' own memory. ▶          */ \
    /* `contracts/objects/partials.cuh`.                                                                            */ \
    X(PKG, 69, "nn__partials__join",  nn_abi__partials__join,            NN__PARTIALS__JOIN) \
    X(PKG, 70, "nn__vector__partials_reduce", nn_abi__vector__partials_reduce,         NN__VECTOR__PARTIALS_REDUCE) \
    /* ⭐ SLOTS LENT TO A COLLECTION (NN-93): a card's tier holding experts in the attention caches' rows a          */ \
    /* conversation has not reached, and how many of them are live as it grows. ▶ `cpu/opcodes/expert__abi.cuh`.    */ \
    X(PKG, 71, "nn__element_cache__borrow",    nn_abi__element_cache__borrow,              NN__ELEMENT_CACHE__BORROW) \
    X(PKG, 72, "nn__element_cache__borrowed_in_use",    nn_abi__element_cache__borrowed_in_use,              NN__ELEMENT_CACHE__BORROWED_IN_USE) \
    /* ⭐ DEEPSEEK-V4's WORDS (NN-95), and GLM 5.3's interleaved rope: a head's tail turned on adjacent pairs and    */ \
    /* back, a softmax whose sum takes a sink, the streams collapsed by an earlier site's weights, and a router     */ \
    /* whose score is a choice. ▶ `cpu/opcodes/attention__abi.cuh`, `hyper__abi.cuh`, `vector__abi.cuh`.            */ \
    X(PKG, 73, "nn__vector__rotate_adjacent_pairs", nn_abi__vector__rotate_adjacent_pairs, NN__VECTOR__ROTATE_ADJACENT_PAIRS) \
    X(PKG, 74, "nn__vector__attention_softmax_sink", nn_abi__vector__attention_softmax_sink, NN__VECTOR__ATTENTION_SOFTMAX_SINK) \
    X(PKG, 75, "nn__vector__attention_hyper_connection_collapse_fp32", nn_abi__vector__attention_hyper_connection_collapse_fp32, NN__VECTOR__ATTENTION_HYPER_CONNECTION_COLLAPSE_FP32) \
    X(PKG, 76, "nn__vector__top_k_scored", nn_abi__vector__top_k_scored, NN__VECTOR__TOP_K_SCORED) \
    /* ⭐ THE ENGRAM — an n-gram memory: a position's n-grams' rows read from the table, and their value gated into  */ \
    /* the residual's streams. ⚖ 2026-12-06 *"also we have two spelling for the engram, consolidate it please"*. ▶  */ \
    /* `contracts/objects/ngram.cuh`, `cpu/opcodes/hyper__abi.cuh`.                                                 */ \
    X(PKG, 77, "nn__vector__engram_gate_fp32", nn_abi__vector__engram_gate_fp32,       NN__VECTOR__ENGRAM_GATE_FP32) \
    X(PKG, 78, "nn__vector__copy",    nn_abi__vector__copy,              NN__VECTOR__COPY) \
    X(PKG, 79, "nn__turboquant__gemv_n", nn_abi__turboquant__gemv_n,    NN__TURBOQUANT__GEMV_N) \
    /* ⭐ A RESIDUAL KEPT AS FLOATS — DeepSeek-V4's streams, whose sink tokens pass fp16's range: the                */ \
    /* hyper-connection's two words over float streams, a vector of floats normed into halves, halves widened into  */ \
    /* floats. ▶ `hyper__abi.cuh`.                                                                                  */ \
    X(PKG, 80, "nn__vector__attention_hyper_connection_pre_fp32", nn_abi__vector__attention_hyper_connection_pre_fp32,           NN__VECTOR__ATTENTION_HYPER_CONNECTION_PRE_FP32) \
    X(PKG, 81, "nn__vector__attention_hyper_connection_post_fp32", nn_abi__vector__attention_hyper_connection_post_fp32,         NN__VECTOR__ATTENTION_HYPER_CONNECTION_POST_FP32) \
    X(PKG, 82, "nn__vector__rmsnorm_fp32_fp16_fp16", nn_abi__vector__rmsnorm_fp32_fp16_fp16,         NN__VECTOR__RMSNORM_FP32_FP16_FP16) \
    X(PKG, 83, "nn__vector__convert_fp16_fp32", nn_abi__vector__convert_fp16_fp32, NN__VECTOR__CONVERT_FP16_FP32) \
    /* ⭐ THE CPUS' EXPERTS REGISTERED WITH A CARD (NN-115): a promotion copied straight from where it lies in RAM.  */ \
    /* ▶ `contracts/objects/expert.cuh`, `cpu/opcodes/expert__abi.cuh`.                                             */ \
    X(PKG, 84, "nn__expert_tier__register", nn_abi__expert_tier__register,         NN__EXPERT_TIER__REGISTER) \
    /* ⭐ A CHUNK'S ROUTER PICKS INTO ITS HAND ROWS: `top_k` over rows, each row's picks as words and weights as     */ \
    /* halves in a buffer of rows, which a CPU worker reads in one copy. ▶ `cpu/opcodes/vector__abi.cuh`.           */ \
    X(PKG, 85, "nn__matrix__top_k", nn_abi__matrix__top_k,     NN__MATRIX__TOP_K) \
    /* ⭐ AN N-GRAM MEMORY'S ROWS IN THE PROGRAM — ⚖ 2026-11-01 *"yes then it makes sense to turn it into an nn      */ \
    /* verb"*: a position's n-grams hashed and their rows read from the table's file, as Flash-Next's and DeepSeek  */ \
    /* V4's hosts did between tokens. ▶ `contracts/objects/ngram.cuh`.                                              */ \
    X(PKG, 86, "nn__matrix__engram_lookup",     nn_abi__matrix__engram_lookup,               NN__MATRIX__ENGRAM_LOOKUP) \
    /* ⭐ INKLING 2's WORDS (NN-207): `tanh`; rows held to a length; and an attention's two halves — its scores as   */ \
    /* they are before a softmax, and the mix — so a model's own addition goes between them: floats added to the    */ \
    /* scores, then the softmax it takes (`nn__vector__attention_softmax_sink`). ▶ `cpu/opcodes/vector__abi.cuh`,          */ \
    /* `attention__abi.cuh`.                                                                                        */ \
    X(PKG, 87, "nn__vector__tanh",    nn_abi__vector__tanh,              NN__VECTOR__TANH) \
    X(PKG, 88, "nn__matrix__l2_clip", nn_abi__matrix__l2_clip,           NN__MATRIX__L2_CLIP) \
    X(PKG, 89, "nn__vector__add_fp32_fp32_fp32", nn_abi__vector__add_fp32_fp32_fp32, NN__VECTOR__ADD_FP32_FP32_FP32) \
    X(PKG, 90, "nn__vector__attention_score", nn_abi__vector__attention_score,       NN__VECTOR__ATTENTION_SCORE) \
    X(PKG, 91, "nn__vector__attention_mix",  nn_abi__vector__attention_mix,            NN__VECTOR__ATTENTION_MIX) \
    /* and its experts' activation, soft-capped — the door nn's routed experts take where a model's has caps.       */ \
    X(PKG, 92, "nn__vector__softcap_silu_multiply", nn_abi__vector__softcap_silu_multiply,     NN__VECTOR__SOFTCAP_SILU_MULTIPLY) \
    /* THE CONVOLUTION — a short causal convolution's step, a launch; the two rows after it are a gate between two  */ \
    /* vectors and a few queries' mix over a few states as wide as the model, a launch each.                        */ \
    X(PKG, 93, "nn__convolution__step", nn_abi__convolution__step, NN__CONVOLUTION__STEP) \
    X(PKG, 94, "nn__vector__gate_tanh", nn_abi__vector__gate_tanh,       NN__VECTOR__GATE_TANH) \
    X(PKG, 95, "nn__vector__attention_states", nn_abi__vector__attention_states,       NN__VECTOR__ATTENTION_STATES) \
    /* ⭐ VECTORS — ⚖ 2026-12-05 *"shall we make the vector be an extension of buffer?"*: a buffer that records its  */ \
    /* element type and its length, made by these two, and verbs that read the count from it — no `n`. ▶            */ \
    /* `contracts/objects/primitives.cuh`'s SHAPE.                                                                  */ \
    X(PKG, 96, "nn__vector__getnew",  nn_abi__vector__getnew,            NN__VECTOR__GETNEW) \
    X(PKG, 97, "nn__vector__getnew_ram", nn_abi__vector__getnew_ram,     NN__VECTOR__GETNEW_RAM) \
    /* ⭐ MATRICES — ⚖ 2026-12-05: a matrix records its shape and its datatype, the generic verbs (rows 7 and 52)    */ \
    /* pick the implementation the datatypes name, and these are the implementations, words of their own, with the  */ \
    /* constructors the loader calls and a row as a matrix of one. ▶ `contracts/objects/matrix.cuh`.                */ \
    X(PKG, 98, "nn__matrix__convert_tq1_tqfp16", nn_abi__matrix__convert_tq1_tqfp16, NN__MATRIX__CONVERT_TQ1_TQFP16) \
    X(PKG, 99, "nn__matrix__convert_tq2_tqfp16", nn_abi__matrix__convert_tq2_tqfp16, NN__MATRIX__CONVERT_TQ2_TQFP16) \
    X(PKG, 100, "nn__matrix__convert_tq3_tqfp16", nn_abi__matrix__convert_tq3_tqfp16, NN__MATRIX__CONVERT_TQ3_TQFP16) \
    X(PKG, 101, "nn__matrix__convert_tq4_tqfp16", nn_abi__matrix__convert_tq4_tqfp16, NN__MATRIX__CONVERT_TQ4_TQFP16) \
    X(PKG, 102, "nn__matrix__convert_tq5_tqfp16", nn_abi__matrix__convert_tq5_tqfp16, NN__MATRIX__CONVERT_TQ5_TQFP16) \
    X(PKG, 103, "nn__matrix__convert_tq8_tqfp16", nn_abi__matrix__convert_tq8_tqfp16, NN__MATRIX__CONVERT_TQ8_TQFP16) \
    X(PKG, 104, "nn__matrix__convert_tqfp16_tq4", nn_abi__matrix__convert_tqfp16_tq4, NN__MATRIX__CONVERT_TQFP16_TQ4) \
    X(PKG, 105, "nn__matrix__convert_tqfp16_tq8", nn_abi__matrix__convert_tqfp16_tq8, NN__MATRIX__CONVERT_TQFP16_TQ8) \
    X(PKG, 106, "nn__matrix__create_turboquant", nn_abi__matrix__create_turboquant, NN__MATRIX__CREATE_TURBOQUANT) \
    X(PKG, 107, "nn__matrix__create_fp16", nn_abi__matrix__create_fp16,     NN__MATRIX__CREATE_FP16) \
    X(PKG, 108, "nn__vector__matrix_row",      nn_abi__vector__matrix_row,                 NN__VECTOR__MATRIX_ROW) \
    /* ⭐ A DATATYPE AS A NAME — what a generic builds a conversion's name from (`sys__string__concatenate`).        */ \
    X(PKG, 109, "nn__matrix__datatype", nn_abi__matrix__datatype,            NN__MATRIX__DATATYPE_OF) \
    X(PKG, 110, "nn__vector__datatype", nn_abi__vector__datatype,            NN__VECTOR__DATATYPE) \
    /* ⭐ A VECTOR'S CONVERSIONS — a TurboQuant vector (the matrix's layout) into and from a tqfp16 vector.          */ \
    X(PKG, 111, "nn__vector__convert_tq1_tqfp16", nn_abi__vector__convert_tq1_tqfp16, NN__VECTOR__CONVERT_TQ1_TQFP16) \
    X(PKG, 112, "nn__vector__convert_tq2_tqfp16", nn_abi__vector__convert_tq2_tqfp16, NN__VECTOR__CONVERT_TQ2_TQFP16) \
    X(PKG, 113, "nn__vector__convert_tq3_tqfp16", nn_abi__vector__convert_tq3_tqfp16, NN__VECTOR__CONVERT_TQ3_TQFP16) \
    X(PKG, 114, "nn__vector__convert_tq4_tqfp16", nn_abi__vector__convert_tq4_tqfp16, NN__VECTOR__CONVERT_TQ4_TQFP16) \
    X(PKG, 115, "nn__vector__convert_tq5_tqfp16", nn_abi__vector__convert_tq5_tqfp16, NN__VECTOR__CONVERT_TQ5_TQFP16) \
    X(PKG, 116, "nn__vector__convert_tq8_tqfp16", nn_abi__vector__convert_tq8_tqfp16, NN__VECTOR__CONVERT_TQ8_TQFP16) \
    X(PKG, 117, "nn__vector__convert_tqfp16_tq4", nn_abi__vector__convert_tqfp16_tq4, NN__VECTOR__CONVERT_TQFP16_TQ4) \
    X(PKG, 118, "nn__vector__convert_tqfp16_tq8", nn_abi__vector__convert_tqfp16_tq8, NN__VECTOR__CONVERT_TQFP16_TQ8) \
    X(PKG, 121, "nn__vector__create_turboquant", nn_abi__vector__create_turboquant, NN__VECTOR__CREATE_TURBOQUANT) \
    /* ⭐ A SUBSPACE — ⚖ 2026-12-05: a matrix's rows in a new order into out (each row's place, 0 not exported, the  */ \
    /* last naming a place filling it, a place no row names zeros), and a row copied into a vector of out's         */ \
    /* datatype. ▶ `cpu/opcodes/matrix__abi.cuh`.                                                                   */ \
    X(PKG, 122, "nn__matrix__row_reorder", nn_abi__matrix__row_reorder, NN__MATRIX__ROW_REORDER) \
    X(PKG, 123, "nn__vector__copy_matrix_row", nn_abi__vector__copy_matrix_row, NN__VECTOR__COPY_MATRIX_ROW) \
    /* ⭐ A MATRIX FROM THE POOL — its values and scales in one buffer, the shape and datatype the program's.        */ \
    X(PKG, 124, "nn__matrix__getnew",     nn_abi__matrix__getnew,          NN__MATRIX__GETNEW) \
    X(PKG, 125, "nn__matrix__getnew_ram", nn_abi__matrix__getnew_ram,      NN__MATRIX__GETNEW_RAM) \
    /* ⭐ THE PACK'S BASIS — ⚖ 2026-12-06 *"i think we need a tqfp16 vector data type"*: fp16 turned into it and     */ \
    /* back, a matrix a row at a time, and a matrix of tqfp16 over a buffer's halves — a tqfp16 vector's heads,     */ \
    /* seen as rows.                                                                                                */ \
    X(PKG, 126, "nn__matrix__convert_fp16_tqfp16", nn_abi__matrix__convert_fp16_tqfp16, NN__MATRIX__CONVERT_FP16_TQFP16) \
    X(PKG, 127, "nn__matrix__convert_tqfp16_fp16", nn_abi__matrix__convert_tqfp16_fp16, NN__MATRIX__CONVERT_TQFP16_FP16) \
    X(PKG, 128, "nn__vector__convert_fp16_tqfp16", nn_abi__vector__convert_fp16_tqfp16, NN__VECTOR__CONVERT_FP16_TQFP16) \
    X(PKG, 129, "nn__vector__convert_tqfp16_fp16", nn_abi__vector__convert_tqfp16_fp16, NN__VECTOR__CONVERT_TQFP16_FP16) \
    X(PKG, 130, "nn__matrix__create_tqfp16", nn_abi__matrix__create_tqfp16, NN__MATRIX__CREATE_TQFP16) \
    /* ⭐ THE PRODUCTS — ⚖ 2026-12-06 *"nn__vector__matrix_multiply_vector is good for gemv"*: the typed operators a word */ \
    /* a pair of datatypes — the weights', then the input's; the generic verbs over them nn's defuns (`init.lisp`).  */ \
    /* ▶ `cpu/opcodes/matrix__abi.cuh`.                                                                             */ \
    X(PKG, 132, "nn__vector__matrix_multiply_vector_tq1_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_tq1_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_TQ1_TQFP16_FP16) \
    X(PKG, 133, "nn__vector__matrix_multiply_vector_tq2_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_tq2_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_TQ2_TQFP16_FP16) \
    X(PKG, 134, "nn__vector__matrix_multiply_vector_tq3_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_tq3_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_TQ3_TQFP16_FP16) \
    X(PKG, 135, "nn__vector__matrix_multiply_vector_tq4_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_tq4_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_TQ4_TQFP16_FP16) \
    X(PKG, 136, "nn__vector__matrix_multiply_vector_tq5_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_tq5_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_TQ5_TQFP16_FP16) \
    X(PKG, 137, "nn__vector__matrix_multiply_vector_tq8_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_tq8_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_TQ8_TQFP16_FP16) \
    X(PKG, 138, "nn__vector__matrix_multiply_vector_fp16_fp16_fp16", nn_abi__vector__matrix_multiply_vector_fp16_fp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_FP16_FP16_FP16) \
    X(PKG, 140, "nn__matrix__matrix_multiply_tq1_tqfp16_fp16", nn_abi__matrix__matrix_multiply_tq1_tqfp16_fp16, NN__MATRIX__MATRIX_MULTIPLY_TQ1_TQFP16_FP16) \
    X(PKG, 141, "nn__matrix__matrix_multiply_tq2_tqfp16_fp16", nn_abi__matrix__matrix_multiply_tq2_tqfp16_fp16, NN__MATRIX__MATRIX_MULTIPLY_TQ2_TQFP16_FP16) \
    X(PKG, 142, "nn__matrix__matrix_multiply_tq3_tqfp16_fp16", nn_abi__matrix__matrix_multiply_tq3_tqfp16_fp16, NN__MATRIX__MATRIX_MULTIPLY_TQ3_TQFP16_FP16) \
    X(PKG, 143, "nn__matrix__matrix_multiply_tq4_tqfp16_fp16", nn_abi__matrix__matrix_multiply_tq4_tqfp16_fp16, NN__MATRIX__MATRIX_MULTIPLY_TQ4_TQFP16_FP16) \
    X(PKG, 144, "nn__matrix__matrix_multiply_tq5_tqfp16_fp16", nn_abi__matrix__matrix_multiply_tq5_tqfp16_fp16, NN__MATRIX__MATRIX_MULTIPLY_TQ5_TQFP16_FP16) \
    X(PKG, 145, "nn__matrix__matrix_multiply_tq8_tqfp16_fp16", nn_abi__matrix__matrix_multiply_tq8_tqfp16_fp16, NN__MATRIX__MATRIX_MULTIPLY_TQ8_TQFP16_FP16) \
    X(PKG, 146, "nn__matrix__matrix_multiply_fp16_fp16_fp16", nn_abi__matrix__matrix_multiply_fp16_fp16_fp16, NN__MATRIX__MATRIX_MULTIPLY_FP16_FP16_FP16) \
    /* ⭐ A MATRIX'S VALUES' BYTES FOR A SHAPE AND A DATATYPE — what nn's init defun reads a slot's scales past.     */ \
    X(PKG, 147, "nn__matrix__data_bytes", nn_abi__matrix__data_bytes, NN__MATRIX__DATA_BYTES) \
    /* ⭐ A MATRIX'S ROWS WRITTEN INTO CHOSEN ROWS OF ANOTHER, converted into its datatype, the rest of it left as   */ \
    /* it is.                                                                                                       */ \
    X(PKG, 148, "nn__matrix__row_replace", nn_abi__matrix__row_replace, NN__MATRIX__ROW_REPLACE) \
    /* ⭐ THE PRODUCT IN INTEGERS — ⚖ 2026-12-06 *"int8 suffix is fine"* · 2026-12-07 *"int8 as proposed"*: the      */ \
    /* same pair as _tqN_tqfp16, the input and the levels in int8 and the products in integers, the boot's to       */ \
    /* choose — ⚖ *"two different instructions so at boot time the lisp can decide how to write its defun"*.     */ \
    /* `int8` stands before the typed part: it is how the product runs, not an operand's datatype.                 */ \
    /* ▶ `cpu/opcodes/matrix__abi.cuh`.                                                                             */ \
    X(PKG, 149, "nn__vector__matrix_multiply_vector_int8_tq1_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_int8_tq1_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_INT8_TQ1_TQFP16_FP16) \
    X(PKG, 150, "nn__vector__matrix_multiply_vector_int8_tq2_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_int8_tq2_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_INT8_TQ2_TQFP16_FP16) \
    X(PKG, 151, "nn__vector__matrix_multiply_vector_int8_tq3_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_int8_tq3_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_INT8_TQ3_TQFP16_FP16) \
    X(PKG, 152, "nn__vector__matrix_multiply_vector_int8_tq4_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_int8_tq4_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_INT8_TQ4_TQFP16_FP16) \
    X(PKG, 153, "nn__vector__matrix_multiply_vector_int8_tq5_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_int8_tq5_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_INT8_TQ5_TQFP16_FP16) \
    X(PKG, 154, "nn__vector__matrix_multiply_vector_int8_tq8_tqfp16_fp16", nn_abi__vector__matrix_multiply_vector_int8_tq8_tqfp16_fp16, NN__VECTOR__MATRIX_MULTIPLY_VECTOR_INT8_TQ8_TQFP16_FP16) \
    /* ⭐ SwiGLU NAMED AS THE CHAIN OF ITS OPERATIONS — ⚖ 2026-12-06 *"retire combine for silu__multiply"*.          */ \
    X(PKG, 155, "nn__vector__silu_multiply", nn_abi__vector__silu_multiply, NN__VECTOR__SILU_MULTIPLY) \
    /* ⭐ THE GENERIC CONVERSION — ⚖ 2026-12-06 *"should nn__matrix__decode be nn__matrix__convert?"*: decode and    */ \
    /* encode as one verb, out's datatype saying which — a vector's here, a matrix's nn's defun (`init.lisp`).      */ \
    /* ▶ `cpu/opcodes/matrix__abi.cuh`.                                                                             */ \
    X(PKG, 157, "nn__vector__convert", nn_abi__vector__convert, NN__VECTOR__CONVERT) \
    /* ⭐ THE WEIGHTS' TRANSPOSE TIMES A VECTOR — ⚖ *"multiply a vector for a matrix and then multiply it for its     */ \
    /* transposed matrix."*: the generic and its typed operator, a base verb DeltaNet's readout is a defun over.     */ \
    /* A TurboQuant table's rows mixed come out turned, out tqfp16 (NN-262's value mix; the "132%" is that answer unturned). */ \
    /* ▶ `cpu/opcodes/matrix__abi.cuh`, `cpu/primitives__header.cuh`.                                              */ \
    X(PKG, 158, "nn__vector__matrix_transpose_multiply_vector", nn_abi__vector__matrix_transpose_multiply_vector, NN__VECTOR__MATRIX_TRANSPOSE_MULTIPLY_VECTOR) \
    X(PKG, 159, "nn__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16", nn_abi__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16, NN__VECTOR__MATRIX_TRANSPOSE_MULTIPLY_VECTOR_FP16_FP16_FP16) \
    /* ⭐ THE VECTOR'S TYPED OPERATORS — ⚖ 2026-12-06 *"build the typed operators too in the nightly session,        */ \
    /* basically the point is to be able to reimplement these functions in the silicon specific doors so they have  */ \
    /* to be typed"*: each generic's operator for its operands' datatypes, fp16 the one there is (add's and         */ \
    /* rmsnorm's fp32 rows above). ▶ `cpu/opcodes/vector__abi.cuh`.                                                 */ \
    X(PKG, 160, "nn__vector__exp_fp16_fp16", nn_abi__vector__exp_fp16_fp16, NN__VECTOR__EXP_FP16_FP16) \
    X(PKG, 161, "nn__vector__softplus_fp16_fp16", nn_abi__vector__softplus_fp16_fp16, NN__VECTOR__SOFTPLUS_FP16_FP16) \
    X(PKG, 162, "nn__vector__tanh_fp16_fp16", nn_abi__vector__tanh_fp16_fp16, NN__VECTOR__TANH_FP16_FP16) \
    X(PKG, 163, "nn__vector__softmax_fp16_fp16", nn_abi__vector__softmax_fp16_fp16, NN__VECTOR__SOFTMAX_FP16_FP16) \
    X(PKG, 164, "nn__vector__sigmoid_fp16_fp16", nn_abi__vector__sigmoid_fp16_fp16, NN__VECTOR__SIGMOID_FP16_FP16) \
    X(PKG, 165, "nn__vector__l2_normalize_fp16_fp16", nn_abi__vector__l2_normalize_fp16_fp16, NN__VECTOR__L2_NORMALIZE_FP16_FP16) \
    X(PKG, 166, "nn__vector__add_float", nn_abi__vector__add_float, NN__VECTOR__ADD_FLOAT) \
    X(PKG, 167, "nn__vector__pointwise_multiply_fp16_fp16_fp16", nn_abi__vector__pointwise_multiply_fp16_fp16_fp16, NN__VECTOR__POINTWISE_MULTIPLY_FP16_FP16_FP16) \
    X(PKG, 168, "nn__vector__scale_fp16_fp16", nn_abi__vector__scale_fp16_fp16, NN__VECTOR__SCALE_FP16_FP16) \
    X(PKG, 169, "nn__vector__scale_by_element_fp16_fp16_fp16", nn_abi__vector__scale_by_element_fp16_fp16_fp16, NN__VECTOR__SCALE_BY_ELEMENT_FP16_FP16_FP16) \
    X(PKG, 170, "nn__result__argmax_fp16", nn_abi__result__argmax_fp16, NN__RESULT__ARGMAX_FP16) \
    X(PKG, 171, "nn__result__dot_product_fp16_fp16", nn_abi__result__dot_product_fp16_fp16, NN__RESULT__DOT_PRODUCT_FP16_FP16) \
    X(PKG, 172, "nn__vector__rmsnorm_fp16_fp16_fp16", nn_abi__vector__rmsnorm_fp16_fp16_fp16, NN__VECTOR__RMSNORM_FP16_FP16_FP16) \
    /* ⭐ A STATE OF FLOATS A MATRIX — ⚖ 2026-12-06 *"ok and we can also have nn__deltanet which is a child of       */ \
    /* matrix"*: a DeltaNet state seen as the matrix it is. ▶ `cpu/matrix__impl.cuh`.                               */ \
    X(PKG, 173, "nn__matrix__create_fp32", nn_abi__matrix__create_fp32, NN__MATRIX__CREATE_FP32) \
    /* ⭐ A LIST OF VECTORS AS A MATRIX — ⚖ 2026-12-07 *"actually the function is nn__matrix__from_vectors,        */ \
    /* if the setup works. because in theory they might not be contiguous"*: each copied into its row of out.       */ \
    /* ▶ `cpu/opcodes/vector__abi.cuh`.                                                                             */ \
    X(PKG, 174, "nn__matrix__from_vectors", nn_abi__matrix__from_vectors, NN__MATRIX__FROM_VECTORS) \
    /* ⭐ A·Bᵀ, ROW AGAINST ROW — ⚖ 2026-12-08 *"nn__matrix__multiply_transpose"*: a TurboQuant table's rows against rows */ \
    /* of halves in the pack's basis, out fp16 — the attention's scores over a cache of tq8 rows (NN-262).            */ \
    X(PKG, 175, "nn__matrix__multiply_transpose", nn_abi__matrix__multiply_transpose, NN__MATRIX__MULTIPLY_TRANSPOSE) \
    /* ⭐ WORDS ERNIE 5.5's PROGRAM IS WRITTEN OVER (NN-264): a router of two with a factor an expert, a position's and  */ \
    /* a chunk's; a group of positions pooled; multimax; a norm a row of a matrix. ▶ `cpu/opcodes/vector__abi.cuh`.     */ \
    X(PKG, 176, "nn__vector__top_k_scored_pair", nn_abi__vector__top_k_scored_pair, NN__VECTOR__TOP_K_SCORED_PAIR) \
    X(PKG, 177, "nn__matrix__top_k_scored_pair", nn_abi__matrix__top_k_scored_pair, NN__MATRIX__TOP_K_SCORED_PAIR) \
    X(PKG, 178, "nn__vector__attention_index_pool", nn_abi__vector__attention_index_pool, NN__VECTOR__ATTENTION_INDEX_POOL) \
    X(PKG, 179, "nn__vector__multimax", nn_abi__vector__multimax, NN__VECTOR__MULTIMAX) \
    X(PKG, 180, "nn__matrix__rmsnorm", nn_abi__matrix__rmsnorm, NN__MATRIX__RMSNORM) \
    X(PKG, 181, "nn__matrix__attention_hyper_connection_pre_fp32", nn_abi__matrix__attention_hyper_connection_pre_fp32, NN__MATRIX__ATTENTION_HYPER_CONNECTION_PRE_FP32) \
    X(PKG, 182, "nn__matrix__attention_hyper_connection_post_fp32", nn_abi__matrix__attention_hyper_connection_post_fp32, NN__MATRIX__ATTENTION_HYPER_CONNECTION_POST_FP32) \
    X(PKG, 183, "nn__matrix__rotate_adjacent_pairs", nn_abi__matrix__rotate_adjacent_pairs, NN__MATRIX__ROTATE_ADJACENT_PAIRS) \
    X(PKG, 184, "nn__matrix__softcap_silu_multiply", nn_abi__matrix__softcap_silu_multiply, NN__MATRIX__SOFTCAP_SILU_MULTIPLY) \
    X(PKG, 185, "nn__matrix__attention_absorb", nn_abi__matrix__attention_absorb, NN__MATRIX__ATTENTION_ABSORB) \
    X(PKG, 186, "nn__matrix__attention_expand", nn_abi__matrix__attention_expand, NN__MATRIX__ATTENTION_EXPAND) \
    X(PKG, 187, "nn__matrix__copy_rows", nn_abi__matrix__copy_rows, NN__MATRIX__COPY_ROWS) \
    X(PKG, 188, "nn__vector__quotient", nn_abi__vector__quotient, NN__VECTOR__QUOTIENT) \
    X(PKG, 189, "nn__vector__remainder", nn_abi__vector__remainder, NN__VECTOR__REMAINDER) \
    /* ⭐ WHAT A GENERIC OF nn's INIT READS AND TAKES — ⚖ 2026-12-10 *"go with b"* · *"i think it is important to have */ \
    /* a nn__int__vector_length or a nn__list__matrix_dimensions too"*: a vector's length and a matrix's dimensions,  */ \
    /* scratch shaped like an operand, and a datatype into itself a word each, so the name a generic builds is a     */ \
    /* word for every pair it takes. ▶ `cpu/opcodes/matrix__abi.cuh`, `cpu/buffer__impl.cuh`.                      */ \
    X(PKG, 190, "nn__vector__length", nn_abi__vector__length, NN__VECTOR__LENGTH) \
    X(PKG, 191, "nn__matrix__dimensions", nn_abi__matrix__dimensions, NN__MATRIX__DIMENSIONS) \
    X(PKG, 192, "nn__vector__getnew_like", nn_abi__vector__getnew_like, NN__VECTOR__GETNEW_LIKE) \
    X(PKG, 193, "nn__matrix__getnew_like", nn_abi__matrix__getnew_like, NN__MATRIX__GETNEW_LIKE) \
    X(PKG, 194, "nn__matrix__convert_fp16_fp16", nn_abi__matrix__convert_fp16_fp16, NN__MATRIX__CONVERT_FP16_FP16) \
    X(PKG, 195, "nn__matrix__convert_fp32_fp32", nn_abi__matrix__convert_fp32_fp32, NN__MATRIX__CONVERT_FP32_FP32) \
    X(PKG, 196, "nn__matrix__convert_tqfp16_tqfp16", nn_abi__matrix__convert_tqfp16_tqfp16, NN__MATRIX__CONVERT_TQFP16_TQFP16) \
    X(PKG, 197, "nn__matrix__convert_tq1_tq1", nn_abi__matrix__convert_tq1_tq1, NN__MATRIX__CONVERT_TQ1_TQ1) \
    X(PKG, 198, "nn__matrix__convert_tq2_tq2", nn_abi__matrix__convert_tq2_tq2, NN__MATRIX__CONVERT_TQ2_TQ2) \
    X(PKG, 199, "nn__matrix__convert_tq3_tq3", nn_abi__matrix__convert_tq3_tq3, NN__MATRIX__CONVERT_TQ3_TQ3) \
    X(PKG, 200, "nn__matrix__convert_tq4_tq4", nn_abi__matrix__convert_tq4_tq4, NN__MATRIX__CONVERT_TQ4_TQ4) \
    X(PKG, 201, "nn__matrix__convert_tq5_tq5", nn_abi__matrix__convert_tq5_tq5, NN__MATRIX__CONVERT_TQ5_TQ5) \
    X(PKG, 202, "nn__matrix__convert_tq8_tq8", nn_abi__matrix__convert_tq8_tq8, NN__MATRIX__CONVERT_TQ8_TQ8) \
    /* ⭐ A LIST OF PRODUCTS, BOUND WHEN THE PROGRAM LOADS — ⚖ 2026-12-21 *"the fastGEMM will be (fastGEMM ((matrix1a     */ \
    /* matrix2a matrixouta)(matrix1b matrix2b matrixoutb)))"*: a program's init makes a site's list once — its entries, */ \
    /* their final steps — and a token runs it in one call. With them the every-head words a site's products feed.      */ \
    /* ▶ `cpu/opcodes/products__abi.cuh`, src/docs/design/nn_six_products_contracts.md §2b.                            */ \
    X(PKG, 203, "nn__products__new", nn_abi__products__new, NN__PRODUCTS__NEW) \
    X(PKG, 204, "nn__products__add", nn_abi__products__add, NN__PRODUCTS__ADD) \
    X(PKG, 205, "nn__products__step", nn_abi__products__step, NN__PRODUCTS__STEP) \
    X(PKG, 206, "nn__products__run", nn_abi__products__run, NN__PRODUCTS__RUN) \
    X(PKG, 207, "nn__vector__rotate_halves_heads", nn_abi__vector__rotate_halves_heads, NN__VECTOR__ROTATE_HALVES_HEADS) \
    X(PKG, 208, "nn__vector__attention_gate", nn_abi__vector__attention_gate, NN__VECTOR__ATTENTION_GATE) \
    /* ⭐ AND THE LIST AS THE PROGRAM SPELLS IT — ⚖ 2026-12-21 *"yes sys__node_array__of"*: a site's entries as node arrays,  */ \
    /* lowered once into a list `nn__products__run` runs.                                                             */ \
    X(PKG, 209, "nn__products__of", nn_abi__products__of, NN__PRODUCTS__OF) \
    /* What a model's boot from its program calls (v4 part 3, M1): a file's bytes into a buffer, on a card straight from   */ \
    /* the file; a vector filled with seeded random numbers, an autotune's probe data.                                    */ \
    X(PKG, 210, "nn__buffer__read_file", nn_abi__buffer__read_file, NN__BUFFER__READ_FILE) \
    X(PKG, 211, "nn__vector__fill_random", nn_abi__vector__fill_random, NN__VECTOR__FILL_RANDOM) \
    X(PKG, 212, "nn__vector__fill", nn_abi__vector__fill, NN__VECTOR__FILL) \
    X(PKG, 213, "nn__vector__signs_from_bits", nn_abi__vector__signs_from_bits, NN__VECTOR__SIGNS_FROM_BITS) \
    X(PKG, 214, "nn__vector__angle_rows", nn_abi__vector__angle_rows, NN__VECTOR__ANGLE_ROWS) \
    /* A buffer class made by the program over a carve of a region (v4 part 3, M4; ⚖ 2026-12-23 *"the buffer classes */ \
    /* can exist if they are created from lisp"*): its buffers laid in the carve, its free list filled.               */ \
    X(PKG, 215, "nn__buffer__create_block", nn_abi__buffer__create_block, NN__BUFFER__CREATE_BLOCK) \
    /* A worker's cache of elements made by the program over a region (v4 part 3, M4): the arena its collections lie in. */ \
    X(PKG, 216, "nn__element_cache__create", nn_abi__element_cache__create, NN__ELEMENT_CACHE__CREATE) \
    X(PKG, 217, "nn__element_cache__slot", nn_abi__element_cache__slot, NN__ELEMENT_CACHE__SLOT) \
    X(PKG, 218, "nn__element_cache__create_row", nn_abi__element_cache__create_row, NN__ELEMENT_CACHE__CREATE_ROW) \
    /* ⭐ THE KV CACHE THAT OWNS ITS LENGTH (v4 part 2, block 4; ⚖ 2026-12-23: the cache owns its live length):          */ \
    /* a store of positions made at load, written a position at a time, its heads' views a list of products' operands, */ \
    /* each read up to the length the cache holds. ▶ `cpu/opcodes/kv_cache__abi.cuh`. Part 2's verbs from 240.          */ \
    X(PKG, 240, "nn__kv_cache__create", nn_abi__kv_cache__create, NN__KV_CACHE__CREATE) \
    X(PKG, 241, "nn__kv_cache__length", nn_abi__kv_cache__length, NN__KV_CACHE__LENGTH) \
    X(PKG, 242, "nn__kv_cache__full", nn_abi__kv_cache__full, NN__KV_CACHE__FULL) \
    X(PKG, 243, "nn__kv_cache__write", nn_abi__kv_cache__write, NN__KV_CACHE__WRITE) \
    X(PKG, 244, "nn__kv_cache__spill", nn_abi__kv_cache__spill, NN__KV_CACHE__SPILL) \
    X(PKG, 245, "nn__kv_cache__hold", nn_abi__kv_cache__hold, NN__KV_CACHE__HOLD) \
    X(PKG, 246, "nn__kv_cache__keys", nn_abi__kv_cache__keys, NN__KV_CACHE__KEYS) \
    X(PKG, 247, "nn__kv_cache__values", nn_abi__kv_cache__values, NN__KV_CACHE__VALUES) \
    /* ⭐ A MATRIX'S VIEW, a list of products' operand: a block of its rows and columns (block 5; the contract's §5). */ \
    X(PKG, 248, "nn__matrix__view", nn_abi__matrix__view, NN__MATRIX__VIEW)

#endif /* SILVANN__PACKAGES_NN_CONTRACTS_MACROS_LANGUAGE_CONTRACT__VERBS_CUH */
