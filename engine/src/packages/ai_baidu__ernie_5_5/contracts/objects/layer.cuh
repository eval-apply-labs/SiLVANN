#ifndef SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CONTRACTS_OBJECTS_LAYER_CUH
#define SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CONTRACTS_OBJECTS_LAYER_CUH
/* This file needs nothing: it is offsets and fault words. */

#define AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE 0x45354C54ull       /* "E5LT" — a table or a shape is not what the verbs read */
#define AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM  0x45354C52ull       /* "E5LR" — a buffer is too small for the position        */

/* ══ A LAYER, IN TWO VERBS AROUND ITS EXPERTS ═══════════════════════════════════════════════════════════════════
 *   `(ai_baidu__ernie_5_5__before_experts layer state work pos picks)`
 *   `(ai_baidu__ernie_5_5__after_experts layer state work routed)`
 *   `(ai_baidu__ernie_5_5__dense_layer layer state work pos)`          a layer whose MLP is dense: both, and no experts
 *   `(ai_baidu__ernie_5_5__head work head logits)`                     the streams into the logits
 * Three tables: the LAYER's weights, the layer's own STATE — what its attention keeps of the positions before — and the
 * WORK every layer shares: the four streams, the two sites' mixes, the handed input, the model's shape.
 *
 * The four residual streams are floats, mixed in and out of each site by a hyper-connection (nn's `…_hyper_connection_*`
 * doors): a site's verb writes its own mix of them, collapses them by that mix's `pre`, norms the collapse into halves,
 * runs the sublayer and mixes the streams again with its answer.
 *
 * ── the layer's table: matrices, buffers, integers ──
 * A MATRIX is two buffers — its codes, then its row scales — matrix `m` at cells 2m and 2m + 1, its width (4, 5 or 8)
 * the integer at BITS + m; each is a TurboQuant record rotated along its input, so each is handed its input rotated. A
 * cell the layer has no use for holds any buffer. */
#define AI_BAIDU__ERNIE_5_5__LAYER__QUERY_DOWN            0u      /* the query's rank from the site's input                       */
#define AI_BAIDU__ERNIE_5_5__LAYER__KEY_VALUE             1u      /* the position's latent — a sparse layer's with its rotary part */
#define AI_BAIDU__ERNIE_5_5__LAYER__QUERY_UP              2u      /* every head's query from the rank — a sparse layer's rows the  */
                                                                  /* heads' plain parts, then the heads' rotary parts halved      */
#define AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT_GATE           3u      /* the output gate's logits from the rank                       */
#define AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT_GROUPS         4u      /* a compressed layer's: `groups` maps, each over its own heads */
#define AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT                5u
#define AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_KEY_VALUE  6u      /* a compressed layer's compressor: a position's latent …       */
#define AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_GATE       7u      /* … and its gate, a channel each                               */
#define AI_BAIDU__ERNIE_5_5__LAYER__LATENT_IN             8u      /* the experts' latent from the site's input                    */
#define AI_BAIDU__ERNIE_5_5__LAYER__LATENT_OUT            9u      /* and back                                                     */
#define AI_BAIDU__ERNIE_5_5__LAYER__SHARED_GATE           10u     /* the shared expert — a dense layer's MLP                      */
#define AI_BAIDU__ERNIE_5_5__LAYER__SHARED_UP             11u
#define AI_BAIDU__ERNIE_5_5__LAYER__SHARED_DOWN           12u
#define AI_BAIDU__ERNIE_5_5__LAYER__MATRICES              13u
#define AI_BAIDU__ERNIE_5_5__LAYER__ATTENTION_MIX_MAP     26u     /* buffers, halves unless said: a site's hyper-connection — its */
#define AI_BAIDU__ERNIE_5_5__LAYER__ATTENTION_MIX_BASE    27u     /* map, (2 + streams)·streams rows of streams·hidden; its base, */
#define AI_BAIDU__ERNIE_5_5__LAYER__ATTENTION_MIX_SCALE   28u     /* a half a row; its three scales                               */
#define AI_BAIDU__ERNIE_5_5__LAYER__ATTENTION_NORM        29u
#define AI_BAIDU__ERNIE_5_5__LAYER__EXPERTS_MIX_MAP       30u
#define AI_BAIDU__ERNIE_5_5__LAYER__EXPERTS_MIX_BASE      31u
#define AI_BAIDU__ERNIE_5_5__LAYER__EXPERTS_MIX_SCALE     32u
#define AI_BAIDU__ERNIE_5_5__LAYER__EXPERTS_NORM          33u
#define AI_BAIDU__ERNIE_5_5__LAYER__QUERY_NORM            34u
#define AI_BAIDU__ERNIE_5_5__LAYER__KEY_VALUE_NORM        35u
#define AI_BAIDU__ERNIE_5_5__LAYER__SINK                  36u     /* a sink logit a head                                          */
#define AI_BAIDU__ERNIE_5_5__LAYER__HEAD_MIX              37u     /* floats: heads rows of heads — the heads mixed, I + V·Uᵀ       */
#define AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_NORM       38u
#define AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_PLACES     39u     /* the pool's bias a place in the group: ratio rows of a latent */
#define AI_BAIDU__ERNIE_5_5__LAYER__EXPAND                40u     /* a sparse layer's: a head's key rows, then its value rows,    */
                                                                  /* over the latent, halves                                      */
#define AI_BAIDU__ERNIE_5_5__LAYER__ROUTERS               41u     /* the two routers, one after the other: 2·experts rows of hidden */
#define AI_BAIDU__ERNIE_5_5__LAYER__ROUTER_BIAS           42u     /* it chooses and does not weigh                                */
#define AI_BAIDU__ERNIE_5_5__LAYER__ROUTER_FACTOR         43u     /* an expert's own factor on its weight                         */
#define AI_BAIDU__ERNIE_5_5__LAYER__LATENT_NORM           44u
/* ⭐ A SPARSE LAYER'S INDEXER — three matrices of its own, each its codes then its row scales, and its key's norm: a
 *   position's index key from the site's input, a query's INDEX_HEADS index heads from its rank, and a weight a head from
 *   the site's input. A layer without one holds any buffers here and INDEX_HEADS 0. */
#define AI_BAIDU__ERNIE_5_5__LAYER__INDEX_KEY             45u     /* codes at 45, scales at 46                                    */
#define AI_BAIDU__ERNIE_5_5__LAYER__INDEX_QUERY           47u
#define AI_BAIDU__ERNIE_5_5__LAYER__INDEX_WEIGHTS         49u
#define AI_BAIDU__ERNIE_5_5__LAYER__INDEX_NORM            51u     /* the key's LayerNorm: its weight …                            */
#define AI_BAIDU__ERNIE_5_5__LAYER__INDEX_NORM_BIAS       52u     /* … and its bias, INDEX_WIDTH halves each                      */
#define AI_BAIDU__ERNIE_5_5__LAYER__PLANES                53u     /* integers from here on */
#define AI_BAIDU__ERNIE_5_5__LAYER__BITS                  53u     /* matrix m's width at BITS + m */
#define AI_BAIDU__ERNIE_5_5__LAYER__SPARSE                66u     /* 0: compressed attention; 1: sparse                           */
#define AI_BAIDU__ERNIE_5_5__LAYER__INNER                 67u     /* the shared expert's inner width — a dense layer's MLP's      */
#define AI_BAIDU__ERNIE_5_5__LAYER__INDEX_BITS            68u     /* the indexer's three matrices' widths: key, query, weights    */
#define AI_BAIDU__ERNIE_5_5__LAYER__INDEX_HEADS           71u     /* the indexer's heads; 0: the layer has no indexer             */
#define AI_BAIDU__ERNIE_5_5__LAYER__INDEX_WIDTH           72u     /* an index key's width, and an index head's                    */
#define AI_BAIDU__ERNIE_5_5__LAYER__TABLE                 73u

/* ── COMPRESSED ATTENTION (37 of the 43 layers) — one latent a position, every head's key and value: `heads` queries of
 * HEAD_WIDTH over the window's last WINDOW positions and one pooled latent a RATIO positions before them, a sink a head.
 * The rotary turns a latent's and a query's last ROPE halves, adjacent pairs, by ANGLES. The layer's CACHE is the window's
 * ring — WINDOW rows, position `p` at row `p % WINDOW` — and after it the pooled latents, one a group, so the rows a
 * position attends are one run from the cache's start: the ring is full before the first group completes (RATIO is at
 * least WINDOW). GROUP holds the group being filled: RATIO rows of latents, then RATIO rows of gates.
 *
 * ── SPARSE ATTENTION (every seventh layer) — a latent a position and its rotary part beside it: a head's query scores a
 * position by its plain part through the head's key rows (absorbed into the latent, EXPAND) plus its rotary part against
 * the position's; the answer, a latent a head, through the head's value rows. CACHE is a row of SPARSE_LATENT a
 * position, ROPE_KEYS a row of ROPE. It attends every position up to WINDOW + SELECTED of them.
 * ⭐ PAST WINDOW + SELECTED POSITIONS the model's indexer chooses which SELECTED of the positions older than the window
 *   are attended, the window's all: every position keeps an index key — INDEX_KEY's map of the site's input, through a
 *   LayerNorm, its first ROPE halves turned in two halves — in INDEX_KEYS; a query's index heads (INDEX_QUERY's map of
 *   its rank, turned the same way) score an older position `Σ_h weight_h · relu(head_h · key)`, the weights INDEX_WEIGHTS'
 *   map of the site's input, and the SELECTED best are attended beside the window (nn's `attention_index_*` doors). A
 *   layer whose table carries no indexer refuses the position (FAULT_ROOM).
 *
 * ── the state's table: three buffers ── */
#define AI_BAIDU__ERNIE_5_5__STATE__CACHE                 0u
#define AI_BAIDU__ERNIE_5_5__STATE__GROUP                 1u      /* a compressed layer's */
#define AI_BAIDU__ERNIE_5_5__STATE__ROPE_KEYS             2u      /* a sparse layer's     */
#define AI_BAIDU__ERNIE_5_5__STATE__INDEX_KEYS            3u      /* a sparse layer's with an indexer: INDEX_WIDTH a position */
#define AI_BAIDU__ERNIE_5_5__STATE__TABLE                 4u

/* ── the work's table: buffers, integers, reals ── */
#define AI_BAIDU__ERNIE_5_5__WORK__STREAMS                0u      /* floats: STREAMS rows of HIDDEN                               */
#define AI_BAIDU__ERNIE_5_5__WORK__ATTENTION_MIX          1u      /* floats: the attention site's mix, MIX_BYTES                  */
#define AI_BAIDU__ERNIE_5_5__WORK__EXPERTS_MIX            2u      /* floats: the experts' site's, kept across the experts         */
#define AI_BAIDU__ERNIE_5_5__WORK__HAND                   3u      /* what the experts read: ▶ experts.cuh                         */
#define AI_BAIDU__ERNIE_5_5__WORK__SHARED                 4u      /* the shared expert's answer, kept across the experts          */
#define AI_BAIDU__ERNIE_5_5__WORK__ANGLES                 5u      /* floats: ROPE a position — its cosines, then its sines — the  */
#define AI_BAIDU__ERNIE_5_5__WORK__ANGLES_SPARSE          6u      /* compressed layers' and the sparse layers'                    */
#define AI_BAIDU__ERNIE_5_5__WORK__SCORES                 7u      /* floats: a head's row over what it attends                    */
#define AI_BAIDU__ERNIE_5_5__WORK__SCORES_ROPE            8u      /* floats: the same shape — a sparse layer's rotary scores      */
#define AI_BAIDU__ERNIE_5_5__WORK__SIGNS                  9u      /* the rotation's signs, 512 halves                             */
#define AI_BAIDU__ERNIE_5_5__WORK__ONES                   10u     /* HEAD_WIDTH ones: a norm with no weight                       */
#define AI_BAIDU__ERNIE_5_5__WORK__SCRATCH                11u     /* the verbs' own: ▶ layer__abi.cuh                             */
#define AI_BAIDU__ERNIE_5_5__WORK__PLANES                 12u     /* integers from here on */
#define AI_BAIDU__ERNIE_5_5__WORK__HIDDEN                 12u
#define AI_BAIDU__ERNIE_5_5__WORK__STREAMS_COUNT          13u
#define AI_BAIDU__ERNIE_5_5__WORK__MIX_ITERATIONS         14u
#define AI_BAIDU__ERNIE_5_5__WORK__HEADS                  15u     /* the compressed layers' */
#define AI_BAIDU__ERNIE_5_5__WORK__HEAD_WIDTH             16u
#define AI_BAIDU__ERNIE_5_5__WORK__ROPE                   17u
#define AI_BAIDU__ERNIE_5_5__WORK__QUERY_RANK             18u
#define AI_BAIDU__ERNIE_5_5__WORK__OUTPUT_RANK            19u
#define AI_BAIDU__ERNIE_5_5__WORK__GROUPS                 20u
#define AI_BAIDU__ERNIE_5_5__WORK__WINDOW                 21u
#define AI_BAIDU__ERNIE_5_5__WORK__RATIO                  22u
#define AI_BAIDU__ERNIE_5_5__WORK__CONTEXT                23u     /* the positions the caches and the angles hold                 */
#define AI_BAIDU__ERNIE_5_5__WORK__SPARSE_HEADS           24u     /* the sparse layers' */
#define AI_BAIDU__ERNIE_5_5__WORK__SPARSE_PLAIN           25u     /* a head's query's plain part                                  */
#define AI_BAIDU__ERNIE_5_5__WORK__SPARSE_VALUE           26u     /* a head's value                                               */
#define AI_BAIDU__ERNIE_5_5__WORK__SPARSE_LATENT          27u
#define AI_BAIDU__ERNIE_5_5__WORK__SELECTED               28u     /* the older positions a sparse layer attends, at the most      */
#define AI_BAIDU__ERNIE_5_5__WORK__EXPERTS                29u
#define AI_BAIDU__ERNIE_5_5__WORK__TOP_K                  30u
#define AI_BAIDU__ERNIE_5_5__WORK__LATENT                 31u     /* the experts' latent width                                    */
#define AI_BAIDU__ERNIE_5_5__WORK__REALS                  32u     /* reals from here on */
#define AI_BAIDU__ERNIE_5_5__WORK__EPSILON                32u
#define AI_BAIDU__ERNIE_5_5__WORK__MIX_EPSILON            33u
#define AI_BAIDU__ERNIE_5_5__WORK__GATE_CAP               34u     /* the activation's soft caps: gate_cap·tanh(g / gate_cap) ·    */
#define AI_BAIDU__ERNIE_5_5__WORK__UP_CAP                 35u     /* σ(g) · up_cap·tanh(u / up_cap)                               */
#define AI_BAIDU__ERNIE_5_5__WORK__TABLE                  36u

#define AI_BAIDU__ERNIE_5_5__SLICE_ROWS_MAX               16384u  /* the rows `experts_rows` takes at once                        */
#define AI_BAIDU__ERNIE_5_5__MIX_BYTES                    256ull  /* a site's mix: twice (2 + streams)·streams floats, streams ≤ 4 */

/* ── the head's table: `(ai_baidu__ernie_5_5__head work head logits)` ── the streams collapsed by the head's own map —
 * a hyper-connection's with only its `pre` rows, the rest zeros — normed, through the vocabulary's matrix, each logit
 * bent by multimax (nn's `nn__vector__multimax`). */
#define AI_BAIDU__ERNIE_5_5__HEAD__CODES                  0u      /* the vocabulary's matrix */
#define AI_BAIDU__ERNIE_5_5__HEAD__SCALES                 1u
#define AI_BAIDU__ERNIE_5_5__HEAD__MIX_MAP                2u
#define AI_BAIDU__ERNIE_5_5__HEAD__MIX_BASE               3u
#define AI_BAIDU__ERNIE_5_5__HEAD__MIX_SCALE              4u
#define AI_BAIDU__ERNIE_5_5__HEAD__NORM                   5u
#define AI_BAIDU__ERNIE_5_5__HEAD__KNEES                  6u      /* multimax's four knees, then its four slopes */
#define AI_BAIDU__ERNIE_5_5__HEAD__PLANES                 7u      /* integers from here on */
#define AI_BAIDU__ERNIE_5_5__HEAD__VOCABULARY             7u
#define AI_BAIDU__ERNIE_5_5__HEAD__BITS                   8u
#define AI_BAIDU__ERNIE_5_5__HEAD__TABLE                  9u

#endif /* SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CONTRACTS_OBJECTS_LAYER_CUH */
