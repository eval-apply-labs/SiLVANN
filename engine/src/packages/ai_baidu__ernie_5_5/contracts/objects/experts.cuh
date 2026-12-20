#ifndef SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CONTRACTS_OBJECTS_EXPERTS_CUH
#define SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CONTRACTS_OBJECTS_EXPERTS_CUH
/* This file needs nothing: it is offsets and fault words. */

#define AI_BAIDU__ERNIE_5_5__EXPERTS__FAULT_TABLE 0x45354554ull     /* "E5ET" — the experts table, the handed input or the picks are not what the verb reads */

/* ══ `(ai_baidu__ernie_5_5__experts handed_input picks table routed)` — THE ROUTED EXPERTS, WHERE THEY LIVE ════════════════
 * The handed input is what the card hands the worker for one position, in halves: [ the experts' input — the latent — rotated · H ][ the
 * router's weights · 16 ]. The picks are the router's, a node array of `top_k` integers.
 * A card of a tensor-parallel group holds a range of the experts, FIRST and COUNT past the backing (the backing then the
 * integer 0): its slots those experts, a pick outside them another card's, the card's sum over its own (nn's
 * `nn__routed`'s `first` and `count`); without them every expert is the worker's.
 *
 * The table: three buffers, then integers, then two floats — the activation's soft caps — and, past them, the experts'
 * backing where they are read from a file (nn's node array, `nn/contracts/objects/expert.cuh`), the integer 0 or no cell
 * where every expert is in memory. */
#define AI_BAIDU__ERNIE_5_5__HAND__WEIGHTS       16u
#define AI_BAIDU__ERNIE_5_5__HAND__HALVES(H)     ((H) + AI_BAIDU__ERNIE_5_5__HAND__WEIGHTS)
/* a handed input as a row of a chunk's: the handed input, then its picks as words — where nn's rows routine finds them */
#define AI_BAIDU__ERNIE_5_5__HAND__PICKS(H)      ((2ull * AI_BAIDU__ERNIE_5_5__HAND__HALVES(H) + 7ull) & ~7ull)
#define AI_BAIDU__ERNIE_5_5__HAND__ROW(H, K)     (AI_BAIDU__ERNIE_5_5__HAND__PICKS(H) + 8ull * (K))

#define AI_BAIDU__ERNIE_5_5__EXP__SIGNS          0u      /* the rotation's signs, 512 halves */
#define AI_BAIDU__ERNIE_5_5__EXP__ZERO           1u      /* H zeros: what the weighted sum starts from */
#define AI_BAIDU__ERNIE_5_5__EXP__SCRATCH        2u
#define AI_BAIDU__ERNIE_5_5__EXP__PLANES         3u      /* integers from here on */
#define AI_BAIDU__ERNIE_5_5__EXP__LAYER          3u
#define AI_BAIDU__ERNIE_5_5__EXP__TYPE           4u      /* the experts' collection */
#define AI_BAIDU__ERNIE_5_5__EXP__UP_LUT         5u      /* offsets in a slot: the gate-and-up scales, the down codes, its scales */
#define AI_BAIDU__ERNIE_5_5__EXP__DOWN           6u
#define AI_BAIDU__ERNIE_5_5__EXP__DOWN_LUT       7u
#define AI_BAIDU__ERNIE_5_5__EXP__HIDDEN         8u
#define AI_BAIDU__ERNIE_5_5__EXP__INTER          9u
#define AI_BAIDU__ERNIE_5_5__EXP__EXPERTS        10u
#define AI_BAIDU__ERNIE_5_5__EXP__TOP_K          11u
#define AI_BAIDU__ERNIE_5_5__EXP__D              12u     /* the experts' width, 4 or 8 */
#define AI_BAIDU__ERNIE_5_5__EXP__INT8           13u     /* 4: A with each pick's product kept apart, `routed` a slot a pick — nn's `apart` (▶ `experts_sum`); 3: x in int8 one scale a vector (A's doors (`…_int8_tq4_…`)), 0: exact; any other a table fault */
#define AI_BAIDU__ERNIE_5_5__EXP__GATE_CAP       14u     /* floats from here on: the activation's soft caps, each above zero —     */
#define AI_BAIDU__ERNIE_5_5__EXP__UP_CAP         15u     /* gate_cap·tanh(g / gate_cap) · σ(g) · up_cap·tanh(u / up_cap)           */
#define AI_BAIDU__ERNIE_5_5__EXP__TABLE          16u
#define AI_BAIDU__ERNIE_5_5__EXP__BACKING        16u     /* optional, past the table */
#define AI_BAIDU__ERNIE_5_5__EXP__FIRST          17u     /* optional, past the backing: a tensor-parallel card's range of the */
#define AI_BAIDU__ERNIE_5_5__EXP__COUNT          18u     /* experts, FIRST … FIRST + COUNT − 1 — its collection's slots     */
#define AI_BAIDU__ERNIE_5_5__EXP__BATCH          16u     /* a prompt's experts a batch where the slots are a cache */

/* ⭐ A's PRODUCTS APART (the cell 4, src/docs/design/pending/integer_experts.md §2): beside a card's tier, with one socket,
 *   every worker keeps its picks apart — `routed` for a position K·H floats, a slot a pick's value before its weight in
 *   the handed input's order, then the K weights; n·K·H for a chunk, a row's picks' products by expert index — and the card
 *   sums them all after, a position's by the verb
 *   `experts_sum` and a chunk's by `experts_rows_sum` (▶ `cpu/opcodes/experts__abi.cuh`): each the one-worker sum's bits
 *   (nn's `nn__routed__sum`, `nn__routed__rows_sum`). */

#endif /* SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CONTRACTS_OBJECTS_EXPERTS_CUH */
