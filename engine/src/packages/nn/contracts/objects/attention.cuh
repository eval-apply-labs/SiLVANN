#ifndef SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_ATTENTION_CUH
#define SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_ATTENTION_CUH

/* This file needs nothing: every name in it is its own. */

/* ══ ⭐ GROUPED-QUERY ATTENTION'S PLANE TABLE — the half of a layer before its MLP, in its plainest form ═════════════════
 * `(nn__matrix__attention_layer inputs table first outputs rows)` — RETIRED ONCE COMPOSABLE (→ rmsnorm, multiply_matrix, rope,
 * the attention's scores, softmax and mix, and add, the macro composing them): `outputs = inputs +
 * o(attention(rmsnorm(inputs)))` for a prompt's `rows` positions from `first`: each row's query, key and value, its key
 * and value written into the layer's cache at its position, every row attending the cache up to its own position. RoPE
 * over the whole head from tables of angles a position a row — cosines then sines, fp32, `head_dim` floats a row — the
 * queries' with any query scale folded in. No norm on the query or the key, no gate: what a model with those has is its
 * own package's (Qwen's). Its matrices are TurboQuant's, each with its scales; its input rotated as the pack rotated
 * their columns, the residual and the heads' widths whole blocks of 512 so a rotation over the rows is each row's. A
 * model's one-position form is nn's own words in its program (Ministral's: `lisp/mistral3.lisp`).
 * ⭐ THE CACHE IN HALVES OR IN tq8 ROWS (⚖ 2026-12-08 NN-262 *"all of the kv cache should be in tq8"*): with D_CACHE 8 a
 *   key's and a value's rows are TurboQuant's of 8 bits, a row a position and key-value head (`position · kv_heads +
 *   head`, its codes in KEYS or VALUES and its scale in KEY_SCALES or VALUE_SCALES), each turned a head at a time as
 *   nn's conversions turn a row of `head_dim` — the rows `nn__vector__attention_residual_tq` reads, so the program's
 *   one-position form reads what the rows wrote. A row attends the cache's positions before the chunk through those
 *   rows and the chunk's own positions up to its own through the chunk's halves, the two merged; then the chunk's keys
 *   and values are encoded into their rows. The heads turned by the table's signs, `head_dim` of them: a head a power of
 *   two to 512. */
#define NN__ATTENTION__NORM          0u
#define NN__ATTENTION__Q             1u
#define NN__ATTENTION__Q_SCALES      2u
#define NN__ATTENTION__K             3u
#define NN__ATTENTION__K_SCALES      4u
#define NN__ATTENTION__V             5u
#define NN__ATTENTION__V_SCALES      6u
#define NN__ATTENTION__O             7u
#define NN__ATTENTION__O_SCALES      8u
#define NN__ATTENTION__KEYS          9u    /* the layer's key cache: [position][kv head][head dim], halves or tq8 rows' codes */
#define NN__ATTENTION__VALUES        10u   /* and its values, the same shape */
#define NN__ATTENTION__ANGLES_Q      11u   /* the queries' angles, a position a row */
#define NN__ATTENTION__ANGLES_K      12u   /* the keys' */
#define NN__ATTENTION__SIGNS         13u
#define NN__ATTENTION__SCRATCH       14u
#define NN__ATTENTION__SCORES        15u   /* fp32, q_heads × (first + rows) a row: the rows attend as many at a time as it holds */
#define NN__ATTENTION__KEY_SCALES    16u   /* a tq8 cache's keys' rows' scales, a half a row; with halves, unread */
#define NN__ATTENTION__VALUE_SCALES  17u   /* and its values' */
#define NN__ATTENTION__HIDDEN        18u   /* integers from here on */
#define NN__ATTENTION__Q_HEADS       19u
#define NN__ATTENTION__KV_HEADS      20u
#define NN__ATTENTION__HEAD_DIM      21u
#define NN__ATTENTION__D_Q           22u
#define NN__ATTENTION__D_K           23u
#define NN__ATTENTION__D_V           24u
#define NN__ATTENTION__D_O           25u
#define NN__ATTENTION__D_CACHE       26u   /* the cache's width: 16 halves, 8 tq8 rows (▶ the cache above) */
#define NN__ATTENTION__EPS           27u   /* a float: the norm's epsilon */
#define NN__ATTENTION__TABLE         28u

/* A prompt's rows: up to this many a call. The scratch starts with their two lists of pairs, 8 bytes a row each. */
#define NN__ATTENTION__ROWS_MAX      256u

#define NN__ATTENTION__FAULT_TABLE   0x4E415442ull   /* "NATB" — a table cell that is not what its place says */
#define NN__ATTENTION__FAULT_ROOM    0x4E41524Dull   /* "NARM" — a plane too small for the widths and the rows */

#endif /* SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_ATTENTION_CUH */
