#ifndef SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_KV_CACHE_CUH
#define SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_KV_CACHE_CUH

/* This file needs nothing: every name in it is its own. */
/* ══ ⭐ `nn__kv_cache` — A STORE OF POSITIONS' KEYS AND VALUES THAT OWNS ITS LENGTH (v4 part 2, block 4) ═════════════════
 * ⚖ 2026-12-23 *"live" is a number the cache object owns*: the entries of a list of products point at the cache's views —
 * one a key-value head, never one a position — and the cache knows how many positions it holds, so a product reads the
 * length from it; no count is computed in Lisp and no word runs a list over a count.
 * `(nn__kv_cache__create keys values key_scales value_scales format capacity key_value_heads head_dimension ring)` makes one
 * over planes it holds: `capacity` positions, each `key_value_heads` rows of `head_dimension` — halves (`format`
 * `nn__matrix__datatype__fp16`), or TurboQuant rows of 8 or 4 bits with a half scale a row (`…__tq8`, `…__tq4`), the row of
 * position `t` and head `g` at `t · key_value_heads + g` as nn's attention verbs read a tier. A ring takes positions past
 * its capacity, each written over the oldest; a cache that is not one refuses a position past it.
 * The length — the positions it holds, `min(count, capacity)` — lives twice: in the object, for the host, and in a word of
 * the worker's memory the cache owns, stored in the worker's order where a list of products that reads it runs and it has
 * moved since it was last stored (▶ `nn__products__run`), so a body reads it where it runs and a write launches nothing for
 * it. Its views, made by `nn__kv_cache__keys` and `nn__kv_cache__values`, are `nn__kv_cache_view` objects: a head's rows, as
 * many as the cache holds when a list runs (▶ `nn__products_entry`'s `live`). */
#define NN__KV_CACHE__PLANE_KEYS          0u   /* node 1: the keys' plane (codes for TurboQuant)                                  */
#define NN__KV_CACHE__PLANE_VALUES        1u   /*         the values'                                                             */
#define NN__KV_CACHE__PLANE_KEY_SCALES    2u   /*         the keys' row scales (TurboQuant), 0 for halves                         */
#define NN__KV_CACHE__PLANE_VALUE_SCALES  3u   /*         the values'                                                             */
#define NN__KV_CACHE__FORMAT        4u   /*         NN__DATATYPE_FP16, _TQ8 or _TQ4                                         */
#define NN__KV_CACHE__CAPACITY      5u   /*         positions                                                               */
#define NN__KV_CACHE__HEADS         6u   /* node 2: key-value heads                                                         */
#define NN__KV_CACHE__HEAD_DIM      7u   /*         a head's width                                                          */
#define NN__KV_CACHE__RING          8u   /*         1 for a ring                                                            */
#define NN__KV_CACHE__COUNT         9u   /*         positions written since the cache was held at 0 (a ring's next slot is it mod capacity) */
#define NN__KV_CACHE__LENGTH_AT     10u  /*         the worker's word holding the length (a uint64)                         */
#define NN__KV_CACHE__FAMILY        11u  /*         the worker's family, whose memory the word is                           */
#define NN__KV_CACHE__HELD_KEYS     12u  /* node 3: the planes' objects, held (0 where a plane was no object)               */
#define NN__KV_CACHE__HELD_VALUES   13u
#define NN__KV_CACHE__HELD_KEY_SCALES   14u
#define NN__KV_CACHE__HELD_VALUE_SCALES 15u
#define NN__KV_CACHE__OWNER         16u  /*         the worker that made it, plus one                                       */
#define NN__KV_CACHE__STORED        17u  /*         the length last stored in the worker's word, ~0 for none yet            */
#define NN__KV_CACHE__NODES         4u   /* the head, and three nodes holding the words above (six a node)                 */
#define NN__KV_CACHE__WORD_NODE(w)  (1u + (w) / 6u)
#define NN__KV_CACHE__WORD_ARG(w)   ((w) % 6u)

/* ⭐ A HEAD'S VIEW OF A CACHE — `nn__kv_cache_view`: the cache, held, its plane and its head. As an operand of a list of
 * products it is a matrix of `capacity` rows of `head_dimension` whose rows are read up to the cache's length. */
#define NN__KV_CACHE_VIEW__CACHE    0u   /* the cache, held                                                                 */
#define NN__KV_CACHE_VIEW__PLANE    1u   /* NN__KV_CACHE_VIEW__PLANE_KEYS or _VALUES                                        */
#define NN__KV_CACHE_VIEW__HEAD     2u
#define NN__KV_CACHE_VIEW__NODES    2u
#define NN__KV_CACHE_VIEW__PLANE_KEYS   0ull
#define NN__KV_CACHE_VIEW__PLANE_VALUES 1ull

#define NN__KV_CACHE__FAULT_FULL    0x4E4B4655ull   /* "NKFU" — a position past a cache that is no ring, or a spill from one not full */
#define NN__KV_CACHE__FAULT_SHAPE   0x4E4B5348ull   /* "NKSH" — a format, a width or a plane the cache cannot be, or two of different shapes */

#endif /* SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_KV_CACHE_CUH */
