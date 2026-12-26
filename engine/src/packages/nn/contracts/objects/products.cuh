#ifndef SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_PRODUCTS_CUH
#define SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_PRODUCTS_CUH

/* This file needs nothing: every name in it is its own. */

/* ══ ⭐ A LIST OF PRODUCTS — a site's products made once when a program loads and run in one call a token ═════════════
 * `(nn__products__new contract)` -> a list, an integer; `(nn__products__add list x matrix out)` and `(nn__products__step
 * list kind operand)` fill it; `(nn__products__run list)` runs it. The door it calls takes the list by value
 * (`nn__products`, ▶ `contracts/abi/gpu.cuh`). ▶ `cpu/opcodes/products__abi.cuh`, src/docs/design/nn_six_products_contracts.md
 * §2b. */
#define NN__PRODUCTS__FAULT_LIST 0x4E504C49ull   /* "NPLI" — no such list, a full one, or another worker's */
#define NN__PRODUCTS__LISTS_MAX 1024u            /* the lists an engine keeps alive at once: a check, a list given back when released */

/* ⭐ A TYPED LIST — `(nn__products__of contract entries)` answers one, an object (`nn__products`): its table on the worker and
 * in RAM (`nn__products_table`, ▶ `contracts/abi/gpu.cuh`), made once, and the node array of entries it was made from, held so
 * the buffers they name live as long as the list. Released, it gives back the table's memory, the family's plan and the
 * hold. Its words, in the node after the head: */
#define NN__PRODUCTS__TABLE    0u   /* the table in RAM (`nn__products_table*`), its entries and steps after it        */
#define NN__PRODUCTS__CARD     1u   /* the table's memory on the worker: the entries, the steps, the scratch            */
#define NN__PRODUCTS__FAMILY   2u   /* the worker's family, whose memory it is                                          */
#define NN__PRODUCTS__ENTRIES  3u   /* the node array of entries, held                                                  */
#define NN__PRODUCTS__DOORS    4u   /* the worker's doors (`nn__dispatcher*`) the list was made for                    */
#define NN__PRODUCTS__NODES    2u   /* the head, and one node holding the words above                                 */

/* ⭐ A MATRIX'S VIEW — `(nn__matrix__view matrix row_start rows column_start columns)` (src/docs/design/nn_six_products_contracts.md
 * §5, `subspace`): coordinates over the matrix it holds, nothing copied — a list of products' operand reads the parent's base,
 * stride and height and these. Its words, in the node after the head: */
#define NN__MATRIX_VIEW__PARENT        0u   /* the matrix, held                                                            */
#define NN__MATRIX_VIEW__ROW_START     1u
#define NN__MATRIX_VIEW__ROWS          2u
#define NN__MATRIX_VIEW__COLUMN_START  3u
#define NN__MATRIX_VIEW__COLUMNS       4u
#define NN__MATRIX_VIEW__NODES         2u

#endif /* SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_PRODUCTS_CUH */
