#ifndef SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_ELEMENT_CACHE_CUH
#define SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_ELEMENT_CACHE_CUH

/* This file needs nothing: every name in it is its own. */
/* ══ ⭐ `nn__element_cache` — A WORKER'S CACHE OF ELEMENTS, AN OBJECT OVER A REGION (v4 part 3, M4; ▶ the sheet §9) ══════
 * ⚖ 2026-12-23 *"if it is a c one that never surfaces then it should be part of the migration process into an explicit
 * object"*. Made by `(nn__element_cache__create region mode slices collections)`: the arena its collections' slots lie in is
 * the region, which the object holds; the worker's hatch holds the object (`NN__HATCH__ELEMENT_CACHE`). The mode is the
 * sheet's tensor or pipeline, the slices its S. */
#define NN__ELEMENT_CACHE__REGION  0u   /* the region the arena is, held                                       */
#define NN__ELEMENT_CACHE__MODE    1u   /* NN__ELEMENT_CACHE__MODE_PIPELINE or _TENSOR                         */
#define NN__ELEMENT_CACHE__SLICES  2u   /* S, the slices an expert's intermediate is cut into                  */
#define NN__ELEMENT_CACHE__TYPES   3u   /* how many collections it was made with                               */
#define NN__ELEMENT_CACHE__OWNER   4u   /* the worker that made it, plus one                                   */
#define NN__ELEMENT_CACHE__NODES   2u   /* the head, and one node holding the words above                    */
#define NN__ELEMENT_CACHE__MODE_PIPELINE 0ull   /* the card owning a layer holds its experts whole: one L1 column */
#define NN__ELEMENT_CACHE__MODE_TENSOR   1ull   /* every card a column of an expert's slices                       */
#define NN__ELEMENT_CACHE__FAULT_TENSOR  0x4E43544Dull   /* "NCTM" — tensor mode, not built yet                       */
#define NN__ELEMENT_CACHE__FAULT_SLICES  0x4E43534Cull   /* "NCSL" — slices past 1, not built yet                     */
#define NN__ELEMENT_CACHE__FAULT_MADE    0x4E434D41ull   /* "NCMA" — the worker's cache stands: the boot's, or made   */
#define NN__ELEMENT_CACHE__FAULT_NOT_MINE 0x4E434E4Full  /* "NCNO" — not the worker's own element cache             */
#define NN__ELEMENT_CACHE__FAULT_NO_ROW  0x4E435257ull   /* "NCRW" — no row [layer][type] made, or a place past it   */

#endif /* SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_ELEMENT_CACHE_CUH */
