#ifndef SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_MATRIX_CUH
#define SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_MATRIX_CUH

/* This file needs nothing: every name in it is its own.
 * ══ THE MATRIX — nn's OBJECT FOR A TWO-DIMENSIONAL TENSOR, ITS SHAPE AND ITS DATATYPE RECORDED ═══════════
 * ⚖ 2026-12-05 *"keep the type, and we can gather the element type from the matrix itself"* · *"should this actually be
 * nn__matrix__decode matrix out, and turboquant just being one of the determined ways to decode it?"* · *"it should have
 * the same data types as the vector"*. A matrix holds the planes its values are in and says what they are, in one word,
 * its datatype — nn's list, a vector's (▶ `primitives.cuh`): rows × columns of fp16 or fp32, or TurboQuant's codes at a
 * width beside a plane of one fp16 scale a row. A verb given a matrix reads its shape and its datatype here, and a
 * generic verb (`nn__matrix__convert`) picks the conversion the pair of datatypes names
 * (`nn__matrix__convert_tq4_tqfp16`).
 * ⛳ IT HOLDS ITS PLANES, AS A VIEW HOLDS WHAT IT LOOKS AT: one hold on each, given back by its release hook, so a
 * buffer under a matrix is not re-handed while the matrix is alive. A row (`nn__vector__matrix_row`) is a matrix of one row,
 * over views of its parent's planes. */
#define NN__MATRIX__DATA      0u   /* the plane of its values, held: a TurboQuant matrix's codes, an fp16 matrix's halves */
#define NN__MATRIX__LUT       1u   /* the plane of a TurboQuant matrix's row scales, held, or 0                     */
#define NN__MATRIX__ROWS      2u
#define NN__MATRIX__COLS      3u
#define NN__MATRIX__DATATYPE  4u   /* NN__DATATYPE_*: FP16, TQFP16, FP32 or a TURBOQUANT width                      */
#define NN__MATRIX__NODES     2u   /* the head, and one node holding the words above                                */

/* ⭐ A TURBOQUANT VECTOR TAKES THE MATRIX'S LAYOUT — ⚖ 2026-12-05 *"i do think that it should be possible to extract a row
 * or a column from a matrix as a vector, so we should possibly reuse the layout we chose for the matrix itself"*. Its codes
 * and its one fp16 scale are two planes, as a matrix row's are — a rotated KV cache element as the tiers keep it — so it is
 * an object of its own kind (`nn__vector`, for type safety: a vector verb is given a vector) with the matrix's words:
 * DATA its codes, LUT its scale, ROWS 1, COLS its length, DATATYPE its width. Its release hook is the matrix's. A vector of
 * fp16, fp32 or bytes stays a typed buffer or view (▶ `primitives.cuh`'s SHAPE). */
#define NN__VECTOR__NODES     NN__MATRIX__NODES

#define NN__MATRIX__FAULT_DATATYPE 0x4E4D4454ull   /* "NMDT" — a pair of datatypes this verb has no implementation for  */
#define NN__MATRIX__FAULT_SHAPE    0x4E4D5348ull   /* "NMSH" — an output whose rows and columns are not the matrix's     */
#define NN__MATRIX__FAULT_PLANE    0x4E4D504Cull   /* "NMPL" — a plane too small for the rows, columns and bits it is given */
#define NN__MATRIX__FAULT_NOT      0x4E4D4E4Full   /* "NMNO" — not a matrix where a verb reads one                       */
#define NN__MATRIX__FAULT_ORDER    0x4E4D4F52ull   /* "NMOR" — a row reorder's order naming a place below 0              */
#define NN__MATRIX__FAULT_DUPLICATE 0x4E4D4455ull  /* "NMDU" — a row reorder's order naming a place twice               */
#define NN__MATRIX__FAULT_SIGNS    0x4E4D5347ull   /* "NMSG" — a rotation with no nn__rotation__signs, or too few of them */

#endif /* SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_MATRIX_CUH */
