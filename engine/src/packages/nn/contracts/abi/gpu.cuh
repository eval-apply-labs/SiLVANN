#ifndef SILVANN__PACKAGES_NN_CONTRACTS_ABI_GPU_CUH
#define SILVANN__PACKAGES_NN_CONTRACTS_ABI_GPU_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stddef.h>
#include <stdint.h>

/* ⭐ SEVERAL MATRICES FOR ONE LAUNCH — what the grouped gemv doors take, by value. Addresses are numbers, so
 * the table means the same thing to every family's launch (a kernel argument, an OpenCL argument, a CPU
 * block's struct); `count` says how many rows of the table are used. `out_at` is where a group's rows begin
 * in the door's `out`, in elements; the sum door reads `x` for group `i` at `i · cols` and its weight at
 * `w[out_at[i]]`, so a sum over some of a router's picks names each one's weight without moving the weights. */
#define NN__MATRIX_GROUPS__MAX 12u
typedef struct nn__matrix_groups {
    uint64_t codes[NN__MATRIX_GROUPS__MAX];      /* each matrix's codes, and its row scales */
    uint64_t luts[NN__MATRIX_GROUPS__MAX];
    uint64_t rows[NN__MATRIX_GROUPS__MAX];
    uint64_t d[NN__MATRIX_GROUPS__MAX];          /* its width: 4, 5, 8 or 16 */
    uint64_t out_at[NN__MATRIX_GROUPS__MAX];
    uint64_t count;
} nn__matrix_groups;

/* ⭐ INPUT `k`'S PLACE IN `nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16`'s ANSWERS: `out_stride` apart (`*out` moved on), or with `out_stride` 0
 *   each group's answers one input after another — `g` with each group's `out_at` moved on `k` of its rows. */
#if defined(__HIPCC__) || defined(__CUDACC__)
#define NN__MATRIX_GROUPS__ZZPRIVATE_BOTH __host__ __device__   /* a family's launch reads it, and its kernels' bodies */
#else
#define NN__MATRIX_GROUPS__ZZPRIVATE_BOTH
#endif
static inline NN__MATRIX_GROUPS__ZZPRIVATE_BOTH nn__matrix_groups nn__matrix_groups__input(const nn__matrix_groups* g, uint16_t** out,
                                                                                      uint64_t k, uint64_t out_stride) {
    nn__matrix_groups gk = *g;
    if (out_stride != 0u) { *out += k * out_stride; return gk; }
    for (uint64_t i = 0u; i < gk.count && i < NN__MATRIX_GROUPS__MAX; ++i) gk.out_at[i] += k * gk.rows[i];
    return gk;
}

/* ⭐ SEVERAL EXPERTS, EACH OVER ITS OWN ROWS, FOR ONE LAUNCH — `nn__expert_groups`, what
 * `nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16` and its int8 twins (A's, a width each) take, by value. Group `i` is a matrix
 * of `out_rows[i]` rows at width `d[i]`, applied to the rows its pairs name: its pairs are `pairs[i]` entries of the
 * door's `rows` list starting at pair `pairs_at[i]`, and its answers go to `out + out_at[i]`, a row of `out_rows[i]`
 * for each out-row a pair names. */
#define NN__EXPERT_GROUPS__MAX 12u
typedef struct nn__expert_groups {
    uint64_t codes[NN__EXPERT_GROUPS__MAX];          /* each matrix's codes, and its row scales */
    uint64_t luts[NN__EXPERT_GROUPS__MAX];
    uint64_t out_rows[NN__EXPERT_GROUPS__MAX];
    uint64_t d[NN__EXPERT_GROUPS__MAX];              /* its width: 4, 5, 8 or 16 */
    uint64_t out_at[NN__EXPERT_GROUPS__MAX];
    uint64_t pairs_at[NN__EXPERT_GROUPS__MAX];
    uint64_t pairs[NN__EXPERT_GROUPS__MAX];
    uint64_t count;
} nn__expert_groups;

/* ⭐ A LIST OF PRODUCTS FOR ONE CALL — what `nn__vector__products_tq_tqfp16_fp16` takes, by value: `count` entries,
 * each a TurboQuant matrix (`codes`, its row scales `luts`, `rows` of `columns` at width `d`) times its own input `x`
 * (`columns` halves) into its own `out` (`rows` halves), and each answer through its final steps before its one store:
 * entry `i`'s steps are `step[i · NN__PRODUCTS__STEPS + k]` in order up to the first `NN__PRODUCTS__STEP_END`, each with
 * its operand at `operand[]`'s same place (the address of a vector of halves, or 0). A step acts on the fp32 answer of row
 * `j`; `round` rounds it to a half and back, where a composition of one-element verbs would have stored it.
 * ▶ src/docs/design/nn_six_products_contracts.md §2b, §4. */
#define NN__PRODUCTS__MAX 4u
#define NN__PRODUCTS__STEPS 8u
#define NN__PRODUCTS__STEP_END            0u   /* no more steps */
#define NN__PRODUCTS__STEP_ROUND          1u   /* t → half(t) as a float */
#define NN__PRODUCTS__STEP_BIAS           2u   /* t + v[j] */
#define NN__PRODUCTS__STEP_SCALE_FEATURE  3u   /* t · v[j] */
#define NN__PRODUCTS__STEP_SCALE_POSITION 4u   /* t · v[0], the one position's */
#define NN__PRODUCTS__STEP_SOFTPLUS       5u   /* max(t, 0) + log(1 + e^−|t|) */
#define NN__PRODUCTS__STEP_SIGMOID        6u   /* 1 / (1 + e^−t) */
#define NN__PRODUCTS__STEP_LAST           6u   /* the last the list above (`nn__products`) takes */
#define NN__PRODUCTS__STEP_SCALE          7u   /* t · c, c an fp32 constant */
#define NN__PRODUCTS__STEP_SILU           8u   /* t · σ(t) */
#define NN__PRODUCTS__STEP_TANH           9u   /* tanh(t) */
#define NN__PRODUCTS__STEP_SOFTCAP       10u   /* c · tanh(t / c), c an fp32 constant */
#define NN__PRODUCTS__STEP_ACCUMULATE    11u   /* old + t, `old` the output's value before the store */
#define NN__PRODUCTS__STEP_DECAY         12u   /* d[i] · old + t */
#define NN__PRODUCTS__STEP_GATE_SIGMOID  13u   /* t · σ(g[i][j]) */
#define NN__PRODUCTS__STEP_GATE_SILU     14u   /* t · silu(g[i][j]) */
#define NN__PRODUCTS__STEP_GATE          15u   /* t · g[i][j] */
#define NN__PRODUCTS__STEP_SOFTMAX_PARTIAL 16u /* the row's softmax's first half: P = exp(s − m) and (m, l) into a state (▶ below) */
#define NN__PRODUCTS__STEP_KINDS         17u   /* the kinds a list's steps take: 1 … 16 */
#define NN__PRODUCTS__MODE_CAUSAL        64u   /* an entry's mode, not a step: its rows a chunk's positions, each its own length (▶ below) */
#define NN__PRODUCTS__MODE_TRANSPOSED    65u   /* an entry's mode: `b`'s rows the summed axis (▶ below) */
#define NN__PRODUCTS__CONTRACT_EXACT      0u   /* nn's order: the gemv's (NN-290), then the steps */
#define NN__PRODUCTS__CONTRACT_FAST_FLOAT 1u   /* the fast float contract; a GEMV's answer is the exact one (§7) */
#define NN__PRODUCTS__CONTRACT_FAST_INT8  2u   /* tqint8 × tqint8: an exact int32 sum, then (s_b · s_a) · sum */
typedef struct nn__products {
    uint64_t codes[NN__PRODUCTS__MAX];
    uint64_t luts[NN__PRODUCTS__MAX];
    uint64_t rows[NN__PRODUCTS__MAX];
    uint64_t columns[NN__PRODUCTS__MAX];
    uint64_t d[NN__PRODUCTS__MAX];                   /* its width: 4, 5, 8 or 16 */
    uint64_t x[NN__PRODUCTS__MAX];
    uint64_t out[NN__PRODUCTS__MAX];
    uint64_t step[NN__PRODUCTS__MAX * NN__PRODUCTS__STEPS];
    uint64_t operand[NN__PRODUCTS__MAX * NN__PRODUCTS__STEPS];
    uint64_t count;
} nn__products;

/* ⭐⭐ THE TYPED LIST OF PRODUCTS — what `nn__vector__products` takes (src/docs/design/nn_six_products_contracts.md §2, §2b, §4,
 * §5; ⚖ 2026-12-21 the user's answers in §NN-314). A program's operands are nn's objects — a matrix, a vector, a view — held
 * in node arrays; when the list binds (`nn__products__of`) each is read into an `nn__operand`, the flat copy a body reads, and
 * the list's entries and steps are written once into a table on the worker, of any length, freed with the list.
 *   an operand   `at` its parent's first element (a TurboQuant matrix's first code), `stride` the parent's bytes from a row to
 *                the next, `height` its parent's rows; the view: its rows `row_start` …, `rows` of them, its columns
 *                `column_start` …, `columns` of them (a vector: one row). `scales` a TurboQuant parent's row scales (fp16 a
 *                row) or a tqint8 one's (fp32 a row), 0 for elements. `format` its datatype: `NN__DATATYPE_FP16`, `_TQFP16`,
 *                `_FP32`, `_TQ4`, `_TQ8` or `_TQINT8`. A TurboQuant view's column start lies on a rotation block.
 *   an entry     `out[i][j] = finish(Σ_k a[i][k] · b[j][k])` under the entry's `contract`: `a` the input (a vector: `i` is 0),
 *                `b` the matrix (`columns` × `inner`, a linear layer's layout), `out` the answer; its steps `steps` of the
 *                table's step array from `steps_at`. Where `out` is quantised (tqint8, tq8) the answers are stored as halves
 *                into `scratch` (`out`'s elements, the list's own) and a second pass quantises them into `out`: the bytes of
 *                halves stored, then quantised by the product that reads them (tqint8: ▶ fastGEMVint8 in `kernels.cuh`; tq8:
 *                nn's encoder, `nn__matrix__convert_tqfp16_tq`).
 *   a routed one `b` a group (`group` operands of the table's `matrices` from `group_at`, every one of `b`'s shape) and `pairs`
 *                a buffer on the worker the router writes: its first uint32 the pairs' count, then each pair three uint32s
 *                — `a`'s row, the group's matrix, `out`'s row — so each pair is the product of that row and that matrix into
 *                that out row, `i` its place in the pairs; a row's pairs land in the pairs' order (`accumulate`). 0 and 0
 *                for a plain entry, whose `b` is its own.
 *   a cache's    an entry whose `b` is a head's view of a KV cache (`nn__kv_cache__keys`, ▶ `contracts/objects/kv_cache.cuh`)
 *   entry        has `live`, the worker's address of the cache's length (a uint64): `b`'s rows — the positions — are read up to
 *                it, and `out`'s columns with them; its `b.rows` the cache's capacity. 0 for every other entry. A TurboQuant
 *                operand's `scales_stride` is the bytes from a row's scale to the next row's: a cache's head is every
 *                `key_value_heads`-th row of its plane, and its scales the same; 0 the format's own (2 a TurboQuant row, 4
 *                a tqint8 one). A family whose bodies do not read `live` or `scales_stride` leaves such an entry to nn's.
 *   a softmax's  an entry whose last step is `softmax_partial` (v4 part 2, block 1; ⚖ 2026-12-24) has `state`, the worker's
 *   entry        address of an attention residual's first row (fp32, `m`, `l`, then `b.columns` of `acc`, as
 *                `nn__vector__attention_merge` reads one; out row `i` the state's row `i`): its answers after the steps
 *                before it go as floats into the entry's scratch, and the second pass (`nn__vector__products_softmax`)
 *                takes each out row whole — a tile is the whole entry — its largest `m`, `P = exp(s − m)` stored as halves
 *                in `out`, `l` the sum of those halves in nn's order (NN-290), `m` and `l` into the state's row. `out` is
 *                halves; with `live`, a row's first `*live` columns. 0 for every other entry; the table's `softmax` counts
 *                them, so a run with none launches no second pass.
 *   a GEMM's     a plain entry's `a` may have rows — `out`'s rows, one each (v4 part 2: one entry a key-value head, its group's
 *   entry        query heads its rows): row `i` of `out` is row `i` of `a` against `b`, every row in the GEMV's order.
 *   a causal     an entry whose mode is causal (block 3; ⚖ 2026-12-24) has `causal_at`, the worker's address of a KV cache's
 *   entry        length, and `causal_group`, the query heads a position: its rows are a chunk's positions, `causal_group`
 *                rows a position, position first — row `r` is the chunk's position ⌊r / group⌋ — the chunk's first `p0` the
 *                cache's length less the chunk's positions (`a.rows / group`), and row `r` reads `b`'s rows `0 … p0 + ⌊r /
 *                group⌋`: past it an answer is −∞, its dot not taken and no step applied. A chunk of one position (decode) reads
 *                them all. 0 and 0 for every other entry.
 *   a transposed an entry whose mode is transposed (block 2; ⚖ 2026-12-24) has `transposed` 1: `b`'s rows are the summed axis —
 *   entry        `out[i][j] = finish(Σ_k a[i][k] · b[k][j])`, `a` `b.rows` wide, `out` `b.columns` — taken as the matrix is
 *                staged or expanded, never moved: a TurboQuant `b`'s row scale multiplies the input (`x'[k] = a[i][k] · s[k]`,
 *                a float, exact for two halves) and its level the term. The sum over `k` in nn's order: two positions a unit
 *                where `a` and `b` are halves, one where `x'` is a float. With `live` the positions summed are the cache's;
 *                with the causal mode, row `i`'s. The exact and fast float contracts, not int8.
 *   a step       its kind (`NN__PRODUCTS__STEP_*`) and its parameter: a vector's address, an fp32 constant's bits, or 0.
 *   the table    its addresses (OpenCL 1.2 hands a card no struct holding a pointer): the entries, the steps and the groups' matrices on the worker (`entries`, `steps`, `matrices`), which
 *                the bodies read, and the same in RAM (`…_ram`), which a family plans its launches from; `plan` a family's own, made at its
 *                first call and kept for the list's life (`plan_at` on the worker, `plan_bytes`, freed with the list, and
 *                `plan_family` the family's mark that made it), so a call plans nothing. */
typedef struct nn__operand {
    uint64_t at, scales, format, stride, height;
    uint64_t row_start, rows, column_start, columns;
    uint64_t scales_stride;
} nn__operand;
typedef struct nn__products_entry {
    nn__operand a, b, out;
    uint64_t contract, steps_at, steps, scratch;
    uint64_t group_at, group, pairs;
    uint64_t live, state;
    uint64_t causal_at, causal_group, transposed;
} nn__products_entry;
typedef struct nn__products_step {
    uint64_t kind, parameter;
} nn__products_step;
typedef struct nn__products_table {
    uint64_t entries, steps, matrices;                  /* on the worker: `nn__products_entry`, `_step`, `nn__operand` arrays */
    uint64_t entries_ram, steps_ram, matrices_ram;      /* the same in RAM */
    uint64_t count, step_count, matrix_count;
    uint64_t plan_at, plan_bytes, plan_family;
    uint64_t softmax;                                   /* the entries with a softmax's state: the second pass where not 0 */
    uint64_t caches_ram, cache_count;                   /* the KV caches its entries read the length of (heap offsets, in RAM):
                                                           each's length stored on the worker before a run, where it moved */
} nn__products_table;

/* ⭐ SEVERAL VECTORS OF ONE LENGTH, SUMMED — what `nn__vector__sum` takes, by value: `count` addresses, each of `n` halves, in
 * the order they are added. An address may be another device's memory where the family has turned direct access on
 * (`sys__device__peer_access`), which is how a tensor-parallel group's partial sums meet. */
#define NN__VECTOR_PARTS__MAX 8u
typedef struct nn__vector_parts {
    uint64_t at[NN__VECTOR_PARTS__MAX];
    uint64_t count;
} nn__vector_parts;

/* ⭐⭐ HOW A SILICON LIKES ITS GEMM TILED — ⚖ *"the actual gemm primitive become a silicon capability over the
 * generic code. the point is that we can use methods to get the silicons preferred params for things like
 * gemm tiling size"*. The expert-major bodies (`kernels/kernels.cuh`) are written once against these numbers,
 * and a family changes how they run by answering `nn__silicon__gemm_tile` (▶ below).
 *     w_rows   rows of the matrix a block works on at once: each lane decodes one code of each
 *     x_rows   rows of `x` each decoded code is multiplied into before the next is decoded — the reuse that
 *              makes a batch cheaper than its rows one at a time
 * A tile holds `w_rows · x_rows` running sums in each lane, so the two are capped by what a body can keep in
 * registers. */
#define NN__GEMM_TILE__W_ROWS_MAX 4u
#define NN__GEMM_TILE__X_ROWS_MAX 8u
typedef struct nn__gemm_tile {
    uint32_t w_rows;
    uint32_t x_rows;
} nn__gemm_tile;

/* ══ ⭐⭐⭐ nn's DOORS — THE ONE LIST BOTH SIDES OF A FAMILY AGREE ON ═════════════════════════════════════
 *
 * ⚖ *"doors gathered by macros like the verbs."* One row per door: the package forwarded in, the name the
 * program calls it by, the function that is the door (`nn/gpu/doors.cuh`), and its parameters. From
 * this one list come the table's SHAPE (`nn__dispatcher`, below), each family's FILLING of it (in the
 * family's binary, where those doors are compiled against the family's launch), and the
 * program's CALLS through it — so the three cannot disagree about an order or a signature.
 * ⛳ A ROW IS ONLY EVER APPENDED. The table carries its size, and a program reads no further than the
 *   size it was built with, so a door added at the end is invisible to an older program rather than
 *   misread by it.
 * ⛳ A ROW'S PARAMETERS ARE ITS KERNEL'S, TYPE FOR TYPE, because the door hands each one to the kernel by
 *   address and the kernel reads it at its own width. Written once here, the compiler holds the program's
 *   call, the family's door and the kernel to the same list. Nothing in them names a vendor: `uint16_t*`
 *   is `stdint.h`. ▶ `nn/gpu/doors.cuh` for what each door runs, and the three that answer a value. */
#define nn__CONTRACT__DOORS(X, PKG) \
    X(PKG, void, nn__vector__zero,                  nn_base__vector__zero,                           (uint16_t* vector, uint64_t length)) \
    X(PKG, void, nn__vector__exp_fp16_fp16,         nn_base__vector__exp_fp16_fp16,                  (uint16_t* out, const uint16_t* values, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__softplus_fp16_fp16,    nn_base__vector__softplus_fp16_fp16,             (uint16_t* out, const uint16_t* values, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__scale_fp16_fp16,       nn_base__vector__scale_fp16_fp16,                (uint16_t* out, const uint16_t* values, uint64_t length, float factor, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__add_fp16_fp16_fp16,    nn_base__vector__add_fp16_fp16_fp16,             (uint16_t* out, const uint16_t* first, const uint16_t* second, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__pointwise_multiply_fp16_fp16_fp16, nn_base__vector__pointwise_multiply_fp16_fp16_fp16, (uint16_t* out, const uint16_t* first, const uint16_t* second, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__rmsnorm_fp16_fp16_fp16, nn_base__vector__rmsnorm_fp16_fp16_fp16,         (uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__l2_normalize_fp16_fp16, nn_base__vector__l2_normalize_fp16_fp16,         (uint16_t* out, const uint16_t* values, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__softmax_fp16_fp16,     nn_base__vector__softmax_fp16_fp16,              (uint16_t* out, const uint16_t* values, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__sigmoid_fp16_fp16,     nn_base__vector__sigmoid_fp16_fp16,              (uint16_t* out, const uint16_t* values, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__scale_by_element_fp16_fp16_fp16, nn_base__vector__scale_by_element_fp16_fp16_fp16, (uint16_t* out, const uint16_t* values, const uint16_t* factors, uint64_t element, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__transpose,             nn_base__matrix__transpose,                      (uint16_t* out, const uint16_t* source, uint64_t rows, uint64_t columns)) \
    X(PKG, void, nn__matrix__row_mark,              nn_base__matrix__row_mark,                       (uint32_t* mark, uint64_t places, const int32_t* order, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__row_check,             nn_base__matrix__row_check,                      (const uint32_t* mark, uint64_t places, const int32_t* order, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__row_place,             nn_base__matrix__row_place,                      (uint16_t* out, const uint16_t* source, const uint32_t* mark, uint64_t places, uint64_t row)) \
    X(PKG, void, nn__matrix__row_put,               nn_base__matrix__row_put,                        (uint16_t* out, const uint16_t* source, const uint32_t* mark, uint64_t places, uint64_t row)) \
    X(PKG, void, nn__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16, nn_base__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16, (uint16_t* out, const uint16_t* weights, const uint16_t* values, uint64_t rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__result__argmax_fp16,           nn_base__result__argmax_fp16,                    (uint64_t* out, uint64_t stamp, const uint16_t* values, uint64_t length)) \
    X(PKG, void, nn__result__dot_product_fp16_fp16, nn_base__result__dot_product_fp16_fp16,          (uint64_t* out, uint64_t stamp, const uint16_t* first, const uint16_t* second, uint64_t length)) \
    X(PKG, void, nn__result__element_at,            nn_base__result__element_at,                     (uint64_t* out, uint64_t stamp, const uint16_t* values, uint64_t index)) \
    X(PKG, void, nn__vector__silu_multiply,         nn_base__vector__silu_multiply,                  (uint16_t* out, const uint16_t* gate, const uint16_t* up, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__decay_add_outer,       nn_base__matrix__decay_add_outer,                (float* state, const uint16_t* key, const uint16_t* delta, float decay, uint64_t key_dimension, uint64_t value_dimension)) \
    X(PKG, void, nn__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16, nn_base__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16, (uint16_t* out, const float* state, const uint16_t* values, uint64_t key_dimension, uint64_t value_dimension, unsigned int* overflowed)) \
    X(PKG, void, nn__deltanet__conv_step,           nn_base__deltanet__conv_step,                    (uint16_t* out, uint16_t* window, const uint16_t* weight, const uint16_t* values, uint64_t channels, unsigned int* overflowed)) \
    X(PKG, void, nn__expert__multiply_fp16,         nn_base__expert__multiply_fp16,                  (uint16_t* out, const uint16_t* weights, const uint16_t* values, uint64_t rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__convert_tq_tqfp16,     nn_base__matrix__convert_tq_tqfp16,              (uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_tq_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16, (uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__hadamard_rotate,       nn_base__vector__hadamard_rotate,                (uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__rotate_halves,         nn_base__vector__rotate_halves,                  (uint16_t* out, const uint16_t* values, const float* angles, uint64_t heads, uint64_t head_dimension, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_scores,      nn_base__vector__attention_scores,               (float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length)) \
    X(PKG, void, nn__vector__attention_mix,         nn_base__vector__attention_mix,                  (uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__rope_angles,           nn_base__vector__rope_angles,                    (float* angles, uint64_t position, float theta, uint64_t head_dimension)) \
    X(PKG, void, nn__vector__attention_weights,     nn_base__vector__attention_weights,              (float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length)) \
    X(PKG, void, nn__vector__attention_residual_mix, nn_base__vector__attention_residual_mix,         (float* residual, const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length)) \
    X(PKG, void, nn__vector__attention_merge,       nn_base__vector__attention_merge,                (float* into, const float* first, const float* second, uint64_t query_heads, uint64_t head_dimension)) \
    X(PKG, void, nn__vector__attention_finish,      nn_base__vector__attention_finish,               (uint16_t* out, const float* residual, uint64_t query_heads, uint64_t head_dimension, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__top_k,                 nn_base__vector__top_k,                          (uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, uint64_t length, uint64_t k)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16, (uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__delta_update_readout_rmsnorm_gate, nn_base__vector__delta_update_readout_rmsnorm_gate, (float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t key_heads, uint64_t value_heads, uint64_t head_dimension, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16, (uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16, (uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16, (uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_grouped_int8_tq8_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_grouped_int8_tq8_tqfp16_fp16, (uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16, (uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_grouped_sum_int8_tq8_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq8_tqfp16_fp16, (uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16, (float* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight, uint64_t slots, uint64_t stride, uint64_t first, uint64_t rows, uint64_t columns)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_grouped_products_int8_tq8_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq8_tqfp16_fp16, (float* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight, uint64_t slots, uint64_t stride, uint64_t first, uint64_t rows, uint64_t columns)) \
    X(PKG, void, nn__expert__products_sum,          nn_base__expert__products_sum,                   (uint16_t* out, const float* products, const float* others, uint64_t order, uint64_t count, const uint16_t* residual, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__silu_multiply,         nn_base__matrix__silu_multiply,                  (uint16_t* out, const uint16_t* gu, uint64_t pairs, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__expert__rows,                  nn_base__expert__rows,                           (uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__expert__rows_sum,              nn_base__expert__rows_sum,                       (float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns)) \
    X(PKG, void, nn__expert__rows_sum_grouped,      nn_base__expert__rows_sum_grouped,               (float* acc, nn__expert_groups down, const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t columns)) \
    X(PKG, void, nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16, nn_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16, (uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__expert__rows_finish,           nn_base__expert__rows_finish,                    (uint16_t* out, float* acc, const uint16_t* residual, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__expert__rows_reduce,           nn_base__expert__rows_reduce,                    (uint16_t* out, float* acc, const uint16_t* residual, uint64_t length, uint64_t key, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__rmsnorm_fp16_fp16_fp16, nn_base__matrix__rmsnorm_fp16_fp16_fp16,         (uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length, uint64_t rows, uint64_t x_stride, uint64_t o_stride, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__rotate_halves,         nn_base__matrix__rotate_halves,                  (uint16_t* out, const uint16_t* values, const float* angles, uint64_t rows, uint64_t heads, uint64_t head_stride, uint64_t row_stride, uint64_t rotated, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__rope_angles,           nn_base__matrix__rope_angles,                    (float* angles, uint64_t first, float theta, uint64_t head_dimension, uint64_t rows)) \
    X(PKG, void, nn__matrix__rope_angles_multimodal, nn_base__matrix__rope_angles_multimodal,         (float* angles, const uint32_t* positions, float theta, uint64_t head_dimension, uint64_t rows, uint64_t sections)) \
    X(PKG, void, nn__matrix__rope_angles_axial,     nn_base__matrix__rope_angles_axial,              (float* angles, const uint32_t* positions, float theta, uint64_t head_dimension, uint64_t rows)) \
    X(PKG, void, nn__matrix__layernorm,             nn_base__matrix__layernorm,                      (uint16_t* out, const uint16_t* values, const uint16_t* weight, const uint16_t* b, uint64_t length, uint64_t rows, uint64_t x_stride, uint64_t o_stride, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__add_bias,              nn_base__matrix__add_bias,                       (uint16_t* out, const uint16_t* values, const uint16_t* b, uint64_t length, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__gelu,                  nn_base__vector__gelu,                           (uint16_t* out, const uint16_t* values, uint64_t length, uint64_t exact, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__attention_set,         nn_base__matrix__attention_set,                  (uint16_t* out, const uint16_t* qkv, uint64_t rows, uint64_t heads, uint64_t head_dimension, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__attention_limits,      nn_base__matrix__attention_limits,               (uint16_t* out, const uint16_t* query, const uint16_t* keys, const uint16_t* values, const uint32_t* limits, uint64_t rows, uint64_t heads, uint64_t head_dimension, uint64_t q_stride, uint64_t kv_stride, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__gated_add,             nn_base__matrix__gated_add,                      (uint16_t* out, const uint16_t* first, const uint16_t* second, const uint16_t* gate, uint64_t length, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__tanh_fp16_fp16,        nn_base__vector__tanh_fp16_fp16,                 (uint16_t* out, const uint16_t* values, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__silu,                  nn_base__vector__silu,                           (uint16_t* out, const uint16_t* values, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__convolution__unfold_rows,      nn_base__convolution__unfold_rows,               (uint16_t* out, const uint16_t* values, uint64_t H, uint64_t weights, uint64_t C, uint64_t kh, uint64_t kw, uint64_t stride, uint64_t pad_top, uint64_t pad_left, uint64_t up, uint64_t Wo, uint64_t r0, uint64_t rows)) \
    X(PKG, void, nn__convolution__depth_to_space_rows, nn_base__convolution__depth_to_space_rows,       (uint16_t* out, const uint16_t* values, uint64_t H, uint64_t weights, uint64_t C, uint64_t f)) \
    X(PKG, void, nn__matrix__hadamard_ladder,       nn_base__matrix__hadamard_ladder,                (uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t columns, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__attention_causal_scores, nn_base__matrix__attention_causal_scores,        (float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_causal_mix,  nn_base__matrix__attention_causal_mix,           (uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__attention_gate,        nn_base__matrix__attention_gate,                 (uint16_t* out, const uint16_t* att, const uint16_t* qg, uint64_t heads, uint64_t head_dimension, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__deltanet_gates,        nn_base__matrix__deltanet_gates,                 (uint16_t* beta, uint16_t* gate, const uint16_t* first, const uint16_t* second, const uint16_t* a_log, const uint16_t* dt_bias, uint64_t heads, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__deltanet__conv_step_rows,      nn_base__deltanet__conv_step_rows,               (uint16_t* out, uint16_t* window, const uint16_t* weight, const uint16_t* values, uint64_t channels, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__delta_update_readout_rmsnorm_gate_silu, nn_base__matrix__delta_update_readout_rmsnorm_gate_silu, (float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t key_heads, uint64_t value_heads, uint64_t head_dimension, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__hadamard_blocks,       nn_base__vector__hadamard_blocks,                (uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t length, uint64_t block, uint64_t inverse, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__convert_tqfp16_tq,     nn_base__matrix__convert_tqfp16_tq,              (uint8_t* codes, uint16_t* scales, const uint16_t* values, uint64_t rows, uint64_t columns, uint64_t bits, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_weights_tq,  nn_base__vector__attention_weights_tq,           (float* scores, float* residual, const uint16_t* query, const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d)) \
    X(PKG, void, nn__vector__attention_residual_mix_tq, nn_base__vector__attention_residual_mix_tq,      (float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d)) \
    X(PKG, void, nn__vector__attention_hyper_connection_logits, nn_base__vector__attention_hyper_connection_logits, (float* lg, const uint16_t* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult, float norm_eps)) \
    X(PKG, void, nn__vector__attention_hyper_connection_pre, nn_base__vector__attention_hyper_connection_pre, (uint16_t* out, float* mix, const uint16_t* streams, const uint16_t* base, const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_hyper_connection_post, nn_base__vector__attention_hyper_connection_post, (uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* mix, uint64_t hidden, uint64_t mult, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_kimi_delta_step, nn_base__vector__attention_kimi_delta_step,      (float* state, const uint16_t* convolved, const uint16_t* f, const uint16_t* b, const uint16_t* dt, const uint16_t* a_log, const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads, uint64_t head_dimension, float lower, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__top_k_biased,          nn_base__vector__top_k_biased,                   (uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, const uint16_t* bias, uint64_t length, uint64_t k, float scale)) \
    X(PKG, void, nn__vector__clamp_silu_multiply,   nn_base__vector__clamp_silu_multiply,            (uint16_t* act, const uint16_t* gu, uint64_t pairs, uint64_t length, float limit, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_absorb,      nn_base__vector__attention_absorb,               (uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope, uint64_t latent, uint64_t stride, float scale, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_expand,      nn_base__vector__attention_expand,               (uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__layernorm,             nn_base__vector__layernorm,                      (uint16_t* out, const uint16_t* values, const uint16_t* weight, const uint16_t* b, uint64_t length, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_index_pool,  nn_base__vector__attention_index_pool,           (uint16_t* pooled, const uint16_t* keys, const uint16_t* gates, const uint16_t* ape, uint64_t first, uint64_t pools, uint64_t dim, uint64_t kpool, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_index_scores, nn_base__vector__attention_index_scores,         (float* scores, const uint16_t* query, const uint16_t* weight, const uint16_t* pooled, uint64_t heads, uint64_t dim, uint64_t pools, float scale)) \
    X(PKG, void, nn__vector__attention_index_select, nn_base__vector__attention_index_select,         (uint32_t* index, uint32_t* count, const float* scores, uint64_t pools, uint64_t keys, uint64_t kpool, uint64_t tail_first, uint64_t tail)) \
    X(PKG, void, nn__vector__attention_index_gather, nn_base__vector__attention_index_gather,         (uint16_t* out, const uint16_t* source, const uint32_t* index, uint64_t length, uint64_t row)) \
    X(PKG, void, nn__vector__attention_index_blocks, nn_base__vector__attention_index_blocks,         (float* out, const float* scores, uint64_t pools, uint64_t block)) \
    X(PKG, void, nn__vector__copy,                  nn_base__vector__copy,                           (uint16_t* out, const uint16_t* in, uint64_t length)) \
    X(PKG, void, nn__matrix__attention_hyper_connection_logits, nn_base__matrix__attention_hyper_connection_logits, (float* lg, const uint16_t* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult, float norm_eps, uint64_t rows, uint64_t lg_stride)) \
    X(PKG, void, nn__matrix__attention_hyper_connection_pre, nn_base__matrix__attention_hyper_connection_pre, (uint16_t* out, float* mix, const uint16_t* streams, const uint16_t* base, const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters, float epsilon, uint64_t rows, uint64_t mix_stride, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__attention_hyper_connection_post, nn_base__matrix__attention_hyper_connection_post, (uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* mix, uint64_t hidden, uint64_t mult, uint64_t rows, uint64_t mix_stride, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__attention_kimi_delta_step, nn_base__matrix__attention_kimi_delta_step,      (float* state, const uint16_t* convolved, const uint16_t* f, const uint16_t* b, const uint16_t* dt, const uint16_t* a_log, const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads, uint64_t head_dimension, float lower, float epsilon, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16, nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16, (uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__matrix_multiply_grouped_pairs_int8_tq8_tqfp16_fp16, nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq8_tqfp16_fp16, (uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__expert__rows_sum_int8_tq4,  nn_base__expert__rows_sum_int8_tq4,           (float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns)) \
    X(PKG, void, nn__expert__rows_sum_int8_tq8,  nn_base__expert__rows_sum_int8_tq8,           (float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns)) \
    X(PKG, void, nn__vector__rank_1_dots,           nn_base__vector__rank_1_dots,                    (float* s, const uint16_t* vector, const uint32_t* element, const uint16_t* values, const uint16_t* weight, const uint32_t* w_at, uint64_t length, uint64_t columns, uint64_t x_stride, uint64_t w_stride)) \
    X(PKG, void, nn__matrix__rank_1_add,            nn_base__matrix__rank_1_add,                     (uint16_t* out, const uint16_t* r, const float* s, uint64_t length, uint64_t per, uint64_t rows, uint64_t out_stride, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__rank_1_spread,         nn_base__matrix__rank_1_spread,                  (float* acc, const uint16_t* r, const float* s, const uint32_t* row_of, uint64_t length, uint64_t rows, uint64_t row_stride)) \
    X(PKG, void, nn__vector__attention_score,       nn_base__vector__attention_score,                (float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length)) \
    X(PKG, void, nn__matrix__attention_softmax,     nn_base__matrix__attention_softmax,              (float* scores, uint64_t rows, uint64_t length)) \
    X(PKG, void, nn__matrix__attention_causal_scores_grouped, nn_base__matrix__attention_causal_scores_grouped, (float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_causal_softmax, nn_base__matrix__attention_causal_softmax,       (float* scores, uint64_t query_heads, uint64_t first, uint64_t rows)) \
    X(PKG, void, nn__vector__penalize,              nn_base__vector__penalize,                       (uint16_t* values, uint64_t length, const uint64_t* ids, uint64_t stride, uint64_t count, float penalty, unsigned int* overflowed)) \
    X(PKG, void, nn__result__draw,                  nn_base__result__draw,                           (uint64_t* out, uint64_t stamp, const uint16_t* weight, uint64_t k, float top_p, uint64_t seed, uint64_t position)) \
    X(PKG, void, nn__matrix__attention_weights,     nn_base__matrix__attention_weights,              (float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_residual_mix, nn_base__matrix__attention_residual_mix,         (float* residual, const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_weights_tq,  nn_base__matrix__attention_weights_tq,           (float* scores, float* residual, const uint16_t* query, const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_residual_mix_tq, nn_base__matrix__attention_residual_mix_tq,      (float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d, uint64_t rows)) \
    X(PKG, void, nn__vector__sum,                   nn_base__vector__sum,                            (uint16_t* out, nn__vector_parts parts, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__rotate_adjacent_pairs, nn_base__vector__rotate_adjacent_pairs,          (uint16_t* out, const uint16_t* values, const float* angles, uint64_t heads, uint64_t head_stride, uint64_t rotated, uint64_t inverse, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_softmax_sink, nn_base__vector__attention_softmax_sink,         (float* scores, const uint16_t* sink, uint64_t rows, uint64_t length)) \
    X(PKG, void, nn__vector__attention_hyper_connection_collapse_fp32, nn_base__vector__attention_hyper_connection_collapse_fp32, (float* out, const float* mix, const float* streams, uint64_t hidden, uint64_t mult)) \
    X(PKG, void, nn__vector__top_k_scored,          nn_base__vector__top_k_scored,                   (uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score)) \
    X(PKG, void, nn__vector__engram_gate_fp32,      nn_base__vector__engram_gate_fp32,               (float* streams, const uint16_t* kv, const uint16_t* weight, uint64_t hidden, uint64_t mult, float epsilon)) \
    X(PKG, void, nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16, nn_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16, (uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns, uint64_t length, uint64_t out_stride, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__rmsnorm_hadamard_rotate, nn_base__vector__rmsnorm_hadamard_rotate,        (uint16_t* rotated, uint16_t* out, const uint16_t* values, const uint16_t* weight, const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_hyper_connection_logits_fp32, nn_base__vector__attention_hyper_connection_logits_fp32, (float* lg, const float* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult, float norm_eps)) \
    X(PKG, void, nn__vector__attention_hyper_connection_pre_fp32, nn_base__vector__attention_hyper_connection_pre_fp32, (float* out, float* mix, const float* streams, const uint16_t* base, const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters, float epsilon)) \
    X(PKG, void, nn__vector__attention_hyper_connection_post_fp32, nn_base__vector__attention_hyper_connection_post_fp32, (float* out, const float* streams, const uint16_t* y, const float* mix, uint64_t hidden, uint64_t mult)) \
    X(PKG, void, nn__vector__rmsnorm_fp32_fp16_fp16, nn_base__vector__rmsnorm_fp32_fp16_fp16,         (uint16_t* out, const float* values, const uint16_t* weight, uint64_t length, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__convert_fp16_fp32,     nn_base__vector__convert_fp16_fp32,              (float* out, const uint16_t* values, uint64_t length)) \
    X(PKG, void, nn__matrix__copy,                  nn_base__matrix__copy,                           (uint16_t* out, uint64_t out_row, const uint16_t* in, uint64_t in_row, uint64_t width, uint64_t rows)) \
    X(PKG, void, nn__expert__multiply_fp16_rows,    nn_base__expert__multiply_fp16_rows,             (uint16_t* out, const uint16_t* weights, const uint16_t* values, uint64_t rows, uint64_t columns, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__top_k_biased,          nn_base__matrix__top_k_biased,                   (uint64_t* values, uint64_t stride, uint64_t values_row, uint16_t* weights, uint64_t weights_row, const uint16_t* x, const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_absorb,      nn_base__matrix__attention_absorb,               (uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope, uint64_t latent, uint64_t stride, float scale, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__attention_expand,      nn_base__matrix__attention_expand,               (uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__attention_kimi_delta_decays, nn_base__matrix__attention_kimi_delta_decays,    (float* eg, const uint16_t* f, const uint16_t* dt, const uint16_t* a_log, uint64_t heads, uint64_t head_dimension, float lower, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_kimi_delta_step_decayed, nn_base__matrix__attention_kimi_delta_step_decayed, (float* state, const uint16_t* convolved, const float* eg, const uint16_t* b, const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads, uint64_t head_dimension, float epsilon, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__attention_index_scores, nn_base__matrix__attention_index_scores,         (float* scores, uint64_t scores_row, const uint16_t* query, const uint16_t* weight, const uint16_t* pooled, uint64_t heads, uint64_t dim, uint64_t len0, uint64_t kpool, uint64_t rows, float scale)) \
    X(PKG, void, nn__matrix__attention_index_select, nn_base__matrix__attention_index_select,         (uint32_t* index, uint64_t index_row, uint32_t* counts, const float* scores, uint64_t scores_row, uint64_t keys, uint64_t kpool, uint64_t len0, uint64_t rows, uint64_t tail)) \
    X(PKG, void, nn__matrix__attention_index_gather, nn_base__matrix__attention_index_gather,         (uint16_t* out, uint64_t out_row, const uint16_t* source, const uint32_t* index, uint64_t index_row, const uint32_t* counts, uint64_t most, uint64_t row, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_score,       nn_base__matrix__attention_score,                (float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row, const uint16_t* keys, uint64_t k_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t most, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_softmax_lengths, nn_base__matrix__attention_softmax_lengths,      (float* scores, uint64_t p_row, const uint32_t* lens, uint64_t heads, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_softmax_sink, nn_base__matrix__attention_softmax_sink,          (float* scores, uint64_t p_row, const uint32_t* lens, const uint16_t* sink, uint64_t heads, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_ring_gather, nn_base__matrix__attention_ring_gather,            (uint16_t* out, uint64_t out_row, uint32_t* lens, const uint16_t* ring, const uint16_t* fresh, const uint16_t* pooled, uint64_t window, uint64_t ratio, uint64_t width, uint64_t first, uint64_t from, uint64_t most, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_mix,         nn_base__matrix__attention_mix,                  (uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values, uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__top_k,                 nn_base__matrix__top_k,                          (uint64_t* values, uint64_t stride, uint64_t values_row, uint16_t* weights, uint64_t weights_row, const uint16_t* x, uint64_t length, uint64_t k, uint64_t rows)) \
    X(PKG, void, nn__expert__pairs_rows,            nn_base__expert__pairs_rows,                     (uint32_t* pairs, uint64_t length, uint64_t x_step, uint64_t x_at, uint64_t out_step, uint64_t out_at)) \
    X(PKG, void, nn__matrix__delta_update_readout_rmsnorm_gate, nn_base__matrix__delta_update_readout_rmsnorm_gate, (float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* g, const uint16_t* weight, uint16_t* out, uint64_t key_heads, uint64_t value_heads, uint64_t head_dimension, uint64_t rows, unsigned int gate, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__rmsnorm_fp32_fp16_fp16, nn_base__matrix__rmsnorm_fp32_fp16_fp16,         (uint16_t* out, const float* values, const uint16_t* weight, uint64_t length, uint64_t rows, uint64_t period, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__scale_silu_hadamard_rotate, nn_base__vector__scale_silu_hadamard_rotate,     (uint16_t* rotated, uint16_t* act, const uint16_t* a, const uint16_t* sign, uint64_t rank, float scale, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__gate_sigmoid_mean,     nn_base__vector__gate_sigmoid_mean,              (uint16_t* into, uint16_t* inj, const uint16_t* gt, const uint16_t* an, const uint16_t* ij, uint64_t hidden, uint64_t streams, float mean, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__softcap_silu_multiply, nn_base__vector__softcap_silu_multiply,          (uint16_t* act, const uint16_t* gu, uint64_t pairs, uint64_t length, float gate_cap, float up_cap, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__l2_clip,               nn_base__matrix__l2_clip,                        (uint16_t* out, const uint16_t* values, uint64_t rows, uint64_t length, float limit, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__add_fp32_fp32_fp32,    nn_base__vector__add_fp32_fp32_fp32,             (float* out, const float* first, const float* second, uint64_t length)) \
    X(PKG, void, nn__convolution__step,             nn_base__convolution__step,                      (uint16_t* out, uint16_t* window, const uint16_t* weight, const uint16_t* made, const uint16_t* values, uint64_t width, uint64_t count, uint64_t group, float scale, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__gate_tanh,             nn_base__vector__gate_tanh,                      (uint16_t* out, const uint16_t* first, const uint16_t* second, const uint16_t* forget, const uint16_t* gain, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_states,      nn_base__vector__attention_states,               (uint16_t* out, const uint16_t* query, const uint16_t* states, const uint16_t* current, uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__pointwise_multiply_l2_clip_scale, nn_base__matrix__pointwise_multiply_l2_clip_scale, (uint16_t* out, const uint16_t* values, const uint16_t* scale, uint64_t rows, uint64_t length, float limit, float factor, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__gate_sigmoid,          nn_base__vector__gate_sigmoid,                   (uint16_t* out, const uint16_t* values, const uint16_t* gate, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_softmax_sink_bias, nn_base__vector__attention_softmax_sink_bias,    (float* scores, const float* bias, const uint16_t* sink, uint64_t rows, uint64_t length)) \
    X(PKG, void, nn__vector__rmsnorm_pair_hadamard_rotate, nn_base__vector__rmsnorm_pair_hadamard_rotate,   (uint16_t* rotated, uint16_t* out, const uint16_t* first, const uint16_t* second, const uint16_t* weight, const uint16_t* sign, uint64_t length, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__convolution__step_add,         nn_base__convolution__step_add,                  (uint16_t* out, uint16_t* sum, uint16_t* window, const uint16_t* weight, const uint16_t* made, const uint16_t* values, const uint16_t* add, uint64_t width, uint64_t count, uint64_t group, float scale, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__hadamard_rotate_multiply_gate_tanh, nn_base__vector__hadamard_rotate_multiply_gate_tanh, (uint16_t* out, uint16_t* rotated, uint16_t* products, const uint16_t* first, const uint16_t* second, const uint16_t* rank, const uint16_t* sign, const uint8_t* codes, uint64_t codes_room, const uint8_t* scales, uint64_t scales_room, uint64_t d, uint64_t length, uint64_t width, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__attention_states,      nn_base__matrix__attention_states,               (uint16_t* out, const uint16_t* query, const uint16_t* states, const uint16_t* current, uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current, float epsilon, uint64_t length, uint64_t states_stride, uint64_t current_stride, uint64_t o_stride, unsigned int* overflowed)) \
    X(PKG, void, nn__convolution__step_rows,        nn_base__convolution__step_rows,                 (uint16_t* out, uint16_t* sum, uint16_t* window, const uint16_t* weight, const uint16_t* made, const uint16_t* values, const uint16_t* add, uint64_t width, uint64_t count, uint64_t group, float scale, uint64_t length, uint64_t made_stride, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__attention_window_scores, nn_base__matrix__attention_window_scores,        (float* scores, uint64_t p_row, const uint16_t* query, const uint16_t* keys, uint64_t k_row, const uint16_t* bq, const uint16_t* table, uint64_t last, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t rank, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_window_softmax, nn_base__matrix__attention_window_softmax,       (float* scores, uint64_t p_row, const uint16_t* sink, uint64_t sink_row, uint64_t len0, uint64_t step, uint64_t heads, uint64_t rows)) \
    X(PKG, void, nn__matrix__attention_window_mix,  nn_base__matrix__attention_window_mix,           (uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values, uint64_t v_row, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__attention_residual_sink_bias, nn_base__vector__attention_residual_sink_bias,   (float* scores, float* residual, const float* bias, const uint16_t* sink, uint64_t query_heads, uint64_t head_dimension, uint64_t first, uint64_t length)) \
    X(PKG, void, nn__matrix__attention_hyper_connection_post_fp32, nn_base__matrix__attention_hyper_connection_post_fp32, (float* out, const float* streams, const uint16_t* y, const float* post, uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden, uint64_t mult, uint64_t rows)) \
    X(PKG, void, nn__matrix__scale_by_element,      nn_base__matrix__scale_by_element,               (uint16_t* out, const uint16_t* values, const uint16_t* a, uint64_t length, uint64_t rows, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__rmsnorm_hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16, nn_base__vector__rmsnorm_hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16, (uint16_t* out, uint16_t* rotated, uint16_t* o, const uint16_t* values, const uint16_t* weight, const uint16_t* sign, nn__matrix_groups gate, uint64_t length, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__rmsnorm_pair_hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16, nn_base__vector__rmsnorm_pair_hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16, (uint16_t* out, uint16_t* rotated, uint16_t* o, const uint16_t* first, const uint16_t* second, const uint16_t* weight, const uint16_t* sign, nn__matrix_groups gate, uint64_t length, float epsilon, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16, nn_base__vector__hadamard_rotate_matrix_multiply_vector_grouped_tq_tqfp16_fp16, (uint16_t* out, uint16_t* rotated, const uint16_t* values, const uint16_t* sign, nn__matrix_groups gate, uint64_t length, unsigned int* overflowed)) \
    /* ⭐ A·Bᵀ over a TurboQuant table: each of its rows against every row of halves, out fp16 a row of the table's (NN-262) */ \
    X(PKG, void, nn__matrix__multiply_transpose_tq_tqfp16_fp16, nn_base__matrix__multiply_transpose_tq_tqfp16_fp16, (uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t values_rows, uint64_t columns, unsigned int* overflowed)) \
    /* ⭐ a TurboQuant table's rows mixed by an fp16 vector, out tqfp16 — the answer turned, as the rows are (NN-262) */ \
    X(PKG, void, nn__vector__matrix_transpose_multiply_vector_tq_fp16_tqfp16, nn_base__vector__matrix_transpose_multiply_vector_tq_fp16_tqfp16, (uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed)) \
    /* ⭐ the weighted sum over `length` inputs, a door a width (NN-238): input `k` exactly the one-input door's answers */ \
    /*   `out`, `values`, `weight` and `residual` each `k` strides on (in halves), a `weight_stride` 0 one weight for all */ \
    X(PKG, void, nn__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16, nn_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16, (uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values, uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride, const uint16_t* residual, uint64_t residual_stride, uint64_t rows, uint64_t columns, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16, nn_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16, (uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values, uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride, const uint16_t* residual, uint64_t residual_stride, uint64_t rows, uint64_t columns, uint64_t length, unsigned int* overflowed)) \
    /* ⭐ the scored router over two routers' logits, an expert's score their scores' sum, each weight times its expert's factor — ERNIE 5.5's */ \
    X(PKG, void, nn__vector__top_k_scored_pair, nn_base__vector__top_k_scored_pair, (uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, const uint16_t* bias, const uint16_t* factor, uint64_t length, uint64_t k, uint64_t score)) \
    X(PKG, void, nn__matrix__top_k_scored_pair, nn_base__matrix__top_k_scored_pair, (uint64_t* values, uint64_t stride, uint64_t values_row, uint16_t* weights, uint64_t weights_row, const uint16_t* x, const uint16_t* bias, const uint16_t* factor, uint64_t length, uint64_t k, uint64_t score, uint64_t rows)) \
    /* ⭐ multimax: a logit bent past four knees, the head's last step — ERNIE 5.5's */ \
    X(PKG, void, nn__vector__multimax, nn_base__vector__multimax, (uint16_t* out, const uint16_t* values, const uint16_t* knees, uint64_t length, unsigned int* overflowed)) \
    /* ⭐ the hyper-connection's logits and collapse over `rows` rows, the streams floats — a row its one-row door's */ \
    X(PKG, void, nn__matrix__attention_hyper_connection_logits_fp32, nn_base__matrix__attention_hyper_connection_logits_fp32, (float* lg, const float* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult, float norm_eps, uint64_t rows, uint64_t lg_stride)) \
    X(PKG, void, nn__matrix__attention_hyper_connection_pre_fp32, nn_base__matrix__attention_hyper_connection_pre_fp32, (float* out, float* mix, const float* streams, const uint16_t* base, const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters, float epsilon, uint64_t rows, uint64_t mix_stride)) \
    /* ⭐ adjacent pairs turned, each row by its own angles */ \
    X(PKG, void, nn__matrix__rotate_adjacent_pairs, nn_base__matrix__rotate_adjacent_pairs, (uint16_t* out, const uint16_t* values, const float* angles, uint64_t rows, uint64_t heads, uint64_t head_stride, uint64_t row_stride, uint64_t rotated, uint64_t inverse, unsigned int* overflowed)) \
    /* ⭐ an int32 vector's quotients and remainders, rounded toward zero as sys's: by a vector's elements, or by `divisor` where `second` is 0 */ \
    X(PKG, void, nn__vector__quotient_int32_int32_int32, nn_base__vector__quotient_int32_int32_int32, (int32_t* out, const int32_t* first, const int32_t* second, int32_t divisor, uint64_t length, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__remainder_int32_int32_int32, nn_base__vector__remainder_int32_int32_int32, (int32_t* out, const int32_t* first, const int32_t* second, int32_t divisor, uint64_t length, unsigned int* overflowed)) \
    /* ⭐ the fast GEMM (NN-311): halves summed in fp32 in the hardware's order — a bound, not nn's bytes (▶ kernels.cuh) */ \
    X(PKG, void, nn__matrix__matrix_multiply_fast_fp16_fp16_fp16, nn_base__matrix__matrix_multiply_fast_fp16_fp16_fp16, (uint16_t* out, const uint16_t* a, const uint16_t* b, uint64_t rows, uint64_t columns, uint64_t inner, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__matrix_multiply_fast_tq8_tqfp16_fp16, nn_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16, (uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__matrix_multiply_fast_tq4_tqfp16_fp16, nn_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16, (uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__expert__rows_sum_fast_tq8,     nn_base__expert__rows_sum_fast_tq8,             (float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t columns)) \
    X(PKG, void, nn__expert__rows_sum_fast_tq4,     nn_base__expert__rows_sum_fast_tq4,             (float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t columns)) \
    X(PKG, void, nn__expert__rows_sum_grouped_fast_tq, nn_base__expert__rows_sum_grouped_fast_tq, (float* acc, nn__expert_groups down, const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t columns)) \
    X(PKG, void, nn__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16, nn_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16, (uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows, uint64_t columns, unsigned int* overflowed)) \
    /* ⭐ a list of products in one call (§2b): each entry its matrix, its input, its out and its final steps (▶ above) */ \
    X(PKG, void, nn__vector__products_tq_tqfp16_fp16, nn_base__vector__products_tq_tqfp16_fp16, (nn__products list, unsigned int* overflowed)) \
    /* ⭐ fastGEMMint8 (NN-314): tqint8 × tqint8, an exact integer sum, then (s_b · s_a) · sum — nn's bytes (▶ kernels.cuh) */ \
    X(PKG, void, nn__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16, nn_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16, (uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16, nn_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16, (uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__expert__rows_sum_fast_int8_tq8, nn_base__expert__rows_sum_fast_int8_tq8, (float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t columns)) \
    X(PKG, void, nn__expert__rows_sum_fast_int8_tq4, nn_base__expert__rows_sum_fast_int8_tq4, (float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t columns)) \
    /* ⭐ fastGEMVint8 (NN-314): fastGEMMint8 a vector at a time — the float GEMVs' three forms (▶ kernels.cuh) */ \
    X(PKG, void, nn__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16, (uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room, const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16, (uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16, nn_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16, (uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns, unsigned int* overflowed)) \
    /* ⭐ the typed list (▶ `nn__products_table` above): the door a list's run calls — nn's own runs the two below over */ \
    /*   every entry — and nn's body over chosen entries (`chosen` their places, `count` of them; 0 for the table's first */ \
    /*   `count`), then the quantising pass for those whose out is tqint8 or tq8 */ \
    X(PKG, void, nn__vector__products, nn_base__vector__products, (nn__products_table* table, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__products_entries, nn_base__vector__products_entries, (const nn__products_entry* entries, const uint64_t* chosen, uint64_t count, const nn__products_step* steps, const nn__operand* matrices, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__products_quantise, nn_base__vector__products_quantise, (const nn__products_entry* entries, const uint64_t* chosen, uint64_t count, unsigned int* overflowed)) \
    /* ⭐ the softmax's pass (block 1): each chosen entry with a state, its rows' P, m and l from the floats its products left */ \
    X(PKG, void, nn__vector__products_softmax, nn_base__vector__products_softmax, (const nn__products_entry* entries, const uint64_t* chosen, uint64_t count, unsigned int* overflowed)) \
    X(PKG, void, nn__vector__add_float, nn_base__vector__add_float, (uint16_t* out_halves, float* out_floats, const uint16_t* first_halves, const float* first_floats, const uint16_t* second_halves, const float* second_floats, uint64_t length, unsigned int* overflowed)) \
    /* ⭐ a KV cache's position (▶ `contracts/objects/kv_cache.cuh`): its key's and value's `width` halves into their rows (none */ \
    /*   where `keys_row` is 0), and the cache's `length` stored at `length_at` (none where it is 0), in the worker's order */ \
    X(PKG, void, nn__kv_cache__write, nn_base__kv_cache__write, (uint16_t* keys_row, uint16_t* values_row, const uint16_t* key, const uint16_t* value, uint64_t width, uint64_t* length_at, uint64_t length))

/* ⛳ THE TABLE AND THE LAUNCH ARE THE HOST'S SIDE OF A FAMILY, so a family whose kernels are compiled as
 * OpenCL C does not see them there: that language has no function pointers, and `kernel` is a keyword. */
#ifndef __OPENCL_C_VERSION__
#define NN__DISPATCHER__ZZPRIVATE_FIELD(PKG, RET, NAME, FN, PARAMS)  RET (*NAME) PARAMS;
typedef struct nn__dispatcher {
    uint32_t size;                                   /* sizeof this table as the family built it */
    nn__CONTRACT__DOORS(NN__DISPATCHER__ZZPRIVATE_FIELD, nn)
} nn__dispatcher;
#undef NN__DISPATCHER__ZZPRIVATE_FIELD
#endif

/* ══ ⭐⭐ AND THE ARITHMETIC nn's KERNELS ASK FOR — nn ANSWERS EACH, A FAMILY WHERE ITS SILICON DOES IT ITS OWN WAY ═════
 *
 * ⚖ *"primitives with the package"* — the functions a compute body calls of the silicon, declared by the package whose
 * bodies call them, and the launch its doors call. Each is a door, `nn__silicon__<p>`, and the declarations below are
 * its signature as nn's own answer, `nn_base__silicon__<p>`, gives it: one lane of one block, libm's arithmetic. A family
 * whose silicon does one its own way answers it as `nn_<family>__silicon__<p>` (`silicon_families/<family>/nn.cuh`),
 * `__device__` on a card, and names it `NN__SILICON__<P>__ANSWER`; nn's base answers the rest, the host's whole set
 * among them (▶ `gpu/silicon.cuh`). ⚖ 2026-12-07 *"each door needs to be resolved from nn"*.
 *
 * ⭐⭐ THEY WERE THE TREE'S FIRST FLOATING POINT. A node is six `uint64_t` and the language computes with
 * integers; nothing in it was arithmetic. ⇒ ★ A LANGUAGE CAN BE COMPLETE AND STILL NOT BE ABLE TO ADD TWO
 * NUMBERS THE WAY A MODEL MEANS IT.
 * ⛳ ONLY WHAT DIFFERS BETWEEN SILICON, AND THE REST IS WRITTEN IN C. A clamp is two comparisons and a
 * multiply is a multiply — neither differs between families. What does is the transcendental, so that is
 * what is asked for. ⛔ ADDING MORE "FOR SYMMETRY" WOULD BE VOCABULARY EVERY FAMILY MUST KEEP IDENTICAL FOR
 * NO REASON, which is the cost the conformance rule makes visible.
 *
 *     expf    ⛔ THE PRECISE ONE BY DEFAULT, NOT `__expf`, a deliberate divergence from the old tree, whose
 *             SwiGLU called the hardware approximation. Matching it would make this engine agree with the old one
 *             and with nothing else. ⇒ ★ AN ORACLE IS ONLY WORTH RUNNING AGAINST A REFERENCE SOMEBODY ELSE
 *             COMPUTED, so the arithmetic is the one numpy and PyTorch can be asked about. The fast path is
 *             a dial, `NN__ARITHMETIC__FAST` in `contracts/defaults.cuh`, which turns `expf` and `logf` to
 *             the card's fast ones — off until the measurement it names turns it.
 *     sqrtf   for rmsnorm. ⛔ NOT `rsqrtf`, though rmsnorm wants the reciprocal — the same ruling, one
 *             function later. `1.0f / sqrtf(v)` is two operations where `rsqrtf` is one; that is a
 *             performance difference, unmeasured, so not yet a reason.
 *     logf    for softplus, which spends it as `log(1 + y)` with `y = exp(-|x|)` in `(0, 1]`. ⛳ NOT
 *             `log1pf`: the two differ only for `y` below fp32's `2^-24`, where this answers `0` — an
 *             absolute error under `6e-8` against an output stored in HALF, whose spacing near 1 is
 *             `1e-3`. ⇒ ★ A PRECISION ARGUMENT IS ONLY WORTH MAKING AGAINST THE WIDTH THE ANSWER IS
 *             STORED IN.
 *     cosf    for RoPE's angles — ⚖ *"yes add cos and sin"*. ⛔ ALWAYS THE PRECISE ONES, AND THE FAST DIAL
 *     sinf    DOES NOT REACH THEM: an angle is a position times a frequency, so at position 100,000 it is
 *             100,000 radians, and a fast sine reduces that range badly enough to be wrong in its first
 *             digit. An `expf` is fast-able because its argument is small; these two cannot promise that.
 * ⚠ A HOST AND A CARD ARE NOT BIT-IDENTICAL HERE: a card's `expf` is its own, not libm's, so an oracle
 *   comparing softmax or rmsnorm across the two needs a tolerance. */
/* ⭐ AND THE ONE CALL THAT STARTS A KERNEL — ⚖ *"the wrapper over hiplaunchkernelGGL"*. Start a kernel on
 * `blocks` blocks of `threads` threads, `args` holding a pointer to each of its `count` arguments in order
 * and `sizes` each one's width; it returns once the launch is queued. A host function, and only a card
 * family answers it: the host runs no kernel. ▶ `nn/gpu/doors.cuh`, the one place it is called.
 * ⛳ THE KERNEL IS GIVEN TWO WAYS, AND A FAMILY TAKES THE ONE ITS RUNTIME USES: `kernel`, its address, for
 *   a runtime that launches by pointer (HIP, CUDA); `name`, for one that finds kernels by name in a
 *   program it built (OpenCL) — where `kernel` is instead the door's host body (▶ below), because no kernel
 *   function was compiled. */
#ifndef __OPENCL_C_VERSION__
static inline void nn_base__silicon__launch(const void* kernel, const char* name, uint32_t blocks, uint32_t threads,
                                       void** args, const size_t* sizes, uint32_t count);
/* ⭐ A DOOR'S HOST BODY — what a family that finds its kernels by name (`SYS__SILICON_FAMILY__KERNELS_BY_NAME`, OpenCL) is
 *   handed as `kernel`: the row's body run on the host over the door's own arguments (`args`, the door's arguments as a
 *   struct), one lane of one block, which the family runs where its device's compiler did not build the row's kernel —
 *   so a door is never left unanswered (▶ `nn/gpu/doors.cuh`). */
typedef struct nn__silicon__host_body {
    void (*body)(void* args);
    void* args;
} nn__silicon__host_body;
#endif

#ifndef __OPENCL_C_VERSION__
static __device__ inline float nn_base__silicon__expf(float x);
static __device__ inline float nn_base__silicon__sqrtf(float x);
static __device__ inline float nn_base__silicon__logf(float x);
static __device__ inline float nn_base__silicon__cosf(float x);
static __device__ inline float nn_base__silicon__sinf(float x);

/* ⭐ WHICH LANE OF ITS BLOCK A BODY IS RUNNING ON, AND HOW MANY LANES THE BLOCK HAS — ⚖ *"go with
 * nn__silicon__lane and lanes"*. A body takes its share of a loop as `i = lane; i < n; i += lanes`, and it
 * asks these rather than reading `threadIdx` and `blockDim`, which are HIP's and CUDA's spelling and not
 * OpenCL's (`get_local_id`, `get_local_size`) — the same reason the evaluator asks `sys__silicon__worker_id`.
 * On the host, which compiles the same bodies as the reference a card is checked against, a body is one
 * lane of one. */
static __device__ inline uint32_t nn_base__silicon__lane(void);
static __device__ inline uint32_t nn_base__silicon__lanes(void);

/* ⭐ AND WHICH BLOCK, OF HOW MANY — ⚖ ruled. A body spread over several blocks takes its share
 * of the OUTER loop as `r = block; r < rows; r += blocks` and its share of the inner one by lane, so the
 * same body is right at any width, including the host's one lane of one block. */
static __device__ inline uint32_t nn_base__silicon__block(void);
static __device__ inline uint32_t nn_base__silicon__blocks(void);

/* ⭐⭐ THE COMBINE STEP — every lane of the block hands in its partial and every lane gets back the
 * block's sum (or largest). ⚖ ruled, and for the reason that decides the matvec: one block
 * per row, lanes along the row, so the weights are read once and in order while the activation, which
 * every block reads, stays where it is — and the row's answer is then the sum of the lanes' parts.
 * ⛔ EVERY LANE OF THE BLOCK MUST CALL IT, AND AT THE SAME POINT: it waits for all of them inside, so a
 * call under a branch some lanes skip waits forever. The wait is inside these two so that no body ever
 * writes one. ⚠ The order the parts are added in is the family's, not the loop's, so the answer can
 * differ from a serial sum in its last bits. */
static __device__ inline float nn_base__silicon__lanes_sum(float part);
static __device__ inline float nn_base__silicon__lanes_max(float part);
/* ⭐ AND SEVERAL SUMS AT ONCE: `parts[0..n)` of every lane replaced by the block's sums, each folded in the order
 * `lanes_sum` folds it, so each answer is the bits one call of it gives — for a body that ends a step with a
 * tile of sums, where a call each would wait for the block once a sum. The same rule: every lane calls it. */
static __device__ inline void nn_base__silicon__lanes_sums(float* parts, uint32_t n);
/* ⭐ nn's TREE OVER A BLOCK'S PARTIALS (NN-290): lane `p` below `NN__SILICON__TREE_PARTIALS` hands in `parts[k]`, partial `p` of
 * sum `k` (k < n); every lane gets back in `parts[k]` the fixed halving tree over sum k's partials — partial[i] + partial[i + h]
 * for every i < h, h = 32, 16, …, 1 — the same additions in the same order on every family, so the same bits. The lanes past
 * the partials hand in nothing their answer depends on. For a block of at least `NN__SILICON__TREE_PARTIALS` lanes; every lane
 * calls it, as the folds. */
#define NN__SILICON__TREE_PARTIALS 64u
static __device__ inline void nn_base__silicon__lanes_trees(float* parts, uint32_t n);

/* ⭐⭐ A HALF, AS THE FLOAT IT IS — ⚖ ruled. Every half is exactly a float, so every correct
 * conversion gives the same bits and nothing about the ANSWER differs between families; what differs is
 * the cost. (⛳ One exception, and not a value: a signalling NaN comes back QUIET from a card's instruction —
 * still a NaN. `MEASURED` over all 65,536 halves, `test/src_nn_fold_on_device.cu`.) `MEASURED` on gfx906 at the 7B's gate/up shape: the fp16 matvec ran at 188 GB/s converting in
 * software (a branch per element, and a loop for a subnormal, so the lanes of a wave diverge) and at 570
 * GB/s with the card's own instruction. ⛔ ONLY THIS DIRECTION: float -> half is one conversion per
 * output, not per weight, and it is where overflow is noticed, so it stays nn's own. */
static __device__ inline float nn_base__silicon__half_to_float(uint16_t h);

/* ⭐ TWO HALVES BY TWO HALVES, ONTO A FLOAT: `c + a.lo·b.lo + a.hi·b.hi`, each word two halves with the low one first.
 * Every product of two halves is exact in a float, so what differs between families is the order of the two additions:
 * one lane's families keep `(c + lo) + hi`, the order a sum over the columns has, and a card's instruction may not. */
static __device__ inline float nn_base__silicon__dot2(uint32_t a, uint32_t b, float c);

/* ⭐⭐ AND THE TILE IT LIKES ITS GEMM IN — the numbers above `nn__gemm_tile`, answered as constants, so a body
 * that asks is compiled with them folded in and its tile loops unrolled. Each must be at least 1 and at most
 * its `_MAX`. */
static __device__ inline nn__gemm_tile nn_base__silicon__gemm_tile(void);
#endif /* not OpenCL C: its generated prelude answers every primitive */

/* ⚖ *"cap at 256"* — the most lanes a door may start in one block. It is the narrowest family's limit:
 * `MEASURED` with `clinfo` on the MI50, OpenCL reports a largest work-group of 256 where HIP
 * allows 1,024, and a door past it would not launch there. Every door's width is checked against it when
 * the doors are compiled (`gpu/doors.cuh`). */
#define NN__SILICON__LANES_MAX  256u

#endif /* SILVANN__PACKAGES_NN_CONTRACTS_ABI_GPU_CUH */
