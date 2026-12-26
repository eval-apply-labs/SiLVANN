#ifndef SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_INT8_CUH
#define SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_INT8_CUH
/* ══ ⭐⭐ fastGEMMint8 AND fastGEMVint8 ON THE CPU (NN-314) — nn's tqint8 × tqint8 doors, nn's bytes ════════════════════════
 * nn's contract (`kernels.cuh`, ▶ src/docs/design/nn_six_products_contracts.md): `x` a vector at a time in tqint8 — its largest
 *   magnitude `m`, `s_a = m / 127`, each value rounded half away from zero by nn's own functions —, the weights the codes' int8
 *   levels from nn's one table with the row's `s_b = s_r / 127`, one exact int32 a row, then `half((s_b · s_a) · sum)` by nn's
 *   float steps. Every answer here is nn's body's bytes: the integer is exact in any order, and the float steps are nn's.
 * The levels as the arithmetic sees them:
 *   tq8  staged once as its int8 levels, a byte a code, the first time an int8 door reads the matrix, in this family's memory
 *        beside the codes (▶ primitives/sys.cuh's table: a copy is dropped when its codes are freed or written), so the GEMV's
 *        loop reads levels and decodes nothing. Past the copies' room, or where one cannot be had, a GEMM expands each chunk
 *        of rows into the thread's scratch and a GEMV is nn's body.
 *   tq4  stays four bits; a GEMM expands a chunk of rows into the thread's scratch once for all its pairs, a GEMV turns each
 *        step's codes into levels in registers — one `pshufb` against nn's 4-bit int8 table.
 * The bodies are one text (`int8_tile.cuh`) built at four vector levels, chosen once at the family's first call from what the
 *   processor has: AVX2 (`vpmaddubsw` then `vpmaddwd`, the sign of each level moved onto `x`), AVX-VNNI (`vpdpbusd` on 256
 *   bits, Alder Lake on), AVX-512 BW (the same two instructions on 512 bits) and AVX-512 VNNI. A row wider than the AVX-512
 *   bodies' 64-byte steps allow takes the 256-bit body. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../primitives/pool.cuh"   /* the threads the rows are spread over */
#include "../primitives/sys.cuh"    /* the staged levels' table */

/* ── the call ───────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* One matrix of a GEMM call: its codes (and a tq8's staged levels), its rows' scales, the pairs it meets, where its answers go —
 *   pair `j`'s answer of row `r` at `out[rows[2j + 1] · stride + r]` (halves) or onto `acc[…]` (floats, with the pair's weight). */
typedef struct x86_avx2__tqint8_matrix {
    const uint8_t* codes; const int8_t* levels; const uint8_t* luts;
    uint64_t out_rows, d;
    const uint32_t* rows; uint64_t pairs;
    uint16_t* out; float* acc; uint64_t stride;
} x86_avx2__tqint8_matrix;
typedef struct x86_avx2__tqint8_call {
    x86_avx2__tqint8_matrix m[NN__EXPERT_GROUPS__MAX]; uint64_t count, total;    /* the matrices, and all their rows */
    const uint16_t* values; const int8_t* xq; const float* sa; uint64_t x0, nx, cols;   /* x's rows x0 … x0 + nx in tqint8 */
    const uint16_t* weight; unsigned int* over;
    int finite;                                                                  /* 0 when a row of x held an infinity or a NaN */
    const uint8_t* xu; uint64_t xu_groups, xu_at[NN__EXPERT_GROUPS__MAX];        /* the pairs packed for the panel (▶ int8_panel.cuh) */
} x86_avx2__tqint8_call;
/* One matrix of a GEMV call, its answers from `out + out_at` (or, onto a residual, its weight `weight[out_at]`), and the `x` it
 *   meets in tqint8 with its `s_a`. */
typedef struct x86_avx2__tqint8_gemv_matrix {
    const uint8_t* codes; const int8_t* levels; const uint8_t* luts;
    uint64_t rows, d, out_at;
    const int8_t* xq; float sa;
    const int8_t* split;                                  /* a 4-bit matrix's `x`, split (▶ `x86_avx2__zzprivate_tqint8_split`), or none */
} x86_avx2__tqint8_gemv_matrix;
typedef struct x86_avx2__tqint8_gemv_call {
    x86_avx2__tqint8_gemv_matrix m[NN__MATRIX_GROUPS__MAX]; uint64_t count, total;
    uint64_t cols;
    uint16_t* out; const uint16_t* weight; const uint16_t* residual; unsigned int* over;
    const nn__products_entry* entry; const nn__products_step* steps;   /* a typed list's entry: each row's answer finished by its steps */
} x86_avx2__tqint8_gemv_call;

/* ── the sizes ──────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* ⛳ A CHUNK OF ROWS WHOSE LEVELS FIT A QUARTER OF THE L2, an even count, at least two; and A BLOCK OF PAIRS WHOSE INTEGERS FIT
 *   HALF OF IT, a multiple of four: the chunk's levels and the block's integers stay in the core's L2 while the tile goes
 *   through them (`REASONED` from the float GEMM's pair blocks, ▶ `x86_avx2__zzprivate_pair_block`). */
static inline uint64_t x86_avx2__zzpackage_tqint8_chunk(uint64_t columns) {
    const uint64_t fit = x86_avx2__zzpackage_l2 / 4u / columns;
    return fit < 2u ? 2u : fit - fit % 2u;
}
static inline uint64_t x86_avx2__zzpackage_tqint8_pair_block(uint64_t columns) {
    const uint64_t fit = x86_avx2__zzpackage_l2 / 2u / columns;
    return fit < 4u ? 4u : fit - fit % 4u;
}
/* ⛳ THE STAGED COPIES' ROOM: 16 GiB of int8 levels, all told. `REASONED`: a copy is as large as its codes, so a model whose
 *   tq8 matrices all go to int8 holds them twice; the 4B's are 4.2 GB, and this room keeps a 27B's from taking a machine's
 *   memory unasked. A matrix past it is read as a chunk's rows expanded (a GEMM) or by nn's body (a GEMV). */
#define X86_AVX2__ZZPRIVATE_LEVELS_ROOM (16ull << 30)

/* ── the thread's scratch: a chunk of rows' levels, grown as needed and given back when the thread ends ─────────────────── */
static __thread int8_t*  x86_avx2__zzprivate_tqint8_room = 0;
static __thread uint64_t x86_avx2__zzprivate_tqint8_room_n = 0;
static __thread uint32_t* x86_avx2__zzprivate_tqint8_inputs = 0;      /* the identity pairs (▶ below) */
static __thread uint64_t x86_avx2__zzprivate_tqint8_inputs_n = 0;
static __thread uint8_t* x86_avx2__zzpackage_panel_x = 0;             /* the pairs packed for the panel (▶ int8_panel.cuh) */
static __thread uint64_t x86_avx2__zzpackage_panel_x_n = 0;
static sys_os__key   x86_avx2__zzprivate_tqint8_key;
static sys_os__once x86_avx2__zzprivate_tqint8_once = SYS_OS__ONCE_INIT;
static void x86_avx2__zzprivate_tqint8_room_free(void* held) {
    (void)held;
    sys_os__memory__aligned_free(x86_avx2__zzprivate_tqint8_room);
    sys_os__memory__aligned_free(x86_avx2__zzprivate_tqint8_inputs);
    sys_os__memory__aligned_free(x86_avx2__zzpackage_panel_x);
    x86_avx2__zzpackage_panel_x = 0; x86_avx2__zzpackage_panel_x_n = 0;
    x86_avx2__zzprivate_tqint8_room = 0; x86_avx2__zzprivate_tqint8_room_n = 0;
    x86_avx2__zzprivate_tqint8_inputs = 0; x86_avx2__zzprivate_tqint8_inputs_n = 0;
}
static void x86_avx2__zzprivate_tqint8_key_make(void) {
    (void)sys_os__key__make(&x86_avx2__zzprivate_tqint8_key, x86_avx2__zzprivate_tqint8_room_free);
}
static inline void x86_avx2__zzpackage_tqint8_held(void) {
    sys_os__once__run(&x86_avx2__zzprivate_tqint8_once, x86_avx2__zzprivate_tqint8_key_make);
    sys_os__key__set(x86_avx2__zzprivate_tqint8_key, (void*)1);
}
static inline int8_t* x86_avx2__zzpackage_tqint8_scratch(uint64_t bytes) {
    if (bytes > x86_avx2__zzprivate_tqint8_room_n) {
        x86_avx2__zzpackage_tqint8_held();
        sys_os__memory__aligned_free(x86_avx2__zzprivate_tqint8_room);
        x86_avx2__zzprivate_tqint8_room = (int8_t*)sys_os__memory__aligned(64, ((bytes + 63u) / 64u) * 64u);
        x86_avx2__zzprivate_tqint8_room_n = x86_avx2__zzprivate_tqint8_room ? bytes : 0u;
    }
    return x86_avx2__zzprivate_tqint8_room;
}

/* The identity pairs `(k, k)` for `n` inputs (a prompt's rows as a GEMM's pairs): the calling thread's, grown as calls ask. */
static inline const uint32_t* x86_avx2__zzpackage_identity_pairs(uint64_t n) {
    if (n > 0xFFFFFFFFull) return 0;
    if (n > x86_avx2__zzprivate_tqint8_inputs_n) {
        x86_avx2__zzpackage_tqint8_held();
        sys_os__memory__aligned_free(x86_avx2__zzprivate_tqint8_inputs);
        const uint64_t want = n < 4096u ? 4096u : n;
        x86_avx2__zzprivate_tqint8_inputs = (uint32_t*)sys_os__memory__aligned(64, want * 8u);
        x86_avx2__zzprivate_tqint8_inputs_n = x86_avx2__zzprivate_tqint8_inputs ? want : 0u;
        for (uint64_t k = 0u; k < x86_avx2__zzprivate_tqint8_inputs_n; ++k)
            x86_avx2__zzprivate_tqint8_inputs[2u * k] = x86_avx2__zzprivate_tqint8_inputs[2u * k + 1u] = (uint32_t)k;
    }
    return x86_avx2__zzprivate_tqint8_inputs;
}

/* ── x in tqint8 ────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* `columns` halves (whole runs of 8) quantised by their own largest into `q`, nn's arithmetic eight at a time: the largest
 *   magnitude of the finite halves, `127 / m` by nn's function, each value's product with it plus one half truncated, its sign
 *   put back (half away from zero, as `nn_base__expert__int8_vector_quantise`). `*sa` takes `s_a = m / 127`. False where a half
 *   is an infinity or a NaN: nn's body turns those into integers C leaves undefined, so such a call is nn's body's. */
static inline bool x86_avx2__zzprivate_tqint8_quantise(const uint16_t* v, int8_t* q, uint64_t columns, float* sa) {
    const __m256i magnitude = _mm256_set1_epi32(0x7FFF), infinity = _mm256_set1_epi32(0x7C00);
    __m256i mx = _mm256_setzero_si256(), wild = _mm256_setzero_si256();
    for (uint64_t c = 0u; c < columns; c += 8u) {
        const __m256i m = _mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(v + c))), magnitude);
        const __m256i finite = _mm256_cmpgt_epi32(infinity, m);
        mx = _mm256_max_epi32(mx, _mm256_and_si256(m, finite));
        wild = _mm256_or_si256(wild, _mm256_andnot_si256(finite, _mm256_set1_epi32(-1)));
    }
    uint32_t lanes[8]; _mm256_storeu_si256((__m256i*)lanes, mx);
    uint32_t largest = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) largest = lanes[k] > largest ? lanes[k] : largest;
    *sa = nn_base__matrix__fast_int8_scale(largest);
    if (!_mm256_testz_si256(wild, wild)) return false;
    const float inverse = nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(largest));
    const __m256 inv = _mm256_set1_ps(inverse), half = _mm256_set1_ps(0.5f), sign = _mm256_set1_ps(-0.0f);
    for (uint64_t c = 0u; c < columns; c += 8u) {
        const __m256 t = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(v + c))), inv);
        const __m256i r = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_andnot_ps(sign, t), half));
        const __m256i signed_r = _mm256_sign_epi32(r, _mm256_castps_si256(_mm256_or_ps(t, _mm256_set1_ps(1.0f))));
        const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(signed_r), _mm256_extracti128_si256(signed_r, 1));
        _mm_storel_epi64((__m128i*)(q + c), _mm_packs_epi16(w, w));
    }
    return true;
}
static void x86_avx2__zzprivate_tqint8_quantise_rows(void* a) {
    x86_avx2__tqint8_call* c = (x86_avx2__tqint8_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    for (uint64_t r = c->nx * b / n; r < c->nx * (b + 1u) / n; ++r)
        if (!x86_avx2__zzprivate_tqint8_quantise(c->values + (c->x0 + r) * c->cols, (int8_t*)c->xq + r * c->cols, c->cols, (float*)c->sa + r))
            __atomic_store_n(&c->finite, 0, __ATOMIC_RELAXED);
}
/* The rows of `x` the call's pairs name — the run from the lowest to the highest — in tqint8: on the caller when they are few
 *   (▶ `X86_AVX2__ZZPRIVATE_INT8_QUANTISE_HERE`), else on the pool. False where there is no room, or a row is not finite. */
static inline bool x86_avx2__zzprivate_tqint8_quantise_pairs(x86_avx2__tqint8_call* c, const uint16_t* values) {
    uint64_t lo = ~0ull, hi = 0u;
    for (uint64_t i = 0u; i < c->count; ++i)
        for (uint64_t j = 0u; j < c->m[i].pairs; ++j) {
            const uint64_t r = c->m[i].rows[2u * j];
            if (r < lo) lo = r;
            if (r + 1u > hi) hi = r + 1u;
        }
    if (hi == 0u || !x86_avx2__zzpackage_x_room_for((hi - lo) * c->cols)) return false;
    c->values = values; c->xq = x86_avx2__zzpackage_xq; c->sa = x86_avx2__zzpackage_xs; c->x0 = lo; c->nx = hi - lo; c->finite = 1;
    if (c->nx * c->cols <= X86_AVX2__ZZPRIVATE_INT8_QUANTISE_HERE) {
        for (uint64_t r = 0u; r < c->nx; ++r)
            if (!x86_avx2__zzprivate_tqint8_quantise(values + (lo + r) * c->cols, (int8_t*)c->xq + r * c->cols, c->cols, (float*)c->sa + r)) c->finite = 0;
    } else {
        x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(c->nx), x86_avx2__zzprivate_tqint8_quantise_rows, c);
    }
    return c->finite != 0;
}

/* ── the levels ─────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* A tq8 row's codes as their int8 levels, through nn's table. */
static inline void x86_avx2__zzpackage_tqint8_expand8(const uint8_t* codes, int8_t* out, uint64_t columns) {
    const int8_t* t = nn_base__turboquant__levels_int8(8u);
    for (uint64_t k = 0u; k < columns; ++k) out[k] = t[codes[k]];
}
typedef struct x86_avx2__tqint8_stage_call { const uint8_t* codes; int8_t* levels; uint64_t rows, cols; } x86_avx2__tqint8_stage_call;
static void x86_avx2__zzprivate_tqint8_stage_rows(void* a) {
    const x86_avx2__tqint8_stage_call* c = (const x86_avx2__tqint8_stage_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    for (uint64_t r = c->rows * b / n; r < c->rows * (b + 1u) / n; ++r)
        x86_avx2__zzpackage_tqint8_expand8(c->codes + r * c->cols, c->levels + r * c->cols, c->cols);
}
/* ⭐ A tq8 MATRIX'S STAGED LEVELS: the copy holding its `rows` rows, or one staged now on the calling thread's device (its node,
 *   or the whole machine's interleave) and kept; none past the copies' room or where the memory cannot be had. */
static inline const int8_t* x86_avx2__zzprivate_tqint8_staged(const uint8_t* codes, uint64_t rows, uint64_t columns) {
    const uint64_t bytes = rows * columns;
    const int8_t* found = x86_avx2__zzpackage_levels_find((uint64_t)(uintptr_t)codes, bytes, columns);
    if (found != 0) return found;
    if (__atomic_load_n(&x86_avx2__zzpackage_levels_bytes, __ATOMIC_ACQUIRE) + bytes > X86_AVX2__ZZPRIVATE_LEVELS_ROOM) return 0;
    void* room = 0;
    if (!sys_x86_avx2__memory__allocate(&room, bytes)) return 0;
    x86_avx2__tqint8_stage_call s = { codes, (int8_t*)room, rows, columns };
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(rows), x86_avx2__zzprivate_tqint8_stage_rows, &s);
    return x86_avx2__zzpackage_levels_add((uint64_t)(uintptr_t)codes, bytes, columns, (int8_t*)room);
}
static inline uint16_t x86_avx2__zzpackage_tqint8_scale_bits(const uint8_t* luts, uint64_t r) {
    return (uint16_t)((uint32_t)luts[2u * r] | ((uint32_t)luts[2u * r + 1u] << 8));
}

/* ── a typed list's answer (`nn__vector__products`, ▶ nn's `nn_base__vector__products_entries_body`) ──────────────────────── */
/* An element's bytes in an operand of `format`, and a column's offset into a row: nn's own measure of a view. */
static inline uint64_t x86_avx2__zzpackage_products_column_bytes(uint64_t format, uint64_t column) {
    if (format == NN__DATATYPE_FP32) return 4ull * column;
    if (format == NN__DATATYPE_TQINT8) return column;
    if (format == NN__DATATYPE_TQ4) return nn__turboquant__row_bytes(4ull, column);
    if (format == NN__DATATYPE_TQ8) return nn__turboquant__row_bytes(8ull, column);
    return 2ull * column;
}
/* Row `r` of an operand's view: the address of its first column. */
static inline uint64_t x86_avx2__zzpackage_products_row(const nn__operand* o, uint64_t r) {
    return o->at + (o->row_start + r) * o->stride + x86_avx2__zzpackage_products_column_bytes(o->format, o->column_start);
}
/* ⭐ Out row `row`'s element `j` of entry `e` finished as nn's body finishes it: the entry's steps in order by nn's
 *   `nn_base__products__apply` (`old` the element's value before the store, where a step reads it), then one store by `out`'s
 *   format — floats, halves, or halves into the entry's scratch where `out` is quantised, for nn's second pass. */
static inline void x86_avx2__zzpackage_products_finish(const nn__products_entry* e, const nn__products_step* steps, uint64_t i, uint64_t row,
                                                       uint64_t j, float t, unsigned int* overflowed) {
    const uint64_t width = e->out.columns, format = e->out.format;
    const bool quantised = format == NN__DATATYPE_TQINT8 || format == NN__DATATYPE_TQ4 || format == NN__DATATYPE_TQ8;
    const uint64_t at = quantised ? e->scratch + (row * width + j) * 2ull
                                  : x86_avx2__zzpackage_products_row(&e->out, row) + x86_avx2__zzpackage_products_column_bytes(format, j);
    bool hit = false;
    for (uint64_t k = 0ull; k < e->steps; ++k) {
        const uint64_t kind = steps[e->steps_at + k].kind, parameter = steps[e->steps_at + k].parameter;
        float old = 0.0f;
        if (kind == NN__PRODUCTS__STEP_ACCUMULATE || kind == NN__PRODUCTS__STEP_DECAY)
            old = format == NN__DATATYPE_FP32 ? *(const float*)(uintptr_t)at : nn__silicon__half_to_float(*(const uint16_t*)(uintptr_t)at);
        t = nn_base__products__apply(kind, parameter, i, j, width, old, t, &hit);
    }
    if (format == NN__DATATYPE_FP32) *(float*)(uintptr_t)at = t;
    else *(uint16_t*)(uintptr_t)at = nn_base__half__from_float(t, overflowed);
    if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
}

/* ── an answer ──────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* Pair `j`'s answer of row `r` (its integer `sum`, the row's `s_b`), written as nn's body writes it: a half, or onto the
 *   running sum with the pair's weight, each step rounded. */
static inline void x86_avx2__zzpackage_tqint8_put(const x86_avx2__tqint8_call* c, const x86_avx2__tqint8_matrix* m, uint64_t j, uint64_t r,
                                                  int32_t sum, float row_scale) {
    const uint32_t x = m->rows[2u * j];
    const float answer = nn_base__matrix__fast_int8_answer(sum, row_scale, c->sa[x - c->x0]);
    const uint64_t at = (uint64_t)m->rows[2u * j + 1u] * m->stride + r;
    if (m->out != 0) m->out[at] = nn_base__half__from_float(answer, c->over);
    else m->acc[at] = nn_base__float__add(m->acc[at], nn_base__float__multiply(answer, nn__silicon__half_to_float(c->weight[x])));
}
/* Rows `r0 … r1` of a matrix one level at a time from its codes, where the thread has no scratch for a chunk. */
static inline void x86_avx2__zzpackage_tqint8_rows_generic(const x86_avx2__tqint8_call* c, const x86_avx2__tqint8_matrix* m, uint64_t r0, uint64_t r1) {
    const int8_t* table = nn_base__turboquant__levels_int8(m->d);
    const uint64_t row_bytes = c->cols * m->d / 8u;
    for (uint64_t r = r0; r < r1; ++r) {
        const float row_scale = nn_base__matrix__fast_int8_row_scale(x86_avx2__zzpackage_tqint8_scale_bits(m->luts, r));
        for (uint64_t j = 0u; j < m->pairs; ++j) {
            const int8_t* xq = c->xq + ((uint64_t)m->rows[2u * j] - c->x0) * c->cols;
            const uint8_t* code = m->codes + r * row_bytes;
            int32_t sum = 0;
            for (uint64_t k = 0u; k < c->cols; ++k)
                sum += (int32_t)xq[k] * (int32_t)table[m->d == 8u ? code[k] : (code[k / 2u] >> (4u * (k % 2u))) & 15u];
            x86_avx2__zzpackage_tqint8_put(c, m, j, r, sum, row_scale);
        }
    }
}

/* `x` in tqint8 laid for the 4-bit GEMV: each block of `2 · step` columns its even columns, then its odd. */
static inline void x86_avx2__zzprivate_tqint8_split(const int8_t* xq, int8_t* out, uint64_t columns, uint64_t step) {
    for (uint64_t b = 0u; b < columns; b += 2u * step)
        for (uint64_t k = 0u; k < step; ++k) { out[b + k] = xq[b + 2u * k]; out[b + step + k] = xq[b + 2u * k + 1u]; }
}

/* The bodies' names at each level: `int8_tile.cuh` is built under each, and the level's table names its bodies by them. */
#define X86_AVX2__ZZPRIVATE_Q_AVX2(name)       x86_avx2__zzpackage_##name##_avx2
#define X86_AVX2__ZZPRIVATE_Q_AVXVNNI(name)    x86_avx2__zzpackage_##name##_avxvnni
#define X86_AVX2__ZZPRIVATE_Q_512(name)        x86_avx2__zzpackage_##name##_512
#define X86_AVX2__ZZPRIVATE_Q_512VNNI(name)    x86_avx2__zzpackage_##name##_512vnni

/* ── the bodies, at each vector level (▶ int8_tile.cuh) ─────────────────────────────────────────────────────────────── */
static inline int32_t x86_avx2__zzprivate_tqint8_sum8(__m256i s) {
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
    return _mm_cvtsi128_si32(t);
}
static inline __m256i x86_avx2__zzprivate_tqint8_expand4_256(const uint8_t* codes, __m256i table) {
    const __m128i fifteen = _mm_set1_epi8(15);
    const __m128i v = _mm_loadu_si128((const __m128i*)codes);
    const __m128i lo = _mm_and_si128(v, fifteen), hi = _mm_and_si128(_mm_srli_epi16(v, 4), fifteen);
    return _mm256_shuffle_epi8(table, _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)));
}
#define X86_AVX2__ZZPRIVATE_Q_V                __m256i
#define X86_AVX2__ZZPRIVATE_Q_STEP             32u
#define X86_AVX2__ZZPRIVATE_Q_LOAD(p)          _mm256_loadu_si256((const __m256i*)(const void*)(p))
#define X86_AVX2__ZZPRIVATE_Q_STORE(p, v)      _mm256_storeu_si256((__m256i*)(void*)(p), (v))
#define X86_AVX2__ZZPRIVATE_Q_ABS(w)           _mm256_abs_epi8(w)
#define X86_AVX2__ZZPRIVATE_Q_SIGN(x, w)       _mm256_sign_epi8((x), (w))
#define X86_AVX2__ZZPRIVATE_Q_ZERO()           _mm256_setzero_si256()
#define X86_AVX2__ZZPRIVATE_Q_REDUCE(a)        x86_avx2__zzprivate_tqint8_sum8(a)
#define X86_AVX2__ZZPRIVATE_Q_TABLE4()         _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)nn_base__turboquant__levels_int8(4u)))
#define X86_AVX2__ZZPRIVATE_Q_EXPAND4(p, t)    x86_avx2__zzprivate_tqint8_expand4_256((p), (t))
#define X86_AVX2__ZZPRIVATE_Q_SHUFFLE(t, i)    _mm256_shuffle_epi8((t), (i))
#define X86_AVX2__ZZPRIVATE_Q_LOW(c)           _mm256_and_si256((c), _mm256_set1_epi8(15))
#define X86_AVX2__ZZPRIVATE_Q_HIGH(c)          _mm256_and_si256(_mm256_srli_epi16((c), 4), _mm256_set1_epi8(15))
/* AVX2 */
#define X86_AVX2__ZZPRIVATE_Q(name)            X86_AVX2__ZZPRIVATE_Q_AVX2(name)
#define X86_AVX2__ZZPRIVATE_Q_TARGET
#define X86_AVX2__ZZPRIVATE_Q_SUM(a, u, s)     _mm256_add_epi32((a), _mm256_madd_epi16(_mm256_maddubs_epi16((u), (s)), _mm256_set1_epi16(1)))
#include "int8_tile.cuh"
#undef X86_AVX2__ZZPRIVATE_Q
#undef X86_AVX2__ZZPRIVATE_Q_TARGET
#undef X86_AVX2__ZZPRIVATE_Q_SUM
/* AVX-VNNI: the same on 256 bits, the products added by `vpdpbusd` */
#define X86_AVX2__ZZPRIVATE_Q(name)            X86_AVX2__ZZPRIVATE_Q_AVXVNNI(name)
#define X86_AVX2__ZZPRIVATE_Q_TARGET           __attribute__((target("avx2,fma,f16c,avxvnni")))
#define X86_AVX2__ZZPRIVATE_Q_SUM(a, u, s)     _mm256_dpbusd_avx_epi32((a), (u), (s))
#include "int8_tile.cuh"
#undef X86_AVX2__ZZPRIVATE_Q
#undef X86_AVX2__ZZPRIVATE_Q_TARGET
#undef X86_AVX2__ZZPRIVATE_Q_SUM
#undef X86_AVX2__ZZPRIVATE_Q_V
#undef X86_AVX2__ZZPRIVATE_Q_STEP
#undef X86_AVX2__ZZPRIVATE_Q_LOAD
#undef X86_AVX2__ZZPRIVATE_Q_STORE
#undef X86_AVX2__ZZPRIVATE_Q_ABS
#undef X86_AVX2__ZZPRIVATE_Q_SIGN
#undef X86_AVX2__ZZPRIVATE_Q_ZERO
#undef X86_AVX2__ZZPRIVATE_Q_REDUCE
#undef X86_AVX2__ZZPRIVATE_Q_TABLE4
#undef X86_AVX2__ZZPRIVATE_Q_EXPAND4
#undef X86_AVX2__ZZPRIVATE_Q_SHUFFLE
#undef X86_AVX2__ZZPRIVATE_Q_LOW
#undef X86_AVX2__ZZPRIVATE_Q_HIGH
/* AVX-512: 64 bytes a step; AVX-512 has no byte sign, so a negative level's `x` is negated under its mask (a zero level's
 *   magnitude is zero, whatever `x` becomes) */
static X86_AVX2__ZZPRIVATE_AVX512 inline __m512i x86_avx2__zzprivate_tqint8_expand4_512(const uint8_t* codes, __m512i table) {
    const __m512i u = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)codes));
    /* (u | u << 4) & 0x0F0F: the low nibble in the word's first byte, the high one in its second — the columns' order */
    return _mm512_shuffle_epi8(table, _mm512_ternarylogic_epi32(u, _mm512_slli_epi16(u, 4), _mm512_set1_epi16(0x0F0F), 0xA8));
}
#define X86_AVX2__ZZPRIVATE_Q_V                __m512i
#define X86_AVX2__ZZPRIVATE_Q_STEP             64u
#define X86_AVX2__ZZPRIVATE_Q_LOAD(p)          _mm512_loadu_si512((const void*)(p))
#define X86_AVX2__ZZPRIVATE_Q_STORE(p, v)      _mm512_storeu_si512((void*)(p), (v))
#define X86_AVX2__ZZPRIVATE_Q_ABS(w)           _mm512_abs_epi8(w)
#define X86_AVX2__ZZPRIVATE_Q_SIGN(x, w)       _mm512_mask_sub_epi8((x), _mm512_movepi8_mask(w), _mm512_setzero_si512(), (x))
#define X86_AVX2__ZZPRIVATE_Q_ZERO()           _mm512_setzero_si512()
#define X86_AVX2__ZZPRIVATE_Q_REDUCE(a)        _mm512_reduce_add_epi32(a)
#define X86_AVX2__ZZPRIVATE_Q_TABLE4()         _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)nn_base__turboquant__levels_int8(4u)))
#define X86_AVX2__ZZPRIVATE_Q_EXPAND4(p, t)    x86_avx2__zzprivate_tqint8_expand4_512((p), (t))
#define X86_AVX2__ZZPRIVATE_Q_SHUFFLE(t, i)    _mm512_shuffle_epi8((t), (i))
#define X86_AVX2__ZZPRIVATE_Q_LOW(c)           _mm512_and_si512((c), _mm512_set1_epi8(15))
#define X86_AVX2__ZZPRIVATE_Q_HIGH(c)          _mm512_and_si512(_mm512_srli_epi16((c), 4), _mm512_set1_epi8(15))
/* AVX-512 BW */
#define X86_AVX2__ZZPRIVATE_Q(name)            X86_AVX2__ZZPRIVATE_Q_512(name)
#define X86_AVX2__ZZPRIVATE_Q_TARGET           X86_AVX2__ZZPRIVATE_AVX512
#define X86_AVX2__ZZPRIVATE_Q_SUM(a, u, s)     _mm512_add_epi32((a), _mm512_madd_epi16(_mm512_maddubs_epi16((u), (s)), _mm512_set1_epi16(1)))
#include "int8_tile.cuh"
#undef X86_AVX2__ZZPRIVATE_Q
#undef X86_AVX2__ZZPRIVATE_Q_TARGET
#undef X86_AVX2__ZZPRIVATE_Q_SUM
/* AVX-512 VNNI */
#define X86_AVX2__ZZPRIVATE_Q(name)            X86_AVX2__ZZPRIVATE_Q_512VNNI(name)
#define X86_AVX2__ZZPRIVATE_Q_TARGET           X86_AVX2__ZZPRIVATE_VNNI
#define X86_AVX2__ZZPRIVATE_Q_SUM(a, u, s)     _mm512_dpbusd_epi32((a), (u), (s))
#include "int8_tile.cuh"
#undef X86_AVX2__ZZPRIVATE_Q
#undef X86_AVX2__ZZPRIVATE_Q_TARGET
#undef X86_AVX2__ZZPRIVATE_Q_SUM
#undef X86_AVX2__ZZPRIVATE_Q_V
#undef X86_AVX2__ZZPRIVATE_Q_STEP
#undef X86_AVX2__ZZPRIVATE_Q_LOAD
#undef X86_AVX2__ZZPRIVATE_Q_STORE
#undef X86_AVX2__ZZPRIVATE_Q_ABS
#undef X86_AVX2__ZZPRIVATE_Q_SIGN
#undef X86_AVX2__ZZPRIVATE_Q_ZERO
#undef X86_AVX2__ZZPRIVATE_Q_REDUCE
#undef X86_AVX2__ZZPRIVATE_Q_TABLE4
#undef X86_AVX2__ZZPRIVATE_Q_EXPAND4
#undef X86_AVX2__ZZPRIVATE_Q_SHUFFLE
#undef X86_AVX2__ZZPRIVATE_Q_LOW
#undef X86_AVX2__ZZPRIVATE_Q_HIGH

#include "int8_panel.cuh"   /* the AVX-512 VNNI GEMM's panel */

/* ── the level a call runs at ───────────────────────────────────────────────────────────────────────────────────────── */
/* 0 AVX2, 1 AVX-VNNI, 2 AVX-512 BW, 3 AVX-512 VNNI: the AVX-512 levels where the AVX-512 bodies went in (▶
 *   `x86_avx2__zzprivate_install_wide`, refused by `SILVANN_CPU_AVX512=0`, its VNNI by `SILVANN_CPU_VNNI=0`), else AVX-VNNI
 *   where the processor has it. */
static int x86_avx2__zzprivate_tqint8_level = 0;
static const char* const x86_avx2__zzprivate_tqint8_level_name[4] = {
    "AVX2 (vpmaddubsw, vpmaddwd)", "AVX-VNNI (vpdpbusd, 256 bits)", "AVX-512 BW (vpmaddubsw, vpmaddwd, 512 bits)", "AVX-512 VNNI (vpdpbusd, 512 bits)" };
typedef void (*x86_avx2__tqint8_body)(void*);
static x86_avx2__tqint8_body const x86_avx2__zzprivate_tqint8_gemm_at[4] = {
    X86_AVX2__ZZPRIVATE_Q_AVX2(gemm), X86_AVX2__ZZPRIVATE_Q_AVXVNNI(gemm), X86_AVX2__ZZPRIVATE_Q_512(gemm), X86_AVX2__ZZPRIVATE_Q_512VNNI(gemm) };
static x86_avx2__tqint8_body const x86_avx2__zzprivate_tqint8_gemv_at[4] = {
    X86_AVX2__ZZPRIVATE_Q_AVX2(gemv), X86_AVX2__ZZPRIVATE_Q_AVXVNNI(gemv), X86_AVX2__ZZPRIVATE_Q_512(gemv), X86_AVX2__ZZPRIVATE_Q_512VNNI(gemv) };
static x86_avx2__tqint8_body const x86_avx2__zzprivate_tqint8_gemv_sum_at[4] = {
    X86_AVX2__ZZPRIVATE_Q_AVX2(gemv_sum), X86_AVX2__ZZPRIVATE_Q_AVXVNNI(gemv_sum), X86_AVX2__ZZPRIVATE_Q_512(gemv_sum), X86_AVX2__ZZPRIVATE_Q_512VNNI(gemv_sum) };
static inline void x86_avx2__zzpackage_install_tqint8(void) {
    int level = x86_avx2__zzpackage_vnni ? 3 : x86_avx2__zzpackage_wide ? 2 : 0;
    if (level == 0 && __builtin_cpu_supports("avxvnni")) {
        level = 1;
    }
    x86_avx2__zzprivate_tqint8_level = level;
}
/* The level for rows of `columns`: the AVX-512 bodies step 64 bytes, so a row they do not divide takes a 256-bit one. */
static inline int x86_avx2__zzprivate_tqint8_level_for(uint64_t columns) {
    const int level = x86_avx2__zzprivate_tqint8_level;
    return level >= 2 && columns % 64u != 0u ? (__builtin_cpu_supports("avxvnni") ? 1 : 0) : level;
}

/* ── saying what was not taken ──────────────────────────────────────────────────────────────────────────────────────── */
static inline void x86_avx2__zzpackage_arm_say(const char* door, const char* why, uint64_t d, uint64_t rows, uint64_t columns) {
    (void)door; (void)why; (void)d; (void)rows; (void)columns;
}

/* ── the GEMM ───────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* Whether a matrix's rows fit the bodies: 4 or 8 bits, whole steps of 32 columns, the rows its codes and its scales hold. */
static inline bool x86_avx2__zzpackage_tqint8_fit(uint64_t d, uint64_t columns, uint64_t rows, uint64_t weights_room, uint64_t scales_room) {
    return (d == 4u || d == 8u) && columns != 0u && columns % 32u == 0u && columns <= X86_AVX2__ZZPRIVATE_GEMM_COLS
        && rows <= weights_room / (columns * d / 8u) && rows <= scales_room / 2u;
}
/* ⭐ A CALL OF ONE OR MORE MATRICES, `c`'s matrices and weight filled: each tq8 matrix's staged levels found or staged, the
 *   pairs' rows of `x` in tqint8, then the call's rows on the pool. False where it cannot be run here, nothing written. */
static inline bool x86_avx2__zzpackage_tqint8_gemm(x86_avx2__tqint8_call* c, const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    c->cols = columns; c->over = overflowed; c->total = 0u;
    uint64_t products = 0u;
    for (uint64_t i = 0u; i < c->count; ++i) {
        c->m[i].levels = c->m[i].d == 8u ? x86_avx2__zzprivate_tqint8_staged(c->m[i].codes, c->m[i].out_rows, columns) : 0;
        c->total += c->m[i].out_rows; products += c->m[i].out_rows * c->m[i].pairs * columns;
    }
    if (c->total == 0u || products == 0u) return c->total == 0u || products == 0u;
    x86_avx2__zzpackage_start();
    if (!x86_avx2__zzprivate_tqint8_quantise_pairs(c, values)) return false;
    const int level = x86_avx2__zzprivate_tqint8_level_for(columns);
    const bool panel = level == 3 && x86_avx2__zzpackage_panel_ready(c, products);
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_int8_blocks(c->total, products),
                            panel ? x86_avx2__zzpackage_panel_gemm : x86_avx2__zzprivate_tqint8_gemm_at[level], c);
    return true;
}
static inline void x86_avx2__zzprivate_tqint8_one(x86_avx2__tqint8_call* c, uint32_t D, const uint8_t* weights, const uint8_t* scales,
                                                  const uint32_t* rows, uint64_t count, uint64_t out_rows, uint16_t* out, float* acc) {
    x86_avx2__tqint8_matrix* m = &c->m[0];
    m->codes = weights; m->luts = scales; m->out_rows = out_rows; m->d = D; m->rows = rows; m->pairs = count;
    m->out = out; m->acc = acc; m->stride = out_rows;
    c->count = 1u;
}
static void nn_x86_avx2__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                          const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                          const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns,
                                                                          unsigned int* overflowed) {
    x86_avx2__tqint8_call c = {};
    x86_avx2__zzpackage_arm_say(0, 0, 0, 0, 0);
    if (x86_avx2__zzpackage_tqint8_fit(8u, columns, out_rows, weights_room, scales_room)) {
        x86_avx2__zzprivate_tqint8_one(&c, 8u, weights, scales, rows, count, out_rows, out, 0);
        if (x86_avx2__zzpackage_tqint8_gemm(&c, values, columns, overflowed)) return;
    }
    x86_avx2__zzpackage_arm_say("fastGEMMint8 tq8", "the fit, or x not finite", 8u, out_rows, columns);
    nn_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
}
static void nn_x86_avx2__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                          const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                          const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns,
                                                                          unsigned int* overflowed) {
    x86_avx2__tqint8_call c = {};
    x86_avx2__zzpackage_arm_say(0, 0, 0, 0, 0);
    if (x86_avx2__zzpackage_tqint8_fit(4u, columns, out_rows, weights_room, scales_room)) {
        x86_avx2__zzprivate_tqint8_one(&c, 4u, weights, scales, rows, count, out_rows, out, 0);
        if (x86_avx2__zzpackage_tqint8_gemm(&c, values, columns, overflowed)) return;
    }
    x86_avx2__zzpackage_arm_say("fastGEMMint8 tq4", "the fit, or x not finite", 4u, out_rows, columns);
    nn_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
}
static void nn_x86_avx2__expert__rows_sum_fast_int8_tq8(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                       uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                       uint64_t count, uint64_t out_rows, uint64_t columns) {
    x86_avx2__tqint8_call c = {};
    unsigned int unreported = 0u;                                       /* a sum onto floats raises no overflow */
    if (x86_avx2__zzpackage_tqint8_fit(8u, columns, out_rows, weights_room, scales_room)) {
        x86_avx2__zzprivate_tqint8_one(&c, 8u, weights, scales, rows, count, out_rows, 0, acc);
        c.weight = weight;
        if (x86_avx2__zzpackage_tqint8_gemm(&c, values, columns, &unreported)) return;
    }
    x86_avx2__zzpackage_arm_say("fastGEMMint8 tq8 onto a sum", "the fit, or x not finite", 8u, out_rows, columns);
    nn_base__expert__rows_sum_fast_int8_tq8(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}
static void nn_x86_avx2__expert__rows_sum_fast_int8_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                       uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                       uint64_t count, uint64_t out_rows, uint64_t columns) {
    x86_avx2__tqint8_call c = {};
    unsigned int unreported = 0u;
    if (x86_avx2__zzpackage_tqint8_fit(4u, columns, out_rows, weights_room, scales_room)) {
        x86_avx2__zzprivate_tqint8_one(&c, 4u, weights, scales, rows, count, out_rows, 0, acc);
        c.weight = weight;
        if (x86_avx2__zzpackage_tqint8_gemm(&c, values, columns, &unreported)) return;
    }
    x86_avx2__zzpackage_arm_say("fastGEMMint8 tq4 onto a sum", "the fit, or x not finite", 4u, out_rows, columns);
    nn_base__expert__rows_sum_fast_int8_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}

/* ── the GEMV ───────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* ⭐ A GEMV CALL, `c`'s matrices filled: `x` in tqint8 on the caller — one vector for every matrix, or (`apart`) matrix `i`'s
 *   own at `values + i · columns`, each by its own largest —, each tq8 matrix's staged levels, then the rows on the pool: each
 *   into its place, or (`sum`) every matrix's row onto the residual. False where it cannot be run here. */
static inline bool x86_avx2__zzpackage_tqint8_gemv(x86_avx2__tqint8_gemv_call* c, const uint16_t* values, uint64_t columns, bool sum, bool apart) {
    c->cols = columns; c->total = 0u;
    if (columns == 0u || columns % 32u != 0u || columns > X86_AVX2__ZZPRIVATE_GEMM_COLS || c->count == 0u || c->count > NN__MATRIX_GROUPS__MAX
     || !x86_avx2__zzpackage_x_room_for((apart ? c->count : 1u) * columns)) return false;
    for (uint64_t i = 0u; i < c->count; ++i) {
        if (c->m[i].d != 4u && c->m[i].d != 8u) return false;
        c->total += c->m[i].rows;
    }
    x86_avx2__zzpackage_start();
    for (uint64_t i = 0u; i < c->count; ++i)
        if (c->m[i].d == 8u && (c->m[i].levels = x86_avx2__zzprivate_tqint8_staged(c->m[i].codes, c->m[i].rows, columns)) == 0) return false;
    for (uint64_t i = 0u; i < (apart ? c->count : 1u); ++i)
        if (!x86_avx2__zzprivate_tqint8_quantise(values + i * columns, x86_avx2__zzpackage_xq + i * columns, columns, &c->m[i].sa)) return false;
    const int level = x86_avx2__zzprivate_tqint8_level_for(columns);
    const uint64_t step = level >= 2 ? 64u : 32u;
    int8_t* split = (int8_t*)(void*)x86_avx2__zzpackage_xf;          /* the call's floats' room, as bytes: as large as `xq`'s four times over */
    for (uint64_t i = 0u; i < c->count; ++i) {
        c->m[i].xq = x86_avx2__zzpackage_xq + (apart ? i * columns : 0u);
        if (!apart) c->m[i].sa = c->m[0].sa;
        c->m[i].split = 0;
        if (c->m[i].d == 4u && columns % (2u * step) == 0u) {
            const uint64_t v = apart ? i : 0u;
            c->m[i].split = split + v * columns;
            if (apart || i == 0u || c->m[0].d != 4u || c->m[0].split == 0)
                x86_avx2__zzprivate_tqint8_split(c->m[i].xq, split + v * columns, columns, step);
        }
    }
    if (sum) c->total = c->m[0].rows;
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for((c->total + 15u) / 16u),
                            sum ? x86_avx2__zzprivate_tqint8_gemv_sum_at[level] : x86_avx2__zzprivate_tqint8_gemv_at[level], c);
    return true;
}
static void nn_x86_avx2__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                                uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    x86_avx2__tqint8_gemv_call c = {};
    x86_avx2__zzpackage_arm_say(0, 0, 0, 0, 0);
    if ((bits == 4u || bits == 8u) && x86_avx2__zzpackage_tqint8_fit(bits, columns, rows, weights_room, scales_room)) {
        c.m[0].codes = weights; c.m[0].luts = scales; c.m[0].rows = rows; c.m[0].d = bits; c.m[0].out_at = 0u; c.count = 1u;
        c.out = out; c.over = overflowed;
        if (x86_avx2__zzpackage_tqint8_gemv(&c, values, columns, false, false)) return;
    }
    x86_avx2__zzpackage_arm_say("fastGEMVint8", "the fit, no staged levels, or x not finite", bits, rows, columns);
    nn_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed);
}
static inline void x86_avx2__zzprivate_tqint8_groups(x86_avx2__tqint8_gemv_call* c, const nn__matrix_groups* gate) {
    c->count = gate->count;
    for (uint64_t i = 0u; i < gate->count && i < NN__MATRIX_GROUPS__MAX; ++i) {
        c->m[i].codes = (const uint8_t*)(uintptr_t)gate->codes[i]; c->m[i].luts = (const uint8_t*)(uintptr_t)gate->luts[i];
        c->m[i].rows = gate->rows[i]; c->m[i].d = gate->d[i]; c->m[i].out_at = gate->out_at[i];
    }
}
static void nn_x86_avx2__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                        uint64_t columns, unsigned int* overflowed) {
    x86_avx2__tqint8_gemv_call c = {};
    x86_avx2__zzpackage_arm_say(0, 0, 0, 0, 0);
    x86_avx2__zzprivate_tqint8_groups(&c, &gate);
    c.out = out; c.over = overflowed;
    for (uint64_t i = 0u; i < c.count && i < NN__MATRIX_GROUPS__MAX; ++i) if (c.m[i].rows == 0u) c.count = 0u;
    if (x86_avx2__zzpackage_tqint8_gemv(&c, values, columns, false, false)) return;
    x86_avx2__zzpackage_arm_say("fastGEMVint8 grouped", "the fit, no staged levels, or x not finite", gate.count ? gate.d[0] : 0u, gate.count ? gate.rows[0] : 0u, columns);
    nn_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
}
/* ⭐ ONTO A RESIDUAL: matrix `i` meets its own `x` at `values + i · columns`, as the exact door's operands are (a routed layer's downs,
 *   each expert's activation), each in tqint8 by its own largest; `(s_b · s_a) · sum` a matrix, one fused multiply-add a matrix
 *   with its weight in the matrices' order from +0, then `half(residual + sum)` (⚖ 2026-12-21, the architect: nn's int8 grouped
 *   sum takes the exact door's operands, `x` a group). */
static void nn_x86_avx2__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                            const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                                            uint64_t columns, unsigned int* overflowed) {
    x86_avx2__tqint8_gemv_call c = {};
    x86_avx2__zzpackage_arm_say(0, 0, 0, 0, 0);
    x86_avx2__zzprivate_tqint8_groups(&c, &gate);
    for (uint64_t i = 0u; i < c.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
        if (c.m[i].rows < rows) c.count = 0u;
        c.m[i].rows = rows;
    }
    c.out = out; c.weight = weight; c.residual = residual; c.over = overflowed;
    if (rows != 0u && x86_avx2__zzpackage_tqint8_gemv(&c, values, columns, true, true)) return;
    x86_avx2__zzpackage_arm_say("fastGEMVint8 onto a residual", "the fit, no staged levels, or x not finite", gate.count ? gate.d[0] : 0u, rows, columns);
    nn_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
}

#endif /* SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_INT8_CUH */
