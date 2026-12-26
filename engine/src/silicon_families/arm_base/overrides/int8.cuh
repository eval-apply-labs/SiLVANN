#ifndef SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_INT8_CUH
#define SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_INT8_CUH
/* ══ ⭐⭐ fastGEMMint8 AND fastGEMVint8 ON THE ARM PROCESSORS (NN-314) — nn's tqint8 × tqint8 doors, nn's bytes ═══════════════
 * nn's contract (`kernels.cuh`, ▶ src/docs/design/nn_six_products_contracts.md): `x` a vector at a time in tqint8 — its largest
 *   magnitude `m`, `s_a = m / 127`, each value rounded half away from zero by nn's own steps —, the weights the codes' int8
 *   levels from nn's one table with the row's `s_b = s_r / 127`, one exact int32 a row, then `half((s_b · s_a) · sum)` by nn's
 *   float steps. Every answer here is nn's body's bytes: the integer is exact in any order, and the float steps are nn's.
 * The levels as the arithmetic sees them: neither width is staged. A GEMM turns a chunk of rows into their int8 levels in the
 *   thread's scratch once for all its pairs; a GEMV turns each step's codes into levels in registers. 4 bits: one `tbl` against
 *   nn's 4-bit int8 table. 8 bits: `tbl` and `tbx` over the 256 levels, two lookups where the table is its own mirror
 *   (▶ `arm_base__int8_levels16_8m`). `REASONED`: the lookups are a few instructions a sixteen codes beside the `sdot`s they
 *   feed, and a tq8 matrix then takes its codes' memory alone, where a staged copy would double it on a machine whose
 *   memory is the model's.
 * The products: `sdot` (Armv8.2's dot product, four bytes into a lane) in every Arm family. A family may put in its own GEMM
 *   body over this one's (`arm_base__tqint8_gemm_body`): the GB10's multiplies tiles of the matrix by `smmla`
 *   (▶ arm_gb10/overrides/int8_mmla.cuh). */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../primitives/pool.cuh"   /* the threads the rows are spread over */

/* ── the call ───────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* One matrix of a GEMM call: its codes, its rows' scales, the pairs it meets, where its answers go — pair `j`'s answer of row
 *   `r` at `out[rows[2j + 1] · stride + r]` (halves) or onto `acc[…]` (floats, with the pair's weight). */
typedef struct arm_base__tqint8_matrix {
    const uint8_t* codes; const uint8_t* luts;
    uint64_t out_rows, d;
    const uint32_t* rows; uint64_t pairs;
    uint16_t* out; float* acc; uint64_t stride;
} arm_base__tqint8_matrix;
typedef struct arm_base__tqint8_call {
    arm_base__tqint8_matrix m[NN__EXPERT_GROUPS__MAX]; uint64_t count, total;    /* the matrices, and all their rows */
    const uint16_t* values; const int8_t* xq; const float* sa; uint64_t x0, nx, cols;   /* x's rows x0 … x0 + nx in tqint8 */
    const uint16_t* weight; unsigned int* over;
    int finite;                                                                  /* 0 when a row of x held an infinity or a NaN */
} arm_base__tqint8_call;
/* One matrix of a GEMV call, its answers from `out + out_at` (or, onto a residual, its weight `weight[out_at]`), and the `x` it
 *   meets in tqint8 with its `s_a`. */
typedef struct arm_base__tqint8_gemv_matrix {
    const uint8_t* codes; const uint8_t* luts;
    uint64_t rows, d, out_at;
    const int8_t* xq; float sa;
} arm_base__tqint8_gemv_matrix;
typedef struct arm_base__tqint8_gemv_call {
    arm_base__tqint8_gemv_matrix m[NN__MATRIX_GROUPS__MAX]; uint64_t count, total;
    uint64_t cols;
    uint16_t* out; const uint16_t* weight; const uint16_t* residual; unsigned int* over;
    const nn__products_entry* entry; const nn__products_step* steps;   /* a typed list's entry: each row's answer finished by its steps */
} arm_base__tqint8_gemv_call;

/* ── the sizes ──────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* ⛳ A CHUNK OF ROWS WHOSE LEVELS FIT A QUARTER OF THE L2, a multiple of four, at least four; and A BLOCK OF PAIRS WHOSE INTEGERS
 *   FIT HALF OF IT, a multiple of four: the chunk's levels and the block's integers stay in the core's L2 while the tile goes
 *   through them (`REASONED`, as x86_avx2's int8 GEMM sizes them). */
static inline uint64_t arm_base__tqint8_chunk(uint64_t columns) {
    const uint64_t fit = arm_base__zzpackage_l2 / 4u / columns;
    return fit < 4u ? 4u : fit - fit % 4u;
}
static inline uint64_t arm_base__tqint8_pair_block(uint64_t columns) {
    const uint64_t fit = arm_base__zzpackage_l2 / 2u / columns;
    return fit < 4u ? 4u : fit - fit % 4u;
}
/* ⛳ `x`'s rows quantised on the caller up to this many values, past it on the pool. */
#define ARM_BASE__ZZPRIVATE_INT8_QUANTISE_HERE 65536u

/* ── the thread's scratch: a chunk of rows' levels, grown as needed and given back when the thread ends ─────────────────── */
static __thread int8_t*   arm_base__zzprivate_tqint8_room = 0;
static __thread uint64_t  arm_base__zzprivate_tqint8_room_n = 0;
static __thread uint32_t* arm_base__zzprivate_tqint8_inputs = 0;      /* the identity pairs (▶ below) */
static __thread uint64_t  arm_base__zzprivate_tqint8_inputs_n = 0;
static sys_os__key   arm_base__zzprivate_tqint8_key;
static sys_os__once arm_base__zzprivate_tqint8_once = SYS_OS__ONCE_INIT;
static void arm_base__zzprivate_tqint8_room_free(void* held) {
    (void)held;
    sys_os__memory__aligned_free(arm_base__zzprivate_tqint8_room);
    sys_os__memory__aligned_free(arm_base__zzprivate_tqint8_inputs);
    arm_base__zzprivate_tqint8_room = 0; arm_base__zzprivate_tqint8_room_n = 0;
    arm_base__zzprivate_tqint8_inputs = 0; arm_base__zzprivate_tqint8_inputs_n = 0;
}
static void arm_base__zzprivate_tqint8_key_make(void) {
    (void)sys_os__key__make(&arm_base__zzprivate_tqint8_key, arm_base__zzprivate_tqint8_room_free);
}
static inline void arm_base__zzprivate_tqint8_held(void) {
    sys_os__once__run(&arm_base__zzprivate_tqint8_once, arm_base__zzprivate_tqint8_key_make);
    sys_os__key__set(arm_base__zzprivate_tqint8_key, (void*)1);
}
static inline int8_t* arm_base__tqint8_scratch(uint64_t bytes) {
    if (bytes > arm_base__zzprivate_tqint8_room_n) {
        arm_base__zzprivate_tqint8_held();
        sys_os__memory__aligned_free(arm_base__zzprivate_tqint8_room);
        arm_base__zzprivate_tqint8_room = (int8_t*)sys_os__memory__aligned(64, ((bytes + 63u) / 64u) * 64u);
        arm_base__zzprivate_tqint8_room_n = arm_base__zzprivate_tqint8_room ? bytes : 0u;
    }
    return arm_base__zzprivate_tqint8_room;
}
/* The identity pairs `(k, k)` for `n` inputs (a prompt's rows as a GEMM's pairs): the calling thread's, grown as calls ask. */
static inline const uint32_t* arm_base__zzpackage_identity_pairs(uint64_t n) {
    if (n > 0xFFFFFFFFull) return 0;
    if (n > arm_base__zzprivate_tqint8_inputs_n) {
        arm_base__zzprivate_tqint8_held();
        sys_os__memory__aligned_free(arm_base__zzprivate_tqint8_inputs);
        const uint64_t want = n < 4096u ? 4096u : n;
        arm_base__zzprivate_tqint8_inputs = (uint32_t*)sys_os__memory__aligned(64, want * 8u);
        arm_base__zzprivate_tqint8_inputs_n = arm_base__zzprivate_tqint8_inputs ? want : 0u;
        for (uint64_t k = 0u; k < arm_base__zzprivate_tqint8_inputs_n; ++k)
            arm_base__zzprivate_tqint8_inputs[2u * k] = arm_base__zzprivate_tqint8_inputs[2u * k + 1u] = (uint32_t)k;
    }
    return arm_base__zzprivate_tqint8_inputs;
}

/* ── x in tqint8 ────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* `columns` halves (whole runs of 8) quantised by their own largest into `q`, nn's arithmetic eight at a time: the largest
 *   magnitude of the finite halves, `127 / m` by nn's function, each value's product with it rounded by itself, then its
 *   magnitude plus one half truncated and its sign put back (half away from zero, as `nn_base__expert__int8_vector_quantise`).
 *   `*sa` takes `s_a = m / 127`. False where a half is an infinity or a NaN: nn's body turns those into integers C leaves
 *   undefined, so such a call is nn's body's. */
static inline bool arm_base__zzpackage_tqint8_quantise(const uint16_t* v, int8_t* q, uint64_t columns, float* sa) {
    const uint16x8_t magnitude = vdupq_n_u16(0x7FFFu), infinity = vdupq_n_u16(0x7C00u);
    uint16x8_t most = vdupq_n_u16(0u), wild = vdupq_n_u16(0u);
    for (uint64_t c = 0u; c < columns; c += 8u) {
        const uint16x8_t m = vandq_u16(vld1q_u16(v + c), magnitude);
        const uint16x8_t finite = vcltq_u16(m, infinity);
        most = vmaxq_u16(most, vandq_u16(m, finite));
        wild = vorrq_u16(wild, vmvnq_u16(finite));
    }
    const uint32_t largest = vmaxvq_u16(most);
    *sa = nn_base__matrix__fast_int8_scale(largest);
    if (vmaxvq_u16(wild) != 0u) return false;
    const float inverse = nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(largest));
    const float32x4_t inv = vdupq_n_f32(inverse), half = vdupq_n_f32(0.5f), zero = vdupq_n_f32(0.0f);
    for (uint64_t c = 0u; c < columns; c += 8u) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(v + c));
        float32x4_t t0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), inv), t1 = vmulq_f32(vcvt_high_f32_f16(h), inv);
        __asm__("" : "+w"(t0), "+w"(t1));        /* each product rounded by itself, never fused into the sum after it */
        int32x4_t r0 = vcvtq_s32_f32(vaddq_f32(vabsq_f32(t0), half)), r1 = vcvtq_s32_f32(vaddq_f32(vabsq_f32(t1), half));
        r0 = vbslq_s32(vcltq_f32(t0, zero), vnegq_s32(r0), r0);
        r1 = vbslq_s32(vcltq_f32(t1, zero), vnegq_s32(r1), r1);
        vst1_s8(q + c, vqmovn_s16(vcombine_s16(vqmovn_s32(r0), vqmovn_s32(r1))));
    }
    return true;
}
static void arm_base__zzprivate_tqint8_quantise_rows(void* a) {
    arm_base__tqint8_call* c = (arm_base__tqint8_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    for (uint64_t r = c->nx * b / n; r < c->nx * (b + 1u) / n; ++r)
        if (!arm_base__zzpackage_tqint8_quantise(c->values + (c->x0 + r) * c->cols, (int8_t*)c->xq + r * c->cols, c->cols, (float*)c->sa + r))
            __atomic_store_n(&c->finite, 0, __ATOMIC_RELAXED);
}
/* The rows of `x` the call's pairs name — the run from the lowest to the highest — in tqint8 into the call's scratch: on the
 *   caller when they are few, else on the pool. False where there is no room, or a row is not finite. */
static inline bool arm_base__zzprivate_tqint8_quantise_pairs(arm_base__tqint8_call* c, const uint16_t* values) {
    uint64_t lo = ~0ull, hi = 0u;
    for (uint64_t i = 0u; i < c->count; ++i)
        for (uint64_t j = 0u; j < c->m[i].pairs; ++j) {
            const uint64_t r = c->m[i].rows[2u * j];
            if (r < lo) lo = r;
            if (r + 1u > hi) hi = r + 1u;
        }
    if (hi == 0u || !arm_base__zzpackage_q_room_for((hi - lo) * c->cols)) return false;
    c->values = values; c->xq = arm_base__zzpackage_xq; c->sa = arm_base__zzpackage_xs; c->x0 = lo; c->nx = hi - lo; c->finite = 1;
    if (c->nx * c->cols <= ARM_BASE__ZZPRIVATE_INT8_QUANTISE_HERE) {
        for (uint64_t r = 0u; r < c->nx; ++r)
            if (!arm_base__zzpackage_tqint8_quantise(values + (lo + r) * c->cols, (int8_t*)c->xq + r * c->cols, c->cols, (float*)c->sa + r)) c->finite = 0;
    } else {
        arm_base__zzpackage_run(arm_base__zzpackage_blocks_for(c->nx), arm_base__zzprivate_tqint8_quantise_rows, c);
    }
    return c->finite != 0;
}

/* ── the levels ─────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* Sixteen 8-bit codes as their int8 levels: from the mirror where the table is one, else from all four tables. */
static inline int8x16_t arm_base__zzpackage_tqint8_levels16(uint8x16_t c, const arm_base__int8_tables8* t) {
    return t->mirrored ? arm_base__int8_levels16_8m(c, t) : arm_base__int8_levels16_8(c, t);
}
/* A row's `columns` codes (whole runs of 32) as their int8 levels into `out`. */
static inline void arm_base__tqint8_expand(uint64_t d, const uint8_t* codes, int8_t* out, uint64_t columns, int8x16_t t4,
                                                     const arm_base__int8_tables8* t8) {
    if (d == 4u) {
        for (uint64_t k = 0u; k < columns; k += 32u) {
            int8x16_t a, b;
            arm_base__int8_levels32(codes + k / 2u, t4, &a, &b);
            vst1q_s8(out + k, a); vst1q_s8(out + k + 16u, b);
        }
    } else {
        for (uint64_t k = 0u; k < columns; k += 16u) vst1q_s8(out + k, arm_base__zzpackage_tqint8_levels16(vld1q_u8(codes + k), t8));
    }
}
static inline uint16_t arm_base__tqint8_scale_bits(const uint8_t* luts, uint64_t r) {
    return (uint16_t)((uint32_t)luts[2u * r] | ((uint32_t)luts[2u * r + 1u] << 8));
}

/* ── a typed list's answer (`nn__vector__products`, ▶ nn's `nn_base__vector__products_entries_body`) ──────────────────────── */
/* An element's bytes in an operand of `format`, and a column's offset into a row: nn's own measure of a view. */
static inline uint64_t arm_base__zzpackage_products_column_bytes(uint64_t format, uint64_t column) {
    if (format == NN__DATATYPE_FP32) return 4ull * column;
    if (format == NN__DATATYPE_TQINT8) return column;
    if (format == NN__DATATYPE_TQ4) return nn__turboquant__row_bytes(4ull, column);
    if (format == NN__DATATYPE_TQ8) return nn__turboquant__row_bytes(8ull, column);
    return 2ull * column;
}
/* Row `r` of an operand's view: the address of its first column. */
static inline uint64_t arm_base__zzpackage_products_row(const nn__operand* o, uint64_t r) {
    return o->at + (o->row_start + r) * o->stride + arm_base__zzpackage_products_column_bytes(o->format, o->column_start);
}
/* ⭐ Out row `row`'s element `j` of entry `e` finished as nn's body finishes it: the entry's steps in order by nn's
 *   `nn_base__products__apply` (`old` the element's value before the store, where a step reads it), then one store by `out`'s
 *   format — floats, halves, or halves into the entry's scratch where `out` is quantised, for nn's second pass. */
static inline void arm_base__zzpackage_products_finish(const nn__products_entry* e, const nn__products_step* steps, uint64_t i, uint64_t row,
                                                       uint64_t j, float t, unsigned int* overflowed) {
    const uint64_t width = e->out.columns, format = e->out.format;
    const bool quantised = format == NN__DATATYPE_TQINT8 || format == NN__DATATYPE_TQ4 || format == NN__DATATYPE_TQ8;
    const uint64_t at = quantised ? e->scratch + (row * width + j) * 2ull
                                  : arm_base__zzpackage_products_row(&e->out, row) + arm_base__zzpackage_products_column_bytes(format, j);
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
static inline void arm_base__tqint8_put(const arm_base__tqint8_call* c, const arm_base__tqint8_matrix* m, uint64_t j, uint64_t r,
                                                  int32_t sum, float row_scale) {
    const uint32_t x = m->rows[2u * j];
    const float answer = nn_base__matrix__fast_int8_answer(sum, row_scale, c->sa[x - c->x0]);
    const uint64_t at = (uint64_t)m->rows[2u * j + 1u] * m->stride + r;
    if (m->out != 0) m->out[at] = nn_base__half__from_float(answer, c->over);
    else m->acc[at] = nn_base__float__add(m->acc[at], nn_base__float__multiply(answer, nn__silicon__half_to_float(c->weight[x])));
}
/* Rows `r0 … r1` of a matrix one level at a time from its codes, where the thread has no scratch for a chunk. */
static inline void arm_base__tqint8_rows_generic(const arm_base__tqint8_call* c, const arm_base__tqint8_matrix* m, uint64_t r0, uint64_t r1) {
    const int8_t* table = nn_base__turboquant__levels_int8(m->d);
    const uint64_t row_bytes = c->cols * m->d / 8u;
    for (uint64_t r = r0; r < r1; ++r) {
        const float row_scale = nn_base__matrix__fast_int8_row_scale(arm_base__tqint8_scale_bits(m->luts, r));
        for (uint64_t j = 0u; j < m->pairs; ++j) {
            const int8_t* xq = c->xq + ((uint64_t)m->rows[2u * j] - c->x0) * c->cols;
            const uint8_t* code = m->codes + r * row_bytes;
            int32_t sum = 0;
            for (uint64_t k = 0u; k < c->cols; ++k)
                sum += (int32_t)xq[k] * (int32_t)table[m->d == 8u ? code[k] : (code[k / 2u] >> (4u * (k % 2u))) & 15u];
            arm_base__tqint8_put(c, m, j, r, sum, row_scale);
        }
    }
}

/* ── saying what was not taken ──────────────────────────────────────────────────────────────────────────────────────── */
static inline void arm_base__zzpackage_arm_say(const char* door, const char* why, uint64_t d, uint64_t rows, uint64_t columns) {
    (void)door; (void)why; (void)d; (void)rows; (void)columns;
}

/* ── the GEMM ───────────────────────────────────────────────────────────────────────────────────────────────────────── */
/* ⭐ THE GEMM'S TILE BY `sdot`: four rows of levels against four pairs' integers, sixteen int32 sums held over the whole row.
 *   Each step of sixteen columns loads the four rows' levels once and each pair's integers once, for the sixteen `sdot`s. */
static inline void arm_base__zzprivate_tqint8_tile(const int8_t* const* w, const int8_t* const* x, uint64_t columns, int32_t* sums) {
    int32x4_t s[4][4];
    for (int a = 0; a < 4; ++a) for (int q = 0; q < 4; ++q) s[a][q] = vdupq_n_s32(0);
    const int8_t *w0 = w[0], *w1 = w[1], *w2 = w[2], *w3 = w[3];
    const int8_t *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    for (uint64_t k = 0u; k < columns; k += 16u) {
        const int8x16_t l0 = vld1q_s8(w0 + k), l1 = vld1q_s8(w1 + k), l2 = vld1q_s8(w2 + k), l3 = vld1q_s8(w3 + k);
        int8x16_t v = vld1q_s8(x0 + k);
        s[0][0] = vdotq_s32(s[0][0], l0, v); s[1][0] = vdotq_s32(s[1][0], l1, v); s[2][0] = vdotq_s32(s[2][0], l2, v); s[3][0] = vdotq_s32(s[3][0], l3, v);
        v = vld1q_s8(x1 + k);
        s[0][1] = vdotq_s32(s[0][1], l0, v); s[1][1] = vdotq_s32(s[1][1], l1, v); s[2][1] = vdotq_s32(s[2][1], l2, v); s[3][1] = vdotq_s32(s[3][1], l3, v);
        v = vld1q_s8(x2 + k);
        s[0][2] = vdotq_s32(s[0][2], l0, v); s[1][2] = vdotq_s32(s[1][2], l1, v); s[2][2] = vdotq_s32(s[2][2], l2, v); s[3][2] = vdotq_s32(s[3][2], l3, v);
        v = vld1q_s8(x3 + k);
        s[0][3] = vdotq_s32(s[0][3], l0, v); s[1][3] = vdotq_s32(s[1][3], l1, v); s[2][3] = vdotq_s32(s[2][3], l2, v); s[3][3] = vdotq_s32(s[3][3], l3, v);
    }
    for (int a = 0; a < 4; ++a) for (int q = 0; q < 4; ++q) sums[4 * a + q] = vaddvq_s32(s[a][q]);
}
/* ⭐ THE GEMM, A POOL BLOCK A RUN OF THE CALL'S ROWS (every matrix's, one after another). A chunk of a matrix's rows is turned
 *   into its levels once in the thread's scratch and meets the pairs a block of them at a time, a block whose integers fit half
 *   the L2, four rows by four pairs a tile. Every answer is its row's and its pair's alone, so the blocks' shapes change no bit
 *   of it. */
static void arm_base__zzprivate_tqint8_gemm_sdot(void* a) {
    const arm_base__tqint8_call* c = (const arm_base__tqint8_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), columns = c->cols;
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    const uint64_t chunk = arm_base__tqint8_chunk(columns), block = arm_base__tqint8_pair_block(columns);
    const int8x16_t t4 = arm_base__int8_levels();
    const arm_base__int8_tables8 t8 = arm_base__int8_levels8();
    uint64_t base = 0u;
    for (uint64_t i = 0u; i < c->count; base += c->m[i].out_rows, ++i) {
        const arm_base__tqint8_matrix* m = &c->m[i];
        if (t1 <= base || t0 >= base + m->out_rows) continue;
        const uint64_t ra = t0 > base ? t0 - base : 0u, rb = t1 - base < m->out_rows ? t1 - base : m->out_rows;
        const uint64_t row_bytes = columns * m->d / 8u;
        for (uint64_t ch = ra; ch < rb; ch += chunk) {
            const uint64_t rows = rb - ch < chunk ? rb - ch : chunk;
            int8_t* levels = arm_base__tqint8_scratch(rows * columns);
            if (levels == 0) { arm_base__tqint8_rows_generic(c, m, ch, ch + rows); continue; }
            for (uint64_t r = 0u; r < rows; ++r)
                arm_base__tqint8_expand(m->d, m->codes + (ch + r) * row_bytes, levels + r * columns, columns, t4, &t8);
            int32_t sums[16];
            for (uint64_t pb = 0u; pb < m->pairs; pb += block) {
                const uint64_t pe = m->pairs - pb < block ? m->pairs : pb + block;
                for (uint64_t r = 0u; r < rows; r += 4u) {
                    const uint64_t live_rows = rows - r < 4u ? rows - r : 4u;
                    const int8_t* w[4];
                    float scale[4];
                    for (uint64_t q = 0u; q < 4u; ++q) {
                        const uint64_t at = q < live_rows ? q : 0u;
                        w[q] = levels + (r + at) * columns;
                        scale[q] = nn_base__matrix__fast_int8_row_scale(arm_base__tqint8_scale_bits(m->luts, ch + r + at));
                    }
                    for (uint64_t j = pb; j < pe; j += 4u) {
                        const uint64_t live = pe - j < 4u ? pe - j : 4u;
                        const int8_t* x[4];
                        for (uint64_t q = 0u; q < 4u; ++q) x[q] = c->xq + ((uint64_t)m->rows[2u * (j + (q < live ? q : 0u))] - c->x0) * columns;
                        arm_base__zzprivate_tqint8_tile(w, x, columns, sums);
                        for (uint64_t ar = 0u; ar < live_rows; ++ar)
                            for (uint64_t q = 0u; q < live; ++q) arm_base__tqint8_put(c, m, j + q, ch + r + ar, sums[4u * ar + q], scale[ar]);
                    }
                }
            }
        }
    }
}
/* The GEMM's pool body: `sdot`'s above, or a family's own put in over it by its door table (the GB10's `smmla`). */
static void (*arm_base__tqint8_gemm_body)(void*) = arm_base__zzprivate_tqint8_gemm_sdot;

/* Whether a matrix's rows fit the bodies: 4 or 8 bits, whole runs of 32 columns, the rows its codes and its scales hold. */
static inline bool arm_base__zzpackage_tqint8_fit(uint64_t d, uint64_t columns, uint64_t rows, uint64_t weights_room, uint64_t scales_room) {
    return (d == 4u || d == 8u) && columns != 0u && columns % 32u == 0u && columns <= ARM_BASE__ZZPRIVATE_GEMM_COLS
        && rows <= weights_room / (columns * d / 8u) && rows <= scales_room / 2u;
}
/* ⭐ A CALL OF ONE OR MORE MATRICES, `c`'s matrices and weight filled: the pairs' rows of `x` in tqint8, then the call's rows on
 *   the pool. False where it cannot be run here, nothing written. */
static inline bool arm_base__zzpackage_tqint8_gemm(arm_base__tqint8_call* c, const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    c->cols = columns; c->over = overflowed; c->total = 0u;
    uint64_t products = 0u;
    for (uint64_t i = 0u; i < c->count; ++i) { c->total += c->m[i].out_rows; products += c->m[i].out_rows * c->m[i].pairs; }
    if (c->total == 0u || products == 0u) return true;
    arm_base__zzpackage_gemm_ready();
    if (!arm_base__zzprivate_tqint8_quantise_pairs(c, values)) return false;
    arm_base__zzpackage_run(arm_base__zzpackage_blocks_for((c->total + 3u) / 4u), arm_base__tqint8_gemm_body, c);
    return true;
}
static inline void arm_base__zzprivate_tqint8_one(arm_base__tqint8_call* c, uint32_t D, const uint8_t* weights, const uint8_t* scales,
                                                  const uint32_t* rows, uint64_t count, uint64_t out_rows, uint16_t* out, float* acc) {
    arm_base__tqint8_matrix* m = &c->m[0];
    m->codes = weights; m->luts = scales; m->out_rows = out_rows; m->d = D; m->rows = rows; m->pairs = count;
    m->out = out; m->acc = acc; m->stride = out_rows;
    c->count = 1u;
}
static void nn_arm_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                          const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                          const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns,
                                                                          unsigned int* overflowed) {
    arm_base__tqint8_call c = {};
    if (arm_base__zzpackage_tqint8_fit(8u, columns, out_rows, weights_room, scales_room)) {
        arm_base__zzprivate_tqint8_one(&c, 8u, weights, scales, rows, count, out_rows, out, 0);
        if (arm_base__zzpackage_tqint8_gemm(&c, values, columns, overflowed)) return;
    }
    arm_base__zzpackage_arm_say("fastGEMMint8 tq8", "the fit, or x not finite", 8u, out_rows, columns);
    nn_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
}
static void nn_arm_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                          const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                          const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns,
                                                                          unsigned int* overflowed) {
    arm_base__tqint8_call c = {};
    if (arm_base__zzpackage_tqint8_fit(4u, columns, out_rows, weights_room, scales_room)) {
        arm_base__zzprivate_tqint8_one(&c, 4u, weights, scales, rows, count, out_rows, out, 0);
        if (arm_base__zzpackage_tqint8_gemm(&c, values, columns, overflowed)) return;
    }
    arm_base__zzpackage_arm_say("fastGEMMint8 tq4", "the fit, or x not finite", 4u, out_rows, columns);
    nn_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, overflowed);
}
static void nn_arm_base__expert__rows_sum_fast_int8_tq8(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                       uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                       uint64_t count, uint64_t out_rows, uint64_t columns) {
    arm_base__tqint8_call c = {};
    unsigned int unreported = 0u;                                       /* a sum onto floats raises no overflow */
    if (arm_base__zzpackage_tqint8_fit(8u, columns, out_rows, weights_room, scales_room)) {
        arm_base__zzprivate_tqint8_one(&c, 8u, weights, scales, rows, count, out_rows, 0, acc);
        c.weight = weight;
        if (arm_base__zzpackage_tqint8_gemm(&c, values, columns, &unreported)) return;
    }
    arm_base__zzpackage_arm_say("fastGEMMint8 tq8 onto a sum", "the fit, or x not finite", 8u, out_rows, columns);
    nn_base__expert__rows_sum_fast_int8_tq8(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}
static void nn_arm_base__expert__rows_sum_fast_int8_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                       uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                       uint64_t count, uint64_t out_rows, uint64_t columns) {
    arm_base__tqint8_call c = {};
    unsigned int unreported = 0u;
    if (arm_base__zzpackage_tqint8_fit(4u, columns, out_rows, weights_room, scales_room)) {
        arm_base__zzprivate_tqint8_one(&c, 4u, weights, scales, rows, count, out_rows, 0, acc);
        c.weight = weight;
        if (arm_base__zzpackage_tqint8_gemm(&c, values, columns, &unreported)) return;
    }
    arm_base__zzpackage_arm_say("fastGEMMint8 tq4 onto a sum", "the fit, or x not finite", 4u, out_rows, columns);
    nn_base__expert__rows_sum_fast_int8_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}

/* ── the GEMV ───────────────────────────────────────────────────────────────────────────────────────────────────────── */
#define ARM_BASE__ZZPRIVATE_INT8_INLINED __attribute__((always_inline))
/* ⭐ FOUR ROWS AGAINST `x`: their levels turned from their codes in registers a step at a time (thirty-two columns), each step
 *   one load of `x` for the four. Inlined where its width is a literal, so the loop holds one kind of lookup. */
static inline ARM_BASE__ZZPRIVATE_INT8_INLINED void arm_base__zzprivate_tqint8_rows4(uint32_t d, const uint8_t* const* row, const int8_t* xq,
                                                                                    uint64_t columns, int8x16_t t4, const arm_base__int8_tables8* t8,
                                                                                    int32_t* sums) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    const uint8_t *r0 = row[0], *r1 = row[1], *r2 = row[2], *r3 = row[3];
    for (uint64_t k = 0u; k < columns; k += 32u) {
        const int8x16_t lo = vld1q_s8(xq + k), hi = vld1q_s8(xq + k + 16u);
        int8x16_t p, q;
        if (d == 4u) {
            arm_base__int8_levels32(r0 + k / 2u, t4, &p, &q); a0 = vdotq_s32(vdotq_s32(a0, p, lo), q, hi);
            arm_base__int8_levels32(r1 + k / 2u, t4, &p, &q); a1 = vdotq_s32(vdotq_s32(a1, p, lo), q, hi);
            arm_base__int8_levels32(r2 + k / 2u, t4, &p, &q); a2 = vdotq_s32(vdotq_s32(a2, p, lo), q, hi);
            arm_base__int8_levels32(r3 + k / 2u, t4, &p, &q); a3 = vdotq_s32(vdotq_s32(a3, p, lo), q, hi);
        } else {
            a0 = vdotq_s32(vdotq_s32(a0, arm_base__zzpackage_tqint8_levels16(vld1q_u8(r0 + k), t8), lo), arm_base__zzpackage_tqint8_levels16(vld1q_u8(r0 + k + 16u), t8), hi);
            a1 = vdotq_s32(vdotq_s32(a1, arm_base__zzpackage_tqint8_levels16(vld1q_u8(r1 + k), t8), lo), arm_base__zzpackage_tqint8_levels16(vld1q_u8(r1 + k + 16u), t8), hi);
            a2 = vdotq_s32(vdotq_s32(a2, arm_base__zzpackage_tqint8_levels16(vld1q_u8(r2 + k), t8), lo), arm_base__zzpackage_tqint8_levels16(vld1q_u8(r2 + k + 16u), t8), hi);
            a3 = vdotq_s32(vdotq_s32(a3, arm_base__zzpackage_tqint8_levels16(vld1q_u8(r3 + k), t8), lo), arm_base__zzpackage_tqint8_levels16(vld1q_u8(r3 + k + 16u), t8), hi);
        }
    }
    sums[0] = vaddvq_s32(a0); sums[1] = vaddvq_s32(a1); sums[2] = vaddvq_s32(a2); sums[3] = vaddvq_s32(a3);
}
/* Rows `r … r + 3` of a GEMV's matrix (the last standing in past `end`): their integers. */
static inline void arm_base__zzprivate_tqint8_gemv_rows(const arm_base__tqint8_gemv_call* c, const arm_base__tqint8_gemv_matrix* m, uint64_t r,
                                                        uint64_t end, int8x16_t t4, const arm_base__int8_tables8* t8, int32_t* sums) {
    const uint8_t* row[4];
    const uint64_t row_bytes = c->cols * m->d / 8u;
    for (uint64_t q = 0u; q < 4u; ++q) row[q] = m->codes + (r + q < end ? r + q : end - 1u) * row_bytes;
    if (m->d == 8u) arm_base__zzprivate_tqint8_rows4(8u, row, m->xq, c->cols, t4, t8, sums);
    else arm_base__zzprivate_tqint8_rows4(4u, row, m->xq, c->cols, t4, t8, sums);
}
/* ⭐ THE GEMV, A POOL BLOCK A RUN OF THE CALL'S ROWS (every matrix's, one after another): each row's answer `half((s_b · s_a)
 *   · sum)` into its matrix's place, or — a typed list's entry — through the entry's steps into its out. */
static void arm_base__zzprivate_tqint8_gemv(void* a) {
    const arm_base__tqint8_gemv_call* c = (const arm_base__tqint8_gemv_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    const int8x16_t t4 = arm_base__int8_levels();
    const arm_base__int8_tables8 t8 = arm_base__int8_levels8();
    int32_t sums[4];
    uint64_t base = 0u;
    for (uint64_t i = 0u; i < c->count; base += c->m[i].rows, ++i) {
        const arm_base__tqint8_gemv_matrix* m = &c->m[i];
        if (t1 <= base || t0 >= base + m->rows) continue;
        const uint64_t ra = t0 > base ? t0 - base : 0u, rb = t1 - base < m->rows ? t1 - base : m->rows;
        for (uint64_t r = ra; r < rb; r += 4u) {
            arm_base__zzprivate_tqint8_gemv_rows(c, m, r, rb, t4, &t8, sums);
            for (uint64_t q = 0u; q < 4u && r + q < rb; ++q) {
                const float answer = nn_base__matrix__fast_int8_answer(
                    sums[q], nn_base__matrix__fast_int8_row_scale(arm_base__tqint8_scale_bits(m->luts, r + q)), m->sa);
                if (c->entry != 0) arm_base__zzpackage_products_finish(c->entry, c->steps, 0u, 0u, r + q, answer, c->over);
                else c->out[m->out_at + r + q] = nn_base__half__from_float(answer, c->over);
            }
        }
    }
}
/* ⭐ THE GEMV ONTO A RESIDUAL: a pool block a run of the `rows` rows; each row's answers of every matrix folded onto a sum from
 *   +0 with their weights, one fused multiply-add a matrix in the matrices' order, then `half(residual + sum)` — nn's steps. */
static void arm_base__zzprivate_tqint8_gemv_sum(void* a) {
    const arm_base__tqint8_gemv_call* c = (const arm_base__tqint8_gemv_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t r0 = c->total * b / n, r1 = c->total * (b + 1u) / n;
    const int8x16_t t4 = arm_base__int8_levels();
    const arm_base__int8_tables8 t8 = arm_base__int8_levels8();
    int32_t sums[4];
    for (uint64_t r = r0; r < r1; r += 4u) {
        float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint64_t i = 0u; i < c->count; ++i) {
            const arm_base__tqint8_gemv_matrix* m = &c->m[i];
            arm_base__zzprivate_tqint8_gemv_rows(c, m, r, r1, t4, &t8, sums);
            for (uint64_t q = 0u; q < 4u && r + q < r1; ++q) {
                const float answer = nn_base__matrix__fast_int8_answer(
                    sums[q], nn_base__matrix__fast_int8_row_scale(arm_base__tqint8_scale_bits(m->luts, r + q)), m->sa);
                sum[q] = nn_base__float__multiply_add(answer, nn__silicon__half_to_float(c->weight[m->out_at]), sum[q]);
            }
        }
        for (uint64_t q = 0u; q < 4u && r + q < r1; ++q)
            c->out[r + q] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(c->residual[r + q]), sum[q]), c->over);
    }
}
/* ⭐ A GEMV CALL, `c`'s matrices filled: `x` in tqint8 on the caller — one vector for every matrix, or (`apart`) matrix `i`'s
 *   own at `values + i · columns`, each by its own largest —, then the rows on the pool (every thread, the slow cores' too, as
 *   the exact GEMVs): each into its place, or (`sum`) every matrix's row onto the residual. False where it cannot be run here. */
static inline bool arm_base__zzpackage_tqint8_gemv(arm_base__tqint8_gemv_call* c, const uint16_t* values, uint64_t columns, bool sum, bool apart) {
    c->cols = columns; c->total = 0u;
    if (columns == 0u || columns % 32u != 0u || columns > ARM_BASE__ZZPRIVATE_GEMM_COLS || c->count == 0u || c->count > NN__MATRIX_GROUPS__MAX
     || !arm_base__zzpackage_q_room_for((apart ? c->count : 1u) * columns)) return false;
    for (uint64_t i = 0u; i < c->count; ++i) {
        if (c->m[i].d != 4u && c->m[i].d != 8u) return false;
        c->total += c->m[i].rows;
    }
    (void)arm_base__zzpackage_start();
    for (uint64_t i = 0u; i < (apart ? c->count : 1u); ++i)
        if (!arm_base__zzpackage_tqint8_quantise(values + i * columns, arm_base__zzpackage_xq + i * columns, columns, &c->m[i].sa)) return false;
    for (uint64_t i = 0u; i < c->count; ++i) {
        c->m[i].xq = arm_base__zzpackage_xq + (apart ? i * columns : 0u);
        if (!apart) c->m[i].sa = c->m[0].sa;
    }
    if (sum) c->total = c->m[0].rows;
    arm_base__zzpackage_run_every(arm_base__zzpackage_blocks_for((c->total + 15u) / 16u),
                                  sum ? arm_base__zzprivate_tqint8_gemv_sum : arm_base__zzprivate_tqint8_gemv, c);
    return true;
}
static void nn_arm_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                                uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    arm_base__tqint8_gemv_call c = {};
    if ((bits == 4u || bits == 8u) && arm_base__zzpackage_tqint8_fit(bits, columns, rows, weights_room, scales_room)) {
        c.m[0].codes = weights; c.m[0].luts = scales; c.m[0].rows = rows; c.m[0].d = bits; c.m[0].out_at = 0u; c.count = 1u;
        c.out = out; c.over = overflowed;
        if (rows == 0u || arm_base__zzpackage_tqint8_gemv(&c, values, columns, false, false)) return;
    }
    arm_base__zzpackage_arm_say("fastGEMVint8", "the fit, or x not finite", bits, rows, columns);
    nn_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed);
}
static inline void arm_base__zzprivate_tqint8_groups(arm_base__tqint8_gemv_call* c, const nn__matrix_groups* gate) {
    c->count = gate->count;
    for (uint64_t i = 0u; i < gate->count && i < NN__MATRIX_GROUPS__MAX; ++i) {
        c->m[i].codes = (const uint8_t*)(uintptr_t)gate->codes[i]; c->m[i].luts = (const uint8_t*)(uintptr_t)gate->luts[i];
        c->m[i].rows = gate->rows[i]; c->m[i].d = gate->d[i]; c->m[i].out_at = gate->out_at[i];
    }
}
static void nn_arm_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                        uint64_t columns, unsigned int* overflowed) {
    arm_base__tqint8_gemv_call c = {};
    arm_base__zzprivate_tqint8_groups(&c, &gate);
    c.out = out; c.over = overflowed;
    for (uint64_t i = 0u; i < c.count && i < NN__MATRIX_GROUPS__MAX; ++i) if (c.m[i].rows == 0u) c.count = 0u;
    if (arm_base__zzpackage_tqint8_gemv(&c, values, columns, false, false)) return;
    arm_base__zzpackage_arm_say("fastGEMVint8 grouped", "the fit, or x not finite", gate.count ? gate.d[0] : 0u, gate.count ? gate.rows[0] : 0u, columns);
    nn_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
}
/* ⭐ ONTO A RESIDUAL: matrix `i` meets its own `x` at `values + i · columns`, as the exact door's operands are (a routed layer's
 *   downs, each expert's activation), each in tqint8 by its own largest; `(s_b · s_a) · sum` a matrix, one fused multiply-add a
 *   matrix with its weight in the matrices' order from +0, then `half(residual + sum)` (⚖ 2026-12-21, the architect: nn's int8
 *   grouped sum takes the exact door's operands, `x` a group). */
static void nn_arm_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                            const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                                            uint64_t columns, unsigned int* overflowed) {
    arm_base__tqint8_gemv_call c = {};
    arm_base__zzprivate_tqint8_groups(&c, &gate);
    for (uint64_t i = 0u; i < c.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
        if (c.m[i].rows < rows) c.count = 0u;
        c.m[i].rows = rows;
    }
    c.out = out; c.weight = weight; c.residual = residual; c.over = overflowed;
    if (rows != 0u && arm_base__zzpackage_tqint8_gemv(&c, values, columns, true, true)) return;
    arm_base__zzpackage_arm_say("fastGEMVint8 onto a residual", "the fit, or x not finite", gate.count ? gate.d[0] : 0u, rows, columns);
    nn_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
}

#endif /* SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_INT8_CUH */
