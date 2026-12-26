#ifndef SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_FAST_CUH
#define SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_FAST_CUH
/* ══ ⭐⭐ fastGEMMfloat ON THE CPU (NN-311, NN-314) — nn's fast float doors on a tile of the family's own ═══════════════════════════
 * nn's fast contract: halves (the levels decoded as halves) multiplied exactly in fp32 and summed in fp32 in one fixed order a
 *   call, held to nn's fast body within `K · 2^-22 · Σ|a · b|` of its sum, times the row's scale, then a half's ulp.
 * The tile: sixteen matrix rows by six pairs, twelve sums of eight in registers. A chunk of sixteen rows is decoded once a slice
 *   of 512 columns into a panel laid column by column (a column's sixteen levels in two registers), and every block of six
 *   pairs goes through it: a column's two loads of levels and its six broadcasts of `x` feed twelve fused multiply-adds. The
 *   sums are kept between slices in the thread's scratch, so each one is one chain over the columns in ascending order from
 *   +0 — nn's fast body's own order, `fma(level, x, sum)` — and the answer its steps: `half(sum · s_r)`, or onto the running sum
 *   `acc + (sum · s_r) · w`. So the tile gives nn's fast body's bytes, inside the bound by none of it, at a rate the exact GEMM's
 *   NN-290 order does not reach: that order's partials sum each dot apart, a horizontal sum an answer and the decoded row read
 *   once a pair, where this tile reads a level once for six pairs (`MEASURED` in the record, measurements/2026-12-21_six_x86_node03.md).
 * The doors: `…_fast_tq8`, `…_fast_tq4`, the downs at either width, the grouped pairs (every group at 4 or 8 bits; nn's fast body
 *   writes nothing for another), and halves × halves (16 bits: a code is the weight as a half, the scale 1, `a`'s rows the pairs
 *   `(i, i)`). Columns in whole runs of 32 and 48 pairs or more; anything else the family's exact door (another fixed order of the same products,
 *   within the bound all the same), and past that nn's. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <immintrin.h>
#include <stdint.h>
#include "int8.cuh"         /* the identity pairs, and the matrices of a call */

#define X86_AVX2__ZZPRIVATE_FAST_ROWS   16u     /* a chunk's rows: two registers of levels */
#define X86_AVX2__ZZPRIVATE_FAST_PAIRS  6u      /* a tile's pairs: twelve sums and two levels and a broadcast in sixteen registers */
#define X86_AVX2__ZZPRIVATE_FAST_SLICE  512u    /* a panel's columns: 32 KB of levels */
/* ⭐ ON AVX-512 (NN-326): 32 rows by twelve pairs, 24 sums of sixteen in registers, a column's two loads of levels and twelve
 *   broadcasts feeding 24 fused multiply-adds — each sum the same chain as the 256-bit tile's, `fma(level, x, sum)` over the
 *   columns in ascending order from +0, so the same bytes; twice the products an instruction, each broadcast read for 32 rows.
 *   `MEASURED` (measurements/2026-12-23_x86_onednn_spr.md): the 256-bit tile ran at 0.5 – 0.6 TFLOP/s on 8 cores of a Xeon
 *   8462Y+, a third of their `vfmadd231ps zmm`, the same with AVX-512 refused. */
#define X86_AVX2__ZZPRIVATE_FAST_ROWS_512   32u     /* a chunk's rows: two registers of levels */
#define X86_AVX2__ZZPRIVATE_FAST_PAIRS_512  12u     /* a tile's pairs */
#define X86_AVX2__ZZPRIVATE_FAST_SLICE_512  256u    /* a panel's columns: 32 KB of levels */
/* ⛳ A CALL OF FEW PAIRS IS THE EXACT GEMM'S: a panel's decode and its laying out are paid a chunk of rows whatever the pairs, so
 *   under 48 pairs a matrix the exact GEMM (its row decoded once, read once a pair) is the faster of the two, and a call whose
 *   matrices have fewer takes it — one order a call either way. `MEASURED` (measurements/2026-12-21_six_x86_node03.md, the bench's
 *   fast mode): at 37 pairs the tile 0.78 – 0.86× the exact GEMM, at 64 pairs 1.52×, at 163 2.1 – 2.4×. */
#define X86_AVX2__ZZPRIVATE_FAST_FEW    48u

/* A call: its matrices (the int8 call's matrices, read the same way: pair `j`'s answer of row `r` at `rows[2j + 1] · stride + r`),
 *   the pairs' rows of `x` as floats, the downs' weights. */
typedef struct x86_avx2__fast_call {
    x86_avx2__tqint8_matrix m[NN__EXPERT_GROUPS__MAX]; uint64_t count, units;      /* units: chunks of a tile's rows, all told */
    const float* xf; uint64_t x0, cols;
    float* room; uint64_t room_per;                                               /* each block's scratch: block `b`'s at `room + b · room_per` */
    const uint16_t* weight; unsigned int* over;
} x86_avx2__fast_call;

/* ── the call's scratch, a part a block: a panel, a decoded slice of a row, and the sums between slices — the caller's thread's,
 *   had before the launch, so no block runs without its own ─────────────────────────────────────────────────────────── */
static __thread float*   x86_avx2__zzprivate_fast_room = 0;
static __thread uint64_t x86_avx2__zzprivate_fast_room_n = 0;
static sys_os__key   x86_avx2__zzprivate_fast_key;
static sys_os__once x86_avx2__zzprivate_fast_once = SYS_OS__ONCE_INIT;
static void x86_avx2__zzprivate_fast_room_free(void* held) {
    (void)held;
    sys_os__memory__aligned_free(x86_avx2__zzprivate_fast_room);
    x86_avx2__zzprivate_fast_room = 0; x86_avx2__zzprivate_fast_room_n = 0;
}
static void x86_avx2__zzprivate_fast_key_make(void) {
    (void)sys_os__key__make(&x86_avx2__zzprivate_fast_key, x86_avx2__zzprivate_fast_room_free);
}
static inline float* x86_avx2__zzprivate_fast_scratch(uint64_t floats) {
    if (floats > x86_avx2__zzprivate_fast_room_n) {
        sys_os__once__run(&x86_avx2__zzprivate_fast_once, x86_avx2__zzprivate_fast_key_make);
        sys_os__key__set(x86_avx2__zzprivate_fast_key, (void*)1);
        sys_os__memory__aligned_free(x86_avx2__zzprivate_fast_room);
        x86_avx2__zzprivate_fast_room = (float*)sys_os__memory__aligned(64, ((floats * 4u + 63u) / 64u) * 64u);
        x86_avx2__zzprivate_fast_room_n = x86_avx2__zzprivate_fast_room ? floats : 0u;
    }
    return x86_avx2__zzprivate_fast_room;
}

/* ⭐ THE TILE: sixteen rows of the panel (`panel[k · 16 + q]`, `length` columns) against six pairs' floats from `x[p]`, each
 *   sum carried in from `sums[p · 16 + q]` and back out to it. */
static inline void x86_avx2__zzprivate_fast_tile(const float* panel, const float* const* x, uint64_t length, float* sums) {
    __m256 s00 = _mm256_load_ps(sums), s01 = _mm256_load_ps(sums + 8u), s10 = _mm256_load_ps(sums + 16u), s11 = _mm256_load_ps(sums + 24u);
    __m256 s20 = _mm256_load_ps(sums + 32u), s21 = _mm256_load_ps(sums + 40u), s30 = _mm256_load_ps(sums + 48u), s31 = _mm256_load_ps(sums + 56u);
    __m256 s40 = _mm256_load_ps(sums + 64u), s41 = _mm256_load_ps(sums + 72u), s50 = _mm256_load_ps(sums + 80u), s51 = _mm256_load_ps(sums + 88u);
    const float *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *x4 = x[4], *x5 = x[5];
    for (uint64_t k = 0u; k < length; ++k) {
        const __m256 w0 = _mm256_load_ps(panel + 16u * k), w1 = _mm256_load_ps(panel + 16u * k + 8u);
        __m256 b = _mm256_broadcast_ss(x0 + k); s00 = _mm256_fmadd_ps(w0, b, s00); s01 = _mm256_fmadd_ps(w1, b, s01);
        b = _mm256_broadcast_ss(x1 + k); s10 = _mm256_fmadd_ps(w0, b, s10); s11 = _mm256_fmadd_ps(w1, b, s11);
        b = _mm256_broadcast_ss(x2 + k); s20 = _mm256_fmadd_ps(w0, b, s20); s21 = _mm256_fmadd_ps(w1, b, s21);
        b = _mm256_broadcast_ss(x3 + k); s30 = _mm256_fmadd_ps(w0, b, s30); s31 = _mm256_fmadd_ps(w1, b, s31);
        b = _mm256_broadcast_ss(x4 + k); s40 = _mm256_fmadd_ps(w0, b, s40); s41 = _mm256_fmadd_ps(w1, b, s41);
        b = _mm256_broadcast_ss(x5 + k); s50 = _mm256_fmadd_ps(w0, b, s50); s51 = _mm256_fmadd_ps(w1, b, s51);
    }
    _mm256_store_ps(sums, s00); _mm256_store_ps(sums + 8u, s01); _mm256_store_ps(sums + 16u, s10); _mm256_store_ps(sums + 24u, s11);
    _mm256_store_ps(sums + 32u, s20); _mm256_store_ps(sums + 40u, s21); _mm256_store_ps(sums + 48u, s30); _mm256_store_ps(sums + 56u, s31);
    _mm256_store_ps(sums + 64u, s40); _mm256_store_ps(sums + 72u, s41); _mm256_store_ps(sums + 80u, s50); _mm256_store_ps(sums + 88u, s51);
}
/* A pool block: a run of the call's chunks of sixteen rows (every matrix's, one after another). */
static void x86_avx2__zzprivate_fast_rows(void* a) {
    const x86_avx2__fast_call* c = (const x86_avx2__fast_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), columns = c->cols;
    const uint64_t u0 = c->units * b / n, u1 = c->units * (b + 1u) / n;
    const uint64_t R = X86_AVX2__ZZPRIVATE_FAST_ROWS, S = X86_AVX2__ZZPRIVATE_FAST_SLICE;
    __m256i tlo, thi; x86_avx2__zzpackage_tables4(&tlo, &thi);
    uint64_t base = 0u;
    for (uint64_t i = 0u; i < c->count; ++i) {
        const x86_avx2__tqint8_matrix* m = &c->m[i];
        const uint64_t units = (m->out_rows + R - 1u) / R;
        if (u1 <= base || u0 >= base + units) { base += units; continue; }
        const uint64_t ua = u0 > base ? u0 - base : 0u, ub = u1 - base < units ? u1 - base : units;
        base += units;
        const uint64_t pairs = m->pairs, groups = (pairs + X86_AVX2__ZZPRIVATE_FAST_PAIRS - 1u) / X86_AVX2__ZZPRIVATE_FAST_PAIRS;
        float* room = c->room + b * c->room_per;
        float* panel = room, *slice = room + R * S, *sums = room + R * S + S;
        const uint64_t row_bytes = columns * m->d / 8u;
        for (uint64_t u = ua; u < ub; ++u) {
            const uint64_t r0 = u * R, live = m->out_rows - r0 < R ? m->out_rows - r0 : R;
            memset(sums, 0, groups * X86_AVX2__ZZPRIVATE_FAST_PAIRS * R * 4u);
            for (uint64_t k0 = 0u; k0 < columns; k0 += S) {
                const uint64_t length = columns - k0 < S ? columns - k0 : S;
                for (uint64_t q = 0u; q < R; ++q) {
                    if (q < live) x86_avx2__zzpackage_decode_row(m->d, m->codes + (r0 + q) * row_bytes + k0 * m->d / 8u, length, slice, tlo, thi);
                    for (uint64_t k = 0u; k < length; ++k) panel[16u * k + q] = q < live ? slice[k] : 0.0f;
                }
                for (uint64_t g = 0u; g < groups; ++g) {
                    const uint64_t j = g * X86_AVX2__ZZPRIVATE_FAST_PAIRS, inside = pairs - j < X86_AVX2__ZZPRIVATE_FAST_PAIRS ? pairs - j : X86_AVX2__ZZPRIVATE_FAST_PAIRS;
                    const float* x[X86_AVX2__ZZPRIVATE_FAST_PAIRS];
                    for (uint64_t p = 0u; p < X86_AVX2__ZZPRIVATE_FAST_PAIRS; ++p)
                        x[p] = c->xf + ((uint64_t)m->rows[2u * (j + (p < inside ? p : 0u))] - c->x0) * columns + k0;
                    x86_avx2__zzprivate_fast_tile(panel, x, length, sums + g * X86_AVX2__ZZPRIVATE_FAST_PAIRS * R);
                }
            }
            for (uint64_t j = 0u; j < pairs; ++j)
                for (uint64_t q = 0u; q < live; ++q) {
                    const float scale = x86_avx2__zzpackage_gemm_scale(m->luts, m->d, r0 + q);
                    const float answer = nn_base__float__multiply(sums[j * R + q], scale);
                    const uint64_t at = (uint64_t)m->rows[2u * j + 1u] * m->stride + r0 + q;
                    if (m->out != 0) m->out[at] = nn_base__half__from_float(answer, c->over);
                    else m->acc[at] = nn_base__float__add(m->acc[at], nn_base__float__multiply(answer, nn__silicon__half_to_float(c->weight[m->rows[2u * j]])));
                }
        }
    }
}
/* ⭐ THE TILE ON AVX-512: 32 rows of the panel (`panel[k · 32 + q]`, `length` columns) against twelve pairs' floats from `x[p]`,
 *   each sum carried in from `sums[p · 32 + q]` and back out to it. */
static X86_AVX2__ZZPRIVATE_AVX512 inline void x86_avx2__zzprivate_fast_tile_512(const float* panel, const float* const* x, uint64_t length, float* sums) {
#define X86_AVX2__ZZPRIVATE_FAST_SUMS(p) \
    __m512 s##p##a = _mm512_loadu_ps(sums + 32u * p), s##p##b = _mm512_loadu_ps(sums + 32u * p + 16u); const float* x##p = x[p]
    X86_AVX2__ZZPRIVATE_FAST_SUMS(0); X86_AVX2__ZZPRIVATE_FAST_SUMS(1); X86_AVX2__ZZPRIVATE_FAST_SUMS(2); X86_AVX2__ZZPRIVATE_FAST_SUMS(3);
    X86_AVX2__ZZPRIVATE_FAST_SUMS(4); X86_AVX2__ZZPRIVATE_FAST_SUMS(5); X86_AVX2__ZZPRIVATE_FAST_SUMS(6); X86_AVX2__ZZPRIVATE_FAST_SUMS(7);
    X86_AVX2__ZZPRIVATE_FAST_SUMS(8); X86_AVX2__ZZPRIVATE_FAST_SUMS(9); X86_AVX2__ZZPRIVATE_FAST_SUMS(10); X86_AVX2__ZZPRIVATE_FAST_SUMS(11);
#undef X86_AVX2__ZZPRIVATE_FAST_SUMS
    for (uint64_t k = 0u; k < length; ++k) {
        const __m512 w0 = _mm512_loadu_ps(panel + 32u * k), w1 = _mm512_loadu_ps(panel + 32u * k + 16u);
#define X86_AVX2__ZZPRIVATE_FAST_PAIR(p) do { const __m512 b = _mm512_set1_ps(x##p[k]); \
        s##p##a = _mm512_fmadd_ps(w0, b, s##p##a); s##p##b = _mm512_fmadd_ps(w1, b, s##p##b); } while (0)
        X86_AVX2__ZZPRIVATE_FAST_PAIR(0); X86_AVX2__ZZPRIVATE_FAST_PAIR(1); X86_AVX2__ZZPRIVATE_FAST_PAIR(2); X86_AVX2__ZZPRIVATE_FAST_PAIR(3);
        X86_AVX2__ZZPRIVATE_FAST_PAIR(4); X86_AVX2__ZZPRIVATE_FAST_PAIR(5); X86_AVX2__ZZPRIVATE_FAST_PAIR(6); X86_AVX2__ZZPRIVATE_FAST_PAIR(7);
        X86_AVX2__ZZPRIVATE_FAST_PAIR(8); X86_AVX2__ZZPRIVATE_FAST_PAIR(9); X86_AVX2__ZZPRIVATE_FAST_PAIR(10); X86_AVX2__ZZPRIVATE_FAST_PAIR(11);
#undef X86_AVX2__ZZPRIVATE_FAST_PAIR
    }
#define X86_AVX2__ZZPRIVATE_FAST_KEEP(p) _mm512_storeu_ps(sums + 32u * p, s##p##a); _mm512_storeu_ps(sums + 32u * p + 16u, s##p##b)
    X86_AVX2__ZZPRIVATE_FAST_KEEP(0); X86_AVX2__ZZPRIVATE_FAST_KEEP(1); X86_AVX2__ZZPRIVATE_FAST_KEEP(2); X86_AVX2__ZZPRIVATE_FAST_KEEP(3);
    X86_AVX2__ZZPRIVATE_FAST_KEEP(4); X86_AVX2__ZZPRIVATE_FAST_KEEP(5); X86_AVX2__ZZPRIVATE_FAST_KEEP(6); X86_AVX2__ZZPRIVATE_FAST_KEEP(7);
    X86_AVX2__ZZPRIVATE_FAST_KEEP(8); X86_AVX2__ZZPRIVATE_FAST_KEEP(9); X86_AVX2__ZZPRIVATE_FAST_KEEP(10); X86_AVX2__ZZPRIVATE_FAST_KEEP(11);
#undef X86_AVX2__ZZPRIVATE_FAST_KEEP
}
/* The same pool block as `x86_avx2__zzprivate_fast_rows` on AVX-512: a run of the call's chunks of 32 rows. */
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_fast_rows_512(void* a) {
    const x86_avx2__fast_call* c = (const x86_avx2__fast_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), columns = c->cols;
    const uint64_t u0 = c->units * b / n, u1 = c->units * (b + 1u) / n;
    const uint64_t R = X86_AVX2__ZZPRIVATE_FAST_ROWS_512, P = X86_AVX2__ZZPRIVATE_FAST_PAIRS_512, S = X86_AVX2__ZZPRIVATE_FAST_SLICE_512;
    __m256i tlo, thi; x86_avx2__zzpackage_tables4(&tlo, &thi);
    uint64_t base = 0u;
    for (uint64_t i = 0u; i < c->count; ++i) {
        const x86_avx2__tqint8_matrix* m = &c->m[i];
        const uint64_t units = (m->out_rows + R - 1u) / R;
        if (u1 <= base || u0 >= base + units) { base += units; continue; }
        const uint64_t ua = u0 > base ? u0 - base : 0u, ub = u1 - base < units ? u1 - base : units;
        base += units;
        const uint64_t pairs = m->pairs, groups = (pairs + P - 1u) / P;
        float* room = c->room + b * c->room_per;
        float* panel = room, *slice = room + R * S, *sums = room + R * S + S;
        const uint64_t row_bytes = columns * m->d / 8u;
        for (uint64_t u = ua; u < ub; ++u) {
            const uint64_t r0 = u * R, live = m->out_rows - r0 < R ? m->out_rows - r0 : R;
            memset(sums, 0, groups * P * R * 4u);
            for (uint64_t k0 = 0u; k0 < columns; k0 += S) {
                const uint64_t length = columns - k0 < S ? columns - k0 : S;
                for (uint64_t q = 0u; q < R; ++q) {
                    if (q < live) x86_avx2__zzpackage_decode_row(m->d, m->codes + (r0 + q) * row_bytes + k0 * m->d / 8u, length, slice, tlo, thi);
                    for (uint64_t k = 0u; k < length; ++k) panel[R * k + q] = q < live ? slice[k] : 0.0f;
                }
                for (uint64_t g = 0u; g < groups; ++g) {
                    const uint64_t j = g * P, inside = pairs - j < P ? pairs - j : P;
                    const float* x[X86_AVX2__ZZPRIVATE_FAST_PAIRS_512];
                    for (uint64_t p = 0u; p < P; ++p)
                        x[p] = c->xf + ((uint64_t)m->rows[2u * (j + (p < inside ? p : 0u))] - c->x0) * columns + k0;
                    x86_avx2__zzprivate_fast_tile_512(panel, x, length, sums + g * P * R);
                }
            }
            if (m->out != 0) {
                /* halves, sixteen rows at a time: `half(sum · s_r)`, one product, no sum to fuse */
                float scale[X86_AVX2__ZZPRIVATE_FAST_ROWS_512];
                for (uint64_t q = 0u; q < R; ++q) scale[q] = q < live ? x86_avx2__zzpackage_gemm_scale(m->luts, m->d, r0 + q) : 0.0f;
                bool over = false;
                for (uint64_t j = 0u; j < pairs; ++j) {
                    uint16_t* to = m->out + (uint64_t)m->rows[2u * j + 1u] * m->stride + r0;
                    for (uint64_t h = 0u; h < live; h += 16u) {
                        const __mmask16 lanes = live - h >= 16u ? (__mmask16)0xFFFFu : (__mmask16)((1u << (live - h)) - 1u);
                        over = x86_avx2__zzpackage_halves16(to + h, _mm512_mul_ps(_mm512_loadu_ps(sums + j * R + h), _mm512_loadu_ps(scale + h)), lanes) || over;
                    }
                }
                if (over) *c->over = NN__KERNELS__OVERFLOWED;
            } else {
                for (uint64_t j = 0u; j < pairs; ++j)
                    for (uint64_t q = 0u; q < live; ++q) {
                        const float scale = x86_avx2__zzpackage_gemm_scale(m->luts, m->d, r0 + q);
                        const float answer = nn_base__float__multiply(sums[j * R + q], scale);
                        const uint64_t at = (uint64_t)m->rows[2u * j + 1u] * m->stride + r0 + q;
                        m->acc[at] = nn_base__float__add(m->acc[at], nn_base__float__multiply(answer, nn__silicon__half_to_float(c->weight[m->rows[2u * j]])));
                    }
            }
        }
    }
}
/* ⛳ `SILVANN_CPU_FAST_512=0` (internal) keeps fastGEMMfloat on the 256-bit tile where AVX-512 is installed, to measure one against
 *   the other. */
static inline bool x86_avx2__zzprivate_fast_512_on(void) {
    static int on = -1;
    if (on < 0) {
        on = x86_avx2__zzpackage_wide ? 1 : 0;
    }
    return on == 1;
}
/* Whether a matrix's rows fit the tile: 4, 8 or 16 bits, whole runs of 32 columns, the rows its codes and its scales hold. */
static inline bool x86_avx2__zzprivate_fast_fit(uint64_t d, uint64_t columns, uint64_t rows, uint64_t weights_room, uint64_t scales_room) {
    return (d == 4u || d == 8u || d == 16u) && columns != 0u && columns % 32u == 0u && columns <= X86_AVX2__ZZPRIVATE_GEMM_COLS
        && rows <= weights_room / (columns * d / 8u) && (d == 16u || rows <= scales_room / 2u);
}
/* ⭐ A CALL OF ONE OR MORE MATRICES, `c`'s matrices and weight filled: the pairs' rows of `x` widened once, the scratch every
 *   block needs had on the caller first (a block without it would write nothing), then the chunks on the pool. False where it
 *   cannot be run here, nothing written. */
static inline bool x86_avx2__zzpackage_fast_gemm(x86_avx2__fast_call* c, const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    c->cols = columns; c->over = overflowed; c->units = 0u;
    const bool wide = x86_avx2__zzprivate_fast_512_on();
    const uint64_t R = wide ? X86_AVX2__ZZPRIVATE_FAST_ROWS_512 : X86_AVX2__ZZPRIVATE_FAST_ROWS;
    const uint64_t P = wide ? X86_AVX2__ZZPRIVATE_FAST_PAIRS_512 : X86_AVX2__ZZPRIVATE_FAST_PAIRS;
    const uint64_t S = wide ? X86_AVX2__ZZPRIVATE_FAST_SLICE_512 : X86_AVX2__ZZPRIVATE_FAST_SLICE;
    uint64_t lo = ~0ull, hi = 0u, most = 0u;
    for (uint64_t i = 0u; i < c->count; ++i) {
        c->units += (c->m[i].out_rows + R - 1u) / R;
        if (c->m[i].pairs > most) most = c->m[i].pairs;
        for (uint64_t j = 0u; j < c->m[i].pairs; ++j) {
            const uint64_t r = c->m[i].rows[2u * j];
            if (r < lo) lo = r;
            if (r + 1u > hi) hi = r + 1u;
        }
    }
    if (c->units == 0u || hi == 0u) return true;
    if (most < X86_AVX2__ZZPRIVATE_FAST_FEW) return false;
    if (!x86_avx2__zzpackage_x_room_for((hi - lo) * columns)) return false;
    x86_avx2__zzpackage_start();
    for (uint64_t r = lo; r < hi; ++r)
        for (uint64_t k = 0u; k < columns; k += 8u)
            _mm256_storeu_ps(x86_avx2__zzpackage_xf + (r - lo) * columns + k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(values + r * columns + k))));
    c->xf = x86_avx2__zzpackage_xf; c->x0 = lo;
    const uint64_t groups = (most + P - 1u) / P;
    const uint32_t blocks = x86_avx2__zzpackage_blocks_for(c->units);
    c->room_per = R * S + S + groups * P * R;
    c->room = x86_avx2__zzprivate_fast_scratch(c->room_per * blocks);
    if (c->room == 0) return false;
    x86_avx2__zzpackage_run(blocks, wide ? x86_avx2__zzprivate_fast_rows_512 : x86_avx2__zzprivate_fast_rows, c);
    return true;
}
static inline bool x86_avx2__zzprivate_fast_one(uint32_t D, uint16_t* out, float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count,
                                                uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_fast_fit(D, columns, out_rows, weights_room, scales_room)) return false;
    x86_avx2__fast_call c = {};
    x86_avx2__tqint8_matrix* m = &c.m[0];
    m->codes = weights; m->luts = scales; m->out_rows = out_rows; m->d = D; m->rows = rows; m->pairs = count; m->out = out; m->acc = acc; m->stride = out_rows;
    c.count = 1u; c.weight = weight;
    return x86_avx2__zzpackage_fast_gemm(&c, values, columns, overflowed);
}
static void nn_x86_avx2__matrix__matrix_multiply_fast_tq8_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                     uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                     uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    if (x86_avx2__zzprivate_fast_one(8u, out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, overflowed)) return;
    x86_avx2__zzpackage_arm_say("fastGEMMfloat tq8", "the fit, or few pairs: the exact GEMM", 8u, out_rows, columns);
    nn_x86_avx2__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, 8u, out_rows, columns, overflowed);
}
static void nn_x86_avx2__matrix__matrix_multiply_fast_tq4_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                     uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                     uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    if (x86_avx2__zzprivate_fast_one(4u, out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, overflowed)) return;
    x86_avx2__zzpackage_arm_say("fastGEMMfloat tq4", "the fit, or few pairs: the exact GEMM", 4u, out_rows, columns);
    nn_x86_avx2__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, 4u, out_rows, columns, overflowed);
}
static void nn_x86_avx2__expert__rows_sum_fast_tq8(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                  const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows,
                                                  uint64_t columns) {
    unsigned int unreported = 0u;
    if (x86_avx2__zzprivate_fast_one(8u, 0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, &unreported)) return;
    x86_avx2__zzpackage_arm_say("fastGEMMfloat tq8 onto a sum", "the fit, or few pairs: the exact GEMM", 8u, out_rows, columns);
    nn_x86_avx2__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 8u, out_rows, columns);
}
static void nn_x86_avx2__expert__rows_sum_fast_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                  const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows,
                                                  uint64_t columns) {
    unsigned int unreported = 0u;
    if (x86_avx2__zzprivate_fast_one(4u, 0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, &unreported)) return;
    x86_avx2__zzpackage_arm_say("fastGEMMfloat tq4 onto a sum", "the fit, or few pairs: the exact GEMM", 4u, out_rows, columns);
    nn_x86_avx2__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 4u, out_rows, columns);
}
/* A call's groups at 4 or 8 bits through the tile, each into `out + out_at[i]` at its own stride. */
static inline bool x86_avx2__zzpackage_fast_groups(uint16_t* out, const nn__expert_groups* gate, const uint16_t* values, const uint32_t* rows,
                                                   const uint64_t* stride, uint64_t columns, unsigned int* overflowed) {
    if (gate->count == 0u || gate->count > NN__EXPERT_GROUPS__MAX) return false;
    x86_avx2__fast_call c = {};
    for (uint64_t i = 0u; i < gate->count; ++i) {
        if ((gate->d[i] != 4u && gate->d[i] != 8u) || !x86_avx2__zzprivate_fast_fit(gate->d[i], columns, 0u, ~0ull, ~0ull)) return false;
        x86_avx2__tqint8_matrix* m = &c.m[i];
        m->codes = (const uint8_t*)(uintptr_t)gate->codes[i]; m->luts = (const uint8_t*)(uintptr_t)gate->luts[i]; m->out_rows = gate->out_rows[i];
        m->d = gate->d[i]; m->rows = rows + 2u * gate->pairs_at[i]; m->pairs = gate->pairs[i]; m->out = out + gate->out_at[i];
        m->stride = stride != 0 ? stride[i] : gate->out_rows[i];
    }
    c.count = gate->count;
    return x86_avx2__zzpackage_fast_gemm(&c, values, columns, overflowed);
}
static void nn_x86_avx2__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                                   const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    if (x86_avx2__zzpackage_fast_groups(out, &gate, values, rows, 0, columns, overflowed)) return;
    x86_avx2__zzpackage_arm_say("fastGEMMfloat grouped pairs", "the fit, or few pairs: the exact GEMM", gate.count ? gate.d[0] : 0u, gate.count ? gate.out_rows[0] : 0u, columns);
    bool widths = gate.count != 0u && gate.count <= NN__EXPERT_GROUPS__MAX;
    for (uint64_t i = 0u; widths && i < gate.count; ++i) widths = gate.d[i] == 4u || gate.d[i] == 8u;
    if (widths) nn_x86_avx2__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
    else nn_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
}
static void nn_x86_avx2__matrix__matrix_multiply_fast_fp16_fp16_fp16(uint16_t* out, const uint16_t* a, const uint16_t* b, uint64_t rows, uint64_t columns,
                                                                    uint64_t inner, unsigned int* overflowed) {
    const uint32_t* pairs = x86_avx2__zzpackage_identity_pairs(rows);
    if (pairs != 0 && rows != 0u
     && x86_avx2__zzprivate_fast_one(16u, out, 0, (const uint8_t*)(const void*)b, columns * inner * 2u, 0, 0u, a, pairs, 0, rows, columns, inner, overflowed)) return;
    x86_avx2__zzpackage_arm_say("fastGEMMfloat halves", "the fit, or few pairs: the exact GEMM", 16u, columns, inner);
    if (pairs != 0 && rows != 0u) { nn_x86_avx2__expert__rows(out, (const uint8_t*)(const void*)b, columns * inner * 2u, 0, 0u, a, pairs, rows, 16u, columns, inner, overflowed); return; }
    nn_base__matrix__matrix_multiply_fast_fp16_fp16_fp16(out, a, b, rows, columns, inner, overflowed);
}

#endif /* SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_FAST_CUH */
