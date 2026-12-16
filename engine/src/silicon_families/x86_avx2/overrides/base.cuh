#ifndef SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_BASE_CUH
#define SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_BASE_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include "../primitives/pool.cuh"   /* the threads the rows are spread over */

/* ══ ⭐⭐ x86_base's OVERRIDES — THE ROUTED EXPERTS ON A PROCESSOR WITHOUT AVX2 (NN-252) ═════════════════════════════════
 * ⚖ 2026-12-02 *"we will do another release for 1.14 soon-ish anyway to add the xeon e5 v2 avx support to enable ddr3
 * server setups"*; ⚖ 2026-12-03 *"the point was to make a multiply and then add instead of FMA using the basic avx
 * instruction and the integer addition (which turns on for that path by default)"*. x86_base is x86_avx2's primitives
 * built for x86-64-v2 (▶ ../../x86_base/unit.cuh), and this file is the doors it runs faster than nn's generic bodies —
 * the experts' products, the work a CPU worker does beside a card:
 *  - IN INTEGERS — `nn__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16`, the grouped gemvs' and the expert GEMM's `_int8` doors — on every x86-64-v2
 *    processor, in SSSE3's 128-bit registers: a 4-bit code's int8 level through one `pshufb`, sixteen products a
 *    `pmaddubsw`, their pairs summed by `pmaddwd`, a block's sums by integer adds; then nn's float step a block. The order
 *    is nn's definition's — a block's products summed whole in integers, then `part += dot · scale` block after block —
 *    so each answer is nn's body's, to the bit. The runtime takes this arithmetic by default where the CPU worker is
 *    x86_base (`experts_int8`).
 *  - IN FLOATS — the exact gemvs and the expert GEMM — where the processor has AVX and F16C (the Xeon E5 v2, Ivy Bridge),
 *    in AVX's 256-bit registers: a multiply and then an add where x86_avx2 fuses them, a 4-bit code's level through
 *    SSSE3's `pshufb` as a half widened by F16C. A processor without them (a Pentium, a Celeron) keeps nn's bodies, and
 *    `SILVANN_CPU_AVX=0` keeps them on one that has them. The weighted sum over a chunk's rows (the shared down's
 *    `nn__matrix__matrix_multiply_grouped_sum_tq{8,4}_tqfp16_fp16`) takes the one-input door an input, so each input
 *    is that door's bytes, as nn's contract asks.
 *  - THE ROTATION of a pick's activation between its gate-and-up and its down (`nn__vector__hadamard_rotate`, `_ladder_rows`): x86_avx2's
 *    butterfly in C, its bytes, on every processor x86_base runs on.
 *  - THE HYPER-CONNECTION'S LOGITS over streams of floats (`nn__vector__attention_hyper_connection_logits_fp32`): its two
 *    sums in doubles, as x86_avx2's, in C — on every processor x86_base runs on.
 * Every door falls back to nn's generic body for what it does not cover — another width, columns not whole blocks — as
 * x86_avx2's do: an override can only be faster, never different in what it accepts. */

/* ⛳ THE FLOAT BODIES ASK FOR AVX AND F16C THEMSELVES: the unit is compiled for x86-64-v2, and they are installed only where
 *   the processor answers for both (`x86_avx2__override_base_doors`). */
#define X86_AVX2__ZZPRIVATE_BASE_AVX __attribute__((target("avx,f16c")))
static bool x86_avx2__zzprivate_base_avx = false;   /* the processor has AVX and F16C, and `SILVANN_CPU_AVX` is not `0` */

/* ── the call's own scratch: x quantised or widened, grown as needed, one a calling thread ──────────────────────────────
 * ⛔ AND GIVEN BACK WHEN ITS THREAD ENDS, as x86_avx2's (▶ its `scratch_free`): a key's destructor frees a thread's scratch
 *   as the thread ends. */
static __thread int8_t*  x86_avx2__zzprivate_base_xq = 0;
static __thread int8_t*  x86_avx2__zzprivate_base_xp = 0;     /* `xq` a run of 32 at a time, its even columns then its odd */
static __thread float*   x86_avx2__zzprivate_base_xs = 0;
static __thread float*   x86_avx2__zzprivate_base_xf = 0;
static __thread uint64_t x86_avx2__zzprivate_base_x_room = 0;
static __thread float*   x86_avx2__zzprivate_base_rows = 0;     /* a pool thread's decoded row (the float GEMM) */
static __thread uint64_t x86_avx2__zzprivate_base_rows_n = 0;
static sys_os__key  x86_avx2__zzprivate_base_key;
static sys_os__once x86_avx2__zzprivate_base_once = SYS_OS__ONCE_INIT;
static void x86_avx2__zzprivate_base_free(void* held) {
    (void)held;
    sys_os__memory__aligned_free(x86_avx2__zzprivate_base_xq); sys_os__memory__aligned_free(x86_avx2__zzprivate_base_xs);
    sys_os__memory__aligned_free(x86_avx2__zzprivate_base_xf); sys_os__memory__aligned_free(x86_avx2__zzprivate_base_rows);
    sys_os__memory__aligned_free(x86_avx2__zzprivate_base_xp);
    x86_avx2__zzprivate_base_xp = 0;
    x86_avx2__zzprivate_base_xq = 0; x86_avx2__zzprivate_base_xs = 0; x86_avx2__zzprivate_base_xf = 0;
    x86_avx2__zzprivate_base_x_room = 0; x86_avx2__zzprivate_base_rows = 0; x86_avx2__zzprivate_base_rows_n = 0;
}
static void x86_avx2__zzprivate_base_key_make(void) {
    (void)sys_os__key__make(&x86_avx2__zzprivate_base_key, x86_avx2__zzprivate_base_free);
}
static inline void x86_avx2__zzprivate_base_held(void) {
    sys_os__once__run(&x86_avx2__zzprivate_base_once, x86_avx2__zzprivate_base_key_make);
    sys_os__key__set(x86_avx2__zzprivate_base_key, (void*)1);
}
/* Room for `cols` values of `x`: as int8 with a scale every 32 (the smallest block), and as floats. */
static inline bool x86_avx2__zzprivate_base_x_room_for(uint64_t columns) {
    if (columns <= x86_avx2__zzprivate_base_x_room) return true;
    x86_avx2__zzprivate_base_held();
    sys_os__memory__aligned_free(x86_avx2__zzprivate_base_xq); sys_os__memory__aligned_free(x86_avx2__zzprivate_base_xs);
    sys_os__memory__aligned_free(x86_avx2__zzprivate_base_xf); sys_os__memory__aligned_free(x86_avx2__zzprivate_base_xp);
    x86_avx2__zzprivate_base_xq = (int8_t*)sys_os__memory__aligned(64, ((columns + 63u) / 64u) * 64u);
    x86_avx2__zzprivate_base_xp = (int8_t*)sys_os__memory__aligned(64, ((columns + 63u) / 64u) * 64u);
    x86_avx2__zzprivate_base_xs = (float*)sys_os__memory__aligned(64, ((columns / 32u * 4u + 64u) / 64u) * 64u);
    x86_avx2__zzprivate_base_xf = (float*)sys_os__memory__aligned(64, ((columns * 4u + 63u) / 64u) * 64u);
    x86_avx2__zzprivate_base_x_room = (x86_avx2__zzprivate_base_xq && x86_avx2__zzprivate_base_xs && x86_avx2__zzprivate_base_xf
                                       && x86_avx2__zzprivate_base_xp) ? columns : 0u;
    return x86_avx2__zzprivate_base_x_room != 0u;
}
/* A pool thread's room for a decoded row of `floats`, kept and grown across calls; null when there is none. */
static inline float* x86_avx2__zzprivate_base_rows_scratch(uint64_t floats) {
    if (floats > x86_avx2__zzprivate_base_rows_n) {
        x86_avx2__zzprivate_base_held();
        sys_os__memory__aligned_free(x86_avx2__zzprivate_base_rows);
        x86_avx2__zzprivate_base_rows = (float*)sys_os__memory__aligned(64, ((floats * 4u + 63u) / 64u) * 64u);
        x86_avx2__zzprivate_base_rows_n = x86_avx2__zzprivate_base_rows ? floats : 0u;
    }
    return x86_avx2__zzprivate_base_rows;
}

/* How many blocks to cut a call's rows into: a few a thread, and never none (▶ x86_avx2's `blocks_for`). */
static inline uint32_t x86_avx2__zzprivate_base_blocks_for(uint64_t rows) {
    const uint32_t threads = x86_avx2__zzpackage_threads();
    const uint64_t want = 4ull * (threads > 0u ? threads : 1u);
    return (uint32_t)(rows < want ? rows : want);
}
/* A row's scale, a half in the scales' table. */
static inline float x86_avx2__zzprivate_base_scale(const uint8_t* scales, uint64_t r) {
    return nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2u] | ((uint32_t)scales[r * 2u + 1u] << 8)));
}

/* ══ ⭐⭐ IN INTEGERS ══════════════════════════════════════════════════════════════════════════════════════════════════════
 * nn's definitions (`kernels.cuh`): `x` cut into blocks — 32 for the gemvs, `NN__EXPERT__INT8_BLOCK` (256) for the expert
 * GEMM — each quantised by its largest magnitude (127 to it, half away from zero), the weights as the width's int8 levels,
 * a block's products summed in integers and scaled once, the row's scale and 1/127 last. */

/* Block `x[0..n)` quantised into `q` as nn's definition says, its scale answered; `n` a multiple of 16. In C, a half
 *   widened as the family widens it, the comparison and the rounding nn's own. */
static inline float x86_avx2__zzprivate_base_quantise_c(const uint16_t* values, int8_t* query, uint32_t length) {
    float mx = 0.0f;
    for (uint32_t i = 0u; i < length; ++i) {
        const float v = nn__silicon__half_to_float(values[i]);
        const float a = v < 0.0f ? -v : v;
        if (a > mx) mx = a;
    }
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    for (uint32_t i = 0u; i < length; ++i) {
        const float t = nn__silicon__half_to_float(values[i]) * inv;
        query[i] = (int8_t)(t >= 0.0f ? (int32_t)(t + 0.5f) : -(int32_t)(-t + 0.5f));
    }
    return mx / 127.0f;
}
/* The same, eight halves at a time through F16C: the same products and the same rounding — the magnitude plus a half,
 *   truncated, the sign put back — so the same bytes. The largest magnitude keeps a running maximum over an incoming NaN,
 *   as nn's `a > mx` does. */
static X86_AVX2__ZZPRIVATE_BASE_AVX float x86_avx2__zzprivate_base_quantise_avx(const uint16_t* values, int8_t* query, uint32_t length) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 mx = _mm256_setzero_ps();
    for (uint32_t k = 0; k < length; k += 8u)
        mx = _mm256_max_ps(_mm256_and_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(values + k))), absmask), mx);
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float m = _mm_cvtss_f32(m4), inv = m > 0.0f ? 127.0f / m : 0.0f;
    const __m256 vinv = _mm256_set1_ps(inv), half = _mm256_set1_ps(0.5f);
    for (uint32_t k = 0; k < length; k += 16u) {
        __m128i v[4];
        for (uint32_t i = 0; i < 2u; ++i) {
            const __m256 t = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(values + k + 8u * i))), vinv);
            const __m256i r = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_and_ps(t, absmask), half));
            v[2u * i]      = _mm_sign_epi32(_mm256_castsi256_si128(r), _mm_castps_si128(_mm256_castps256_ps128(t)));
            v[2u * i + 1u] = _mm_sign_epi32(_mm256_extractf128_si256(r, 1), _mm_castps_si128(_mm256_extractf128_ps(t, 1)));
        }
        _mm_storeu_si128((__m128i*)(query + k), _mm_packs_epi16(_mm_packs_epi32(v[0], v[1]), _mm_packs_epi32(v[2], v[3])));
    }
    return m / 127.0f;
}
static inline float x86_avx2__zzprivate_base_quantise(const uint16_t* values, int8_t* query, uint32_t length) {
    return x86_avx2__zzprivate_base_avx ? x86_avx2__zzprivate_base_quantise_avx(values, query, length) : x86_avx2__zzprivate_base_quantise_c(values, query, length);
}
/* `n` values of `x` quantised a block of 32 at a time into the call's scratch, as nn's int8 gemvs say — and each block
 *   split into `xp`, its 16 even columns then its 16 odd, as a 4-bit row's bytes hold their codes (▶ `dot_i8`). */
static inline void x86_avx2__zzprivate_base_quantise_x(const uint16_t* values, uint64_t length) {
    for (uint64_t b = 0; b < length / 32u; ++b) {
        int8_t* q = x86_avx2__zzprivate_base_xq + b * 32u;
        x86_avx2__zzprivate_base_xs[b] = x86_avx2__zzprivate_base_quantise(values + b * 32u, q, 32u);
        const __m128i even = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
        const __m128i a = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)q), even);          /* 0 2 … 14 | 1 3 … 15 */
        const __m128i c = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(q + 16u)), even);  /* 16 18 … 30 | 17 … 31 */
        _mm_storeu_si128((__m128i*)(x86_avx2__zzprivate_base_xp + b * 32u), _mm_unpacklo_epi64(a, c));
        _mm_storeu_si128((__m128i*)(x86_avx2__zzprivate_base_xp + b * 32u + 16u), _mm_unpackhi_epi64(a, c));
    }
}

/* 32 codes of a 4-bit row — 16 bytes, two codes a byte, the low nibble first — as their int8 levels: codes 0 … 15 in
 *   `w[0]`, 16 … 31 in `w[1]`, each through one `pshufb` of the sixteen levels `t8`. */
static inline void x86_avx2__zzprivate_base_levels32(const uint8_t* codes, __m128i t8, __m128i* weight) {
    const __m128i fifteen = _mm_set1_epi8(15);
    const __m128i v = _mm_loadu_si128((const __m128i*)codes);
    const __m128i lo = _mm_and_si128(v, fifteen), hi = _mm_and_si128(_mm_srli_epi16(v, 4), fifteen);
    weight[0] = _mm_shuffle_epi8(t8, _mm_unpacklo_epi8(lo, hi));
    weight[1] = _mm_shuffle_epi8(t8, _mm_unpackhi_epi8(lo, hi));
}
/* Sixteen products of int8 levels `w` (its magnitudes `aw`) with int8 `x`, as four int32 sums: `|w| · sign(x, w)` in
 *   `pmaddubsw` is `w · x`, two products a 16-bit sum — at most 2 · 128 · 127, under its saturation — then `pmaddwd` by
 *   ones makes the pairs 32-bit. Exact. */
static inline __m128i x86_avx2__zzprivate_base_products(__m128i weight, __m128i aw, __m128i values) {
    return _mm_madd_epi16(_mm_maddubs_epi16(aw, _mm_sign_epi8(values, weight)), _mm_set1_epi16(1));
}
static inline int32_t x86_avx2__zzprivate_base_sum4(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}
/* A 4-bit row's product with `x` quantised in blocks of 32 and split (`xp`, ▶ `quantise_x`), before the row's scale: nn's
 *   `part`, block after block. A row's byte holds an even column's code in its low half and the next column's in its high,
 *   so the low halves' levels meet the block's even columns and the high halves' its odd, with no unpacking between: a
 *   block's integers summed in another order, the same sum. */
static inline float x86_avx2__zzprivate_base_dot_i8(const uint8_t* row, const int8_t* xp, const float* xs, uint64_t columns, __m128i t8) {
    const __m128i fifteen = _mm_set1_epi8(15);
    float part = 0.0f;
    for (uint64_t k = 0; k < columns; k += 32u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(row + k / 2u));
        const __m128i we = _mm_shuffle_epi8(t8, _mm_and_si128(v, fifteen));
        const __m128i wo = _mm_shuffle_epi8(t8, _mm_and_si128(_mm_srli_epi16(v, 4), fifteen));
        const __m128i s = _mm_add_epi32(
            x86_avx2__zzprivate_base_products(we, _mm_abs_epi8(we), _mm_loadu_si128((const __m128i*)(xp + k))),
            x86_avx2__zzprivate_base_products(wo, _mm_abs_epi8(wo), _mm_loadu_si128((const __m128i*)(xp + k + 16u))));
        part += (float)x86_avx2__zzprivate_base_sum4(s) * xs[k / 32u];
    }
    return part;
}
static inline __m128i x86_avx2__zzprivate_base_t8(void) {
    return _mm_loadu_si128((const __m128i*)nn_base__turboquant__levels_int8(4u));
}

/* ── the int8 gemvs ─────────────────────────────────────────────────────────────────────────────────────────────────── */
typedef struct x86_avx2__base_i8_call {
    uint16_t* out; const uint8_t* weights; const uint8_t* luts; uint64_t rows, cols;   /* one matrix */
    nn__matrix_groups g;                                                          /* several */
    const int8_t* xq; const float* xs;   /* x quantised, each block of 32 split (▶ `quantise_x`), and its scales */
    const uint16_t* w; const uint16_t* residual; unsigned int* over;
    float* products;               /* A's products apart: each pick's into its slot (nn's products door), not summed */
} x86_avx2__base_i8_call;

static void x86_avx2__zzprivate_base_gemv_i8(void* a) {
    const x86_avx2__base_i8_call* c = (const x86_avx2__base_i8_call*)a;
    const __m128i t8 = x86_avx2__zzprivate_base_t8();
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    for (uint64_t r = c->rows * b / n; r < c->rows * (b + 1u) / n; ++r) {
        const float part = x86_avx2__zzprivate_base_dot_i8(c->weights + r * (c->cols / 2u), c->xq, c->xs, c->cols, t8);
        c->out[r] = nn_base__half__from_float(part * x86_avx2__zzprivate_base_scale(c->luts, r) / 127.0f, c->over);
    }
}
/* every group's rows, one `x`: the flat row range of this block */
static void x86_avx2__zzprivate_base_groups_i8(void* a) {
    const x86_avx2__base_i8_call* c = (const x86_avx2__base_i8_call*)a;
    const __m128i t8 = x86_avx2__zzprivate_base_t8();
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->rows * b / n, t1 = c->rows * (b + 1u) / n;
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ++t) {
        while (t >= base + c->g.rows[i]) { base += c->g.rows[i]; ++i; }
        const uint64_t r = t - base;
        const float part = x86_avx2__zzprivate_base_dot_i8((const uint8_t*)(uintptr_t)c->g.codes[i] + r * (c->cols / 2u), c->xq, c->xs,
                                                           c->cols, t8);
        c->out[c->g.out_at[i] + r] = nn_base__half__from_float(
            part * x86_avx2__zzprivate_base_scale((const uint8_t*)(uintptr_t)c->g.luts[i], r) / 127.0f, c->over);
    }
}
/* every group's row `r`, each over its own `x`, weighted onto the residual in the groups' order */
static void x86_avx2__zzprivate_base_groups_sum_i8(void* a) {
    const x86_avx2__base_i8_call* c = (const x86_avx2__base_i8_call*)a;
    const __m128i t8 = x86_avx2__zzprivate_base_t8();
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    for (uint64_t r = c->rows * b / n; r < c->rows * (b + 1u) / n; ++r) {
        float part = 0.0f;
        for (uint64_t i = 0u; i < c->g.count; ++i) {
            const float mine = x86_avx2__zzprivate_base_dot_i8((const uint8_t*)(uintptr_t)c->g.codes[i] + r * (c->cols / 2u),
                                                               c->xq + i * c->cols, c->xs + i * (c->cols / 32u), c->cols, t8);
            part += mine * x86_avx2__zzprivate_base_scale((const uint8_t*)(uintptr_t)c->g.luts[i], r) / 127.0f
                  * nn__silicon__half_to_float(c->w[c->g.out_at[i]]);
        }
        c->out[r] = nn_base__half__from_float(nn__silicon__half_to_float(c->residual[r]) + part, c->over);
    }
}
static inline bool x86_avx2__zzprivate_base_groups_i8_fit(const nn__matrix_groups* gate, uint64_t columns) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % 32u != 0u) return false;
    for (uint64_t i = 0u; i < gate->count; ++i) if (gate->d[i] != 4u || gate->rows[i] == 0u) return false;
    return true;
}
static void nn_x86_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                              uint64_t scales_room, const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t columns,
                                              unsigned int* overflowed) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(bits, columns);
    const bool fits = bits == 4u && columns != 0u && columns % 32u == 0u && row_bytes == columns / 2u
                   && rows <= weights_room / row_bytes && rows <= scales_room / 2u && x86_avx2__zzprivate_base_x_room_for(columns);
    if (!fits) { nn_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed); return; }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_base_quantise_x(values, columns);
    x86_avx2__base_i8_call c = {};
    c.out = out; c.weights = weights; c.luts = scales; c.rows = rows; c.cols = columns;
    c.xq = x86_avx2__zzprivate_base_xp; c.xs = x86_avx2__zzprivate_base_xs; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(rows), x86_avx2__zzprivate_base_gemv_i8, &c);
}
static void nn_x86_base__vector__matrix_multiply_vector_grouped_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                     unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_base_groups_i8_fit(&gate, columns) || !x86_avx2__zzprivate_base_x_room_for(columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_int8_tq_tqfp16_fp16(out, gate, values, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_base_quantise_x(values, columns);
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    x86_avx2__base_i8_call c = {};
    c.out = out; c.g = gate; c.rows = total; c.cols = columns;
    c.xq = x86_avx2__zzprivate_base_xp; c.xs = x86_avx2__zzprivate_base_xs; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(total), x86_avx2__zzprivate_base_groups_i8, &c);
}
static void nn_x86_base__vector__matrix_multiply_vector_grouped_sum_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                         const uint16_t* residual, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_base_groups_i8_fit(&gate, columns) || !x86_avx2__zzprivate_base_x_room_for(gate.count * columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_base_quantise_x(values, gate.count * columns);
    x86_avx2__base_i8_call c = {};
    c.out = out; c.g = gate; c.rows = rows; c.cols = columns; c.w = weight; c.residual = residual;
    c.xq = x86_avx2__zzprivate_base_xp; c.xs = x86_avx2__zzprivate_base_xs; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(rows), x86_avx2__zzprivate_base_groups_sum_i8, &c);
}

/* ── THE GROUPED GEMVS IN int8 WITH ONE SCALE A VECTOR — nn's A doors (`…_int8_tq4_…`) (NN-272's variant A, a prototype), SSSE3:
 *   each vector quantised once a call by nn's arithmetic (eight at a time through F16C where the processor has it, else nn's
 *   own functions) and split as `quantise_x` splits a block; a row's products `pmaddubsw` then `pmaddwd` into int32s, the row
 *   whole before a float — nn's integer, and its answer nn's function of it. */
static X86_AVX2__ZZPRIVATE_BASE_AVX void x86_avx2__zzprivate_base_quantise_vector_avx(const uint16_t* values, int8_t* query, uint64_t length, float inverse) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 vinv = _mm256_set1_ps(inverse), half = _mm256_set1_ps(0.5f);
    for (uint64_t k = 0; k < length; k += 16u) {
        __m128i v[4];
        for (uint32_t i = 0; i < 2u; ++i) {
            const __m256 t = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(values + k + 8u * i))), vinv);
            const __m256i r = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_and_ps(t, absmask), half));
            const __m256 s = _mm256_or_ps(t, _mm256_set1_ps(1.0f));      /* t's sign, never zero */
            v[2u * i]      = _mm_sign_epi32(_mm256_castsi256_si128(r), _mm_castps_si128(_mm256_castps256_ps128(s)));
            v[2u * i + 1u] = _mm_sign_epi32(_mm256_extractf128_si256(r, 1), _mm_castps_si128(_mm256_extractf128_ps(s, 1)));
        }
        _mm_storeu_si128((__m128i*)(query + k), _mm_packs_epi16(_mm_packs_epi32(v[0], v[1]), _mm_packs_epi32(v[2], v[3])));
    }
}
static inline void x86_avx2__zzprivate_base_quantise_vectors(const uint16_t* values, uint64_t n, uint64_t columns) {
    const __m128i even = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (uint64_t i = 0u; i < n; ++i) {
        const uint16_t* v = values + i * columns;
        uint32_t largest = 0u;
        for (uint64_t c = 0u; c < columns; ++c) {
            const uint32_t m = (uint32_t)v[c] & 0x7FFFu;
            if (m > largest && m < 0x7C00u) largest = m;
        }
        const float m = nn_base__expert__int8_vector_largest(largest), inverse = nn_base__expert__int8_vector_inverse(m);
        x86_avx2__zzprivate_base_xs[i] = m;
        int8_t* q = x86_avx2__zzprivate_base_xq + i * columns;
        if (x86_avx2__zzprivate_base_avx) x86_avx2__zzprivate_base_quantise_vector_avx(v, q, columns, inverse);
        else for (uint64_t c = 0u; c < columns; ++c) q[c] = (int8_t)nn_base__expert__int8_vector_quantise(v[c], inverse);
        for (uint64_t b = 0; b < columns / 32u; ++b) {                     /* each block of 32 split: its even columns, its odd */
            const __m128i a = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(q + b * 32u)), even);
            const __m128i c = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(q + b * 32u + 16u)), even);
            _mm_storeu_si128((__m128i*)(x86_avx2__zzprivate_base_xp + i * columns + b * 32u), _mm_unpacklo_epi64(a, c));
            _mm_storeu_si128((__m128i*)(x86_avx2__zzprivate_base_xp + i * columns + b * 32u + 16u), _mm_unpackhi_epi64(a, c));
        }
    }
}
static inline int32_t x86_avx2__zzprivate_base_dot_i8_vector(const uint8_t* row, const int8_t* xp, uint64_t columns, __m128i t8) {
    const __m128i fifteen = _mm_set1_epi8(15);
    __m128i acc = _mm_setzero_si128();
    for (uint64_t k = 0; k < columns; k += 32u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(row + k / 2u));
        const __m128i we = _mm_shuffle_epi8(t8, _mm_and_si128(v, fifteen));
        const __m128i wo = _mm_shuffle_epi8(t8, _mm_and_si128(_mm_srli_epi16(v, 4), fifteen));
        acc = _mm_add_epi32(acc, _mm_add_epi32(
            x86_avx2__zzprivate_base_products(we, _mm_abs_epi8(we), _mm_loadu_si128((const __m128i*)(xp + k))),
            x86_avx2__zzprivate_base_products(wo, _mm_abs_epi8(wo), _mm_loadu_si128((const __m128i*)(xp + k + 16u)))));
    }
    return x86_avx2__zzprivate_base_sum4(acc);
}
static void x86_avx2__zzprivate_base_groups_i8v(void* a) {
    const x86_avx2__base_i8_call* c = (const x86_avx2__base_i8_call*)a;
    const __m128i t8 = x86_avx2__zzprivate_base_t8();
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->rows * b / n, t1 = c->rows * (b + 1u) / n;
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ++t) {
        while (t >= base + c->g.rows[i]) { base += c->g.rows[i]; ++i; }
        const uint64_t r = t - base;
        const int32_t sum = x86_avx2__zzprivate_base_dot_i8_vector((const uint8_t*)(uintptr_t)c->g.codes[i] + r * (c->cols / 2u), c->xq, c->cols, t8);
        const uint8_t* lut = (const uint8_t*)(uintptr_t)c->g.luts[i];
        c->out[c->g.out_at[i] + r] = nn_base__half__from_float(
            nn_base__expert__int8_vector_value(sum, c->xs[0], (uint16_t)((uint32_t)lut[2u * r] | ((uint32_t)lut[2u * r + 1u] << 8))), c->over);
    }
}
static void x86_avx2__zzprivate_base_groups_sum_i8v(void* a) {
    const x86_avx2__base_i8_call* c = (const x86_avx2__base_i8_call*)a;
    const __m128i t8 = x86_avx2__zzprivate_base_t8();
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    for (uint64_t r = c->rows * b / n; r < c->rows * (b + 1u) / n; ++r) {
        float acc = 0.0f;
        for (uint64_t i = 0u; i < c->g.count; ++i) {
            const int32_t sum = x86_avx2__zzprivate_base_dot_i8_vector((const uint8_t*)(uintptr_t)c->g.codes[i] + r * (c->cols / 2u),
                                                                       c->xq + i * c->cols, c->cols, t8);
            const uint8_t* lut = (const uint8_t*)(uintptr_t)c->g.luts[i];
            const float v = nn_base__expert__int8_vector_value(sum, c->xs[i], (uint16_t)((uint32_t)lut[2u * r] | ((uint32_t)lut[2u * r + 1u] << 8)));
            const float product = nn_base__float__multiply(v, nn__silicon__half_to_float(c->w[c->g.out_at[i]]));
            if (c->products != 0) c->products[c->g.out_at[i] * c->rows + r] = product;
            else acc = nn_base__float__add(acc, product);
        }
        if (c->products == 0) c->out[r] = nn_base__half__from_float(nn__silicon__half_to_float(c->residual[r]) + acc, c->over);
    }
}
static void nn_x86_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                       uint64_t columns, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_base_groups_i8_fit(&gate, columns) || !x86_avx2__zzprivate_base_x_room_for(columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(out, gate, values, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_base_quantise_vectors(values, 1u, columns);
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    x86_avx2__base_i8_call c = {};
    c.out = out; c.g = gate; c.rows = total; c.cols = columns;
    c.xq = x86_avx2__zzprivate_base_xp; c.xs = x86_avx2__zzprivate_base_xs; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(total), x86_avx2__zzprivate_base_groups_i8v, &c);
}
static void nn_x86_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                           const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                                           uint64_t columns, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_base_groups_i8_fit(&gate, columns) || !x86_avx2__zzprivate_base_x_room_for(gate.count * columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_base_quantise_vectors(values, gate.count, columns);
    x86_avx2__base_i8_call c = {};
    c.out = out; c.g = gate; c.rows = rows; c.cols = columns; c.w = weight; c.residual = residual;
    c.xq = x86_avx2__zzprivate_base_xp; c.xs = x86_avx2__zzprivate_base_xs; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(rows), x86_avx2__zzprivate_base_groups_sum_i8v, &c);
}
static void nn_x86_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(float* products, nn__matrix_groups gate, const uint16_t* values,
                                                                                                const uint16_t* weight, uint64_t rows, uint64_t columns) {
    if (!x86_avx2__zzprivate_base_groups_i8_fit(&gate, columns) || !x86_avx2__zzprivate_base_x_room_for(gate.count * columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(products, gate, values, weight, rows, columns); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_base_quantise_vectors(values, gate.count, columns);
    x86_avx2__base_i8_call c = {};
    c.products = products; c.g = gate; c.rows = rows; c.cols = columns; c.w = weight;
    c.xq = x86_avx2__zzprivate_base_xp; c.xs = x86_avx2__zzprivate_base_xs;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(rows), x86_avx2__zzprivate_base_groups_sum_i8v, &c);
}

/* ── the expert-major GEMM in integers: nn's `nn__matrix__matrix_multiply_grouped_pairs_int8_tq_tqfp16_fp16` / `nn__expert__rows_sum_int8` ─────────────────────────────
 * Each named row of `x` quantised once a call, a block of 256 at a time, on the pool; a matrix row's 4-bit codes to their
 * int8 levels once, onto the stack; then its pairs four at a time, each chunk of sixteen levels and their magnitudes
 * loaded once for the four. */
typedef struct x86_avx2__base_gemm_i8_call {
    const uint16_t* x; int8_t* xq; float* xs; uint64_t cols, x0, nx;                  /* rows x0 … x0 + nx of x, quantised */
    uint16_t* out; float* acc; const uint8_t* weights; const uint8_t* luts; const uint32_t* rows; const uint16_t* w;
    uint64_t count, out_rows;                                                          /* one matrix */
    nn__expert_groups g; uint64_t total;                                              /* several */
    unsigned int* over;
} x86_avx2__base_gemm_i8_call;

static void x86_avx2__zzprivate_base_quantise_rows(void* a) {
    const x86_avx2__base_gemm_i8_call* c = (const x86_avx2__base_gemm_i8_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), per = c->cols / NN__EXPERT__INT8_BLOCK;
    for (uint64_t r = c->nx * b / n; r < c->nx * (b + 1u) / n; ++r)
        for (uint64_t k = 0; k < per; ++k)
            c->xs[r * per + k] = x86_avx2__zzprivate_base_quantise(c->x + (c->x0 + r) * c->cols + k * NN__EXPERT__INT8_BLOCK,
                                                                   c->xq + r * c->cols + k * NN__EXPERT__INT8_BLOCK,
                                                                   NN__EXPERT__INT8_BLOCK);
}
/* One matrix row against its pairs: the row's levels decoded once, then the pairs four at a time, each pair's sum nn's
 *   `part` — a block's integers summed whole, then `part += dot · scale` block after block — times the row's scale over
 *   127, rounded into `out` or weighted into `acc`. */
static inline void x86_avx2__zzprivate_base_row_pairs_i8(const uint8_t* row, float scale, const x86_avx2__base_gemm_i8_call* c,
                                                         const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows,
                                                         uint64_t r, uint16_t* out, float* acc, __m128i t8) {
    const uint64_t cols = c->cols, per = cols / NN__EXPERT__INT8_BLOCK;
    int8_t w8[cols] __attribute__((aligned(16)));
    for (uint64_t k = 0; k < cols; k += 32u) {
        __m128i lv[2];
        x86_avx2__zzprivate_base_levels32(row + k / 2u, t8, lv);
        _mm_store_si128((__m128i*)(w8 + k), lv[0]);
        _mm_store_si128((__m128i*)(w8 + k + 16u), lv[1]);
    }
    for (uint64_t j = 0; j < count; j += 4u) {
        const uint64_t n = count - j < 4u ? count - j : 4u;
        const int8_t* xr[4];
        const float* sr[4];
        for (uint64_t q = 0; q < 4u; ++q) {
            const uint64_t xrow = (uint64_t)rows[2u * (j + (q < n ? q : 0u))] - c->x0;
            xr[q] = c->xq + xrow * cols; sr[q] = c->xs + xrow * per;
        }
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint64_t B = 0; B < per; ++B) {
            __m128i s[4] = {_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128()};
            for (uint64_t k = B * NN__EXPERT__INT8_BLOCK; k < (B + 1u) * NN__EXPERT__INT8_BLOCK; k += 16u) {
                const __m128i wv = _mm_load_si128((const __m128i*)(w8 + k)), aw = _mm_abs_epi8(wv);
                for (uint64_t q = 0; q < n; ++q)
                    s[q] = _mm_add_epi32(s[q], x86_avx2__zzprivate_base_products(wv, aw, _mm_loadu_si128((const __m128i*)(xr[q] + k))));
            }
            for (uint64_t q = 0; q < n; ++q) part[q] += (float)x86_avx2__zzprivate_base_sum4(s[q]) * sr[q][B];
        }
        for (uint64_t q = 0; q < n; ++q) {
            const float v = part[q] * scale / 127.0f;
            const uint64_t at = (uint64_t)rows[2u * (j + q) + 1u] * out_rows + r;
            if (out) out[at] = nn_base__half__from_float(v, c->over);
            else acc[at] += v * nn__silicon__half_to_float(weight[rows[2u * (j + q)]]);
        }
    }
}
static void x86_avx2__zzprivate_base_expert_rows_i8(void* a) {
    const x86_avx2__base_gemm_i8_call* c = (const x86_avx2__base_gemm_i8_call*)a;
    const __m128i t8 = x86_avx2__zzprivate_base_t8();
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), row_bytes = c->cols / 2u;
    for (uint64_t r = c->out_rows * b / n; r < c->out_rows * (b + 1u) / n; ++r)
        x86_avx2__zzprivate_base_row_pairs_i8(c->weights + r * row_bytes, x86_avx2__zzprivate_base_scale(c->luts, r), c, c->rows, c->w,
                                              c->count, c->out_rows, r, c->out, c->acc, t8);
}
static void x86_avx2__zzprivate_base_expert_groups_i8(void* a) {
    const x86_avx2__base_gemm_i8_call* c = (const x86_avx2__base_gemm_i8_call*)a;
    const __m128i t8 = x86_avx2__zzprivate_base_t8();
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ++t) {
        while (t >= base + c->g.out_rows[i]) { base += c->g.out_rows[i]; ++i; }
        const uint64_t r = t - base;
        x86_avx2__zzprivate_base_row_pairs_i8((const uint8_t*)(uintptr_t)c->g.codes[i] + r * (c->cols / 2u),
                                              x86_avx2__zzprivate_base_scale((const uint8_t*)(uintptr_t)c->g.luts[i], r), c,
                                              c->rows + 2u * c->g.pairs_at[i], 0, c->g.pairs[i], c->g.out_rows[i], r,
                                              c->out + c->g.out_at[i], 0, t8);
    }
}
/* The rows of `x` the pairs name — the run from the lowest to the highest — quantised once, on the pool. False when there
 *   is no room for them. */
static inline bool x86_avx2__zzprivate_base_quantise_pairs(x86_avx2__base_gemm_i8_call* c, const uint16_t* values, const uint32_t* rows,
                                                           uint64_t pairs, uint64_t columns) {
    uint64_t lo = ~0ull, hi = 0u;
    for (uint64_t j = 0; j < pairs; ++j) {
        if ((uint64_t)rows[2u * j] < lo) lo = rows[2u * j];
        if ((uint64_t)rows[2u * j] + 1u > hi) hi = (uint64_t)rows[2u * j] + 1u;
    }
    if (pairs == 0u || !x86_avx2__zzprivate_base_x_room_for((hi - lo) * columns)) return false;
    c->x = values; c->xq = x86_avx2__zzprivate_base_xq; c->xs = x86_avx2__zzprivate_base_xs; c->cols = columns; c->x0 = lo; c->nx = hi - lo;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(c->nx), x86_avx2__zzprivate_base_quantise_rows, c);
    return true;
}
/* ⛳ A ROW OF LEVELS ON THE STACK AT THE ROW'S OWN WIDTH, as x86_avx2's int8 GEMM has it: at most 32,768 bytes. */
#define X86_AVX2__ZZPRIVATE_BASE_GEMM_COLS 32768u
static inline bool x86_avx2__zzprivate_base_gemm_i8_fit(uint64_t d, uint64_t columns) {
    return d == 4u && columns != 0u && columns % NN__EXPERT__INT8_BLOCK == 0u && columns <= X86_AVX2__ZZPRIVATE_BASE_GEMM_COLS;
}
static void nn_x86_base__expert__rows_sum_int8(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                         uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                         uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns) {
    x86_avx2__base_gemm_i8_call c = {};
    if (!x86_avx2__zzprivate_base_gemm_i8_fit(d, columns) || count == 0u || out_rows > weights_room / (columns / 2u) || out_rows > scales_room / 2u) {
        nn_base__expert__rows_sum_int8(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns); return;
    }
    x86_avx2__zzpackage_start();
    if (!x86_avx2__zzprivate_base_quantise_pairs(&c, values, rows, count, columns)) {
        nn_base__expert__rows_sum_int8(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns); return;
    }
    c.acc = acc; c.weights = weights; c.luts = scales; c.rows = rows; c.w = weight; c.count = count; c.out_rows = out_rows;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(out_rows), x86_avx2__zzprivate_base_expert_rows_i8, &c);
}
static void nn_x86_base__matrix__matrix_multiply_grouped_pairs_int8_tq_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows,
                                                       uint64_t columns, unsigned int* overflowed) {
    bool fit = gate.count != 0u && gate.count <= NN__EXPERT_GROUPS__MAX;
    uint64_t total = 0u, last = 0u;
    for (uint64_t i = 0u; fit && i < gate.count; ++i) {
        fit = x86_avx2__zzprivate_base_gemm_i8_fit(gate.d[i], columns) && gate.out_rows[i] != 0u;
        total += gate.out_rows[i];
        if (gate.pairs_at[i] + gate.pairs[i] > last) last = gate.pairs_at[i] + gate.pairs[i];
    }
    x86_avx2__base_gemm_i8_call c = {};
    if (fit) x86_avx2__zzpackage_start();
    if (!fit || !x86_avx2__zzprivate_base_quantise_pairs(&c, values, rows, last, columns)) {
        nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed); return;
    }
    c.out = out; c.rows = rows; c.g = gate; c.total = total; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(total), x86_avx2__zzprivate_base_expert_groups_i8, &c);
}

/* ── THE EXPERT-MAJOR GEMM IN int8 WITH ONE SCALE A VECTOR, SSSE3 — nn's A GEMM doors (`…_int8_tq4_…`) (NN-272's A, ▶
 *   src/docs/design/pending/integer_experts.md): each row of `x` the pairs name quantised once by its own largest (nn's
 *   functions — eight at a time through F16C where the processor has it), a matrix row's codes turned into int8 levels
 *   once for its pairs, each pair's products `pmaddubsw` then `pmaddwd` into int32s over the whole row, and nn's float step
 *   of that integer — a row the GEMV's bits. */
static void x86_avx2__zzprivate_base_quantise_rows_vector(void* a) {
    const x86_avx2__base_gemm_i8_call* c = (const x86_avx2__base_gemm_i8_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    for (uint64_t r = c->nx * b / n; r < c->nx * (b + 1u) / n; ++r) {
        const uint16_t* v = c->x + (c->x0 + r) * c->cols;
        int8_t* q = c->xq + r * c->cols;
        uint32_t largest = 0u;
        for (uint64_t k = 0u; k < c->cols; ++k) {
            const uint32_t m = (uint32_t)v[k] & 0x7FFFu;
            if (m > largest && m < 0x7C00u) largest = m;              /* infinities and NaNs are not a scale */
        }
        const float m = nn_base__expert__int8_vector_largest(largest), inverse = nn_base__expert__int8_vector_inverse(m);
        c->xs[r] = m;
        if (x86_avx2__zzprivate_base_avx) x86_avx2__zzprivate_base_quantise_vector_avx(v, q, c->cols, inverse);
        else for (uint64_t k = 0u; k < c->cols; ++k) q[k] = (int8_t)nn_base__expert__int8_vector_quantise(v[k], inverse);
    }
}
/* One matrix row against its pairs: its codes to int8 levels once, then the pairs four at a time, each its integer whole. */
static inline void x86_avx2__zzprivate_base_row_pairs_i8v(const uint8_t* row, uint16_t row_scale, const x86_avx2__base_gemm_i8_call* c,
                                                          const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows,
                                                          uint64_t r, uint16_t* out, float* acc, __m128i t8) {
    const uint64_t cols = c->cols;
    int8_t w8[cols] __attribute__((aligned(16)));
    for (uint64_t k = 0; k < cols; k += 32u) {
        __m128i lv[2];
        x86_avx2__zzprivate_base_levels32(row + k / 2u, t8, lv);
        _mm_store_si128((__m128i*)(w8 + k), lv[0]);
        _mm_store_si128((__m128i*)(w8 + k + 16u), lv[1]);
    }
    for (uint64_t j = 0; j < count; j += 4u) {
        const uint64_t n = count - j < 4u ? count - j : 4u;
        const int8_t* xr[4];
        float m[4];
        for (uint64_t q = 0; q < 4u; ++q) {
            const uint64_t xrow = (uint64_t)rows[2u * (j + (q < n ? q : 0u))] - c->x0;
            xr[q] = c->xq + xrow * cols; m[q] = c->xs[xrow];
        }
        __m128i s[4] = {_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128()};
        for (uint64_t k = 0; k < cols; k += 16u) {
            const __m128i wv = _mm_load_si128((const __m128i*)(w8 + k)), aw = _mm_abs_epi8(wv);
            for (uint64_t q = 0; q < n; ++q)
                s[q] = _mm_add_epi32(s[q], x86_avx2__zzprivate_base_products(wv, aw, _mm_loadu_si128((const __m128i*)(xr[q] + k))));
        }
        for (uint64_t q = 0; q < n; ++q) {
            const float v = nn_base__expert__int8_vector_value(x86_avx2__zzprivate_base_sum4(s[q]), m[q], row_scale);
            const uint64_t at = (uint64_t)rows[2u * (j + q) + 1u] * out_rows + r;
            if (out) out[at] = nn_base__half__from_float(v, c->over);
            else acc[at] = nn_base__float__add(acc[at], nn_base__float__multiply(v, nn__silicon__half_to_float(weight[rows[2u * (j + q)]])));
        }
    }
}
static inline uint16_t x86_avx2__zzprivate_base_scale_bits(const uint8_t* luts, uint64_t r) {
    return (uint16_t)((uint32_t)luts[2u * r] | ((uint32_t)luts[2u * r + 1u] << 8));
}
static void x86_avx2__zzprivate_base_expert_rows_i8v(void* a) {
    const x86_avx2__base_gemm_i8_call* c = (const x86_avx2__base_gemm_i8_call*)a;
    const __m128i t8 = x86_avx2__zzprivate_base_t8();
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), row_bytes = c->cols / 2u;
    for (uint64_t r = c->out_rows * b / n; r < c->out_rows * (b + 1u) / n; ++r)
        x86_avx2__zzprivate_base_row_pairs_i8v(c->weights + r * row_bytes, x86_avx2__zzprivate_base_scale_bits(c->luts, r), c, c->rows, c->w,
                                               c->count, c->out_rows, r, 0, c->acc, t8);
}
static void x86_avx2__zzprivate_base_expert_groups_i8v(void* a) {
    const x86_avx2__base_gemm_i8_call* c = (const x86_avx2__base_gemm_i8_call*)a;
    const __m128i t8 = x86_avx2__zzprivate_base_t8();
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ++t) {
        while (t >= base + c->g.out_rows[i]) { base += c->g.out_rows[i]; ++i; }
        const uint64_t r = t - base;
        x86_avx2__zzprivate_base_row_pairs_i8v((const uint8_t*)(uintptr_t)c->g.codes[i] + r * (c->cols / 2u),
                                               x86_avx2__zzprivate_base_scale_bits((const uint8_t*)(uintptr_t)c->g.luts[i], r), c,
                                               c->rows + 2u * c->g.pairs_at[i], 0, c->g.pairs[i], c->g.out_rows[i], r, c->out + c->g.out_at[i], 0, t8);
    }
}
static inline bool x86_avx2__zzprivate_base_quantise_pairs_vector(x86_avx2__base_gemm_i8_call* c, const uint16_t* values, const uint32_t* rows,
                                                                  uint64_t pairs, uint64_t columns) {
    uint64_t lo = ~0ull, hi = 0u;
    for (uint64_t j = 0; j < pairs; ++j) {
        if ((uint64_t)rows[2u * j] < lo) lo = rows[2u * j];
        if ((uint64_t)rows[2u * j] + 1u > hi) hi = (uint64_t)rows[2u * j] + 1u;
    }
    if (pairs == 0u || !x86_avx2__zzprivate_base_x_room_for((hi - lo) * columns)) return false;
    c->x = values; c->xq = x86_avx2__zzprivate_base_xq; c->xs = x86_avx2__zzprivate_base_xs; c->cols = columns; c->x0 = lo; c->nx = hi - lo;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(c->nx), x86_avx2__zzprivate_base_quantise_rows_vector, c);
    return true;
}
static inline bool x86_avx2__zzprivate_base_gemm_i8v_fit(uint64_t d, uint64_t columns) {
    return d == 4u && columns != 0u && columns % 32u == 0u && columns <= X86_AVX2__ZZPRIVATE_BASE_GEMM_COLS;
}
static void nn_x86_base__expert__rows_sum_int8_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                      uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                      uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns) {
    x86_avx2__base_gemm_i8_call c = {};
    if (!x86_avx2__zzprivate_base_gemm_i8v_fit(d, columns) || count == 0u || out_rows > weights_room / (columns / 2u) || out_rows > scales_room / 2u) {
        nn_base__expert__rows_sum_int8_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns); return;
    }
    x86_avx2__zzpackage_start();
    if (!x86_avx2__zzprivate_base_quantise_pairs_vector(&c, values, rows, count, columns)) {
        nn_base__expert__rows_sum_int8_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns); return;
    }
    c.acc = acc; c.weights = weights; c.luts = scales; c.rows = rows; c.w = weight; c.count = count; c.out_rows = out_rows;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(out_rows), x86_avx2__zzprivate_base_expert_rows_i8v, &c);
}
static void nn_x86_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                                      const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    bool fit = gate.count != 0u && gate.count <= NN__EXPERT_GROUPS__MAX;
    uint64_t total = 0u, last = 0u;
    for (uint64_t i = 0u; fit && i < gate.count; ++i) {
        fit = x86_avx2__zzprivate_base_gemm_i8v_fit(gate.d[i], columns) && gate.out_rows[i] != 0u;
        total += gate.out_rows[i];
        if (gate.pairs_at[i] + gate.pairs[i] > last) last = gate.pairs_at[i] + gate.pairs[i];
    }
    x86_avx2__base_gemm_i8_call c = {};
    if (fit) x86_avx2__zzpackage_start();
    if (!fit || !x86_avx2__zzprivate_base_quantise_pairs_vector(&c, values, rows, last, columns)) {
        nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16(out, gate, values, rows, columns, overflowed); return;
    }
    c.out = out; c.rows = rows; c.g = gate; c.total = total; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(total), x86_avx2__zzprivate_base_expert_groups_i8v, &c);
}

/* ══ ⭐⭐ IN FLOATS — AVX's 256-bit registers, a multiply and then an add ═══════════════════════════════════════════════════
 * x86_avx2's exact bodies with FMA split into its two steps and AVX2's 256-bit integer steps in SSSE3's 128: the levels of
 * 32 codes as halves through four `pshufb` (a half's low bytes and its high), widened by F16C, each product added into one
 * of four running sums, the sums folded as x86_avx2 folds them. The answers are within the bench's tolerance of nn's
 * bodies, as x86_avx2's are, not their bytes: a multiply then an add rounds twice where FMA rounds once. */
static float x86_avx2__zzprivate_base_levels8[256];   /* the 8-bit levels as floats, read a code at a time (AVX has no gather) */

static X86_AVX2__ZZPRIVATE_BASE_AVX inline float x86_avx2__zzprivate_base_hsum(__m256 a) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    r = _mm_hadd_ps(r, r); r = _mm_hadd_ps(r, r);
    return _mm_cvtss_f32(r);
}
/* The 4-bit levels as halves, their low bytes in `tlo` and their high in `thi`, for `pshufb`. */
static inline void x86_avx2__zzprivate_base_tables4(__m128i* tlo, __m128i* thi) {
    const uint16_t* lev = nn_base__turboquant__levels(4u);
    uint8_t lo_b[16], hi_b[16];
    for (int i = 0; i < 16; ++i) { lo_b[i] = (uint8_t)lev[i]; hi_b[i] = (uint8_t)(lev[i] >> 8); }
    *tlo = _mm_loadu_si128((const __m128i*)lo_b);
    *thi = _mm_loadu_si128((const __m128i*)hi_b);
}
/* 32 codes of a 4-bit row as 32 floats, eight at a time: `f[0]` codes 0 … 7, `f[1]` 8 … 15, `f[2]` 16 … 23, `f[3]` 24 … 31. */
static X86_AVX2__ZZPRIVATE_BASE_AVX inline void x86_avx2__zzprivate_base_floats32(const uint8_t* codes, __m128i tlo, __m128i thi, __m256* f) {
    const __m128i fifteen = _mm_set1_epi8(15);
    const __m128i v = _mm_loadu_si128((const __m128i*)codes);
    const __m128i lo = _mm_and_si128(v, fifteen), hi = _mm_and_si128(_mm_srli_epi16(v, 4), fifteen);
    const __m128i i0 = _mm_unpacklo_epi8(lo, hi), i1 = _mm_unpackhi_epi8(lo, hi);
    const __m128i l0 = _mm_shuffle_epi8(tlo, i0), h0 = _mm_shuffle_epi8(thi, i0);
    const __m128i l1 = _mm_shuffle_epi8(tlo, i1), h1 = _mm_shuffle_epi8(thi, i1);
    f[0] = _mm256_cvtph_ps(_mm_unpacklo_epi8(l0, h0));
    f[1] = _mm256_cvtph_ps(_mm_unpackhi_epi8(l0, h0));
    f[2] = _mm256_cvtph_ps(_mm_unpacklo_epi8(l1, h1));
    f[3] = _mm256_cvtph_ps(_mm_unpackhi_epi8(l1, h1));
}
/* Eight 8-bit codes' levels as floats, a code at a time. */
static X86_AVX2__ZZPRIVATE_BASE_AVX inline __m256 x86_avx2__zzprivate_base_floats8(const uint8_t* codes) {
    const float* L = x86_avx2__zzprivate_base_levels8;
    return _mm256_setr_ps(L[codes[0]], L[codes[1]], L[codes[2]], L[codes[3]], L[codes[4]], L[codes[5]], L[codes[6]], L[codes[7]]);
}
/* A row's 32 columns from `k` as floats, at width `d` (4, 8 or 16). */
static X86_AVX2__ZZPRIVATE_BASE_AVX inline void x86_avx2__zzprivate_base_floats(uint64_t d, const uint8_t* row, uint64_t key,
                                                                                __m128i tlo, __m128i thi, __m256* f) {
    if (d == 4u) {
        x86_avx2__zzprivate_base_floats32(row + key / 2u, tlo, thi, f);
    } else if (d == 8u) {
        for (uint64_t i = 0; i < 4u; ++i) f[i] = x86_avx2__zzprivate_base_floats8(row + key + 8u * i);
    } else {
        for (uint64_t i = 0; i < 4u; ++i) f[i] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + 2u * (key + 8u * i))));
    }
}
/* One row's product with `xf`, `cols` a multiple of 32: four running sums, a multiply and then an add each. */
static X86_AVX2__ZZPRIVATE_BASE_AVX inline float x86_avx2__zzprivate_base_dot(uint64_t d, const uint8_t* row, const float* xf, uint64_t columns,
                                                                             __m128i tlo, __m128i thi) {
    __m256 a[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (uint64_t k = 0; k < columns; k += 32u) {
        __m256 f[4];
        x86_avx2__zzprivate_base_floats(d, row, k, tlo, thi, f);
        for (uint64_t i = 0; i < 4u; ++i) a[i] = _mm256_add_ps(a[i], _mm256_mul_ps(f[i], _mm256_loadu_ps(xf + k + 8u * i)));
    }
    return x86_avx2__zzprivate_base_hsum(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
}
/* `n` halves of `x` widened into `xf` by F16C, `n` a multiple of 8. */
static X86_AVX2__ZZPRIVATE_BASE_AVX void x86_avx2__zzprivate_base_widen(float* xf, const uint16_t* values, uint64_t length) {
    for (uint64_t k = 0; k < length; k += 8u) _mm256_storeu_ps(xf + k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(values + k))));
}

/* ── the exact gemvs ──────────────────────────────────────────────────────────────────────────────────────────────────── */
typedef struct x86_avx2__base_gemv_call {
    uint16_t* out; const uint8_t* weights; const uint8_t* luts; uint64_t row_bytes, rows, cols, d;   /* one matrix */
    nn__matrix_groups g;                                                                       /* several */
    const float* xf; const uint16_t* w; const uint16_t* residual; unsigned int* over;
} x86_avx2__base_gemv_call;

static X86_AVX2__ZZPRIVATE_BASE_AVX void x86_avx2__zzprivate_base_gemv(void* a) {
    const x86_avx2__base_gemv_call* c = (const x86_avx2__base_gemv_call*)a;
    __m128i tlo, thi; x86_avx2__zzprivate_base_tables4(&tlo, &thi);
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    for (uint64_t r = c->rows * b / n; r < c->rows * (b + 1u) / n; ++r) {
        const float dot = x86_avx2__zzprivate_base_dot(c->d, c->weights + r * c->row_bytes, c->xf, c->cols, tlo, thi);
        c->out[r] = nn_base__half__from_float(c->d == 16u ? dot : dot * x86_avx2__zzprivate_base_scale(c->luts, r), c->over);
    }
}
static X86_AVX2__ZZPRIVATE_BASE_AVX void x86_avx2__zzprivate_base_groups(void* a) {
    const x86_avx2__base_gemv_call* c = (const x86_avx2__base_gemv_call*)a;
    __m128i tlo, thi; x86_avx2__zzprivate_base_tables4(&tlo, &thi);
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->rows * b / n, t1 = c->rows * (b + 1u) / n;
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ++t) {
        while (t >= base + c->g.rows[i]) { base += c->g.rows[i]; ++i; }
        const uint64_t r = t - base, d = c->g.d[i];
        const float dot = x86_avx2__zzprivate_base_dot(d, (const uint8_t*)(uintptr_t)c->g.codes[i] + r * (c->cols * d / 8u), c->xf, c->cols,
                                                       tlo, thi);
        c->out[c->g.out_at[i] + r] = nn_base__half__from_float(
            dot * x86_avx2__zzprivate_base_scale((const uint8_t*)(uintptr_t)c->g.luts[i], r), c->over);
    }
}
static X86_AVX2__ZZPRIVATE_BASE_AVX void x86_avx2__zzprivate_base_groups_sum(void* a) {
    const x86_avx2__base_gemv_call* c = (const x86_avx2__base_gemv_call*)a;
    __m128i tlo, thi; x86_avx2__zzprivate_base_tables4(&tlo, &thi);
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    for (uint64_t r = c->rows * b / n; r < c->rows * (b + 1u) / n; ++r) {
        float sum = 0.0f;
        for (uint64_t i = 0u; i < c->g.count; ++i) {
            const uint64_t d = c->g.d[i];
            const float dot = x86_avx2__zzprivate_base_dot(d, (const uint8_t*)(uintptr_t)c->g.codes[i] + r * (c->cols * d / 8u),
                                                           c->xf + i * c->cols, c->cols, tlo, thi);
            sum += dot * x86_avx2__zzprivate_base_scale((const uint8_t*)(uintptr_t)c->g.luts[i], r)
                 * nn__silicon__half_to_float(c->w[c->g.out_at[i]]);
        }
        c->out[r] = nn_base__half__from_float(nn__silicon__half_to_float(c->residual[r]) + sum, c->over);
    }
}
static void nn_x86_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                         const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(bits, columns);
    const bool fits = (bits == 4u || bits == 8u || bits == 16u) && columns != 0u && columns % 32u == 0u && row_bytes == columns * bits / 8u
                   && rows <= weights_room / row_bytes && (bits == 16u || rows <= scales_room / 2u) && x86_avx2__zzprivate_base_x_room_for(columns);
    if (!fits) { nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed); return; }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_base_widen(x86_avx2__zzprivate_base_xf, values, columns);
    x86_avx2__base_gemv_call c = {};
    c.out = out; c.weights = weights; c.luts = scales; c.row_bytes = row_bytes; c.rows = rows; c.cols = columns; c.d = bits;
    c.xf = x86_avx2__zzprivate_base_xf; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(rows), x86_avx2__zzprivate_base_gemv, &c);
}
static inline bool x86_avx2__zzprivate_base_groups_fit(const nn__matrix_groups* gate, uint64_t columns) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % 32u != 0u) return false;
    for (uint64_t i = 0u; i < gate->count; ++i) if ((gate->d[i] != 4u && gate->d[i] != 8u) || gate->rows[i] == 0u) return false;
    return true;
}
static void nn_x86_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_base_groups_fit(&gate, columns) || !x86_avx2__zzprivate_base_x_room_for(columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, gate, values, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_base_widen(x86_avx2__zzprivate_base_xf, values, columns);
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    x86_avx2__base_gemv_call c = {};
    c.out = out; c.g = gate; c.rows = total; c.cols = columns; c.xf = x86_avx2__zzprivate_base_xf; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(total), x86_avx2__zzprivate_base_groups, &c);
}
/* The groups over `n` inputs: each input through the one-input door, at the input and answer places nn's `groups_input`
 *   gives — the one-input door's bytes, `n` inputs at the cost of `n` calls (▶ x86_avx2's). */
static void nn_x86_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                  uint64_t length, uint64_t out_stride, unsigned int* overflowed) {
    for (uint64_t k = 0u; k < length; ++k) {
        uint16_t* o = out;
        const nn__matrix_groups gk = nn__matrix_groups__input(&gate, &o, k, out_stride);
        nn_x86_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(o, gk, values + k * columns, columns, overflowed);
    }
}
static void nn_x86_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                    const uint16_t* residual, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_base_groups_fit(&gate, columns) || !x86_avx2__zzprivate_base_x_room_for(gate.count * columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_base_widen(x86_avx2__zzprivate_base_xf, values, gate.count * columns);
    x86_avx2__base_gemv_call c = {};
    c.out = out; c.g = gate; c.rows = rows; c.cols = columns; c.xf = x86_avx2__zzprivate_base_xf; c.w = weight; c.residual = residual; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(rows), x86_avx2__zzprivate_base_groups_sum, &c);
}
/* The weighted sum over `length` inputs (the shared down over a chunk's rows): each input through the one-input door,
 *   `out`, `values`, `weight` and `residual` each `k` strides on — input `k` the one-input door's bytes, as nn's contract
 *   asks, `length` inputs at the cost of `length` calls. One body answers both widths' doors: the one-input door reads
 *   each group's width from the groups. */
static void x86_avx2__zzprivate_base_groups_sum_inputs(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                       uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                       const uint16_t* residual, uint64_t residual_stride, uint64_t rows, uint64_t columns,
                                                       uint64_t length, unsigned int* overflowed) {
    for (uint64_t k = 0u; k < length; ++k)
        nn_x86_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out + k * out_stride, gate, values + k * values_stride,
                                                                              weight + k * weight_stride, residual + k * residual_stride,
                                                                              rows, columns, overflowed);
}
static void nn_x86_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                                            uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                                            const uint16_t* residual, uint64_t residual_stride, uint64_t rows,
                                                                            uint64_t columns, uint64_t length, unsigned int* overflowed) {
    x86_avx2__zzprivate_base_groups_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual, residual_stride,
                                               rows, columns, length, overflowed);
}
static void nn_x86_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                                            uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                                            const uint16_t* residual, uint64_t residual_stride, uint64_t rows,
                                                                            uint64_t columns, uint64_t length, unsigned int* overflowed) {
    x86_avx2__zzprivate_base_groups_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual, residual_stride,
                                               rows, columns, length, overflowed);
}

/* ── the expert-major GEMM in floats: nn's `nn__expert__rows`, `nn__expert__rows_sum`, `nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16` ───────────────────────────
 * A matrix row decoded once into the pool thread's scratch, then its pairs four at a time, two running sums a pair — each
 * load of the row serving four products. The pairs in blocks whose `x` fits half of a 256 KiB L2, each block through every
 * row of the call's run before the next, so a row meets its pairs' `x` from the L2 (▶ x86_avx2's `pair_block`). */
typedef struct x86_avx2__base_rows_call {
    uint16_t* out; float* acc; const uint8_t* weights; const uint8_t* luts; const float* xf; const uint32_t* rows;
    const uint16_t* w; uint64_t count, d, out_rows, cols; unsigned int* over;
    nn__expert_groups g; uint64_t total;   /* several matrices: `g`, and all their rows */
    uint64_t xf_at[NN__EXPERT_GROUPS__MAX]; /* where each group's widened pairs begin in `xf` */
} x86_avx2__base_rows_call;

static inline uint64_t x86_avx2__zzprivate_base_pair_block(uint64_t columns) {
    const uint64_t fit = 128u * 1024u / (columns * 4u);
    return fit < 4u ? 4u : fit - fit % 4u;
}
/* Row `r` of a matrix at width `d` decoded into `wf`, `cols` floats; a 16-bit row's code is its weight, with no scale. */
static X86_AVX2__ZZPRIVATE_BASE_AVX inline void x86_avx2__zzprivate_base_decode(uint64_t d, const uint8_t* row, uint64_t columns, float* wf,
                                                                                __m128i tlo, __m128i thi) {
    for (uint64_t k = 0; k < columns; k += 32u) {
        __m256 f[4];
        x86_avx2__zzprivate_base_floats(d, row, k, tlo, thi, f);
        for (uint64_t i = 0; i < 4u; ++i) _mm256_store_ps(wf + k + 8u * i, f[i]);
    }
}
static inline float x86_avx2__zzprivate_base_gemm_scale(const uint8_t* scales, uint64_t d, uint64_t r) {
    return d == 16u ? 1.0f : x86_avx2__zzprivate_base_scale(scales, r);
}
/* A pair's product, rounded into `out` or weighted into the running sum. */
static inline void x86_avx2__zzprivate_base_put(float vector, const uint32_t* rows, const uint16_t* weight, uint64_t j, uint64_t out_rows, uint64_t r,
                                                uint16_t* out, float* acc, unsigned int* overflowed) {
    const uint64_t at = (uint64_t)rows[2u * j + 1u] * out_rows + r;
    if (out) out[at] = nn_base__half__from_float(vector, overflowed);
    else acc[at] += vector * nn__silicon__half_to_float(weight[rows[2u * j]]);
}
/* A decoded row against `n` pairs (1 … 4, a literal where it is called), pair `q`'s `x` at `xq[q]`. */
static X86_AVX2__ZZPRIVATE_BASE_AVX inline void x86_avx2__zzprivate_base_row_by(const float* wf, const float* const* xq, uint64_t length,
                                                                                uint64_t columns, float* vector) {
    __m256 s[4][2];
    for (uint64_t q = 0; q < length; ++q) { s[q][0] = _mm256_setzero_ps(); s[q][1] = _mm256_setzero_ps(); }
    for (uint64_t k = 0; k < columns; k += 16u) {
        const __m256 w0 = _mm256_load_ps(wf + k), w1 = _mm256_load_ps(wf + k + 8u);
        for (uint64_t q = 0; q < length; ++q) {
            s[q][0] = _mm256_add_ps(s[q][0], _mm256_mul_ps(w0, _mm256_loadu_ps(xq[q] + k)));
            s[q][1] = _mm256_add_ps(s[q][1], _mm256_mul_ps(w1, _mm256_loadu_ps(xq[q] + k + 8u)));
        }
    }
    for (uint64_t q = 0; q < length; ++q) vector[q] = x86_avx2__zzprivate_base_hsum(_mm256_add_ps(s[q][0], s[q][1]));
}
/* One matrix row against `count` pairs, their `x` widened at `xf` (pair `j`'s at `xf + j·cols`). */
static X86_AVX2__ZZPRIVATE_BASE_AVX inline void x86_avx2__zzprivate_base_row_pairs(uint64_t d, const uint8_t* row, float scale, const float* xf,
                                                                                   const uint32_t* rows, const uint16_t* weight, uint64_t count,
                                                                                   uint64_t columns, uint64_t out_rows, uint64_t r, uint16_t* out,
                                                                                   float* acc, unsigned int* overflowed, float* wf,
                                                                                   __m128i tlo, __m128i thi) {
    x86_avx2__zzprivate_base_decode(d, row, columns, wf, tlo, thi);
    for (uint64_t j = 0; j < count; j += 4u) {
        const uint64_t n = count - j < 4u ? count - j : 4u;
        const float* xq[4] = { xf + j * columns, xf + (j + (n > 1u ? 1u : 0u)) * columns, xf + (j + (n > 2u ? 2u : 0u)) * columns,
                               xf + (j + (n > 3u ? 3u : 0u)) * columns };
        float v[4];
        if (n == 4u) x86_avx2__zzprivate_base_row_by(wf, xq, 4u, columns, v);
        else if (n == 3u) x86_avx2__zzprivate_base_row_by(wf, xq, 3u, columns, v);
        else if (n == 2u) x86_avx2__zzprivate_base_row_by(wf, xq, 2u, columns, v);
        else x86_avx2__zzprivate_base_row_by(wf, xq, 1u, columns, v);
        for (uint64_t q = 0; q < n; ++q) x86_avx2__zzprivate_base_put(v[q] * scale, rows, weight, j + q, out_rows, r, out, acc, overflowed);
    }
}
static X86_AVX2__ZZPRIVATE_BASE_AVX void x86_avx2__zzprivate_base_expert_rows(void* a) {
    const x86_avx2__base_rows_call* c = (const x86_avx2__base_rows_call*)a;
    __m128i tlo, thi; x86_avx2__zzprivate_base_tables4(&tlo, &thi);
    float* wf = x86_avx2__zzprivate_base_rows_scratch(c->cols);
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t r0 = c->out_rows * b / n, r1 = c->out_rows * (b + 1u) / n, row_bytes = c->cols * c->d / 8u;
    if (!wf) {   /* no room for a decoded row: each product straight from the codes */
        for (uint64_t r = r0; r < r1; ++r)
            for (uint64_t j = 0; j < c->count; ++j)
                x86_avx2__zzprivate_base_put(x86_avx2__zzprivate_base_dot(c->d, c->weights + r * row_bytes, c->xf + j * c->cols, c->cols, tlo, thi)
                                             * x86_avx2__zzprivate_base_gemm_scale(c->luts, c->d, r),
                                             c->rows, c->w, j, c->out_rows, r, c->out, c->acc, c->over);
        return;
    }
    const uint64_t block = x86_avx2__zzprivate_base_pair_block(c->cols);
    for (uint64_t j0 = 0; j0 < c->count; j0 += block) {
        const uint64_t m = c->count - j0 < block ? c->count - j0 : block;
        for (uint64_t r = r0; r < r1; ++r)
            x86_avx2__zzprivate_base_row_pairs(c->d, c->weights + r * row_bytes, x86_avx2__zzprivate_base_gemm_scale(c->luts, c->d, r),
                                               c->xf + j0 * c->cols, c->rows + 2u * j0, c->w, m, c->cols, c->out_rows, r, c->out, c->acc,
                                               c->over, wf, tlo, thi);
    }
}
static X86_AVX2__ZZPRIVATE_BASE_AVX void x86_avx2__zzprivate_base_expert_groups(void* a) {
    const x86_avx2__base_rows_call* c = (const x86_avx2__base_rows_call*)a;
    __m128i tlo, thi; x86_avx2__zzprivate_base_tables4(&tlo, &thi);
    float* wf = x86_avx2__zzprivate_base_rows_scratch(c->cols);
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ++t) {
        while (t >= base + c->g.out_rows[i]) { base += c->g.out_rows[i]; ++i; }
        const uint64_t r = t - base, d = c->g.d[i], row_bytes = c->cols * d / 8u;
        const uint8_t* row = (const uint8_t*)(uintptr_t)c->g.codes[i] + r * row_bytes;
        const float scale = x86_avx2__zzprivate_base_gemm_scale((const uint8_t*)(uintptr_t)c->g.luts[i], d, r);
        const uint32_t* rows = c->rows + 2u * c->g.pairs_at[i];
        if (!wf) {
            for (uint64_t j = 0; j < c->g.pairs[i]; ++j)
                x86_avx2__zzprivate_base_put(x86_avx2__zzprivate_base_dot(d, row, c->xf + c->xf_at[i] + j * c->cols, c->cols, tlo, thi) * scale,
                                             rows, 0, j, c->g.out_rows[i], r, c->out + c->g.out_at[i], 0, c->over);
            continue;
        }
        x86_avx2__zzprivate_base_row_pairs(d, row, scale, c->xf + c->xf_at[i], rows, 0, c->g.pairs[i], c->cols, c->g.out_rows[i], r,
                                           c->out + c->g.out_at[i], 0, c->over, wf, tlo, thi);
    }
}
static inline bool x86_avx2__zzprivate_base_gemm_fit(uint64_t d, uint64_t columns) {
    return (d == 4u || d == 8u || d == 16u) && columns != 0u && columns % 32u == 0u && columns <= X86_AVX2__ZZPRIVATE_BASE_GEMM_COLS;
}
/* The pairs' rows of `x` widened, pair `j`'s at `xf + j·cols`. */
static X86_AVX2__ZZPRIVATE_BASE_AVX void x86_avx2__zzprivate_base_widen_pairs(float* xf, const uint16_t* values, const uint32_t* rows,
                                                                              uint64_t count, uint64_t columns) {
    for (uint64_t j = 0; j < count; ++j) x86_avx2__zzprivate_base_widen(xf + j * columns, values + (uint64_t)rows[2u * j] * columns, columns);
}
static void nn_x86_base__expert__rows(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t d, uint64_t out_rows,
                                                uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = columns * d / 8u;
    if (!x86_avx2__zzprivate_base_gemm_fit(d, columns) || count == 0u || out_rows > weights_room / row_bytes || (d != 16u && out_rows > scales_room / 2u)
     || !x86_avx2__zzprivate_base_x_room_for(count * columns)) {
        nn_base__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, d, out_rows, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_base_widen_pairs(x86_avx2__zzprivate_base_xf, values, rows, count, columns);
    x86_avx2__base_rows_call c = {};
    c.out = out; c.weights = weights; c.luts = scales; c.xf = x86_avx2__zzprivate_base_xf; c.rows = rows;
    c.count = count; c.d = d; c.out_rows = out_rows; c.cols = columns; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(out_rows), x86_avx2__zzprivate_base_expert_rows, &c);
}
static void nn_x86_base__expert__rows_sum(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                    const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t d,
                                                    uint64_t out_rows, uint64_t columns) {
    const uint64_t row_bytes = columns * d / 8u;
    if (!x86_avx2__zzprivate_base_gemm_fit(d, columns) || count == 0u || out_rows > weights_room / row_bytes || (d != 16u && out_rows > scales_room / 2u)
     || !x86_avx2__zzprivate_base_x_room_for(count * columns)) {
        nn_base__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_base_widen_pairs(x86_avx2__zzprivate_base_xf, values, rows, count, columns);
    x86_avx2__base_rows_call c = {};
    c.acc = acc; c.weights = weights; c.luts = scales; c.xf = x86_avx2__zzprivate_base_xf; c.rows = rows; c.w = weight;
    c.count = count; c.d = d; c.out_rows = out_rows; c.cols = columns;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(out_rows), x86_avx2__zzprivate_base_expert_rows, &c);
}
static void nn_x86_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows, uint64_t columns,
                                                  unsigned int* overflowed) {
    bool fit = gate.count != 0u && gate.count <= NN__EXPERT_GROUPS__MAX;
    uint64_t total = 0u, pairs = 0u;
    for (uint64_t i = 0u; fit && i < gate.count; ++i) {
        fit = x86_avx2__zzprivate_base_gemm_fit(gate.d[i], columns) && gate.out_rows[i] != 0u;
        total += gate.out_rows[i]; pairs += gate.pairs[i];
    }
    if (!fit || !x86_avx2__zzprivate_base_x_room_for(pairs * columns)) { nn_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed); return; }
    x86_avx2__zzpackage_start();
    x86_avx2__base_rows_call c = {};
    uint64_t placed = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) {
        c.xf_at[i] = placed * columns;
        x86_avx2__zzprivate_base_widen_pairs(x86_avx2__zzprivate_base_xf + placed * columns, values, rows + 2u * gate.pairs_at[i], gate.pairs[i], columns);
        placed += gate.pairs[i];
    }
    c.out = out; c.xf = x86_avx2__zzprivate_base_xf; c.rows = rows; c.cols = columns; c.over = overflowed; c.g = gate; c.total = total;
    x86_avx2__zzpackage_run(x86_avx2__zzprivate_base_blocks_for(total), x86_avx2__zzprivate_base_expert_groups, &c);
}

/* ══ ⭐⭐ THE ROTATION OF AN EXPERT'S ACTIVATION — `nn__vector__hadamard_rotate`, `nn__matrix__hadamard_ladder` ═══════════════════════════════════
 * Between a pick's gate-and-up and its down, its activation turned by the Hadamard ladder (512s, then a 256, then a 128).
 * nn's generic body sums each output over its block, a dot product an element: `MEASURED` (this branch's record, the 35B
 * beside an MI50 with its experts on x86_base) 1.44 ms a call, 78 % of the CPU worker's time, where x86_avx2's butterfly
 * takes 14 µs. Here x86_avx2's butterfly in C — a block in floats, each stage an add and a subtract, the scale a multiply,
 * rounded to a half once — on every processor x86_base runs on: no multiply and add to fuse, so the same operations in the
 * same order as x86_avx2's, and its bytes. */
typedef struct x86_avx2__base_rotate_call {
    uint16_t* out; const uint16_t* in; const uint16_t* sign; unsigned int* over;
    uint64_t whole, n;             /* the whole 512-blocks' halves, and every half */
    uint64_t per_row;              /* the ladder's: the pool blocks a row takes */
} x86_avx2__base_rotate_call;
/* Pool block `b`'s place and size in a row: the whole 512-blocks first, then nn's tail — a 256-block where 256 or more are
 *   left, then a 128-block. */
static inline void x86_avx2__zzprivate_base_rotate_block(const x86_avx2__base_rotate_call* c, uint64_t b, uint64_t* at, uint32_t* size) {
    const uint64_t whole_blocks = c->whole / 512u, rest = c->n - c->whole;
    if (b < whole_blocks) { *at = b * 512u; *size = 512u; return; }
    if (b == whole_blocks && rest >= 256u) { *at = c->whole; *size = 256u; return; }
    *at = c->whole + (rest >= 256u ? 256u : 0u); *size = 128u;
}
/* Block `b` of row `row` (rows of `n`, one after another): its butterfly in floats, rounded once. */
static inline void x86_avx2__zzprivate_base_rotate_one(const x86_avx2__base_rotate_call* c, uint64_t b, uint64_t row) {
    uint64_t at = 0u; uint32_t B = 512u;
    x86_avx2__zzprivate_base_rotate_block(c, b, &at, &B);
    at += row * c->n;
    float v[512] __attribute__((aligned(32)));
    for (uint32_t i = 0u; i < B; ++i) v[i] = nn__silicon__half_to_float(c->in[at + i]) * nn__silicon__half_to_float(c->sign[i]);
    for (uint32_t h = 1u; h < B; h <<= 1)
        for (uint32_t i = 0u; i < B; i += 2u * h)
            for (uint32_t j = i; j < i + h; ++j) { const float x = v[j], y = v[j + h]; v[j] = x + y; v[j + h] = x - y; }
    const float inv = 1.0f / sqrtf((float)B);
    for (uint32_t i = 0u; i < B; ++i) c->out[at + i] = nn_base__half__from_float(v[i] * inv, c->over);
}
static void x86_avx2__zzprivate_base_rotate(void* a) {
    x86_avx2__zzprivate_base_rotate_one((const x86_avx2__base_rotate_call*)a, (uint64_t)nn__silicon__block(), 0u);
}
static void x86_avx2__zzprivate_base_ladder(void* a) {
    const x86_avx2__base_rotate_call* c = (const x86_avx2__base_rotate_call*)a;
    const uint64_t b = (uint64_t)nn__silicon__block();
    x86_avx2__zzprivate_base_rotate_one(c, b % c->per_row, b / c->per_row);
}
/* The pool blocks one row of `n` takes: its whole 512-blocks, then nn's 256 and 128 tail. */
static inline uint64_t x86_avx2__zzprivate_base_rotate_blocks(uint64_t length) {
    const uint64_t rest = length % 512u;
    return length / 512u + (rest >= 256u ? 1u : 0u) + (rest % 256u == 128u ? 1u : 0u);
}
/* Whole 512-blocks and nn's 256 and 128 tail, `out` apart from `in`; anything else is nn's generic door. */
static void nn_x86_base__vector__hadamard_rotate(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t length, unsigned int* overflowed) {
    const bool apart = out + length <= in || in + length <= out;
    if (length < 512u || length % 128u != 0u || !apart) { nn_base__vector__hadamard_rotate(out, in, sign, length, overflowed); return; }
    x86_avx2__base_rotate_call c = { out, in, sign, overflowed, length / 512u * 512u, length, 0u };
    x86_avx2__zzpackage_run((uint32_t)x86_avx2__zzprivate_base_rotate_blocks(length), x86_avx2__zzprivate_base_rotate, &c);
}
/* `rows` rows of `cols`, each rotated as the door above rotates one, every row's blocks one launch: rows of 128 or wider and
 *   whole 128s, `out` apart from `in`; anything else is nn's generic door. */
static void nn_x86_base__matrix__hadamard_ladder(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t columns,
                                                        uint64_t rows, unsigned int* overflowed) {
    const uint64_t n = columns * rows;
    const bool apart = out + n <= in || in + n <= out;
    const uint64_t per_row = columns >= 128u && columns % 128u == 0u ? x86_avx2__zzprivate_base_rotate_blocks(columns) : 0u;
    if (per_row == 0u || rows == 0u || !apart || per_row * rows > 0xFFFFFFFFull) {
        nn_base__matrix__hadamard_ladder(out, in, sign, columns, rows, overflowed);
        return;
    }
    x86_avx2__base_rotate_call c = { out, in, sign, overflowed, columns / 512u * 512u, columns, per_row };
    x86_avx2__zzpackage_run((uint32_t)(per_row * rows), x86_avx2__zzprivate_base_ladder, &c);
}

/* ══ INTO nn's TABLE, once, when the family is first asked for it ══════════════════════════════════════════════════════════
 * The integer doors and the rotation on every processor x86_base runs on; the float doors where it has AVX and F16C,
 * unless `SILVANN_CPU_AVX=0` keeps nn's. */
/* ── THE MAP'S LOGITS OVER STREAMS OF FLOATS (`nn__vector__attention_hyper_connection_logits_fp32`), ITS SUMS IN DOUBLE ──
 * A row's logit is `Σ fn·s / rms(s)` over every stream's every element, 20,480 at DeepSeek-V4.1's shape, and a stream may
 * hold a sink token's 300,000. nn's body adds them in a float, one after another: 4.7e-05 of the largest from the sums
 * in double (the door bench's `hyper_logits_fp32`), past the bench's 1e-5. x86_avx2 answers with its two sums in doubles
 * (▶ nn.cuh `hyper_logits_fp32`); this is the same sums for a processor with no AVX2, in plain C: a row a pool block, the
 * squares and the dot each a double added in turn — a float times a half's float is exact in a double — and the logit
 * rounded to a float once. The squares are each row's own, the same sum in every row. */
typedef struct x86_avx2__base_hyper_logits_call {
    float* logits; const float* streams; const uint16_t* weights; uint64_t length; double epsilon;
} x86_avx2__base_hyper_logits_call;
static void x86_avx2__zzprivate_base_hyper_logits(void* a) {
    const x86_avx2__base_hyper_logits_call* c = (const x86_avx2__base_hyper_logits_call*)a;
    const uint64_t r = nn__silicon__block(), n = c->length;
    const float* s = c->streams;
    const uint16_t* w = c->weights + r * n;
    double squares = 0.0, dot = 0.0;
    for (uint64_t i = 0u; i < n; ++i) {
        const double v = (double)s[i];
        squares += v * v;
        dot += (double)nn__silicon__half_to_float(w[i]) * v;
    }
    c->logits[r] = (float)(dot / __builtin_sqrt(squares / (double)n + c->epsilon));
}
static void nn_x86_base__vector__attention_hyper_connection_logits_fp32(float* logits, const float* streams, const uint16_t* weights,
                                                                       uint64_t hidden, uint64_t mult, float norm_eps) {
    if (hidden == 0u || mult == 0u || mult > NN__HYPER__MULT_MAX) {
        nn_base__vector__attention_hyper_connection_logits_fp32(logits, streams, weights, hidden, mult, norm_eps);
        return;
    }
    x86_avx2__base_hyper_logits_call c = { logits, streams, weights, mult * hidden, (double)norm_eps };
    x86_avx2__zzpackage_run((uint32_t)NN__HYPER__MIX(mult), x86_avx2__zzprivate_base_hyper_logits, &c);
}

static inline void x86_avx2__override_base_doors(nn__dispatcher* nn) {
    const char* want = getenv("SILVANN_CPU_AVX");
    __builtin_cpu_init();
    x86_avx2__zzprivate_base_avx = !(want != 0 && want[0] == '0') && __builtin_cpu_supports("avx") && __builtin_cpu_supports("f16c");
    const uint16_t* lev8 = nn_base__turboquant__levels(8u);
    for (int i = 0; i < 256; ++i) x86_avx2__zzprivate_base_levels8[i] = nn__silicon__half_to_float(lev8[i]);
    nn->nn__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16            = nn_x86_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_int8_tq_tqfp16_fp16     = nn_x86_base__vector__matrix_multiply_vector_grouped_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_int8_tq_tqfp16_fp16 = nn_x86_base__vector__matrix_multiply_vector_grouped_sum_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16     = nn_x86_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16 = nn_x86_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16 = nn_x86_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16 = nn_x86_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_int8_tq4 = nn_x86_base__expert__rows_sum_int8_tq4;
    nn->nn__matrix__matrix_multiply_grouped_pairs_int8_tq_tqfp16_fp16              = nn_x86_base__matrix__matrix_multiply_grouped_pairs_int8_tq_tqfp16_fp16;
    nn->nn__expert__rows_sum_int8            = nn_x86_base__expert__rows_sum_int8;
    nn->nn__vector__hadamard_rotate                 = nn_x86_base__vector__hadamard_rotate;
    nn->nn__matrix__hadamard_ladder            = nn_x86_base__matrix__hadamard_ladder;
    nn->nn__vector__attention_hyper_connection_logits_fp32 = nn_x86_base__vector__attention_hyper_connection_logits_fp32;
    if (!x86_avx2__zzprivate_base_avx) return;
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16            = nn_x86_base__vector__matrix_multiply_vector_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16     = nn_x86_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16   = nn_x86_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16 = nn_x86_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16 = nn_x86_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16 = nn_x86_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16;
    nn->nn__expert__rows                = nn_x86_base__expert__rows;
    nn->nn__expert__rows_sum            = nn_x86_base__expert__rows_sum;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16              = nn_x86_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16;
}

#endif /* SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_BASE_CUH */
