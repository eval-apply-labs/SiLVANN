#ifndef SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_INT8_PANEL_CUH
#define SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_INT8_PANEL_CUH
/* ══ ⭐⭐ fastGEMMint8 ON AVX-512 VNNI: A PANEL OF 32 ROWS AGAINST TWELVE PAIRS (NN-326) ═════════════════════════════════════════
 * `int8_tile.cuh`'s GEMM is a dot a sum: two rows' levels against four pairs' integers, each step a vector of 64 columns, so each
 *   `vpdpbusd` came with the sign moved onto `x` (a mask and a masked subtract) and the level's magnitude, and every pair's
 *   integers were read again for every two rows — from the L3 where the L2 the processor reports is larger than its own.
 *   `MEASURED` on a Xeon 8462Y+ (measurements/2026-12-23_x86_onednn_spr.md): 1.0 – 1.5 TOP/s on 8 cores, 10 – 20 % of the
 *   cores' `vpdpbusd`, the same at AVX-VNNI's 256 bits as at AVX-512's.
 * Here the products are an outer product a step of four columns: 32 rows' four levels (two registers, laid by
 *   `x86_avx2__zzprivate_panel_lay`) against each of twelve pairs' four integers broadcast, 24 sums of sixteen rows held in
 *   registers — each `vpdpbusd` with no other arithmetic beside it, a pair's four bytes read once for 32 rows.
 * ⭐ THE SAME INTEGERS, `REASONED`: `vpdpbusd` multiplies an unsigned byte by a signed one, so the pairs' integers go in shifted,
 *   `q + 128` (`q ^ 0x80`: q is −127 … 127, so 1 … 255), and the levels as they are: a row's sum is `Σ q·w + 128 · Σ w`, and
 *   `128 · Σ w` — the row's own, summed once — is taken off. Every step adds in 32 bits and wraps, never saturates, and the true
 *   `Σ q·w` fits 32 bits (`int8_tile.cuh`'s note), so the difference taken modulo 2^32 is that integer exactly, whatever the
 *   order — the answer then nn's float steps, as every body here: nn's body's bytes. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define X86_AVX2__ZZPRIVATE_PANEL_ROWS   32u      /* a panel's rows: two registers of sixteen sums a pair */
#define X86_AVX2__ZZPRIVATE_PANEL_PAIRS  12u      /* a tile's pairs: 24 sums, two levels and a broadcast in 27 registers */
#define X86_AVX2__ZZPRIVATE_PANEL_SLICE  1024u    /* a panel's columns: 32 KB of levels, in the L1 beside the pairs' bytes */
/* ⛳ A CALL OF FEW PAIRS KEEPS THE DOT TILE: a panel is laid and twelve pairs' sums run for every 32 rows whatever the pairs, so
 *   under a few tens of pairs a row the dot tile is the faster. `MEASURED` (the timer's PEAK_SMALL, 8 cores of the Xeon 8462Y+,
 *   measurements/2026-12-23_x86_onednn_spr.md): the panel's time over the dot tile's up to 4.8 at one pair (the 4B's down), 0.7
 *   – 2.6 at eight, 0.5 – 1.7 at sixteen, 0.4 at 512. The call takes the panel where its rows meet this many pairs on average
 *   (its products over its rows and columns). */
#define X86_AVX2__ZZPRIVATE_PANEL_FEW    32u

/* The pairs' integers, shifted and laid for the tile: the caller's thread's room (▶ int8.cuh's scratch), grown as calls ask. */
static inline uint8_t* x86_avx2__zzprivate_panel_x_room(uint64_t bytes) {
    if (bytes > x86_avx2__zzpackage_panel_x_n) {
        x86_avx2__zzpackage_tqint8_held();
        sys_os__memory__aligned_free(x86_avx2__zzpackage_panel_x);
        x86_avx2__zzpackage_panel_x = (uint8_t*)sys_os__memory__aligned(64, ((bytes + 63u) / 64u) * 64u);
        x86_avx2__zzpackage_panel_x_n = x86_avx2__zzpackage_panel_x ? bytes : 0u;
    }
    return x86_avx2__zzpackage_panel_x;
}

/* A matrix's pairs a group of twelve, each group's columns a run of four at a time: the twelve pairs' four bytes, `q ^ 0x80`, in
 *   the pairs' order — `48 · (cols / 4)` bytes a group, from `xu + xu_at[i]`. A pair past the matrix's last is zeros. A pool block
 *   a run of the call's groups (every matrix's, one after another). */
static void x86_avx2__zzprivate_panel_pack(void* a) {
    const x86_avx2__tqint8_call* c = (const x86_avx2__tqint8_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), P = X86_AVX2__ZZPRIVATE_PANEL_PAIRS, words = c->cols / 4u;
    const uint64_t g0 = c->xu_groups * b / n, g1 = c->xu_groups * (b + 1u) / n;
    uint64_t base = 0u;
    for (uint64_t i = 0u; i < c->count; ++i) {
        const x86_avx2__tqint8_matrix* m = &c->m[i];
        const uint64_t groups = (m->pairs + P - 1u) / P;
        if (g1 <= base || g0 >= base + groups) { base += groups; continue; }
        const uint64_t ga = g0 > base ? g0 - base : 0u, gb = g1 - base < groups ? g1 - base : groups;
        base += groups;
        for (uint64_t g = ga; g < gb; ++g) {
            uint32_t* to = (uint32_t*)(void*)(c->xu + c->xu_at[i] + g * words * 4u * P);
            for (uint64_t p = 0u; p < P; ++p) {
                const uint64_t j = g * P + p;
                if (j >= m->pairs) { for (uint64_t w = 0u; w < words; ++w) to[w * P + p] = 0u; continue; }
                const int8_t* from = c->xq + ((uint64_t)m->rows[2u * j] - c->x0) * c->cols;
                for (uint64_t w = 0u; w < words; ++w) {
                    uint32_t v; memcpy(&v, from + 4u * w, 4u);
                    to[w * P + p] = v ^ 0x80808080u;
                }
            }
        }
    }
}

/* ⭐ SIXTEEN ANSWERS AS HALVES, nn's `nn_base__half__from_float` to the bit: `vcvtps2ph` rounds to nearest even with its own
 *   rounding named (not the MXCSR's), as nn's conversion does at every exponent — a half's subnormals, the carry out of the
 *   mantissa, the overflow to infinity — and passes an infinity or a NaN through, quietened, as nn's does. nn flags an overflow
 *   where a finite float became an infinity; here the same lanes. The `live` lanes stored; true where one overflowed.
 *   `MEASURED` that the bodies' bytes are the scalar answers' (measurements/2026-12-23_x86_onednn_spr.md: the timer's dumps
 *   and the bench's six modes against main's family). */
static X86_AVX2__ZZPRIVATE_AVX512 inline bool x86_avx2__zzpackage_halves16(uint16_t* to, __m512 a, __mmask16 live) {
    const __m256i h = _mm512_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm256_mask_storeu_epi16((void*)to, live, h);
    const __mmask16 infinite = _mm256_cmpeq_epi16_mask(_mm256_and_si256(h, _mm256_set1_epi16(0x7FFF)), _mm256_set1_epi16(0x7C00));
    const __mmask16 broken = _mm512_fpclass_ps_mask(a, 0x01 | 0x08 | 0x10 | 0x80);     /* a NaN or an infinity already */
    return (infinite & (__mmask16)~broken & live) != 0;
}

/* ⭐ THE TILE: `steps` runs of four columns of a panel (each run 32 rows' four levels, 128 bytes) against twelve pairs' four
 *   shifted integers a run (48 bytes); the sums from `sums[p · 32 + q]` (or from zero, `fresh`) and back to them. */
static X86_AVX2__ZZPRIVATE_VNNI inline void x86_avx2__zzprivate_panel_tile(const int8_t* panel, const uint8_t* x, uint64_t steps, int32_t* sums, bool fresh) {
#define X86_AVX2__ZZPRIVATE_PANEL_SUMS(p) \
    __m512i s##p##a = fresh ? _mm512_setzero_si512() : _mm512_loadu_si512((const void*)(sums + 32u * p)), \
            s##p##b = fresh ? _mm512_setzero_si512() : _mm512_loadu_si512((const void*)(sums + 32u * p + 16u))
    X86_AVX2__ZZPRIVATE_PANEL_SUMS(0); X86_AVX2__ZZPRIVATE_PANEL_SUMS(1); X86_AVX2__ZZPRIVATE_PANEL_SUMS(2); X86_AVX2__ZZPRIVATE_PANEL_SUMS(3);
    X86_AVX2__ZZPRIVATE_PANEL_SUMS(4); X86_AVX2__ZZPRIVATE_PANEL_SUMS(5); X86_AVX2__ZZPRIVATE_PANEL_SUMS(6); X86_AVX2__ZZPRIVATE_PANEL_SUMS(7);
    X86_AVX2__ZZPRIVATE_PANEL_SUMS(8); X86_AVX2__ZZPRIVATE_PANEL_SUMS(9); X86_AVX2__ZZPRIVATE_PANEL_SUMS(10); X86_AVX2__ZZPRIVATE_PANEL_SUMS(11);
#undef X86_AVX2__ZZPRIVATE_PANEL_SUMS
    for (uint64_t g = 0u; g < steps; ++g) {
        const __m512i w0 = _mm512_loadu_si512((const void*)(panel + 128u * g)), w1 = _mm512_loadu_si512((const void*)(panel + 128u * g + 64u));
        const uint8_t* xg = x + 48u * g;
#define X86_AVX2__ZZPRIVATE_PANEL_PAIR(p) do {                                                   \
        int32_t v; memcpy(&v, xg + 4u * p, 4u);                                                  \
        const __m512i q = _mm512_set1_epi32(v);                                                  \
        s##p##a = _mm512_dpbusd_epi32(s##p##a, q, w0); s##p##b = _mm512_dpbusd_epi32(s##p##b, q, w1); \
    } while (0)
        X86_AVX2__ZZPRIVATE_PANEL_PAIR(0); X86_AVX2__ZZPRIVATE_PANEL_PAIR(1); X86_AVX2__ZZPRIVATE_PANEL_PAIR(2); X86_AVX2__ZZPRIVATE_PANEL_PAIR(3);
        X86_AVX2__ZZPRIVATE_PANEL_PAIR(4); X86_AVX2__ZZPRIVATE_PANEL_PAIR(5); X86_AVX2__ZZPRIVATE_PANEL_PAIR(6); X86_AVX2__ZZPRIVATE_PANEL_PAIR(7);
        X86_AVX2__ZZPRIVATE_PANEL_PAIR(8); X86_AVX2__ZZPRIVATE_PANEL_PAIR(9); X86_AVX2__ZZPRIVATE_PANEL_PAIR(10); X86_AVX2__ZZPRIVATE_PANEL_PAIR(11);
#undef X86_AVX2__ZZPRIVATE_PANEL_PAIR
    }
#define X86_AVX2__ZZPRIVATE_PANEL_KEEP(p) \
    _mm512_storeu_si512((void*)(sums + 32u * p), s##p##a); _mm512_storeu_si512((void*)(sums + 32u * p + 16u), s##p##b)
    X86_AVX2__ZZPRIVATE_PANEL_KEEP(0); X86_AVX2__ZZPRIVATE_PANEL_KEEP(1); X86_AVX2__ZZPRIVATE_PANEL_KEEP(2); X86_AVX2__ZZPRIVATE_PANEL_KEEP(3);
    X86_AVX2__ZZPRIVATE_PANEL_KEEP(4); X86_AVX2__ZZPRIVATE_PANEL_KEEP(5); X86_AVX2__ZZPRIVATE_PANEL_KEEP(6); X86_AVX2__ZZPRIVATE_PANEL_KEEP(7);
    X86_AVX2__ZZPRIVATE_PANEL_KEEP(8); X86_AVX2__ZZPRIVATE_PANEL_KEEP(9); X86_AVX2__ZZPRIVATE_PANEL_KEEP(10); X86_AVX2__ZZPRIVATE_PANEL_KEEP(11);
#undef X86_AVX2__ZZPRIVATE_PANEL_KEEP
}

/* A row's levels summed: the integer `128 · Σ w` is taken from. */
static X86_AVX2__ZZPRIVATE_VNNI inline int32_t x86_avx2__zzprivate_panel_row_sum(const int8_t* row, uint64_t columns) {
    const __m512i ones = _mm512_set1_epi8(1);
    __m512i s = _mm512_setzero_si512();
    uint64_t k = 0u;
    for (; k + 64u <= columns; k += 64u) s = _mm512_dpbusd_epi32(s, ones, _mm512_loadu_si512((const void*)(row + k)));
    int32_t sum = _mm512_reduce_add_epi32(s);
    for (; k < columns; ++k) sum += row[k];
    return sum;
}

/* Columns `k0 … k0 + length` of 32 rows (`rows[q]`, none past the matrix's last: zeros) laid as the tile reads them: each run of
 *   four columns the 32 rows' four levels in the rows' order. */
static inline void x86_avx2__zzprivate_panel_lay(const int8_t* const* rows, uint64_t k0, uint64_t length, int8_t* panel) {
    uint32_t* to = (uint32_t*)(void*)panel;
    const uint64_t R = X86_AVX2__ZZPRIVATE_PANEL_ROWS, words = length / 4u;
    for (uint64_t q = 0u; q < R; ++q) {
        if (rows[q] == 0) { for (uint64_t w = 0u; w < words; ++w) to[w * R + q] = 0u; continue; }
        const int8_t* from = rows[q] + k0;
        for (uint64_t w = 0u; w < words; ++w) { uint32_t v; memcpy(&v, from + 4u * w, 4u); to[w * R + q] = v; }
    }
}

/* ⭐ THE GEMM, A POOL BLOCK A RUN OF THE CALL'S ROWS (every matrix's, one after another): 32 rows at a time — a tq8 matrix's staged
 *   levels, or the rows expanded into the thread's scratch —, each slice of their columns laid once as a panel and met by every
 *   group of twelve pairs, the sums kept between slices in the scratch. Every answer is its row's and its pair's alone. */
static X86_AVX2__ZZPRIVATE_VNNI void x86_avx2__zzpackage_panel_gemm(void* a) {
    const x86_avx2__tqint8_call* c = (const x86_avx2__tqint8_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), columns = c->cols, words = columns / 4u;
    const uint64_t R = X86_AVX2__ZZPRIVATE_PANEL_ROWS, P = X86_AVX2__ZZPRIVATE_PANEL_PAIRS, S = X86_AVX2__ZZPRIVATE_PANEL_SLICE;
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    uint64_t base = 0u;
    for (uint64_t i = 0u; i < c->count; base += c->m[i].out_rows, ++i) {
        const x86_avx2__tqint8_matrix* m = &c->m[i];
        if (t1 <= base || t0 >= base + m->out_rows || m->pairs == 0u) continue;
        const uint64_t ra = t0 > base ? t0 - base : 0u, rb = t1 - base < m->out_rows ? t1 - base : m->out_rows;
        const uint64_t groups = (m->pairs + P - 1u) / P, row_bytes = columns * m->d / 8u;
        const uint64_t own = m->levels != 0 ? 0u : R * columns;
        int8_t* room = x86_avx2__zzpackage_tqint8_scratch(own + R * S + groups * P * R * 4u);
        if (room == 0) { x86_avx2__zzpackage_tqint8_rows_generic(c, m, ra, rb); continue; }
        int8_t* panel = room + own;
        int32_t* sums = (int32_t*)(void*)(panel + R * S);
        const uint8_t* xu = c->xu + c->xu_at[i];
        for (uint64_t r0 = ra; r0 < rb; r0 += R) {
            const uint64_t live = rb - r0 < R ? rb - r0 : R;
            const int8_t* rows[X86_AVX2__ZZPRIVATE_PANEL_ROWS];
            int32_t shift[X86_AVX2__ZZPRIVATE_PANEL_ROWS];
            float scale[X86_AVX2__ZZPRIVATE_PANEL_ROWS];
            for (uint64_t q = 0u; q < R; ++q) {
                rows[q] = 0; shift[q] = 0; scale[q] = 0.0f;
                if (q >= live) continue;
                if (m->levels != 0) rows[q] = m->levels + (r0 + q) * columns;
                else {
                    int8_t* to = room + q * columns;
                    if (m->d == 4u) X86_AVX2__ZZPRIVATE_Q_512VNNI(expand4)(m->codes + (r0 + q) * row_bytes, to, columns);
                    else x86_avx2__zzpackage_tqint8_expand8(m->codes + (r0 + q) * row_bytes, to, columns);
                    rows[q] = to;
                }
                shift[q] = x86_avx2__zzprivate_panel_row_sum(rows[q], columns);
                scale[q] = nn_base__matrix__fast_int8_row_scale(x86_avx2__zzpackage_tqint8_scale_bits(m->luts, r0 + q));
            }
            for (uint64_t k0 = 0u; k0 < columns; k0 += S) {
                const uint64_t length = columns - k0 < S ? columns - k0 : S;
                x86_avx2__zzprivate_panel_lay(rows, k0, length, panel);
                for (uint64_t g = 0u; g < groups; ++g)
                    x86_avx2__zzprivate_panel_tile(panel, xu + (g * words + k0 / 4u) * 4u * P, length / 4u, sums + g * P * R, k0 == 0u);
            }
            if (m->out != 0) {
                /* halves, sixteen rows at a time: the integer less 128 · Σ w (wrapping, as above), then nn's float steps —
                 *   `(s_b · s_a) · (float) sum`, two products each rounded, no sum to fuse — and its half */
                bool over = false;
                for (uint64_t j = 0u; j < m->pairs; ++j) {
                    const __m512 sa = _mm512_set1_ps(c->sa[m->rows[2u * j] - c->x0]);
                    uint16_t* to = m->out + (uint64_t)m->rows[2u * j + 1u] * m->stride + r0;
                    for (uint64_t h = 0u; h < live; h += 16u) {
                        const __mmask16 lanes = live - h >= 16u ? (__mmask16)0xFFFFu : (__mmask16)((1u << (live - h)) - 1u);
                        const __m512i sum = _mm512_sub_epi32(_mm512_loadu_si512((const void*)(sums + j * R + h)),
                                                             _mm512_slli_epi32(_mm512_loadu_si512((const void*)(shift + h)), 7));
                        const __m512 answer = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scale + h), sa), _mm512_cvtepi32_ps(sum));
                        over = x86_avx2__zzpackage_halves16(to + h, answer, lanes) || over;
                    }
                }
                if (over) *c->over = NN__KERNELS__OVERFLOWED;
            } else {
                for (uint64_t j = 0u; j < m->pairs; ++j)
                    for (uint64_t q = 0u; q < live; ++q) {
                        const int32_t sum = (int32_t)((uint32_t)sums[j * R + q] - 128u * (uint32_t)shift[q]);
                        x86_avx2__zzpackage_tqint8_put(c, m, j, r0 + q, sum, scale[q]);
                    }
            }
        }
    }
}

/* ⛳ `SILVANN_CPU_INT8_PANEL=0` (internal) keeps the AVX-512 VNNI GEMM on `int8_tile.cuh`'s dot tile, to measure one against the other. */
static inline bool x86_avx2__zzprivate_panel_on(void) {
    static int on = -1;
    if (on < 0) {
        on = 1;
    }
    return on == 1;
}
/* Whether the call takes the panel — its pairs a row enough, the switch not off — and if so its pairs packed for the tile, on the
 *   pool; false where it does not, or there is no room for them (the call then takes the dot tile). */
static inline bool x86_avx2__zzpackage_panel_ready(x86_avx2__tqint8_call* c, uint64_t products) {
    const uint64_t P = X86_AVX2__ZZPRIVATE_PANEL_PAIRS;
    if (!x86_avx2__zzprivate_panel_on() || products < X86_AVX2__ZZPRIVATE_PANEL_FEW * c->total * c->cols) return false;
    uint64_t bytes = 0u, groups = 0u;
    for (uint64_t i = 0u; i < c->count; ++i) {
        c->xu_at[i] = bytes;
        const uint64_t g = (c->m[i].pairs + P - 1u) / P;
        groups += g; bytes += g * P * c->cols;
    }
    uint8_t* room = x86_avx2__zzprivate_panel_x_room(bytes);
    if (room == 0) return false;
    c->xu = room; c->xu_groups = groups;
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(groups), x86_avx2__zzprivate_panel_pack, c);
    return true;
}

#endif /* SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_INT8_PANEL_CUH */
