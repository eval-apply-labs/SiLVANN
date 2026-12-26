#ifndef SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_NN_CUH
#define SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_NN_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <immintrin.h>
#if defined(_MSC_VER) && defined(__clang__)
/* clang-cl's immintrin.h, like MSVC's, may leave out the AVX-512 headers a build without -mavx512f does not ask for;
 * the functions below ask for AVX-512 themselves (X86_AVX2__ZZPRIVATE_AVX512), so their headers are named here.
 * ASSUMED for clang 19 until a Windows build: unneeded there, harmless (each header is guarded). */
#include <avx512fintrin.h>
#include <avx512bwintrin.h>
#include <avx512dqintrin.h>
#include <avx512vnniintrin.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>                 /* memset: a zero as the memory's */
#include "../primitives/pool.cuh"   /* the threads the rows are spread over */

/* ══ ⭐⭐ OVERRIDES — THE DOORS THIS FAMILY RUNS FASTER THAN THE GENERIC BODY ══════════════════════════
 * ⚖ *"a for the family bodies"*, in *"a folder for primitives and one for overrides so it is clear what is
 * expected to run and what are performance upgrades"*. Each function here has its door's signature and
 * takes its place in nn's table (`x86_avx2__override_doors`, called from `../entry.cuh` once the table is
 * built). ⛳ EVERY ONE FALLS BACK TO nn's GENERIC DOOR for what it does not cover — another width, a row
 * that is not aligned — so an override can only ever be faster, never different in what it accepts, and
 * deleting this file loses nothing but speed.
 * The kernels are the ones measured in `scripts/tq_cpu_probe.c`
 * (`measurements/2026-09-27_avx2_expert_gemv.md`): at 4 bits the levels through `pshufb` and F16C, at 8
 * bits gathered; and the int8 route's levels through one `pshufb` and `pmaddubsw`. */

/* ── the rows of one call, spread over the pool: each block a contiguous run of rows ───────────────── */
typedef struct x86_avx2__gemv_call {
    uint16_t* out; const uint8_t* weights; const uint8_t* luts; uint64_t row_bytes, rows, cols, d;
    const float* xf;                 /* x widened to floats, once a call (the exact route) */
    const int8_t* xq; const float* xs;   /* x quantised in blocks of 32, once a call (the int8 route) */
    unsigned int* over;
    const float* up[3];              /* x laid in the unit partials' slot order, a depth each (the caller's thread's buffers) */
} x86_avx2__gemv_call;

static inline float x86_avx2__zzpackage_hsum(__m256 a) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    r = _mm_hadd_ps(r, r); r = _mm_hadd_ps(r, r);
    return _mm_cvtss_f32(r);
}
static inline float x86_avx2__zzpackage_row_scale(const uint8_t* scales, uint64_t r) {
    return _cvtsh_ss((uint16_t)((uint32_t)scales[r * 2u] | ((uint32_t)scales[r * 2u + 1u] << 8)));
}
/* A GEMM row's scale: its own, or none at 16 bits, where a code is the weight (the routers). */
static inline float x86_avx2__zzpackage_gemm_scale(const uint8_t* scales, uint64_t d, uint64_t r) {
    return d == 16u ? 1.0f : x86_avx2__zzpackage_row_scale(scales, r);
}
static inline void x86_avx2__zzpackage_write(const x86_avx2__gemv_call* c, uint64_t r, float sum) {
    c->out[r] = nn_base__half__from_float(sum, c->over);
}
/* The block's rows: an even share of them, by the pool's block number. */
static inline void x86_avx2__zzpackage_rows(const x86_avx2__gemv_call* c, uint64_t* r0, uint64_t* r1) {
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    *r0 = c->rows * b / n; *r1 = c->rows * (b + 1u) / n;
}

static float x86_avx2__zzprivate_levels8[256];

/* 16 bits: a code is the weight as a half, and the row has no scale (the routers). The GEMM's dot, as dot4 and dot8 are. */
static inline float x86_avx2__zzprivate_dot16(const uint16_t* row, const float* xf, uint64_t columns) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (uint64_t k = 0; k < columns; k += 32u) {
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + k))),       _mm256_loadu_ps(xf + k),       a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + k + 8u))),  _mm256_loadu_ps(xf + k + 8u),  a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + k + 16u))), _mm256_loadu_ps(xf + k + 16u), a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + k + 24u))), _mm256_loadu_ps(xf + k + 24u), a3);
    }
    return x86_avx2__zzpackage_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

/* ── the int8 route: nn's definition (`kernels.cuh`), x quantised once a call ─────────────────────── */
static void x86_avx2__zzprivate_int8_4(void* a) {
    const x86_avx2__gemv_call* c = (const x86_avx2__gemv_call*)a;
    const int8_t* lev = nn_base__turboquant__levels_int8(4u);
    const __m256i t8 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)lev));
    const __m128i fifteen = _mm_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    uint64_t r0, r1; x86_avx2__zzpackage_rows(c, &r0, &r1);
    for (uint64_t r = r0; r < r1; ++r) {
        const uint8_t* row = c->weights + r * c->row_bytes;
        __m256 acc = _mm256_setzero_ps();
        for (uint64_t k = 0; k < c->cols; k += 32u) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(row + k / 2u));
            const __m128i lo = _mm_and_si128(v, fifteen), hi = _mm_and_si128(_mm_srli_epi16(v, 4), fifteen);
            const __m256i w = _mm256_shuffle_epi8(t8, _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)));
            const __m256i xq = _mm256_loadu_si256((const __m256i*)(c->xq + k));
            const __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(xq, w));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones)), _mm256_set1_ps(c->xs[k / 32u]), acc);
        }
        x86_avx2__zzpackage_write(c, r, x86_avx2__zzpackage_hsum(acc) * x86_avx2__zzpackage_row_scale(c->luts, r) / 127.0f);
    }
}

/* ── the call's own scratch: x widened or quantised, grown as needed, one a calling thread ─────────── */
static __thread float*  x86_avx2__zzpackage_xf = 0;
static __thread int8_t* x86_avx2__zzpackage_xq = 0;
static __thread float*  x86_avx2__zzpackage_xs = 0;
static __thread uint64_t x86_avx2__zzprivate_x_room = 0;
static __thread float*   x86_avx2__zzprivate_rows_room = 0;
static __thread uint64_t x86_avx2__zzprivate_rows_room_n = 0;

/* ⛔ AND GIVEN BACK WHEN ITS THREAD ENDS. The engine runs a launch's blocks on threads it starts for that launch and joins
 *   after it (`engine__launch__spread`), so a scratch a thread keeps lasts one launch, and kept past it is lost: `MEASURED`
 *   2026-10-14 on node03 (measurements/2026-10-14_v080rc1_on_node03.md), the 35B with its experts on the CPU lost 4.6 MB a
 *   prompt's chunk and 37 KB a token, without end. A key's destructor frees a thread's scratch as the thread ends; the
 *   family is never unloaded, so the destructor outlives every thread that names it. */
static sys_os__key   x86_avx2__zzprivate_scratch_key;
static sys_os__once x86_avx2__zzprivate_scratch_once = SYS_OS__ONCE_INIT;
static void x86_avx2__zzprivate_scratch_free(void* held) {
    (void)held;
    sys_os__memory__aligned_free(x86_avx2__zzpackage_xf);
    sys_os__memory__aligned_free(x86_avx2__zzpackage_xq); sys_os__memory__aligned_free(x86_avx2__zzpackage_xs);
    sys_os__memory__aligned_free(x86_avx2__zzprivate_rows_room);
    x86_avx2__zzpackage_xf = 0; x86_avx2__zzpackage_xq = 0; x86_avx2__zzpackage_xs = 0;
    x86_avx2__zzprivate_x_room = 0; x86_avx2__zzprivate_rows_room = 0; x86_avx2__zzprivate_rows_room_n = 0;
}
static void x86_avx2__zzprivate_scratch_key_make(void) {
    (void)sys_os__key__make(&x86_avx2__zzprivate_scratch_key, x86_avx2__zzprivate_scratch_free);
}
static inline void x86_avx2__zzprivate_scratch_held(void) {
    sys_os__once__run(&x86_avx2__zzprivate_scratch_once, x86_avx2__zzprivate_scratch_key_make);
    sys_os__key__set(x86_avx2__zzprivate_scratch_key, (void*)1);
}

static inline bool x86_avx2__zzpackage_x_room_for(uint64_t columns) {
    if (columns <= x86_avx2__zzprivate_x_room) return true;
    x86_avx2__zzprivate_scratch_held();
    sys_os__memory__aligned_free(x86_avx2__zzpackage_xf);
    sys_os__memory__aligned_free(x86_avx2__zzpackage_xq); sys_os__memory__aligned_free(x86_avx2__zzpackage_xs);
    x86_avx2__zzpackage_xf = (float*)sys_os__memory__aligned(64, ((columns * 4u + 63u) / 64u) * 64u);
    x86_avx2__zzpackage_xq = (int8_t*)sys_os__memory__aligned(64, ((columns + 63u) / 64u) * 64u);
    x86_avx2__zzpackage_xs = (float*)sys_os__memory__aligned(64, ((columns / 32u * 4u + 64u) / 64u) * 64u);
    x86_avx2__zzprivate_x_room = (x86_avx2__zzpackage_xf && x86_avx2__zzpackage_xq && x86_avx2__zzpackage_xs)
                               ? columns : 0u;
    return x86_avx2__zzprivate_x_room != 0u;
}

/* ⛳ A GEMM'S DECODED ROWS IN A SCRATCH OF THE THREAD'S OWN, kept and grown across calls and fetched once a tile: six rows
 *   of 32,768 columns are 768 KiB, no size for a stack frame — one is probed a page at a time on every call where GCC's
 *   stack-clash protection is on (by default here), and an array sized at run time is not portable C++. Null when there is
 *   no room, and the tile then takes its rows from the codes. */
static inline float* x86_avx2__zzprivate_rows_scratch(uint64_t floats) {
    if (floats > x86_avx2__zzprivate_rows_room_n) {
        x86_avx2__zzprivate_scratch_held();
        sys_os__memory__aligned_free(x86_avx2__zzprivate_rows_room);
        x86_avx2__zzprivate_rows_room = (float*)sys_os__memory__aligned(64, ((floats * 4u + 63u) / 64u) * 64u);
        x86_avx2__zzprivate_rows_room_n = x86_avx2__zzprivate_rows_room ? floats : 0u;
    }
    return x86_avx2__zzprivate_rows_room;
}

/* ── THE AVX-512 BODIES (below, ▶ `THE SAME DOORS ON AVX-512`), and whether they are installed ─────────────── */
/* ⛳ TUNED FOR THE AVX-512 CORES, as well as compiled for them: under generic tuning GCC folds a load into every FMA that
 *   uses it, so the GEMM's tile loaded each `x` once a row and ran out of loads — `MEASURED` (the tile alone, 4 threads,
 *   12 experts 1024 x 2048, 16 pairs): 250 GFLOP/s generic, 294 tuned. Tuning orders and picks instructions; any processor
 *   with the four extensions runs the code. */
#define X86_AVX2__ZZPRIVATE_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,tune=skylake-avx512")))
static bool x86_avx2__zzpackage_wide = false;    /* the processor has AVX-512 F, BW, VL and DQ, and it was not refused */
static bool x86_avx2__zzprivate_wide8 = false;   /* ...and the 8-bit levels are symmetric, as the 8-bit bodies need */
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_exact_512(void* a);
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_groups_512(void* a);
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_groups_sum_512(void* a);
static void x86_avx2__zzprivate_exact(void* a);
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_expert_rows_512(void* a);
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_expert_groups_512(void* a);
/* ⭐ THE INT8 GEMV'S BODY, AND ITS VNNI BUILD — one text, `int8_512.cuh`, built twice under these names (▶ where it is
 *   included). VNNI does a multiply-add of bytes in one instruction where AVX-512 takes three, the same sums. */
#define X86_AVX2__ZZPRIVATE_VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,tune=skylake-avx512")))
#define X86_AVX2__ZZPRIVATE_I8_512(name)  x86_avx2__zzpackage_##name##_512
#define X86_AVX2__ZZPRIVATE_I8_VNNI(name) x86_avx2__zzpackage_##name##_vnni
static bool x86_avx2__zzpackage_vnni = false;    /* ...and AVX-512 VNNI, and `SILVANN_CPU_VNNI` is not `0` */
static X86_AVX2__ZZPRIVATE_AVX512 void X86_AVX2__ZZPRIVATE_I8_512(int8_4)(void* a);
static X86_AVX2__ZZPRIVATE_VNNI void X86_AVX2__ZZPRIVATE_I8_VNNI(int8_4)(void* a);
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_split_512(float* to, const uint16_t* x, uint64_t n);

/* `n` halves of `x` widened into `xf`. */
static inline void x86_avx2__zzprivate_widen_x(const uint16_t* values, uint64_t length) {
    for (uint64_t k = 0; k < length; ++k) x86_avx2__zzpackage_xf[k] = _cvtsh_ss(values[k]);
}
/* How many blocks to cut a call's rows into: a few a thread, so a slow one does not hold the rest.
 * ⛔⛔ NEVER NONE: a socket's pool is sized at boot to the cores then free, and on a busy machine that is ZERO — its
 *   thread count then 0, and `4 × 0` blocks is a launch that computes NOTHING. `MEASURED` (NN-59, 2026-10-06): booted
 *   beside a busy card or busy CPUs, GLM's experts on the CPUs were silently skipped — the layer added whatever its
 *   output buffer held — and the decode came out different, and exactly repeatable, against a quiet boot's. With an
 *   empty pool the caller runs the blocks itself (▶ `x86_avx2__zzprivate_run_body`), slowly and correctly. */
static inline uint32_t x86_avx2__zzpackage_blocks_for(uint64_t rows) {
    const uint32_t threads = x86_avx2__zzpackage_threads();
    const uint64_t want = 4ull * (threads > 0u ? threads : 1u);
    return (uint32_t)(rows < want ? rows : want);
}

/* ── the GEMV's rows in units of 64, a block a run of whole units (▶ `NN-290's ORDER` below) ── */
#define X86_AVX2__ZZPRIVATE_UNIT     64u
#define X86_AVX2__ZZPRIVATE_UNIT_512 64u
static inline uint64_t x86_avx2__zzprivate_unit(void) {
    return x86_avx2__zzpackage_wide ? X86_AVX2__ZZPRIVATE_UNIT_512 : X86_AVX2__ZZPRIVATE_UNIT;
}
static inline uint64_t x86_avx2__zzprivate_units(uint64_t rows, uint64_t unit) { return (rows + unit - 1u) / unit; }
/* The plain GEMV's unit on AVX-512. */
static inline uint64_t x86_avx2__zzprivate_exact_unit_512(void) { return X86_AVX2__ZZPRIVATE_UNIT_512; }
/* The block's units: an even share of them, by the pool's block number. */
static inline void x86_avx2__zzprivate_block_units(uint64_t units, uint64_t* u0, uint64_t* u1) {
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    *u0 = units * b / n; *u1 = units * (b + 1u) / n;
}

/* ══ ⭐⭐ NN-290's ORDER — UNIT PARTIALS AT P = 64 ════════════════════════════════════════════════════════════════════
 * ⚖ 2026-12-18 *"go with P=64"*: a row's 4-byte units — 8 columns at 4 bits, 4 at 8, 2 at 16 — dealt round-robin to 64
 *   partials, unit u to partial u mod 64; each partial an fma chain from +0 over its units in order, a unit's columns in
 *   order; then partial[i] += partial[i + h] for h = 32, 16, 8, 4, 2, 1; × the row's scale (none at 16 bits), rounded to a
 *   half once. The weighted sum onto a residual: acc = fma(dot · scale, w, acc) over the group's matrices in order from
 *   +0, then half(residual + acc). nn's reference, every family's to the bit.
 * ⛳ A ROW'S LOADS ARE ITS PARTIALS: the codes lie row-major, and a load of a row's consecutive bytes is consecutive units —
 *   on AVX2 a 32-byte load is 8 units and load n feeds partial vector n mod 8; on AVX-512 a 64-byte load is 16 units and
 *   load m feeds partial vector m mod 4 — so a row is read in order, as it lies, and each lane's chain is one partial's.
 *   `x` is laid once a call in the slots' order — for load m and a unit's column i the lanes' values contiguous — so a
 *   column of a load's units is one vector load of `x` (`up_x`, a buffer a depth, the calling thread's), and 0 past the
 *   row's units (a code there reads as 0 and adds ±0 to its partial, which is never −0).
 * ⛳ A ROW'S CONSECUTIVE LOADS IN FLIGHT TOGETHER: a unit's columns are one partial's dependent chain, so a row's next
 *   loads — the other partial vectors' — are decoded together and their fmas interleaved column by column, AVX2 four at a
 *   time, AVX-512 all four of a row's vectors; each vector takes the same fmas in the same order.
 * `MEASURED` (measurements/2026-12-17_nn290_x86_avx2_precision.md, precision, a W-2123): P = 16 waits on its chains, 32
 *   and 64 stream; a row at a time with its loads interleaved is faster on the models' shapes than codes laid in 64-row
 *   blocks or rows swept several at once, and the 35B decodes 8.56 tokens/s on the CPU alone. */
#define X86_AVX2__ZZPRIVATE_P 64u      /* the partials (NN-290) */
#define X86_AVX2__ZZPRIVATE_INLINED __attribute__((always_inline))   /* a row kernel inlined into its caller */
static __thread float* x86_avx2__zzprivate_up_x[3] = { 0, 0, 0 };   /* the calling thread's, as `xf` is; a call carries them */
static __thread uint64_t x86_avx2__zzprivate_up_room = 0;
static inline uint64_t x86_avx2__zzprivate_up_stride(uint64_t d, uint64_t columns) {   /* a segment's floats, whole loads */
    const uint64_t g = 16u * (32u / d);
    return (columns + g - 1u) / g * g;
}
static inline uint32_t x86_avx2__zzprivate_up_index(uint64_t d) { return d == 4u ? 0u : d == 8u ? 1u : 2u; }
/* `segments` runs of `columns` widened values at `xf`, each laid in the slots' order for every depth `ds` names (a bit a depth). */
static void x86_avx2__zzprivate_up_lay(const float* xf, uint64_t segments, uint64_t columns, uint32_t ds) {
    const uint64_t need = segments * x86_avx2__zzprivate_up_stride(4u, columns);
    if (need > x86_avx2__zzprivate_up_room) {
        for (int i = 0; i < 3; ++i) {
            sys_os__memory__aligned_free(x86_avx2__zzprivate_up_x[i]);
            x86_avx2__zzprivate_up_x[i] = (float*)sys_os__memory__aligned(64, need * 4u);
        }
        x86_avx2__zzprivate_up_room = need;
    }
    for (uint64_t d = 4u; d <= 16u; d *= 2u) {
        if ((ds & (uint32_t)d) == 0u) continue;
        const uint64_t k = 32u / d, units = columns / k, stride = x86_avx2__zzprivate_up_stride(d, columns);
        float* o = x86_avx2__zzprivate_up_x[x86_avx2__zzprivate_up_index(d)];
        for (uint64_t sgm = 0; sgm < segments; ++sgm) {
            const float* x = xf + sgm * columns; float* to = o + sgm * stride;
            for (uint64_t g = 0; g * 16u < units; ++g)
                for (uint64_t i = 0; i < k; ++i)
                    for (uint64_t j = 0; j < 16u; ++j) {
                        const uint64_t u = 16u * g + j;
                        to[(g * k + i) * 16u + j] = u < units ? x[u * k + i] : 0.0f;
                    }
        }
    }
}
/* a worker's x for segment `seg` of a call: the laid x the call carries */
#define X86_AVX2__ZZPRIVATE_XARG(c, d, seg) ((c)->up[x86_avx2__zzprivate_up_index(d)] + (seg) * x86_avx2__zzprivate_up_stride((d), (c)->cols))

/* ⭐ THE EXACT GEMV: 4, 8 and 16 bits with whole 32-column runs and a row a multiple of 16 bytes, in NN-290's order;
 *   anything else is the generic door. */
static void nn_x86_avx2__vector__matrix_multiply_vector_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                               uint64_t scales_room, const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t columns,
                                               unsigned int* overflowed) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(bits, columns);
    const bool fits = (bits == 4u || bits == 8u || bits == 16u) && columns % 32u == 0u && row_bytes % 16u == 0u
                   && row_bytes != 0u && rows <= weights_room / row_bytes && (bits == 16u || rows <= scales_room / 2u)
                   && x86_avx2__zzpackage_x_room_for(columns);
    if (!fits) { nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed); return; }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_widen_x(values, columns);
    x86_avx2__zzprivate_up_lay(x86_avx2__zzpackage_xf, 1u, columns, (uint32_t)bits);
    x86_avx2__gemv_call c = { out, weights, scales, row_bytes, rows, columns, bits, x86_avx2__zzpackage_xf, 0, 0, overflowed };
    for (int i = 0; i < 3; ++i) c.up[i] = x86_avx2__zzprivate_up_x[i];
    const uint64_t unit = x86_avx2__zzpackage_wide ? x86_avx2__zzprivate_exact_unit_512() : X86_AVX2__ZZPRIVATE_UNIT;
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(x86_avx2__zzprivate_units(rows, unit)),
                            x86_avx2__zzpackage_wide ? x86_avx2__zzprivate_exact_512 : x86_avx2__zzprivate_exact, &c);
}

/* A block `x[0..n)` quantised into `q` as nn's definition says — its largest magnitude over 127 the scale, each element
 * divided by it and rounded half away from zero — `n` a whole number of 32s; its scale answered. */
static inline float x86_avx2__zzprivate_quantise_run(const uint16_t* values, int8_t* query, uint32_t length) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 mx = _mm256_setzero_ps();
    for (uint32_t k = 0; k < length; k += 8u)
        mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(values + k))), absmask));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float m = _mm_cvtss_f32(m4), inv = m > 0.0f ? 127.0f / m : 0.0f;
    const __m256 vinv = _mm256_set1_ps(inv), half = _mm256_set1_ps(0.5f);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (uint32_t k = 0; k < length; k += 32u) {
        __m256i v[4];
        for (uint32_t i = 0; i < 4u; ++i) {
            const __m256 t = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(values + k + 8u * i))), vinv);
            /* half away from zero: the magnitude plus a half, truncated, the sign put back */
            v[i] = _mm256_sign_epi32(_mm256_cvttps_epi32(_mm256_add_ps(_mm256_and_ps(t, absmask), half)), _mm256_castps_si256(t));
        }
        const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3]));
        _mm256_storeu_si256((__m256i*)(query + k), _mm256_permutevar8x32_epi32(p, order));
    }
    return m / 127.0f;
}

/* `x` quantised a block of 32 at a time into the call's scratch, as nn's int8 gemv says. */
static inline void x86_avx2__zzprivate_quantise_x(const uint16_t* values, uint64_t columns) {
    for (uint64_t b = 0; b < columns / 32u; ++b)
        x86_avx2__zzpackage_xs[b] = x86_avx2__zzprivate_quantise_run(values + b * 32u, x86_avx2__zzpackage_xq + b * 32u, 32u);
}

/* ⭐ THE int8 GEMV: 4 bits (the levels through one `pshufb`); anything else is the generic door. x is
 *   quantised here exactly as nn's definition says — blocks of 32, max|x|/127, half away from zero. */
static void nn_x86_avx2__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                    uint64_t scales_room, const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t columns,
                                                    unsigned int* overflowed) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(bits, columns);
    const bool fits = bits == 4u && columns % 32u == 0u && row_bytes % 16u == 0u
                   && row_bytes != 0u && rows <= weights_room / row_bytes && rows <= scales_room / 2u
                   && x86_avx2__zzpackage_x_room_for(columns);
    if (!fits) { nn_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed); return; }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_quantise_x(values, columns);
    x86_avx2__gemv_call c = { out, weights, scales, row_bytes, rows, columns, bits, 0, x86_avx2__zzpackage_xq, x86_avx2__zzpackage_xs, overflowed };
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(rows),
                            x86_avx2__zzpackage_vnni ? X86_AVX2__ZZPRIVATE_I8_VNNI(int8_4) : x86_avx2__zzpackage_wide ? X86_AVX2__ZZPRIVATE_I8_512(int8_4)
                            : x86_avx2__zzprivate_int8_4, &c);
}

/* ══ ⭐⭐ THE LAYER'S OTHER DOORS — the grouped gemvs, the rotation, the DeltaNet step ═════════════════════════
 * ⚖ *"lets also do the avx2 bodies for the CPU family"*. `MEASURED` before them: a 35B token on this
 * family 333 ms, against ~22 ms for the bytes it reads — these four were nn's generic bodies. */

/* One row's product over `cols`, at 4 and at 8 bits, with `xf` the activation widened to floats. */
static inline float x86_avx2__zzprivate_dot4(const uint8_t* row, const float* xf, uint64_t columns, __m256i tlo, __m256i thi) {
    const __m128i fifteen = _mm_set1_epi8(15);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (uint64_t k = 0; k < columns; k += 32u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(row + k / 2u));
        const __m128i lo = _mm_and_si128(v, fifteen), hi = _mm_and_si128(_mm_srli_epi16(v, 4), fifteen);
        const __m256i idx = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
        const __m256i bl = _mm256_shuffle_epi8(tlo, idx), bh = _mm256_shuffle_epi8(thi, idx);
        const __m256i h0 = _mm256_unpacklo_epi8(bl, bh), h1 = _mm256_unpackhi_epi8(bl, bh);
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(h0)),      _mm256_loadu_ps(xf + k),       a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(h1)),      _mm256_loadu_ps(xf + k + 8u),  a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(h0, 1)), _mm256_loadu_ps(xf + k + 16u), a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(h1, 1)), _mm256_loadu_ps(xf + k + 24u), a3);
    }
    return x86_avx2__zzpackage_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}
/* ⛳ FOUR GATHERS AND FOUR SUMS A STEP of 32 columns (the fit check holds `cols` to whole runs of 32): with two, each sum
 *   waited on the FMA before it and the gathers could not overlap — `MEASURED` on the 35B on the CPU alone, ▶ the commit. */
static inline float x86_avx2__zzprivate_dot8(const uint8_t* row, const float* xf, uint64_t columns) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (uint64_t k = 0; k < columns; k += 32u) {
        const __m128i b = _mm_loadu_si128((const __m128i*)(row + k)), c = _mm_loadu_si128((const __m128i*)(row + k + 16u));
        const __m256i i0 = _mm256_cvtepu8_epi32(b), i1 = _mm256_cvtepu8_epi32(_mm_srli_si128(b, 8));
        const __m256i i2 = _mm256_cvtepu8_epi32(c), i3 = _mm256_cvtepu8_epi32(_mm_srli_si128(c, 8));
        a0 = _mm256_fmadd_ps(_mm256_i32gather_ps(x86_avx2__zzprivate_levels8, i0, 4), _mm256_loadu_ps(xf + k), a0);
        a1 = _mm256_fmadd_ps(_mm256_i32gather_ps(x86_avx2__zzprivate_levels8, i1, 4), _mm256_loadu_ps(xf + k + 8u), a1);
        a2 = _mm256_fmadd_ps(_mm256_i32gather_ps(x86_avx2__zzprivate_levels8, i2, 4), _mm256_loadu_ps(xf + k + 16u), a2);
        a3 = _mm256_fmadd_ps(_mm256_i32gather_ps(x86_avx2__zzprivate_levels8, i3, 4), _mm256_loadu_ps(xf + k + 24u), a3);
    }
    return x86_avx2__zzpackage_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}
static inline void x86_avx2__zzpackage_tables4(__m256i* tlo, __m256i* thi) {
    const uint16_t* lev = nn_base__turboquant__levels(4u);
    uint8_t lo_b[16], hi_b[16];
    for (int i = 0; i < 16; ++i) { lo_b[i] = (uint8_t)lev[i]; hi_b[i] = (uint8_t)(lev[i] >> 8); }
    *tlo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)lo_b));
    *thi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)hi_b));
}

/* A unit's rows from `r0`: row `r0 + l` at `at[l]`, the matrix's last row standing in past its end. */
static inline void x86_avx2__zzprivate_unit_rows(const uint8_t** at, const uint8_t* codes, uint64_t row_bytes, uint64_t rows,
                                                 uint64_t r0, uint32_t n) {
    for (uint32_t l = 0; l < n; ++l) at[l] = codes + (r0 + l < rows ? r0 + l : rows - 1u) * row_bytes;
}
/* A scalar product into its sum, one fused multiply-add — never left to the compiler to contract or not. */
static inline float x86_avx2__zzprivate_fma(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

/* 16 bits: a load's low halves then its high halves */
static inline __m256i x86_avx2__zzprivate_il_group16(__m256i v) {
    const __m256i g16 = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    return _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v, g16), 0xD8);
}
static inline __m256 x86_avx2__zzprivate_il_col16(__m256i y, uint32_t i) {
    return _mm256_cvtph_ps(i ? _mm256_extracti128_si256(y, 1) : _mm256_castsi256_si128(y));
}
/* load `n`'s x: its 64-byte group n / 2, its half n % 2, column `i` of the units */
static inline const float* x86_avx2__zzprivate_il_x(const float* xp, uint64_t k, uint64_t n) { return xp + (n / 2u) * k * 16u + 8u * (n % 2u); }
/* AVX2: a row a step of 8 consecutive 32-byte loads — every partial vector once, statically indexed — taken in halves of
 * 4 loads whose fmas interleave column by column. The 4-bit levels straight from the codes by two `vpermps` and a blend
 * on the nibble's top bit, 8 bits gathered from the codes (the gather picks the byte), 16 bits a load's halves widened. */
static inline __m256 x86_avx2__zzprivate_il2_lev4(__m256i v, uint32_t i, __m256 l0, __m256 l1) {
    const __m256i ix = _mm256_srli_epi32(v, (int)(4u * i));
    return _mm256_blendv_ps(_mm256_permutevar8x32_ps(l0, ix), _mm256_permutevar8x32_ps(l1, ix),
                            _mm256_castsi256_ps(_mm256_slli_epi32(v, (int)(28u - 4u * i))));
}
static inline __m256 x86_avx2__zzprivate_il2_lev8(__m256i v, uint32_t i) {
    return _mm256_i32gather_ps(x86_avx2__zzprivate_levels8, _mm256_and_si256(_mm256_srli_epi32(v, (int)(8u * i)), _mm256_set1_epi32(255)), 4);
}
static inline X86_AVX2__ZZPRIVATE_INLINED float x86_avx2__zzprivate_up_row_il2(uint64_t d, const uint8_t* row, const float* xp, uint64_t units,
                                                                             __m256 l0, __m256 l1) {
    const uint32_t NV = X86_AVX2__ZZPRIVATE_P / 8, IL = NV < 4u ? NV : 4u;
    const uint64_t k = 32u / d, loads = (units + 7u) / 8u, full = units / 8u;
    __m256 acc[X86_AVX2__ZZPRIVATE_P / 8];
    for (uint32_t a = 0; a < NV; ++a) acc[a] = _mm256_setzero_ps();
    uint64_t n = 0;
    for (; n + NV <= full; n += NV) {
#pragma GCC unroll 8
        for (uint32_t s0 = 0; s0 < NV; s0 += IL) {
            __m256i v[4];
#pragma GCC unroll 4
            for (uint32_t a = 0; a < IL; ++a) v[a] = _mm256_loadu_si256((const __m256i*)(const void*)(row + 32u * (n + s0 + a)));
            _mm_prefetch((const char*)(row + 32u * (n + s0) + 1024u), _MM_HINT_T0);
            if (IL > 2u) _mm_prefetch((const char*)(row + 32u * (n + s0) + 1088u), _MM_HINT_T0);
            if (d == 4u) {
#pragma GCC unroll 8
                for (uint32_t i = 0; i < 8u; ++i)
#pragma GCC unroll 4
                    for (uint32_t a = 0; a < IL; ++a)
                        acc[s0 + a] = _mm256_fmadd_ps(x86_avx2__zzprivate_il2_lev4(v[a], i, l0, l1),
                                                      _mm256_loadu_ps(x86_avx2__zzprivate_il_x(xp, k, n + s0 + a) + 16u * i), acc[s0 + a]);
            } else if (d == 8u) {
#pragma GCC unroll 4
                for (uint32_t i = 0; i < 4u; ++i)
#pragma GCC unroll 4
                    for (uint32_t a = 0; a < IL; ++a)
                        acc[s0 + a] = _mm256_fmadd_ps(x86_avx2__zzprivate_il2_lev8(v[a], i),
                                                      _mm256_loadu_ps(x86_avx2__zzprivate_il_x(xp, k, n + s0 + a) + 16u * i), acc[s0 + a]);
            } else {
                __m256i y[4];
#pragma GCC unroll 4
                for (uint32_t a = 0; a < IL; ++a) y[a] = x86_avx2__zzprivate_il_group16(v[a]);
#pragma GCC unroll 2
                for (uint32_t i = 0; i < 2u; ++i)
#pragma GCC unroll 4
                    for (uint32_t a = 0; a < IL; ++a)
                        acc[s0 + a] = _mm256_fmadd_ps(x86_avx2__zzprivate_il_col16(y[a], i),
                                                      _mm256_loadu_ps(x86_avx2__zzprivate_il_x(xp, k, n + s0 + a) + 16u * i), acc[s0 + a]);
            }
        }
    }
    for (; n < loads; ++n) {   /* the rest a load at a time, a partial last one masked (its x past the units 0) */
        const uint64_t left = units - 8u * n;
        const int valid = (int)(left < 8u ? left : 8u);
        const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(valid), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        const __m256i v = _mm256_maskload_epi32((const int*)(const void*)(row + 32u * n), mask);
        const float* x = x86_avx2__zzprivate_il_x(xp, k, n);
        __m256 s = acc[n % NV];
        if (d == 4u)      for (uint32_t i = 0; i < 8u; ++i) s = _mm256_fmadd_ps(x86_avx2__zzprivate_il2_lev4(v, i, l0, l1), _mm256_loadu_ps(x + 16u * i), s);
        else if (d == 8u) for (uint32_t i = 0; i < 4u; ++i) s = _mm256_fmadd_ps(x86_avx2__zzprivate_il2_lev8(v, i), _mm256_loadu_ps(x + 16u * i), s);
        else { const __m256i y = x86_avx2__zzprivate_il_group16(v);
               for (uint32_t i = 0; i < 2u; ++i) s = _mm256_fmadd_ps(x86_avx2__zzprivate_il_col16(y, i), _mm256_loadu_ps(x + 16u * i), s); }
        acc[n % NV] = s;
    }
    for (uint32_t h = NV / 2u; h >= 1u; h /= 2u) for (uint32_t i = 0; i < h; ++i) acc[i] = _mm256_add_ps(acc[i], acc[i + h]);
    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc[0]), _mm256_extractf128_ps(acc[0], 1));
    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
}
/* ⭐ A UNIT'S DOTS: rows `r0 … r0 + 64` of a `d`-bit matrix (4, 8 or 16) against `xp`, the call's `x` laid in the slots'
 *   order (▶ `up_lay`), each in NN-290's order, before the scale. */
static void x86_avx2__zzprivate_lanes(float* dots, uint64_t d, const uint8_t* codes, uint64_t row_bytes, uint64_t rows, uint64_t r0,
                                      const float* xp) {
    float lf[16]; const uint16_t* lv = nn_base__turboquant__levels(4u);
    for (int i = 0; i < 16; ++i) lf[i] = _cvtsh_ss(lv[i]);
    const __m256 l0 = _mm256_loadu_ps(lf), l1 = _mm256_loadu_ps(lf + 8);
    const uint64_t units = row_bytes / 4u;
    const uint8_t* at[X86_AVX2__ZZPRIVATE_UNIT];
    x86_avx2__zzprivate_unit_rows(at, codes, row_bytes, rows, r0, X86_AVX2__ZZPRIVATE_UNIT);
    for (uint32_t l = 0; l < X86_AVX2__ZZPRIVATE_UNIT && r0 + l < rows; ++l)
        dots[l] = x86_avx2__zzprivate_up_row_il2(d, at[l], xp, units, l0, l1);
}

/* the plain GEMV: each unit's dots × their rows' scales, a half each */
static void x86_avx2__zzprivate_exact(void* a) {
    const x86_avx2__gemv_call* c = (const x86_avx2__gemv_call*)a;
    uint64_t u0, u1; x86_avx2__zzprivate_block_units(x86_avx2__zzprivate_units(c->rows, X86_AVX2__ZZPRIVATE_UNIT), &u0, &u1);
    float dots[X86_AVX2__ZZPRIVATE_UNIT];
    for (uint64_t u = u0; u < u1; ++u) {
        const uint64_t r0 = u * X86_AVX2__ZZPRIVATE_UNIT;
        x86_avx2__zzprivate_lanes(dots, c->d, c->weights, c->row_bytes, c->rows, r0, X86_AVX2__ZZPRIVATE_XARG(c, c->d, 0u));
        for (uint64_t l = 0; l < X86_AVX2__ZZPRIVATE_UNIT && r0 + l < c->rows; ++l)
            x86_avx2__zzpackage_write(c, r0 + l, c->d == 16u ? dots[l] : dots[l] * x86_avx2__zzpackage_row_scale(c->luts, r0 + l));
    }
}

typedef struct x86_avx2__groups_call {
    uint16_t* out; nn__matrix_groups g; const float* xf; const uint16_t* w; const uint16_t* residual;
    uint64_t rows, cols; unsigned int* over;
    const float* up[3];
} x86_avx2__groups_call;

/* the gate_ups: every group's rows against one `x`, the call's units counted group after group — a block a run of them */
static void x86_avx2__zzprivate_groups(void* a) {
    const x86_avx2__groups_call* c = (const x86_avx2__groups_call*)a;
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < c->g.count; ++i) units += x86_avx2__zzprivate_units(c->g.rows[i], X86_AVX2__ZZPRIVATE_UNIT);
    uint64_t t0, t1; x86_avx2__zzprivate_block_units(units, &t0, &t1);
    float dots[X86_AVX2__ZZPRIVATE_UNIT];
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ++t) {
        while (t >= base + x86_avx2__zzprivate_units(c->g.rows[i], X86_AVX2__ZZPRIVATE_UNIT)) {
            base += x86_avx2__zzprivate_units(c->g.rows[i], X86_AVX2__ZZPRIVATE_UNIT); ++i;
        }
        const uint64_t r0 = (t - base) * X86_AVX2__ZZPRIVATE_UNIT, rows = c->g.rows[i];
        const uint8_t* lut = (const uint8_t*)(uintptr_t)c->g.luts[i];
        x86_avx2__zzprivate_lanes(dots, c->g.d[i], (const uint8_t*)(uintptr_t)c->g.codes[i], nn__turboquant__row_bytes(c->g.d[i], c->cols),
                                  rows, r0, X86_AVX2__ZZPRIVATE_XARG(c, c->g.d[i], 0u));
        for (uint64_t l = 0; l < X86_AVX2__ZZPRIVATE_UNIT && r0 + l < rows; ++l)
            c->out[c->g.out_at[i] + r0 + l] = nn_base__half__from_float(dots[l] * x86_avx2__zzpackage_row_scale(lut, r0 + l), c->over);
    }
}
/* ⭐ THE DOWNS: row `r` of every group against its own `x`, × its row's scale, onto a sum from +0 one FMA a group with the
 *   group's weight, in the groups' order, then onto the residual — a unit of rows at a time through one matrix after
 *   another. */
static void x86_avx2__zzprivate_groups_sum(void* a) {
    const x86_avx2__groups_call* c = (const x86_avx2__groups_call*)a;
    uint64_t u0, u1; x86_avx2__zzprivate_block_units(x86_avx2__zzprivate_units(c->rows, X86_AVX2__ZZPRIVATE_UNIT), &u0, &u1);
    float dots[X86_AVX2__ZZPRIVATE_UNIT], acc[X86_AVX2__ZZPRIVATE_UNIT];
    for (uint64_t u = u0; u < u1; ++u) {
        const uint64_t r0 = u * X86_AVX2__ZZPRIVATE_UNIT, n = c->rows - r0 < X86_AVX2__ZZPRIVATE_UNIT ? c->rows - r0 : X86_AVX2__ZZPRIVATE_UNIT;
        for (uint64_t l = 0; l < n; ++l) acc[l] = 0.0f;
        for (uint64_t i = 0u; i < c->g.count; ++i) {
            const uint8_t* lut = (const uint8_t*)(uintptr_t)c->g.luts[i];
            const float w = _cvtsh_ss(c->w[c->g.out_at[i]]);
            x86_avx2__zzprivate_lanes(dots, c->g.d[i], (const uint8_t*)(uintptr_t)c->g.codes[i], nn__turboquant__row_bytes(c->g.d[i], c->cols),
                                      c->rows, r0, X86_AVX2__ZZPRIVATE_XARG(c, c->g.d[i], i));
            for (uint64_t l = 0; l < n; ++l) acc[l] = x86_avx2__zzprivate_fma(dots[l] * x86_avx2__zzpackage_row_scale(lut, r0 + l), w, acc[l]);
        }
        for (uint64_t l = 0; l < n; ++l) c->out[r0 + l] = nn_base__half__from_float(_cvtsh_ss(c->residual[r0 + l]) + acc[l], c->over);
    }
}

static inline bool x86_avx2__zzprivate_groups_fit(const nn__matrix_groups* gate, uint64_t columns) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % 32u != 0u) return false;
    for (uint64_t i = 0u; i < gate->count; ++i) if ((gate->d[i] != 4u && gate->d[i] != 8u) || gate->rows[i] == 0u) return false;
    return true;
}
static void nn_x86_avx2__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_groups_fit(&gate, columns) || !x86_avx2__zzpackage_x_room_for(columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, gate, values, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_widen_x(values, columns);
    { uint32_t ds = 0u; for (uint64_t i = 0u; i < gate.count; ++i) ds |= (uint32_t)gate.d[i];
      x86_avx2__zzprivate_up_lay(x86_avx2__zzpackage_xf, 1u, columns, ds); }
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) units += x86_avx2__zzprivate_units(gate.rows[i], x86_avx2__zzprivate_unit());
    x86_avx2__groups_call c = { out, gate, x86_avx2__zzpackage_xf, 0, 0, 0, columns, overflowed };
    for (int i = 0; i < 3; ++i) c.up[i] = x86_avx2__zzprivate_up_x[i];
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(units), x86_avx2__zzpackage_wide ? x86_avx2__zzprivate_groups_512 : x86_avx2__zzprivate_groups, &c);
}

/* ⭐ THE GROUPS OVER `n` INPUTS (NN-161): each input through the one-input door above — input `k` at `x + k·cols`, its
 *   answers where nn's `groups_input` puts them — so each answer is the one-input door's bytes, and `n` inputs cost what `n`
 *   one-input calls do. nn's body went an input at a time over its own one-input body: nn's sums, and a GPU's loops. */
static void nn_x86_avx2__matrix__matrix_multiply_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                             uint64_t length, uint64_t out_stride, unsigned int* overflowed) {
    for (uint64_t k = 0u; k < length; ++k) {
        uint16_t* o = out;
        const nn__matrix_groups gk = nn__matrix_groups__input(&gate, &o, k, out_stride);
        nn_x86_avx2__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(o, gk, values + k * columns, columns, overflowed);
    }
}
static void nn_x86_avx2__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                               const uint16_t* residual, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_groups_fit(&gate, columns) || !x86_avx2__zzpackage_x_room_for(gate.count * columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_widen_x(values, gate.count * columns);
    { uint32_t ds = 0u; for (uint64_t i = 0u; i < gate.count; ++i) ds |= (uint32_t)gate.d[i];
      x86_avx2__zzprivate_up_lay(x86_avx2__zzpackage_xf, gate.count, columns, ds); }
    x86_avx2__groups_call c = { out, gate, x86_avx2__zzpackage_xf, weight, residual, rows, columns, overflowed };
    for (int i = 0; i < 3; ++i) c.up[i] = x86_avx2__zzprivate_up_x[i];
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(x86_avx2__zzprivate_units(rows, x86_avx2__zzprivate_unit())),
                            x86_avx2__zzpackage_wide ? x86_avx2__zzprivate_groups_sum_512 : x86_avx2__zzprivate_groups_sum, &c);
}
/* ⭐ THE WEIGHTED SUM OVER `length` INPUTS (NN-238, the shared down over a chunk's rows): each input through the one-input
 *   door above, `out`, `values`, `weight` and `residual` each `k` strides on — input `k` the one-input door's bytes, as nn's
 *   contract asks, and `length` inputs the cost of `length` one-input calls. One body answers both widths' doors: the
 *   one-input door reads each group's width from the groups. */
static void x86_avx2__zzpackage_groups_sum_inputs(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                  uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                  const uint16_t* residual, uint64_t residual_stride, uint64_t rows, uint64_t columns,
                                                  uint64_t length, unsigned int* overflowed) {
    for (uint64_t k = 0u; k < length; ++k)
        nn_x86_avx2__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out + k * out_stride, gate, values + k * values_stride,
                                                                              weight + k * weight_stride, residual + k * residual_stride,
                                                                              rows, columns, overflowed);
}
static void nn_x86_avx2__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                                            uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                                            const uint16_t* residual, uint64_t residual_stride, uint64_t rows,
                                                                            uint64_t columns, uint64_t length, unsigned int* overflowed) {
    x86_avx2__zzpackage_groups_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual, residual_stride,
                                          rows, columns, length, overflowed);
}
static void nn_x86_avx2__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                                            uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                                            const uint16_t* residual, uint64_t residual_stride, uint64_t rows,
                                                                            uint64_t columns, uint64_t length, unsigned int* overflowed) {
    x86_avx2__zzpackage_groups_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual, residual_stride,
                                          rows, columns, length, overflowed);
}

/* ── THE GROUPED GEMVS IN int8 WITH ONE SCALE A VECTOR — nn's A doors (`…_int8_tq4_…`) (NN-272's variant A, a prototype): each
 *   vector quantised once a call by nn's own function, a row's products `maddubs` then `madd` into int32s and never a
 *   float until the row is whole, its answer nn's function of the integer — so nn's body's bits. */
typedef struct x86_avx2__groups_i8_call {
    uint16_t* out; nn__matrix_groups g; const int8_t* xq; const float* xs; const uint16_t* w; const uint16_t* residual;
    uint64_t rows, cols; unsigned int* over;
    float* products;               /* A's values apart: each pick's into its slot (nn's products door), not summed */
    uint64_t stride, first;        /* ...a slot's floats, and where in it the rows go (▶ the door) */
} x86_avx2__groups_i8_call;
static inline bool x86_avx2__zzprivate_groups_i8_fit(const nn__matrix_groups* gate, uint64_t columns) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % 32u != 0u) return false;
    for (uint64_t i = 0u; i < gate->count; ++i) if (gate->d[i] != 4u || gate->rows[i] == 0u) return false;
    return true;
}
static inline int32_t x86_avx2__zzprivate_dot_i8_vector(const uint8_t* row, const int8_t* xq, uint64_t columns, __m256i t8) {
    const __m128i fifteen = _mm_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (uint64_t k = 0; k < columns; k += 32u) {
        _mm_prefetch((const char*)(row + k / 2u + 1024u), _MM_HINT_T0);
        const __m128i v = _mm_loadu_si128((const __m128i*)(row + k / 2u));
        const __m128i lo = _mm_and_si128(v, fifteen), hi = _mm_and_si128(_mm_srli_epi16(v, 4), fifteen);
        const __m256i w = _mm256_shuffle_epi8(t8, _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)));
        const __m256i q = _mm256_loadu_si256((const __m256i*)(xq + k));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(q, w)), ones));
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
/* `n` vectors of `columns` quantised each by its own largest: `xq` the integers, `xs[i]` vector i's largest. nn's arithmetic
 *   eight at a time — a half to a float exactly (`cvtph`), times nn's inverse (one rounding, as nn's), the magnitude plus
 *   one half truncated (exact: under 128 a float's last bit is 2^-17), the sign put back — so nn's integers. */
static inline void x86_avx2__zzprivate_quantise_vectors(const uint16_t* values, uint64_t n, uint64_t columns) {
    const __m256i magnitude = _mm256_set1_epi32(0x7FFF), infinity = _mm256_set1_epi32(0x7C00);
    for (uint64_t i = 0u; i < n; ++i) {
        const uint16_t* v = values + i * columns;
        __m256i mx = _mm256_setzero_si256();
        for (uint64_t c = 0u; c < columns; c += 8u) {
            const __m256i m = _mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(v + c))), magnitude);
            mx = _mm256_max_epi32(mx, _mm256_and_si256(m, _mm256_cmpgt_epi32(infinity, m)));   /* infinities and NaNs not a scale */
        }
        uint32_t lanes[8]; _mm256_storeu_si256((__m256i*)lanes, mx);
        uint32_t largest = 0u;
        for (uint32_t k = 0u; k < 8u; ++k) largest = lanes[k] > largest ? lanes[k] : largest;
        const float m = nn_base__expert__int8_vector_largest(largest), inverse = nn_base__expert__int8_vector_inverse(m);
        x86_avx2__zzpackage_xs[i] = m;
        const __m256 inv = _mm256_set1_ps(inverse), half = _mm256_set1_ps(0.5f), sign = _mm256_set1_ps(-0.0f);
        int8_t* q = x86_avx2__zzpackage_xq + i * columns;
        for (uint64_t c = 0u; c < columns; c += 8u) {
            const __m256 t = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(v + c))), inv);
            const __m256i r = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_andnot_ps(sign, t), half));
            const __m256i signed_r = _mm256_sign_epi32(r, _mm256_castps_si256(_mm256_or_ps(t, _mm256_set1_ps(1.0f))));
            const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(signed_r), _mm256_extracti128_si256(signed_r, 1));
            _mm_storel_epi64((__m128i*)(q + c), _mm_packs_epi16(w, w));
        }
    }
}
static void x86_avx2__zzprivate_groups_i8v(void* a) {
    const x86_avx2__groups_i8_call* c = (const x86_avx2__groups_i8_call*)a;
    const __m256i t8 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)nn_base__turboquant__levels_int8(4u)));
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->rows * b / n, t1 = c->rows * (b + 1u) / n;
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ++t) {
        while (t >= base + c->g.rows[i]) { base += c->g.rows[i]; ++i; }
        const uint64_t r = t - base;
        const int32_t sum = x86_avx2__zzprivate_dot_i8_vector((const uint8_t*)(uintptr_t)c->g.codes[i] + r * (c->cols / 2u), c->xq, c->cols, t8);
        const uint8_t* lut = (const uint8_t*)(uintptr_t)c->g.luts[i];
        c->out[c->g.out_at[i] + r] = nn_base__half__from_float(
            nn_base__expert__int8_vector_value(sum, c->xs[0], (uint16_t)((uint32_t)lut[2u * r] | ((uint32_t)lut[2u * r + 1u] << 8))), c->over);
    }
}
/* ⭐ THE DOWNS A MATRIX AT A TIME: every group's row `r` weighted onto the residual, the block's rows taken a run of
 *   `X86_AVX2__ZZPRIVATE_SUM_RUN` at a time and each run through one matrix after another, so a thread reads one matrix's
 *   rows in order where it read row `r` of every matrix in turn — eight short streams at once, for the 35B's downs 256 bytes
 *   a row each. A row's sum still adds its groups in their order, so the same bits. */
#define X86_AVX2__ZZPRIVATE_SUM_RUN 256u
/* the downs a matrix at a time over a run of rows (▶ `X86_AVX2__ZZPRIVATE_SUM_RUN`), each row's values onto its sum in the
 *   groups' order, one fused multiply-add with the group's weight (nn's steps, ▶ nn/gpu/kernels/float.cuh) — or, with
 *   `products`, each value into its pick's slot */
static void x86_avx2__zzprivate_groups_sum_i8v(void* a) {
    const x86_avx2__groups_i8_call* c = (const x86_avx2__groups_i8_call*)a;
    const __m256i t8 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)nn_base__turboquant__levels_int8(4u)));
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t r0 = c->rows * b / n, r1 = c->rows * (b + 1u) / n;
    float acc[X86_AVX2__ZZPRIVATE_SUM_RUN];
    for (uint64_t s0 = r0; s0 < r1; s0 += X86_AVX2__ZZPRIVATE_SUM_RUN) {
        const uint64_t s1 = r1 - s0 < X86_AVX2__ZZPRIVATE_SUM_RUN ? r1 : s0 + X86_AVX2__ZZPRIVATE_SUM_RUN;
        for (uint64_t r = s0; r < s1; ++r) acc[r - s0] = 0.0f;
        for (uint64_t i = 0u; i < c->g.count; ++i) {
            const uint8_t* codes = (const uint8_t*)(uintptr_t)c->g.codes[i];
            const uint8_t* lut = (const uint8_t*)(uintptr_t)c->g.luts[i];
            const float w = _cvtsh_ss(c->w[c->g.out_at[i]]);
            for (uint64_t r = s0; r < s1; ++r) {
                const int32_t sum = x86_avx2__zzprivate_dot_i8_vector(codes + r * (c->cols / 2u), c->xq + i * c->cols, c->cols, t8);
                const float v = nn_base__expert__int8_vector_value(sum, c->xs[i], (uint16_t)((uint32_t)lut[2u * r] | ((uint32_t)lut[2u * r + 1u] << 8)));
                if (c->products != 0) c->products[c->g.out_at[i] * c->stride + c->first + r] = v;
                else acc[r - s0] = nn_base__float__multiply_add(v, w, acc[r - s0]);
            }
        }
        if (c->products != 0) continue;
        for (uint64_t r = s0; r < s1; ++r) c->out[r] = nn_base__half__from_float(nn_base__float__add(_cvtsh_ss(c->residual[r]), acc[r - s0]), c->over);
    }
}
static void nn_x86_avx2__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                       uint64_t columns, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_groups_i8_fit(&gate, columns) || !x86_avx2__zzpackage_x_room_for(columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(out, gate, values, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_quantise_vectors(values, 1u, columns);
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) total += gate.rows[i];
    x86_avx2__groups_i8_call c = { out, gate, x86_avx2__zzpackage_xq, x86_avx2__zzpackage_xs, 0, 0, total, columns, overflowed };
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(total), x86_avx2__zzprivate_groups_i8v, &c);
}
static void nn_x86_avx2__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                           const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                                           uint64_t columns, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_groups_i8_fit(&gate, columns) || !x86_avx2__zzpackage_x_room_for(gate.count * columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_quantise_vectors(values, gate.count, columns);
    x86_avx2__groups_i8_call c = { out, gate, x86_avx2__zzpackage_xq, x86_avx2__zzpackage_xs, weight, residual, rows, columns, overflowed, 0 };
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(rows), x86_avx2__zzprivate_groups_sum_i8v, &c);
}
static void nn_x86_avx2__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(float* products, nn__matrix_groups gate, const uint16_t* values,
                                                                                                const uint16_t* weight, uint64_t slots, uint64_t stride,
                                                                                                uint64_t first, uint64_t rows, uint64_t columns) {
    if (!x86_avx2__zzprivate_groups_i8_fit(&gate, columns) || !x86_avx2__zzpackage_x_room_for(gate.count * columns)) {
        nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(products, gate, values, weight, slots, stride, first, rows, columns);
        return;
    }
    for (uint64_t i = 0u; i < gate.count; ++i) products[slots * stride + gate.out_at[i]] = _cvtsh_ss(weight[gate.out_at[i]]);   /* the weights beside */
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_quantise_vectors(values, gate.count, columns);
    x86_avx2__groups_i8_call c = { 0, gate, x86_avx2__zzpackage_xq, x86_avx2__zzpackage_xs, weight, 0, rows, columns, 0, products, stride, first };
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(rows), x86_avx2__zzprivate_groups_sum_i8v, &c);
}

/* ── THE ROTATION: an fp32 butterfly a 512-block, a block a pool block, rounded to a half once ───────────── */
typedef struct x86_avx2__rotate_call {
    uint16_t* out; const uint16_t* in; const uint16_t* sign; unsigned int* over;
    uint64_t whole, n;             /* the whole 512-blocks' halves, and every half */
} x86_avx2__rotate_call;
/* Pool block `b`'s place and size: the whole 512-blocks first, then nn's tail — a 256-block where 256 or more are left, then
 *   a 128-block (▶ nn's `nn_base__vector__hadamard_rotate_body`). */
static inline void x86_avx2__zzprivate_rotate_block(const x86_avx2__rotate_call* c, uint64_t b, uint64_t* at, uint32_t* size) {
    const uint64_t whole_blocks = c->whole / 512u, rest = c->n - c->whole;
    if (b < whole_blocks) { *at = b * 512u; *size = 512u; return; }
    if (b == whole_blocks && rest >= 256u) { *at = c->whole; *size = 256u; return; }
    *at = c->whole + (rest >= 256u ? 256u : 0u); *size = 128u;
}
/* Block `b` of row `row` (rows of `n`, one after another): its butterfly in floats, rounded once. */
static inline void x86_avx2__zzprivate_rotate_one(const x86_avx2__rotate_call* c, uint64_t b, uint64_t row) {
    uint64_t at = 0u; uint32_t B = 512u;
    x86_avx2__zzprivate_rotate_block(c, b, &at, &B);
    at += row * c->n;
    float v[512] __attribute__((aligned(32)));
    for (uint32_t i = 0u; i < B; ++i) v[i] = _cvtsh_ss(c->in[at + i]) * _cvtsh_ss(c->sign[i]);
    for (uint32_t h = 1u; h < 8u; h <<= 1)
        for (uint32_t i = 0u; i < B; i += 2u * h)
            for (uint32_t j = i; j < i + h; ++j) { const float x = v[j], y = v[j + h]; v[j] = x + y; v[j + h] = x - y; }
    for (uint32_t h = 8u; h < B; h <<= 1)
        for (uint32_t i = 0u; i < B; i += 2u * h)
            for (uint32_t j = i; j < i + h; j += 8u) {
                const __m256 x = _mm256_load_ps(v + j), y = _mm256_load_ps(v + j + h);
                _mm256_store_ps(v + j, _mm256_add_ps(x, y)); _mm256_store_ps(v + j + h, _mm256_sub_ps(x, y));
            }
    const float inv = 1.0f / sqrtf((float)B);
    for (uint32_t i = 0u; i < B; ++i) c->out[at + i] = nn_base__half__from_float(v[i] * inv, c->over);
}
static void x86_avx2__zzprivate_rotate(void* a) {
    x86_avx2__zzprivate_rotate_one((const x86_avx2__rotate_call*)a, (uint64_t)nn__silicon__block(), 0u);
}
/* The pool blocks one row of `n` takes: its whole 512-blocks, then nn's 256 and 128 tail. */
static inline uint64_t x86_avx2__zzprivate_rotate_blocks(uint64_t length) {
    const uint64_t rest = length % 512u;
    return length / 512u + (rest >= 256u ? 1u : 0u) + (rest % 256u == 128u ? 1u : 0u);
}
/* ⭐ Whole 512-blocks and nn's 256 and 128 tail, `out` apart from `in`: in place, nn's definition is its one-lane butterfly,
 *   rounded a stage at a time, so that is the generic door's. ⚖ THE TAIL ON THE FAST PATH TOO — `MEASURED` 2026-10-19 node-01:
 *   DeepSeek-V4.1's experts are 2304 wide (four 512s and a 256) and rotated a pick at a time, and the generic door took
 *   ~0.7 ms a pick on the CPU (a dot product an element), 4.0 of the experts' 6.1 ms a layer; whole 512-blocks, 13,824
 *   halves, 0.19 ms. */
static void nn_x86_avx2__vector__hadamard_rotate(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t length, unsigned int* overflowed) {
    const bool apart = out + length <= in || in + length <= out;
    if (length < 512u || length % 128u != 0u || !apart) { nn_base__vector__hadamard_rotate(out, in, sign, length, overflowed); return; }
    const uint64_t whole = length / 512u * 512u, rest = length - whole;
    x86_avx2__rotate_call c = { out, in, sign, overflowed, whole, length };
    (void)rest;
    x86_avx2__zzpackage_run((uint32_t)x86_avx2__zzprivate_rotate_blocks(length), x86_avx2__zzprivate_rotate, &c);
}

/* ⭐ THE LADDER ROW BY ROW — `nn__matrix__hadamard_ladder`: `rows` rows of `cols`, each rotated in nn's ladder (512s, a 256, a
 *   128), every row's blocks one pool launch, a row's arithmetic the rotation's above — so a row here is the bytes
 *   `nn__vector__hadamard_rotate` gives it alone. Where a launch a row took one: the picks of an expert 640 wide (512 and 128) are a
 *   launch each through the rotation, 10.5 µs each past the evaluator on node03's pool, ten picks 105 µs where one
 *   launch of 6,400 is 13 (`MEASURED` 2026-10-31, measurements/2026-10-31_nn141_flash_next_node03.md). Rows of 128 or
 *   wider and whole 128s, `out` apart from `in`; anything else is nn's generic door. */
typedef struct x86_avx2__ladder_call {
    x86_avx2__rotate_call row;     /* one row's: `n` its width */
    uint64_t per_row;              /* the pool blocks a row takes */
} x86_avx2__ladder_call;
static void x86_avx2__zzprivate_ladder(void* a) {
    const x86_avx2__ladder_call* c = (const x86_avx2__ladder_call*)a;
    const uint64_t b = (uint64_t)nn__silicon__block();
    x86_avx2__zzprivate_rotate_one(&c->row, b % c->per_row, b / c->per_row);
}
static void nn_x86_avx2__matrix__hadamard_ladder(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t columns,
                                                   uint64_t rows, unsigned int* overflowed) {
    const uint64_t n = columns * rows;
    const bool apart = out + n <= in || in + n <= out;
    const uint64_t per_row = columns >= 128u && columns % 128u == 0u ? x86_avx2__zzprivate_rotate_blocks(columns) : 0u;
    if (per_row == 0u || rows == 0u || !apart || per_row * rows > 0xFFFFFFFFull) {
        nn_base__matrix__hadamard_ladder(out, in, sign, columns, rows, overflowed);
        return;
    }
    x86_avx2__ladder_call c = { { out, in, sign, overflowed, columns / 512u * 512u, columns }, per_row };
    x86_avx2__zzpackage_run((uint32_t)(per_row * rows), x86_avx2__zzprivate_ladder, &c);
}

/* ⭐ A ZERO AND AN ADD AS THE MEMORY'S, NOT AS A LANE AN ELEMENT — nn's bodies give item `i` to block `i mod blocks`, so
 *   every cache line is written by every thread: on node03's pool a zero of 12,800 halves took 99 µs and an add of 6,400
 *   43 µs past the evaluator (`MEASURED` 2026-10-31, measurements/2026-10-31_nn141_flash_next_node03.md), each launched
 *   twice a layer by ai_qwen_3's experts split over the sockets. Here a vector the caller covers in a few microseconds is
 *   the caller's own, and a larger one is cut into runs of whole cache lines, a run a pool block. The add's arithmetic is
 *   nn's — both halves widened, summed in a float, rounded once by nn's own conversion, its overflow in the fault word —
 *   so its bytes are nn's body's. */
#define X86_AVX2__ZZPRIVATE_CALLER_HALVES (64u * 1024u)    /* 128 KB: under it the caller's, over it the pool's */
#define X86_AVX2__ZZPRIVATE_RUN_HALVES    (16u * 1024u)    /* a pool block's run, 32 KB */
typedef struct x86_avx2__pointwise_call {
    uint16_t* z; const uint16_t* x; const uint16_t* y; uint64_t n; unsigned int* over;
} x86_avx2__pointwise_call;
/* Eight at a time through F16C: its conversion with the immediate's rounding is IEEE's to the nearest even, subnormals and
 * NaNs included, which is nn's (`nn__primitives__zzpackage_float_to_half`) — and nn flags a finite sum that becomes an
 * infinite half, as here. The tail is nn's conversion itself. */
static inline void x86_avx2__zzprivate_add_run(const x86_avx2__pointwise_call* c, uint64_t first, uint64_t end) {
    const __m256 inf = _mm256_set1_ps(INFINITY), magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    int hit = 0;
    uint64_t i = first;
    for (; i + 8u <= end; i += 8u) {
        const __m256 sum = _mm256_add_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(c->x + i))),
                                         _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(c->y + i))));
        const __m128i h = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i*)(c->z + i), h);
        const __m256 finite = _mm256_cmp_ps(_mm256_and_ps(sum, magnitude), inf, _CMP_LT_OQ);
        const __m256 infinite = _mm256_cmp_ps(_mm256_and_ps(_mm256_cvtph_ps(h), magnitude), inf, _CMP_EQ_OQ);
        hit |= _mm256_movemask_ps(_mm256_and_ps(finite, infinite));
    }
    for (; i < end; ++i) c->z[i] = nn_base__half__from_float(_cvtsh_ss(c->x[i]) + _cvtsh_ss(c->y[i]), c->over);
    if (hit) *c->over = NN__KERNELS__OVERFLOWED;
}
static void x86_avx2__zzprivate_add(void* a) {
    const x86_avx2__pointwise_call* c = (const x86_avx2__pointwise_call*)a;
    const uint64_t first = (uint64_t)nn__silicon__block() * X86_AVX2__ZZPRIVATE_RUN_HALVES;
    x86_avx2__zzprivate_add_run(c, first, first + X86_AVX2__ZZPRIVATE_RUN_HALVES < c->n ? first + X86_AVX2__ZZPRIVATE_RUN_HALVES : c->n);
}
static void x86_avx2__zzprivate_zero(void* a) {
    const x86_avx2__pointwise_call* c = (const x86_avx2__pointwise_call*)a;
    const uint64_t first = (uint64_t)nn__silicon__block() * X86_AVX2__ZZPRIVATE_RUN_HALVES;
    const uint64_t end = first + X86_AVX2__ZZPRIVATE_RUN_HALVES < c->n ? first + X86_AVX2__ZZPRIVATE_RUN_HALVES : c->n;
    memset(c->z + first, 0, (size_t)(2u * (end - first)));
}
static void nn_x86_avx2__vector__zero(uint16_t* vector, uint64_t length) {
    if (length <= X86_AVX2__ZZPRIVATE_CALLER_HALVES) { memset(vector, 0, (size_t)(2u * length)); return; }
    x86_avx2__pointwise_call c = { vector, 0, 0, length, 0 };
    x86_avx2__zzpackage_run((uint32_t)((length + X86_AVX2__ZZPRIVATE_RUN_HALVES - 1u) / X86_AVX2__ZZPRIVATE_RUN_HALVES), x86_avx2__zzprivate_zero, &c);
}
static void nn_x86_avx2__vector__add_fp16_fp16_fp16(uint16_t* out, const uint16_t* first, const uint16_t* second, uint64_t length, unsigned int* overflowed) {
    x86_avx2__pointwise_call c = { out, first, second, length, overflowed };
    if (length <= X86_AVX2__ZZPRIVATE_CALLER_HALVES) { x86_avx2__zzprivate_add_run(&c, 0u, length); return; }
    x86_avx2__zzpackage_run((uint32_t)((length + X86_AVX2__ZZPRIVATE_RUN_HALVES - 1u) / X86_AVX2__ZZPRIVATE_RUN_HALVES), x86_avx2__zzprivate_add, &c);
}

/* ⭐ THE CLAMPED SWIGLU A RUN OF ELEMENTS A POOL BLOCK — `act = silu(min(g, limit)) · clamp(u, −limit, limit)` for `pairs`
 *   pairs of `n`. nn's body gives element `i` to block `i mod blocks` (a block a thread here, ▶ the zero and the add above)
 *   and divides for its pair at every element; here a block takes a run of X86_AVX2__ZZPRIVATE_SWIGLU_RUN elements in
 *   order, eight at a time through F16C. The arithmetic is nn's: the clamps (a NaN kept, as nn's comparisons keep it — MINPS
 *   and MAXPS answer their second operand for a NaN), nn's exponential an element (`nn_base__float__exp`, a card's bits too),
 *   the quotient and the product in floats, rounded once — so its bytes are nn's body's. */
#define X86_AVX2__ZZPRIVATE_SWIGLU_RUN 512u
typedef struct x86_avx2__swiglu_call {
    uint16_t* act; const uint16_t* gu; uint64_t pairs, n; float limit; unsigned int* over;
} x86_avx2__swiglu_call;
static void x86_avx2__zzprivate_swiglu_clamped(void* a) {
    const x86_avx2__swiglu_call* c = (const x86_avx2__swiglu_call*)a;
    const uint64_t all = c->pairs * c->n, first = (uint64_t)nn__silicon__block() * X86_AVX2__ZZPRIVATE_SWIGLU_RUN;
    const uint64_t end = first + X86_AVX2__ZZPRIVATE_SWIGLU_RUN < all ? first + X86_AVX2__ZZPRIVATE_SWIGLU_RUN : all;
    const __m256 top = _mm256_set1_ps(c->limit), bottom = _mm256_set1_ps(-c->limit), one = _mm256_set1_ps(1.0f);
    const __m256 inf = _mm256_set1_ps(INFINITY), magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    int hit = 0;
    for (uint64_t i = first; i < end;) {
        const uint64_t p = i / c->n, stop = (p + 1u) * c->n < end ? (p + 1u) * c->n : end, len = stop - i;
        const uint16_t* g = c->gu + i + p * c->n;        /* element i's gate: pair p's gates at i − p·n, its ups n on */
        const uint16_t* u = g + c->n;
        uint16_t* o = c->act + i;
        uint64_t k = 0u;
        for (; k + 8u <= len; k += 8u) {
            const __m256 gv = _mm256_min_ps(top, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(g + k))));
            const __m256 uv = _mm256_max_ps(bottom, _mm256_min_ps(top, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(u + k)))));
            float gf[8], e[8];
            _mm256_storeu_ps(gf, gv);
            for (int t = 0; t < 8; ++t) e[t] = nn_base__float__exp(-gf[t]);
            const __m256 v = _mm256_mul_ps(_mm256_div_ps(gv, _mm256_add_ps(one, _mm256_loadu_ps(e))), uv);
            const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128((__m128i*)(o + k), h);
            const __m256 finite = _mm256_cmp_ps(_mm256_and_ps(v, magnitude), inf, _CMP_LT_OQ);
            const __m256 infinite = _mm256_cmp_ps(_mm256_and_ps(_mm256_cvtph_ps(h), magnitude), inf, _CMP_EQ_OQ);
            hit |= _mm256_movemask_ps(_mm256_and_ps(finite, infinite));
        }
        for (; k < len; ++k) {
            float gs = _cvtsh_ss(g[k]), us = _cvtsh_ss(u[k]);
            gs = gs > c->limit ? c->limit : gs;
            us = us > c->limit ? c->limit : (us < -c->limit ? -c->limit : us);
            o[k] = nn_base__half__from_float(gs / (1.0f + nn_base__float__exp(-gs)) * us, c->over);
        }
        i = stop;
    }
    if (hit) *c->over = NN__KERNELS__OVERFLOWED;
}
static void nn_x86_avx2__vector__clamp_silu_multiply(uint16_t* act, const uint16_t* gu, uint64_t pairs, uint64_t length, float limit,
                                              unsigned int* overflowed) {
    if (pairs == 0u || length == 0u) {
        nn_base__vector__clamp_silu_multiply(act, gu, pairs, length, limit, overflowed);
        return;
    }
    x86_avx2__swiglu_call c = { act, gu, pairs, length, limit, overflowed };
    x86_avx2__zzpackage_run((uint32_t)((pairs * length + X86_AVX2__ZZPRIVATE_SWIGLU_RUN - 1u) / X86_AVX2__ZZPRIVATE_SWIGLU_RUN),
                            x86_avx2__zzprivate_swiglu_clamped, &c);
}

/* ⭐ THE PLAIN SWIGLUS AND THE COPY, A RUN OF ELEMENTS A POOL BLOCK (NN-323). nn's bodies give element `i` to block
 *   `i mod blocks` — on a card neighbouring lanes take neighbouring elements, so a wave writes in order — and a block here
 *   is a thread, so every line of the output was written by as many threads as it has elements: 32 halves, 32 writers,
 *   each taking the line from the last. `MEASURED` on the EPYC 9755's socket 0 (`SILVANN_X86_PROFILE=1`, the 4B's
 *   prompt, measurements/2026-12-22_x86_pool_epyc9755.md): nn's `vector__silu_multiply` over 512 rows of 9216 took 5.5 ms
 *   a call at 32 threads and 30 ms at 127, and its `vector__copy` 0.75 and 8.4 ms. Here a block takes a run of
 *   X86_AVX2__ZZPRIVATE_SWIGLU_RUN elements in order (a copy X86_AVX2__ZZPRIVATE_RUN_HALVES), each element computed as nn's
 *   body computes it, with nn's own conversions and exponential, in the same order — so the bytes are nn's body's. */
typedef struct x86_avx2__silu_call {
    uint16_t* out; const uint16_t* gate; const uint16_t* up; uint64_t pairs, n; unsigned int* over;
} x86_avx2__silu_call;
/* Elements [first, end) of `pairs` swiglus of `n`: element i is pair i / n's, its gate at `gate + p·stride + j` and its up
 *   at `up + p·stride + j` — the vector's (one pair, the stride unused) or the matrix's (gate and up side by side). */
static inline void x86_avx2__zzprivate_silu_run(const x86_avx2__silu_call* c, uint64_t stride, uint64_t first, uint64_t end) {
    for (uint64_t i = first; i < end;) {
        const uint64_t p = i / c->n, stop = (p + 1u) * c->n < end ? (p + 1u) * c->n : end;
        const uint16_t* g = c->gate + p * stride - p * c->n;
        const uint16_t* u = c->up + p * stride - p * c->n;
        for (; i < stop; ++i) {
            const float raw     = nn__silicon__half_to_float(g[i]);
            const float clamped = (raw < -88.0f) ? -88.0f : ((raw > 88.0f) ? 88.0f : raw);
            const float silu    = clamped / (1.0f + nn_base__float__exp(-clamped));
            c->out[i] = nn_base__half__from_float(silu * nn__silicon__half_to_float(u[i]), c->over);
        }
    }
}
static void x86_avx2__zzprivate_silu_vector(void* a) {
    const x86_avx2__silu_call* c = (const x86_avx2__silu_call*)a;
    const uint64_t all = c->n, first = (uint64_t)nn__silicon__block() * X86_AVX2__ZZPRIVATE_SWIGLU_RUN;
    x86_avx2__zzprivate_silu_run(c, 0u, first, first + X86_AVX2__ZZPRIVATE_SWIGLU_RUN < all ? first + X86_AVX2__ZZPRIVATE_SWIGLU_RUN : all);
}
static void x86_avx2__zzprivate_silu_matrix(void* a) {
    const x86_avx2__silu_call* c = (const x86_avx2__silu_call*)a;
    const uint64_t all = c->pairs * c->n, first = (uint64_t)nn__silicon__block() * X86_AVX2__ZZPRIVATE_SWIGLU_RUN;
    x86_avx2__zzprivate_silu_run(c, 2u * c->n, first, first + X86_AVX2__ZZPRIVATE_SWIGLU_RUN < all ? first + X86_AVX2__ZZPRIVATE_SWIGLU_RUN : all);
}
static void nn_x86_avx2__vector__silu_multiply(uint16_t* out, const uint16_t* gate, const uint16_t* up, uint64_t length,
                                               unsigned int* overflowed) {
    if (length == 0u) { nn_base__vector__silu_multiply(out, gate, up, length, overflowed); return; }
    x86_avx2__silu_call c = { out, gate, up, 1u, length, overflowed };
    x86_avx2__zzpackage_run((uint32_t)((length + X86_AVX2__ZZPRIVATE_SWIGLU_RUN - 1u) / X86_AVX2__ZZPRIVATE_SWIGLU_RUN),
                            x86_avx2__zzprivate_silu_vector, &c);
}
static void nn_x86_avx2__matrix__silu_multiply(uint16_t* out, const uint16_t* gu, uint64_t pairs, uint64_t length,
                                               unsigned int* overflowed) {
    if (pairs == 0u || length == 0u) { nn_base__matrix__silu_multiply(out, gu, pairs, length, overflowed); return; }
    x86_avx2__silu_call c = { out, gu, gu + length, pairs, length, overflowed };
    x86_avx2__zzpackage_run((uint32_t)((pairs * length + X86_AVX2__ZZPRIVATE_SWIGLU_RUN - 1u) / X86_AVX2__ZZPRIVATE_SWIGLU_RUN),
                            x86_avx2__zzprivate_silu_matrix, &c);
}
static void x86_avx2__zzprivate_copy(void* a) {
    const x86_avx2__pointwise_call* c = (const x86_avx2__pointwise_call*)a;
    const uint64_t first = (uint64_t)nn__silicon__block() * X86_AVX2__ZZPRIVATE_RUN_HALVES;
    const uint64_t end = first + X86_AVX2__ZZPRIVATE_RUN_HALVES < c->n ? first + X86_AVX2__ZZPRIVATE_RUN_HALVES : c->n;
    memcpy(c->z + first, c->x + first, (size_t)(2u * (end - first)));
}
static void nn_x86_avx2__vector__copy(uint16_t* out, const uint16_t* in, uint64_t length) {
    if (length <= X86_AVX2__ZZPRIVATE_CALLER_HALVES || (out < in + length && in < out + length)) {
        nn_base__vector__copy(out, in, length);
        return;
    }
    x86_avx2__pointwise_call c = { out, in, 0, length, 0 };
    x86_avx2__zzpackage_run((uint32_t)((length + X86_AVX2__ZZPRIVATE_RUN_HALVES - 1u) / X86_AVX2__ZZPRIVATE_RUN_HALVES), x86_avx2__zzprivate_copy, &c);
}

/* ── THE DELTANET STEP: a head a pool block, eight of its state's columns at a time ──────────────────────── */
typedef struct x86_avx2__step_call {
    float* S; const uint16_t* conved; const uint16_t* z; const uint16_t* beta; const uint16_t* g; const uint16_t* w;
    uint16_t* out; uint64_t k_heads, v_heads, d, rows; unsigned int gate; unsigned int* over;
} x86_avx2__step_call;
/* One value head's step: its state `Sh`, its `q`, `k`, `v` and `zh`, its gate and decay, its readout gated by silu(z) or
 * σ(z) as `gate` says (`NN__DELTANET__GATE_*`, nn's). ⛳ Shared by the one-position door, the many-row one and the one
 * with its gate named, so a position decoded and the same position read as a prompt row are the same bytes, and the
 * gate's door with silu(z) the plain door's. */
static inline void x86_avx2__zzprivate_step_head(float* Sh, const uint16_t* query, const uint16_t* key, const uint16_t* vector, const uint16_t* zh,
                                                 uint16_t beta_h, uint16_t g_h, const uint16_t* weight, uint16_t* oh, uint64_t d,
                                                 unsigned int gate, unsigned int* overflowed) {
    float qf[256], kf[256];
    float qq = 0.0f, kk = 0.0f;
    for (uint64_t i = 0u; i < d; ++i) { qf[i] = _cvtsh_ss(query[i]); kf[i] = _cvtsh_ss(key[i]); qq += qf[i] * qf[i]; kk += kf[i] * kf[i]; }
    const float inv_q = 1.0f / sqrtf(qq + 1e-6f) / sqrtf((float)d), inv_k = 1.0f / sqrtf(kk + 1e-6f);
    const __m256 decay = _mm256_set1_ps(expf(_cvtsh_ss(g_h))), b = _mm256_set1_ps(_cvtsh_ss(beta_h));
    float oo = 0.0f;
    for (uint64_t j = 0u; j < d; j += 8u) {
        __m256 kv = _mm256_setzero_ps();
        for (uint64_t i = 0u; i < d; ++i) kv = _mm256_fmadd_ps(_mm256_loadu_ps(Sh + i * d + j), _mm256_set1_ps(kf[i]), kv);
        float vj[8];
        for (int t = 0; t < 8; ++t) vj[t] = _cvtsh_ss(vector[j + t]);
        const __m256 delta = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vj), _mm256_mul_ps(decay, _mm256_mul_ps(kv, _mm256_set1_ps(inv_k)))), b);
        __m256 o = _mm256_setzero_ps();
        for (uint64_t i = 0u; i < d; ++i) {
            float* row = Sh + i * d + j;
            const __m256 s = _mm256_fmadd_ps(decay, _mm256_loadu_ps(row), _mm256_mul_ps(_mm256_set1_ps(kf[i] * inv_k), delta));
            _mm256_storeu_ps(row, s);
            o = _mm256_fmadd_ps(s, _mm256_set1_ps(qf[i]), o);
        }
        float of[8];
        _mm256_storeu_ps(of, _mm256_mul_ps(o, _mm256_set1_ps(inv_q)));
        for (int t = 0; t < 8; ++t) {
            oh[j + t] = nn_base__half__from_float(of[t], overflowed);
            const float r = _cvtsh_ss(oh[j + t]);
            oo += r * r;
        }
    }
    const float scale = 1.0f / sqrtf(oo / (float)d + 1e-6f);
    for (uint64_t j = 0u; j < d; ++j) {
        const float zr = _cvtsh_ss(zh[j]);
        const float zc = zr < -88.0f ? -88.0f : (zr > 88.0f ? 88.0f : zr);
        const float gz = gate == NN__DELTANET__GATE_SIGMOID ? 1.0f / (1.0f + expf(-zc)) : zc / (1.0f + expf(-zc));
        oh[j] = nn_base__half__from_float(_cvtsh_ss(oh[j]) * scale * _cvtsh_ss(weight[j]) * gz, overflowed);
    }
}
/* Head `block` through each of the call's rows in order, its state carried from one to the next in place: row `t` reads
 * `conved`, `z`, `beta` and `g` at its own row and writes `out`'s. One row is the one-position step. */
static void x86_avx2__zzprivate_steps(void* a) {
    const x86_avx2__step_call* c = (const x86_avx2__step_call*)a;
    const uint64_t h = nn__silicon__block(), d = c->d, rep = c->v_heads / c->k_heads;
    const uint64_t ch = (2ull * c->k_heads + c->v_heads) * d, vd = c->v_heads * d;
    for (uint64_t t = 0u; t < c->rows; ++t) {
        const uint16_t* r = c->conved + t * ch;
        x86_avx2__zzprivate_step_head(c->S + h * d * d, r + (h / rep) * d, r + c->k_heads * d + (h / rep) * d, r + 2ull * c->k_heads * d + h * d,
                                      c->z + t * vd + h * d, c->beta[t * c->v_heads + h], c->g[t * c->v_heads + h], c->w,
                                      c->out + t * vd + h * d, d, c->gate, c->over);
    }
}
static inline bool x86_avx2__zzprivate_step_fit(uint64_t key_heads, uint64_t value_heads, uint64_t head_dimension) {
    return head_dimension != 0u && head_dimension % 8u == 0u && head_dimension <= 256u && key_heads != 0u && value_heads % key_heads == 0u;
}
static void nn_x86_avx2__vector__delta_update_readout_rmsnorm_gate(float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* gate,
                                             const uint16_t* weight, uint16_t* out, uint64_t key_heads, uint64_t value_heads, uint64_t head_dimension,
                                             unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_step_fit(key_heads, value_heads, head_dimension)) {
        nn_base__vector__delta_update_readout_rmsnorm_gate(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, overflowed); return;
    }
    x86_avx2__step_call c = { state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, 1u, NN__DELTANET__GATE_SILU, overflowed };
    x86_avx2__zzpackage_run((uint32_t)value_heads, x86_avx2__zzprivate_steps, &c);
}
/* ⭐ The prompt's rows: the step's own arithmetic a row at a time, so the two doors agree byte for byte. */
static void nn_x86_avx2__matrix__delta_update_readout_rmsnorm_gate_silu(float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* gate,
                                              const uint16_t* weight, uint16_t* out, uint64_t key_heads, uint64_t value_heads, uint64_t head_dimension,
                                              uint64_t rows, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_step_fit(key_heads, value_heads, head_dimension)) {
        nn_base__matrix__delta_update_readout_rmsnorm_gate_silu(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, rows, overflowed); return;
    }
    x86_avx2__step_call c = { state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, rows, NN__DELTANET__GATE_SILU, overflowed };
    x86_avx2__zzpackage_run((uint32_t)value_heads, x86_avx2__zzprivate_steps, &c);
}
/* ⭐ The same rows with the readout's gate named (Flash-Next's σ(z)): the one body, so silu(z) here is the plain door's
 * bytes. */
static void nn_x86_avx2__matrix__delta_update_readout_rmsnorm_gate(float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta,
                                                   const uint16_t* g, const uint16_t* weight, uint16_t* out, uint64_t key_heads,
                                                   uint64_t value_heads, uint64_t head_dimension, uint64_t rows, unsigned int gate,
                                                   unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_step_fit(key_heads, value_heads, head_dimension)
        || (gate != NN__DELTANET__GATE_SILU && gate != NN__DELTANET__GATE_SIGMOID)) {
        nn_base__matrix__delta_update_readout_rmsnorm_gate(state, convolved, z, beta, g, weight, out, key_heads, value_heads, head_dimension, rows, gate, overflowed); return;
    }
    x86_avx2__step_call c = { state, convolved, z, beta, g, weight, out, key_heads, value_heads, head_dimension, rows, gate, overflowed };
    x86_avx2__zzpackage_run((uint32_t)value_heads, x86_avx2__zzprivate_steps, &c);
}

/* ── THE MAP'S LOGITS OVER STREAMS OF FLOATS (DeepSeek's `nn__vector__attention_hyper_connection_logits_fp32`): a row a pool block, its sums in double ──
 * A row's logit is `Σ fn·s / rms(s)` over every stream's every element — 20,480 at DeepSeek-V4.1's shape — and a stream
 * may be as large as a sink token's (300,000 and more). nn's body on this family's one lane adds them in turn in a float:
 * 4.7e-05 of the largest from the sums in double (`MEASURED` node03 2026-11-08, test/src_gemv_27b_bench.cpp, nn's host
 * body's line). Here a row's two sums, the squares and the dot, are doubles — a half's float and a stream's float
 * multiply exactly in one — over four lanes and two sums each, folded in one order, and the logit rounded to a float
 * once. The squares are each row's own, the same sum in every row. */
typedef struct x86_avx2__hyper_logits_call {
    float* lg; const float* streams; const uint16_t* fn; uint64_t n; double eps;
} x86_avx2__hyper_logits_call;
/* One row of the map against one position's streams: the logit. */
static inline float x86_avx2__zzprivate_hyper_logit(const float* s, const uint16_t* f, uint64_t n, double eps) {
    __m256d q0 = _mm256_setzero_pd(), q1 = _mm256_setzero_pd(), d0 = _mm256_setzero_pd(), d1 = _mm256_setzero_pd();
    uint64_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const __m256 sv = _mm256_loadu_ps(s + i), fv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(f + i)));
        const __m256d slo = _mm256_cvtps_pd(_mm256_castps256_ps128(sv)), shi = _mm256_cvtps_pd(_mm256_extractf128_ps(sv, 1));
        const __m256d flo = _mm256_cvtps_pd(_mm256_castps256_ps128(fv)), fhi = _mm256_cvtps_pd(_mm256_extractf128_ps(fv, 1));
        q0 = _mm256_fmadd_pd(slo, slo, q0); q1 = _mm256_fmadd_pd(shi, shi, q1);
        d0 = _mm256_fmadd_pd(flo, slo, d0); d1 = _mm256_fmadd_pd(fhi, shi, d1);
    }
    double qs[4], ds[4];
    _mm256_storeu_pd(qs, _mm256_add_pd(q0, q1)); _mm256_storeu_pd(ds, _mm256_add_pd(d0, d1));
    double sq = (qs[0] + qs[1]) + (qs[2] + qs[3]), dot = (ds[0] + ds[1]) + (ds[2] + ds[3]);
    for (; i < n; ++i) {
        const double v = s[i];
        sq += v * v;
        dot += (double)_cvtsh_ss(f[i]) * v;
    }
    return (float)(dot / sqrt(sq / (double)n + eps));
}
static void x86_avx2__zzprivate_hyper_logits_fp32(void* a) {
    const x86_avx2__hyper_logits_call* c = (const x86_avx2__hyper_logits_call*)a;
    const uint64_t r = nn__silicon__block();
    c->lg[r] = x86_avx2__zzprivate_hyper_logit(c->streams, c->fn + r * c->n, c->n, c->eps);
}
static void nn_x86_avx2__vector__attention_hyper_connection_logits_fp32(float* lg, const float* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult,
                                                 float norm_eps) {
    const uint64_t rows = NN__HYPER__MIX(mult);
    if (hidden == 0u || mult == 0u || mult > NN__HYPER__MULT_MAX) {
        nn_base__vector__attention_hyper_connection_logits_fp32(lg, streams, fn, hidden, mult, norm_eps); return;
    }
    x86_avx2__hyper_logits_call c = { lg, streams, fn, mult * hidden, (double)norm_eps };
    x86_avx2__zzpackage_run((uint32_t)rows, x86_avx2__zzprivate_hyper_logits_fp32, &c);
}

/* The same for `rows` positions, a pool block a (position, row of the map): each logit the one-position door's to the
 * bit (`MEASURED` node-01 2026-12-09, test/src_nn_rows_words.py with NN_ROWS_ON=cpu). */
typedef struct x86_avx2__hyper_logits_rows_call {
    float* lg; const float* streams; const uint16_t* fn; uint64_t n; double eps; uint64_t mix; uint64_t lg_stride;
} x86_avx2__hyper_logits_rows_call;
static void x86_avx2__zzprivate_hyper_logits_rows_fp32(void* a) {
    const x86_avx2__hyper_logits_rows_call* c = (const x86_avx2__hyper_logits_rows_call*)a;
    const uint64_t b = nn__silicon__block(), t = b / c->mix, r = b - t * c->mix;
    c->lg[t * c->lg_stride + r] = x86_avx2__zzprivate_hyper_logit(c->streams + t * c->n, c->fn + r * c->n, c->n, c->eps);
}
static void nn_x86_avx2__matrix__attention_hyper_connection_logits_fp32(float* lg, const float* streams, const uint16_t* fn, uint64_t hidden,
                                                                        uint64_t mult, float norm_eps, uint64_t rows, uint64_t lg_stride) {
    if (hidden == 0u || mult == 0u || mult > NN__HYPER__MULT_MAX || rows == 0u || rows * NN__HYPER__MIX(mult) > 0xffffffffull) {
        nn_base__matrix__attention_hyper_connection_logits_fp32(lg, streams, fn, hidden, mult, norm_eps, rows, lg_stride); return;
    }
    x86_avx2__hyper_logits_rows_call c = { lg, streams, fn, mult * hidden, (double)norm_eps, NN__HYPER__MIX(mult), lg_stride };
    x86_avx2__zzpackage_run((uint32_t)(rows * NN__HYPER__MIX(mult)), x86_avx2__zzprivate_hyper_logits_rows_fp32, &c);
}

/* ── THE DELTANET'S CONV: a pool block a run of channels, the positions in turn ─────────────────────────────────────────
 * nn's definition (`kernels.cuh`): each channel's window of the last `NN__DELTANET__CONV_WINDOW` inputs and its taps, the
 * output `silu(Σ taps · window + tap · x)` as a half, the window slid by the input. nn's body gives a lane a channel and
 * strides the channels across the blocks, so on one lane a block read each row of `x` a channel at a time — `MEASURED` (the
 * family's launch profile, the 35B's prompt of 1,037 on the CPU alone) 2.8 s, 19 ms a call. Here a block takes 64
 * channels: their taps and windows once as floats, then each position's 64 inputs together, eight channels a vector, the
 * sum in nn's order a channel (each tap a multiply-add onto it), libm's `expf` for the silu as nn's. ⛳ The one-position
 * door is the same body at one row, so the two forms agree to the bit. */
#define X86_AVX2__ZZPRIVATE_CONV_RUN 64u
typedef struct x86_avx2__conv_call {
    uint16_t* o; uint16_t* s; const uint16_t* w; const uint16_t* x; uint64_t ch, rows; unsigned int* over;
} x86_avx2__conv_call;
static void x86_avx2__zzprivate_conv(void* a) {
    const x86_avx2__conv_call* c = (const x86_avx2__conv_call*)a;
    const uint64_t c0 = (uint64_t)nn__silicon__block() * X86_AVX2__ZZPRIVATE_CONV_RUN;
    const uint64_t n = c->ch - c0 < X86_AVX2__ZZPRIVATE_CONV_RUN ? c->ch - c0 : X86_AVX2__ZZPRIVATE_CONV_RUN;
    float wt[NN__DELTANET__CONV_TAPS][X86_AVX2__ZZPRIVATE_CONV_RUN] __attribute__((aligned(32)));
    float st[NN__DELTANET__CONV_WINDOW][X86_AVX2__ZZPRIVATE_CONV_RUN] __attribute__((aligned(32)));
    for (uint64_t j = 0; j < n; ++j) {
        for (unsigned t = 0u; t < NN__DELTANET__CONV_TAPS; ++t) wt[t][j] = _cvtsh_ss(c->w[(c0 + j) * NN__DELTANET__CONV_TAPS + t]);
        for (unsigned t = 0u; t < NN__DELTANET__CONV_WINDOW; ++t) st[t][j] = _cvtsh_ss(c->s[(c0 + j) * NN__DELTANET__CONV_WINDOW + t]);
    }
    float acc[X86_AVX2__ZZPRIVATE_CONV_RUN] __attribute__((aligned(32))), xf[X86_AVX2__ZZPRIVATE_CONV_RUN] __attribute__((aligned(32)));
    for (uint64_t r = 0; r < c->rows; ++r) {
        const uint16_t* xr = c->x + r * c->ch + c0;
        uint16_t* orow = c->o + r * c->ch + c0;
        uint64_t j = 0;
        for (; j + 8u <= n; j += 8u) {
            const __m256 xv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(xr + j)));
            __m256 s = _mm256_fmadd_ps(_mm256_load_ps(wt[0] + j), _mm256_load_ps(st[0] + j), _mm256_setzero_ps());
            for (unsigned t = 1u; t < NN__DELTANET__CONV_WINDOW; ++t) s = _mm256_fmadd_ps(_mm256_load_ps(wt[t] + j), _mm256_load_ps(st[t] + j), s);
            s = _mm256_fmadd_ps(_mm256_load_ps(wt[NN__DELTANET__CONV_WINDOW] + j), xv, s);
            _mm256_store_ps(acc + j, s); _mm256_store_ps(xf + j, xv);
        }
        for (; j < n; ++j) {
            xf[j] = _cvtsh_ss(xr[j]);
            float s = 0.0f;
            for (unsigned t = 0u; t < NN__DELTANET__CONV_WINDOW; ++t) s = fmaf(wt[t][j], st[t][j], s);
            acc[j] = fmaf(wt[NN__DELTANET__CONV_WINDOW][j], xf[j], s);
        }
        for (j = 0; j < n; ++j) {
            orow[j] = nn_base__half__from_float(acc[j] / (1.0f + expf(-acc[j])), c->over);
            for (unsigned t = 0u; t + 1u < NN__DELTANET__CONV_WINDOW; ++t) st[t][j] = st[t + 1u][j];
            st[NN__DELTANET__CONV_WINDOW - 1u][j] = xf[j];
        }
    }
    for (uint64_t j = 0; j < n; ++j)
        for (unsigned t = 0u; t < NN__DELTANET__CONV_WINDOW; ++t) c->s[(c0 + j) * NN__DELTANET__CONV_WINDOW + t] = _cvtss_sh(st[t][j], 0);
}
static void nn_x86_avx2__deltanet__conv_step_rows(uint16_t* out, uint16_t* window, const uint16_t* weight, const uint16_t* values, uint64_t channels,
                                                   uint64_t rows, unsigned int* overflowed) {
    if (channels == 0u || rows == 0u) { nn_base__deltanet__conv_step_rows(out, window, weight, values, channels, rows, overflowed); return; }
    x86_avx2__zzpackage_start();
    x86_avx2__conv_call c = { out, window, weight, values, channels, rows, overflowed };
    x86_avx2__zzpackage_run((uint32_t)((channels + X86_AVX2__ZZPRIVATE_CONV_RUN - 1u) / X86_AVX2__ZZPRIVATE_CONV_RUN), x86_avx2__zzprivate_conv, &c);
}
static void nn_x86_avx2__deltanet__conv_step(uint16_t* out, uint16_t* window, const uint16_t* weight, const uint16_t* values, uint64_t channels,
                                                  unsigned int* overflowed) {
    nn_x86_avx2__deltanet__conv_step_rows(out, window, weight, values, channels, 1u, overflowed);
}

/* ── ⭐⭐ THE EXPERT-MAJOR GEMM — a row of the matrix decoded once to floats, then every pair's dot with it ───────
 * nn's definitions (`kernels.cuh`, the expert-major GEMM). A pool block takes a run of the matrix's rows; for
 * each it decodes the row into floats once — the levels as the gemv finds them — and then takes the row's dot
 * product with every pair's `x`, which was widened to floats once for the call. So a row's codes are read and
 * decoded once however many pairs use it, and one block owns a row for every pair, so the fp32 sum needs no
 * lock. Covers 4, 8 and 16 bits (the routers: a code is the weight, no scale) over whole blocks of 32 columns up to
 * 32,768; anything else is the generic door. */
#define X86_AVX2__ZZPRIVATE_GEMM_COLS 32768u
/* ⛳ THE PAIRS IN BLOCKS THAT FIT HALF THE L2: a matrix row meets every pair's `x`, and a prompt's 256 pairs of 2,048 to
 *   17,408 columns are 2-17 MB — out of any core's L2, so every row's tile read them from L3 (`MEASURED`, the sweep's dense
 *   prompt tiles, 256 rows: 0.06-0.12 TFLOP/s against the experts' 0.22). A block of pairs whose `x` fits half the L2
 *   (as the processor reports it, 256 KiB where it does not), at least twelve, goes through every row of the block's run
 *   before the next; a row's dots are the same arithmetic, so the answer is the same bits. */
static uint64_t x86_avx2__zzpackage_l2 = 256u * 1024u;
/* ⛳ THE INT8 GEMM'S ROW OF LEVELS ON THE STACK AT THE ROW'S OWN WIDTH (`cols` bytes): a frame of the widest row would be
 *   probed a page at a time on every call where GCC's stack-clash protection is on (by default here), and a buffer a thread
 *   in its place was slower — the int8 GEMM's weighted sums 368 -> 574 us (`MEASURED`, the sweep). The float GEMM's six
 *   decoded rows, 768 KiB at the widest, take the thread's scratch (`x86_avx2__zzprivate_rows_scratch`), fetched once a
 *   tile. */
static inline uint64_t x86_avx2__zzprivate_pair_block(uint64_t columns) {
    const uint64_t fit = x86_avx2__zzpackage_l2 / 2u / (columns * 4u);
    return fit < 12u ? 12u : fit - fit % 12u;
}

typedef struct x86_avx2__rows_call {
    uint16_t* out; float* acc; const uint8_t* weights; const uint8_t* luts; const float* xf; const uint32_t* rows;
    const uint16_t* w; uint64_t count, d, out_rows, cols; unsigned int* over;
    nn__expert_groups g; uint64_t total;   /* several matrices: `g`, and all their rows */
    uint64_t xf_at[NN__EXPERT_GROUPS__MAX]; /* where each group's widened pairs begin in `xf` */
} x86_avx2__rows_call;

/* Row `r` of a matrix decoded into `wf`, `cols` floats. */
static inline void x86_avx2__zzpackage_decode_row(uint64_t d, const uint8_t* row, uint64_t columns, float* wf, __m256i tlo, __m256i thi) {
    if (d == 16u) {
        for (uint64_t k = 0; k < columns; k += 8u)
            _mm256_store_ps(wf + k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + 2u * k))));
    } else if (d == 4u) {
        const __m128i fifteen = _mm_set1_epi8(15);
        for (uint64_t k = 0; k < columns; k += 32u) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(row + k / 2u));
            const __m128i lo = _mm_and_si128(v, fifteen), hi = _mm_and_si128(_mm_srli_epi16(v, 4), fifteen);
            const __m256i idx = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            const __m256i bl = _mm256_shuffle_epi8(tlo, idx), bh = _mm256_shuffle_epi8(thi, idx);
            const __m256i h0 = _mm256_unpacklo_epi8(bl, bh), h1 = _mm256_unpackhi_epi8(bl, bh);
            _mm256_store_ps(wf + k,       _mm256_cvtph_ps(_mm256_castsi256_si128(h0)));
            _mm256_store_ps(wf + k + 8u,  _mm256_cvtph_ps(_mm256_castsi256_si128(h1)));
            _mm256_store_ps(wf + k + 16u, _mm256_cvtph_ps(_mm256_extracti128_si256(h0, 1)));
            _mm256_store_ps(wf + k + 24u, _mm256_cvtph_ps(_mm256_extracti128_si256(h1, 1)));
        }
    } else {
        for (uint64_t k = 0; k < columns; k += 8u)
            _mm256_store_ps(wf + k, _mm256_i32gather_ps(x86_avx2__zzprivate_levels8,
                                                        _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(row + k))), 4));
    }
}
static inline float x86_avx2__zzprivate_dotf(const float* first, const float* second, uint64_t length) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (uint64_t k = 0; k < length; k += 32u) {
        a0 = _mm256_fmadd_ps(_mm256_load_ps(first + k),       _mm256_loadu_ps(second + k),       a0);
        a1 = _mm256_fmadd_ps(_mm256_load_ps(first + k + 8u),  _mm256_loadu_ps(second + k + 8u),  a1);
        a2 = _mm256_fmadd_ps(_mm256_load_ps(first + k + 16u), _mm256_loadu_ps(second + k + 16u), a2);
        a3 = _mm256_fmadd_ps(_mm256_load_ps(first + k + 24u), _mm256_loadu_ps(second + k + 24u), a3);
    }
    return x86_avx2__zzpackage_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}
/* A pair's product with a decoded row, weighted into the running sum or rounded into `out`. */
static inline void x86_avx2__zzprivate_put(float vector, const uint32_t* rows, const uint16_t* weight, uint64_t j, uint64_t out_rows, uint64_t r,
                                           uint16_t* out, float* acc, unsigned int* overflowed) {
    const uint64_t at = (uint64_t)rows[2u * j + 1u] * out_rows + r;
    if (out) out[at] = nn_base__half__from_float(vector, overflowed);
    else acc[at] += vector * _cvtsh_ss(weight[rows[2u * j]]);
}
/* One matrix row against its pairs, their `x` widened at `xf`, pair `j`'s at `xf + j·cols`: decoded into the thread's
 * scratch, or a pair at a time from the codes when there is no room — the gemv's dot either way. */
static inline void x86_avx2__zzprivate_row_pairs(uint64_t d, const uint8_t* row, float scale, const float* xf, const uint32_t* rows,
                                                 const uint16_t* weight, uint64_t count, uint64_t columns, uint64_t out_rows, uint64_t r,
                                                 uint16_t* out, float* acc, unsigned int* overflowed, __m256i tlo, __m256i thi) {
    if (count == 0u) return;
    float* wf = x86_avx2__zzprivate_rows_scratch(columns);
    if (!wf) {
        for (uint64_t j = 0; j < count; ++j) {
            const float* x = xf + j * columns;
            const float v = d == 4u ? x86_avx2__zzprivate_dot4(row, x, columns, tlo, thi) : d == 8u ? x86_avx2__zzprivate_dot8(row, x, columns)
                          : x86_avx2__zzprivate_dot16((const uint16_t*)(const void*)row, x, columns);
            x86_avx2__zzprivate_put(v * scale, rows, weight, j, out_rows, r, out, acc, overflowed);
        }
        return;
    }
    x86_avx2__zzpackage_decode_row(d, row, columns, wf, tlo, thi);
    for (uint64_t j = 0; j < count; ++j)
        x86_avx2__zzprivate_put(x86_avx2__zzprivate_dotf(wf, xf + j * columns, columns) * scale, rows, weight, j, out_rows, r, out, acc, overflowed);
}
/* ⭐ THREE ROWS BY FOUR PAIRS, A SUM A PASS — the AVX-512 tile's arrangement in sixteen registers. A dot sums chunk `c` of 8
 *   columns into sum `c % 4`, so a pass over chunks e, e + 4, … gives every (row, pair) of the tile its sum `e` — 12 in
 *   flight, each load of a row serving four products and each load of a pair's `x` three — and the four passes' sums are
 *   added as `x86_avx2__zzprivate_dotf` adds its own: the gemv's bits. ⛳ Called with a literal `n`. */
#define X86_AVX2__ZZPRIVATE_TILE_ROWS2 3u
static inline void x86_avx2__zzprivate_three_rows(const float* const* weight, const float* const* xq, uint64_t length, uint64_t columns, float v[3][4]) {
    __m256 keep[4][3][4];
    for (uint64_t e = 0; e < 4u; ++e) {
        __m256 s[3][4];
        for (int a = 0; a < 3; ++a) for (uint64_t q = 0; q < length; ++q) s[a][q] = _mm256_setzero_ps();
        for (uint64_t k = 8u * e; k < columns; k += 32u) {
            const __m256 w0 = _mm256_load_ps(weight[0] + k), w1 = _mm256_load_ps(weight[1] + k), w2 = _mm256_load_ps(weight[2] + k);
            for (uint64_t q = 0; q < length; ++q) {
                const __m256 x = _mm256_loadu_ps(xq[q] + k);
                s[0][q] = _mm256_fmadd_ps(w0, x, s[0][q]); s[1][q] = _mm256_fmadd_ps(w1, x, s[1][q]); s[2][q] = _mm256_fmadd_ps(w2, x, s[2][q]);
            }
        }
        for (int a = 0; a < 3; ++a) for (uint64_t q = 0; q < length; ++q) keep[e][a][q] = s[a][q];
    }
    for (int a = 0; a < 3; ++a)
        for (uint64_t q = 0; q < length; ++q)
            v[a][q] = x86_avx2__zzpackage_hsum(_mm256_add_ps(_mm256_add_ps(keep[0][a][q], keep[1][a][q]), _mm256_add_ps(keep[2][a][q], keep[3][a][q])));
}
/* Rows `r` to `r + 2` of a matrix against their pairs, decoded once into the thread's scratch. */
static inline void x86_avx2__zzprivate_rows3_pairs(uint64_t d, const uint8_t* const* row, const float* scale, const float* xf,
                                                   const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t columns, uint64_t out_rows,
                                                   uint64_t r, uint16_t* out, float* acc, unsigned int* overflowed, __m256i tlo, __m256i thi) {
    float* room = count != 0u ? x86_avx2__zzprivate_rows_scratch(X86_AVX2__ZZPRIVATE_TILE_ROWS2 * columns) : 0;
    if (!room) {
        for (uint64_t a = 0; a < X86_AVX2__ZZPRIVATE_TILE_ROWS2; ++a)
            x86_avx2__zzprivate_row_pairs(d, row[a], scale[a], xf, rows, weight, count, columns, out_rows, r + a, out, acc, overflowed, tlo, thi);
        return;
    }
    const float* wf[3];
    for (uint64_t a = 0; a < X86_AVX2__ZZPRIVATE_TILE_ROWS2; ++a) {
        x86_avx2__zzpackage_decode_row(d, row[a], columns, room + a * columns, tlo, thi);
        wf[a] = room + a * columns;
    }
    for (uint64_t j = 0; j < count; j += 4u) {
        const uint64_t n = count - j < 4u ? count - j : 4u;
        const float* xq[4] = { xf + j * columns, xf + (j + (n > 1u ? 1u : 0u)) * columns, xf + (j + (n > 2u ? 2u : 0u)) * columns,
                               xf + (j + (n > 3u ? 3u : 0u)) * columns };
        float v[3][4];
        if (n == 4u) x86_avx2__zzprivate_three_rows(wf, xq, 4u, columns, v);
        else if (n == 3u) x86_avx2__zzprivate_three_rows(wf, xq, 3u, columns, v);
        else if (n == 2u) x86_avx2__zzprivate_three_rows(wf, xq, 2u, columns, v);
        else x86_avx2__zzprivate_three_rows(wf, xq, 1u, columns, v);
        for (uint64_t a = 0; a < X86_AVX2__ZZPRIVATE_TILE_ROWS2; ++a)
            for (uint64_t q = 0; q < n; ++q) x86_avx2__zzprivate_put(v[a][q] * scale[a], rows, weight, j + q, out_rows, r + a, out, acc, overflowed);
    }
}
static void x86_avx2__zzprivate_expert_rows(void* a) {
    const x86_avx2__rows_call* c = (const x86_avx2__rows_call*)a;
    __m256i tlo, thi; x86_avx2__zzpackage_tables4(&tlo, &thi);
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t r0 = c->out_rows * b / n, r1 = c->out_rows * (b + 1u) / n, row_bytes = c->cols * c->d / 8u;
    const uint64_t block = x86_avx2__zzprivate_pair_block(c->cols);
    for (uint64_t j0 = 0; j0 < c->count; j0 += block) {
        const uint64_t m = c->count - j0 < block ? c->count - j0 : block;
        uint64_t r = r0;
        for (; r + X86_AVX2__ZZPRIVATE_TILE_ROWS2 <= r1; r += X86_AVX2__ZZPRIVATE_TILE_ROWS2) {
            const uint8_t* row[3]; float scale[3];
            for (uint64_t a = 0; a < X86_AVX2__ZZPRIVATE_TILE_ROWS2; ++a) {
                row[a] = c->weights + (r + a) * row_bytes; scale[a] = x86_avx2__zzpackage_gemm_scale(c->luts, c->d, r + a);
            }
            x86_avx2__zzprivate_rows3_pairs(c->d, row, scale, c->xf + j0 * c->cols, c->rows + 2u * j0, c->w, m, c->cols, c->out_rows, r,
                                            c->out, c->acc, c->over, tlo, thi);
        }
        for (; r < r1; ++r)
            x86_avx2__zzprivate_row_pairs(c->d, c->weights + r * row_bytes, x86_avx2__zzpackage_gemm_scale(c->luts, c->d, r), c->xf + j0 * c->cols,
                                          c->rows + 2u * j0, c->w, m, c->cols, c->out_rows, r, c->out, c->acc, c->over, tlo, thi);
    }
}
static void x86_avx2__zzprivate_expert_groups(void* a) {
    const x86_avx2__rows_call* c = (const x86_avx2__rows_call*)a;
    __m256i tlo, thi; x86_avx2__zzpackage_tables4(&tlo, &thi);
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ) {
        while (t >= base + c->g.out_rows[i]) { base += c->g.out_rows[i]; ++i; }
        const uint64_t r = t - base, row_bytes = c->cols * c->g.d[i] / 8u;
        const uint8_t* codes = (const uint8_t*)(uintptr_t)c->g.codes[i];
        const uint8_t* luts = (const uint8_t*)(uintptr_t)c->g.luts[i];
        if (t + X86_AVX2__ZZPRIVATE_TILE_ROWS2 <= t1 && r + X86_AVX2__ZZPRIVATE_TILE_ROWS2 <= c->g.out_rows[i]) {   /* three rows of one matrix */
            const uint8_t* row[3]; float scale[3];
            for (uint64_t a = 0; a < X86_AVX2__ZZPRIVATE_TILE_ROWS2; ++a) {
                row[a] = codes + (r + a) * row_bytes; scale[a] = x86_avx2__zzpackage_gemm_scale(luts, c->g.d[i], r + a);
            }
            x86_avx2__zzprivate_rows3_pairs(c->g.d[i], row, scale, c->xf + c->xf_at[i], c->rows + 2u * c->g.pairs_at[i], 0, c->g.pairs[i],
                                            c->cols, c->g.out_rows[i], r, c->out + c->g.out_at[i], 0, c->over, tlo, thi);
            t += X86_AVX2__ZZPRIVATE_TILE_ROWS2;
        } else {
            x86_avx2__zzprivate_row_pairs(c->g.d[i], codes + r * row_bytes, x86_avx2__zzpackage_gemm_scale(luts, c->g.d[i], r), c->xf + c->xf_at[i],
                                          c->rows + 2u * c->g.pairs_at[i], 0, c->g.pairs[i], c->cols, c->g.out_rows[i], r,
                                          c->out + c->g.out_at[i], 0, c->over, tlo, thi);
            t += 1u;
        }
    }
}
/* Pairs' `x` rows widened to floats, pair `j` at `xf + j·cols` — for a 4-bit matrix under the AVX-512 bodies split as
 * their decoded rows are, each run of 32 its even columns then its odd. */
static inline void x86_avx2__zzprivate_widen_pairs(float* xf, const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t d,
                                                   uint64_t columns) {
    for (uint64_t j = 0; j < count; ++j) {
        const uint16_t* xr = values + (uint64_t)rows[2u * j] * columns;
        if (x86_avx2__zzpackage_wide && d == 4u) { x86_avx2__zzprivate_split_512(xf + j * columns, xr, columns); continue; }
        for (uint64_t k = 0; k < columns; k += 8u)
            _mm256_storeu_ps(xf + j * columns + k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(xr + k))));
    }
}
static inline bool x86_avx2__zzprivate_gemm_fit(uint64_t d, uint64_t columns) {
    return (d == 4u || d == 8u || d == 16u) && columns != 0u && columns % 32u == 0u && columns <= X86_AVX2__ZZPRIVATE_GEMM_COLS;
}
static void nn_x86_avx2__expert__rows(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                           const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t d, uint64_t out_rows,
                                           uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = columns * d / 8u;
    if (!x86_avx2__zzprivate_gemm_fit(d, columns) || count == 0u || out_rows > weights_room / row_bytes || (d != 16u && out_rows > scales_room / 2u)
     || !x86_avx2__zzpackage_x_room_for(count * columns)) {
        nn_base__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, d, out_rows, columns, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_widen_pairs(x86_avx2__zzpackage_xf, values, rows, count, d, columns);
    x86_avx2__rows_call c = {};
    c.out = out; c.weights = weights; c.luts = scales; c.xf = x86_avx2__zzpackage_xf; c.rows = rows;
    c.count = count; c.d = d; c.out_rows = out_rows; c.cols = columns; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(out_rows),
                            x86_avx2__zzpackage_wide ? x86_avx2__zzprivate_expert_rows_512 : x86_avx2__zzprivate_expert_rows, &c);
}
static void nn_x86_avx2__expert__rows_sum(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                               const uint16_t* values, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t d,
                                               uint64_t out_rows, uint64_t columns) {
    const uint64_t row_bytes = columns * d / 8u;
    if (!x86_avx2__zzprivate_gemm_fit(d, columns) || count == 0u || out_rows > weights_room / row_bytes || (d != 16u && out_rows > scales_room / 2u)
     || !x86_avx2__zzpackage_x_room_for(count * columns)) {
        nn_base__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_widen_pairs(x86_avx2__zzpackage_xf, values, rows, count, d, columns);
    x86_avx2__rows_call c = {};
    c.acc = acc; c.weights = weights; c.luts = scales; c.xf = x86_avx2__zzpackage_xf; c.rows = rows; c.w = weight;
    c.count = count; c.d = d; c.out_rows = out_rows; c.cols = columns;
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(out_rows),
                            x86_avx2__zzpackage_wide ? x86_avx2__zzprivate_expert_rows_512 : x86_avx2__zzprivate_expert_rows, &c);
}
static void nn_x86_avx2__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows, uint64_t columns,
                                             unsigned int* overflowed) {
    bool fit = gate.count != 0u && gate.count <= NN__EXPERT_GROUPS__MAX;
    uint64_t total = 0u, pairs = 0u;
    for (uint64_t i = 0u; fit && i < gate.count; ++i) {
        fit = x86_avx2__zzprivate_gemm_fit(gate.d[i], columns) && gate.out_rows[i] != 0u;
        total += gate.out_rows[i]; pairs += gate.pairs[i];
    }
    if (!fit || !x86_avx2__zzpackage_x_room_for(pairs * columns)) { nn_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed); return; }
    x86_avx2__zzpackage_start();
    x86_avx2__rows_call c = {};
    uint64_t placed = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) {
        c.xf_at[i] = placed * columns;
        x86_avx2__zzprivate_widen_pairs(x86_avx2__zzpackage_xf + placed * columns, values, rows + 2u * gate.pairs_at[i], gate.pairs[i], gate.d[i], columns);
        placed += gate.pairs[i];
    }
    c.out = out; c.xf = x86_avx2__zzpackage_xf; c.rows = rows; c.cols = columns; c.over = overflowed; c.g = gate; c.total = total;
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(total),
                            x86_avx2__zzpackage_wide ? x86_avx2__zzprivate_expert_groups_512 : x86_avx2__zzprivate_expert_groups, &c);
}

/* ── THE EXPERT-MAJOR GEMM IN int8 WITH ONE SCALE A VECTOR — nn's A GEMM doors (`…_int8_tq4_…`) (NN-272's A, ▶
 *   src/docs/design/pending/integer_experts.md): each row of `x` the pairs name quantised once by its own largest (nn's
 *   functions, eight at a time as the GEMV's `quantise_vectors`), a matrix row's codes turned into int8 levels once for its
 *   pairs, each pair's products `maddubs` then `madd` into int32s over the whole row, and nn's float step of that integer
 *   — a row the GEMV's bits. */
typedef struct x86_avx2__int8_call {
    const uint16_t* x; int8_t* xq; float* xs; uint64_t cols, x0, nx;                  /* rows x0 .. x0 + nx, quantised */
    uint16_t* out; float* acc; const uint8_t* weights; const uint8_t* luts; const uint32_t* rows; const uint16_t* w;
    uint64_t count, out_rows;                                                          /* one matrix */
    nn__expert_groups g; uint64_t total;                                              /* several */
    unsigned int* over;
} x86_avx2__int8_call;
static inline float x86_avx2__zzprivate_quantise_one(const uint16_t* v, int8_t* q, uint64_t columns) {
    const __m256i magnitude = _mm256_set1_epi32(0x7FFF), infinity = _mm256_set1_epi32(0x7C00);
    __m256i mx = _mm256_setzero_si256();
    for (uint64_t c = 0u; c < columns; c += 8u) {
        const __m256i m = _mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(v + c))), magnitude);
        mx = _mm256_max_epi32(mx, _mm256_and_si256(m, _mm256_cmpgt_epi32(infinity, m)));   /* infinities and NaNs not a scale */
    }
    uint32_t lanes[8]; _mm256_storeu_si256((__m256i*)lanes, mx);
    uint32_t largest = 0u;
    for (uint32_t k = 0u; k < 8u; ++k) largest = lanes[k] > largest ? lanes[k] : largest;
    const float m = nn_base__expert__int8_vector_largest(largest), inverse = nn_base__expert__int8_vector_inverse(m);
    const __m256 inv = _mm256_set1_ps(inverse), half = _mm256_set1_ps(0.5f), sign = _mm256_set1_ps(-0.0f);
    for (uint64_t c = 0u; c < columns; c += 8u) {
        const __m256 t = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(v + c))), inv);
        const __m256i r = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_andnot_ps(sign, t), half));
        const __m256i signed_r = _mm256_sign_epi32(r, _mm256_castps_si256(_mm256_or_ps(t, _mm256_set1_ps(1.0f))));
        const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(signed_r), _mm256_extracti128_si256(signed_r, 1));
        _mm_storel_epi64((__m128i*)(q + c), _mm_packs_epi16(w, w));
    }
    return m;
}
static void x86_avx2__zzprivate_quantise_rows_vector(void* a) {
    const x86_avx2__int8_call* c = (const x86_avx2__int8_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    for (uint64_t r = c->nx * b / n; r < c->nx * (b + 1u) / n; ++r)
        c->xs[r] = x86_avx2__zzprivate_quantise_one(c->x + (c->x0 + r) * c->cols, c->xq + r * c->cols, c->cols);
}
static inline int32_t x86_avx2__zzprivate_sum8_i32(__m256i s) {
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
    return _mm_cvtsi128_si32(t);
}
/* One matrix row against its pairs: its codes to int8 levels once, then the pairs four at a time, each its integer whole. */
static inline void x86_avx2__zzprivate_row_pairs_i8v(const uint8_t* row, uint16_t row_scale, const x86_avx2__int8_call* c,
                                                     const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows,
                                                     uint64_t r, uint16_t* out, float* acc, __m256i t8) {
    const uint64_t columns = c->cols;
    int8_t w8[columns] __attribute__((aligned(32)));
    const __m128i fifteen = _mm_set1_epi8(15);
    for (uint64_t k = 0; k < columns; k += 32u) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(row + k / 2u));
        const __m128i lo = _mm_and_si128(v, fifteen), hi = _mm_and_si128(_mm_srli_epi16(v, 4), fifteen);
        _mm256_store_si256((__m256i*)(w8 + k), _mm256_shuffle_epi8(t8, _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi))));
    }
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint64_t j = 0; j < count; j += 4u) {
        const uint64_t n = count - j < 4u ? count - j : 4u;
        const int8_t* xr[4];
        float m[4];
        for (uint64_t q = 0; q < 4u; ++q) {
            const uint64_t xrow = (uint64_t)rows[2u * (j + (q < n ? q : 0u))] - c->x0;
            xr[q] = c->xq + xrow * columns; m[q] = c->xs[xrow];
        }
        __m256i s4[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
        for (uint64_t k = 0; k < columns; k += 32u) {
            const __m256i wv = _mm256_load_si256((const __m256i*)(w8 + k)), aw = _mm256_abs_epi8(wv);
            for (uint64_t q = 0; q < n; ++q)
                s4[q] = _mm256_add_epi32(s4[q], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(
                                             _mm256_loadu_si256((const __m256i*)(xr[q] + k)), wv)), ones));
        }
        for (uint64_t q = 0; q < n; ++q) {
            const float v = nn_base__expert__int8_vector_value(x86_avx2__zzprivate_sum8_i32(s4[q]), m[q], row_scale);
            const uint64_t at = (uint64_t)rows[2u * (j + q) + 1u] * out_rows + r;
            if (out) out[at] = nn_base__half__from_float(v, c->over);
            else acc[at] = nn_base__float__add(acc[at], nn_base__float__multiply(v, _cvtsh_ss(weight[rows[2u * (j + q)]])));
        }
    }
}
static inline uint16_t x86_avx2__zzprivate_row_scale_bits(const uint8_t* luts, uint64_t r) {
    return (uint16_t)((uint32_t)luts[2u * r] | ((uint32_t)luts[2u * r + 1u] << 8));
}
static void x86_avx2__zzprivate_expert_rows_i8v(void* a) {
    const x86_avx2__int8_call* c = (const x86_avx2__int8_call*)a;
    const __m256i t8 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)nn_base__turboquant__levels_int8(4u)));
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), row_bytes = c->cols / 2u;
    for (uint64_t r = c->out_rows * b / n; r < c->out_rows * (b + 1u) / n; ++r)
        x86_avx2__zzprivate_row_pairs_i8v(c->weights + r * row_bytes, x86_avx2__zzprivate_row_scale_bits(c->luts, r), c, c->rows, c->w,
                                          c->count, c->out_rows, r, 0, c->acc, t8);
}
static void x86_avx2__zzprivate_expert_groups_i8v(void* a) {
    const x86_avx2__int8_call* c = (const x86_avx2__int8_call*)a;
    const __m256i t8 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)nn_base__turboquant__levels_int8(4u)));
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ++t) {
        while (t >= base + c->g.out_rows[i]) { base += c->g.out_rows[i]; ++i; }
        const uint64_t r = t - base;
        x86_avx2__zzprivate_row_pairs_i8v((const uint8_t*)(uintptr_t)c->g.codes[i] + r * (c->cols / 2u),
                                          x86_avx2__zzprivate_row_scale_bits((const uint8_t*)(uintptr_t)c->g.luts[i], r), c,
                                          c->rows + 2u * c->g.pairs_at[i], 0, c->g.pairs[i], c->g.out_rows[i], r, c->out + c->g.out_at[i], 0, t8);
    }
}
/* ⛳ A LAUNCH'S BLOCKS BY ITS WORK: a block a thread, and a second, third or fourth round only for products that pay for
 *   them. A claim and a count of blocks done are each an atomic on the pool's one line, which every thread takes in turn,
 *   so four blocks a thread over a few million products spent more on the line than on the rows. `MEASURED` node03, a call
 *   the median of 200 (measurements/2026-12-17_nn286_a_gemm_x86_node03.md): the 35B's downs, 2048 x 512 with 8 pairs, 68-83
 *   -> 51 us; the weighted sum 2048 x 512 of 19 pairs 241-246 -> 135-138 us. A block's rows are whole rows, so the
 *   answer is the same bits however many there are. */
#define X86_AVX2__ZZPRIVATE_INT8_ROUND (1ull << 19)        /* products a thread a round */
static inline uint32_t x86_avx2__zzpackage_int8_blocks(uint64_t rows, uint64_t products) {
    const uint32_t found = x86_avx2__zzpackage_threads();
    const uint64_t threads = found > 0u ? found : 1u;       /* never none: ▶ `x86_avx2__zzpackage_blocks_for` */
    uint64_t rounds = products / (threads * X86_AVX2__ZZPRIVATE_INT8_ROUND);
    rounds = rounds < 1u ? 1u : (rounds > 4u ? 4u : rounds);
    return (uint32_t)(rows < threads * rounds ? rows : threads * rounds);
}
/* The rows of `x` the pairs name — the run from the lowest to the highest — each quantised by its own largest: on the
 * caller when they are few, else on the pool. ⛳ A FEW ROWS ARE NOT WORTH A LAUNCH: an expert's downs read its own
 *   eight or so activation rows, 4,096 values at 512 columns, which the caller quantises in ~2 us, and a launch to share
 *   them cost more than all of it. `MEASURED` node03 (the record above): the 35B's downs 2048 x 512 with 8 pairs, the
 *   rows quantised on the pool then on the caller, 183-205 -> 84-85 us a call. */
#define X86_AVX2__ZZPRIVATE_INT8_QUANTISE_HERE 32768u      /* values the caller quantises itself */
static inline bool x86_avx2__zzprivate_quantise_pairs_vector(x86_avx2__int8_call* c, const uint16_t* values, const uint32_t* rows,
                                                             uint64_t pairs, uint64_t columns) {
    uint64_t lo = ~0ull, hi = 0u;
    for (uint64_t j = 0; j < pairs; ++j) {
        if ((uint64_t)rows[2u * j] < lo) lo = rows[2u * j];
        if ((uint64_t)rows[2u * j] + 1u > hi) hi = (uint64_t)rows[2u * j] + 1u;
    }
    if (pairs == 0u || !x86_avx2__zzpackage_x_room_for((hi - lo) * columns)) return false;
    c->x = values; c->xq = x86_avx2__zzpackage_xq; c->xs = x86_avx2__zzpackage_xs; c->cols = columns; c->x0 = lo; c->nx = hi - lo;
    if (c->nx * columns <= X86_AVX2__ZZPRIVATE_INT8_QUANTISE_HERE) {
        for (uint64_t r = 0u; r < c->nx; ++r)
            c->xs[r] = x86_avx2__zzprivate_quantise_one(values + (lo + r) * columns, c->xq + r * columns, columns);
        return true;
    }
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(c->nx), x86_avx2__zzprivate_quantise_rows_vector, c);
    return true;
}
static inline bool x86_avx2__zzprivate_int8_vector_fit(uint64_t d, uint64_t columns) {
    return d == 4u && columns != 0u && columns % 32u == 0u && columns <= X86_AVX2__ZZPRIVATE_GEMM_COLS;
}
static void nn_x86_avx2__expert__rows_sum_int8_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                      uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                      uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns) {
    x86_avx2__int8_call c = {};
    if (!x86_avx2__zzprivate_int8_vector_fit(d, columns) || count == 0u || out_rows > weights_room / (columns / 2u) || out_rows > scales_room / 2u) {
        nn_base__expert__rows_sum_int8_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns); return;
    }
    x86_avx2__zzpackage_start();
    if (!x86_avx2__zzprivate_quantise_pairs_vector(&c, values, rows, count, columns)) {
        nn_base__expert__rows_sum_int8_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns); return;
    }
    c.acc = acc; c.weights = weights; c.luts = scales; c.rows = rows; c.w = weight; c.count = count; c.out_rows = out_rows;
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_int8_blocks(out_rows, out_rows * count * columns), x86_avx2__zzprivate_expert_rows_i8v, &c);
}
static void nn_x86_avx2__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                                      const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    bool fit = gate.count != 0u && gate.count <= NN__EXPERT_GROUPS__MAX;
    uint64_t total = 0u, last = 0u, products = 0u;
    for (uint64_t i = 0u; fit && i < gate.count; ++i) {
        fit = x86_avx2__zzprivate_int8_vector_fit(gate.d[i], columns) && gate.out_rows[i] != 0u;
        total += gate.out_rows[i]; products += gate.out_rows[i] * gate.pairs[i] * columns;
        if (gate.pairs_at[i] + gate.pairs[i] > last) last = gate.pairs_at[i] + gate.pairs[i];
    }
    x86_avx2__int8_call c = {};
    if (fit) x86_avx2__zzpackage_start();
    if (!fit || !x86_avx2__zzprivate_quantise_pairs_vector(&c, values, rows, last, columns)) {
        nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16(out, gate, values, rows, columns, overflowed); return;
    }
    c.out = out; c.rows = rows; c.g = gate; c.total = total; c.over = overflowed;
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_int8_blocks(total, products), x86_avx2__zzprivate_expert_groups_i8v, &c);
}

/* ── THE ROTATION A HEAD AT A TIME — `nn__vector__hadamard_blocks`, a butterfly a block ─────────────────────────────────────────
 * nn's definition (`kernels.cuh`): blocks of `block` (a power of two, at most 512), each `out = H·(S ⊙ in) / √block`,
 * or with `inverse` `S ⊙ H·in / √block`; the generic body sums each output directly over its block, O(b²), with a lane an
 * output. Here a pool block takes whole Hadamard blocks and runs the butterfly in floats — O(b log b), the same matrix
 * (Sylvester's order, `(-1)^popcount(r & c)`) — and rounds each output to a half once, as the generic body does; only the
 * order of the float sums differs. `MEASURED` before: ~9 ms of the 35B's ~87 ms a token on the CPU alone. */
typedef struct x86_avx2__hblocks_call {
    uint16_t* out; const uint16_t* in; const uint16_t* sign; uint64_t n, block, inverse; unsigned int* over;
} x86_avx2__hblocks_call;
static void x86_avx2__zzprivate_hblocks(void* a) {
    const x86_avx2__hblocks_call* c = (const x86_avx2__hblocks_call*)a;
    const uint64_t count = c->n / c->block, b = nn__silicon__block(), nb = nn__silicon__blocks();
    const uint64_t q0 = count * b / nb, q1 = count * (b + 1u) / nb, B = c->block;
    const float norm = 1.0f / sqrtf((float)B);
    float v[512];
    for (uint64_t q = q0; q < q1; ++q) {
        const uint64_t at = q * B;
        for (uint64_t e = 0u; e < B; ++e) v[e] = _cvtsh_ss(c->in[at + e]) * (c->inverse ? 1.0f : _cvtsh_ss(c->sign[e]));
        for (uint64_t h = 1u; h < B; h <<= 1)
            for (uint64_t i = 0u; i < B; i += 2u * h)
                for (uint64_t j = i; j < i + h; ++j) { const float x = v[j], y = v[j + h]; v[j] = x + y; v[j + h] = x - y; }
        for (uint64_t e = 0u; e < B; ++e)
            c->out[at + e] = nn_base__half__from_float(v[e] * norm * (c->inverse ? _cvtsh_ss(c->sign[e]) : 1.0f), c->over);
    }
}
/* ⭐ Blocks of a power of two up to 512, `out` apart from `in` or exactly `in` — a pool block reads each Hadamard block
 *   whole before it writes it, so a rotation in place is the same arithmetic; anything else is the generic door. */
static void nn_x86_avx2__vector__hadamard_blocks(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t length, uint64_t block,
                                               uint64_t inverse, unsigned int* overflowed) {
    const bool apart = out + length <= in || in + length <= out || out == in;
    if (block == 0u || block > 512u || (block & (block - 1u)) != 0u || length == 0u || length % block != 0u || !apart) {
        nn_base__vector__hadamard_blocks(out, in, sign, length, block, inverse, overflowed);
        return;
    }
    x86_avx2__hblocks_call c = { out, in, sign, length, block, inverse, overflowed };
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(length / block), x86_avx2__zzprivate_hblocks, &c);
}

/* ══ ⭐⭐ THE SAME DOORS ON AVX-512 — installed over the AVX2 bodies when the processor has AVX-512 F, BW, VL and DQ ═════════
 * ⚖ *"go on with the cuda work first, then commit, then avx512"*. Each body is compiled for AVX-512 on its own
 * (`X86_AVX2__ZZPRIVATE_AVX512`), so the library still loads, and runs its AVX2 bodies, on a processor without it;
 * `SILVANN_CPU_AVX512=0` keeps the AVX2 ones on one that has it. The same fit tests, the same fallbacks, the same pool.
 *   4 bits   a run of 32 codes is 16 bytes widened to 16 dwords. `vpermps` reads the low 4 bits of an index, so the low
 *            nibbles index the 16 levels as they lie and the high ones after a shift: 16 levels an instruction, in floats,
 *            no half to widen and no byte to interleave. The run's even columns come out first and its odd ones second,
 *            so `x` is split the same way once a call (`xd`), and a row the GEMM decodes is laid out so too.
 *   8 bits   the levels are symmetric, `level[255 − c] = −level[c]` as halves (checked when the doors are installed; they are
 *            gathered otherwise): the first 128 levels are four registers of halves, a code past 127 is inverted onto
 *            255 − c, two `vpermt2w` and a blend on bit 6 give 32 halves, the code's bit 7 goes onto their sign, and two
 *            `vcvtph2ps` widen them. No gather: on Skylake under the microcode's `gather_data_sampling` mitigation the AVX2
 *            gathers read 2.9-4.1 GB/s.
 *   int8     64 codes a step: the codes widened to 16 bits put each nibble in a byte of its own with one shift and one
 *            `vpternlog`, in the columns' order, and one `vpshufb` gives their levels. There is no `vpsignb` at 512 bits,
 *            so `x` is negated under the levels' sign mask; the integer sums are the AVX2 bodies'.
 * ⛳ EVERY 4- AND 8-BIT DOT SUMS ITS ROW IN CHUNKS OF 16 COLUMNS, CHUNK `c` INTO SUM `c % 4`, the four added `(0 + 1) +
 *   (2 + 3)` and then across their lanes — in the gemv and in the GEMM alike, so a row the GEMM decoded once and the same
 *   row through the gemv give the same bits.
 * `MEASURED` (precision, Xeon W-2123, 4 cores, two DDR4-2400 sticks; `scripts/tq_cpu_avx512_probe.c`, 512 MiB of codes,
 *   4 threads, an idle machine): memory reads 31.6-36.1 GB/s; 4-bit rows 14.7 GB/s on AVX2, 33.2 on AVX-512; 8-bit rows 4.1
 *   (gathers), 23.6 (the levels as floats, eight registers), 29.0 (as halves). */
static float x86_avx2__zzprivate_levels4[16];

/* The 4-bit levels as floats, and the first 128 8-bit levels as halves, 32 a register. */
static X86_AVX2__ZZPRIVATE_AVX512 inline void x86_avx2__zzprivate_tables_512(__m512* t4, __m512i* t8) {
    *t4 = _mm512_loadu_ps(x86_avx2__zzprivate_levels4);
    const uint16_t* lev = nn_base__turboquant__levels(8u);
    for (int i = 0; i < 4; ++i) t8[i] = _mm512_loadu_si512((const void*)(lev + 32 * i));
}
/* `n` halves (whole runs of 32) widened and split: each run's 16 even columns, then its 16 odd ones. */
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_split_512(float* to, const uint16_t* values, uint64_t length) {
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    for (uint64_t k = 0; k < length; k += 32u) {
        const __m512 a = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(values + k)));
        const __m512 b = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(values + k + 16u)));
        _mm512_storeu_ps(to + k, _mm512_permutex2var_ps(a, even, b));
        _mm512_storeu_ps(to + k + 16u, _mm512_permutex2var_ps(a, odd, b));
    }
}
/* 32 codes' 8-bit levels, the codes one a 16-bit word, as two runs of 16 floats. A code past 127 is inverted — its low
 * 7 bits are then 255 − c's — `vpermt2w` reads the low 6 bits and bit 6 picks the pair of registers, and the code's bit 7
 * goes onto the half's sign. */
static X86_AVX2__ZZPRIVATE_AVX512 inline void x86_avx2__zzprivate_lev8_512(__m512i c, const __m512i* t8, __m512* lo, __m512* hi) {
    const __m512i up = _mm512_slli_epi16(c, 8);
    const __m512i f = _mm512_xor_si512(c, _mm512_srai_epi16(up, 15));
    const __mmask32 b6 = _mm512_test_epi16_mask(f, _mm512_set1_epi16(64));
    __m512i h = _mm512_mask_blend_epi16(b6, _mm512_permutex2var_epi16(t8[0], f, t8[1]), _mm512_permutex2var_epi16(t8[2], f, t8[3]));
    h = _mm512_ternarylogic_epi32(h, up, _mm512_set1_epi16((short)0x8000), 0x78);          /* h ^ (up & 0x8000) */
    *lo = _mm512_cvtph_ps(_mm512_castsi512_si256(h));
    *hi = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(h, 1));
}
static X86_AVX2__ZZPRIVATE_AVX512 inline float x86_avx2__zzprivate_sum4_512(__m512 a0, __m512 a1, __m512 a2, __m512 a3) {
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
}
/* One 4-bit row's product with `xd`, `x` split. */
static X86_AVX2__ZZPRIVATE_AVX512 inline float x86_avx2__zzprivate_dot4_512(const uint8_t* row, const float* xd, uint64_t columns, __m512 t4) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    uint64_t k = 0;
    for (; k + 64u <= columns; k += 64u) {
        const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(row + k / 2u)));
        const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(row + k / 2u + 16u)));
        a0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(b0, t4), _mm512_loadu_ps(xd + k), a0);
        a1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b0, 4), t4), _mm512_loadu_ps(xd + k + 16u), a1);
        a2 = _mm512_fmadd_ps(_mm512_permutexvar_ps(b1, t4), _mm512_loadu_ps(xd + k + 32u), a2);
        a3 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b1, 4), t4), _mm512_loadu_ps(xd + k + 48u), a3);
    }
    if (k < columns) {                                     /* a last run of 32: chunks 4m and 4m + 1 */
        const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(row + k / 2u)));
        a0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(b0, t4), _mm512_loadu_ps(xd + k), a0);
        a1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b0, 4), t4), _mm512_loadu_ps(xd + k + 16u), a1);
    }
    return x86_avx2__zzprivate_sum4_512(a0, a1, a2, a3);
}
/* 32 codes' 8-bit levels as two runs of 16 floats: through the halves' registers, or gathered from the floats where the
 * levels are not symmetric — the same values either way, so a dot's sums do not depend on which. */
static X86_AVX2__ZZPRIVATE_AVX512 inline void x86_avx2__zzprivate_codes8_512(const uint8_t* codes, const __m512i* t8, __m512* lo, __m512* hi) {
    if (x86_avx2__zzprivate_wide8) {
        x86_avx2__zzprivate_lev8_512(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)codes)), t8, lo, hi);
        return;
    }
    *lo = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)codes)), x86_avx2__zzprivate_levels8, 4);
    *hi = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(codes + 16u))), x86_avx2__zzprivate_levels8, 4);
}
/* One 8-bit row's product with `xf`. */
static X86_AVX2__ZZPRIVATE_AVX512 inline float x86_avx2__zzprivate_dot8_512(const uint8_t* row, const float* xf, uint64_t columns, const __m512i* t8) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(), l, h;
    uint64_t k = 0;
    for (; k + 64u <= columns; k += 64u) {
        x86_avx2__zzprivate_codes8_512(row + k, t8, &l, &h);
        a0 = _mm512_fmadd_ps(l, _mm512_loadu_ps(xf + k), a0);
        a1 = _mm512_fmadd_ps(h, _mm512_loadu_ps(xf + k + 16u), a1);
        x86_avx2__zzprivate_codes8_512(row + k + 32u, t8, &l, &h);
        a2 = _mm512_fmadd_ps(l, _mm512_loadu_ps(xf + k + 32u), a2);
        a3 = _mm512_fmadd_ps(h, _mm512_loadu_ps(xf + k + 48u), a3);
    }
    if (k < columns) {
        x86_avx2__zzprivate_codes8_512(row + k, t8, &l, &h);
        a0 = _mm512_fmadd_ps(l, _mm512_loadu_ps(xf + k), a0);
        a1 = _mm512_fmadd_ps(h, _mm512_loadu_ps(xf + k + 16u), a1);
    }
    return x86_avx2__zzprivate_sum4_512(a0, a1, a2, a3);
}

/* One 16-bit row's product with `xf`: the GEMM's (▶ its pairs). */
static X86_AVX2__ZZPRIVATE_AVX512 inline float x86_avx2__zzprivate_dot16_512(const uint16_t* row, const float* xf, uint64_t columns) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    uint64_t k = 0;
    for (; k + 64u <= columns; k += 64u) {
        a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row + k))),       _mm512_loadu_ps(xf + k),       a0);
        a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row + k + 16u))), _mm512_loadu_ps(xf + k + 16u), a1);
        a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row + k + 32u))), _mm512_loadu_ps(xf + k + 32u), a2);
        a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row + k + 48u))), _mm512_loadu_ps(xf + k + 48u), a3);
    }
    if (k < columns) {
        a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row + k))),       _mm512_loadu_ps(xf + k),       a0);
        a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row + k + 16u))), _mm512_loadu_ps(xf + k + 16u), a1);
    }
    return x86_avx2__zzprivate_sum4_512(a0, a1, a2, a3);
}
/* ── NN-290's order on AVX-512 (▶ `NN-290's ORDER` above): a row at a time, its four partial vectors' loads in flight ── */


/* AVX-512: a row its consecutive 64-byte loads four at a time (load m feeds partial vector m mod 4), decoded together and
 * their fmas interleaved column by column. */
static X86_AVX2__ZZPRIVATE_AVX512 inline __m512i x86_avx2__zzprivate_il_group_512(__m512i v) {
    const __m512i grp = _mm512_set4_epi32(0x0f0b0703, 0x0e0a0602, 0x0d090501, 0x0c080400);
    return _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), _mm512_shuffle_epi8(v, grp));
}
static X86_AVX2__ZZPRIVATE_AVX512 inline __m512i x86_avx2__zzprivate_il_group16_512(__m512i v) {
    static const uint16_t pick[32] = { 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
                                       1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31 };
    return _mm512_permutexvar_epi16(_mm512_loadu_si512((const void*)pick), v);
}
/* one load's fmas into `acc` (its x at `x`): 8 bits with symmetric levels a load's bytes grouped by their place in a unit and
 * widened 32 at a time, else gathered; 16 bits a load's even halves then its odd */
static X86_AVX2__ZZPRIVATE_AVX512 inline void x86_avx2__zzprivate_il_one_512(__m512* acc, __m512i v, const float* x, uint64_t d,
                                                                             __m512 t4, const __m512i* t8, bool sym) {
    if (d == 4u) {
        for (uint32_t i = 0; i < 8u; ++i) *acc = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 4 * i), t4), _mm512_loadu_ps(x + 16u * i), *acc);
    } else if (d == 8u && sym) {
        const __m512i y = x86_avx2__zzprivate_il_group_512(v);
        __m512 b0, b1, b2, b3;
        x86_avx2__zzprivate_lev8_512(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(y)), t8, &b0, &b1);
        x86_avx2__zzprivate_lev8_512(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(y, 1)), t8, &b2, &b3);
        *acc = _mm512_fmadd_ps(b0, _mm512_loadu_ps(x), *acc); *acc = _mm512_fmadd_ps(b1, _mm512_loadu_ps(x + 16u), *acc);
        *acc = _mm512_fmadd_ps(b2, _mm512_loadu_ps(x + 32u), *acc); *acc = _mm512_fmadd_ps(b3, _mm512_loadu_ps(x + 48u), *acc);
    } else if (d == 8u) {
        const __m512i ff = _mm512_set1_epi32(255);
        for (uint32_t i = 0; i < 4u; ++i)
            *acc = _mm512_fmadd_ps(_mm512_i32gather_ps(_mm512_and_si512(_mm512_srli_epi32(v, 8 * i), ff), x86_avx2__zzprivate_levels8, 4),
                                   _mm512_loadu_ps(x + 16u * i), *acc);
    } else {
        const __m512i y = x86_avx2__zzprivate_il_group16_512(v);
        *acc = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm512_castsi512_si256(y)), _mm512_loadu_ps(x), *acc);
        *acc = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm512_extracti64x4_epi64(y, 1)), _mm512_loadu_ps(x + 16u), *acc);
    }
}
static X86_AVX2__ZZPRIVATE_AVX512 inline X86_AVX2__ZZPRIVATE_INLINED float x86_avx2__zzprivate_up_row_il_512(uint64_t d, const uint8_t* row,
        const float* xp, uint64_t units, __m512 t4, const __m512i* t8) {
    const uint32_t NV = X86_AVX2__ZZPRIVATE_P / 16;
    const uint64_t k = 32u / d, loads = (units + 15u) / 16u, full = units / 16u;
    const bool sym = x86_avx2__zzprivate_wide8;
    __m512 acc[4];
    for (uint32_t a = 0; a < NV; ++a) acc[a] = _mm512_setzero_ps();
    uint64_t m = 0;
    for (; m + NV <= full; m += NV) {
        __m512i v[4];
        for (uint32_t a = 0; a < NV; ++a) {
            v[a] = _mm512_loadu_si512((const void*)(row + 64u * (m + a)));
            _mm_prefetch((const char*)(row + 64u * (m + a) + 1024u), _MM_HINT_T0);
        }
        const float* xm = xp + m * k * 16u;   /* load m + a's x at xm + a·16k */
        if (d == 4u) {
            for (uint32_t i = 0; i < 8u; ++i)
                for (uint32_t a = 0; a < NV; ++a)
                    acc[a] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v[a], 4 * i), t4), _mm512_loadu_ps(xm + a * k * 16u + 16u * i), acc[a]);
        } else if (d == 8u && sym) {
            __m512i y[4];
            for (uint32_t a = 0; a < NV; ++a) y[a] = x86_avx2__zzprivate_il_group_512(v[a]);
            for (uint32_t hh = 0; hh < 2u; ++hh) {
                __m512 lo[4], hi[4];
                for (uint32_t a = 0; a < NV; ++a)
                    x86_avx2__zzprivate_lev8_512(_mm512_cvtepu8_epi16(hh ? _mm512_extracti64x4_epi64(y[a], 1) : _mm512_castsi512_si256(y[a])), t8, &lo[a], &hi[a]);
                for (uint32_t a = 0; a < NV; ++a) acc[a] = _mm512_fmadd_ps(lo[a], _mm512_loadu_ps(xm + a * k * 16u + 32u * hh), acc[a]);
                for (uint32_t a = 0; a < NV; ++a) acc[a] = _mm512_fmadd_ps(hi[a], _mm512_loadu_ps(xm + a * k * 16u + 32u * hh + 16u), acc[a]);
            }
        } else if (d == 16u) {
            __m512i y[4];
            for (uint32_t a = 0; a < NV; ++a) y[a] = x86_avx2__zzprivate_il_group16_512(v[a]);
            for (uint32_t a = 0; a < NV; ++a) acc[a] = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm512_castsi512_si256(y[a])), _mm512_loadu_ps(xm + a * k * 16u), acc[a]);
            for (uint32_t a = 0; a < NV; ++a) acc[a] = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm512_extracti64x4_epi64(y[a], 1)), _mm512_loadu_ps(xm + a * k * 16u + 16u), acc[a]);
        } else {
            for (uint32_t a = 0; a < NV; ++a) x86_avx2__zzprivate_il_one_512(&acc[a], v[a], xm + a * k * 16u, d, t4, t8, sym);
        }
    }
    for (; m < loads; ++m) {   /* the rest a load at a time, a partial last one masked (its x past the units 0) */
        const uint64_t left = units - 16u * m;
        const __mmask16 mask = (__mmask16)(left >= 16u ? 0xffffu : (1u << left) - 1u);
        x86_avx2__zzprivate_il_one_512(&acc[m % NV], _mm512_maskz_loadu_epi32(mask, row + 64u * m), xp + m * k * 16u, d, t4, t8, sym);
    }
    for (uint32_t h = NV / 2u; h >= 1u; h /= 2u) for (uint32_t i = 0; i < h; ++i) acc[i] = _mm512_add_ps(acc[i], acc[i + h]);
    const __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(acc[0]), _mm512_extractf32x8_ps(acc[0], 1));
    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
}
/* ⭐ A UNIT'S DOTS on AVX-512: rows `r0 … r0 + unit` against the laid `xp`, each in NN-290's order, before the scale. */
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_lanes_512(float* dots, uint64_t d, const uint8_t* codes, uint64_t row_bytes,
                                                                     uint64_t rows, uint64_t r0, const float* xp, __m512 t4,
                                                                     const __m512i* t8, uint64_t unit) {
    const uint8_t* at[X86_AVX2__ZZPRIVATE_UNIT_512];
    x86_avx2__zzprivate_unit_rows(at, codes, row_bytes, rows, r0, (uint32_t)unit);
    for (uint32_t l = 0; l < unit && r0 + l < rows; ++l)
        dots[l] = x86_avx2__zzprivate_up_row_il_512(d, at[l], xp, row_bytes / 4u, t4, t8);
}

/* ── the exact GEMV and the grouped ones, as the AVX2 bodies with 64 rows a unit ── */
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_exact_512(void* a) {
    const x86_avx2__gemv_call* c = (const x86_avx2__gemv_call*)a;
    __m512 t4; __m512i t8[4]; x86_avx2__zzprivate_tables_512(&t4, t8);
    const uint64_t unit = x86_avx2__zzprivate_exact_unit_512();
    uint64_t u0, u1; x86_avx2__zzprivate_block_units(x86_avx2__zzprivate_units(c->rows, unit), &u0, &u1);
    float dots[X86_AVX2__ZZPRIVATE_UNIT_512];
    for (uint64_t u = u0; u < u1; ++u) {
        const uint64_t r0 = u * unit;
        x86_avx2__zzprivate_lanes_512(dots, c->d, c->weights, c->row_bytes, c->rows, r0, X86_AVX2__ZZPRIVATE_XARG(c, c->d, 0u), t4, t8, unit);
        for (uint64_t l = 0; l < unit && r0 + l < c->rows; ++l)
            x86_avx2__zzpackage_write(c, r0 + l, c->d == 16u ? dots[l] : dots[l] * x86_avx2__zzpackage_row_scale(c->luts, r0 + l));
    }
}
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_groups_512(void* a) {
    const x86_avx2__groups_call* c = (const x86_avx2__groups_call*)a;
    __m512 t4; __m512i t8[4]; x86_avx2__zzprivate_tables_512(&t4, t8);
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < c->g.count; ++i) units += x86_avx2__zzprivate_units(c->g.rows[i], X86_AVX2__ZZPRIVATE_UNIT_512);
    uint64_t t0, t1; x86_avx2__zzprivate_block_units(units, &t0, &t1);
    float dots[X86_AVX2__ZZPRIVATE_UNIT_512];
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ++t) {
        while (t >= base + x86_avx2__zzprivate_units(c->g.rows[i], X86_AVX2__ZZPRIVATE_UNIT_512)) {
            base += x86_avx2__zzprivate_units(c->g.rows[i], X86_AVX2__ZZPRIVATE_UNIT_512); ++i;
        }
        const uint64_t r0 = (t - base) * X86_AVX2__ZZPRIVATE_UNIT_512, rows = c->g.rows[i];
        const uint8_t* lut = (const uint8_t*)(uintptr_t)c->g.luts[i];
        x86_avx2__zzprivate_lanes_512(dots, c->g.d[i], (const uint8_t*)(uintptr_t)c->g.codes[i], nn__turboquant__row_bytes(c->g.d[i], c->cols),
                                      rows, r0, X86_AVX2__ZZPRIVATE_XARG(c, c->g.d[i], 0u), t4, t8, X86_AVX2__ZZPRIVATE_UNIT_512);
        for (uint64_t l = 0; l < X86_AVX2__ZZPRIVATE_UNIT_512 && r0 + l < rows; ++l)
            c->out[c->g.out_at[i] + r0 + l] = nn_base__half__from_float(dots[l] * x86_avx2__zzpackage_row_scale(lut, r0 + l), c->over);
    }
}
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_groups_sum_512(void* a) {
    const x86_avx2__groups_call* c = (const x86_avx2__groups_call*)a;
    __m512 t4; __m512i t8[4]; x86_avx2__zzprivate_tables_512(&t4, t8);
    uint64_t u0, u1; x86_avx2__zzprivate_block_units(x86_avx2__zzprivate_units(c->rows, X86_AVX2__ZZPRIVATE_UNIT_512), &u0, &u1);
    float dots[X86_AVX2__ZZPRIVATE_UNIT_512], acc[X86_AVX2__ZZPRIVATE_UNIT_512];
    for (uint64_t u = u0; u < u1; ++u) {
        const uint64_t r0 = u * X86_AVX2__ZZPRIVATE_UNIT_512;
        const uint64_t n = c->rows - r0 < X86_AVX2__ZZPRIVATE_UNIT_512 ? c->rows - r0 : X86_AVX2__ZZPRIVATE_UNIT_512;
        for (uint64_t l = 0; l < n; ++l) acc[l] = 0.0f;
        for (uint64_t i = 0u; i < c->g.count; ++i) {
            const uint8_t* lut = (const uint8_t*)(uintptr_t)c->g.luts[i];
            const float w = _cvtsh_ss(c->w[c->g.out_at[i]]);
            x86_avx2__zzprivate_lanes_512(dots, c->g.d[i], (const uint8_t*)(uintptr_t)c->g.codes[i], nn__turboquant__row_bytes(c->g.d[i], c->cols),
                                          c->rows, r0, X86_AVX2__ZZPRIVATE_XARG(c, c->g.d[i], i), t4, t8, X86_AVX2__ZZPRIVATE_UNIT_512);
            for (uint64_t l = 0; l < n; ++l) acc[l] = x86_avx2__zzprivate_fma(dots[l] * x86_avx2__zzpackage_row_scale(lut, r0 + l), w, acc[l]);
        }
        for (uint64_t l = 0; l < n; ++l) c->out[r0 + l] = nn_base__half__from_float(_cvtsh_ss(c->residual[r0 + l]) + acc[l], c->over);
    }
}

/* ── the expert-major GEMM: a row decoded once — at 4 bits split as `xd` is — then its pairs four at a time ── */
static X86_AVX2__ZZPRIVATE_AVX512 inline void x86_avx2__zzprivate_decode_row_512(uint64_t d, const uint8_t* row, uint64_t columns, float* wf,
                                                                                 __m512 t4, const __m512i* t8) {
    if (d == 4u) {
        for (uint64_t k = 0; k < columns; k += 32u) {
            const __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(row + k / 2u)));
            _mm512_store_ps(wf + k, _mm512_permutexvar_ps(b, t4));
            _mm512_store_ps(wf + k + 16u, _mm512_permutexvar_ps(_mm512_srli_epi32(b, 4), t4));
        }
    } else if (d == 16u) {
        for (uint64_t k = 0; k < columns; k += 16u)
            _mm512_store_ps(wf + k, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row + 2u * k))));
    } else {
        for (uint64_t k = 0; k < columns; k += 32u) {
            __m512 l, h;
            x86_avx2__zzprivate_codes8_512(row + k, t8, &l, &h);
            _mm512_store_ps(wf + k, l); _mm512_store_ps(wf + k + 16u, h);
        }
    }
}
/* A decoded row's product with one pair's `x`: the dots' four sums. */
static X86_AVX2__ZZPRIVATE_AVX512 inline float x86_avx2__zzprivate_dotf_512(const float* wf, const float* values, uint64_t columns) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    uint64_t k = 0;
    for (; k + 64u <= columns; k += 64u) {
        a0 = _mm512_fmadd_ps(_mm512_load_ps(wf + k),       _mm512_loadu_ps(values + k),       a0);
        a1 = _mm512_fmadd_ps(_mm512_load_ps(wf + k + 16u), _mm512_loadu_ps(values + k + 16u), a1);
        a2 = _mm512_fmadd_ps(_mm512_load_ps(wf + k + 32u), _mm512_loadu_ps(values + k + 32u), a2);
        a3 = _mm512_fmadd_ps(_mm512_load_ps(wf + k + 48u), _mm512_loadu_ps(values + k + 48u), a3);
    }
    if (k < columns) {
        a0 = _mm512_fmadd_ps(_mm512_load_ps(wf + k),       _mm512_loadu_ps(values + k),       a0);
        a1 = _mm512_fmadd_ps(_mm512_load_ps(wf + k + 16u), _mm512_loadu_ps(values + k + 16u), a1);
    }
    return x86_avx2__zzprivate_sum4_512(a0, a1, a2, a3);
}
/* Four pairs against one chunk `c` of the decoded row: each pair's sum `c % 4`. */
#define X86_AVX2__ZZPRIVATE_FOUR(S, C, AT) do {                                                                   \
        const __m512 w_ = _mm512_load_ps(wf + (AT));                                                           \
        S[0][C] = _mm512_fmadd_ps(w_, _mm512_loadu_ps(x0 + (AT)), S[0][C]);                                    \
        S[1][C] = _mm512_fmadd_ps(w_, _mm512_loadu_ps(x1 + (AT)), S[1][C]);                                    \
        S[2][C] = _mm512_fmadd_ps(w_, _mm512_loadu_ps(x2 + (AT)), S[2][C]);                                    \
        S[3][C] = _mm512_fmadd_ps(w_, _mm512_loadu_ps(x3 + (AT)), S[3][C]);                                    \
    } while (0)
/* ⛳ A FEW PAIRS: STRAIGHT FROM THE CODES. Routing gives an expert a handful of a chunk's rows — the 35B's, 1 to 21 a call
 *   and most of them under five — and at so few a row's decode into floats and its reads back cost more than the products
 *   (`MEASURED`, the expert GEMM at 1 to 16 pairs, ▶ the record). So up to four pairs take a row from its codes: at 4 bits
 *   decoded into registers once and multiplied into each pair's four sums, at 8 and 16 the gemv's dot a pair. The sums are
 *   the tiles' — chunk `c` into sum `c % 4` — so the answer is the same bits whichever way a row goes. */
#define X86_AVX2__ZZPRIVATE_FUSED_PAIRS 4u
/* A 4-bit row against `n` pairs (1 to 4), their split `x` at `x[q]`: `v[q]`. ⛳ Called with a literal `n`, so the sums stay
 * in registers. */
static X86_AVX2__ZZPRIVATE_AVX512 inline void x86_avx2__zzprivate_dot4_pairs_512(const uint8_t* row, const float* const* values, uint64_t length,
                                                                                 uint64_t columns, __m512 t4, float* vector) {
    __m512 s[4][4];
    for (int q = 0; q < 4; ++q) for (int e = 0; e < 4; ++e) s[q][e] = _mm512_setzero_ps();
    uint64_t k = 0;
    for (; k + 64u <= columns; k += 64u) {
        const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(row + k / 2u)));
        const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(row + k / 2u + 16u)));
        const __m512 l0 = _mm512_permutexvar_ps(b0, t4), h0 = _mm512_permutexvar_ps(_mm512_srli_epi32(b0, 4), t4);
        const __m512 l1 = _mm512_permutexvar_ps(b1, t4), h1 = _mm512_permutexvar_ps(_mm512_srli_epi32(b1, 4), t4);
        for (uint64_t q = 0; q < length; ++q) {
            s[q][0] = _mm512_fmadd_ps(l0, _mm512_loadu_ps(values[q] + k), s[q][0]);
            s[q][1] = _mm512_fmadd_ps(h0, _mm512_loadu_ps(values[q] + k + 16u), s[q][1]);
            s[q][2] = _mm512_fmadd_ps(l1, _mm512_loadu_ps(values[q] + k + 32u), s[q][2]);
            s[q][3] = _mm512_fmadd_ps(h1, _mm512_loadu_ps(values[q] + k + 48u), s[q][3]);
        }
    }
    if (k < columns) {
        const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(row + k / 2u)));
        const __m512 l0 = _mm512_permutexvar_ps(b0, t4), h0 = _mm512_permutexvar_ps(_mm512_srli_epi32(b0, 4), t4);
        for (uint64_t q = 0; q < length; ++q) {
            s[q][0] = _mm512_fmadd_ps(l0, _mm512_loadu_ps(values[q] + k), s[q][0]);
            s[q][1] = _mm512_fmadd_ps(h0, _mm512_loadu_ps(values[q] + k + 16u), s[q][1]);
        }
    }
    for (uint64_t q = 0; q < length; ++q) vector[q] = x86_avx2__zzprivate_sum4_512(s[q][0], s[q][1], s[q][2], s[q][3]);
}
static X86_AVX2__ZZPRIVATE_AVX512 inline float x86_avx2__zzprivate_pair_dot_512(uint64_t d, const uint8_t* row, const float* values, uint64_t columns,
                                                                                __m512 t4, const __m512i* t8) {
    if (d == 4u) return x86_avx2__zzprivate_dot4_512(row, values, columns, t4);
    if (d == 8u) return x86_avx2__zzprivate_dot8_512(row, values, columns, t8);
    return x86_avx2__zzprivate_dot16_512((const uint16_t*)(const void*)row, values, columns);
}
static X86_AVX2__ZZPRIVATE_AVX512 inline void x86_avx2__zzprivate_row_dots_512(uint64_t d, const uint8_t* row, float scale, const float* xf,
                                                                               const uint32_t* rows, const uint16_t* weight, uint64_t count,
                                                                               uint64_t columns, uint64_t out_rows, uint64_t r, uint16_t* out,
                                                                               float* acc, unsigned int* overflowed, __m512 t4, const __m512i* t8) {
    float v4[4];
    if (count == 0u) return;
    if (d == 4u) {
        const float* x[4] = { xf, xf + (count > 1u ? columns : 0u), xf + (count > 2u ? 2u * columns : 0u), xf + (count > 3u ? 3u * columns : 0u) };
        if (count == 1u) v4[0] = x86_avx2__zzprivate_dot4_512(row, xf, columns, t4);
        else if (count == 2u) x86_avx2__zzprivate_dot4_pairs_512(row, x, 2u, columns, t4, v4);
        else if (count == 3u) x86_avx2__zzprivate_dot4_pairs_512(row, x, 3u, columns, t4, v4);
        else x86_avx2__zzprivate_dot4_pairs_512(row, x, 4u, columns, t4, v4);
    } else {
        for (uint64_t j = 0; j < count; ++j) v4[j] = x86_avx2__zzprivate_pair_dot_512(d, row, xf + j * columns, columns, t4, t8);
    }
    for (uint64_t j = 0; j < count; ++j) {
        const float v = v4[j] * scale;
        const uint64_t at = (uint64_t)rows[2u * j + 1u] * out_rows + r;
        if (out) out[at] = nn_base__half__from_float(v, overflowed);
        else acc[at] += v * _cvtsh_ss(weight[rows[2u * j]]);
    }
}
static X86_AVX2__ZZPRIVATE_AVX512 inline void x86_avx2__zzprivate_row_pairs_512(uint64_t d, const uint8_t* row, float scale, const float* xf,
                                                                                const uint32_t* rows, const uint16_t* weight, uint64_t count,
                                                                                uint64_t columns, uint64_t out_rows, uint64_t r, uint16_t* out,
                                                                                float* acc, unsigned int* overflowed, __m512 t4, const __m512i* t8) {
    float* wf = count > X86_AVX2__ZZPRIVATE_FUSED_PAIRS ? x86_avx2__zzprivate_rows_scratch(columns) : 0;
    if (!wf) {
        for (uint64_t j = 0; j < count; j += X86_AVX2__ZZPRIVATE_FUSED_PAIRS) {
            const uint64_t n = count - j < X86_AVX2__ZZPRIVATE_FUSED_PAIRS ? count - j : X86_AVX2__ZZPRIVATE_FUSED_PAIRS;
            x86_avx2__zzprivate_row_dots_512(d, row, scale, xf + j * columns, rows + 2u * j, weight, n, columns, out_rows, r, out, acc, overflowed, t4, t8);
        }
        return;
    }
    x86_avx2__zzprivate_decode_row_512(d, row, columns, wf, t4, t8);
    float v4[4];
    uint64_t j = 0;
    for (; j + 4u <= count; j += 4u) {
        const float* x0 = xf + j * columns;
        const float* x1 = x0 + columns;
        const float* x2 = x1 + columns;
        const float* x3 = x2 + columns;
        __m512 s[4][4];
        for (int q = 0; q < 4; ++q) for (int e = 0; e < 4; ++e) s[q][e] = _mm512_setzero_ps();
        uint64_t k = 0;
        for (; k + 64u <= columns; k += 64u) {
            X86_AVX2__ZZPRIVATE_FOUR(s, 0, k);
            X86_AVX2__ZZPRIVATE_FOUR(s, 1, k + 16u);
            X86_AVX2__ZZPRIVATE_FOUR(s, 2, k + 32u);
            X86_AVX2__ZZPRIVATE_FOUR(s, 3, k + 48u);
        }
        if (k < columns) {
            X86_AVX2__ZZPRIVATE_FOUR(s, 0, k);
            X86_AVX2__ZZPRIVATE_FOUR(s, 1, k + 16u);
        }
        for (int q = 0; q < 4; ++q) v4[q] = x86_avx2__zzprivate_sum4_512(s[q][0], s[q][1], s[q][2], s[q][3]);
        for (uint64_t q = 0; q < 4u; ++q) {
            const float v = v4[q] * scale;
            const uint64_t at = (uint64_t)rows[2u * (j + q) + 1u] * out_rows + r;
            if (out) out[at] = nn_base__half__from_float(v, overflowed);
            else acc[at] += v * _cvtsh_ss(weight[rows[2u * (j + q)]]);
        }
    }
    for (; j < count; ++j) {
        const float v = x86_avx2__zzprivate_dotf_512(wf, xf + j * columns, columns) * scale;
        const uint64_t at = (uint64_t)rows[2u * j + 1u] * out_rows + r;
        if (out) out[at] = nn_base__half__from_float(v, overflowed);
        else acc[at] += v * _cvtsh_ss(weight[rows[2u * j]]);
    }
}
#undef X86_AVX2__ZZPRIVATE_FOUR
/* ⭐ SIX ROWS BY FOUR PAIRS, A SUM A PASS. A dot sums chunk `c` of 16 columns into sum `c % 4`, and sum `e` sees only the
 *   chunks e, e + 4, e + 8, … — so one pass over those gives every (row, pair) of the tile its sum `e` in one register: 24
 *   sums in flight, each load of a decoded row serving four products and each load of a pair's `x` six. The four passes'
 *   sums are kept and added as the dots above add theirs, `(0 + 1) + (2 + 3)` and across the lanes: the gemv's bits.
 *   `MEASURED` (`scripts/tq_cpu_gemm_tiles_probe.c`, 4 threads, every answer the four-sum gemv's to the bit): the 35B's dense
 *   12,352 × 2,048 over 256 pairs 324 -> 430 GFLOP/s and the 27B's gate and up, 34,816 × 5,120, 286 -> 421, against two
 *   rows by three pairs with all four sums in registers. ⛳ Called with a literal `n`, so the sums stay in registers. */
#define X86_AVX2__ZZPRIVATE_TILE_ROWS 6u
static X86_AVX2__ZZPRIVATE_AVX512 inline void x86_avx2__zzprivate_six_rows_512(const float* const* weight, const float* const* xq, uint64_t length,
                                                                               uint64_t columns, float v[6][4]) {
    __m512 keep[4][6][4];
    for (uint64_t e = 0; e < 4u; ++e) {
        __m512 s[6][4];
        for (int a = 0; a < 6; ++a) for (uint64_t q = 0; q < length; ++q) s[a][q] = _mm512_setzero_ps();
        for (uint64_t k = 16u * e; k < columns; k += 64u) {
            __m512 x[4];
            for (uint64_t q = 0; q < length; ++q) x[q] = _mm512_loadu_ps(xq[q] + k);
            for (int a = 0; a < 6; ++a) {
                const __m512 w_ = _mm512_load_ps(weight[a] + k);
                for (uint64_t q = 0; q < length; ++q) s[a][q] = _mm512_fmadd_ps(w_, x[q], s[a][q]);
            }
        }
        for (int a = 0; a < 6; ++a) for (uint64_t q = 0; q < length; ++q) keep[e][a][q] = s[a][q];
    }
    for (int a = 0; a < 6; ++a)
        for (uint64_t q = 0; q < length; ++q) v[a][q] = x86_avx2__zzprivate_sum4_512(keep[0][a][q], keep[1][a][q], keep[2][a][q], keep[3][a][q]);
}
/* Rows `r` to `r + 5` of a matrix against their pairs, as `x86_avx2__zzprivate_row_pairs_512` takes one: from the codes a row
 * at a time for a few pairs, else decoded into the thread's scratch and four pairs at a time. */
static X86_AVX2__ZZPRIVATE_AVX512 inline void x86_avx2__zzprivate_rows6_pairs_512(uint64_t d, const uint8_t* const* row, const float* scale,
                                                                                  const float* xf, const uint32_t* rows, const uint16_t* weight,
                                                                                  uint64_t count, uint64_t columns, uint64_t out_rows, uint64_t r,
                                                                                  uint16_t* out, float* acc, unsigned int* overflowed, __m512 t4,
                                                                                  const __m512i* t8) {
    float* room = count > X86_AVX2__ZZPRIVATE_FUSED_PAIRS ? x86_avx2__zzprivate_rows_scratch(X86_AVX2__ZZPRIVATE_TILE_ROWS * columns) : 0;
    if (!room) {
        for (uint64_t a = 0; a < X86_AVX2__ZZPRIVATE_TILE_ROWS; ++a)
            x86_avx2__zzprivate_row_pairs_512(d, row[a], scale[a], xf, rows, weight, count, columns, out_rows, r + a, out, acc, overflowed, t4, t8);
        return;
    }
    const float* wf[6];
    for (uint64_t a = 0; a < X86_AVX2__ZZPRIVATE_TILE_ROWS; ++a) {
        x86_avx2__zzprivate_decode_row_512(d, row[a], columns, room + a * columns, t4, t8);
        wf[a] = room + a * columns;
    }
    for (uint64_t j = 0; j < count; j += 4u) {
        const uint64_t n = count - j < 4u ? count - j : 4u;
        const float* xq[4] = { xf + j * columns, xf + (j + (n > 1u ? 1u : 0u)) * columns, xf + (j + (n > 2u ? 2u : 0u)) * columns,
                               xf + (j + (n > 3u ? 3u : 0u)) * columns };
        float v[6][4];
        if (n == 4u) x86_avx2__zzprivate_six_rows_512(wf, xq, 4u, columns, v);
        else if (n == 3u) x86_avx2__zzprivate_six_rows_512(wf, xq, 3u, columns, v);
        else if (n == 2u) x86_avx2__zzprivate_six_rows_512(wf, xq, 2u, columns, v);
        else x86_avx2__zzprivate_six_rows_512(wf, xq, 1u, columns, v);
        for (uint64_t a = 0; a < X86_AVX2__ZZPRIVATE_TILE_ROWS; ++a)
            for (uint64_t q = 0; q < n; ++q) {
                const float val = v[a][q] * scale[a];
                const uint64_t at = (uint64_t)rows[2u * (j + q) + 1u] * out_rows + r + a;
                if (out) out[at] = nn_base__half__from_float(val, overflowed);
                else acc[at] += val * _cvtsh_ss(weight[rows[2u * (j + q)]]);
            }
    }
}
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_expert_rows_512(void* a) {
    const x86_avx2__rows_call* c = (const x86_avx2__rows_call*)a;
    __m512 t4; __m512i t8[4]; x86_avx2__zzprivate_tables_512(&t4, t8);
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t r0 = c->out_rows * b / n, r1 = c->out_rows * (b + 1u) / n, row_bytes = c->cols * c->d / 8u;
    const uint64_t block = x86_avx2__zzprivate_pair_block(c->cols);
    for (uint64_t j0 = 0; j0 < c->count; j0 += block) {
        const uint64_t m = c->count - j0 < block ? c->count - j0 : block;
        const float* xf = c->xf + j0 * c->cols;
        const uint32_t* rows = c->rows + 2u * j0;
        uint64_t r = r0;
        for (; r + X86_AVX2__ZZPRIVATE_TILE_ROWS <= r1; r += X86_AVX2__ZZPRIVATE_TILE_ROWS) {
            const uint8_t* row[6]; float scale[6];
            for (uint64_t a = 0; a < X86_AVX2__ZZPRIVATE_TILE_ROWS; ++a) {
                row[a] = c->weights + (r + a) * row_bytes; scale[a] = x86_avx2__zzpackage_gemm_scale(c->luts, c->d, r + a);
            }
            x86_avx2__zzprivate_rows6_pairs_512(c->d, row, scale, xf, rows, c->w, m, c->cols, c->out_rows, r, c->out, c->acc, c->over, t4, t8);
        }
        for (; r < r1; ++r)
            x86_avx2__zzprivate_row_pairs_512(c->d, c->weights + r * row_bytes, x86_avx2__zzpackage_gemm_scale(c->luts, c->d, r), xf, rows, c->w,
                                              m, c->cols, c->out_rows, r, c->out, c->acc, c->over, t4, t8);
    }
}
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_expert_groups_512(void* a) {
    const x86_avx2__rows_call* c = (const x86_avx2__rows_call*)a;
    __m512 t4; __m512i t8[4]; x86_avx2__zzprivate_tables_512(&t4, t8);
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ) {
        while (t >= base + c->g.out_rows[i]) { base += c->g.out_rows[i]; ++i; }
        const uint64_t r = t - base, row_bytes = c->cols * c->g.d[i] / 8u;
        const uint8_t* codes = (const uint8_t*)(uintptr_t)c->g.codes[i];
        const uint8_t* luts = (const uint8_t*)(uintptr_t)c->g.luts[i];
        if (t + X86_AVX2__ZZPRIVATE_TILE_ROWS <= t1 && r + X86_AVX2__ZZPRIVATE_TILE_ROWS <= c->g.out_rows[i]) {   /* six rows of one matrix */
            const uint8_t* row[6]; float scale[6];
            for (uint64_t a = 0; a < X86_AVX2__ZZPRIVATE_TILE_ROWS; ++a) {
                row[a] = codes + (r + a) * row_bytes; scale[a] = x86_avx2__zzpackage_gemm_scale(luts, c->g.d[i], r + a);
            }
            x86_avx2__zzprivate_rows6_pairs_512(c->g.d[i], row, scale, c->xf + c->xf_at[i], c->rows + 2u * c->g.pairs_at[i], 0, c->g.pairs[i],
                                                c->cols, c->g.out_rows[i], r, c->out + c->g.out_at[i], 0, c->over, t4, t8);
            t += X86_AVX2__ZZPRIVATE_TILE_ROWS;
        } else {
            x86_avx2__zzprivate_row_pairs_512(c->g.d[i], codes + r * row_bytes, x86_avx2__zzpackage_gemm_scale(luts, c->g.d[i], r), c->xf + c->xf_at[i],
                                              c->rows + 2u * c->g.pairs_at[i], 0, c->g.pairs[i], c->cols, c->g.out_rows[i], r,
                                              c->out + c->g.out_at[i], 0, c->over, t4, t8);
            t += 1u;
        }
    }
}

/* ── THE INT8 BODIES ON AVX-512, AND ON VNNI (▶ int8_512.cuh): one text built twice — the multiply-add of bytes as
 *   AVX-512 has it, and as VNNI's `dpbusd` does it in one instruction; VNNI's where the processor has it. ── */
#define X86_AVX2__ZZPRIVATE_I8(name)          X86_AVX2__ZZPRIVATE_I8_512(name)
#define X86_AVX2__ZZPRIVATE_I8_TARGET         X86_AVX2__ZZPRIVATE_AVX512
#define X86_AVX2__ZZPRIVATE_I8_DOT(u, s)      _mm512_madd_epi16(_mm512_maddubs_epi16((u), (s)), _mm512_set1_epi16(1))
#define X86_AVX2__ZZPRIVATE_I8_SUM(a, u, s)   _mm512_add_epi32((a), X86_AVX2__ZZPRIVATE_I8_DOT(u, s))
#include "int8_512.cuh"
#undef X86_AVX2__ZZPRIVATE_I8
#undef X86_AVX2__ZZPRIVATE_I8_TARGET
#undef X86_AVX2__ZZPRIVATE_I8_DOT
#undef X86_AVX2__ZZPRIVATE_I8_SUM
#define X86_AVX2__ZZPRIVATE_I8(name)          X86_AVX2__ZZPRIVATE_I8_VNNI(name)
#define X86_AVX2__ZZPRIVATE_I8_TARGET         X86_AVX2__ZZPRIVATE_VNNI
#define X86_AVX2__ZZPRIVATE_I8_DOT(u, s)      _mm512_dpbusd_epi32(_mm512_setzero_si512(), (u), (s))
#define X86_AVX2__ZZPRIVATE_I8_SUM(a, u, s)   _mm512_dpbusd_epi32((a), (u), (s))
#include "int8_512.cuh"
#undef X86_AVX2__ZZPRIVATE_I8
#undef X86_AVX2__ZZPRIVATE_I8_TARGET
#undef X86_AVX2__ZZPRIVATE_I8_DOT
#undef X86_AVX2__ZZPRIVATE_I8_SUM

/* ══ ⭐⭐ ATTENTION OVER THE CACHE, ONE QUERY — the tiered decode's four doors ═══════════════════════════════════════
 * `nn__vector__attention_weights` and `nn__vector__attention_residual_mix` over the fp16 tier, `nn__vector__attention_weights_tq` and
 * `nn__vector__attention_residual_mix_tq` over the TurboQuant ones — nn's definitions (`kernels.cuh`), what a decoded position reads
 * its cache with. nn's bodies give a query head a block, and on one lane that block reads its kv head's rows for itself
 * and walks each value element down the whole cache: `MEASURED` (the doors bench, 24 heads over 4, 256 wide, 1,000
 * positions) 1.8 ms for the weights and 3.4 ms for the mix — the 35B on the CPU alone took 220 ms a token after 2,035
 * positions against 111 at the first. Here a pool block takes a kv head:
 *   the weights   a run of positions; each key row widened (or decoded) once and its dot taken with every query head of
 *                 the group, then a block a query head for the softmax's largest, its exponentials and their sum, in
 *                 nn's order (libm's `expf`, the sum over the positions in chunks, the chunks' sums in order, ▶
 *                 NN__ATTENTION__SUM_CHUNK);
 *   the mix       16 elements of the head, the group's query heads four at a time against each value row: each
 *                 element's sum adds the positions in chunks and the chunks' sums in order, as nn's does (▶
 *                 NN__ATTENTION__SUM_CHUNK, `x86_avx2__zzprivate_chunks_add`), so the mix is
 *                 nn's to the bit wherever a multiply-add is one rounding in both.
 * Heads whole runs of 32 up to 512 wide, 4- and 8-bit tiers; anything else is the generic door. */
#define X86_AVX2__ZZPRIVATE_ATTEND_SPAN 64u      /* positions a block of the weights takes */
#define X86_AVX2__ZZPRIVATE_ATTEND_WIDTH 512u    /* the widest head */

typedef struct x86_avx2__attend_call {
    float* p; float* res; const float* qf; const uint16_t* kv; const uint8_t* codes; const uint16_t* scales;
    uint64_t q_heads, kv_heads, head_dim, length, d;
} x86_avx2__attend_call;

/* `n` 8-bit codes' levels times `scale` into `out` (whole runs of 32), through the halves' registers (AVX-512, symmetric
 * levels): the same floats as the table's. */
static X86_AVX2__ZZPRIVATE_AVX512 void x86_avx2__zzprivate_attend_row8_512(float* out, const uint8_t* codes, float scale, uint64_t length) {
    __m512i t8[4];
    const uint16_t* lev = nn_base__turboquant__levels(8u);
    for (int i = 0; i < 4; ++i) t8[i] = _mm512_loadu_si512((const void*)(lev + 32 * i));
    const __m512 s = _mm512_set1_ps(scale);
    for (uint64_t k = 0; k < length; k += 32u) {
        __m512 lo, hi;
        x86_avx2__zzprivate_codes8_512(codes + k, t8, &lo, &hi);
        _mm512_storeu_ps(out + k, _mm512_mul_ps(s, lo));
        _mm512_storeu_ps(out + k + 16u, _mm512_mul_ps(s, hi));
    }
}
/* Elements `e0 .. e0 + n` of row `row` of a TurboQuant tier into `out`: each `scale · level`, as nn's element is (`e0` and
 * `n` multiples of 8). 8 bits: the halves' registers where they serve, else the table a code at a time — a gather of
 * eight is slower here (▶ the 8-bit rows' rates above); 4 bits: the 16 levels in two registers, eight codes a step. */
static inline void x86_avx2__zzprivate_attend_row_tq(float* out, const x86_avx2__attend_call* c, uint64_t row, uint64_t e0, uint64_t length) {
    const uint8_t* r = c->codes + row * nn__turboquant__row_bytes(c->d, c->head_dim);
    const float scale = _cvtsh_ss(c->scales[row]);
    if (c->d == 8u) {
        if (x86_avx2__zzprivate_wide8 && length % 32u == 0u) { x86_avx2__zzprivate_attend_row8_512(out, r + e0, scale, length); return; }
        for (uint64_t e = e0; e < e0 + length; ++e) out[e - e0] = scale * x86_avx2__zzprivate_levels8[r[e]];
        return;
    }
    const __m256 lo = _mm256_loadu_ps(x86_avx2__zzprivate_levels4), hi = _mm256_loadu_ps(x86_avx2__zzprivate_levels4 + 8);
    const __m256 sc = _mm256_set1_ps(scale);
    const __m256i shift = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4), low = _mm256_set1_epi32(15), seven = _mm256_set1_epi32(7);
    for (uint64_t e = e0; e < e0 + length; e += 8u) {
        const uint8_t* q = r + e / 2u;
        const __m128i pairs = _mm_cvtsi32_si128((int)((uint32_t)q[0] | (uint32_t)q[1] << 8 | (uint32_t)q[2] << 16 | (uint32_t)q[3] << 24));
        const __m256i at = _mm256_and_si256(_mm256_srlv_epi32(_mm256_cvtepu8_epi32(_mm_unpacklo_epi8(pairs, pairs)), shift), low);
        const __m256 level = _mm256_blendv_ps(_mm256_permutevar8x32_ps(lo, at), _mm256_permutevar8x32_ps(hi, at),
                                              _mm256_castsi256_ps(_mm256_cmpgt_epi32(at, seven)));
        _mm256_storeu_ps(out + (e - e0), _mm256_mul_ps(sc, level));
    }
}
/* Row `row` of the fp16 tier into `out`. */
static inline void x86_avx2__zzprivate_attend_row(float* out, const x86_avx2__attend_call* c, uint64_t row) {
    const uint16_t* r = c->kv + row * c->head_dim;
    for (uint64_t e = 0; e < c->head_dim; e += 8u) _mm256_storeu_ps(out + e, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(r + e))));
}

/* The scores, a block a (kv head, run of positions): `p[h·length + t]`, scaled. */
static void x86_avx2__zzprivate_attend_scores(void* a) {
    const x86_avx2__attend_call* c = (const x86_avx2__attend_call*)a;
    const uint64_t runs = (c->length + X86_AVX2__ZZPRIVATE_ATTEND_SPAN - 1u) / X86_AVX2__ZZPRIVATE_ATTEND_SPAN;
    const uint64_t b = nn__silicon__block(), g = b / runs, t0 = (b % runs) * X86_AVX2__ZZPRIVATE_ATTEND_SPAN;
    const uint64_t t1 = t0 + X86_AVX2__ZZPRIVATE_ATTEND_SPAN < c->length ? t0 + X86_AVX2__ZZPRIVATE_ATTEND_SPAN : c->length;
    const uint64_t group = c->q_heads / c->kv_heads;
    const float scale = 1.0f / sqrtf((float)(uint32_t)c->head_dim);
    float kf[X86_AVX2__ZZPRIVATE_ATTEND_WIDTH] __attribute__((aligned(32)));
    for (uint64_t t = t0; t < t1; ++t) {
        if (c->codes) x86_avx2__zzprivate_attend_row_tq(kf, c, t * c->kv_heads + g, 0u, c->head_dim);
        else x86_avx2__zzprivate_attend_row(kf, c, t * c->kv_heads + g);
        for (uint64_t hg = 0; hg < group; ++hg) {
            const uint64_t h = g * group + hg;
            c->p[h * c->length + t] = x86_avx2__zzprivate_dotf(kf, c->qf + h * c->head_dim, c->head_dim) * scale;
        }
    }
}
/* Four heads' 16 elements, as the mixes hold them in eight registers (a head's two a pair), into `to` head by head. */
#define X86_AVX2__ZZPRIVATE_STORE_EIGHT(to, r0, r1, r2, r3, r4, r5, r6, r7) do { \
        _mm256_store_ps((to), (r0)); _mm256_store_ps((to) + 8u, (r1)); _mm256_store_ps((to) + 16u, (r2)); _mm256_store_ps((to) + 24u, (r3)); \
        _mm256_store_ps((to) + 32u, (r4)); _mm256_store_ps((to) + 40u, (r5)); _mm256_store_ps((to) + 48u, (r6)); _mm256_store_ps((to) + 56u, (r7)); \
    } while (0)
/* ⭐ nn'S CHUNKS' SUMS IN ORDER, `n` FLOATS A CHUNK (▶ nn's `nn_base__attention__sum_in_order`, NN-274): `total` the sums of
 *   the chunks before `chunk`, on 32 bytes; chunk 0's `part` is the total itself, each next chunk's added to it, `total + part`.
 *   `n` a multiple of 8. The same additions as nn's scalar one, an element at a time. */
static inline void x86_avx2__zzprivate_chunks_add(float* total, uint64_t chunk, const float* part, uint64_t n) {
    for (uint64_t i = 0; i < n; i += 8u)
        _mm256_store_ps(total + i, chunk == 0u ? _mm256_load_ps(part + i) : _mm256_add_ps(_mm256_load_ps(total + i), _mm256_load_ps(part + i)));
}
/* The softmax's first half, a block a query head: its largest, `e^(score − largest)` in place and their sum, as nn's. */
static void x86_avx2__zzprivate_attend_softmax(void* a) {
    const x86_avx2__attend_call* c = (const x86_avx2__attend_call*)a;
    const uint64_t h = nn__silicon__block();
    float* ph = c->p + h * c->length;
    float top = -NN__KERNELS__INFINITY;
    for (uint64_t t = 0; t < c->length; ++t) if (ph[t] > top) top = ph[t];
    float sum = 0.0f;
    for (uint64_t c0 = 0; c0 < c->length; c0 += NN__ATTENTION__SUM_CHUNK) {        /* in chunks, their sums in order (▶ NN__ATTENTION__SUM_CHUNK) */
        const uint64_t c1 = c->length - c0 < NN__ATTENTION__SUM_CHUNK ? c->length : c0 + NN__ATTENTION__SUM_CHUNK;
        float part = 0.0f;
        for (uint64_t t = c0; t < c1; ++t) { ph[t] = expf(ph[t] - top); part = part + ph[t]; }
        sum = nn_base__attention__sum_in_order(sum, c0 / NN__ATTENTION__SUM_CHUNK, part);
    }
    c->res[h * NN__ATTENTION__RESIDUAL_FLOATS(c->head_dim)] = top;
    c->res[h * NN__ATTENTION__RESIDUAL_FLOATS(c->head_dim) + 1u] = sum;
}
/* The mix, a block a (kv head, 16 elements): the group's heads four at a time, each value row read once a four. */
static void x86_avx2__zzprivate_attend_mix(void* a) {
    const x86_avx2__attend_call* c = (const x86_avx2__attend_call*)a;
    const uint64_t chunks = c->head_dim / 16u, b = nn__silicon__block(), g = b / chunks, e0 = (b % chunks) * 16u;
    const uint64_t group = c->q_heads / c->kv_heads, w = NN__ATTENTION__RESIDUAL_FLOATS(c->head_dim);
    float row[16] __attribute__((aligned(32)));
    float part[64] __attribute__((aligned(32)));                                  /* four heads' 16 elements, head by head */
    float ordered[64u] __attribute__((aligned(32)));        /* the chunks' sums in order */
    for (uint64_t h0 = 0; h0 < group; h0 += 4u) {
        /* four heads' weights; past the group's end a head repeats the last, and its sums are not stored */
        const float* ph[4];
        for (uint64_t j = 0; j < 4u; ++j) ph[j] = c->p + (g * group + (h0 + j < group ? h0 + j : group - 1u)) * c->length;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
        uint64_t chunk = 0u;                         /* the chunks' sums in order, the four heads' 16 elements */
        for (uint64_t t = 0; t < c->length; ++t) {
            if (t % NN__ATTENTION__SUM_CHUNK == 0u && t != 0u) {
                X86_AVX2__ZZPRIVATE_STORE_EIGHT(part, s0, s1, s2, s3, s4, s5, s6, s7);
                x86_avx2__zzprivate_chunks_add(ordered, chunk++, part, 64u);
                s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = _mm256_setzero_ps();
            }
            __m256 v0, v1;
            if (c->codes) {
                x86_avx2__zzprivate_attend_row_tq(row, c, t * c->kv_heads + g, e0, 16u);
                v0 = _mm256_load_ps(row); v1 = _mm256_load_ps(row + 8u);
            } else {
                const uint16_t* r = c->kv + (t * c->kv_heads + g) * c->head_dim + e0;
                v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)r));
                v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(r + 8u)));
            }
            const __m256 w0 = _mm256_set1_ps(ph[0][t]), w1 = _mm256_set1_ps(ph[1][t]);
            const __m256 w2 = _mm256_set1_ps(ph[2][t]), w3 = _mm256_set1_ps(ph[3][t]);
            s0 = _mm256_fmadd_ps(w0, v0, s0); s1 = _mm256_fmadd_ps(w0, v1, s1);
            s2 = _mm256_fmadd_ps(w1, v0, s2); s3 = _mm256_fmadd_ps(w1, v1, s3);
            s4 = _mm256_fmadd_ps(w2, v0, s4); s5 = _mm256_fmadd_ps(w2, v1, s5);
            s6 = _mm256_fmadd_ps(w3, v0, s6); s7 = _mm256_fmadd_ps(w3, v1, s7);
        }
        X86_AVX2__ZZPRIVATE_STORE_EIGHT(part, s0, s1, s2, s3, s4, s5, s6, s7);
        x86_avx2__zzprivate_chunks_add(ordered, chunk++, part, 64u);
        for (uint64_t i = 0; i < 64u; i += 8u) _mm256_store_ps(part + i, _mm256_load_ps(ordered + i));
        for (uint64_t j = 0; j < 4u && h0 + j < group; ++j) {
            float* acc = c->res + (g * group + h0 + j) * w + 2u + e0;
            _mm256_storeu_ps(acc, _mm256_load_ps(part + 16u * j)); _mm256_storeu_ps(acc + 8u, _mm256_load_ps(part + 16u * j + 8u));
        }
    }
}
/* ⭐ THE MIX OVER A LONG CACHE, a block a (kv head, `width` elements): a cache line of a row (64 elements at 8 bits) is
 *   read by one block, not four, and a tile of `X86_AVX2__ZZPRIVATE_MIX_TILE` rows is decoded once, then its 16-element
 *   slices summed over the tile in turn — each element's sum still nn's chunks and their sums in order (a chunk whole tiles), so
 *   the bytes are the 16-element mix's. `MEASURED` the motive: the 4B on the CPU alone 116 ms a token after 4,147
 *   positions, 529 after 32,807 (measurements/2026-10-29_x86_attend_long_precision.md). */
#define X86_AVX2__ZZPRIVATE_MIX_TILE 32u
static void x86_avx2__zzprivate_attend_mix_wide(void* a) {
    const x86_avx2__attend_call* c = (const x86_avx2__attend_call*)a;
    const uint64_t width = c->d >> 8u, chunks = c->head_dim / width, b = nn__silicon__block(), g = b / chunks, e0 = (b % chunks) * width;
    const uint64_t d = c->d & 255u, group = c->q_heads / c->kv_heads, w = NN__ATTENTION__RESIDUAL_FLOATS(c->head_dim);
    float tile[X86_AVX2__ZZPRIVATE_MIX_TILE * 64u] __attribute__((aligned(32)));
    float acc[4u * 64u] __attribute__((aligned(32)));
    float total[4u * 64u] __attribute__((aligned(32)));   /* the answer (▶ NN__ATTENTION__SUM_CHUNK, whole tiles) */
    float ordered[4u * 64u] __attribute__((aligned(32)));   /* the chunks' sums in order */
    for (uint64_t h0 = 0; h0 < group; h0 += 4u) {
        /* four heads' weights; past the group's end a head repeats the last, and its sums are not stored */
        const float* ph[4];
        for (uint64_t j = 0; j < 4u; ++j) ph[j] = c->p + (g * group + (h0 + j < group ? h0 + j : group - 1u)) * c->length;
        uint64_t chunk = 0u;
        for (uint64_t i = 0; i < 4u * 64u; i += 8u) _mm256_store_ps(acc + i, _mm256_setzero_ps());
        for (uint64_t t0 = 0; t0 < c->length; t0 += X86_AVX2__ZZPRIVATE_MIX_TILE) {
            if (t0 % NN__ATTENTION__SUM_CHUNK == 0u && t0 != 0u) {
                x86_avx2__zzprivate_chunks_add(ordered, chunk++, acc, 4u * 64u);
                for (uint64_t i = 0; i < 4u * 64u; i += 8u) _mm256_store_ps(acc + i, _mm256_setzero_ps());
            }
            const uint64_t t1 = t0 + X86_AVX2__ZZPRIVATE_MIX_TILE < c->length ? t0 + X86_AVX2__ZZPRIVATE_MIX_TILE : c->length;
            for (uint64_t t = t0; t < t1; ++t) {
                float* out = tile + (t - t0) * width;
                if (d) {
                    const x86_avx2__attend_call at = { 0, 0, 0, 0, c->codes, c->scales, c->q_heads, c->kv_heads, c->head_dim, 0, d };
                    x86_avx2__zzprivate_attend_row_tq(out, &at, t * c->kv_heads + g, e0, width);
                } else {
                    const uint16_t* r = c->kv + (t * c->kv_heads + g) * c->head_dim + e0;
                    for (uint64_t e = 0; e < width; e += 8u) _mm256_store_ps(out + e, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(r + e))));
                }
            }
            for (uint64_t q = 0; q < width; q += 16u) {
                __m256 s0 = _mm256_load_ps(acc + q), s1 = _mm256_load_ps(acc + q + 8u);
                __m256 s2 = _mm256_load_ps(acc + 64u + q), s3 = _mm256_load_ps(acc + 64u + q + 8u);
                __m256 s4 = _mm256_load_ps(acc + 128u + q), s5 = _mm256_load_ps(acc + 128u + q + 8u);
                __m256 s6 = _mm256_load_ps(acc + 192u + q), s7 = _mm256_load_ps(acc + 192u + q + 8u);
                for (uint64_t t = t0; t < t1; ++t) {
                    const __m256 v0 = _mm256_load_ps(tile + (t - t0) * width + q), v1 = _mm256_load_ps(tile + (t - t0) * width + q + 8u);
                    const __m256 w0 = _mm256_set1_ps(ph[0][t]), w1 = _mm256_set1_ps(ph[1][t]);
                    const __m256 w2 = _mm256_set1_ps(ph[2][t]), w3 = _mm256_set1_ps(ph[3][t]);
                    s0 = _mm256_fmadd_ps(w0, v0, s0); s1 = _mm256_fmadd_ps(w0, v1, s1);
                    s2 = _mm256_fmadd_ps(w1, v0, s2); s3 = _mm256_fmadd_ps(w1, v1, s3);
                    s4 = _mm256_fmadd_ps(w2, v0, s4); s5 = _mm256_fmadd_ps(w2, v1, s5);
                    s6 = _mm256_fmadd_ps(w3, v0, s6); s7 = _mm256_fmadd_ps(w3, v1, s7);
                }
                _mm256_store_ps(acc + q, s0); _mm256_store_ps(acc + q + 8u, s1);
                _mm256_store_ps(acc + 64u + q, s2); _mm256_store_ps(acc + 64u + q + 8u, s3);
                _mm256_store_ps(acc + 128u + q, s4); _mm256_store_ps(acc + 128u + q + 8u, s5);
                _mm256_store_ps(acc + 192u + q, s6); _mm256_store_ps(acc + 192u + q + 8u, s7);
            }
        }
        x86_avx2__zzprivate_chunks_add(ordered, chunk++, acc, 4u * 64u);
        for (uint64_t i = 0; i < 4u * 64u; i += 8u) _mm256_store_ps(total + i, _mm256_load_ps(ordered + i));
        for (uint64_t j = 0; j < 4u && h0 + j < group; ++j)
            for (uint64_t e = 0; e < width; e += 8u) _mm256_storeu_ps(c->res + (g * group + h0 + j) * w + 2u + e0 + e, _mm256_load_ps(total + 64u * j + e));
    }
}
/* The mix on the pool: the widest of 64, 32 and 16 elements a block that still gives every thread a block. */
static inline void x86_avx2__zzprivate_attend_mix_run(x86_avx2__attend_call* c) {
    const uint64_t threads = x86_avx2__zzpackage_threads();
    uint64_t width = 64u;
    while (width > 16u && (c->head_dim % width != 0u || c->kv_heads * (c->head_dim / width) < threads)) width /= 2u;
    if (width == 16u) {
        x86_avx2__zzpackage_run((uint32_t)(c->kv_heads * (c->head_dim / 16u)), x86_avx2__zzprivate_attend_mix, c);
        return;
    }
    c->d |= width << 8u;                       /* the block's width rides above the tier's bits */
    x86_avx2__zzpackage_run((uint32_t)(c->kv_heads * (c->head_dim / width)), x86_avx2__zzprivate_attend_mix_wide, c);
}
static inline bool x86_avx2__zzprivate_attend_fit(uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d) {
    return key_value_heads != 0u && query_heads % key_value_heads == 0u && head_dimension != 0u && head_dimension % 32u == 0u
        && head_dimension <= X86_AVX2__ZZPRIVATE_ATTEND_WIDTH && length != 0u && (d == 0u || d == 4u || d == 8u)
        && x86_avx2__zzpackage_x_room_for(query_heads * head_dimension);
}
/* The weights: the scores on the pool, then a block a query head for the softmax's first half. */
static inline void x86_avx2__zzprivate_attend_weights(x86_avx2__attend_call* c, const uint16_t* query) {
    x86_avx2__zzpackage_start();
    for (uint64_t i = 0; i < c->q_heads * c->head_dim; ++i) x86_avx2__zzpackage_xf[i] = _cvtsh_ss(query[i]);
    c->qf = x86_avx2__zzpackage_xf;
    const uint64_t runs = (c->length + X86_AVX2__ZZPRIVATE_ATTEND_SPAN - 1u) / X86_AVX2__ZZPRIVATE_ATTEND_SPAN;
    x86_avx2__zzpackage_run((uint32_t)(c->kv_heads * runs), x86_avx2__zzprivate_attend_scores, c);
    x86_avx2__zzpackage_run((uint32_t)c->q_heads, x86_avx2__zzprivate_attend_softmax, c);
}
static void nn_x86_avx2__vector__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                 uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (!x86_avx2__zzprivate_attend_fit(query_heads, key_value_heads, head_dimension, length, 0u)) {
        nn_base__vector__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, length); return;
    }
    x86_avx2__attend_call c = { scores, residual, 0, keys, 0, 0, query_heads, key_value_heads, head_dimension, length, 0u };
    x86_avx2__zzprivate_attend_weights(&c, query);
}
static void nn_x86_avx2__vector__attention_weights_tq(float* scores, float* residual, const uint16_t* query, const uint8_t* codes, const uint16_t* scales,
                                                    uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d) {
    if (!x86_avx2__zzprivate_attend_fit(query_heads, key_value_heads, head_dimension, length, d) || d == 0u) {
        nn_base__vector__attention_weights_tq(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d); return;
    }
    x86_avx2__attend_call c = { scores, residual, 0, 0, codes, scales, query_heads, key_value_heads, head_dimension, length, d };
    x86_avx2__zzprivate_attend_weights(&c, query);
}
static void nn_x86_avx2__vector__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads,
                                                      uint64_t head_dimension, uint64_t length) {
    if (!x86_avx2__zzprivate_attend_fit(query_heads, key_value_heads, head_dimension, length, 0u)) {
        nn_base__vector__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, length); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__attend_call c = { (float*)(uintptr_t)scores, residual, 0, values, 0, 0, query_heads, key_value_heads, head_dimension, length, 0u };
    x86_avx2__zzprivate_attend_mix_run(&c);
}
static void nn_x86_avx2__vector__attention_residual_mix_tq(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                         uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                         uint64_t d) {
    if (!x86_avx2__zzprivate_attend_fit(query_heads, key_value_heads, head_dimension, length, d) || d == 0u) {
        nn_base__vector__attention_residual_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__attend_call c = { (float*)(uintptr_t)scores, residual, 0, 0, codes, scales, query_heads, key_value_heads, head_dimension, length, d };
    x86_avx2__zzprivate_attend_mix_run(&c);
}

/* ══ ⭐⭐ THE PROMPT'S ATTENTION — the grouped causal scores, and every mix of nn's softmax ════════════════════════════
 * `nn__matrix__attention_causal_scores_grouped`, `nn__matrix__attention_causal_mix` and `nn__vector__attention_mix`, nn's definitions: a prompt's `rows`
 * queries at positions `first ..`, row `r` over the cache up to its own position. nn's bodies walked each value element
 * down the cache on one lane, and the scores a position at a time — `REASONED` from the 35B's prompt on the CPU alone,
 * 91 ms a position with ~25 of it the GEMMs. Here:
 *   the scores   a pool block a (kv head, run of 64 positions): each key row widened once, its dot taken with the query
 *                heads of the group in every row that reaches it;
 *   a mix        a block a (row, kv head, 16 elements), the group's heads four at a time, each element's sum the
 *                positions in turn from the first — nn's order. ⛳ `nn__vector__attention_mix` is the same body at one row, so a
 *                position decoded and the same position read as a prompt row are the same bytes.
 * The softmax between them is nn's. Heads whole runs of 32 up to 512 wide; anything else is the generic door. */
typedef struct x86_avx2__causal_call {
    float* p; const float* qf; const uint16_t* k; const uint16_t* v; uint16_t* o; unsigned int* over;
    uint64_t q_heads, kv_heads, head_dim, first, rows, span;   /* `span`: a (row, head)'s weights apart in `p` */
} x86_avx2__causal_call;

static void x86_avx2__zzprivate_causal_scores(void* a) {
    const x86_avx2__causal_call* c = (const x86_avx2__causal_call*)a;
    const uint64_t runs = (c->span + X86_AVX2__ZZPRIVATE_ATTEND_SPAN - 1u) / X86_AVX2__ZZPRIVATE_ATTEND_SPAN;
    const uint64_t b = nn__silicon__block(), g = b / runs, t0 = (b % runs) * X86_AVX2__ZZPRIVATE_ATTEND_SPAN;
    const uint64_t t1 = t0 + X86_AVX2__ZZPRIVATE_ATTEND_SPAN < c->span ? t0 + X86_AVX2__ZZPRIVATE_ATTEND_SPAN : c->span;
    const uint64_t group = c->q_heads / c->kv_heads, hd = c->head_dim;
    const float scale = 1.0f / sqrtf((float)(uint32_t)hd);
    float kf[X86_AVX2__ZZPRIVATE_ATTEND_WIDTH] __attribute__((aligned(32)));
    for (uint64_t t = t0; t < t1; ++t) {
        const uint16_t* kr = c->k + (t * c->kv_heads + g) * hd;
        for (uint64_t e = 0; e < hd; e += 8u) _mm256_store_ps(kf + e, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(kr + e))));
        for (uint64_t r = t > c->first ? t - c->first : 0u; r < c->rows; ++r)        /* the rows that reach position t */
            for (uint64_t hg = 0; hg < group; ++hg) {
                const uint64_t i = r * c->q_heads + g * group + hg;
                c->p[i * c->span + t] = x86_avx2__zzprivate_dotf(kf, c->qf + i * hd, hd) * scale;
            }
    }
}
static void x86_avx2__zzprivate_causal_mix(void* a) {
    const x86_avx2__causal_call* c = (const x86_avx2__causal_call*)a;
    const uint64_t hd = c->head_dim, chunks = hd / 16u, b = nn__silicon__block(), e0 = (b % chunks) * 16u;
    const uint64_t g = (b / chunks) % c->kv_heads, r = b / chunks / c->kv_heads, len = c->first + r + 1u;
    const uint64_t group = c->q_heads / c->kv_heads;
    float part[64] __attribute__((aligned(32)));                                  /* four heads' 16 elements, head by head */
    float ordered[64u] __attribute__((aligned(32)));        /* the chunks' sums in order */
    for (uint64_t h0 = 0; h0 < group; h0 += 4u) {
        /* four heads' weights; past the group's end a head repeats the last, and its answer is not written */
        const float* ph[4];
        for (uint64_t j = 0; j < 4u; ++j) ph[j] = c->p + (r * c->q_heads + g * group + (h0 + j < group ? h0 + j : group - 1u)) * c->span;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
        uint64_t chunk = 0u;                         /* the chunks' sums in order, the four heads' 16 elements */
        for (uint64_t t = 0; t < len; ++t) {
            if (t % NN__ATTENTION__SUM_CHUNK == 0u && t != 0u) {
                X86_AVX2__ZZPRIVATE_STORE_EIGHT(part, s0, s1, s2, s3, s4, s5, s6, s7);
                x86_avx2__zzprivate_chunks_add(ordered, chunk++, part, 64u);
                s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = _mm256_setzero_ps();
            }
            const uint16_t* vr = c->v + (t * c->kv_heads + g) * hd + e0;
            const __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)vr));
            const __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(vr + 8u)));
            const __m256 w0 = _mm256_set1_ps(ph[0][t]), w1 = _mm256_set1_ps(ph[1][t]);
            const __m256 w2 = _mm256_set1_ps(ph[2][t]), w3 = _mm256_set1_ps(ph[3][t]);
            s0 = _mm256_fmadd_ps(w0, v0, s0); s1 = _mm256_fmadd_ps(w0, v1, s1);
            s2 = _mm256_fmadd_ps(w1, v0, s2); s3 = _mm256_fmadd_ps(w1, v1, s3);
            s4 = _mm256_fmadd_ps(w2, v0, s4); s5 = _mm256_fmadd_ps(w2, v1, s5);
            s6 = _mm256_fmadd_ps(w3, v0, s6); s7 = _mm256_fmadd_ps(w3, v1, s7);
        }
        X86_AVX2__ZZPRIVATE_STORE_EIGHT(part, s0, s1, s2, s3, s4, s5, s6, s7);
        x86_avx2__zzprivate_chunks_add(ordered, chunk++, part, 64u);
        for (uint64_t i = 0; i < 64u; i += 8u) _mm256_store_ps(part + i, _mm256_load_ps(ordered + i));
        for (uint64_t j = 0; j < 4u && h0 + j < group; ++j) {
            uint16_t* oh = c->o + (r * c->q_heads + g * group + h0 + j) * hd + e0;
            for (uint64_t e = 0; e < 16u; ++e) oh[e] = nn_base__half__from_float(part[16u * j + e], c->over);
        }
    }
}
static inline bool x86_avx2__zzprivate_causal_fit(uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension) {
    return key_value_heads != 0u && query_heads % key_value_heads == 0u && head_dimension != 0u && head_dimension % 32u == 0u
        && head_dimension <= X86_AVX2__ZZPRIVATE_ATTEND_WIDTH;
}
static void nn_x86_avx2__matrix__attention_causal_scores_grouped(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                               uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (!x86_avx2__zzprivate_causal_fit(query_heads, key_value_heads, head_dimension) || rows == 0u || !x86_avx2__zzpackage_x_room_for(rows * query_heads * head_dimension)) {
        nn_base__matrix__attention_causal_scores_grouped(scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows); return;
    }
    x86_avx2__zzpackage_start();
    for (uint64_t i = 0; i < rows * query_heads * head_dimension; ++i) x86_avx2__zzpackage_xf[i] = _cvtsh_ss(query[i]);
    x86_avx2__causal_call c = { scores, x86_avx2__zzpackage_xf, keys, 0, 0, 0, query_heads, key_value_heads, head_dimension, first, rows, first + rows };
    const uint64_t runs = (first + rows + X86_AVX2__ZZPRIVATE_ATTEND_SPAN - 1u) / X86_AVX2__ZZPRIVATE_ATTEND_SPAN;
    x86_avx2__zzpackage_run((uint32_t)(key_value_heads * runs), x86_avx2__zzprivate_causal_scores, &c);
}
static void nn_x86_avx2__matrix__attention_causal_mix(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads,
                                                    uint64_t head_dimension, uint64_t first, uint64_t rows, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_causal_fit(query_heads, key_value_heads, head_dimension) || rows == 0u) {
        nn_base__matrix__attention_causal_mix(out, scores, values, query_heads, key_value_heads, head_dimension, first, rows, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__causal_call c = { (float*)(uintptr_t)scores, 0, 0, values, out, overflowed, query_heads, key_value_heads, head_dimension, first, rows, first + rows };
    x86_avx2__zzpackage_run((uint32_t)(rows * key_value_heads * (head_dimension / 16u)), x86_avx2__zzprivate_causal_mix, &c);
}
static void nn_x86_avx2__vector__attention_mix(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads,
                                             uint64_t head_dimension, uint64_t length, unsigned int* overflowed) {
    if (!x86_avx2__zzprivate_causal_fit(query_heads, key_value_heads, head_dimension) || length == 0u) {
        nn_base__vector__attention_mix(out, scores, values, query_heads, key_value_heads, head_dimension, length, overflowed); return;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__causal_call c = { (float*)(uintptr_t)scores, 0, 0, values, out, overflowed, query_heads, key_value_heads, head_dimension, length - 1u, 1u, length };
    x86_avx2__zzpackage_run((uint32_t)(key_value_heads * (head_dimension / 16u)), x86_avx2__zzprivate_causal_mix, &c);
}

/* ── THE `k` LARGEST: a sampler's top k over a vocabulary, a router's over its experts ──────────────────────────────── */
/* ⭐ ONE PASS, WHERE nn's ONE LANE TAKES `k`. nn's rounds each read every value and ask it whether an earlier round took
 *   it — on one lane ~29 ms a token for 248,320 logits top 20. Here the `k` largest so far are held in order, largest
 *   first, as WORDS that order as nn's rounds pick: a value's order above (the two zeros one), its index taken from all
 *   ones below, so of equal values the first is the larger word; a NaN is never held. Eight values at a time are widened
 *   and compared with the `k`-th held one, and only those at or above it are looked at. The picks are the held words in
 *   their order, and each weight is nn's expression over a sum added in the rounds' order, so the indices and the
 *   weights are nn's to the bit. */
static inline uint64_t x86_avx2__zzprivate_top_k_word(uint16_t h, uint64_t i) {
    const uint32_t z = (h & 0x7FFFu) == 0u ? 0u : h;
    const uint32_t order = (z & 0x8000u) != 0u ? (~z & 0xFFFFu) : (z | 0x8000u);
    return ((uint64_t)order << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)i);
}
/* Value `i`, not a NaN, among the held words if it is one of the `k` largest so far; the floor the `k`-th held one's
 * value once `k` are held. */
static inline void x86_avx2__zzprivate_top_k_offer(uint64_t* held, uint64_t* count, uint64_t k, float* floor_v,
                                                   const uint16_t* values, uint64_t i) {
    const uint64_t word = x86_avx2__zzprivate_top_k_word(values[i], i);
    uint64_t j = *count;
    if (j == k) {
        if (word <= held[k - 1u]) return;
        j = k - 1u;
    } else {
        *count = j + 1u;
    }
    for (; j > 0u && held[j - 1u] < word; --j) held[j] = held[j - 1u];
    held[j] = word;
    if (*count == k) *floor_v = _cvtsh_ss(values[0xFFFFFFFFu - (uint32_t)held[k - 1u]]);
}
static void nn_x86_avx2__vector__top_k(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, uint64_t length,
                                            uint64_t k) {
    if (length == 0u || length > NN__KERNELS__INDEX_EXACT || k == 0u || k > NN__VECTOR__TOP_K_MAX || stride == 0u) {
        nn_base__vector__top_k(values, stride, weights, x, length, k);
        return;
    }
    uint64_t held[NN__VECTOR__TOP_K_MAX];
    float picked[NN__VECTOR__TOP_K_MAX];
    uint64_t count = 0u;
    float floor_v = -NN__KERNELS__INFINITY;
    uint64_t i = 0u;
    for (; i + 8u <= length; i += 8u) {
        const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(const void*)(x + i)));
        uint32_t near = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(v, _mm256_set1_ps(floor_v), _CMP_GE_OQ));
        for (; near != 0u; near &= near - 1u)
            x86_avx2__zzprivate_top_k_offer(held, &count, k, &floor_v, x, i + (uint64_t)__builtin_ctz(near));
    }
    for (; i < length; ++i)
        if (_cvtsh_ss(x[i]) >= floor_v) x86_avx2__zzprivate_top_k_offer(held, &count, k, &floor_v, x, i);
    for (uint64_t r = 0u; r < k; ++r) {
        const uint64_t at = r < count ? (uint64_t)(0xFFFFFFFFu - (uint32_t)held[r]) : length;
        values[r * stride] = at;
        picked[r] = r < count ? nn__silicon__half_to_float(x[at]) : -NN__KERNELS__INFINITY;
    }
    float sum = 0.0f;
    for (uint64_t r = 0u; r < k; ++r) sum += nn__silicon__expf(picked[r] - picked[0]);
    unsigned int unreported = 0u;                                        /* nn's top_k raises no overflow either */
    for (uint64_t r = 0u; r < k; ++r) weights[r] = nn_base__half__from_float(nn__silicon__expf(picked[r] - picked[0]) / sum, &unreported);
}

/* ══ ⭐⭐ NN-314's PRODUCTS — fastGEMMint8 and fastGEMVint8 (▶ int8.cuh), fastGEMMfloat (▶ fast.cuh), and the arms in front of the
 *   exact doors (▶ arms.cuh) ══ */
#include "arms.cuh"

/* ══ ⭐⭐ THE TYPED LIST OF PRODUCTS — `nn__vector__products` (src/docs/design/nn_six_products_contracts.md §2, §2b, §4, §5) ══
 * nn's definition (`nn_base__vector__products_entries_body`), in the list's order, so two entries adding into one out land in
 *   it — a run of exact entries over one input in one launch where none reads what another writes (▶ `products_joins`):
 *   exact and fast float  a plain entry whose `b` is tq4, tq8 or halves in whole 32-column runs and whose `a` is halves: its rows
 *                         a unit of 64 a pool block, each the exact GEMV's row in NN-290's order (▶ `up_row_il2`) through the
 *                         view's stride, times the row's scale unfused (none for halves) — a GEMV's fast float answer is the
 *                         exact one (§7);
 *   fast int8             a plain entry whose `b` is tq4 or tq8 in whole rows and whose `a` is halves: fastGEMVint8 (▶ int8.cuh);
 *   then each answer through the entry's steps and its one store (▶ `x86_avx2__zzpackage_products_finish`). Anything else — a
 *   routed entry, a column view of `b` for int8, a tqint8 operand, another width — is nn's body over the entry's place. Where an
 *   out is quantised, nn's second pass after every entry. */
#define X86_AVX2__ZZPRIVATE_PRODUCTS_RUN 8u      /* entries a launch at the most */
typedef struct x86_avx2__products_job {
    const nn__products_entry* e;
    const uint8_t* codes; const uint8_t* scales; uint64_t stride, rows, d, units;
} x86_avx2__products_job;
typedef struct x86_avx2__products_call {
    x86_avx2__products_job job[X86_AVX2__ZZPRIVATE_PRODUCTS_RUN]; uint64_t count;
    const nn__products_step* steps; const float* up[3]; uint64_t cols; unsigned int* over;
} x86_avx2__products_call;
/* A pool block: a run of the call's units of 64 rows, every entry's one after another, each row the exact GEMV's. */
static void x86_avx2__zzprivate_products_exact(void* a) {
    const x86_avx2__products_call* c = (const x86_avx2__products_call*)a;
    float lf[16]; const uint16_t* lv = nn_base__turboquant__levels(4u);
    for (int i = 0; i < 16; ++i) lf[i] = _cvtsh_ss(lv[i]);
    const __m256 l0 = _mm256_loadu_ps(lf), l1 = _mm256_loadu_ps(lf + 8);
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < c->count; ++i) units += x86_avx2__zzprivate_units(c->job[i].rows, X86_AVX2__ZZPRIVATE_UNIT);
    uint64_t t0, t1; x86_avx2__zzprivate_block_units(units, &t0, &t1);
    uint64_t i = 0u, base = 0u;
    for (uint64_t t = t0; t < t1; ++t) {
        while (t >= base + x86_avx2__zzprivate_units(c->job[i].rows, X86_AVX2__ZZPRIVATE_UNIT)) {
            base += x86_avx2__zzprivate_units(c->job[i].rows, X86_AVX2__ZZPRIVATE_UNIT); ++i;
        }
        const x86_avx2__products_job* j = &c->job[i];
        const float* xp = c->up[x86_avx2__zzprivate_up_index(j->d)];
        for (uint64_t r = (t - base) * X86_AVX2__ZZPRIVATE_UNIT; r < (t - base + 1u) * X86_AVX2__ZZPRIVATE_UNIT && r < j->rows; ++r) {
            const float dot = x86_avx2__zzprivate_up_row_il2(j->d, j->codes + r * j->stride, xp, j->units, l0, l1);
            const float scaled = j->d == 16u ? dot : nn_base__float__multiply(dot, nn__silicon__half_to_float(
                                     (uint16_t)((uint32_t)j->scales[r * 2u] | ((uint32_t)j->scales[r * 2u + 1u] << 8))));
            x86_avx2__zzpackage_products_finish(j->e, c->steps, 0u, 0u, r, scaled, c->over);
        }
    }
}
/* An entry's `b` width for the exact rows: 4, 8 or 16 where it fits them (whole 32-column runs, `a` halves of `b`'s width), else 0. */
static inline uint64_t x86_avx2__zzprivate_products_exact_width(const nn__products_entry* e) {
    if (e->pairs != 0u || e->a.format != NN__DATATYPE_FP16 || e->b.rows == 0u || e->contract == NN__PRODUCTS__CONTRACT_FAST_INT8) return 0u;
    if (e->live != 0u || e->state != 0u || e->b.scales_stride != 0u || e->a.rows != 1u || e->causal_group != 0u || e->transposed != 0u)
        return 0u;   /* a KV cache's head, a softmax's, a GEMM's, a causal or a transposed entry: nn's body */
    const uint64_t columns = e->b.columns;
    const uint64_t d = e->b.format == NN__DATATYPE_TQ4 ? 4u : e->b.format == NN__DATATYPE_TQ8 ? 8u : e->b.format == NN__DATATYPE_FP16 ? 16u : 0u;
    if (d == 0u || columns == 0u || columns % 32u != 0u || columns > X86_AVX2__ZZPRIVATE_GEMM_COLS || e->a.columns != columns) return 0u;
    return nn__turboquant__row_bytes(d, columns) % 16u == 0u ? d : 0u;
}
/* The bytes an entry's out may write: its parent's rows from the view's first. */
static inline void x86_avx2__zzprivate_products_out_span(const nn__products_entry* e, uint64_t* from, uint64_t* to) {
    *from = e->out.at + e->out.row_start * e->out.stride;
    *to = e->out.at + e->out.height * e->out.stride;
    if (e->scratch != 0u) { if (e->scratch < *from) *from = e->scratch; }
}
/* ⛳ ENTRIES OVER ONE `x` IN ONE LAUNCH: a run of exact entries reading the same input — a site's projections — lays `x` once
 *   and deals all their rows to the pool, as the grouped GEMV deals its groups'. Each entry's answers are its own, so a run
 *   gives the bits entry by entry gives, where no entry of it reads what an earlier one of it writes: a run takes no step that
 *   reads its out (accumulate, decay), and an entry joins only where its input and its steps' vectors lie past every out the
 *   run writes. */
static inline bool x86_avx2__zzprivate_products_joins(const x86_avx2__products_call* c, const nn__products_entry* e, const nn__products_step* steps,
                                                      uint64_t x_at) {
    for (uint64_t k = 0u; k < e->steps; ++k) {
        const uint64_t kind = steps[e->steps_at + k].kind;
        if (kind == NN__PRODUCTS__STEP_ACCUMULATE || kind == NN__PRODUCTS__STEP_DECAY) return false;
    }
    for (uint64_t i = 0u; i < c->count; ++i) {
        uint64_t from = 0u, to = 0u;
        x86_avx2__zzprivate_products_out_span(c->job[i].e, &from, &to);
        if (x_at < to && x_at + 2u * e->a.columns > from) return false;
        for (uint64_t k = 0u; k < e->steps; ++k) {
            const uint64_t kind = steps[e->steps_at + k].kind, p = steps[e->steps_at + k].parameter;
            const bool vector = kind == NN__PRODUCTS__STEP_BIAS || kind == NN__PRODUCTS__STEP_SCALE_FEATURE || kind == NN__PRODUCTS__STEP_SCALE_POSITION
                             || kind == NN__PRODUCTS__STEP_GATE_SIGMOID || kind == NN__PRODUCTS__STEP_GATE_SILU || kind == NN__PRODUCTS__STEP_GATE;
            if (vector && p >= from && p < to) return false;
        }
    }
    return true;
}
/* The run of exact entries from `k` over one `x`: laid once, every row on the pool. Answers the entries it took (0: none). */
static inline uint64_t x86_avx2__zzprivate_products_exact_run(const nn__products_entry* entries, uint64_t k, uint64_t count, const nn__products_step* steps,
                                                              unsigned int* overflowed) {
    const nn__products_entry* first = &entries[k];
    const uint64_t columns = first->b.columns;
    const uint64_t x_at = x86_avx2__zzpackage_products_row(&first->a, 0u);
    if (x86_avx2__zzprivate_products_exact_width(first) == 0u || !x86_avx2__zzpackage_x_room_for(columns)) return 0u;
    x86_avx2__products_call c = {};
    uint32_t ds = 0u;
    for (uint64_t n = k; n < count && c.count < X86_AVX2__ZZPRIVATE_PRODUCTS_RUN; ++n) {
        const nn__products_entry* e = &entries[n];
        const uint64_t d = x86_avx2__zzprivate_products_exact_width(e);
        if (d == 0u || e->b.columns != columns || x86_avx2__zzpackage_products_row(&e->a, 0u) != x_at) break;
        if (c.count != 0u && !x86_avx2__zzprivate_products_joins(&c, e, steps, x_at)) break;
        x86_avx2__products_job* j = &c.job[c.count++];
        j->e = e; j->d = d; j->rows = e->b.rows; j->stride = e->b.stride; j->units = nn__turboquant__row_bytes(d, columns) / 4u;
        j->codes = (const uint8_t*)(uintptr_t)x86_avx2__zzpackage_products_row(&e->b, 0u);
        j->scales = d == 16u ? 0 : (const uint8_t*)(uintptr_t)e->b.scales + 2u * e->b.row_start;
        ds |= (uint32_t)d;
    }
    x86_avx2__zzpackage_start();
    x86_avx2__zzprivate_widen_x((const uint16_t*)(uintptr_t)x_at, columns);
    x86_avx2__zzprivate_up_lay(x86_avx2__zzpackage_xf, 1u, columns, ds);
    for (int i = 0; i < 3; ++i) c.up[i] = x86_avx2__zzprivate_up_x[i];
    c.steps = steps; c.cols = columns; c.over = overflowed;
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < c.count; ++i) units += x86_avx2__zzprivate_units(c.job[i].rows, X86_AVX2__ZZPRIVATE_UNIT);
    x86_avx2__zzpackage_run(x86_avx2__zzpackage_blocks_for(units), x86_avx2__zzprivate_products_exact, &c);
    return c.count;
}
/* An int8 entry by fastGEMVint8 where it takes it: `b` tq4 or tq8 in whole rows, `a` halves. True where it ran. */
static inline bool x86_avx2__zzprivate_products_int8(const nn__products_entry* e, const nn__products_step* steps, unsigned int* overflowed) {
    if (e->pairs != 0u || e->a.format != NN__DATATYPE_FP16 || e->b.rows == 0u || e->contract != NN__PRODUCTS__CONTRACT_FAST_INT8) return false;
    if (e->live != 0u || e->state != 0u || e->b.scales_stride != 0u || e->a.rows != 1u || e->causal_group != 0u || e->transposed != 0u)
        return false;   /* a KV cache's head, a softmax's, a GEMM's, a causal or a transposed entry: nn's body */
    const uint64_t columns = e->b.columns, d = e->b.format == NN__DATATYPE_TQ4 ? 4u : e->b.format == NN__DATATYPE_TQ8 ? 8u : 0u;
    if (d == 0u || e->a.columns != columns || e->b.column_start != 0u || e->b.stride != nn__turboquant__row_bytes(d, columns)) return false;
    x86_avx2__tqint8_gemv_call c = {};
    c.m[0].codes = (const uint8_t*)(uintptr_t)x86_avx2__zzpackage_products_row(&e->b, 0u);
    c.m[0].luts = (const uint8_t*)(uintptr_t)e->b.scales + 2u * e->b.row_start;
    c.m[0].rows = e->b.rows; c.m[0].d = d; c.m[0].out_at = 0u; c.count = 1u;
    c.entry = e; c.steps = steps; c.over = overflowed;
    return x86_avx2__zzpackage_tqint8_gemv(&c, (const uint16_t*)(uintptr_t)x86_avx2__zzpackage_products_row(&e->a, 0u), columns, false, false);
}
static void nn_x86_avx2__vector__products(nn__products_table* table, unsigned int* overflowed) {
    const nn__products_entry* entries = (const nn__products_entry*)(uintptr_t)table->entries_ram;
    const nn__products_step* steps = (const nn__products_step*)(uintptr_t)table->steps_ram;
    bool quantised = false;
    for (uint64_t k = 0u; k < table->count; ++k) {
        const uint64_t f = entries[k].out.format;
        quantised = quantised || f == NN__DATATYPE_TQINT8 || f == NN__DATATYPE_TQ4 || f == NN__DATATYPE_TQ8;
    }
    for (uint64_t k = 0u; k < table->count;) {
        const nn__products_entry* e = &entries[k];
        const uint64_t took = x86_avx2__zzprivate_products_exact_run(entries, k, table->count, steps, overflowed);
        if (took != 0u) { k += took; continue; }
        if (x86_avx2__zzprivate_products_int8(e, steps, overflowed)) { ++k; continue; }
        x86_avx2__zzpackage_arm_say("a typed list's entry", e->pairs != 0u ? "routed: nn's body" : "its operands: nn's body", e->b.format, e->b.rows,
                                    e->b.columns);
        const uint64_t chosen = k;
        nn_base__vector__products_entries((const nn__products_entry*)(uintptr_t)table->entries, &chosen, 1u, (const nn__products_step*)(uintptr_t)table->steps,
                                          (const nn__operand*)(uintptr_t)table->matrices, overflowed);
        ++k;
    }
    if (quantised) nn_base__vector__products_quantise((const nn__products_entry*)(uintptr_t)table->entries, 0, table->count, overflowed);
    if (table->softmax != 0u) nn_base__vector__products_softmax((const nn__products_entry*)(uintptr_t)table->entries, 0, table->count, overflowed);
}


/* Whether the AVX-512 bodies go in: the processor has the four extensions they are compiled for, and
 * `SILVANN_CPU_AVX512` is not `0`; the 8-bit ones also need the levels symmetric; the int8 ones' VNNI build, VNNI too
 * and `SILVANN_CPU_VNNI` not `0`. */
static inline void x86_avx2__zzprivate_install_wide(void) {
    const uint16_t* lev = nn_base__turboquant__levels(4u);
    for (int i = 0; i < 16; ++i) x86_avx2__zzprivate_levels4[i] = _cvtsh_ss(lev[i]);
    const char* want = getenv("SILVANN_CPU_AVX512");
    __builtin_cpu_init();
    x86_avx2__zzpackage_wide = !(want != 0 && want[0] == '0')
                            && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
                            && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq");
    const uint16_t* lev8 = nn_base__turboquant__levels(8u);
    bool symmetric = true;
    for (int i = 0; i < 128; ++i) symmetric = symmetric && lev8[255 - i] == (uint16_t)(lev8[i] ^ 0x8000u);
    x86_avx2__zzprivate_wide8 = x86_avx2__zzpackage_wide && symmetric;
    const char* vnni = getenv("SILVANN_CPU_VNNI");
    x86_avx2__zzpackage_vnni = x86_avx2__zzpackage_wide && !(vnni != 0 && vnni[0] == '0') && __builtin_cpu_supports("avx512vnni");
}

/* Into nn's table, once, when the family is first asked for it. */
static inline void x86_avx2__override_doors(nn__dispatcher* nn) {
    const uint16_t* lev = nn_base__turboquant__levels(8u);
    for (int i = 0; i < 256; ++i) x86_avx2__zzprivate_levels8[i] = _cvtsh_ss(lev[i]);
    x86_avx2__zzprivate_install_wide();
    x86_avx2__zzpackage_install_tqint8();
    const long l2 = sys_os__cpu__l2_bytes();   /* the core's L2, for the GEMM's blocks of pairs */
    if (l2 > 0) x86_avx2__zzpackage_l2 = (uint64_t)l2;
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16      = nn_x86_avx2__vector__matrix_multiply_vector_arm;
    nn->nn__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16 = nn_x86_avx2__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16     = nn_x86_avx2__vector__matrix_multiply_vector_grouped_arm;
    nn->nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16   = nn_x86_avx2__matrix__matrix_multiply_grouped_arm;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16 = nn_x86_avx2__vector__matrix_multiply_vector_grouped_sum_arm;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16 = nn_x86_avx2__matrix__matrix_multiply_grouped_sum_tq8_arm;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16 = nn_x86_avx2__matrix__matrix_multiply_grouped_sum_tq4_arm;
    nn->nn__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16     = nn_x86_avx2__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16 = nn_x86_avx2__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16 = nn_x86_avx2__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16 = nn_x86_avx2__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_int8_tq4 = nn_x86_avx2__expert__rows_sum_int8_tq4;
    nn->nn__vector__hadamard_rotate      = nn_x86_avx2__vector__hadamard_rotate;
    nn->nn__matrix__hadamard_ladder = nn_x86_avx2__matrix__hadamard_ladder;
    nn->nn__vector__zero          = nn_x86_avx2__vector__zero;
    nn->nn__vector__add_fp16_fp16_fp16           = nn_x86_avx2__vector__add_fp16_fp16_fp16;
    nn->nn__vector__clamp_silu_multiply       = nn_x86_avx2__vector__clamp_silu_multiply;
    nn->nn__vector__silu_multiply             = nn_x86_avx2__vector__silu_multiply;
    nn->nn__matrix__silu_multiply             = nn_x86_avx2__matrix__silu_multiply;
    nn->nn__vector__copy                      = nn_x86_avx2__vector__copy;
    nn->nn__vector__hadamard_blocks      = nn_x86_avx2__vector__hadamard_blocks;
    nn->nn__vector__delta_update_readout_rmsnorm_gate        = nn_x86_avx2__vector__delta_update_readout_rmsnorm_gate;
    nn->nn__matrix__delta_update_readout_rmsnorm_gate_silu       = nn_x86_avx2__matrix__delta_update_readout_rmsnorm_gate_silu;
    nn->nn__matrix__delta_update_readout_rmsnorm_gate  = nn_x86_avx2__matrix__delta_update_readout_rmsnorm_gate;
    nn->nn__deltanet__conv_step   = nn_x86_avx2__deltanet__conv_step;
    nn->nn__deltanet__conv_step_rows  = nn_x86_avx2__deltanet__conv_step_rows;
    nn->nn__vector__attention_hyper_connection_logits_fp32    = nn_x86_avx2__vector__attention_hyper_connection_logits_fp32;
    nn->nn__matrix__attention_hyper_connection_logits_fp32    = nn_x86_avx2__matrix__attention_hyper_connection_logits_fp32;
    nn->nn__expert__rows          = nn_x86_avx2__expert__rows_arm;
    nn->nn__expert__rows_sum      = nn_x86_avx2__expert__rows_sum_arm;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16        = nn_x86_avx2__matrix__matrix_multiply_grouped_pairs_arm;
    nn->nn__vector__attention_weights         = nn_x86_avx2__vector__attention_weights;
    nn->nn__vector__attention_residual_mix    = nn_x86_avx2__vector__attention_residual_mix;
    nn->nn__vector__attention_weights_tq      = nn_x86_avx2__vector__attention_weights_tq;
    nn->nn__vector__attention_residual_mix_tq = nn_x86_avx2__vector__attention_residual_mix_tq;
    nn->nn__matrix__attention_causal_scores_grouped = nn_x86_avx2__matrix__attention_causal_scores_grouped;
    nn->nn__matrix__attention_causal_mix            = nn_x86_avx2__matrix__attention_causal_mix;
    nn->nn__vector__attention_mix                   = nn_x86_avx2__vector__attention_mix;
    nn->nn__vector__top_k                    = nn_x86_avx2__vector__top_k;
    nn->nn__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16 = nn_x86_avx2__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16 = nn_x86_avx2__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_fast_int8_tq8                    = nn_x86_avx2__expert__rows_sum_fast_int8_tq8;
    nn->nn__expert__rows_sum_fast_int8_tq4                    = nn_x86_avx2__expert__rows_sum_fast_int8_tq4;
    nn->nn__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16             = nn_x86_avx2__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16     = nn_x86_avx2__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16 = nn_x86_avx2__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_fp16_fp16_fp16 = nn_x86_avx2__matrix__matrix_multiply_fast_fp16_fp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_tq8_tqfp16_fp16 = nn_x86_avx2__matrix__matrix_multiply_fast_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_tq4_tqfp16_fp16 = nn_x86_avx2__matrix__matrix_multiply_fast_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_fast_tq8                    = nn_x86_avx2__expert__rows_sum_fast_tq8;
    nn->nn__expert__rows_sum_fast_tq4                    = nn_x86_avx2__expert__rows_sum_fast_tq4;
    nn->nn__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16 = nn_x86_avx2__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16;
    nn->nn__vector__products = nn_x86_avx2__vector__products;
}

#endif /* SILVANN__SILICON_FAMILIES_X86_AVX2_OVERRIDES_NN_CUH */
