#ifndef SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_NN_CUH
#define SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_NN_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <arm_neon.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include "../primitives/pool.cuh"   /* the threads the rows are spread over */

/* ══ ⭐⭐ OVERRIDES — THE DOORS THE ARM FAMILIES RUN FASTER THAN THE GENERIC BODY ══════════════════════════════════
 * ⚖ *"a folder for primitives and one for overrides so it is clear what is expected to run and what are performance
 * upgrades"*. Each function here has its door's signature and takes its place in nn's table (`arm_base__override_doors`);
 * every family built from this source has them, and a family's own (`arm_gb10/overrides/`) are put in after. ⛳ EVERY ONE
 * FALLS BACK TO nn's GENERIC DOOR for what it does not cover — another width, a row not a whole number of 32 columns — so
 * an override can only be faster, never different in what it accepts.
 * ⭐ The exact GEMV and its groups, the typed list's exact rows and the expert GEMM sum in NN-290's order, unit partials at
 *   P = 64 (▶ "THE EXACT GEMV's SUM IN NN-290's ORDER" below): `x` laid once a call in a load's order, a load's codes
 *   looked up as their levels column by column across its four units — nn's bytes. */

/* ── ⚗ EXPERIMENTAL — `SILVANN_ARM_INT8=1`: THE EXACT GEMV IN nn's INT8 ARITHMETIC ─────────────────────────────────────
 * One matrix at 4 and 8 bits (the head) handed to this family's int8 gemv (▶ "THE GEMV IN INTEGERS" below): `x` in blocks
 * of 32 as int8, the levels as int8, a block's products through `sdot` — nn's int8 verb, ~1% of the rows' rms from the
 * exact answer. For a phone, whose cores spend the exact route's time widening and multiplying floats rather than waiting
 * on memory. Unset, every door below is as written. */
static int arm_base__zzprivate_int8_lever = -1;
static inline bool arm_base__zzprivate_int8_everywhere(void) {
    if (arm_base__zzprivate_int8_lever < 0) {
        const char* v = getenv("SILVANN_ARM_INT8");
        arm_base__zzprivate_int8_lever = v != 0 && v[0] == '1' ? 1 : 0;
    }
    return arm_base__zzprivate_int8_lever == 1;
}
static void nn_arm_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t w_room, const uint8_t* luts,
                                                    uint64_t l_room, const uint16_t* x, uint64_t d, uint64_t rows, uint64_t cols,
                                                    unsigned int* over);

/* ── the rows of one call, spread over the pool: each block a contiguous run of rows ───────────────────────────── */
typedef struct arm_base__gemv_call {
    uint16_t* out; const uint8_t* weights; const uint8_t* luts; uint64_t row_bytes, rows, cols, d;
    const float* xf; unsigned int* over;
} arm_base__gemv_call;

static inline float arm_base__zzpackage_row_scale(const uint8_t* luts, uint64_t r) {
    return nn__silicon__half_to_float((uint16_t)((uint32_t)luts[r * 2u] | ((uint32_t)luts[r * 2u + 1u] << 8)));
}
/* The block's rows: an even share of them, by the pool's block number. */
static inline void arm_base__zzpackage_rows(uint64_t rows, uint64_t* r0, uint64_t* r1) {
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    *r0 = rows * b / n; *r1 = rows * (b + 1u) / n;
}

/* The 4-bit levels as two tables of sixteen bytes — each level's half, its low byte and its high. */
typedef struct arm_base__tables4 { uint8x16_t lo, hi; } arm_base__tables4;
static inline arm_base__tables4 arm_base__zzpackage_tables4(void) {
    const uint16_t* lev = nn_base__turboquant__levels(4u);
    uint8_t lo[16], hi[16];
    for (int i = 0; i < 16; ++i) { lo[i] = (uint8_t)lev[i]; hi[i] = (uint8_t)(lev[i] >> 8); }
    arm_base__tables4 t = { vld1q_u8(lo), vld1q_u8(hi) };
    return t;
}

/* The 8-bit levels as floats, made once. */
static float arm_base__zzprivate_levels8[256];
static sys_os__once arm_base__zzpackage_levels8_once = SYS_OS__ONCE_INIT;
static void arm_base__zzpackage_levels8_make(void) {
    const uint16_t* lev = nn_base__turboquant__levels(8u);
    for (int i = 0; i < 256; ++i) arm_base__zzprivate_levels8[i] = nn__silicon__half_to_float(lev[i]);
}

/* ── the call's own scratch: x widened, grown as needed, one a calling thread ─────────────────────────────────────
 * ⛔ AND GIVEN BACK WHEN ITS THREAD ENDS, as `x86_avx2`'s: the engine runs a launch's blocks on threads it starts for
 *   that launch, so a scratch kept past one is lost; a key's destructor frees it as the thread ends. */
static __thread float*   arm_base__zzpackage_xf = 0;
static __thread uint64_t arm_base__zzprivate_x_room = 0;
static sys_os__key  arm_base__zzprivate_scratch_key;
static sys_os__once arm_base__zzprivate_scratch_once = SYS_OS__ONCE_INIT;
static __thread int8_t*  arm_base__zzpackage_xq = 0;     /* the int8 gemv's quantised `x` and its scales (▶ below) */
static __thread float*   arm_base__zzpackage_xs = 0;
static __thread uint64_t arm_base__zzprivate_q_room = 0;
static __thread float*   arm_base__zzprivate_wf = 0;     /* the expert GEMM's decoded rows, a pool thread's (▶ below) */
static __thread uint64_t arm_base__zzprivate_w_room = 0;
static __thread float*   arm_base__zzprivate_xl[3] = { 0, 0, 0 };   /* `x` laid for 4, 8 and 16 bits (▶ `arm_base__zzpackage_lay`) */
static __thread uint64_t arm_base__zzprivate_xl_room = 0;
static void arm_base__zzprivate_scratch_free(void* held) {
    (void)held;
    sys_os__memory__aligned_free(arm_base__zzpackage_xf);
    sys_os__memory__aligned_free(arm_base__zzpackage_xq); sys_os__memory__aligned_free(arm_base__zzpackage_xs);
    sys_os__memory__aligned_free(arm_base__zzprivate_wf);
    for (int i = 0; i < 3; ++i) { sys_os__memory__aligned_free(arm_base__zzprivate_xl[i]); arm_base__zzprivate_xl[i] = 0; }
    arm_base__zzpackage_xf = 0; arm_base__zzprivate_x_room = 0;
    arm_base__zzpackage_xq = 0; arm_base__zzpackage_xs = 0; arm_base__zzprivate_q_room = 0;
    arm_base__zzprivate_wf = 0; arm_base__zzprivate_w_room = 0; arm_base__zzprivate_xl_room = 0;
}
static void arm_base__zzprivate_scratch_key_make(void) {
    (void)sys_os__key__make(&arm_base__zzprivate_scratch_key, arm_base__zzprivate_scratch_free);
}
static inline bool arm_base__zzpackage_x_room_for(uint64_t cols) {
    if (cols <= arm_base__zzprivate_x_room) return true;
    sys_os__once__run(&arm_base__zzprivate_scratch_once, arm_base__zzprivate_scratch_key_make);
    sys_os__key__set(arm_base__zzprivate_scratch_key, (void*)1);
    sys_os__memory__aligned_free(arm_base__zzpackage_xf);
    arm_base__zzpackage_xf = (float*)sys_os__memory__aligned(64, ((cols * 4u + 63u) / 64u) * 64u);
    arm_base__zzprivate_x_room = arm_base__zzpackage_xf ? cols : 0u;
    return arm_base__zzprivate_x_room != 0u;
}
/* `n` halves of `x` widened into `to`. */
static inline void arm_base__zzpackage_widen(const uint16_t* x, float* to, uint64_t n) {
    uint64_t k = 0;
    for (; k + 8u <= n; k += 8u) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(x + k));
        vst1q_f32(to + k, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(to + k + 4u, vcvt_high_f32_f16(h));
    }
    for (; k < n; ++k) to[k] = nn__silicon__half_to_float(x[k]);
}
/* `n` halves of `x` widened into the scratch. */
static inline void arm_base__zzpackage_widen_x(const uint16_t* x, uint64_t n) { arm_base__zzpackage_widen(x, arm_base__zzpackage_xf, n); }
/* How many blocks to cut a call's rows into: a few a thread, so a slow one does not hold the rest. ⛔ NEVER NONE: an empty
 * pool (a busy machine's) is the caller running the blocks itself, as `x86_avx2`'s. */
static inline uint32_t arm_base__zzpackage_blocks_for(uint64_t rows) {
    const uint32_t threads = arm_base__zzpackage_threads();
    const uint64_t want = 4ull * (threads > 0u ? threads : 1u);
    return (uint32_t)(rows < want ? rows : want);
}

/* ══ ⭐⭐ THE EXACT GEMV's SUM IN NN-290's ORDER — UNIT PARTIALS AT P = 64 (NN-317) ══════════════════════════════════════
 * ⚖ 2026-12-18 *"go with P=64"*: a row's 4-byte units — 8 columns at 4 bits, 4 at 8, 2 at 16 — dealt round-robin to 64
 *   partials, unit u to partial u mod 64; each partial a chain of fused multiply-adds from +0 over its units in order, a
 *   unit's columns in order; then partial[i] += partial[i + h] for h = 32, 16, 8, 4, 2, 1; × the row's scale (none at 16
 *   bits), rounded to a half once — nn's `nn__turboquant__zzpackage_row_dot`, and its bytes. A level and an `x` are
 *   halves, so a product is exact in floats and the fused multiply-add rounds the add alone.
 * ⛳ A LOAD'S LANES ARE ITS PARTIALS: the codes lie row-major, a 16-byte load of a row is 4 consecutive units, and load n
 *   feeds partial vector n mod 16 — lane j of vector v partial 4v + j — so a row is read as it lies and each lane's chain
 *   is one partial's. A load's codes are put column-major (a column's codes of its 4 units side by side) and looked up as
 *   their levels — at 4 bits by `tbl` as halves, at 8 from a table of floats — so a column is one vector of 4 floats; `x`
 *   is laid once a call in the same order (▶ `arm_base__zzpackage_lay`), so a column's `x` is one vector load.
 * ⛳ THE TREE: vector v += vector v + h / 4 for h = 32, 16, 8, 4; then a vector's lanes j += j + 2; then lane 0 + lane 1.
 * ⛳ 8 BITS: a column's 4 levels are read from the table of 256 floats one by one, as the GEMV before the ruling read
 *   them — on the GB10's Cortex-A725 `tbl`'s tables of 64 (the 256 halves' bytes in sixteen registers) ran at 0.66 of
 *   that, the scalar reads at 1.06 (and 1.06 on the X925), the same bytes (`MEASURED`, a one-thread microbench of the row
 *   kernels, measurements/2026-12-24_arm_exact_order_gb10_rental.md). */
#define ARM_BASE__ZZPRIVATE_PV 16u                                   /* the partial vectors: 64 partials of 4 lanes */
#define ARM_BASE__ZZPRIVATE_INLINED __attribute__((always_inline))   /* a kernel inlined into its caller */
/* `x`'s halves laid for a `d`-bit row's loads: `to[(n·k + i)·4 + j] = x[(4n + j)·k + i]`, `k = 32 / d` columns a unit —
 *   for load n and a unit's column i, its 4 units' values side by side. */
static inline void arm_base__zzpackage_lay(const uint16_t* x, float* to, uint64_t cols, uint64_t d) {
    const uint64_t k = 32u / d, run = 4u * k;
    for (uint64_t g = 0; g < cols; g += run)
        for (uint64_t i = 0; i < k; ++i)
            for (uint64_t j = 0; j < 4u; ++j) to[g + 4u * i + j] = nn__silicon__half_to_float(x[g + j * k + i]);
}
static inline uint32_t arm_base__zzpackage_xl_index(uint64_t d) { return d == 4u ? 0u : d == 8u ? 1u : 2u; }
/* The calling thread's room for `n` laid values at each width, grown as needed. */
static inline bool arm_base__zzpackage_xl_room_for(uint64_t n) {
    if (n <= arm_base__zzprivate_xl_room) return true;
    sys_os__once__run(&arm_base__zzprivate_scratch_once, arm_base__zzprivate_scratch_key_make);
    sys_os__key__set(arm_base__zzprivate_scratch_key, (void*)1);
    bool held = true;
    for (int i = 0; i < 3; ++i) {
        sys_os__memory__aligned_free(arm_base__zzprivate_xl[i]);
        arm_base__zzprivate_xl[i] = (float*)sys_os__memory__aligned(64, ((n * 4u + 63u) / 64u) * 64u);
        held = held && arm_base__zzprivate_xl[i] != 0;
    }
    arm_base__zzprivate_xl_room = held ? n : 0u;
    return held;
}
/* `segments` runs of `cols` halves at `x` laid for width `d` into the thread's room, segment `s` at `s · cols`. */
static inline const float* arm_base__zzpackage_lay_x(const uint16_t* x, uint64_t segments, uint64_t cols, uint64_t d) {
    float* to = arm_base__zzprivate_xl[arm_base__zzpackage_xl_index(d)];
    for (uint64_t s = 0; s < segments; ++s) arm_base__zzpackage_lay(x + s * cols, to + s * cols, cols, d);
    return to;
}

/* The levels as the row kernels read them: the 4-bit levels' halves' low and high bytes for `tbl`, and the 8-bit levels
 *   as floats (`arm_base__zzprivate_levels8`), made once. */
typedef struct arm_base__ruled_tables {
    uint8x16_t lo4, hi4;
    const float* levels8;
} arm_base__ruled_tables;
static arm_base__ruled_tables arm_base__zzpackage_ruled;
static sys_os__once arm_base__zzprivate_ruled_once = SYS_OS__ONCE_INIT;
static void arm_base__zzprivate_ruled_make(void) {
    sys_os__once__run(&arm_base__zzpackage_levels8_once, arm_base__zzpackage_levels8_make);
    const arm_base__tables4 t4 = arm_base__zzpackage_tables4();
    arm_base__ruled_tables t;
    t.lo4 = t4.lo; t.hi4 = t4.hi; t.levels8 = arm_base__zzprivate_levels8;
    arm_base__zzpackage_ruled = t;
}
/* The tables made; whether a width is summed here (4, 8 and 16). */
static inline bool arm_base__zzpackage_ruled_fits(uint64_t d) {
    sys_os__once__run(&arm_base__zzprivate_ruled_once, arm_base__zzprivate_ruled_make);
    return d == 4u || d == 8u || d == 16u;
}

/* Load `p`'s 4-bit codes (16 bytes, 4 units) as their 8 columns: `w[i]` column i's levels in the 4 units. A unit's byte b
 *   holds columns 2b (its low nibble) and 2b + 1; the load's bytes put column-major first (byte 4j + b to 4b + j), its low
 *   nibbles are then columns 0, 2, 4, 6 and its high nibbles 1, 3, 5, 7, each 4 units side by side. */
static inline ARM_BASE__ZZPRIVATE_INLINED void arm_base__zzprivate_columns4(const uint8_t* p, const arm_base__ruled_tables* t, float32x4_t* w) {
    static const uint8_t order[16] = { 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15 };
    const uint8x16_t v = vqtbl1q_u8(vld1q_u8(p), vld1q_u8(order));
    const uint8x16_t even = vandq_u8(v, vdupq_n_u8(15u)), odd = vshrq_n_u8(v, 4);
    const uint8x16_t le = vqtbl1q_u8(t->lo4, even), he = vqtbl1q_u8(t->hi4, even), lo = vqtbl1q_u8(t->lo4, odd), ho = vqtbl1q_u8(t->hi4, odd);
    const float16x8_t a = vreinterpretq_f16_u8(vzip1q_u8(le, he)), b = vreinterpretq_f16_u8(vzip2q_u8(le, he));   /* 0, 2 | 4, 6 */
    const float16x8_t c = vreinterpretq_f16_u8(vzip1q_u8(lo, ho)), d = vreinterpretq_f16_u8(vzip2q_u8(lo, ho));   /* 1, 3 | 5, 7 */
    w[0] = vcvt_f32_f16(vget_low_f16(a)); w[2] = vcvt_high_f32_f16(a); w[4] = vcvt_f32_f16(vget_low_f16(b)); w[6] = vcvt_high_f32_f16(b);
    w[1] = vcvt_f32_f16(vget_low_f16(c)); w[3] = vcvt_high_f32_f16(c); w[5] = vcvt_f32_f16(vget_low_f16(d)); w[7] = vcvt_high_f32_f16(d);
}
/* Load `p`'s 8-bit codes (16 bytes, 4 units) as their 4 columns: unit j's column i is byte 4j + i, its level read from the
 *   table of floats. */
static inline ARM_BASE__ZZPRIVATE_INLINED void arm_base__zzprivate_columns8(const uint8_t* p, const arm_base__ruled_tables* t, float32x4_t* w) {
    const float* lev = t->levels8;
    for (uint32_t i = 0; i < 4u; ++i) {
        const float column[4] = { lev[p[i]], lev[p[4u + i]], lev[p[8u + i]], lev[p[12u + i]] };
        w[i] = vld1q_f32(column);
    }
}
/* Loads `p` and `p + 16` of halves (each 4 units of 2 columns): `w[0]`, `w[1]` the first load's columns 0 and 1,
 *   `w[2]`, `w[3]` the second's. */
static inline ARM_BASE__ZZPRIVATE_INLINED void arm_base__zzprivate_columns16(const uint8_t* p, float32x4_t* w) {
    const uint16x8_t a = vld1q_u16((const uint16_t*)(const void*)p), b = vld1q_u16((const uint16_t*)(const void*)(p + 16u));
    const float16x8_t first = vreinterpretq_f16_u16(vuzp1q_u16(a, b)), second = vreinterpretq_f16_u16(vuzp2q_u16(a, b));
    w[0] = vcvt_f32_f16(vget_low_f16(first)); w[1] = vcvt_f32_f16(vget_low_f16(second));
    w[2] = vcvt_high_f32_f16(first);          w[3] = vcvt_high_f32_f16(second);
}
/* The fixed halving tree over the 16 partial vectors; partial 0 the sum. */
static inline float arm_base__zzpackage_tree(float32x4_t* acc) {
    for (uint32_t h = ARM_BASE__ZZPRIVATE_PV / 2u; h >= 1u; h /= 2u)
        for (uint32_t i = 0; i < h; ++i) acc[i] = vaddq_f32(acc[i], acc[i + h]);
    const float32x2_t pair = vadd_f32(vget_low_f32(acc[0]), vget_high_f32(acc[0]));
    return nn_base__float__add(vget_lane_f32(pair, 0), vget_lane_f32(pair, 1));
}
/* ⭐ A ROW's DOT IN nn's ORDER, before its scale: `loads` loads of 16 bytes from `row`, against `xl` laid for its width. */
static inline ARM_BASE__ZZPRIVATE_INLINED float arm_base__zzprivate_row4(const uint8_t* row, const float* xl, uint64_t loads,
                                                                          const arm_base__ruled_tables* t) {
    float32x4_t acc[ARM_BASE__ZZPRIVATE_PV];
    for (uint32_t v = 0; v < ARM_BASE__ZZPRIVATE_PV; ++v) acc[v] = vdupq_n_f32(0.0f);
    for (uint64_t n0 = 0; n0 < loads; n0 += ARM_BASE__ZZPRIVATE_PV) {
#pragma GCC unroll 16
        for (uint32_t v = 0; v < ARM_BASE__ZZPRIVATE_PV; ++v) {
            const uint64_t n = n0 + v;
            if (n >= loads) break;
            float32x4_t w[8];
            arm_base__zzprivate_columns4(row + 16u * n, t, w);
            const float* x = xl + 32u * n;
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 8u; ++i) acc[v] = vfmaq_f32(acc[v], w[i], vld1q_f32(x + 4u * i));
        }
    }
    return arm_base__zzpackage_tree(acc);
}
static inline ARM_BASE__ZZPRIVATE_INLINED float arm_base__zzprivate_row8(const uint8_t* row, const float* xl, uint64_t loads,
                                                                          const arm_base__ruled_tables* t) {
    float32x4_t acc[ARM_BASE__ZZPRIVATE_PV];
    for (uint32_t v = 0; v < ARM_BASE__ZZPRIVATE_PV; ++v) acc[v] = vdupq_n_f32(0.0f);
    for (uint64_t n0 = 0; n0 < loads; n0 += ARM_BASE__ZZPRIVATE_PV) {
#pragma GCC unroll 16
        for (uint32_t v = 0; v < ARM_BASE__ZZPRIVATE_PV; ++v) {
            const uint64_t n = n0 + v;
            if (n >= loads) break;
            float32x4_t w[4];
            arm_base__zzprivate_columns8(row + 16u * n, t, w);
            const float* x = xl + 16u * n;
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4u; ++i) acc[v] = vfmaq_f32(acc[v], w[i], vld1q_f32(x + 4u * i));
        }
    }
    return arm_base__zzpackage_tree(acc);
}
static inline ARM_BASE__ZZPRIVATE_INLINED float arm_base__zzprivate_row16(const uint8_t* row, const float* xl, uint64_t loads) {
    float32x4_t acc[ARM_BASE__ZZPRIVATE_PV];
    for (uint32_t v = 0; v < ARM_BASE__ZZPRIVATE_PV; ++v) acc[v] = vdupq_n_f32(0.0f);
    for (uint64_t n0 = 0; n0 < loads; n0 += ARM_BASE__ZZPRIVATE_PV) {
#pragma GCC unroll 8
        for (uint32_t v = 0; v < ARM_BASE__ZZPRIVATE_PV; v += 2u) {   /* a row's loads are a whole number of 4 (whole 32 columns) */
            const uint64_t n = n0 + v;
            if (n >= loads) break;
            float32x4_t w[4];
            arm_base__zzprivate_columns16(row + 16u * n, w);
            const float* x = xl + 8u * n;
            acc[v] = vfmaq_f32(acc[v], w[0], vld1q_f32(x));
            acc[v] = vfmaq_f32(acc[v], w[1], vld1q_f32(x + 4u));
            acc[v + 1u] = vfmaq_f32(acc[v + 1u], w[2], vld1q_f32(x + 8u));
            acc[v + 1u] = vfmaq_f32(acc[v + 1u], w[3], vld1q_f32(x + 12u));
        }
    }
    return arm_base__zzpackage_tree(acc);
}
/* A `d`-bit row of `cols` columns (whole runs of 32) against `xl`, laid for `d`: its dot in nn's order, before its scale. */
static inline float arm_base__zzpackage_ruled_dot(uint64_t d, const uint8_t* row, const float* xl, uint64_t cols, const arm_base__ruled_tables* t) {
    const uint64_t loads = cols * d / 128u;
    return d == 4u ? arm_base__zzprivate_row4(row, xl, loads, t) : d == 8u ? arm_base__zzprivate_row8(row, xl, loads, t)
                   : arm_base__zzprivate_row16(row, xl, loads);
}

/* The plain GEMV's rows: each a half of its dot times its scale (none at 16 bits), nn's last step. */
static void arm_base__zzprivate_exact(void* a) {
    const arm_base__gemv_call* c = (const arm_base__gemv_call*)a;
    const arm_base__ruled_tables t = arm_base__zzpackage_ruled;
    uint64_t r0, r1; arm_base__zzpackage_rows(c->rows, &r0, &r1);
    for (uint64_t r = r0; r < r1; ++r) {
        const float dot = arm_base__zzpackage_ruled_dot(c->d, c->weights + r * c->row_bytes, c->xf, c->cols, &t);
        c->out[r] = nn_base__half__from_float(c->d == 16u ? dot : nn_base__float__multiply(dot, arm_base__zzpackage_row_scale(c->luts, r)), c->over);
    }
}

/* ⭐ THE EXACT GEMV: 4, 8 and 16 bits with whole 32-column runs, in nn's order (▶ above); anything else is the generic door. */
static void nn_arm_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t w_room, const uint8_t* luts,
                                               uint64_t l_room, const uint16_t* x, uint64_t d, uint64_t rows, uint64_t cols,
                                               unsigned int* over) {
    if ((d == 4u || d == 8u) && arm_base__zzprivate_int8_everywhere()) {
        nn_arm_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(out, weights, w_room, luts, l_room, x, d, rows, cols, over); return;
    }
    const uint64_t row_bytes = nn__turboquant__row_bytes(d, cols);
    const bool fits = arm_base__zzpackage_ruled_fits(d) && cols % 32u == 0u && row_bytes != 0u && rows <= w_room / row_bytes
                   && (d == 16u || rows <= l_room / 2u) && arm_base__zzpackage_xl_room_for(cols);
    if (!fits) { nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(out, weights, w_room, luts, l_room, x, d, rows, cols, over); return; }
    (void)arm_base__zzpackage_start();
    arm_base__gemv_call c = { out, weights, luts, row_bytes, rows, cols, d, arm_base__zzpackage_lay_x(x, 1u, cols, d), over };
    arm_base__zzpackage_run_every(arm_base__zzpackage_blocks_for(rows), arm_base__zzprivate_exact, &c);
}

/* ── THE GROUPED GEMVS: several matrices' rows against one `x` (the gate and up), and every matrix's row `r` weighted
 *   onto the residual (the down) — `x86_avx2`'s two bodies, the rows through the ruled dot above, so a group's row is the
 *   one-matrix GEMV's bytes; the down's sum nn's order: `fma(dot · scale, w, sum)` from +0 over the groups in order, then
 *   the residual plus the sum, rounded once. */
typedef struct arm_base__groups_call {
    uint16_t* out; nn__matrix_groups g; const float* xl[3]; const uint16_t* w; const uint16_t* residual;
    uint64_t rows, cols; unsigned int* over;
} arm_base__groups_call;

/* Group `i`'s row `r` against `xl` (laid for the group's width): its dot times its scale. */
static inline float arm_base__zzprivate_group_row(const nn__matrix_groups* g, uint64_t i, uint64_t r, const float* xl,
                                                  uint64_t cols, const arm_base__ruled_tables* t) {
    const uint8_t* row = (const uint8_t*)(uintptr_t)g->codes[i] + r * (cols * g->d[i] / 8u);
    return nn_base__float__multiply(arm_base__zzpackage_ruled_dot(g->d[i], row, xl, cols, t),
                                    arm_base__zzpackage_row_scale((const uint8_t*)(uintptr_t)g->luts[i], r));
}
/* the gate_ups: every group's rows, one `x`, the flat row range of this block */
static void arm_base__zzprivate_groups(void* a) {
    const arm_base__groups_call* c = (const arm_base__groups_call*)a;
    const arm_base__ruled_tables t = arm_base__zzpackage_ruled;
    uint64_t t0, t1; arm_base__zzpackage_rows(c->rows, &t0, &t1);
    uint64_t i = 0u, base = 0u;
    for (uint64_t k = t0; k < t1; ++k) {
        while (k >= base + c->g.rows[i]) { base += c->g.rows[i]; ++i; }
        const uint64_t r = k - base;
        c->out[c->g.out_at[i] + r] = nn_base__half__from_float(
            arm_base__zzprivate_group_row(&c->g, i, r, c->xl[arm_base__zzpackage_xl_index(c->g.d[i])], c->cols, &t), c->over);
    }
}
/* the downs: every group's row `r` weighted onto the residual, group `i`'s `x` at `i · cols` */
static void arm_base__zzprivate_groups_sum(void* a) {
    const arm_base__groups_call* c = (const arm_base__groups_call*)a;
    const arm_base__ruled_tables t = arm_base__zzpackage_ruled;
    uint64_t r0, r1; arm_base__zzpackage_rows(c->rows, &r0, &r1);
    for (uint64_t r = r0; r < r1; ++r) {
        float sum = 0.0f;
        for (uint64_t i = 0u; i < c->g.count; ++i)
            sum = nn_base__float__multiply_add(
                arm_base__zzprivate_group_row(&c->g, i, r, c->xl[arm_base__zzpackage_xl_index(c->g.d[i])] + i * c->cols, c->cols, &t),
                nn__silicon__half_to_float(c->w[c->g.out_at[i]]), sum);
        c->out[r] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(c->residual[r]), sum), c->over);
    }
}
static inline bool arm_base__zzprivate_groups_fit(const nn__matrix_groups* g, uint64_t cols) {
    if (g->count == 0u || g->count > NN__MATRIX_GROUPS__MAX || cols == 0u || cols % 32u != 0u) return false;
    for (uint64_t i = 0u; i < g->count; ++i)
        if ((g->d[i] != 4u && g->d[i] != 8u) || !arm_base__zzpackage_ruled_fits(g->d[i]) || g->rows[i] == 0u) return false;
    return true;
}
/* `x` laid for every width among the groups, `segments` runs of `cols` (group `i`'s at `i · cols`, or one shared). */
static inline void arm_base__zzprivate_groups_lay(arm_base__groups_call* c, const nn__matrix_groups* g, const uint16_t* x, uint64_t segments,
                                                  uint64_t cols) {
    for (uint64_t d = 4u; d <= 8u; d *= 2u) {
        bool used = false;
        for (uint64_t i = 0u; i < g->count; ++i) used = used || g->d[i] == d;
        c->xl[arm_base__zzpackage_xl_index(d)] = used ? arm_base__zzpackage_lay_x(x, segments, cols, d) : 0;
    }
}
static void nn_arm_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, unsigned int* over) {
    if (!arm_base__zzprivate_groups_fit(&g, cols) || !arm_base__zzpackage_xl_room_for(cols)) {
        nn_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, g, x, cols, over); return;
    }
    (void)arm_base__zzpackage_start();
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < g.count; ++i) total += g.rows[i];
    arm_base__groups_call c = { out, g, { 0, 0, 0 }, 0, 0, total, cols, over };
    arm_base__zzprivate_groups_lay(&c, &g, x, 1u, cols);
    arm_base__zzpackage_run_every(arm_base__zzpackage_blocks_for(total), arm_base__zzprivate_groups, &c);
}
/* The groups over `n` inputs: each input through the one-input door above, as `x86_avx2`'s — each answer that door's bytes. */
static void nn_arm_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols,
                                             uint64_t n, uint64_t out_stride, unsigned int* over) {
    for (uint64_t k = 0u; k < n; ++k) {
        uint16_t* o = out;
        const nn__matrix_groups gk = nn__matrix_groups__input(&g, &o, k, out_stride);
        nn_arm_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(o, gk, x + k * cols, cols, over);
    }
}
static void nn_arm_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w,
                                               const uint16_t* residual, uint64_t rows, uint64_t cols, unsigned int* over) {
    if (!arm_base__zzprivate_groups_fit(&g, cols) || !arm_base__zzpackage_xl_room_for(g.count * cols)) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out, g, x, w, residual, rows, cols, over); return;
    }
    (void)arm_base__zzpackage_start();
    arm_base__groups_call c = { out, g, { 0, 0, 0 }, w, residual, rows, cols, over };
    arm_base__zzprivate_groups_lay(&c, &g, x, g.count, cols);
    arm_base__zzpackage_run_every(arm_base__zzpackage_blocks_for(rows), arm_base__zzprivate_groups_sum, &c);
}
/* The weighted sum over `length` inputs (NN-238, the shared down over a chunk's rows), a door a width: each input through
 *   the one-input door above, as `x86_avx2`'s — `out`, `values`, `weight` and `residual` each `k` strides on (in halves), a
 *   `weight_stride` 0 one weight for all; input `k` that door's bytes, as nn's contract asks, and `length` inputs the cost
 *   of `length` one-input calls. One body answers both widths' doors: the one-input door reads each group's width from the
 *   groups. */
static void arm_base__zzpackage_grouped_sum_inputs(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                   uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                   const uint16_t* residual, uint64_t residual_stride, uint64_t rows, uint64_t columns,
                                                   uint64_t length, unsigned int* overflowed) {
    for (uint64_t k = 0u; k < length; ++k)
        nn_arm_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out + k * out_stride, gate, values + k * values_stride,
                                                                             weight + k * weight_stride, residual + k * residual_stride,
                                                                             rows, columns, overflowed);
}
static void nn_arm_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                          const uint16_t* values, uint64_t values_stride,
                                                                          const uint16_t* weight, uint64_t weight_stride,
                                                                          const uint16_t* residual, uint64_t residual_stride,
                                                                          uint64_t rows, uint64_t columns, uint64_t length,
                                                                          unsigned int* overflowed) {
    arm_base__zzpackage_grouped_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual, residual_stride,
                                           rows, columns, length, overflowed);
}
static void nn_arm_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                          const uint16_t* values, uint64_t values_stride,
                                                                          const uint16_t* weight, uint64_t weight_stride,
                                                                          const uint16_t* residual, uint64_t residual_stride,
                                                                          uint64_t rows, uint64_t columns, uint64_t length,
                                                                          unsigned int* overflowed) {
    arm_base__zzpackage_grouped_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual, residual_stride,
                                           rows, columns, length, overflowed);
}

/* ── ⭐⭐ THE EXPERT-MAJOR GEMM — `nn__expert__rows`, `nn__expert__rows_sum`, `nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16`: a prompt's routed experts ──────────
 * nn's definitions (`kernels.cuh`), `x86_avx2`'s body in NEON, each answer the exact GEMV's bytes (NN-290's order, ▶ above).
 * A pool block takes a run of a matrix's rows and decodes them three at a time into floats in its loads' order (▶
 * `arm_base__zzprivate_decode_ruled`) in its thread's scratch; each pair's `x` was laid in the same order once for the call.
 * The three rows meet four pairs at a time, a partial vector at a time: for partial vector p, the loads p, p + 16, … of
 * each row and pair, their columns in order — the GEMV's chains — twelve sums in flight, a load of a row serving four
 * products and a load of a pair's `x` three; then each (row, pair)'s 16 partial vectors through the GEMV's tree. One block
 * owns a row for every pair, so the sums need no lock. The pairs go in blocks whose `x` fits half the L2, each through
 * every row of the run before the next. 4, 8 and 16 bits (16 the routers': a code is the weight, no scale), whole runs of
 * 32 columns up to 32,768; anything else is the generic door. */
#define ARM_BASE__ZZPRIVATE_GEMM_COLS 32768u
#define ARM_BASE__ZZPRIVATE_TILE_ROWS 3u

typedef struct arm_base__rows_call {
    uint16_t* out; float* acc; const uint8_t* weights; const uint8_t* luts; const float* xf; const uint32_t* rows;
    const uint16_t* w; uint64_t count, d, out_rows, cols; unsigned int* over;
    nn__expert_groups g; uint64_t total;   /* several matrices: `g`, and all their rows */
    uint64_t xf_at[NN__EXPERT_GROUPS__MAX]; /* where each group's widened pairs begin in `xf` */
} arm_base__rows_call;

/* The L2 a core reports, 512 KiB where it reports none — read once. */
static uint64_t arm_base__zzpackage_l2 = 512u * 1024u;
static sys_os__once arm_base__zzprivate_l2_once = SYS_OS__ONCE_INIT;
static void arm_base__zzprivate_l2_read(void) {
    const long l2 = sys_os__cpu__l2_bytes();
    if (l2 > 0) arm_base__zzpackage_l2 = (uint64_t)l2;
}
/* How many pairs a block of them holds: their `x` half the L2, four at least, in fours. */
static inline uint64_t arm_base__zzprivate_pair_block(uint64_t cols) {
    const uint64_t fit = arm_base__zzpackage_l2 / 2u / (cols * 4u);
    return fit < 4u ? 4u : fit - fit % 4u;
}
/* A pool thread's room for `n` decoded floats, grown as needed; none when it cannot be had. */
static inline float* arm_base__zzprivate_rows_room(uint64_t n) {
    if (n <= arm_base__zzprivate_w_room) return arm_base__zzprivate_wf;
    sys_os__once__run(&arm_base__zzprivate_scratch_once, arm_base__zzprivate_scratch_key_make);
    sys_os__key__set(arm_base__zzprivate_scratch_key, (void*)1);
    sys_os__memory__aligned_free(arm_base__zzprivate_wf);
    arm_base__zzprivate_wf = (float*)sys_os__memory__aligned(64, ((n * 4u + 63u) / 64u) * 64u);
    arm_base__zzprivate_w_room = arm_base__zzprivate_wf ? n : 0u;
    return arm_base__zzprivate_wf;
}
/* A matrix row decoded into `wf`, `cols` floats in column order — fastGEMMfloat's slices (▶ fast.cuh). */
static inline void arm_base__zzpackage_decode_row(uint64_t d, const uint8_t* row, uint64_t cols, float* wf, arm_base__tables4 t) {
    if (d == 16u) {
        const uint16_t* h = (const uint16_t*)(const void*)row;
        for (uint64_t k = 0; k < cols; k += 8u) {
            const float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(h + k));
            vst1q_f32(wf + k, vcvt_f32_f16(vget_low_f16(v)));
            vst1q_f32(wf + k + 4u, vcvt_high_f32_f16(v));
        }
    } else if (d == 4u) {
        const uint8x16_t fifteen = vdupq_n_u8(15u);
        for (uint64_t k = 0; k < cols; k += 32u) {
            const uint8x16_t v = vld1q_u8(row + k / 2u);
            const uint8x16_t lo = vandq_u8(v, fifteen), hi = vshrq_n_u8(v, 4);
            const uint8x16_t i0 = vzip1q_u8(lo, hi), i1 = vzip2q_u8(lo, hi);
            const uint8x16_t bl0 = vqtbl1q_u8(t.lo, i0), bh0 = vqtbl1q_u8(t.hi, i0);
            const uint8x16_t bl1 = vqtbl1q_u8(t.lo, i1), bh1 = vqtbl1q_u8(t.hi, i1);
            const float16x8_t h0 = vreinterpretq_f16_u8(vzip1q_u8(bl0, bh0)), h1 = vreinterpretq_f16_u8(vzip2q_u8(bl0, bh0));
            const float16x8_t h2 = vreinterpretq_f16_u8(vzip1q_u8(bl1, bh1)), h3 = vreinterpretq_f16_u8(vzip2q_u8(bl1, bh1));
            vst1q_f32(wf + k,       vcvt_f32_f16(vget_low_f16(h0))); vst1q_f32(wf + k + 4u,  vcvt_high_f32_f16(h0));
            vst1q_f32(wf + k + 8u,  vcvt_f32_f16(vget_low_f16(h1))); vst1q_f32(wf + k + 12u, vcvt_high_f32_f16(h1));
            vst1q_f32(wf + k + 16u, vcvt_f32_f16(vget_low_f16(h2))); vst1q_f32(wf + k + 20u, vcvt_high_f32_f16(h2));
            vst1q_f32(wf + k + 24u, vcvt_f32_f16(vget_low_f16(h3))); vst1q_f32(wf + k + 28u, vcvt_high_f32_f16(h3));
        }
    } else {
        const float* lev = arm_base__zzprivate_levels8;
        for (uint64_t k = 0; k < cols; ++k) wf[k] = lev[row[k]];
    }
}
/* A row decoded into `wf` for the ruled tile: its levels as floats in its loads' order — load n's column i, its 4 units
 *   side by side, at `(n · k + i) · 4` floats, `k = 32 / d` — as the GEMV meets them. */
static inline void arm_base__zzprivate_decode_ruled(uint64_t d, const uint8_t* row, uint64_t cols, float* wf, const arm_base__ruled_tables* t) {
    const uint64_t loads = cols * d / 128u;
    float32x4_t w[8];
    if (d == 4u) {
        for (uint64_t n = 0; n < loads; ++n) {
            arm_base__zzprivate_columns4(row + 16u * n, t, w);
            for (uint32_t i = 0; i < 8u; ++i) vst1q_f32(wf + 32u * n + 4u * i, w[i]);
        }
    } else if (d == 8u) {
        for (uint64_t n = 0; n < loads; ++n) {
            arm_base__zzprivate_columns8(row + 16u * n, t, w);
            for (uint32_t i = 0; i < 4u; ++i) vst1q_f32(wf + 16u * n + 4u * i, w[i]);
        }
    } else {
        for (uint64_t n = 0; n < loads; n += 2u) {
            arm_base__zzprivate_columns16(row + 16u * n, w);
            for (uint32_t i = 0; i < 4u; ++i) vst1q_f32(wf + 8u * n + 4u * i, w[i]);
        }
    }
}
/* `NR` decoded rows against `N` pairs' laid `x`, a partial vector at a time (▶ above): `v[a][q]` row `a`'s dot with pair
 * `q`, `per` floats a load. Called with literal `NR` and `N` and always inlined, so each call's sums stay in registers. */
static inline ARM_BASE__ZZPRIVATE_INLINED void arm_base__zzprivate_tile(const float* const* w, uint64_t NR, const float* const* xq,
                                                                           uint64_t N, uint64_t loads, uint64_t per, float v[3][4]) {
    float32x4_t keep[ARM_BASE__ZZPRIVATE_PV][3][4];
    for (uint64_t p = 0; p < ARM_BASE__ZZPRIVATE_PV; ++p) {
        float32x4_t s[3][4];
        for (uint64_t a = 0; a < NR; ++a) for (uint64_t q = 0; q < N; ++q) s[a][q] = vdupq_n_f32(0.0f);
        for (uint64_t n = p; n < loads; n += ARM_BASE__ZZPRIVATE_PV)
            for (uint64_t f = n * per; f < (n + 1u) * per; f += 4u) {
                float32x4_t wv[3];
                for (uint64_t a = 0; a < NR; ++a) wv[a] = vld1q_f32(w[a] + f);
                for (uint64_t q = 0; q < N; ++q) {
                    const float32x4_t x = vld1q_f32(xq[q] + f);
                    for (uint64_t a = 0; a < NR; ++a) s[a][q] = vfmaq_f32(s[a][q], wv[a], x);
                }
            }
        for (uint64_t a = 0; a < NR; ++a) for (uint64_t q = 0; q < N; ++q) keep[p][a][q] = s[a][q];
    }
    for (uint64_t a = 0; a < NR; ++a)
        for (uint64_t q = 0; q < N; ++q) {
            float32x4_t acc[ARM_BASE__ZZPRIVATE_PV];
            for (uint64_t p = 0; p < ARM_BASE__ZZPRIVATE_PV; ++p) acc[p] = keep[p][a][q];
            v[a][q] = arm_base__zzpackage_tree(acc);
        }
}
static inline void arm_base__zzprivate_tile_any(const float* const* w, uint64_t nr, const float* const* xq, uint64_t n, uint64_t loads,
                                                uint64_t per, float v[3][4]) {
#define ARM_BASE__ZZPRIVATE_TILE_N(NR)                                                                                       \
    switch (n) {                                                                                                             \
    case 4u: arm_base__zzprivate_tile(w, NR, xq, 4u, loads, per, v); break;                                                  \
    case 3u: arm_base__zzprivate_tile(w, NR, xq, 3u, loads, per, v); break;                                                  \
    case 2u: arm_base__zzprivate_tile(w, NR, xq, 2u, loads, per, v); break;                                                  \
    default: arm_base__zzprivate_tile(w, NR, xq, 1u, loads, per, v); break;                                                  \
    }
    if (nr == 3u)      { ARM_BASE__ZZPRIVATE_TILE_N(3u) }
    else if (nr == 2u) { ARM_BASE__ZZPRIVATE_TILE_N(2u) }
    else               { ARM_BASE__ZZPRIVATE_TILE_N(1u) }
#undef ARM_BASE__ZZPRIVATE_TILE_N
}
static inline float arm_base__zzpackage_gemm_scale(const uint8_t* luts, uint64_t d, uint64_t r) {
    return d == 16u ? 1.0f : arm_base__zzpackage_row_scale(luts, r);
}
/* A pair's product with a row, weighted into the running sum or rounded into `out` — nn's last step. */
static inline void arm_base__zzprivate_put(float v, const uint32_t* rows, const uint16_t* w, uint64_t j, uint64_t out_rows, uint64_t r,
                                           uint16_t* out, float* acc, unsigned int* over) {
    const uint64_t at = (uint64_t)rows[2u * j + 1u] * out_rows + r;
    if (out) out[at] = nn_base__half__from_float(v, over);
    else acc[at] += v * nn__silicon__half_to_float(w[rows[2u * j]]);
}
/* Rows `r0 .. r1` of one matrix against its `count` pairs (pair `j`'s `x` laid at `xl + j·cols`): the pairs a block at a
 * time, the rows three at a time — or, with no room for their floats, each (row, pair) the GEMV's dot from the codes. */
static inline void arm_base__zzprivate_matrix_rows(uint64_t d, const uint8_t* codes, const uint8_t* luts, const float* xl,
                                                   const uint32_t* rows, const uint16_t* w, uint64_t count, uint64_t cols,
                                                   uint64_t out_rows, uint64_t r0, uint64_t r1, uint16_t* out, float* acc,
                                                   unsigned int* over, const arm_base__ruled_tables* t) {
    const uint64_t row_bytes = cols * d / 8u, block = arm_base__zzprivate_pair_block(cols), loads = cols * d / 128u, per = 128u / d;
    float* room = count != 0u ? arm_base__zzprivate_rows_room(ARM_BASE__ZZPRIVATE_TILE_ROWS * cols) : 0;
    if (!room) {
        for (uint64_t r = r0; r < r1; ++r) {
            const uint8_t* row = codes + r * row_bytes;
            const float scale = arm_base__zzpackage_gemm_scale(luts, d, r);
            for (uint64_t j = 0; j < count; ++j)
                arm_base__zzprivate_put(nn_base__float__multiply(arm_base__zzpackage_ruled_dot(d, row, xl + j * cols, cols, t), scale),
                                        rows, w, j, out_rows, r, out, acc, over);
        }
        return;
    }
    for (uint64_t j0 = 0; j0 < count; j0 += block) {
        const uint64_t m = count - j0 < block ? count - j0 : block;
        for (uint64_t r = r0; r < r1; r += ARM_BASE__ZZPRIVATE_TILE_ROWS) {
            const uint64_t nr = r1 - r < ARM_BASE__ZZPRIVATE_TILE_ROWS ? r1 - r : ARM_BASE__ZZPRIVATE_TILE_ROWS;
            const float* wf[3] = { room, room, room };
            float scale[3] = { 0.0f, 0.0f, 0.0f };
            for (uint64_t a = 0; a < nr; ++a) {
                arm_base__zzprivate_decode_ruled(d, codes + (r + a) * row_bytes, cols, room + a * cols, t);
                wf[a] = room + a * cols;
                scale[a] = arm_base__zzpackage_gemm_scale(luts, d, r + a);
            }
            for (uint64_t j = j0; j < j0 + m; j += 4u) {
                const uint64_t n = j0 + m - j < 4u ? j0 + m - j : 4u;
                const float* xq[4] = { xl + j * cols, xl + (j + (n > 1u ? 1u : 0u)) * cols, xl + (j + (n > 2u ? 2u : 0u)) * cols,
                                       xl + (j + (n > 3u ? 3u : 0u)) * cols };
                float v[3][4];
                arm_base__zzprivate_tile_any(wf, nr, xq, n, loads, per, v);
                for (uint64_t a = 0; a < nr; ++a)
                    for (uint64_t q = 0; q < n; ++q)
                        arm_base__zzprivate_put(nn_base__float__multiply(v[a][q], scale[a]), rows, w, j + q, out_rows, r + a, out, acc, over);
            }
        }
    }
}
static void arm_base__zzprivate_expert_rows(void* a) {
    const arm_base__rows_call* c = (const arm_base__rows_call*)a;
    const arm_base__ruled_tables t = arm_base__zzpackage_ruled;
    uint64_t r0, r1; arm_base__zzpackage_rows(c->out_rows, &r0, &r1);
    if (r0 < r1)
        arm_base__zzprivate_matrix_rows(c->d, c->weights, c->luts, c->xf, c->rows, c->w, c->count, c->cols, c->out_rows, r0, r1,
                                        c->out, c->acc, c->over, &t);
}
/* The block's share of every group's rows, laid end to end: each group's part of it at once. */
static void arm_base__zzprivate_expert_groups(void* a) {
    const arm_base__rows_call* c = (const arm_base__rows_call*)a;
    const arm_base__ruled_tables t = arm_base__zzpackage_ruled;
    uint64_t t0, t1; arm_base__zzpackage_rows(c->total, &t0, &t1);
    uint64_t i = 0u, base = 0u;
    while (t0 < t1) {
        while (t0 >= base + c->g.out_rows[i]) { base += c->g.out_rows[i]; ++i; }
        const uint64_t end = base + c->g.out_rows[i] < t1 ? base + c->g.out_rows[i] : t1;
        arm_base__zzprivate_matrix_rows(c->g.d[i], (const uint8_t*)(uintptr_t)c->g.codes[i], (const uint8_t*)(uintptr_t)c->g.luts[i],
                                        c->xf + c->xf_at[i], c->rows + 2u * c->g.pairs_at[i], 0, c->g.pairs[i], c->cols,
                                        c->g.out_rows[i], t0 - base, end - base, c->out + c->g.out_at[i], 0, c->over, &t);
        t0 = end;
    }
}
/* Pairs' `x` rows laid for a `d`-bit matrix, pair `j` at `xl + j·cols`. */
static inline void arm_base__zzprivate_lay_pairs(float* xl, const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t cols, uint64_t d) {
    for (uint64_t j = 0; j < count; ++j) arm_base__zzpackage_lay(x + (uint64_t)rows[2u * j] * cols, xl + j * cols, cols, d);
}
static inline bool arm_base__zzpackage_gemm_fit(uint64_t d, uint64_t cols) {
    return (d == 4u || d == 8u || d == 16u) && arm_base__zzpackage_ruled_fits(d) && cols != 0u && cols % 32u == 0u
        && cols <= ARM_BASE__ZZPRIVATE_GEMM_COLS;
}
static inline void arm_base__zzpackage_gemm_ready(void) {
    sys_os__once__run(&arm_base__zzpackage_levels8_once, arm_base__zzpackage_levels8_make);
    sys_os__once__run(&arm_base__zzprivate_l2_once, arm_base__zzprivate_l2_read);
    (void)arm_base__zzpackage_start();
}
static void nn_arm_base__expert__rows(uint16_t* out, const uint8_t* weights, uint64_t w_room, const uint8_t* luts, uint64_t l_room,
                                           const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t d, uint64_t out_rows,
                                           uint64_t cols, unsigned int* over) {
    const uint64_t row_bytes = cols * d / 8u;
    if (!arm_base__zzpackage_gemm_fit(d, cols) || count == 0u || out_rows > w_room / row_bytes || (d != 16u && out_rows > l_room / 2u)
     || !arm_base__zzpackage_x_room_for(count * cols)) {
        nn_base__expert__rows(out, weights, w_room, luts, l_room, x, rows, count, d, out_rows, cols, over); return;
    }
    arm_base__zzpackage_gemm_ready();
    arm_base__zzprivate_lay_pairs(arm_base__zzpackage_xf, x, rows, count, cols, d);
    arm_base__rows_call c = {};
    c.out = out; c.weights = weights; c.luts = luts; c.xf = arm_base__zzpackage_xf; c.rows = rows;
    c.count = count; c.d = d; c.out_rows = out_rows; c.cols = cols; c.over = over;
    arm_base__zzpackage_run(arm_base__zzpackage_blocks_for(out_rows), arm_base__zzprivate_expert_rows, &c);
}
static void nn_arm_base__expert__rows_sum(float* acc, const uint8_t* weights, uint64_t w_room, const uint8_t* luts, uint64_t l_room,
                                               const uint16_t* x, const uint32_t* rows, const uint16_t* w, uint64_t count, uint64_t d,
                                               uint64_t out_rows, uint64_t cols) {
    const uint64_t row_bytes = cols * d / 8u;
    if (!arm_base__zzpackage_gemm_fit(d, cols) || count == 0u || out_rows > w_room / row_bytes || (d != 16u && out_rows > l_room / 2u)
     || !arm_base__zzpackage_x_room_for(count * cols)) {
        nn_base__expert__rows_sum(acc, weights, w_room, luts, l_room, x, rows, w, count, d, out_rows, cols); return;
    }
    arm_base__zzpackage_gemm_ready();
    arm_base__zzprivate_lay_pairs(arm_base__zzpackage_xf, x, rows, count, cols, d);
    arm_base__rows_call c = {};
    c.acc = acc; c.weights = weights; c.luts = luts; c.xf = arm_base__zzpackage_xf; c.rows = rows; c.w = w;
    c.count = count; c.d = d; c.out_rows = out_rows; c.cols = cols;
    arm_base__zzpackage_run(arm_base__zzpackage_blocks_for(out_rows), arm_base__zzprivate_expert_rows, &c);
}
static void nn_arm_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(uint16_t* out, nn__expert_groups g, const uint16_t* x, const uint32_t* rows, uint64_t cols,
                                             unsigned int* over) {
    bool fit = g.count != 0u && g.count <= NN__EXPERT_GROUPS__MAX;
    uint64_t total = 0u, pairs = 0u;
    for (uint64_t i = 0u; fit && i < g.count; ++i) {
        fit = arm_base__zzpackage_gemm_fit(g.d[i], cols) && g.out_rows[i] != 0u;
        total += g.out_rows[i]; pairs += g.pairs[i];
    }
    if (!fit || !arm_base__zzpackage_x_room_for(pairs * cols)) { nn_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(out, g, x, rows, cols, over); return; }
    arm_base__zzpackage_gemm_ready();
    arm_base__rows_call c = {};
    uint64_t placed = 0u;
    for (uint64_t i = 0u; i < g.count; ++i) {
        c.xf_at[i] = placed * cols;
        arm_base__zzprivate_lay_pairs(arm_base__zzpackage_xf + placed * cols, x, rows + 2u * g.pairs_at[i], g.pairs[i], cols, g.d[i]);
        placed += g.pairs[i];
    }
    c.out = out; c.xf = arm_base__zzpackage_xf; c.rows = rows; c.cols = cols; c.over = over; c.g = g; c.total = total;
    arm_base__zzpackage_run(arm_base__zzpackage_blocks_for(total), arm_base__zzprivate_expert_groups, &c);
}

/* ── THE GEMV IN INTEGERS — `nn__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16` ───────────────────────────────────────
 * nn's int8 gemv (`kernels.cuh`): `x` quantised in blocks of 32 by nn's own (`nn_base__turboquant__quantise`), once a call,
 * the 4-bit codes as their int8 levels (`tbl`), a block's 32 products through two `sdot`s, its exact integer sum, and nn's
 * float steps as nn writes them, a block after another, the row's scale and 1/127 last: nn's bytes. 4 bits, and 8 (a
 * head): its 256 levels through four 64-entry tables, `tbl` then three `tbx`; anything else is the generic door. */
/* The 4-bit levels as int8, for `tbl`. */
static inline int8x16_t arm_base__int8_levels(void) { return vld1q_s8(nn_base__turboquant__levels_int8(4u)); }
/* Thirty-two columns of a row's codes as their int8 levels — columns 0..15 into `a`, 16..31 into `b`. */
static inline void arm_base__int8_levels32(const uint8_t* codes, int8x16_t t8, int8x16_t* a, int8x16_t* b) {
    const uint8x16_t v = vld1q_u8(codes);
    const uint8x16_t lo = vandq_u8(v, vdupq_n_u8(15u)), hi = vshrq_n_u8(v, 4);
    *a = vqtbl1q_s8(t8, vzip1q_u8(lo, hi));
    *b = vqtbl1q_s8(t8, vzip2q_u8(lo, hi));
}
/* The call's quantised `x` and its scales, a calling thread's, grown as needed (freed with the widened `x`). */
static inline bool arm_base__zzpackage_q_room_for(uint64_t values) {
    if (values <= arm_base__zzprivate_q_room) return true;
    sys_os__once__run(&arm_base__zzprivate_scratch_once, arm_base__zzprivate_scratch_key_make);
    sys_os__key__set(arm_base__zzprivate_scratch_key, (void*)1);
    sys_os__memory__aligned_free(arm_base__zzpackage_xq); sys_os__memory__aligned_free(arm_base__zzpackage_xs);
    arm_base__zzpackage_xq = (int8_t*)sys_os__memory__aligned(64, ((values + 63u) / 64u) * 64u);
    arm_base__zzpackage_xs = (float*)sys_os__memory__aligned(64, ((values / 32u * 4u + 64u) / 64u) * 64u);   /* a scale a 32 */
    arm_base__zzprivate_q_room = arm_base__zzpackage_xq && arm_base__zzpackage_xs ? values : 0u;
    return arm_base__zzprivate_q_room != 0u;
}
typedef struct arm_base__gemv_i8_call {
    uint16_t* out; const uint8_t* weights; const uint8_t* luts; const int8_t* xq; const float* xs;
    uint64_t rows, cols; unsigned int* over;
} arm_base__gemv_i8_call;
/* A row of 4-bit codes against the quantised `x`: nn's sum over its blocks. */
static inline float arm_base__zzprivate_dot_i8_4(const uint8_t* row, const int8_t* xq, const float* xs, uint64_t cols, int8x16_t t8) {
    float part = 0.0f;
    for (uint64_t k = 0; k < cols; k += 32u) {
        int8x16_t a, b;
        arm_base__int8_levels32(row + k / 2u, t8, &a, &b);
        const int32x4_t s = vdotq_s32(vdotq_s32(vdupq_n_s32(0), a, vld1q_s8(xq + k)), b, vld1q_s8(xq + k + 16u));
        part += (float)vaddvq_s32(s) * xs[k / 32u];
    }
    return part;
}
/* The 8-bit levels as int8: four tables of 64 levels, for `tbl` and `tbx`, and whether they are their mirror — a code
 * past 127 the negative of code 255 - c's, as nn's generated levels are; the table is checked, not assumed. */
typedef struct arm_base__int8_tables8 { int8x16x4_t t[4]; bool mirrored; } arm_base__int8_tables8;
static inline arm_base__int8_tables8 arm_base__int8_levels8(void) {
    const int8_t* lev = nn_base__turboquant__levels_int8(8u);
    arm_base__int8_tables8 t;
    for (int q = 0; q < 4; ++q) t.t[q] = vld1q_s8_x4(lev + 64 * q);
    t.mirrored = true;
    for (int c = 0; c < 256; ++c) if (lev[c] != -lev[255 - c]) t.mirrored = false;
    return t;
}
/* Sixteen 8-bit codes as their int8 levels from the mirror: a code past 127 read as 255 - c (its bits flipped) from the
 * first two tables, and its level negated — two lookups, not four. */
static inline int8x16_t arm_base__int8_levels16_8m(uint8x16_t c, const arm_base__int8_tables8* t) {
    const int8x16_t s = vshrq_n_s8(vreinterpretq_s8_u8(c), 7);                       /* all ones past 127 */
    const uint8x16_t i = veorq_u8(c, vreinterpretq_u8_s8(s));
    const int8x16_t w = vqtbx4q_s8(vqtbl4q_s8(t->t[0], i), t->t[1], vsubq_u8(i, vdupq_n_u8(64u)));
    return vsubq_s8(veorq_s8(w, s), s);                                                /* negated where s */
}
/* Sixteen 8-bit codes as their int8 levels: a code below 64 from the first table, and each later table, its index 64 less,
 * fills the lanes whose code falls in it (`tbx` keeps a lane whose index is past its table). */
static inline int8x16_t arm_base__int8_levels16_8(uint8x16_t c, const arm_base__int8_tables8* t) {
    const uint8x16_t step = vdupq_n_u8(64u);
    int8x16_t w = vqtbl4q_s8(t->t[0], c);
    c = vsubq_u8(c, step); w = vqtbx4q_s8(w, t->t[1], c);
    c = vsubq_u8(c, step); w = vqtbx4q_s8(w, t->t[2], c);
    c = vsubq_u8(c, step); w = vqtbx4q_s8(w, t->t[3], c);
    return w;
}
/* A row of 8-bit codes, a code a byte, against the quantised `x`: nn's sum over its blocks — the levels from the mirror
 * when the table is one, else from all four tables. */
static inline float arm_base__zzprivate_dot_i8_8m(const uint8_t* row, const int8_t* xq, const float* xs, uint64_t cols,
                                                  const arm_base__int8_tables8* t) {
    float part = 0.0f;
    for (uint64_t k = 0; k < cols; k += 32u) {
        const int8x16_t a = arm_base__int8_levels16_8m(vld1q_u8(row + k), t);
        const int8x16_t b = arm_base__int8_levels16_8m(vld1q_u8(row + k + 16u), t);
        const int32x4_t s = vdotq_s32(vdotq_s32(vdupq_n_s32(0), a, vld1q_s8(xq + k)), b, vld1q_s8(xq + k + 16u));
        part += (float)vaddvq_s32(s) * xs[k / 32u];
    }
    return part;
}
static inline float arm_base__zzprivate_dot_i8_8(const uint8_t* row, const int8_t* xq, const float* xs, uint64_t cols,
                                                 const arm_base__int8_tables8* t) {
    if (t->mirrored) return arm_base__zzprivate_dot_i8_8m(row, xq, xs, cols, t);
    float part = 0.0f;
    for (uint64_t k = 0; k < cols; k += 32u) {
        const int8x16_t a = arm_base__int8_levels16_8(vld1q_u8(row + k), t);
        const int8x16_t b = arm_base__int8_levels16_8(vld1q_u8(row + k + 16u), t);
        const int32x4_t s = vdotq_s32(vdotq_s32(vdupq_n_s32(0), a, vld1q_s8(xq + k)), b, vld1q_s8(xq + k + 16u));
        part += (float)vaddvq_s32(s) * xs[k / 32u];
    }
    return part;
}
/* `n` halves of `x` quantised into the call's scratch a block of 32 at a time, as nn's int8 gemv says. */
static inline bool arm_base__zzprivate_quantise_x32(const uint16_t* x, uint64_t n) {
    if (!arm_base__zzpackage_q_room_for(n)) return false;
    for (uint64_t b = 0; b < n / 32u; ++b)
        arm_base__zzpackage_xs[b] = nn_base__turboquant__quantise(x, b * 32u, (uint32_t*)(void*)(arm_base__zzpackage_xq + b * 32u));
    return true;
}
static void arm_base__zzprivate_rows_i8_4(void* a) {
    const arm_base__gemv_i8_call* c = (const arm_base__gemv_i8_call*)a;
    const int8x16_t t8 = arm_base__int8_levels();
    uint64_t r0, r1; arm_base__zzpackage_rows(c->rows, &r0, &r1);
    for (uint64_t r = r0; r < r1; ++r) {
        const float part = arm_base__zzprivate_dot_i8_4(c->weights + r * (c->cols / 2u), c->xq, c->xs, c->cols, t8);
        c->out[r] = nn_base__half__from_float(part * arm_base__zzpackage_row_scale(c->luts, r) / 127.0f, c->over);
    }
}
static void arm_base__zzprivate_rows_i8_8(void* a) {
    const arm_base__gemv_i8_call* c = (const arm_base__gemv_i8_call*)a;
    const arm_base__int8_tables8 t = arm_base__int8_levels8();
    uint64_t r0, r1; arm_base__zzpackage_rows(c->rows, &r0, &r1);
    for (uint64_t r = r0; r < r1; ++r) {
        const float part = arm_base__zzprivate_dot_i8_8(c->weights + r * c->cols, c->xq, c->xs, c->cols, &t);
        c->out[r] = nn_base__half__from_float(part * arm_base__zzpackage_row_scale(c->luts, r) / 127.0f, c->over);
    }
}
static void nn_arm_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t w_room, const uint8_t* luts,
                                                    uint64_t l_room, const uint16_t* x, uint64_t d, uint64_t rows, uint64_t cols,
                                                    unsigned int* over) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(d, cols);
    const bool fits = (d == 4u || d == 8u) && cols % 32u == 0u && row_bytes != 0u && rows <= w_room / row_bytes
                   && rows <= l_room / 2u;
    if (fits) (void)arm_base__zzpackage_start();
    if (!fits || !arm_base__zzprivate_quantise_x32(x, cols)) {
        nn_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(out, weights, w_room, luts, l_room, x, d, rows, cols, over); return;
    }
    arm_base__gemv_i8_call c = {};
    c.out = out; c.weights = weights; c.luts = luts; c.xq = arm_base__zzpackage_xq; c.xs = arm_base__zzpackage_xs;
    c.rows = rows; c.cols = cols; c.over = over;
    arm_base__zzpackage_run_every(arm_base__zzpackage_blocks_for(rows), d == 8u ? arm_base__zzprivate_rows_i8_8 : arm_base__zzprivate_rows_i8_4,
                            &c);
}

/* ── THE ROTATIONS — `nn__vector__hadamard_rotate`, `nn__matrix__hadamard_ladder`, `nn__vector__hadamard_blocks`: a butterfly a block, in floats ──────
 * nn's definitions (`kernels.cuh`); its generic body sums each output directly over its block, `b` terms an output — on
 * the GB10 37% of the 4B's launch time on the Arm cores alone and 44% of the 35B's experts there (`MEASURED`, the launch
 * profile, measurements/2026-11-09_arm_base_gb10.md ④). Here `x86_avx2`'s bodies in NEON: a pool block takes a block, its
 * halves (by the signs) widened to floats, the butterfly's stages `x + y`, `x − y` in floats — the first two a value at a
 * time, the rest four lanes at a time, the same arithmetic — and each output rounded to a half once; the order of the
 * float sums is the butterfly's, not the generic body's, so within the bench's bounds of it. */
static inline void arm_base__zzprivate_butterfly(float* v, uint32_t B) {
    uint32_t h = 1u;
    for (; h < 4u && h < B; h <<= 1)
        for (uint32_t i = 0u; i < B; i += 2u * h)
            for (uint32_t j = i; j < i + h; ++j) { const float x = v[j], y = v[j + h]; v[j] = x + y; v[j + h] = x - y; }
    for (; h < B; h <<= 1)
        for (uint32_t i = 0u; i < B; i += 2u * h)
            for (uint32_t j = i; j < i + h; j += 4u) {
                const float32x4_t x = vld1q_f32(v + j), y = vld1q_f32(v + j + h);
                vst1q_f32(v + j, vaddq_f32(x, y)); vst1q_f32(v + j + h, vsubq_f32(x, y));
            }
}
typedef struct arm_base__rotate_call {
    uint16_t* out; const uint16_t* in; const uint16_t* sign; unsigned int* over;
    uint64_t whole, n;             /* the whole 512-blocks' halves, and every half */
} arm_base__rotate_call;
/* Pool block `b`'s place and size: the whole 512-blocks first, then nn's tail — a 256-block where 256 or more are left,
 * then a 128-block (▶ nn's `nn_base__vector__hadamard_rotate_body`). */
static inline void arm_base__zzprivate_rotate_block(const arm_base__rotate_call* c, uint64_t b, uint64_t* at, uint32_t* size) {
    const uint64_t whole_blocks = c->whole / 512u, rest = c->n - c->whole;
    if (b < whole_blocks) { *at = b * 512u; *size = 512u; return; }
    if (b == whole_blocks && rest >= 256u) { *at = c->whole; *size = 256u; return; }
    *at = c->whole + (rest >= 256u ? 256u : 0u); *size = 128u;
}
/* Block `b` of row `row` (rows of `n`, one after another): its butterfly in floats, rounded once. */
static inline void arm_base__zzprivate_rotate_one(const arm_base__rotate_call* c, uint64_t b, uint64_t row) {
    uint64_t at = 0u; uint32_t B = 512u;
    arm_base__zzprivate_rotate_block(c, b, &at, &B);
    at += row * c->n;
    float v[512] __attribute__((aligned(16)));
    for (uint32_t i = 0u; i < B; ++i) v[i] = nn__silicon__half_to_float(c->in[at + i]) * nn__silicon__half_to_float(c->sign[i]);
    arm_base__zzprivate_butterfly(v, B);
    const float inv = 1.0f / sqrtf((float)B);
    for (uint32_t i = 0u; i < B; ++i) c->out[at + i] = nn_base__half__from_float(v[i] * inv, c->over);
}
static void arm_base__zzprivate_rotate(void* a) {
    arm_base__zzprivate_rotate_one((const arm_base__rotate_call*)a, (uint64_t)nn__silicon__block(), 0u);
}
/* The pool blocks one row of `n` takes: its whole 512-blocks, then nn's 256 and 128 tail. */
static inline uint64_t arm_base__zzprivate_rotate_blocks(uint64_t n) {
    const uint64_t rest = n % 512u;
    return n / 512u + (rest >= 256u ? 1u : 0u) + (rest % 256u == 128u ? 1u : 0u);
}
/* Whole 512-blocks and nn's 256 and 128 tail, `out` apart from `in`; anything else is the generic door. */
static void nn_arm_base__vector__hadamard_rotate(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t n, unsigned int* over) {
    const bool apart = out + n <= in || in + n <= out;
    if (n < 512u || n % 128u != 0u || !apart) { nn_base__vector__hadamard_rotate(out, in, sign, n, over); return; }
    (void)arm_base__zzpackage_start();
    arm_base__rotate_call c = { out, in, sign, over, n / 512u * 512u, n };
    arm_base__zzpackage_run((uint32_t)arm_base__zzprivate_rotate_blocks(n), arm_base__zzprivate_rotate, &c);
}
/* Rows of `cols`, each in nn's ladder, every row's blocks one launch — a row the bytes `nn__vector__hadamard_rotate` gives it alone.
 * Rows of 128 or wider and whole 128s, `out` apart from `in`; anything else is the generic door. */
typedef struct arm_base__ladder_call {
    arm_base__rotate_call row;     /* one row's: `n` its width */
    uint64_t per_row;              /* the pool blocks a row takes */
} arm_base__ladder_call;
static void arm_base__zzprivate_ladder(void* a) {
    const arm_base__ladder_call* c = (const arm_base__ladder_call*)a;
    const uint64_t b = (uint64_t)nn__silicon__block();
    arm_base__zzprivate_rotate_one(&c->row, b % c->per_row, b / c->per_row);
}
static void nn_arm_base__matrix__hadamard_ladder(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t cols,
                                                   uint64_t rows, unsigned int* over) {
    const uint64_t n = cols * rows;
    const bool apart = out + n <= in || in + n <= out;
    const uint64_t per_row = cols >= 128u && cols % 128u == 0u ? arm_base__zzprivate_rotate_blocks(cols) : 0u;
    if (per_row == 0u || rows == 0u || !apart || per_row * rows > 0xFFFFFFFFull) {
        nn_base__matrix__hadamard_ladder(out, in, sign, cols, rows, over);
        return;
    }
    (void)arm_base__zzpackage_start();
    arm_base__ladder_call c = { { out, in, sign, over, cols / 512u * 512u, cols }, per_row };
    arm_base__zzpackage_run((uint32_t)(per_row * rows), arm_base__zzprivate_ladder, &c);
}
/* Blocks of `block` (a power of two, at most 512), each `H·(S ⊙ in) / √block`, or with `inverse` `S ⊙ H·in / √block` — a
 * pool block whole Hadamard blocks, read whole before written, so in place too. */
typedef struct arm_base__hblocks_call {
    uint16_t* out; const uint16_t* in; const uint16_t* sign; uint64_t n, block, inverse; unsigned int* over;
} arm_base__hblocks_call;
static void arm_base__zzprivate_hblocks(void* a) {
    const arm_base__hblocks_call* c = (const arm_base__hblocks_call*)a;
    uint64_t q0, q1; arm_base__zzpackage_rows(c->n / c->block, &q0, &q1);
    const uint32_t B = (uint32_t)c->block;
    const float norm = 1.0f / sqrtf((float)B);
    float v[512] __attribute__((aligned(16)));
    for (uint64_t q = q0; q < q1; ++q) {
        const uint64_t at = q * B;
        for (uint32_t e = 0u; e < B; ++e)
            v[e] = nn__silicon__half_to_float(c->in[at + e]) * (c->inverse ? 1.0f : nn__silicon__half_to_float(c->sign[e]));
        arm_base__zzprivate_butterfly(v, B);
        for (uint32_t e = 0u; e < B; ++e)
            c->out[at + e] = nn_base__half__from_float(v[e] * norm * (c->inverse ? nn__silicon__half_to_float(c->sign[e]) : 1.0f), c->over);
    }
}
static void nn_arm_base__vector__hadamard_blocks(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t n, uint64_t block,
                                               uint64_t inverse, unsigned int* over) {
    const bool apart = out + n <= in || in + n <= out || out == in;
    if (block == 0u || block > 512u || (block & (block - 1u)) != 0u || n == 0u || n % block != 0u || !apart) {
        nn_base__vector__hadamard_blocks(out, in, sign, n, block, inverse, over);
        return;
    }
    (void)arm_base__zzpackage_start();
    arm_base__hblocks_call c = { out, in, sign, n, block, inverse, over };
    arm_base__zzpackage_run(arm_base__zzpackage_blocks_for(n / block), arm_base__zzprivate_hblocks, &c);
}

/* ── THE HYPER-CONNECTIONS' LOGITS — `nn__vector__attention_hyper_connection_logits_fp32`, DeepSeek's mixing a block ───────────────────────────────
 * nn's definition (`kernels.cuh`): each row's logit `dot(fn_row, streams) · 1 / sqrt(mean(streams²) + eps)` over the
 *   streams' `mult · hidden` floats, both sums NN-290's 1a order — a float operand's unit one element, element i to
 *   partial i mod 64, each partial a chain of fused multiply-adds from +0, the fixed halving tree — so nn's bytes. A pool
 *   block a row: a load of 4 floats feeds partial vector (load mod 16) as the GEMV's does (▶ above), the elements past the
 *   last whole load onto their partials one at a time, then the tree. */
typedef struct arm_base__hyper_logits_call {
    float* lg; const float* streams; const uint16_t* fn; uint64_t n; float eps;
} arm_base__hyper_logits_call;
/* `Σ a_i · b_i` over `n` elements in 1a's order: `b` floats, `a` halves (`ah`) or the same floats (`ah` 0: the squares). */
static inline float arm_base__zzprivate_partials_sum(const uint16_t* ah, const float* b, uint64_t n) {
    float32x4_t acc[ARM_BASE__ZZPRIVATE_PV];
    for (uint32_t v = 0; v < ARM_BASE__ZZPRIVATE_PV; ++v) acc[v] = vdupq_n_f32(0.0f);
    const uint64_t loads = n / 4u;
    for (uint64_t n0 = 0; n0 < loads; n0 += ARM_BASE__ZZPRIVATE_PV) {
#pragma GCC unroll 16
        for (uint32_t v = 0; v < ARM_BASE__ZZPRIVATE_PV; ++v) {
            const uint64_t l = n0 + v;
            if (l >= loads) break;
            const float32x4_t x = vld1q_f32(b + 4u * l);
            const float32x4_t y = ah ? vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(ah + 4u * l))) : x;
            acc[v] = vfmaq_f32(acc[v], y, x);
        }
    }
    float part[4u * ARM_BASE__ZZPRIVATE_PV];
    for (uint32_t v = 0; v < ARM_BASE__ZZPRIVATE_PV; ++v) vst1q_f32(part + 4u * v, acc[v]);
    for (uint64_t i = 4u * loads; i < n; ++i)
        part[i % (4u * ARM_BASE__ZZPRIVATE_PV)] = nn_base__float__multiply_add(ah ? nn__silicon__half_to_float(ah[i]) : b[i], b[i],
                                                                               part[i % (4u * ARM_BASE__ZZPRIVATE_PV)]);
    for (uint32_t h = 2u * ARM_BASE__ZZPRIVATE_PV; h >= 1u; h /= 2u)
        for (uint32_t i = 0; i < h; ++i) part[i] = nn_base__float__add(part[i], part[i + h]);
    return part[0];
}
/* One row of the map against one position's streams: the logit. */
static inline float arm_base__zzprivate_hyper_logit(const float* s, const uint16_t* f, uint64_t n, float eps) {
    const float sq = arm_base__zzprivate_partials_sum(0, s, n), dot = arm_base__zzprivate_partials_sum(f, s, n);
    const float inv = 1.0f / nn__silicon__sqrtf(nn_base__float__add(sq / (float)n, eps));
    return nn_base__float__multiply(dot, inv);
}
static void arm_base__zzprivate_hyper_logits_fp32(void* a) {
    const arm_base__hyper_logits_call* c = (const arm_base__hyper_logits_call*)a;
    const uint64_t r = nn__silicon__block();
    c->lg[r] = arm_base__zzprivate_hyper_logit(c->streams, c->fn + r * c->n, c->n, c->eps);
}
static void nn_arm_base__vector__attention_hyper_connection_logits_fp32(float* lg, const float* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult,
                                                 float norm_eps) {
    const uint64_t rows = NN__HYPER__MIX(mult);
    if (hidden == 0u || mult == 0u || mult > NN__HYPER__MULT_MAX) {
        nn_base__vector__attention_hyper_connection_logits_fp32(lg, streams, fn, hidden, mult, norm_eps); return;
    }
    (void)arm_base__zzpackage_start();
    arm_base__hyper_logits_call c = { lg, streams, fn, mult * hidden, norm_eps };
    arm_base__zzpackage_run((uint32_t)rows, arm_base__zzprivate_hyper_logits_fp32, &c);
}

/* The same for `rows` positions, a pool block a (position, row of the map): each logit the one-position door's to the
 * bit and nn's body's — `MEASURED` on the GB10, the door bench's rows' logits (37 rows of 24, both families,
 * measurements/2026-12-24_arm_exact_order_gb10_rental.md). */
typedef struct arm_base__hyper_logits_rows_call {
    float* lg; const float* streams; const uint16_t* fn; uint64_t n; float eps; uint64_t mix; uint64_t lg_stride;
} arm_base__hyper_logits_rows_call;
static void arm_base__zzprivate_hyper_logits_rows_fp32(void* a) {
    const arm_base__hyper_logits_rows_call* c = (const arm_base__hyper_logits_rows_call*)a;
    const uint64_t b = nn__silicon__block(), t = b / c->mix, r = b - t * c->mix;
    c->lg[t * c->lg_stride + r] = arm_base__zzprivate_hyper_logit(c->streams + t * c->n, c->fn + r * c->n, c->n, c->eps);
}
static void nn_arm_base__matrix__attention_hyper_connection_logits_fp32(float* lg, const float* streams, const uint16_t* fn, uint64_t hidden,
                                                                        uint64_t mult, float norm_eps, uint64_t rows, uint64_t lg_stride) {
    if (hidden == 0u || mult == 0u || mult > NN__HYPER__MULT_MAX || rows == 0u || rows * NN__HYPER__MIX(mult) > 0xffffffffull) {
        nn_base__matrix__attention_hyper_connection_logits_fp32(lg, streams, fn, hidden, mult, norm_eps, rows, lg_stride); return;
    }
    (void)arm_base__zzpackage_start();
    arm_base__hyper_logits_rows_call c = { lg, streams, fn, mult * hidden, norm_eps, NN__HYPER__MIX(mult), lg_stride };
    arm_base__zzpackage_run((uint32_t)(rows * NN__HYPER__MIX(mult)), arm_base__zzprivate_hyper_logits_rows_fp32, &c);
}

/* ── THE LAYER'S OTHER DOORS, a file a verb group as nn files them — after the doors above, which they do not use ──── */
#include "attention.cuh"    /* the decode's weights and mix over the cache, the prompt's scores and mix */
#include "deltanet.cuh"     /* the DeltaNet's step, its rows, its gate named, and its conv */
#include "primitives.cuh"   /* the norms */
#include "vector.cuh"       /* the zero and the add */

/* ══ ⭐⭐ NN-314's PRODUCTS — fastGEMMint8 and fastGEMVint8 (▶ int8.cuh), fastGEMMfloat (▶ fast.cuh), the arms in front of the
 *   exact doors (▶ arms.cuh), and the typed list (▶ products.cuh) ══ */
#include "arms.cuh"
#include "products.cuh"

/* Every door above into nn's table — in place of its generic body. */
static inline void arm_base__override_doors(nn__dispatcher* nn) {
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16            = nn_arm_base__vector__matrix_multiply_vector_arm;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16     = nn_arm_base__vector__matrix_multiply_vector_grouped_arm;
    nn->nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16   = nn_arm_base__matrix__matrix_multiply_grouped_arm;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16 = nn_arm_base__vector__matrix_multiply_vector_grouped_sum_arm;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16 = nn_arm_base__matrix__matrix_multiply_grouped_sum_tq8_arm;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16 = nn_arm_base__matrix__matrix_multiply_grouped_sum_tq4_arm;
    nn->nn__expert__rows                = nn_arm_base__expert__rows_arm;
    nn->nn__expert__rows_sum            = nn_arm_base__expert__rows_sum_arm;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16              = nn_arm_base__matrix__matrix_multiply_grouped_pairs_arm;
    nn->nn__vector__attention_hyper_connection_logits_fp32          = nn_arm_base__vector__attention_hyper_connection_logits_fp32;
    nn->nn__matrix__attention_hyper_connection_logits_fp32          = nn_arm_base__matrix__attention_hyper_connection_logits_fp32;
    nn->nn__vector__hadamard_rotate            = nn_arm_base__vector__hadamard_rotate;
    nn->nn__matrix__hadamard_ladder       = nn_arm_base__matrix__hadamard_ladder;
    nn->nn__vector__hadamard_blocks            = nn_arm_base__vector__hadamard_blocks;
    nn->nn__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16           = nn_arm_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16;
    nn->nn__vector__attention_weights               = nn_arm_base__vector__attention_weights;
    nn->nn__vector__attention_residual_mix          = nn_arm_base__vector__attention_residual_mix;
    nn->nn__vector__attention_weights_tq            = nn_arm_base__vector__attention_weights_tq;
    nn->nn__vector__attention_residual_mix_tq       = nn_arm_base__vector__attention_residual_mix_tq;
    nn->nn__matrix__attention_causal_scores_grouped = nn_arm_base__matrix__attention_causal_scores_grouped;
    nn->nn__matrix__attention_causal_mix            = nn_arm_base__matrix__attention_causal_mix;
    nn->nn__vector__attention_mix                   = nn_arm_base__vector__attention_mix;
    nn->nn__vector__delta_update_readout_rmsnorm_gate              = nn_arm_base__vector__delta_update_readout_rmsnorm_gate;
    nn->nn__matrix__delta_update_readout_rmsnorm_gate_silu             = nn_arm_base__matrix__delta_update_readout_rmsnorm_gate_silu;
    nn->nn__matrix__delta_update_readout_rmsnorm_gate        = nn_arm_base__matrix__delta_update_readout_rmsnorm_gate;
    nn->nn__deltanet__conv_step         = nn_arm_base__deltanet__conv_step;
    nn->nn__deltanet__conv_step_rows        = nn_arm_base__deltanet__conv_step_rows;
    nn->nn__vector__rmsnorm_fp16_fp16_fp16                    = nn_arm_base__vector__rmsnorm_fp16_fp16_fp16;
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16               = nn_arm_base__matrix__rmsnorm_fp16_fp16_fp16;
    nn->nn__vector__rmsnorm_fp32_fp16_fp16               = nn_arm_base__vector__rmsnorm_fp32_fp16_fp16;
    nn->nn__matrix__rmsnorm_fp32_fp16_fp16          = nn_arm_base__matrix__rmsnorm_fp32_fp16_fp16;
    nn->nn__vector__zero                = nn_arm_base__vector__zero;
    nn->nn__vector__add_fp16_fp16_fp16                 = nn_arm_base__vector__add_fp16_fp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16 = nn_arm_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16 = nn_arm_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_fast_int8_tq8                    = nn_arm_base__expert__rows_sum_fast_int8_tq8;
    nn->nn__expert__rows_sum_fast_int8_tq4                    = nn_arm_base__expert__rows_sum_fast_int8_tq4;
    nn->nn__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16             = nn_arm_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16     = nn_arm_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16 = nn_arm_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_fp16_fp16_fp16 = nn_arm_base__matrix__matrix_multiply_fast_fp16_fp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_tq8_tqfp16_fp16 = nn_arm_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_tq4_tqfp16_fp16 = nn_arm_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_fast_tq8                    = nn_arm_base__expert__rows_sum_fast_tq8;
    nn->nn__expert__rows_sum_fast_tq4                    = nn_arm_base__expert__rows_sum_fast_tq4;
    nn->nn__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16 = nn_arm_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16;
    nn->nn__vector__products = nn_arm_base__vector__products;
}

#endif /* SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_NN_CUH */
