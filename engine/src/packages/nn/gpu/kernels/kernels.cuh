#ifndef SILVANN__PACKAGES_NN_GPU_KERNELS_KERNELS_CUH
#define SILVANN__PACKAGES_NN_GPU_KERNELS_KERNELS_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "../../contracts/abi/gpu.cuh"   /* the arithmetic it asks a family for */
#include "../../contracts/objects/matrix.cuh"   /* the fault words a row reorder raises */
#include "float.cuh"                            /* nn's own exponential, the same bits on every device: the SiLUs' */
#if defined(_MSC_VER) && !defined(__clang__)
#include <math.h>                          /* C's INFINITY, for MSVC (▶ NN__KERNELS__INFINITY) */
#endif

/* ══ ⭐⭐⭐ THE COMPUTE, WITHOUT THE LANGUAGE — WHAT BECOMES A KERNEL ══════════════════════════════════
 */

/* ⚖ *"do the rearrangement, sys and the evaluator go host."*
 *
 * Every `nn` verb that touches a buffer has exactly the same three parts, in this order:
 * ```
 *     ① the arity check, `nn__primitives__room()`, the bounds          ← sys. HOST.
 *     ② the loop, on raw pointers and nothing else                     ← THIS FILE. the card.
 *     ③ `fails()` / `becomes()`                                        ← sys. HOST.
 * ```
 * ⛳ **THE SEAM IS WHERE THE RAW POINTERS APPEAR**, and it is the same line in every one of them. ②
 * reaches for nothing in `sys` at all, and asks a family only for the arithmetic `nn` declares beside its
 * doors (`contracts/abi/gpu.cuh`) — `MEASURED`: the device TU compiles and links with no `sys` in it. That is what makes the split mechanical rather than a
 * redesign.
 *
 * ⛳ EACH BODY IS `__device__ inline`, so a verb can call it in place and `../doors.cuh` can wrap
 * it in a `__global__` and an `extern "C"` door. ▶ that file for the doors and what a launch costs.
 *
 * ⛔ THE OVERFLOW FLAG IS AN `unsigned int`, NOT A BOOL, AND THAT IS ON PURPOSE. A kernel has many
 * threads and needs something they can all write; `unsigned int` is what an `atomicOr` takes. The verb
 * reads it as `!= 0`.
 * ⭐ AND WHAT IS WRITTEN IS THE FAULT'S OWN WORD, NOT A 1 — `NN__PRIMITIVES__FAULT_OVERFLOW`, "NPOV". A door's
 * flag is the worker's fault word, and the engine raises whatever it finds there into the machine's
 * channel, so a program learns WHAT happened and not merely that something did. Every thread writing
 * the same word, OR-ed or stored, leaves that word.
 *
 * ⛳ A BODY IS SERIAL UNTIL IT IS WIDENED, AND EACH ONE IS WIDENED ON ITS OWN, AGAINST THE HOST —
 * `gpu/doors.cuh` says which are WIDE. The sections below say where the argument for widening is hard.
 */
#define NN__KERNELS__OVERFLOWED  ((unsigned int)NN__PRIMITIVES__FAULT_OVERFLOW)   /* ▶ the note above */

/* A float's 32 bits, for the value verbs that hand a float back inside a stamped word. */
static __device__ inline uint32_t nn__result__zzpackage_float_bits(float f) {
    union { float f; uint32_t u; } cast; cast.f = f; return cast.u;
}

/* ⭐ THE SPREAD — a pointwise body's item `i` goes to lane `i` of all the lanes of all the blocks, and each
 * lane then steps by all of them. Neighbouring lanes take neighbouring items, so a wave reads and writes
 * in order; on the host, one lane of one block, it is the serial loop. */
static __device__ inline uint64_t nn__kernels__zzprivate_first(void) {
    return (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane();
}
static __device__ inline uint64_t nn__kernels__zzprivate_stride(void) {
    return (uint64_t)nn__silicon__blocks() * nn__silicon__lanes();
}

/* ══ ⭐⭐ A REDUCTION IN nn's ORDER — UNIT PARTIALS (NN-290 ① and 1a) ════════════════════════════════════════════════════
 * ⚖ 2026-12-18 *"yes, send it to both"* and *"yes, run P=64, same shape for 1a"*: every reduction — a GEMV row's dot with
 * `x` (▶ `nn__turboquant__zzpackage_row_dot`), a sum of squares (the norms), a dot (the attention's and the indexer's
 * scores, the hyper-connections' logits, DeltaNet's and KDA's dots), a plain sum — is its vector's 4-byte UNITS dealt
 * round-robin to `NN__REDUCE__PARTIALS` partials, unit u to partial u mod P; each partial one chain of fused
 * multiply-adds from +0 over its units in order, a unit's elements in element order (`nn_base__float__multiply_add`; a
 * plain sum's term times 1, which is the add rounded once); then the partials folded by the fixed halving tree —
 * partial[i] + partial[i + h] for every i < h, h = P/2, P/4, …, 1 — partial 0 the sum. A unit is 4 bytes of the vector:
 * two elements where every operand is a half, one where any is a float; a GEMV row's, 4 bytes of its codes (8 columns at
 * 4 bits, 4 at 8, 2 at 16).
 * The order is the same whatever the lanes: a lane makes the partials p ≡ lane (mod lanes) and hands each to every lane
 * by a fold the other lanes add zeros to (exact: a chain from +0 is never −0), and every lane folds the tree; on the
 * host, one lane, the partials one after another.
 * ⛳ HALVES' PRODUCTS ARE EXACT IN FLOATS (11 bits by 11), so for two half operands a fused multiply-add is the product
 *   and the add rounded once either way, and only the order of the additions matters; for a float operand the fusing
 *   matters too.
 * The terms: element `i` of `a` is `a_half[i · a_stride]` (a half) or `a_float[i · a_stride]`, the other pointer 0;
 * `b` the same, or both 0 for a plain sum (b = 1); `square` takes b = a.
 * ⚖ 2026-12-18 *"go with P=64"*: `NN__REDUCE__PARTIALS` 64 (16 and 32 measured beside it, NN-290) — a power of two, so a unit's
 *   partial is a mask (▶ `nn__reduce__zzpackage_take`). */
#define NN__REDUCE__PARTIALS 64ull
/* ⛳ A LOOP OVER THE PARTIALS IS UNROLLED WHOLE ON A CARD, so every index into them is a constant and they stay in registers
 *   (the compiler left it rolled in `multiply_fp16`, its partials in lane memory, `MEASURED` gfx906 kernel-resource-usage 12-19). */
#if defined(__HIPCC__) || defined(__CUDACC__)
#define NN__REDUCE__UNROLL _Pragma("unroll")
#define NN__REDUCE__TREE_UNROLL _Pragma("unroll")
#else
#define NN__REDUCE__UNROLL
#define NN__REDUCE__TREE_UNROLL
#endif
/* P as a value, for a kernel written where nn's macros do not reach (an OpenCL program's own source). */
static __device__ inline uint32_t nn_base__reduce__partials_count(void) { return (uint32_t)NN__REDUCE__PARTIALS; }
/* ▶ `nn__reduce__zzpackage_take`: 1 takes a unit of two halves as a pair (withdrawn, off). */
#ifndef NN__REDUCE__PAIRS
#define NN__REDUCE__PAIRS 0
#endif
typedef struct nn__reduce__partials {
    float part[NN__REDUCE__PARTIALS];                           /* each partial's chain */
    float held[NN__REDUCE__PARTIALS];                           /* a pair's first product, where `NN__REDUCE__PAIRS` takes pairs */
} nn__reduce__partials;
static __device__ inline void nn__reduce__zzpackage_open(nn__reduce__partials* s) {
    for (uint64_t p = 0ull; p < NN__REDUCE__PARTIALS; ++p) s->part[p] = 0.0f;
    if (NN__REDUCE__PAIRS)
        for (uint64_t p = 0ull; p < NN__REDUCE__PARTIALS; ++p) s->held[p] = 0.0f;
}
/* ⭐ THE ONE PLACE AN ELEMENT MEETS ITS CHAIN — element `i` of `length`, units of `per` elements: one fused multiply-add
 *   onto its unit's partial. `NN__REDUCE__PAIRS` 1 would take a unit of two halves as a pair — its two exact products
 *   summed and rounded once, then added to the chain, an odd last element alone — the re-ruling the user withdrew and may
 *   take up again; a float operand (`halves` false) is always the plain chain. */
static __device__ inline void nn__reduce__zzpackage_take(float a, float b, uint64_t i, uint64_t length, uint64_t per, bool halves,
                                                         nn__reduce__partials* s) {
    /* the unit's partial: P a power of two; a unit of one or two elements a shift, not a division */
    const uint64_t unit = per == 1ull ? i : per == 2ull ? i >> 1 : i / per;
    const uint64_t p = unit & (NN__REDUCE__PARTIALS - 1ull);
    if (NN__REDUCE__PAIRS && halves && per == 2ull) {
        if (i % 2ull == 1ull) { s->part[p] = nn_base__float__add(s->part[p], nn_base__float__add(s->held[p], nn_base__float__multiply(a, b))); return; }
        if (i + 1ull < length) { s->held[p] = nn_base__float__multiply(a, b); return; }
    }
    s->part[p] = nn_base__float__multiply_add(a, b, s->part[p]);
}
/* The fixed halving tree over the partials; partial 0 the sum. */
static __device__ inline float nn__reduce__zzpackage_tree(float* part) {
    NN__REDUCE__TREE_UNROLL
    for (uint64_t h = NN__REDUCE__PARTIALS / 2ull; h >= 1ull; h /= 2ull)
        NN__REDUCE__TREE_UNROLL
        for (uint64_t i = 0ull; i < h; ++i) part[i] = nn_base__float__add(part[i], part[i + h]);
    return part[0];
}
/* A lone chain's end: the tree over this lane's partials. */
static __device__ inline float nn__reduce__zzpackage_close_alone(nn__reduce__partials* s) { return nn__reduce__zzpackage_tree(s->part); }
/* The block's end: each lane's partials (p ≡ lane mod lanes, the others +0) handed to every lane by one fold of all of
 * them — each partial the bits its own `lanes_sum` gives (▶ `lanes_sums`), a partial and zeros summing to the partial
 * exactly — then the tree; every lane calls it. */
static __device__ inline float nn__reduce__zzpackage_close(nn__reduce__partials* s) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    if (NN__REDUCE__PARTIALS == 64ull && lanes >= NN__REDUCE__PARTIALS) {   /* lane p holds partial p alone */
        float mine = lane < NN__REDUCE__PARTIALS ? s->part[lane] : 0.0f;
        nn__silicon__lanes_trees(&mine, 1u);
        return mine;
    }
    nn__silicon__lanes_sums(s->part, (uint32_t)NN__REDUCE__PARTIALS);
    return nn__reduce__zzpackage_tree(s->part);
}
static __device__ inline float nn__reduce__zzprivate_value(const uint16_t* half_at, const float* float_at, uint64_t stride, uint64_t i) {
    return half_at != 0 ? nn__silicon__half_to_float(half_at[i * stride]) : float_at[i * stride];
}
/* Two elements a unit where every operand is a half, else one. */
static __device__ inline bool nn__reduce__zzpackage_halves(const uint16_t* a_half, const uint16_t* b_half, const float* b_float, bool square) {
    return a_half != 0 && (square || b_half != 0 || b_float == 0);
}
/* Term `i` onto a chain: `a·b` (or `a·a`, or `a·1`) by one fused multiply-add. */
static __device__ inline float nn__reduce__zzprivate_term(const uint16_t* a_half, const float* a_float, uint64_t a_stride,
                                                          const uint16_t* b_half, const float* b_float, uint64_t b_stride,
                                                          bool square, uint64_t i, float chain) {
    const float a = nn__reduce__zzprivate_value(a_half, a_float, a_stride, i);
    const float b = square ? a : (b_half == 0 && b_float == 0) ? 1.0f : nn__reduce__zzprivate_value(b_half, b_float, b_stride, i);
    return nn_base__float__multiply_add(a, b, chain);
}
/* ⭐ A REDUCTION BY ONE LANE, IN REGISTERS AND IN ELEMENT ORDER: the vector read a stretch of `P` units at a time, unit `k`
 *   of a stretch onto partial `k` — each partial takes its units in order and a unit its elements in order, so the same
 *   chains as the partial-by-partial walk — then the tree. Every index into the partials is a constant once the loops
 *   over them unroll, so they stay in registers (a 64-partial array indexed by a computed partial is lane memory on a
 *   card: ERNIE's fp16 rows 63× slower on node-01's MI50, `MEASURED` 12-19). */
/* ...and its plainest case, two rows of halves a stride of one apart (a row of `W` against `x`): the halves read as they lie,
 *   a stretch of 128 at a time, the last one's elements past `length` left out. */
static __device__ inline float nn__reduce__zzprivate_stream_halves(const uint16_t* a, const uint16_t* b, uint64_t length) {
    float part[NN__REDUCE__PARTIALS];
    NN__REDUCE__UNROLL
    for (uint64_t k = 0ull; k < NN__REDUCE__PARTIALS; ++k) part[k] = 0.0f;
    for (uint64_t first = 0ull; first < length; first += 2ull * NN__REDUCE__PARTIALS) {
        const bool whole = first + 2ull * NN__REDUCE__PARTIALS <= length;
        NN__REDUCE__UNROLL
        for (uint64_t k = 0ull; k < NN__REDUCE__PARTIALS; ++k) {
            const uint64_t i = first + 2ull * k;
            if (whole || i < length)
                part[k] = nn_base__float__multiply_add(nn__silicon__half_to_float(a[i]), nn__silicon__half_to_float(b[i]), part[k]);
            if (whole || i + 1ull < length)
                part[k] = nn_base__float__multiply_add(nn__silicon__half_to_float(a[i + 1ull]), nn__silicon__half_to_float(b[i + 1ull]), part[k]);
        }
    }
    return nn__reduce__zzpackage_tree(part);
}
static __device__ inline float nn__reduce__zzpackage_stream(const uint16_t* a_half, const float* a_float, uint64_t a_stride,
                                                            const uint16_t* b_half, const float* b_float, uint64_t b_stride,
                                                            bool square, uint64_t length) {
    if (a_half != 0 && b_half != 0 && !square && a_stride == 1ull && b_stride == 1ull)
        return nn__reduce__zzprivate_stream_halves(a_half, b_half, length);
    const uint64_t per = nn__reduce__zzpackage_halves(a_half, b_half, b_float, square) ? 2ull : 1ull;
    float part[NN__REDUCE__PARTIALS];
    NN__REDUCE__UNROLL
    for (uint64_t k = 0ull; k < NN__REDUCE__PARTIALS; ++k) part[k] = 0.0f;
    for (uint64_t first = 0ull; first < length; first += NN__REDUCE__PARTIALS * per) {
        NN__REDUCE__UNROLL
        for (uint64_t k = 0ull; k < NN__REDUCE__PARTIALS; ++k)
            for (uint64_t e = 0ull; e < per; ++e) {
                const uint64_t i = first + k * per + e;
                if (i < length) part[k] = nn__reduce__zzprivate_term(a_half, a_float, a_stride, b_half, b_float, b_stride, square, i, part[k]);
            }
    }
    return nn__reduce__zzpackage_tree(part);
}
/* ⭐ THE BLOCK'S REDUCTION, A PARTIAL A LANE: lane `p` (below P) makes partial `p` in a register, its units p, p + P, … — so a
 *   step's P lanes read P neighbouring units — then nn's tree over the lanes' partials (`lanes_trees`), no partial in lane
 *   memory (ERNIE's hyper-connection logits 69× main's on node-01's MI50 with a fold a partial and the partials in lane
 *   memory, `MEASURED` 12-19). */
static __device__ inline float nn__reduce__zzprivate_lanes(const uint16_t* a_half, const float* a_float, uint64_t a_stride,
                                                           const uint16_t* b_half, const float* b_float, uint64_t b_stride,
                                                           bool square, uint64_t length, uint64_t lane) {
    const uint64_t per = nn__reduce__zzpackage_halves(a_half, b_half, b_float, square) ? 2ull : 1ull;
    float chain = 0.0f;
    if (lane < NN__REDUCE__PARTIALS)
        for (uint64_t first = lane * per; first < length; first += NN__REDUCE__PARTIALS * per)
            for (uint64_t e = 0ull; e < per && first + e < length; ++e)
                chain = nn__reduce__zzprivate_term(a_half, a_float, a_stride, b_half, b_float, b_stride, square, first + e, chain);
    nn__silicon__lanes_trees(&chain, 1u);
    return chain;
}
/* Partial `p`'s units of a vector, onto `s`. */
static __device__ inline void nn__reduce__zzprivate_partial(const uint16_t* a_half, const float* a_float, uint64_t a_stride,
                                                            const uint16_t* b_half, const float* b_float, uint64_t b_stride,
                                                            bool square, uint64_t length, uint64_t p, nn__reduce__partials* s) {
    const bool halves = nn__reduce__zzpackage_halves(a_half, b_half, b_float, square);
    const uint64_t per = halves ? 2ull : 1ull;
    for (uint64_t first = p * per; first < length; first += NN__REDUCE__PARTIALS * per)
        for (uint64_t i = first; i < first + per && i < length; ++i) {
            const float a = nn__reduce__zzprivate_value(a_half, a_float, a_stride, i);
            const float b = square ? a : (b_half == 0 && b_float == 0) ? 1.0f : nn__reduce__zzprivate_value(b_half, b_float, b_stride, i);
            nn__reduce__zzpackage_take(a, b, i, length, per, halves, s);
        }
}
/* The block's reduction: every lane calls it, a partial a lane, and every lane has the answer. */
static __device__ inline float nn__reduce__zzpackage_partials(const uint16_t* a_half, const float* a_float, uint64_t a_stride,
                                                              const uint16_t* b_half, const float* b_float, uint64_t b_stride,
                                                              bool square, uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    if (NN__REDUCE__PARTIALS == 64ull && lanes >= NN__REDUCE__PARTIALS)
        return nn__reduce__zzprivate_lanes(a_half, a_float, a_stride, b_half, b_float, b_stride, square, length, lane);
    nn__reduce__partials s;
    nn__reduce__zzpackage_open(&s);
    for (uint64_t p = lane; p < NN__REDUCE__PARTIALS; p += lanes)
        nn__reduce__zzprivate_partial(a_half, a_float, a_stride, b_half, b_float, b_stride, square, length, p, &s);
    return nn__reduce__zzpackage_close(&s);
}
/* ⭐ TWO ROWS OF HALVES' DOT BY ONE LANE, IN REGISTERS — `partials_alone`'s own sum where both operands are halves a stride of
 *   one apart (a query against a key: the scores): units of two elements, unit u to partial u mod 64, so partial i (below 32)
 *   chains units i, i + 64, … and partial i + 32 units i + 32, i + 96, …, each element onto its unit's chain in order; the tree's
 *   first step (i with i + 32) as they come, then its steps 16 … 1 — the same fused multiply-adds and adds in the same order,
 *   with no 64-partial array in the lane's memory (a scores body on a card ran 29× slower with one: the B70, nn's grouped
 *   causal scores 71 → 2,049 µs a call). */
static __device__ inline float nn__reduce__zzprivate_dot_halves(const uint16_t* a, const uint16_t* b, uint64_t length) {
    float p[32];
    for (uint64_t i = 0ull; i < 32ull; ++i) {
        float lo = 0.0f, hi = 0.0f;
        for (uint64_t c = 2ull * i; c < length; c += 128ull) {
            lo = nn_base__float__multiply_add(nn__silicon__half_to_float(a[c]), nn__silicon__half_to_float(b[c]), lo);
            if (c + 1ull < length) lo = nn_base__float__multiply_add(nn__silicon__half_to_float(a[c + 1ull]), nn__silicon__half_to_float(b[c + 1ull]), lo);
        }
        for (uint64_t c = 2ull * i + 64ull; c < length; c += 128ull) {
            hi = nn_base__float__multiply_add(nn__silicon__half_to_float(a[c]), nn__silicon__half_to_float(b[c]), hi);
            if (c + 1ull < length) hi = nn_base__float__multiply_add(nn__silicon__half_to_float(a[c + 1ull]), nn__silicon__half_to_float(b[c + 1ull]), hi);
        }
        p[i] = nn_base__float__add(lo, hi);
    }
    for (uint64_t h = 16ull; h >= 1ull; h /= 2ull) {
        for (uint64_t i = 0ull; i < h; ++i) p[i] = nn_base__float__add(p[i], p[i + h]);
        if (h == 1ull) break;
    }
    return p[0];
}
/* The same reduction made by one lane alone — where a lane owns the answer (a column of a state, a position's score). */
static __device__ inline float nn__reduce__zzpackage_partials_alone(const uint16_t* a_half, const float* a_float, uint64_t a_stride,
                                                                    const uint16_t* b_half, const float* b_float, uint64_t b_stride,
                                                                    bool square, uint64_t length) {
    if (NN__REDUCE__PARTIALS == 64ull && !NN__REDUCE__PAIRS && a_half != 0 && b_half != 0 && !square && a_stride == 1ull && b_stride == 1ull)
        return nn__reduce__zzprivate_dot_halves(a_half, b_half, length);
    return nn__reduce__zzpackage_stream(a_half, a_float, a_stride, b_half, b_float, b_stride, square, length);
}
/* The Hadamard butterfly's order (NN-290 2a, ▶ THE HADAMARD ROTATION below). */
#define NN__HADAMARD__DEPTH 10u                                 /* log2(512) + 1 partial sums */
/* Term `c` of a block's output `r`: `v`, negated where `popcount(r & c)` is odd. */
static __device__ inline float nn__hadamard__zzpackage_signed(uint64_t r, uint64_t c, float v) {
    uint64_t p = r & c;
    p ^= p >> 8; p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;
    return (p & 1ull) ? -v : v;
}
/* The butterfly's order, a term at a time: term `c` (counted from 0) onto the partial sums — each completed pair, quad, …
 *   added as soon as it is whole, the lower first. After a block's `b` terms `partial[0]` is its sum. */
static __device__ inline void nn__hadamard__zzpackage_push(float* partial, uint32_t* depth, uint64_t c, float v) {
    for (uint64_t n = c + 1ull; (n & 1ull) == 0ull; n >>= 1) v = nn_base__float__add(partial[--*depth], v);
    partial[(*depth)++] = v;
}
/* Output `r` of the block of `b` at `in`, before the constant: the signs first, or none (`sign` 0). */
static __device__ inline float nn__hadamard__zzpackage_output(const uint16_t* in, const uint16_t* sign, uint64_t b, uint64_t r) {
    float partial[NN__HADAMARD__DEPTH];
    uint32_t depth = 0u;
    for (uint64_t c = 0ull; c < b; ++c) {
        const float v = sign != 0 ? nn__silicon__half_to_float(in[c]) * nn__silicon__half_to_float(sign[c]) : nn__silicon__half_to_float(in[c]);
        nn__hadamard__zzpackage_push(partial, &depth, c, nn__hadamard__zzpackage_signed(r, c, v));
    }
    return partial[0];
}
/* One step of a lone chain in nn's order — element `i` (counted from 0) of `length`, units of `per` elements: its product
 * onto its partial, and at the last element the tree into `sum`. `s` opened before the first. */
static __device__ inline void nn__reduce__zzpackage_step(float a, float b, uint64_t i, uint64_t length, uint64_t per, nn__reduce__partials* s,
                                                         float* sum) {
    nn__reduce__zzpackage_take(a, b, i, length, per, false, s);
    if (i + 1ull == length) *sum = nn__reduce__zzpackage_close_alone(s);
}
/* The sum of squares of halves the lanes wrote themselves — element `j` at `held[j]`, written and read by lane
 * `j % lanes` alone — in nn's order: each element handed to every lane by a fold the others add zeros to, every lane
 * making the same partials. */
static __device__ inline float nn__reduce__zzpackage_owned_squares(const uint16_t* held, uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    nn__reduce__partials s;
    nn__reduce__zzpackage_open(&s);
    for (uint64_t j = 0ull; j < length; ++j) {
        const float v = nn__silicon__lanes_sum(j % lanes == lane ? nn__silicon__half_to_float(held[j]) : 0.0f);
        nn__reduce__zzpackage_take(v, v, j, length, 2ull, true, &s);
    }
    return nn__reduce__zzpackage_close_alone(&s);
}

/* ── ONE OPERAND IN, ONE OUT ────────────────────────────────────────────────────────────────────── */

static __device__ inline void nn_base__vector__zero_body(uint16_t* vector, uint64_t length) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) vector[i] = 0u;
}

static __device__ inline void nn_base__vector__exp_fp16_fp16_body(uint16_t* out, const uint16_t* values,
                                                          uint64_t length, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                   nn__silicon__expf(nn__silicon__half_to_float(values[i])), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⛳ `softplus` IS WRITTEN THE STABLE WAY AND STAYS THAT WAY: `max(v,0) + log1p(exp(-|v|))` never
 * exponentiates a large positive number, which the naive `log(1+exp(v))` does. */
static __device__ inline void nn_base__vector__softplus_fp16_fp16_body(uint16_t* out, const uint16_t* values,
                                                               uint64_t length, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const float v   = nn__silicon__half_to_float(values[i]);
        const float mag = (v < 0.0f) ? -v : v;
        const float hi  = (v > 0.0f) ? v : 0.0f;
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                   hi + nn__silicon__logf(1.0f + nn__silicon__expf(-mag)), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

static __device__ inline void nn_base__vector__scale_fp16_fp16_body(uint16_t* out, const uint16_t* values,
                                                            uint64_t length, float factor,
                                                            unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                   nn__silicon__half_to_float(values[i]) * factor, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ── TWO OPERANDS IN, ONE OUT ───────────────────────────────────────────────────────────────────── */

/* ⛳ THE SUM IS TAKEN IN `float` THOUGH EVERY OPERAND IS A HALF — one add at full width, one rounding
 * at the end, which is what the reference does and what the oracle compares against. */
static __device__ inline void nn_base__vector__add_fp16_fp16_fp16_body(uint16_t* out, const uint16_t* first,
                                                          const uint16_t* second, uint64_t length,
                                                          unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                   nn__silicon__half_to_float(first[i])
                 + nn__silicon__half_to_float(second[i]), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⛳ `count` VECTORS ADDED IN THE ORDER GIVEN, in `float`, rounded once — so a group's sum is the same bits on every run,
 * and the same whichever device runs it. An address may be another device's memory (`nn__vector_parts`). */
static __device__ inline void nn_base__vector__sum_body(uint16_t* out, nn__vector_parts parts, uint64_t length,
                                                          unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        float s = 0.0f;
        for (uint64_t k = 0u; k < parts.count; ++k) s += nn__silicon__half_to_float(((const uint16_t*)(uintptr_t)parts.at[k])[i]);
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(s, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ AN INT32 VECTOR'S QUOTIENTS AND REMAINDERS — sys's integer division an element: toward zero, the remainder its
 * dividend's sign, the least int by -1 wrapping (its quotient itself, its remainder 0). Element `i`'s divisor is
 * `second[i]`, or `divisor` where `second` is 0. A divisor of 0 gives 0 and raises the launch's fault. `out` may be
 * `first`. */
static __device__ inline void nn_base__vector__quotient_int32_int32_int32_body(int32_t* out, const int32_t* first, const int32_t* second,
                                                                             int32_t divisor, uint64_t length, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const int32_t a = first[i], b = second != 0 ? second[i] : divisor;
        if (b == 0) { out[i] = 0; *overflowed = NN__KERNELS__OVERFLOWED; }
        else if (b == -1) out[i] = (int32_t)(0u - (uint32_t)a);
        else out[i] = a / b;
    }
}

static __device__ inline void nn_base__vector__remainder_int32_int32_int32_body(int32_t* out, const int32_t* first, const int32_t* second,
                                                                              int32_t divisor, uint64_t length, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const int32_t a = first[i], b = second != 0 ? second[i] : divisor;
        if (b == 0) { out[i] = 0; *overflowed = NN__KERNELS__OVERFLOWED; }
        else if (b == -1) out[i] = 0;
        else out[i] = a % b;
    }
}

static __device__ inline void nn_base__vector__pointwise_multiply_fp16_fp16_fp16_body(uint16_t* out, const uint16_t* first,
                                                                    const uint16_t* second, uint64_t length,
                                                                    unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                   nn__silicon__half_to_float(first[i])
                 * nn__silicon__half_to_float(second[i]), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* A float infinity, from the compiler itself: every family's compiler has it, and no header is needed — but MSVC, nvcc's
 * host compiler on Windows, which has C's own. */
#if defined(_MSC_VER) && !defined(__clang__)
#define NN__KERNELS__INFINITY INFINITY
#else
#define NN__KERNELS__INFINITY __builtin_inff()
#endif

/* ── REDUCTIONS THAT BROADCAST BACK ──────────────────────────────────────────────────────────────
 * ⭐ WIDE OVER ONE BLOCK. Each lane takes items `lane`, `lane + lanes`, … of the reduction, the block's
 * combine step hands every lane the whole answer, and then each lane writes its own items of the output.
 * One block because the answer is needed by every item: two blocks would each have to hold the whole sum,
 * which is the whole reduction again. On the host, one lane of one block, each is the serial loop.
 * ⚠ The sum's order is the combine step's, so the output can differ from the serial loop's in its last
 * bits — the same on every card of a family, run after run. */

/* ⛳ THE EPSILON IS THE CALLER'S, because it is the model's: its config says it (Qwen's 1e-6, GLM's 1e-5),
 * and one fixed here would be every model normed as one of them. */
static __device__ inline void nn_base__vector__rmsnorm_fp16_fp16_fp16_body(uint16_t* out, const uint16_t* values,
                                                       const uint16_t* weight, uint64_t length, float epsilon,
                                                       unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const float mean  = nn__reduce__zzpackage_partials(values, 0, 1ull, 0, 0, 0ull, true, length) / (float)length;   /* 1a */
    const float scale = 1.0f / nn__silicon__sqrtf(mean + epsilon);
    for (uint64_t i = lane; i < length; i += lanes) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                   (nn__silicon__half_to_float(values[i]) * scale)
                 * nn__silicon__half_to_float(weight[i]), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* The same norm of a vector of floats, into halves: a hyper-connection's collapse, as large as its streams until it is
 * normed (▶ THE STREAMS AS FLOATS, below). */
static __device__ inline void nn_base__vector__rmsnorm_fp32_fp16_fp16_body(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length, float epsilon,
                                                            unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const float mean  = nn__reduce__zzpackage_partials(0, values, 1ull, 0, 0, 0ull, true, length) / (float)length;   /* 1a */
    const float scale = 1.0f / nn__silicon__sqrtf(mean + epsilon);
    for (uint64_t i = lane; i < length; i += lanes) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half((values[i] * scale) * nn__silicon__half_to_float(weight[i]), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* `rows` rows of `n` floats one after another, each normed as the one-row body norms it — row `r` by the gain's row
 * `r mod period`, `n` halves each (`period` 1: one gain for every row) — a block a row: so a row is the bytes the one-row
 * door gives it. A chunk's rows of a model's fp32 streams, a stream a row and a gain a stream (Flash-Next's gated
 * residual), are one launch where a launch a row and stream took them. */
static __device__ inline void nn_base__matrix__rmsnorm_fp32_fp16_fp16_body(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length, uint64_t rows,
                                                                 uint64_t period, float epsilon, unsigned int* overflowed) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks())
        nn_base__vector__rmsnorm_fp32_fp16_fp16_body(out + r * length, values + r * length, weight + (period != 0u ? r % period : 0u) * length, length, epsilon, overflowed);
}

/* ⭐ FLASH-NEXT'S GATED RESIDUAL, ITS RANK (`nn__vector__scale_silu_hadamard_rotate`): the down map's answer `a`, `rank` halves — `act` its activation,
 *   silu(a · scale) rounded as `nn__vector__scale_fp16_fp16` and then `nn__vector__silu_multiply` with a gain of ones round it, and `rot` that rotated in
 *   the pack's ladder (blocks of 512, then a 256, then a 128, a multiple of 128 in all), each block `nn__vector__hadamard_blocks`' own
 *   with the signs from the vector's start. A lane an output: its activation, and its rotated output summed as that body
 *   sums it from its block's activations, each computed where it is read — no lane waits on another, and one launch
 *   answers what four did, to their bits — where the family's `nn__vector__hadamard_blocks` is this body's; a family with a butterfly of
 *   its own answers as its four doors only where it overrides this door too (AMD's, in one block). */
static __device__ inline uint16_t nn_base__vector__scale_silu(const uint16_t* a, uint64_t i, float scale, bool* hit) {
    const float s = nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(a[i]) * scale, hit));
    const float clamped = (s < -88.0f) ? -88.0f : ((s > 88.0f) ? 88.0f : s);
    return nn__primitives__zzpackage_float_to_half(clamped / (1.0f + nn_base__float__exp(-clamped)) * 1.0f, hit);
}
/* The ladder's block that holds element `i` of a vector of `rank`: its first element and its width. */
static __device__ inline uint64_t nn__gated__zzprivate_block(uint64_t i, uint64_t rank, uint64_t* width) {
    const uint64_t whole = rank / 512ull * 512ull, rest = rank - whole;
    if (i < whole) { *width = 512ull; return i - i % 512ull; }
    if (rest >= 256ull && i < whole + 256ull) { *width = 256ull; return whole; }
    *width = 128ull;
    return whole + (rest >= 256ull ? 256ull : 0ull);
}
static __device__ inline void nn_base__vector__scale_silu_hadamard_rotate_body(uint16_t* rotated, uint16_t* act, const uint16_t* a, const uint16_t* sign,
                                                          uint64_t rank, float scale, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < rank; i += nn__kernels__zzprivate_stride()) {
        bool hit = false;
        uint64_t b = 0ull;
        const uint64_t at = nn__gated__zzprivate_block(i, rank, &b), r = i - at;
        float partial[NN__HADAMARD__DEPTH];                            /* the butterfly's sums (▶ THE HADAMARD ROTATION) */
        uint32_t depth = 0u;
        for (uint64_t c = 0ull; c < b; ++c) {
            const float v = nn__silicon__half_to_float(nn_base__vector__scale_silu(a, at + c, scale, &hit)) * nn__silicon__half_to_float(sign[c]);
            nn__hadamard__zzpackage_push(partial, &depth, c, nn__hadamard__zzpackage_signed(r, c, v));
        }
        rotated[i] = nn__primitives__zzpackage_float_to_half(partial[0] * (1.0f / nn__silicon__sqrtf((float)(uint32_t)b)), &hit);
        act[i] = nn_base__vector__scale_silu(a, i, scale, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ FLASH-NEXT'S GATED RESIDUAL, ITS MEAN (`nn__vector__gate_sigmoid_mean`): the up map's answer `gt` over `streams` streams of `hidden`
 *   gating the normed streams `an` — into[j] = the mean over k of σ(gt[k·hidden + j]) · an[k·hidden + j], each step rounded
 *   as `sigmoid`, `nn__vector__pointwise_multiply_fp16_fp16_fp16`, the `nn__vector__add_fp16_fp16_fp16`s a stream after another and `nn__vector__scale_fp16_fp16` by `mean` round it —
 *   and where `ij` is given (the injection map's `streams` answers), inj = 2 · σ(ij · mean), as `nn__vector__scale_fp16_fp16`, `sigmoid`
 *   and `nn__vector__scale_fp16_fp16` round them. A lane an output, its streams' values its own: one launch answers what eight did, to
 *   their bits. */
static __device__ inline void nn_base__vector__gate_sigmoid_mean_body(uint16_t* into, uint16_t* inj, const uint16_t* gt, const uint16_t* an,
                                                          const uint16_t* ij, uint64_t hidden, uint64_t streams, float mean,
                                                          unsigned int* overflowed) {
    for (uint64_t j = nn__kernels__zzprivate_first(); j < hidden; j += nn__kernels__zzprivate_stride()) {
        bool hit = false;
        float m = 0.0f;
        for (uint64_t k = 0ull; k < streams; ++k) {
            const uint64_t i = k * hidden + j;
            const float gs = nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(
                                 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(gt[i]))), &hit));
            const float gn = nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(gs * nn__silicon__half_to_float(an[i]), &hit));
            m = k == 0ull ? gn : nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(m + gn, &hit));
        }
        into[j] = nn__primitives__zzpackage_float_to_half(m * mean, &hit);
        if (inj != 0 && ij != 0 && j < streams) {
            const float s = nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(ij[j]) * mean, &hit));
            const float g = nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(1.0f / (1.0f + nn__silicon__expf(-s)), &hit));
            inj[j] = nn__primitives__zzpackage_float_to_half(g * 2.0f, &hit);
        }
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

static __device__ inline void nn_base__vector__l2_normalize_fp16_fp16_body(uint16_t* out, const uint16_t* values,
                                                             uint64_t length, unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const float scale = 1.0f / nn__silicon__sqrtf(nn__reduce__zzpackage_partials(values, 0, 1ull, 0, 0, 0ull, true, length) + 1e-6f);
    for (uint64_t i = lane; i < length; i += lanes) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                   nn__silicon__half_to_float(values[i]) * scale, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* Each of `rows` rows of `n` halves held to a length: `o = x · min(limit / (‖x‖ + 1e-6), 1)`, `‖x‖` the root of the row's
 * sum of squares — a head's query, its key or its bias state clipped (Inkling 2's attention). A block a row, its lanes
 * each their elements; a row's sum is whole before its first write, so `o` may be `x`. */
static __device__ inline void nn_base__matrix__l2_clip_body(uint16_t* out, const uint16_t* values, uint64_t rows, uint64_t length, float limit,
                                                             unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const uint16_t* xr = values + r * length;
        const float ratio = limit / (nn__silicon__sqrtf(nn__reduce__zzpackage_partials(xr, 0, 1ull, 0, 0, 0ull, true, length)) + 1e-6f);
        const float scale = ratio < 1.0f ? ratio : 1.0f;
        for (uint64_t i = lane; i < length; i += lanes) {
            bool hit = false;
            out[r * length + i] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(xr[i]) * scale, &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
}

/* ⛳ THE MAX IS SUBTRACTED BEFORE EVERY `exp` AND THAT IS NOT AN OPTIMISATION — it is what stops
 * `exp(large)` becoming an infinity that turns the whole row into NaN. Three passes, all kept, and the
 * first two each end in the combine step. */
static __device__ inline void nn_base__vector__softmax_fp16_fp16_body(uint16_t* out, const uint16_t* values,
                                                       uint64_t length, unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    float part = -NN__KERNELS__INFINITY;
    for (uint64_t i = lane; i < length; i += lanes) {
        const float v = nn__silicon__half_to_float(values[i]);
        if (v > part) part = v;
    }
    const float top = nn__silicon__lanes_max(part);
    nn__reduce__partials sums;                                            /* 1a: the exponentials (floats) as partials */
    nn__reduce__zzpackage_open(&sums);
    for (uint64_t p = lane; p < NN__REDUCE__PARTIALS; p += lanes)
        for (uint64_t i = p; i < length; i += NN__REDUCE__PARTIALS)
            nn__reduce__zzpackage_take(nn__silicon__expf(nn__silicon__half_to_float(values[i]) - top), 1.0f, i, length, 1ull, false, &sums);
    const float total = nn__reduce__zzpackage_close(&sums);
    const float inv = 1.0f / total;
    for (uint64_t i = lane; i < length; i += lanes) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                   nn__silicon__expf(nn__silicon__half_to_float(values[i]) - top) * inv, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

static __device__ inline void nn_base__vector__sigmoid_fp16_fp16_body(uint16_t* out, const uint16_t* values,
                                                       uint64_t length, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const float v = nn__silicon__half_to_float(values[i]);
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(1.0f / (1.0f + nn__silicon__expf(-v)), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⛳ THE FACTOR IS READ OUT OF A BUFFER, NOT OUT OF THE FORM — which is the whole difference from
 * `scale`, and the reason a program can scale by something it just computed.
 * ⛳ WIDE, UNLESS THE OUTPUT COVERS THE FACTOR. A program may scale a buffer by one of its own elements
 * (`o` and `a` the same), and spread over lanes one of them would overwrite `a[which]` before another had
 * read it — so when `a[which]` lies inside `o[0..n)`, one lane runs the loop, reading the factor first.
 * Otherwise every lane reads the factor, which nothing in this launch writes, and takes its own elements.
 * `MEASURED`: serial, this was 0.82 ms at 2048 — 295 of a 35B token's 405 ms, nine a layer. */
static __device__ inline void nn_base__vector__scale_by_element_fp16_fp16_fp16_body(uint16_t* out, const uint16_t* values,
                                                               const uint16_t* factors, uint64_t element,
                                                               uint64_t length, unsigned int* overflowed) {
    const float factor = nn__silicon__half_to_float(factors[element]);
    const bool covers = factors + element >= (const uint16_t*)out && factors + element < (const uint16_t*)out + length;
    if (covers && nn__kernels__zzprivate_first() != 0ull) return;
    const uint64_t first = covers ? 0ull : nn__kernels__zzprivate_first();
    const uint64_t stride = covers ? 1ull : nn__kernels__zzprivate_stride();
    for (uint64_t i = first; i < length; i += stride) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                   nn__silicon__half_to_float(values[i]) * factor, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* Row `r` of `x` (`n` halves a row) times `a[r]` into row `r` of `o` (NN-234) — each element `scale_at`'s with `which`
 * the row, to the bit; `o` may be `x`, and `a` lies in neither. */
static __device__ inline void nn_base__matrix__scale_by_element_body(uint16_t* out, const uint16_t* values, const uint16_t* a, uint64_t length,
                                                                 uint64_t rows, unsigned int* overflowed) {
    for (uint64_t ie = nn__kernels__zzprivate_first(); ie < rows * length; ie += nn__kernels__zzprivate_stride()) {
        const uint64_t r = ie / length;
        bool hit = false;
        out[ie] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(values[ie]) * nn__silicon__half_to_float(a[r]), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ── THE TWO NESTED-LOOP ONES IN THIS FILE ──────────────────────────────────────────────────────── */

static __device__ inline void nn_base__matrix__transpose_body(uint16_t* out, const uint16_t* source,
                                                                uint64_t rows, uint64_t columns) {
    for (uint64_t c = 0ull; c < columns; ++c)
        for (uint64_t r = 0ull; r < rows; ++r)
            out[c * rows + r] = source[r * columns + c];
}

/* ⭐ A ROW REORDER'S MARKS, WIDE: a lane a row `i` of the order, writing one more than `i` into `mark[p − 1]` for the place
 * `p` that row names; 0 a place no row names. `mark` comes cleared. A place below 0 raises NMOR and one past `places`
 * NMPL, and is passed over. Two rows naming one place race for its mark, and `row_check` finds them. */
static __device__ inline void nn_base__matrix__row_mark_body(uint32_t* mark, uint64_t places, const int32_t* order,
                                                              uint64_t rows, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < rows; i += nn__kernels__zzprivate_stride()) {
        const int32_t p = order[i];
        if (p < 0) *overflowed = (unsigned int)NN__MATRIX__FAULT_ORDER;
        else if ((uint64_t)p > places) *overflowed = (unsigned int)NN__MATRIX__FAULT_PLANE;
        else if (p != 0) mark[(uint64_t)p - 1ull] = (uint32_t)(i + 1ull);
    }
}

/* ⭐ A ROW REORDER'S PLACES NAMED ONCE EACH, CHECKED WIDE ON THE MARKS — ⚖ 2026-12-06 *"validate the uniqueness of every
 * value except 0"* · *"go with option 2, in the verb"*: a row reads back the mark of the place it names, and finding
 * another row's there raises NMDU. ⛳ IT IS EXACT WHICHEVER LANE WON THE MARK: a row alone at its place reads its own mark
 * back, and of two rows naming one place at most one can — so every place named twice raises, with no atomics and nothing
 * read on the host. */
static __device__ inline void nn_base__matrix__row_check_body(const uint32_t* mark, uint64_t places, const int32_t* order,
                                                               uint64_t rows, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < rows; i += nn__kernels__zzprivate_stride()) {
        const int32_t p = order[i];
        if (p > 0 && (uint64_t)p <= places && mark[(uint64_t)p - 1ull] != (uint32_t)(i + 1ull))
            *overflowed = (unsigned int)NN__MATRIX__FAULT_DUPLICATE;
    }
}

/* A row reorder's rows put in place: out's row `r` the source's row `mark[r] − 1`, `row` halves each — TurboQuant's codes
 * or scales, fp16's or fp32's values as halves — and zeros where no row was marked. */
static __device__ inline void nn_base__matrix__row_place_body(uint16_t* out, const uint16_t* source, const uint32_t* mark,
                                                               uint64_t places, uint64_t row) {
    for (uint64_t e = nn__kernels__zzprivate_first(); e < places * row; e += nn__kernels__zzprivate_stride()) {
        const uint32_t m = mark[e / row];
        out[e] = m == 0u ? (uint16_t)0u : source[(uint64_t)(m - 1u) * row + e % row];
    }
}

/* A row replace's rows put in place: out's row `r` the source's row `mark[r] − 1` where a row marked it, `row` halves each —
 * TurboQuant's codes or scales, fp16's, tqfp16's or fp32's values as halves — and a row no row marked left as it is. */
static __device__ inline void nn_base__matrix__row_put_body(uint16_t* out, const uint16_t* source, const uint32_t* mark,
                                                             uint64_t places, uint64_t row) {
    for (uint64_t e = nn__kernels__zzprivate_first(); e < places * row; e += nn__kernels__zzprivate_stride()) {
        const uint32_t m = mark[e / row];
        if (m != 0u) out[e] = source[(uint64_t)(m - 1u) * row + e % row];
    }
}

/* ⭐ WIDE, AND IT NEEDS NO COMBINE STEP: a lane owns whole output columns, and for each row neighbouring
 * lanes read neighbouring weights while all of them read the same `x[r]`. */
static __device__ inline void nn_base__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16_body(uint16_t* out,
                                                                        const uint16_t* weights,
                                                                        const uint16_t* values,
                                                                        uint64_t rows, uint64_t columns,
                                                                        unsigned int* overflowed) {
    for (uint64_t c = nn__kernels__zzprivate_first(); c < columns; c += nn__kernels__zzprivate_stride()) {
        const float sum = nn__reduce__zzpackage_partials_alone(weights + c, 0, columns, values, 0, 1ull, false, rows);   /* 1a */
        bool hit = false;
        out[c] = nn__primitives__zzpackage_float_to_half(sum, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ A TURBOQUANT TABLE'S ROWS MIXED — `out[c] = Σ_r values[r] · scale_r · level(code_r,c)`, ⚖ 2026-12-08 NN-262's value
 *   mix: the rows as stored, read down a column each lane and never decoded, so the answer is in the pack's basis
 *   (Σ_r values_r · R·w_r = R·(Wᵀ·values)). The sums in fp32; a row past what the rooms hold ends the column. At 16 bits
 *   the code is the half and there is no scale. The reference shape: a column a lane, its unit found by a division. */
static __device__ inline void nn_base__vector__matrix_transpose_multiply_vector_tq_fp16_tqfp16_body(uint16_t* out,
                                                                        const uint8_t* weights, uint64_t weights_room,
                                                                        const uint8_t* scales, uint64_t scales_room,
                                                                        const uint16_t* values, uint64_t bits,
                                                                        uint64_t rows, uint64_t columns,
                                                                        unsigned int* overflowed) {
    const uint64_t per = nn__turboquant__values_per_container(bits), row_bytes = nn__turboquant__row_bytes(bits, columns);
    const uint64_t rows_held = row_bytes == 0ull ? 0ull : weights_room / row_bytes, scales_held = scales_room / 2ull;
    const uint32_t mask = nn__turboquant__zzpackage_mask(bits);
    for (uint64_t c = nn__kernels__zzprivate_first(); c < columns; c += nn__kernels__zzprivate_stride()) {
        const uint64_t u = c / per, shift = bits * (c - u * per);
        uint64_t n = rows < rows_held ? rows : rows_held;                 /* the rows the rooms hold */
        if (bits != 16ull && scales_held < n) n = scales_held;
        float sum = 0.0f;                                                /* nn's order (1a) over the rows, a float term a unit */
        nn__reduce__partials partials;
        nn__reduce__zzpackage_open(&partials);
        for (uint64_t r = 0ull; r < n; ++r) {
            const uint8_t* row_base = weights + r * row_bytes;
            const uint32_t unit = (uint32_t)row_base[u * 2ull] | ((uint32_t)row_base[u * 2ull + 1ull] << 8);
            const float scale = bits == 16ull ? 1.0f : nn__silicon__half_to_float(
                                    (uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
            nn__reduce__zzpackage_step(nn_base__float__multiply(nn__turboquant__zzpackage_level(bits, (unit >> (uint32_t)shift) & mask), scale),
                                       nn__silicon__half_to_float(values[r]), r, n, 1ull, &partials, &sum);
        }
        bool hit = false;
        out[c] = nn__primitives__zzpackage_float_to_half(sum, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ── THE THREE THAT ANSWER A NUMBER RATHER THAN FILLING A BUFFER ─────────────────────────────────
 * ⛳ THEY RETURN, WHERE THE OTHERS WRITE — and on the card that becomes a one-element output the host
 * reads back. The verb's own answer node is built above this line and stays there, so what crosses is
 * a float or an index and never a `sys__heap_node`. */

/* ⭐ WIDE OVER ONE BLOCK, AND THE FIRST INDEX OF THE LARGEST STILL WINS. Each lane walks its items upward
 *   keeping its own first-largest; the combine step finds the largest of those, and then the smallest
 *   index holding it — a largest of negated indices, exact while an index fits a float's 24 bits. Past
 *   that the first lane walks the whole vector alone. A NaN is never chosen; the serial loop chose index
 *   0 when the NaN was item 0, and nothing else. */
#define NN__KERNELS__INDEX_EXACT (1ull << 24)
static __device__ inline uint64_t nn_base__result__argmax_fp16_body(const uint16_t* values, uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    if (length > NN__KERNELS__INDEX_EXACT) {
        uint64_t best_i = 0ull;
        float    best_v = nn__silicon__half_to_float(values[0]);
        if (lane == 0ull)
            for (uint64_t i = 1ull; i < length; ++i) {
                const float v = nn__silicon__half_to_float(values[i]);
                if (v > best_v) { best_v = v; best_i = i; }
            }
        return best_i;
    }
    uint64_t best_i = length;
    float    best_v = -NN__KERNELS__INFINITY;
    for (uint64_t i = lane; i < length; i += lanes) {
        const float v = nn__silicon__half_to_float(values[i]);
        if (best_i == length ? v == v : v > best_v) { best_v = v; best_i = i; }
    }
    const float top = nn__silicon__lanes_max(best_v);
    const float first = nn__silicon__lanes_max(best_i != length && best_v == top ? -(float)best_i : -NN__KERNELS__INFINITY);
    return first == -NN__KERNELS__INFINITY ? 0ull : (uint64_t)(-first);
}

/* ⭐⭐ THE `k` LARGEST, AND THEIR SOFTMAX — the router's choice, and a sampler's. ⚖ *"we need to have a list of
 *   some sort, which can give us the top k"*. One block: `k` rounds, each the largest value not yet taken, found
 *   the way `argmax` finds it (the first index of the largest; a NaN never chosen). The weights are the
 *   softmax over the `k` values alone, which is exactly HF's router: its softmax over every expert,
 *   top `k`, divided by their sum — the other experts' terms cancel in that division — and a sampler's
 *   top-k distribution before its top-p cut.
 * ⛳ THE INDICES GO WHERE `values` POINTS, `stride` words apart — into the value words of nodes a program
 *   made, eight words to a node — and the weights into `weights` as halves, for `scale_at` to read.
 * ⛳ SIXTY-FOUR PICKS AT MOST: a router takes eight or ten, a sampler's top-k is 20 to 50. The biased router below keeps
 *   sixteen, as its only callers are routers. */
#define NN__VECTOR__TOP_K_MAX 64u
#define NN__VECTOR__ROUTER_K_MAX 16u
/* a router's score function (▶ `nn_base__vector__top_k_scored_body`) */
#define NN__VECTOR__SCORE_GIVEN        0ull
#define NN__VECTOR__SCORE_SIGMOID      1ull
#define NN__VECTOR__SCORE_SQRT_SOFTPLUS 2ull
static __device__ inline void nn__vector__zzprivate_top_k_one(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                             const uint16_t* x, uint64_t n, uint64_t k);
static __device__ inline void nn_base__vector__top_k_body(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                            const uint16_t* x, uint64_t length, uint64_t k) {
    if (nn__silicon__block() != 0u) return;
    nn__vector__zzprivate_top_k_one(values, stride, weights, x, length, k);
}

/* ⭐ THE SAME OVER `rows` ROWS AT ONCE (NN-115 ③): row `u`'s `n` values at `x + u·n`, its picks written from `values +
 * u·values_row` (`stride` apart), its weights from `weights + u·weights_row` — a block a row, each the one-row door's to
 * the bit. A prompt's router a launch a chunk. */
static __device__ inline void nn_base__matrix__top_k_body(uint64_t* values, uint64_t stride, uint64_t values_row, uint16_t* weights,
                                                                 uint64_t weights_row, const uint16_t* x, uint64_t length, uint64_t k,
                                                                 uint64_t rows) {
    for (uint64_t u = nn__silicon__block(); u < rows; u += nn__silicon__blocks())
        nn__vector__zzprivate_top_k_one(values + u * values_row, stride, weights + u * weights_row, x + u * length, length, k);
}

/* One block's `k` largest of one row's (▶ `top_k`), its first lane writing the picks and their weights. */
static __device__ inline void nn__vector__zzprivate_top_k_one(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                             const uint16_t* x, uint64_t length, uint64_t k) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    uint64_t chosen[NN__VECTOR__TOP_K_MAX];
    float    chosen_v[NN__VECTOR__TOP_K_MAX];
    for (uint64_t r = 0ull; r < k; ++r) {
        uint64_t best_i = length;
        float    best_v = -NN__KERNELS__INFINITY;
        for (uint64_t i = lane; i < length; i += lanes) {
            bool taken = false;
            for (uint64_t q = 0ull; q < r; ++q) taken = taken || chosen[q] == i;
            const float v = nn__silicon__half_to_float(x[i]);
            if (taken || v != v) continue;
            if (best_i == length || v > best_v) { best_v = v; best_i = i; }
        }
        const float top = nn__silicon__lanes_max(best_v);
        const float first = nn__silicon__lanes_max(best_i != length && best_v == top ? -(float)(uint32_t)best_i
                                                                                : -NN__KERNELS__INFINITY);
        chosen[r]   = first == -NN__KERNELS__INFINITY ? length : (uint64_t)(-first);
        chosen_v[r] = top;
    }
    if (lane != 0ull) return;
    float sum = 0.0f;
    for (uint64_t r = 0ull; r < k; ++r) sum += nn__silicon__expf(chosen_v[r] - chosen_v[0]);
    for (uint64_t r = 0ull; r < k; ++r) {
        values[r * stride] = chosen[r];
        bool hit = false;
        weights[r] = nn__primitives__zzpackage_float_to_half(nn__silicon__expf(chosen_v[r] - chosen_v[0]) / sum, &hit);
    }
}

/* ⭐ THE REPETITION PENALTY — each token id among the first `count` of `ids` (`stride` words apart, as `top_k` writes
 *   them) has its logit divided by `penalty` when positive and multiplied by it otherwise, once however often it
 *   appears: HF's rule. A lane an id, and an id an earlier lane holds is left to that lane, so no logit is penalised
 *   twice and no two lanes write one element. Ids past `n` are skipped. */
static __device__ inline void nn_base__vector__penalize_body(uint16_t* values, uint64_t length, const uint64_t* ids, uint64_t stride,
                                                               uint64_t count, float penalty, unsigned int* overflowed) {
    for (uint64_t j = nn__kernels__zzprivate_first(); j < count; j += nn__kernels__zzprivate_stride()) {
        const uint64_t id = ids[j * stride];
        bool again = id >= length;
        for (uint64_t q = 0ull; q < j; ++q) again |= ids[q * stride] == id;    /* no early exit: the reads are independent */
        if (again) continue;
        const float v = nn__silicon__half_to_float(values[id]);
        bool hit = false;
        values[id] = nn__primitives__zzpackage_float_to_half(v > 0.0f ? v / penalty : v * penalty, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

#if defined(__OPENCL_C_VERSION__)
/* ⛳ AN OPENCL CARD'S 64-BIT PRODUCT FROM ITS 32-BIT HALVES — `a * b` mod 2^64, the same number. Qualcomm's OpenCL
 *   compiler gets a 64-bit product by a constant wrong above its 48th bit, whatever the optimisation — 0x123456789ABCDEF1
 *   times 12345 came back 0xE14BAB71DDDAD3A9 for 0xDDDDDDDDDDDAD3A9 — and the same product by a factor it cannot see,
 *   and this one, right (`MEASURED` the Adreno 660, measurements/2026-11-11_nn187_adreno_family_razer_edge.md). The other
 *   compilers keep the plain product: these lines in GCC's unit moved its inlining elsewhere (x86_avx2's DeltaNet gates
 *   called the half's rounding they had inlined). */
static __device__ inline uint64_t nn__vector__zzprivate_times(uint64_t first, uint64_t second) {
    const uint64_t al = first & 0xFFFFFFFFull, ah = first >> 32, bl = second & 0xFFFFFFFFull, bh = second >> 32;
    return al * bl + ((ah * bl + al * bh) << 32);
}
#define NN__VECTOR__ZZPRIVATE_TIMES(a, b)  nn__vector__zzprivate_times((a), (b))
#else
#define NN__VECTOR__ZZPRIVATE_TIMES(a, b)  ((a) * (b))
#endif

/* splitmix64's finaliser: 64 bits from 64, every input bit reaching every output bit. */
static __device__ inline uint64_t nn__vector__zzprivate_mix(uint64_t out) {
    out += 0x9E3779B97F4A7C15ull;
    out = NN__VECTOR__ZZPRIVATE_TIMES(out ^ (out >> 30), 0xBF58476D1CE4E5B9ull);
    out = NN__VECTOR__ZZPRIVATE_TIMES(out ^ (out >> 27), 0x94D049BB133111EBull);
    return out ^ (out >> 31);
}

/* ⭐ ONE DRAW FROM `k` WEIGHTS, LARGEST FIRST — `top_k`'s — after the top-p cut: the fewest leading weights whose share
 *   of the whole reaches `top_p` are kept, and one is drawn in proportion among them. Answers its place in `w`.
 * ⛳ THE RANDOM NUMBER IS A FUNCTION OF `seed` AND `pos` ALONE — a counter hashed, not a generator's state — so a seed
 *   replays a conversation's draws exactly, on any family, and nothing is carried from one call to the next. Its 24
 *   bits make a float in [0, 1) exactly. */
static __device__ inline uint64_t nn_base__result__draw_body(const uint16_t* weight, uint64_t k, float top_p, uint64_t seed,
                                                               uint64_t position) {
    float all = 0.0f;
    for (uint64_t j = 0ull; j < k; ++j) all += nn__silicon__half_to_float(weight[j]);
    uint64_t keep = k;
    float run = 0.0f;
    for (uint64_t j = 0ull; j < k; ++j) {
        run += nn__silicon__half_to_float(weight[j]);
        if (run >= top_p * all) { keep = j + 1ull; break; }
    }
    float kept = 0.0f;
    for (uint64_t j = 0ull; j < keep; ++j) kept += nn__silicon__half_to_float(weight[j]);
    const float u = (float)(nn__vector__zzprivate_mix(seed ^ nn__vector__zzprivate_mix(position)) >> 40) * (1.0f / 16777216.0f);
    const float target = u * kept;
    float at = 0.0f;
    for (uint64_t j = 0ull; j < keep; ++j) {
        at += nn__silicon__half_to_float(weight[j]);
        if (target < at) return j;
    }
    return keep - 1ull;
}

static __device__ inline float nn_base__result__dot_product_fp16_fp16_body(const uint16_t* first,
                                                                   const uint16_t* second, uint64_t length) {
    return nn__reduce__zzpackage_partials(first, 0, 1ull, second, 0, 1ull, false, length);   /* 1a */
}

static __device__ inline float nn_base__result__element_at_body(const uint16_t* values, uint64_t index) {
    return nn__silicon__half_to_float(values[index]);
}

/* ── SWIGLU ─────────────────────────────────────────────────────────────────────────────────────── */
/* ⛳ THE CLAMP AT ±88 IS NOT TIDINESS: `expf(-x)` overflows a float below about -88, so an unclamped
 * gate turns one activation into an infinity and the row into NaN. It is part of the arithmetic. The exponential in every
 * SiLU here is nn's own (▶ `float.cuh`), so a card's activation is a CPU's to the bit. */
static __device__ inline void nn_base__vector__silu_multiply_body(uint16_t* out, const uint16_t* gate,
                                                              const uint16_t* up, uint64_t length,
                                                              unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const float raw     = nn__silicon__half_to_float(gate[i]);
        const float clamped = (raw < -88.0f) ? -88.0f : ((raw > 88.0f) ? 88.0f : raw);
        const float silu    = clamped / (1.0f + nn_base__float__exp(-clamped));
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                   silu * nn__silicon__half_to_float(up[i]), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ SEVERAL SWIGLUS IN ONE LAUNCH, each pair's gate and up side by side as a MoE's gate_up rows leave them:
 *   `o[p·n + j] = silu(gu[p·2n + j]) · gu[p·2n + n + j]` for `pairs` of `n` — the combine above, `pairs` times. */
static __device__ inline void nn_base__matrix__silu_multiply_body(uint16_t* out, const uint16_t* gu, uint64_t pairs, uint64_t length,
                                                           unsigned int* overflowed) {
    const uint64_t all = pairs * length;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < all; i += nn__kernels__zzprivate_stride()) {
        const uint64_t p = i / length, j = i - p * length;
        const float raw     = nn__silicon__half_to_float(gu[p * 2ull * length + j]);
        const float clamped = (raw < -88.0f) ? -88.0f : ((raw > 88.0f) ? 88.0f : raw);
        const float silu    = clamped / (1.0f + nn_base__float__exp(-clamped));
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(silu * nn__silicon__half_to_float(gu[p * 2ull * length + length + j]), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ── THE DELTANET THREE — WIDE, EACH WITH ITS OWN ARGUMENT ─────────────────────────────────────────
 * ⛳ `rank_1_update` and `conv_step` both CARRY STATE FORWARD, so a lane per index is right only where no
 * index reads what another writes. Each of the three says why that holds for it, beside its body. */

/* ⛳ A LANE PER ELEMENT OF `S`: `S[i][j] <- g·S[i][j] + k[i]·d[j]` reads and writes that one element and
 *   nothing else of `S`, and `k` and `d` are only read. */
static __device__ inline void nn_base__matrix__decay_add_outer_body(float* state, const uint16_t* key,
                                                                      const uint16_t* delta, float decay,
                                                                      uint64_t key_dimension, uint64_t value_dimension) {
    const uint64_t n = key_dimension * value_dimension;
    for (uint64_t e = nn__kernels__zzprivate_first(); e < n; e += nn__kernels__zzprivate_stride()) {
        const uint64_t i = e / value_dimension, j = e - i * value_dimension;
        state[e] = decay * state[e] + nn__silicon__half_to_float(key[i]) * nn__silicon__half_to_float(delta[j]);
    }
}

/* ⛳ A LANE PER OUTPUT COLUMN `j`, summing down the key axis: neighbouring lanes read neighbouring floats
 *   of each row of `S`. `o` must not overlap `x` — a lane writing `o[j]` would change an `x` another lane
 *   has yet to read — and no caller passes one for the other. */
static __device__ inline void nn_base__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16_body(uint16_t* out, const float* state,
                                                                const uint16_t* values, uint64_t key_dimension,
                                                                uint64_t value_dimension, unsigned int* overflowed) {
    for (uint64_t j = nn__kernels__zzprivate_first(); j < value_dimension; j += nn__kernels__zzprivate_stride()) {
        float sum = 0.0f;                                                /* nn's order (1a) over the keys, a float term a unit */
        nn__reduce__partials partials;
        nn__reduce__zzpackage_open(&partials);
        for (uint64_t i = 0ull; i < key_dimension; ++i)
            nn__reduce__zzpackage_step(state[i * value_dimension + j], nn__silicon__half_to_float(values[i]), i, key_dimension, 1ull, &partials, &sum);
        bool hit = false;
        out[j] = nn__primitives__zzpackage_float_to_half(sum, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⛳ A LANE PER CHANNEL: every channel owns its own window, so the read of the window and its slide — the
 *   write to the state this step just read — are ordered inside one lane and no other lane touches them. */
static __device__ inline void nn_base__deltanet__conv_step_body(uint16_t* out, uint16_t* window,
                                                                  const uint16_t* weight, const uint16_t* values,
                                                                  uint64_t channels, unsigned int* overflowed) {
    for (uint64_t c = nn__kernels__zzprivate_first(); c < channels; c += nn__kernels__zzprivate_stride()) {
        const uint16_t* wc = weight + c * NN__DELTANET__CONV_TAPS;
        uint16_t*       sc = window + c * NN__DELTANET__CONV_WINDOW;
        const float xc = nn__silicon__half_to_float(values[c]);
        float acc = 0.0f;                                                /* one chain in the taps' order */
        for (unsigned t = 0u; t < NN__DELTANET__CONV_WINDOW; ++t)
            acc = nn_base__float__multiply_add(nn__silicon__half_to_float(wc[t]), nn__silicon__half_to_float(sc[t]), acc);
        acc = nn_base__float__multiply_add(nn__silicon__half_to_float(wc[NN__DELTANET__CONV_WINDOW]), xc, acc);
        bool hit = false;
        out[c] = nn__primitives__zzpackage_float_to_half(acc / (1.0f + nn__silicon__expf(-acc)), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        for (unsigned t = 0u; t + 1u < NN__DELTANET__CONV_WINDOW; ++t) sc[t] = sc[t + 1u];
        sc[NN__DELTANET__CONV_WINDOW - 1u] = values[c];
    }
}

/* One value head's step: its state `Sh`, its `q`, `k`, `v` and `zh`, its write strength and decay, and the output
 * gate's function `gate` (`NN__DELTANET__GATE_*`). A block runs it with every lane, so each lane reaches both folds.
 * ⛳ Shared by the one-position door and the T-position ones, so they do the same arithmetic. */
static __device__ inline void nn__deltanet__zzprivate_step_head(float* Sh, const uint16_t* query, const uint16_t* key,
                                                                const uint16_t* vector, const uint16_t* zh, float beta_h,
                                                                float g_h, const uint16_t* weight, uint16_t* oh,
                                                                uint64_t d, unsigned int gate, bool* hit_out) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    /* ⭐ nn's ORDER (NN-290, ⚖ 2026-12-18 "the deltanet fma form"): the norms and every dot over the head in nn's order
     *   (1a, ▶ `nn__reduce__zzpackage_partials`) — q·q and k·k by the block, a column's Sᵀk and Sᵀq by its lane alone, the
     *   readout's squares in the columns' order — and the step's products and sums written as they round:
     *     kv_j = Σ_i S_ij · k_i                                  (S as it stands, before its decay)
     *     δ_j  = (v_j − (e^g · kv_j) · inv_k) · β                (each product rounded, left to right)
     *     S_ij ← fma(k_i · inv_k, δ_j, e^g · S_ij)               (kn_i = k_i · inv_k and e^g · S_ij each rounded first)
     *     o_j  = Σ_i S_ij · q_i over the new state, · inv_q, rounded to a half */
    const float inv_q = 1.0f / nn__silicon__sqrtf(nn__reduce__zzpackage_partials(query, 0, 1ull, 0, 0, 0ull, true, d) + 1e-6f) / nn__silicon__sqrtf((float)d);
    const float inv_k = 1.0f / nn__silicon__sqrtf(nn__reduce__zzpackage_partials(key, 0, 1ull, 0, 0, 0ull, true, d) + 1e-6f);
    const float decay = nn__silicon__expf(g_h);
    const float b = beta_h;
    bool hit = false;
    for (uint64_t j = lane; j < d; j += lanes) {
        const float kv = nn__reduce__zzpackage_partials_alone(0, Sh + j, d, key, 0, 1ull, false, d);
        const float delta = nn_base__float__multiply(nn_base__float__add(nn__silicon__half_to_float(vector[j]),
                                -nn_base__float__multiply(nn_base__float__multiply(decay, kv), inv_k)), b);
        float o = 0.0f;
        nn__reduce__partials partials;
        nn__reduce__zzpackage_open(&partials);
        for (uint64_t i = 0ull; i < d; ++i) {
            const float s = nn_base__float__multiply_add(nn_base__float__multiply(nn__silicon__half_to_float(key[i]), inv_k), delta,
                                                         nn_base__float__multiply(decay, Sh[i * d + j]));
            Sh[i * d + j] = s;
            nn__reduce__zzpackage_step(s, nn__silicon__half_to_float(query[i]), i, d, 1ull, &partials, &o);
        }
        oh[j] = nn__primitives__zzpackage_float_to_half(o * inv_q, &hit);
    }
    const float scale = 1.0f / nn__silicon__sqrtf(nn__reduce__zzpackage_owned_squares(oh, d) / (float)d + 1e-6f);
    for (uint64_t j = lane; j < d; j += lanes) {
        const float zr = nn__silicon__half_to_float(zh[j]);
        const float zc = (zr < -88.0f) ? -88.0f : ((zr > 88.0f) ? 88.0f : zr);
        const float gz = gate == NN__DELTANET__GATE_SIGMOID ? 1.0f / (1.0f + nn__silicon__expf(-zc))
                                                            : zc / (1.0f + nn__silicon__expf(-zc));
        oh[j] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(oh[j]) * scale
                    * nn__silicon__half_to_float(weight[j]) * gz, &hit);
    }
    if (hit) *hit_out = true;
}

/* ⭐⭐ ONE DELTANET STEP, EVERY HEAD, ONE LAUNCH — ⚖ *"i thought we would do a single opcode for the deltanet to
 *   reduce fragmentation"*. What the head loop did in eleven verbs a head, as one body: for value head `h`
 *   (its key head `h / (v_heads / k_heads)`), with `q`, `k`, `v` cut from the conv's output —
 *     kn = k / |k| · qs = q / |q| / √d        (l2norm, eps 1e-6 under the root, as `l2norm`)
 *     δ  = (v − e^g · Sᵀkn) · β               (the state read before its decay, then decayed: HF's order)
 *     S  ← e^g · S + kn δᵀ
 *     o  = rmsnorm(Sᵀqs) · w · silu(z)         (eps 1e-6 in the mean, z clamped at ±88, as the verbs; σ(z) in
 *                                              `nn__matrix__delta_update_readout_rmsnorm_gate` where its gate says so)
 *   ⛳ A BLOCK A HEAD AND A LANE A COLUMN `j` OF ITS STATE (`j = lane, lane + lanes, …`): the lane reads and
 *   writes its columns alone, so the update races with nothing, and `kn[i]`, `qs[i]` are formed from `k`, `q`
 *   as each is needed — their norms come from the fold, which hands every lane the sum — so nothing is
 *   staged between lanes and no barrier is needed outside the fold. The readout is written to `out` before
 *   the norm that needs all of it, and read back by the same lane to be normed and gated: a half between the
 *   two, as the readout verb rounded it; everything else stays fp32. */
static __device__ inline void nn_base__vector__delta_update_readout_rmsnorm_gate_body(float* state, const uint16_t* convolved, const uint16_t* z,
                                                             const uint16_t* beta, const uint16_t* gate, const uint16_t* weight,
                                                             uint16_t* out, uint64_t key_heads, uint64_t value_heads,
                                                             uint64_t head_dimension, unsigned int* overflowed) {
    const uint64_t d = head_dimension, rep = value_heads / key_heads;
    bool hit = false;
    for (uint64_t h = nn__silicon__block(); h < value_heads; h += nn__silicon__blocks())
        nn__deltanet__zzprivate_step_head(state + h * d * d, convolved + (h / rep) * d, convolved + key_heads * d + (h / rep) * d,
                                          convolved + 2ull * key_heads * d + h * d, z + h * d, nn__silicon__half_to_float(beta[h]),
                                          nn__silicon__half_to_float(gate[h]), weight, out + h * d, d, NN__DELTANET__GATE_SILU, &hit);
    if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
}

/* ── THE EXPERT MATVEC ───────────────────────────────────────────────────────────────────────────── */
/* ⭐⭐ WIDE: ONE BLOCK PER ROW, LANES ALONG THE ROW — a lane a partial of the row's units of two halves, the row's answer the
 * partials' halving tree (NN-290 ①, ▶ `nn__reduce__zzpackage_partials`), and lane 0 writes it.
 * ⛳ THE ROW LOOP IS STRIDED BY BLOCKS, so fewer blocks than rows still covers every row, and the host's one
 * lane of one block is the serial loop this body was. Every lane of a block runs the same number of rows,
 * which is what lets the combine step wait for all of them. */
/* ⛳ AND THE MOST BLOCKS A WIDE DOOR STARTS: few enough that each of the matvec's blocks serves many rows
 *   with its slice of `x`, enough to keep every compute unit busy. `MEASURED` on gfx906 at the 7B's gate/up
 *   shape, 60..3840 blocks: rising to a plateau at 960-1920. */
#ifndef NN__KERNELS__BLOCKS_MAX
#define NN__KERNELS__BLOCKS_MAX 960u
#endif

/* A row of `W` against the input in nn's order (NN-290 ①: the row's units of two halves dealt to the partials, each a chain
 * from +0, the halving tree), by one lane alone, reading the row in order (▶ `nn__reduce__zzpackage_stream`). */
static __device__ inline float nn__expert__zzprivate_fp16_dot(const uint16_t* row, const uint16_t* values, uint64_t columns) {
    return nn__reduce__zzpackage_stream(row, 0, 1ull, values, 0, 1ull, false, columns);
}
/* ⭐ THE ROWS OF `W` A BLOCK TAKES AT ONCE: on a block of at least 64 lanes, lane `p` makes partial `p` of each of eight rows'
 *   dots with one input row — its units p, p + 64, …, so a step's lanes read neighbouring units of a row — and nn's tree over
 *   the lanes (`lanes_trees`) ends the eight at once; on fewer lanes (the host's one), a lane a dot. */
#define NN__KERNELS__ROWS_AT_ONCE 8u
#define NN__KERNELS__STEPS_AHEAD 4u
static __device__ inline void nn__expert__zzprivate_fp16_rows(uint16_t* out, const uint16_t* weights, const uint16_t* xt, uint64_t r0,
                                                              uint32_t m, uint64_t columns, unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane();
    float chain[NN__KERNELS__ROWS_AT_ONCE];
    for (uint32_t k = 0u; k < NN__KERNELS__ROWS_AT_ONCE; ++k) chain[k] = 0.0f;
    /* four steps' halves loaded before the first is added, so the loads wait together; then each step's, in order */
    if (lane < NN__REDUCE__PARTIALS)
        for (uint64_t i0 = 2ull * lane; i0 < columns; i0 += 2ull * NN__REDUCE__PARTIALS * NN__KERNELS__STEPS_AHEAD) {
            uint16_t xh[NN__KERNELS__STEPS_AHEAD][2], wh[NN__KERNELS__STEPS_AHEAD][NN__KERNELS__ROWS_AT_ONCE][2];
            NN__REDUCE__UNROLL
            for (uint32_t a = 0u; a < NN__KERNELS__STEPS_AHEAD; ++a) {
                const uint64_t i = i0 + 2ull * NN__REDUCE__PARTIALS * a;
                NN__REDUCE__UNROLL
                for (uint32_t e = 0u; e < 2u; ++e) {
                    xh[a][e] = i + e < columns ? xt[i + e] : (uint16_t)0u;
                    NN__REDUCE__UNROLL
                    for (uint32_t k = 0u; k < NN__KERNELS__ROWS_AT_ONCE; ++k)
                        wh[a][k][e] = k < m && i + e < columns ? weights[(r0 + k) * columns + i + e] : (uint16_t)0u;
                }
            }
            NN__REDUCE__UNROLL
            for (uint32_t a = 0u; a < NN__KERNELS__STEPS_AHEAD; ++a) {
                const uint64_t i = i0 + 2ull * NN__REDUCE__PARTIALS * a;
                NN__REDUCE__UNROLL
                for (uint32_t e = 0u; e < 2u; ++e)
                    if (i + e < columns) {
                        const float x = nn__silicon__half_to_float(xh[a][e]);
                        NN__REDUCE__UNROLL
                        for (uint32_t k = 0u; k < NN__KERNELS__ROWS_AT_ONCE; ++k)
                            if (k < m) chain[k] = nn_base__float__multiply_add(nn__silicon__half_to_float(wh[a][k][e]), x, chain[k]);
                    }
            }
        }
    nn__silicon__lanes_trees(chain, m);
    if (lane == 0ull)
        for (uint32_t k = 0u; k < m; ++k) {
            bool hit = false;
            out[k] = nn__primitives__zzpackage_float_to_half(chain[k], &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
}

static __device__ inline void nn_base__expert__multiply_fp16_body(uint16_t* out, const uint16_t* weights,
                                                                    const uint16_t* values, uint64_t rows,
                                                                    uint64_t columns, unsigned int* overflowed) {
    if (NN__REDUCE__PARTIALS != 64ull || nn__silicon__lanes() < NN__REDUCE__PARTIALS) {
        for (uint64_t r = nn__kernels__zzprivate_first(); r < rows; r += nn__kernels__zzprivate_stride()) {   /* a lane a row */
            bool hit = false;
            out[r] = nn__primitives__zzpackage_float_to_half(nn__expert__zzprivate_fp16_dot(weights + r * columns, values, columns), &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
        return;
    }
    for (uint64_t g = nn__silicon__block(); g * NN__KERNELS__ROWS_AT_ONCE < rows; g += nn__silicon__blocks()) {
        const uint64_t r0 = g * NN__KERNELS__ROWS_AT_ONCE;
        const uint32_t m = rows - r0 < NN__KERNELS__ROWS_AT_ONCE ? (uint32_t)(rows - r0) : NN__KERNELS__ROWS_AT_ONCE;
        nn__expert__zzprivate_fp16_rows(out + r0, weights, values, r0, m, columns, overflowed);
    }
}

/* ⭐ THE SAME OVER `length` INPUT ROWS AT ONCE (NN-115 ③): `out[t · rows + r] = W[r] · x[t]`, each dot the one-row
 * door's to the bit — a block eight rows of `W` against one input row, the blocks at work at once on the same rows. */
static __device__ inline void nn_base__expert__multiply_fp16_rows_body(uint16_t* out, const uint16_t* weights,
                                                                         const uint16_t* values, uint64_t rows,
                                                                         uint64_t columns, uint64_t length, unsigned int* overflowed) {
    if (NN__REDUCE__PARTIALS != 64ull || nn__silicon__lanes() < NN__REDUCE__PARTIALS) {
        for (uint64_t d = nn__kernels__zzprivate_first(); d < rows * length; d += nn__kernels__zzprivate_stride()) {
            const uint64_t r = d / length, t = d - r * length;
            bool hit = false;
            out[t * rows + r] = nn__primitives__zzpackage_float_to_half(
                nn__expert__zzprivate_fp16_dot(weights + r * columns, values + t * columns, columns), &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
        return;
    }
    const uint64_t groups = (rows + NN__KERNELS__ROWS_AT_ONCE - 1ull) / NN__KERNELS__ROWS_AT_ONCE;
    for (uint64_t b = nn__silicon__block(); b < groups * length; b += nn__silicon__blocks()) {
        const uint64_t g = b / length, t = b - g * length, r0 = g * NN__KERNELS__ROWS_AT_ONCE;
        const uint32_t m = rows - r0 < NN__KERNELS__ROWS_AT_ONCE ? (uint32_t)(rows - r0) : NN__KERNELS__ROWS_AT_ONCE;
        nn__expert__zzprivate_fp16_rows(out + t * rows + r0, weights, values + t * columns, r0, m, columns, overflowed);
    }
}

/* ── ROPE AND ATTENTION, ONE POSITION AT A TIME ─────────────────────────────────────────────────── */

/* ⭐ THE ROTATION OF EVERY HEAD AT ONE POSITION, WIDE: item `i` is one pair — head `i / (d/2)`, and its
 *   element `j` with its partner `j + d/2` — so each item reads its two and writes its two, and `o` may be
 *   `x`. `cs` is the position's `d/2` cosines then its `d/2` sines, in fp32. It is HF's `rotate_half`:
 *   `x·cos + rotate_half(x)·sin`, with the same cosine for both halves of a head. */
static __device__ inline void nn_base__vector__rotate_halves_body(uint16_t* out, const uint16_t* values, const float* angles,
                                                    uint64_t heads, uint64_t head_dimension, unsigned int* overflowed) {
    const uint64_t pairs = head_dimension / 2ull, n = heads * pairs;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < n; i += nn__kernels__zzprivate_stride()) {
        const uint64_t at = (i / pairs) * head_dimension + i % pairs;
        const float a = nn__silicon__half_to_float(values[at]), b = nn__silicon__half_to_float(values[at + pairs]);
        const float c = angles[i % pairs], s = angles[pairs + i % pairs];
        bool hit = false;
        out[at] = nn__primitives__zzpackage_float_to_half(a * c - b * s, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        hit = false;
        out[at + pairs] = nn__primitives__zzpackage_float_to_half(b * c + a * s, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ THE ANGLES OF ONE POSITION, WIDE: item `i` is pair `i` of a head, and `cs` gets its cosine at `i`
 *   and its sine at `d/2 + i`. HF's rotary in fp32: the frequency `theta^(-2i/d)`, the angle
 *   `position * frequency`.
 * ⛳ THE FREQUENCY IS `r^i` WITH `r = theta^(-2/d)`, MULTIPLIED UP, and not `exp(-2i/d · log theta)`. The
 *   angle is the position times the frequency, so every ulp the frequency is off is multiplied by the
 *   position: `log theta` is about 13.8 for Qwen's base, its rounding times `2i/d` near 1 is ~7 ulps, and
 *   at position 100,000 that was 0.07 rad on the fastest pairs (`MEASURED` against the angle in
 *   double). `r`'s exponent is small, so `r` is good to about an ulp; each multiply adds half an ulp, but
 *   the angle shrinks as `r^i` while that error grows as `i`, and the product peaks near `i = 5` at about
 *   HF's own fp32 error. */
static __device__ inline void nn_base__vector__rope_angles_body(float* angles, uint64_t position, float theta,
                                                           uint64_t head_dimension) {
    const uint64_t pairs = head_dimension / 2ull;
    /* ⛔ THE WIDTH IS CONVERTED FROM 32 BITS, AND ON PURPOSE: the MI50's OpenCL compiler stops with
     *   "unsupported libcall legalization" on a 64-bit integer made a float in this expression (`MEASURED`
     * the program does not build). The width is at most 2^20, so 32 bits hold it exactly. */
    const float r = nn__silicon__expf(-2.0f / (float)(uint32_t)head_dimension * nn__silicon__logf(theta));
    for (uint64_t i = nn__kernels__zzprivate_first(); i < pairs; i += nn__kernels__zzprivate_stride()) {
        float frequency = 1.0f;
        for (uint64_t k = 0ull; k < i; ++k) frequency *= r;
        const float angle = (float)position * frequency;
        angles[i] = nn__silicon__cosf(angle);
        angles[pairs + i] = nn__silicon__sinf(angle);
    }
}

/* ⭐⭐ ATTENTION FOR ONE QUERY OVER `length` POSITIONS, IN TWO BODIES, AND THE LAUNCH BETWEEN THEM IS THE
 *   POINT. The weights of every position are needed by every output element, and a body has no way to
 *   hand one lane's memory writes to another; two launches in order do. So the first body writes each
 *   head's weights into `p`, and the second reads them.
 * ⛳ THE CACHE IS `[position][kv_head][head_dim]`, and query head `h` reads kv head `h / (q_heads/kv_heads)`
 *   — the grouped-query sharing. One block per query head; the head loop is the block's, so every lane of
 *   a block calls the combine step together. */
/* One query head's weights over `length` positions, into `ph`: its scores, their largest, and the softmax. Every
 * lane of the block runs it, and reaches its folds.
 * ⛳ A WIDE HEAD — `NN__ATTENTION__WIDE_HEAD` elements or more — is scored by the block a position at a time, a lane a leaf
 *   of the head (nn's order, ▶ `nn__reduce__zzpackage_partials`).
 *   A narrow head is scored a lane a position, the whole dot on that lane: with fewer positions than lanes most of the
 *   block waits, which costs a head of 128 nothing and a head of thousands its whole time. `MEASURED` on the MI50 (node03,
 *   gfx906) at one head of 2,304 over five positions — a learned query's mix over a model's block states: 312 µs a lane
 *   a position, 29 µs a lane a slice (▶ measurements/2026-11-24_nn207_inkling2_rates_node03.md). On a family of one
 *   lane the two forms sum in the same order, so the host's body gives one answer for both. */
#define NN__ATTENTION__WIDE_HEAD 1024u
/* ⭐⭐ A SUM OVER A DOOR'S POSITIONS IS CHUNKS OF 256, EACH IN ORDER, THEIR SUMS IN ORDER (NN-274, ▶
 *   src/docs/design/pending/position_sums_tree.md; ⚖ 2026-12-15 *"doing fma on blocks of 256 and then having instead of a tree
 *   sum a linear one"*): a chunk is `NN__ATTENTION__SUM_CHUNK` consecutive positions from the door's first, a mix's chunk the
 *   fused multiply-adds `fmaf(p, v, part)` from nought in order (`nn_base__float__multiply_add`), a softmax's the in-order
 *   sum of its terms; the door's sum is chunk 0's, then each next chunk's added in turn (▶
 *   `nn_base__attention__sum_in_order`). So a chunk's sum is a family's to make beside the others', each element one chain
 *   on the lane that holds it, and the chunks' sums one ordered pass. */
#define NN__ATTENTION__SUM_CHUNK 256ull
#define NN__ATTENTION__SUM_SPAN 16u        /* a softmax's terms a lane reads at once */
/* The sum of chunks 0 … `chunk` from that of chunks 0 … `chunk` − 1, `total`, and chunk `chunk`'s, `part`: chunk 0's is the
 *   sum itself, no addition. */
static __device__ inline float nn_base__attention__sum_in_order(float total, uint64_t chunk, float part) {
    return chunk == 0ull ? part : total + part;
}
/* ⭐ A SOFTMAX'S SUM (NN-274, ▶ `NN__ATTENTION__SUM_CHUNK`): `ph[0 … length)`'s terms, chunk `c`'s added in order by its
 *   own lane — lane `c % lanes`, which every loop over a softmax's positions gives it, so no lane reads a term another
 *   wrote — then the chunks' sums added in order: a round of `lanes` chunks at a time, each sum handed to every lane by a
 *   fold the other lanes add zeros to, which leaves it exact, and every lane adding them alike. Every lane of the block
 *   calls it; on the host, one lane, it is the chunks one after another. */
static __device__ inline float nn__attention__zzprivate_chunks_sum(const float* ph, uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint64_t chunks = (length + NN__ATTENTION__SUM_CHUNK - 1ull) / NN__ATTENTION__SUM_CHUNK;
    float total = 0.0f;
    for (uint64_t r0 = 0ull; r0 < chunks; r0 += lanes) {
        const uint64_t c = r0 + lane, c0 = c * NN__ATTENTION__SUM_CHUNK;
        float part = 0.0f;
        if (c < chunks) {
            const uint64_t c1 = length - c0 < NN__ATTENTION__SUM_CHUNK ? length : c0 + NN__ATTENTION__SUM_CHUNK;
            for (uint64_t b0 = c0; b0 < c1; b0 += NN__ATTENTION__SUM_SPAN) {      /* the chunk's terms in order, sixteen read at once */
                float term[NN__ATTENTION__SUM_SPAN];
                for (uint32_t u = 0u; u < NN__ATTENTION__SUM_SPAN; ++u) term[u] = b0 + u < c1 ? ph[b0 + u] : 0.0f;
                for (uint32_t u = 0u; u < NN__ATTENTION__SUM_SPAN; ++u)
                    if (b0 + u < c1) part = part + term[u];
            }
        }
        const uint64_t n = chunks - r0 < lanes ? chunks - r0 : lanes;
        for (uint64_t k = 0ull; k < n; ++k)
            total = nn_base__attention__sum_in_order(total, r0 + k, nn__silicon__lanes_sum(lane == k ? part : 0.0f));
    }
    return total;
}
static __device__ inline void nn__attention__zzprivate_scores_head(float* ph, const uint16_t* qh, const uint16_t* kh,
                                                                   uint64_t row, uint64_t head_dimension, uint64_t length,
                                                                   float scale) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    /* a position's score is kept by one lane — in `p`, where only it reads it again */
    float top = -NN__KERNELS__INFINITY;
    if (head_dimension >= NN__ATTENTION__WIDE_HEAD) {
        for (uint64_t t = 0ull; t < length; ++t) {                     /* a wide head's dot by the block (1a) */
            const float dot = nn__reduce__zzpackage_partials(qh, 0, 1ull, kh + t * row, 0, 1ull, false, head_dimension);
            if ((t / NN__ATTENTION__SUM_CHUNK) % lanes != lane) continue;   /* its chunk's lane's */
            ph[t] = dot * scale;
            if (ph[t] > top) top = ph[t];
        }
    } else {
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) {
            ph[t] = nn__reduce__zzpackage_partials_alone(qh, 0, 1ull, kh + t * row, 0, 1ull, false, head_dimension) * scale;   /* 1a */
            if (ph[t] > top) top = ph[t];
        }
    }
    top = nn__silicon__lanes_max(top);
    for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] = nn__silicon__expf(ph[t] - top);
    const float inv = 1.0f / nn__attention__zzprivate_chunks_sum(ph, length);
    for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] *= inv;
}

/* ⭐⭐ THE SCORES OF A KV HEAD'S QUERY HEADS TOGETHER — `nn__vector__attention_scores` without its softmax, the keys read once for
 *   every query head that shares them. ⚖ planned from an outside review: GLM's latent attention has 64 query heads on one
 *   kv head, and `nn__vector__attention_scores` gives each head its own block, which reads the whole cache again — and walks each
 *   position's row on one lane, so the lanes of a wave read rows a whole row apart. `MEASURED` on the MI50 at that shape
 *   (64 heads, one kv head of 512), 4,096 positions: 12.1 ms, the cache read at ~22 GB/s. ▶ the commit.
 * Here a lane is a query head, and the lanes beside it the other heads of its kv head: every lane of a wave reads the
 * same key element at once, so a key is read once for the group, and each lane keeps its query's row in its cache. A
 * lane scores `NN__ATTENTION__GROUP_SPAN` positions, each dot in nn's order (▶ `nn__attention__zzprivate_dots`). `nn__matrix__attention_softmax` then makes each head's row its softmax. Into `p` a row a query head,
 * `length` apart. */
#define NN__ATTENTION__GROUP_SPAN 8u
static __device__ inline void nn__attention__zzprivate_dots(float* dot, const uint16_t* qh, const uint16_t* kh, uint64_t row,
                                                            uint64_t head_dim, uint64_t t0, uint64_t span);   /* below */
static __device__ inline void nn_base__vector__attention_score_body(float* scores, const uint16_t* q, const uint16_t* keys,
                                                                        uint64_t query_heads, uint64_t key_value_heads,
                                                                        uint64_t head_dimension, uint64_t length) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    const uint64_t tiles = (length + NN__ATTENTION__GROUP_SPAN - 1ull) / NN__ATTENTION__GROUP_SPAN;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension);
    /* an item a (kv head, tile of positions, query head of the group), the query heads innermost — the lanes of a wave */
    for (uint64_t it = nn__kernels__zzprivate_first(); it < key_value_heads * tiles * group; it += nn__kernels__zzprivate_stride()) {
        const uint64_t hg = it % group, rest = it / group, tile = rest % tiles, g = rest / tiles;
        const uint64_t h = g * group + hg, t0 = tile * NN__ATTENTION__GROUP_SPAN;
        const uint16_t* qh = q + h * head_dimension;
        const uint16_t* kh = keys + g * head_dimension;
        float dot[NN__ATTENTION__GROUP_SPAN];
        const uint64_t span = length - t0 < NN__ATTENTION__GROUP_SPAN ? length - t0 : NN__ATTENTION__GROUP_SPAN;
        nn__attention__zzprivate_dots(dot, qh, kh, row, head_dimension, t0, span);
        for (uint64_t j = 0ull; j < span; ++j) scores[h * length + t0 + j] = dot[j] * scale;
    }
}

/* ⭐ THE SAME FOR `rows` QUERIES, EACH OVER KEYS OF ITS OWN (NN-115 ③): row `u`'s query heads at `q + u·q_row`, its
 * `lens[u]` key rows at `k + u·k_row`, its scores at `p + u·p_row` (a query head's `lens[u]` apart); `most` the largest
 * `lens[u]`. An item a (row, kv head, tile, query head), each the one-row door's to the bit. */
static __device__ inline void nn_base__matrix__attention_score_body(float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row,
                                                                             const uint16_t* keys, uint64_t k_row, const uint32_t* lens,
                                                                             uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                             uint64_t most, uint64_t rows) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    const uint64_t tiles = (most + NN__ATTENTION__GROUP_SPAN - 1ull) / NN__ATTENTION__GROUP_SPAN, per = key_value_heads * tiles * group;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension);
    for (uint64_t it = nn__kernels__zzprivate_first(); it < rows * per; it += nn__kernels__zzprivate_stride()) {
        const uint64_t u = it / per, rem = it - u * per, length = (uint64_t)lens[u];
        const uint64_t hg = rem % group, rest = rem / group, tile = rest % tiles, g = rest / tiles;
        const uint64_t h = g * group + hg, t0 = tile * NN__ATTENTION__GROUP_SPAN;
        if (t0 >= length) continue;
        const uint16_t* qh = query + u * q_row + h * head_dimension;
        const uint16_t* kh = keys + u * k_row + g * head_dimension;
        float dot[NN__ATTENTION__GROUP_SPAN];
        const uint64_t span = length - t0 < NN__ATTENTION__GROUP_SPAN ? length - t0 : NN__ATTENTION__GROUP_SPAN;
        nn__attention__zzprivate_dots(dot, qh, kh, row, head_dimension, t0, span);
        for (uint64_t j = 0ull; j < span; ++j) scores[u * p_row + h * length + t0 + j] = dot[j] * scale;
    }
}

/* The dot of one query head with `span` consecutive key rows from `t0` — `nn__vector__attention_score`'s inner work, which the
 * causal one shares — each in nn's order (NN-290 1a, ▶ `nn__reduce__zzpackage_partials_alone`): the head's units of two
 * halves dealt to the partials, each a chain of fused multiply-adds from +0, the halving tree. */
static __device__ inline void nn__attention__zzprivate_dots(float* dot, const uint16_t* qh, const uint16_t* kh, uint64_t row,
                                                            uint64_t head_dimension, uint64_t t0, uint64_t span) {
    for (uint64_t j = 0ull; j < span; ++j)
        dot[j] = nn__reduce__zzpackage_partials_alone(qh, 0, 1ull, kh + (t0 + j) * row, 0, 1ull, false, head_dimension);
}

#define NN__ATTENTION__CAUSAL_ROWS 4u
/* The dots of `NN__ATTENTION__CAUSAL_ROWS` query rows of one head with `span` consecutive key rows from `t0` — each dot the sum
 * `nn__attention__zzprivate_dots` makes, in the same order. */
static __device__ inline void nn__attention__zzprivate_dots_rows(float dot[NN__ATTENTION__CAUSAL_ROWS][NN__ATTENTION__GROUP_SPAN],
                                                                 const uint16_t* const* qs, const uint16_t* kh, uint64_t row,
                                                                 uint64_t head_dimension, uint64_t t0, uint64_t span) {
    for (uint64_t a = 0ull; a < NN__ATTENTION__CAUSAL_ROWS; ++a)
        for (uint64_t j = 0ull; j < NN__ATTENTION__GROUP_SPAN; ++j)
            dot[a][j] = j < span ? nn__reduce__zzpackage_partials_alone(qs[a], 0, 1ull, kh + (t0 + j) * row, 0, 1ull, false, head_dimension) : 0.0f;
}

/* ⭐ THE CAUSAL SCORES GROUPED — `nn__matrix__attention_causal_scores` without its softmax, a prompt's `rows` queries at positions
 *   `first`, `first + 1`, … each over the cache up to itself, the lanes of a wave a kv head's query heads (▶ the grouped
 *   scores above). Row `r`, head `h`'s scores at `p + (r · q_heads + h) · (first + rows)`; `nn__matrix__attention_causal_softmax`
 *   then makes each its softmax over its own length. */
static __device__ inline void nn_base__matrix__attention_causal_scores_grouped_body(float* scores, const uint16_t* q, const uint16_t* k,
                                                                               uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                               uint64_t first, uint64_t rows) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension, span_all = first + rows;
    const uint64_t tiles = (span_all + NN__ATTENTION__GROUP_SPAN - 1ull) / NN__ATTENTION__GROUP_SPAN;
    const uint64_t blocks = (rows + NN__ATTENTION__CAUSAL_ROWS - 1ull) / NN__ATTENTION__CAUSAL_ROWS;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension);
    /* an item a (run of rows, kv head, tile of positions, query head of the group): the rows' dots with the tile's keys
     *   together, each key read once for the run — and each dot `nn__attention__zzprivate_dots`' own sum */
    for (uint64_t it = nn__kernels__zzprivate_first(); it < blocks * key_value_heads * tiles * group; it += nn__kernels__zzprivate_stride()) {
        const uint64_t hg = it % group, rest = it / group, tile = rest % tiles, rg = rest / tiles, g = rg % key_value_heads, rb = rg / key_value_heads;
        const uint64_t r0 = rb * NN__ATTENTION__CAUSAL_ROWS, t0 = tile * NN__ATTENTION__GROUP_SPAN;
        const uint64_t nr = rows - r0 < NN__ATTENTION__CAUSAL_ROWS ? rows - r0 : NN__ATTENTION__CAUSAL_ROWS;
        if (t0 >= first + r0 + nr) continue;                  /* past the last row's length */
        const uint64_t h = g * group + hg, span = span_all - t0 < NN__ATTENTION__GROUP_SPAN ? span_all - t0 : NN__ATTENTION__GROUP_SPAN;
        if (nr == 1ull) {
            float dot[NN__ATTENTION__GROUP_SPAN];
            nn__attention__zzprivate_dots(dot, q + (r0 * query_heads + h) * head_dimension, k + g * head_dimension, row, head_dimension, t0, span);
            const uint64_t len = first + r0 + 1ull;
            for (uint64_t j = 0ull; j < span && t0 + j < len; ++j) scores[(r0 * query_heads + h) * span_all + t0 + j] = dot[j] * scale;
            continue;
        }
        /* every index into `dot` is a constant once the loops unroll, so the array stays in registers */
        float dot[NN__ATTENTION__CAUSAL_ROWS][NN__ATTENTION__GROUP_SPAN];
        const uint16_t* qs[NN__ATTENTION__CAUSAL_ROWS];
        for (uint64_t a = 0ull; a < NN__ATTENTION__CAUSAL_ROWS; ++a)
            qs[a] = q + ((r0 + (a < nr ? a : 0ull)) * query_heads + h) * head_dimension;
        nn__attention__zzprivate_dots_rows(dot, qs, k + g * head_dimension, row, head_dimension, t0, span);
        for (uint64_t a = 0ull; a < NN__ATTENTION__CAUSAL_ROWS; ++a)
            for (uint64_t j = 0ull; j < NN__ATTENTION__GROUP_SPAN; ++j)
                if (a < nr && j < span && t0 + j < first + r0 + a + 1ull)
                    scores[((r0 + a) * query_heads + h) * span_all + t0 + j] = dot[a][j] * scale;
    }
}

/* ⭐ Each causal row's softmax in place: row `i` (query row `i / q_heads`) is `first + i / q_heads + 1` long, the rows
 *   `first + rows` apart — a block a row, as `nn__matrix__attention_softmax`. */
static __device__ inline void nn_base__matrix__attention_causal_softmax_body(float* scores, uint64_t query_heads, uint64_t first, uint64_t rows) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), span_all = first + rows;
    for (uint64_t i = nn__silicon__block(); i < rows * query_heads; i += nn__silicon__blocks()) {
        float* ph = scores + i * span_all;
        const uint64_t length = first + i / query_heads + 1ull;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) if (ph[t] > top) top = ph[t];
        top = nn__silicon__lanes_max(top);
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] = nn__silicon__expf(ph[t] - top);
        const float inv = 1.0f / nn__attention__zzprivate_chunks_sum(ph, length);
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] *= inv;
    }
}

/* ⭐ Each of `rows` rows of `p` (`length` apart) made its softmax in place: its largest, then e^(x − largest), then over their
 *   sum — `nn__vector__attention_scores`' own second half, a block a row. */
static __device__ inline void nn__attention__zzprivate_softmax(float* ph, uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    float top = -NN__KERNELS__INFINITY;
    for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) if (ph[t] > top) top = ph[t];
    top = nn__silicon__lanes_max(top);
    for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] = nn__silicon__expf(ph[t] - top);
    const float inv = 1.0f / nn__attention__zzprivate_chunks_sum(ph, length);
    for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] *= inv;
}
static __device__ inline void nn_base__matrix__attention_softmax_body(float* scores, uint64_t rows, uint64_t length) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) nn__attention__zzprivate_softmax(scores + r * length, length);
}

/* The same over `rows` groups of `heads` rows, group `u`'s at `p + u·p_row`, `lens[u]` long and as far apart (NN-115 ③) —
 * a block a row, each the one-row door's to the bit. */
static __device__ inline void nn_base__matrix__attention_softmax_lengths_body(float* scores, uint64_t p_row, const uint32_t* lens, uint64_t heads,
                                                                      uint64_t rows) {
    for (uint64_t b = nn__silicon__block(); b < rows * heads; b += nn__silicon__blocks()) {
        const uint64_t u = b / heads, h = b - u * heads, length = (uint64_t)lens[u];
        nn__attention__zzprivate_softmax(scores + u * p_row + h * length, length);
    }
}

/* ⭐ THE ROW SOFTMAX WITH A SINK — DeepSeek-V4's attention: row `r`'s weights over its `length` scores, its sum taking one
 * more term, `exp(sink[r])`, that weighs nothing — so a row can give less than all of itself to the positions. The top
 * the exponents are taken from includes the sink, so a large sink cannot overflow them. */
static __device__ inline void nn__attention__zzprivate_softmax_sink(float* ph, float sk, uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    float top = sk;
    for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) if (ph[t] > top) top = ph[t];
    top = nn__silicon__lanes_max(top);
    for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] = nn__silicon__expf(ph[t] - top);
    const float inv = 1.0f / (nn__attention__zzprivate_chunks_sum(ph, length) + nn__silicon__expf(sk - top));
    for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] *= inv;
}
static __device__ inline void nn_base__vector__attention_softmax_sink_body(float* scores, const uint16_t* sink, uint64_t rows, uint64_t length) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks())
        nn__attention__zzprivate_softmax_sink(scores + r * length, nn__silicon__half_to_float(sink[r]), length);
}

/* ⭐ THE SAME FOR `rows` QUERIES, EACH OVER `lens[u]` POSITIONS OF ITS OWN: row `u`'s `heads` rows of scores at
 * `scores + u·p_row`, `lens[u]` long and as far apart, head `h` with `sink[h]` — a block a (row, head), each the one-row
 * door's to the bit. */
static __device__ inline void nn_base__matrix__attention_softmax_sink_body(float* scores, uint64_t p_row, const uint32_t* lens, const uint16_t* sink,
                                                                            uint64_t heads, uint64_t rows) {
    for (uint64_t b = nn__silicon__block(); b < rows * heads; b += nn__silicon__blocks()) {
        const uint64_t u = b / heads, h = b - u * heads, length = (uint64_t)lens[u];
        nn__attention__zzprivate_softmax_sink(scores + u * p_row + h * length, nn__silicon__half_to_float(sink[h]), length);
    }
}

static __device__ inline void nn_base__vector__attention_scores_body(float* scores, const uint16_t* query, const uint16_t* keys,
                                                                uint64_t query_heads, uint64_t key_value_heads,
                                                                uint64_t head_dimension, uint64_t length) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension);
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks())
        nn__attention__zzprivate_scores_head(scores + h * length, query + h * head_dimension, keys + (h / group) * head_dimension, row, head_dimension,
                                             length, scale);
}

/* One query head's answer: each of its elements the weighted sum of the values, a lane an element, a chunk's positions in
 * order and the chunks' sums in order (▶ `NN__ATTENTION__SUM_CHUNK`). */
static __device__ inline void nn__attention__zzprivate_mix_head(uint16_t* oh, const float* ph, const uint16_t* vh,
                                                                uint64_t row, uint64_t head_dimension, uint64_t length,
                                                                unsigned int* overflowed) {
    for (uint64_t e = nn__silicon__lane(); e < head_dimension; e += nn__silicon__lanes()) {
        float sum = 0.0f;
        for (uint64_t c0 = 0ull; c0 < length; c0 += NN__ATTENTION__SUM_CHUNK) {          /* a chunk: its fused multiply-adds in order */
            const uint64_t c1 = length - c0 < NN__ATTENTION__SUM_CHUNK ? length : c0 + NN__ATTENTION__SUM_CHUNK;
            float part = 0.0f;
            for (uint64_t t = c0; t < c1; ++t) part = nn_base__float__multiply_add(ph[t], nn__silicon__half_to_float(vh[t * row + e]), part);
            sum = nn_base__attention__sum_in_order(sum, c0 / NN__ATTENTION__SUM_CHUNK, part);
        }
        bool hit = false;
        oh[e] = nn__primitives__zzpackage_float_to_half(sum, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

static __device__ inline void nn_base__vector__attention_mix_body(uint16_t* out, const float* scores, const uint16_t* values,
                                                             uint64_t query_heads, uint64_t key_value_heads,
                                                             uint64_t head_dimension, uint64_t length,
                                                             unsigned int* overflowed) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks())
        nn__attention__zzprivate_mix_head(out + h * head_dimension, scores + h * length, values + (h / group) * head_dimension, row, head_dimension,
                                          length, overflowed);
}

/* ⭐ THE SAME FOR `rows` QUERIES, EACH OVER VALUES OF ITS OWN (NN-115 ③): row `u`'s weights at `p + u·p_row` (a query
 * head's `lens[u]` apart), its `lens[u]` value rows at `v + u·v_row`, its heads' answers at `o + u·o_row` — a block a
 * (row, query head), each the one-row door's to the bit. */
static __device__ inline void nn_base__matrix__attention_mix_body(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row,
                                                                  const uint16_t* values, uint64_t v_row, const uint32_t* lens, uint64_t query_heads,
                                                                  uint64_t key_value_heads, uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    for (uint64_t b = nn__silicon__block(); b < rows * query_heads; b += nn__silicon__blocks()) {
        const uint64_t u = b / query_heads, h = b - u * query_heads, length = (uint64_t)lens[u];
        nn__attention__zzprivate_mix_head(out + u * o_row + h * head_dimension, scores + u * p_row + h * length, values + u * v_row + (h / group) * head_dimension,
                                          row, head_dimension, length, overflowed);
    }
}

/* ⭐⭐ RESIDUALS — ATTENTION OVER SEVERAL RANGES, ONE SOFTMAX. ⚖ *"in the future we can add residuals"*.
 *   A range's residual is, per query head, `m` its largest score, `l` the sum of `e^(score - m)` and `acc`
 *   the sum of `e^(score - m) · v` — nothing divided yet. Two residuals merge exactly: scaled by
 *   `e^(m_a - m)` and `e^(m_b - m)` to their common largest `m`, their `l` and `acc` add. The answer is
 *   `acc / l` once every range is in, and it is the same softmax as one call over all of them.
 * ⛳ THE LAYOUT, PER HEAD `h`: `res[h·(d+2)]` is `m`, the next `l`, then `d` floats of `acc`. */
#define NN__ATTENTION__RESIDUAL_FLOATS(head_dim)  ((head_dim) + 2ull)

/* The first pass of a residual: each head's scores, `m` and `l` into `res`, and the unnormalised weights
 * `e^(score - m)` into `p` for the second. One block per query head, as for the one-call form. */
static __device__ inline void nn_base__vector__attention_weights_body(float* scores, float* residual, const uint16_t* query,
                                                                 const uint16_t* keys, uint64_t query_heads,
                                                                 uint64_t key_value_heads, uint64_t head_dimension,
                                                                 uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    const float scale = 1.0f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        const uint16_t* qh = query + h * head_dimension;
        const uint16_t* kh = keys + (h / group) * head_dimension;
        float* ph = scores + h * length;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) {
            ph[t] = nn__reduce__zzpackage_partials_alone(qh, 0, 1ull, kh + t * row, 0, 1ull, false, head_dimension) * scale;   /* 1a */
            if (ph[t] > top) top = ph[t];
        }
        top = nn__silicon__lanes_max(top);
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] = nn__silicon__expf(ph[t] - top);
        const float sum = nn__attention__zzprivate_chunks_sum(ph, length);
        if (lane == 0ull) {
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension)] = top;
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 1ull] = sum;
        }
    }
}

/* The second pass: `acc`, the weights times `v`, into `res`. A lane owns one element of a head. */
static __device__ inline void nn_base__vector__attention_residual_mix_body(float* residual, const float* scores, const uint16_t* values,
                                                                      uint64_t query_heads, uint64_t key_value_heads,
                                                                      uint64_t head_dimension, uint64_t length) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        const float* ph = scores + h * length;
        const uint16_t* vh = values + (h / group) * head_dimension;
        float* acc = residual + h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 2ull;
        for (uint64_t e = nn__silicon__lane(); e < head_dimension; e += nn__silicon__lanes()) {
            float sum = 0.0f;                                                         /* the chunks in order (▶ NN__ATTENTION__SUM_CHUNK) */
            for (uint64_t c0 = 0ull; c0 < length; c0 += NN__ATTENTION__SUM_CHUNK) {      /* a chunk: its fused multiply-adds in order */
                const uint64_t c1 = length - c0 < NN__ATTENTION__SUM_CHUNK ? length : c0 + NN__ATTENTION__SUM_CHUNK;
                float part = 0.0f;
                for (uint64_t t = c0; t < c1; ++t) part = nn_base__float__multiply_add(ph[t], nn__silicon__half_to_float(vh[t * row + e]), part);
                sum = nn_base__attention__sum_in_order(sum, c0 / NN__ATTENTION__SUM_CHUNK, part);
            }
            acc[e] = sum;
        }
    }
}

/* Two residuals into one. ⛳ AN ITEM IS A WHOLE HEAD, so `into` may be `a` or `b`: an item reads its
 * head's two `m` and `l` before it writes anything, and nothing else touches that head. The work is a
 * head's `d + 2` floats, which is too little to be worth dividing further.
 * ⚖ 2026-12-24 (v4 part 2's ruling 7) A RESIDUAL WHOSE `l` IS 0 IS EMPTY — a tier that held no position: the other is the
 *   answer, its `m` kept and its factor 1, the empty one's 0; two empty ones merge to an empty one (`m` the second's, `l`
 *   0, `acc` 0), never NaN. Where both hold a position the merge is the one it was, to the bit. */
static __device__ inline void nn_base__vector__attention_merge_body(float* into, const float* first, const float* second,
                                                               uint64_t query_heads, uint64_t head_dimension) {
    const uint64_t w = NN__ATTENTION__RESIDUAL_FLOATS(head_dimension);
    for (uint64_t h = nn__kernels__zzprivate_first(); h < query_heads; h += nn__kernels__zzprivate_stride()) {
        const float ma = first[h * w], la = first[h * w + 1ull], mb = second[h * w], lb = second[h * w + 1ull];
        /* an empty residual (`l` 0) the other's answer: its factor 0, the other's 1 (▶ ruling 7) */
        const float m = la == 0.0f ? mb : lb == 0.0f ? ma : ma > mb ? ma : mb;
        const float fa = la == 0.0f ? 0.0f : nn__silicon__expf(ma - m), fb = lb == 0.0f ? 0.0f : nn__silicon__expf(mb - m);
        for (uint64_t e = 0ull; e < head_dimension; ++e)
            into[h * w + 2ull + e] = first[h * w + 2ull + e] * fa + second[h * w + 2ull + e] * fb;
        into[h * w] = m;
        into[h * w + 1ull] = la * fa + lb * fb;
    }
}

/* The answer: `acc / l`, each head's element, as a half. */
static __device__ inline void nn_base__vector__attention_finish_body(uint16_t* out, const float* residual, uint64_t query_heads,
                                                                uint64_t head_dimension, unsigned int* overflowed) {
    const uint64_t w = NN__ATTENTION__RESIDUAL_FLOATS(head_dimension), n = query_heads * head_dimension;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < n; i += nn__kernels__zzprivate_stride()) {
        const uint64_t h = i / head_dimension;
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(residual[h * w + 2ull + i % head_dimension] / residual[h * w + 1ull], &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ── TURBOQUANT — AND THESE TWO ARE THE ONLY ONES THAT DO NOT SPLIT CLEANLY ───────────────────────
 * ⛔⛔ THEIR ROW LOOP CALLS `sys__opcodes__fails(form, …)` IN THE MIDDLE OF THE COMPUTE: a row whose
 * codebook does not resolve refuses on the spot. That is `sys` INSIDE the seam, and a kernel has no
 * form to fail into.
 * ⇒ ⛳ SO THE BODY ANSWERS `false` INSTEAD OF REFUSING, and the verb turns that into `fails()` with
 *   the width's code. The arithmetic is all here; the one thing the body does not do is REPORT.
 * ⇒ ★ A SEAM IS ONLY CLEAN WHERE THE ERROR PATH IS TOO — and the error path is the last thing anybody
 *   looks at. */

/* ⭐ WIDE, POINTWISE: item `i` is weight `(i / cols, i % cols)`, decoded where it lies. A row whose room
 *   does not hold it is skipped — the verb has already refused a matrix with such a row, on the CPU,
 *   before launching, so this is the second guard and not the first. */
static __device__ inline bool nn_base__matrix__convert_tq_tqfp16_body(uint16_t* out, const uint8_t* weights,
                                                                 uint64_t weights_room, const uint8_t* scales,
                                                                 uint64_t scales_room, uint64_t bits,
                                                                 uint64_t rows, uint64_t columns,
                                                                 unsigned int* overflowed) {
    const uint64_t n = rows * columns;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < n; i += nn__kernels__zzprivate_stride()) {
        const uint64_t r = i / columns, c = i - r * columns;
        const uint8_t *row_base = 0, *lut_base = 0;
        if (!nn__turboquant__zzpackage_row(weights, weights_room, scales, scales_room, bits, r, columns, &row_base, &lut_base))
            continue;
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                     nn__turboquant__zzpackage_weight(row_base, bits, lut_base, c), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
    return true;
}

/* ══ ⭐⭐ A GEMV ROW'S SUM IN nn's ORDER (NN-290 ①) ═══════════════════════════════════════════════════════════════════
 * ⚖ 2026-12-18 *"yes, send it to both"*: a row's dot with `x` is its 4-byte units of codes (two 16-bit containers: 8
 * columns at 4 bits, 4 at 8, 2 at 16) dealt round-robin to `NN__REDUCE__PARTIALS` partials, unit u to partial u mod P;
 * each partial one chain of fused multiply-adds from +0 over its units in order, a unit's columns in column order
 * (`nn_base__float__multiply_add`, never a compiler's contraction); the fixed halving tree; then times the row's scale
 * (none at 16 bits) and rounded to a half once (▶ the reduction's order above). Every family's GEMV door answers with
 * these bytes; x86_base and the processors without FMA within the bench's tolerance (⚖ 2026-12-17). The many-row form
 * (the expert GEMM, `nn__expert__zzprivate_rows`) is an operation of its own (⚖ 2026-12-15).
 * ⭐ THE REFERENCE SHAPE, NOT THE FAST ONE (⚖ 2026-10-26 *"keep nn as is"*): a lane's work is its partials, so a card
 *   that runs this body — a family not yet written for a shape — runs it slowly. */
/* A row's dot with `x` before its scale, nn's order. Every lane of the block calls it and every lane has the answer. */
static __device__ inline float nn__turboquant__zzpackage_row_dot(uint64_t bits, const uint8_t* row_base, const uint16_t* values,
                                                                  uint64_t columns) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint64_t in_container = nn__turboquant__values_per_container(bits), per = 2ull * in_container;   /* columns a unit */
    const uint32_t mask = nn__turboquant__zzpackage_mask(bits);
    const bool halves = bits == 16ull;                             /* a unit of two halves (a level times its x, exact either way) */
    nn__reduce__partials s;
    nn__reduce__zzpackage_open(&s);
    for (uint64_t p = lane; p < NN__REDUCE__PARTIALS; p += lanes)
        for (uint64_t first = p * per; first < columns; first += NN__REDUCE__PARTIALS * per)
            for (uint64_t c = first; c < first + per && c < columns; ++c) {
                const uint64_t u = c / in_container, sh = c - u * in_container;
                const uint32_t container = (uint32_t)row_base[u * 2ull] | ((uint32_t)row_base[u * 2ull + 1ull] << 8);
                nn__reduce__zzpackage_take(nn__turboquant__zzpackage_level(bits, (container >> (uint32_t)(bits * sh)) & mask),
                                           nn__silicon__half_to_float(values[c]), c, columns, halves ? 2ull : per, halves, &s);
            }
    return nn__reduce__zzpackage_close(&s);
}

/* ⭐⭐ THE GEMV — `out[r] = half(scale_r · dot_r)`, the dot nn's order (▶ above): one block per row, blocks striding the
 *   rows, the row's leaves over the block's lanes, lane 0 writing the row. The matrix is never expanded: a code is
 *   decoded into a register and multiplied into its leaf.
 * ⛳ THE ROW BOUND IS SETTLED ONCE, NOT ONCE A ROW: how many rows the room holds is one division, and a row is then a
 *   multiply — a 64-bit division is a routine of hundreds of instructions on a card.
 * ⛳ A ROW PAST THE BOUND IS SKIPPED BY THE WHOLE BLOCK, before the folds, so every lane still reaches them together; the
 *   verb refused such a matrix on the CPU before launching.
 * Every family answers this door, its groups and its weighted sum with a kernel of its own, checked against this body by
 * the door bench; a family that runs this one on a model is a family not yet written for it. */
static __device__ inline bool nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16_body(uint16_t* out, const uint8_t* weights,
                                                               uint64_t weights_room, const uint8_t* scales,
                                                               uint64_t scales_room, const uint16_t* values,
                                                               uint64_t bits, uint64_t rows,
                                                               uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(bits, columns);
    const uint64_t rows_held = row_bytes == 0ull ? 0ull : weights_room / row_bytes, scales_held = scales_room / 2ull;
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        if (r >= rows_held || (bits != 16ull && r >= scales_held)) continue;
        const float dot = nn__turboquant__zzpackage_row_dot(bits, weights + r * row_bytes, values, columns);
        const float scale = bits == 16ull ? 1.0f : nn__silicon__half_to_float(
                                (uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
        if (nn__silicon__lane() == 0ull) {
            bool hit = false;
            out[r] = nn__primitives__zzpackage_float_to_half(nn_base__float__multiply(dot, scale), &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
    return true;
}

/* ⭐ A·Bᵀ OVER A TURBOQUANT TABLE — `out[r][j] = scale_r · Σ_c level(code_r,c) · values[j][c]`, ⚖ 2026-12-08 NN-262's
 *   scores: each of the table's rows a block, its codes read through their levels against every row of `values`, each
 *   dot the GEMV's (nn's order) and the row's scale applied once a sum — the product's loop above, a row of `values` at a time,
 *   out a row of the table's with a column a row of `values`. At 16 bits the code is the half and there is no scale. Both
 *   sides in the pack's basis: the dot product cancels the rotation (⟨R·a, R·b⟩ = ⟨a, b⟩).
 * ⭐ THE REFERENCE SHAPE: it reads a row's codes once for each row of `values`; a family's own kernel reads them once. */
static __device__ inline bool nn_base__matrix__multiply_transpose_tq_tqfp16_fp16_body(uint16_t* out, const uint8_t* weights,
                                                                 uint64_t weights_room, const uint8_t* scales,
                                                                 uint64_t scales_room, const uint16_t* values,
                                                                 uint64_t bits, uint64_t rows, uint64_t values_rows,
                                                                 uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(bits, columns);
    const uint64_t rows_held = row_bytes == 0ull ? 0ull : weights_room / row_bytes, scales_held = scales_room / 2ull;
    const uint64_t lane = nn__silicon__lane();
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        if (r >= rows_held || (bits != 16ull && r >= scales_held)) continue;
        const uint8_t* row_base = weights + r * row_bytes;
        const float scale = bits == 16ull ? 1.0f : nn__silicon__half_to_float(
                                (uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
        for (uint64_t j = 0ull; j < values_rows; ++j) {
            /* the GEMV's row dot (nn's order, NN-290), then the scale */
            const float sum = nn_base__float__multiply(nn__turboquant__zzpackage_row_dot(bits, row_base, values + j * columns, columns), scale);
            if (lane == 0ull) {
                bool hit = false;
                out[r * values_rows + j] = nn__primitives__zzpackage_float_to_half(sum, &hit);
                if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
            }
        }
    }
    return true;
}

/* ⭐⭐ THE GROUPED GEMVS — several matrices in ONE launch, which is what a model's MoE block needs: eight
 * experts and a shared one read the same `x` (their gate_ups), or each its own `x` into one weighted sum (their
 * downs). A launch costs this card ~3.5 us however little it does (`MEASURED`), so eleven gemvs
 * as one saves ten of those and lets the small matrices share the card instead of taking turns.
 * ⛳ THE SHARED-`x` ONE IS THE GEMV ONCE A GROUP, in the same launch: the groups write disjoint outputs and
 *   only read `x`, so no block waits on another between them, and every block makes the same calls in the
 *   same order — which is what the gemv's fold asks of the lanes of a block. */
static __device__ inline void nn_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16_body(uint16_t* out, nn__matrix_groups gate,
                                                                     const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    for (uint64_t i = 0ull; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
        const uint64_t row_bytes = nn__turboquant__row_bytes(gate.d[i], columns);
        (void)nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16_body(out + gate.out_at[i], (const uint8_t*)(uintptr_t)gate.codes[i], gate.rows[i] * row_bytes,
                                              (const uint8_t*)(uintptr_t)gate.luts[i], gate.rows[i] * 2ull, values, gate.d[i], gate.rows[i],
                                              columns, overflowed);
    }
}

/* ⭐ A FINAL STEP OF A LIST OF PRODUCTS (`nn__products`): row `j`'s fp32 answer `t` through step `kind`, its operand
 *   `operand` a vector of halves or 0. Each is the arithmetic of the one-element verb it stands for — the sigmoid and the
 *   softplus as their bodies write them, the add and the multiply unfused — so a list of steps with `round` where the verbs
 *   store gives the verbs' bits. Families answering the products door call it, so a step means one thing everywhere. */
static __device__ inline float nn_base__products__step(uint64_t kind, uint64_t operand, uint64_t j, float t, bool* hit) {
    const uint16_t* v = (const uint16_t*)(uintptr_t)operand;
    if (kind == NN__PRODUCTS__STEP_ROUND) return nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(t, hit));
    if (kind == NN__PRODUCTS__STEP_BIAS) return nn_base__float__add(t, nn__silicon__half_to_float(v[j]));
    if (kind == NN__PRODUCTS__STEP_SCALE_FEATURE) return nn_base__float__multiply(t, nn__silicon__half_to_float(v[j]));
    if (kind == NN__PRODUCTS__STEP_SCALE_POSITION) return nn_base__float__multiply(t, nn__silicon__half_to_float(v[0]));
    if (kind == NN__PRODUCTS__STEP_SOFTPLUS) {
        const float mag = (t < 0.0f) ? -t : t, top = (t > 0.0f) ? t : 0.0f;
        return top + nn__silicon__logf(1.0f + nn__silicon__expf(-mag));
    }
    if (kind == NN__PRODUCTS__STEP_SIGMOID) return 1.0f / (1.0f + nn__silicon__expf(-t));
    return t;
}

/* Row `j` of entry `i`'s answer `t` through the entry's steps, then stored once as a half. */
static __device__ inline uint16_t nn_base__products__finish(const nn__products* list, uint64_t i, uint64_t j, float t, bool* hit) {
    for (uint64_t k = 0ull; k < NN__PRODUCTS__STEPS; ++k) {
        const uint64_t kind = list->step[i * NN__PRODUCTS__STEPS + k];
        if (kind == NN__PRODUCTS__STEP_END) break;
        t = nn_base__products__step(kind, list->operand[i * NN__PRODUCTS__STEPS + k], j, t, hit);
    }
    return nn__primitives__zzpackage_float_to_half(t, hit);
}

/* ⭐⭐ A LIST OF PRODUCTS IN ONE LAUNCH (§2b): every entry's rows, a block a row, each the GEMV's dot (nn's order) times
 *   its row's scale (none at 16 bits), then the entry's steps, then one store. The entries write disjoint outputs and only
 *   read their inputs, so no block waits on another between them. */
static __device__ inline void nn_base__vector__products_tq_tqfp16_fp16_body(nn__products list, unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane();
    for (uint64_t i = 0ull; i < list.count && i < NN__PRODUCTS__MAX; ++i) {
        const uint64_t bits = list.d[i], columns = list.columns[i], row_bytes = nn__turboquant__row_bytes(bits, columns);
        const uint8_t* weights = (const uint8_t*)(uintptr_t)list.codes[i];
        const uint8_t* scales = (const uint8_t*)(uintptr_t)list.luts[i];
        const uint16_t* values = (const uint16_t*)(uintptr_t)list.x[i];
        uint16_t* out = (uint16_t*)(uintptr_t)list.out[i];
        for (uint64_t r = nn__silicon__block(); r < list.rows[i]; r += nn__silicon__blocks()) {
            const float scale = bits == 16ull ? 1.0f : nn__silicon__half_to_float(
                                    (uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
            const float sum = nn_base__float__multiply(nn__turboquant__zzpackage_row_dot(bits, weights + r * row_bytes, values, columns), scale);
            if (lane == 0ull) {
                bool hit = false;
                out[r] = nn_base__products__finish(&list, i, r, sum, &hit);
                if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
            }
        }
    }
}

/* ⭐ THE GROUPS OVER `n` INPUTS: input `k` at `x + k·cols`, its answers at `out + k·out_stride` — or, `out_stride` 0, each
 *   group's answers one input after another — the one-input body an input at a time, so each answer is its own (a family
 *   reads each matrix once for all of them). */
static __device__ inline void nn_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16_body(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                       uint64_t columns, uint64_t length, uint64_t out_stride, unsigned int* overflowed) {
    for (uint64_t k = 0ull; k < length; ++k) {
        uint16_t* o = out;
        const nn__matrix_groups gk = nn__matrix_groups__input(&gate, &o, k, out_stride);
        nn_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16_body(o, gk, values + k * columns, columns, overflowed);
    }
}

/* ⭐ AND THE WEIGHTED SUM: `out[r] = residual[r] + Σ_i w[out_at[i]] · (W_i[r] · x_i)`, `x_i` at `x + i·cols` — a block a
 *   row, every group's part for that row added before the one rounding, so the sum needs no second pass and no atomics.
 *   `residual` may be `out` itself: a row reads its own element before writing it, and no other row touches it. Every
 *   group has the given `rows`; each its own width.
 * ⭐ THE DOWN'S ORDER (NN-290, ⚖ 2026-12-17 and 12-18): each group's dot (nn's GEMV order, ▶ `nn__turboquant__zzpackage_row_dot`)
 *   times its row's scale, rounded; onto a sum from +0, one fused multiply-add a group with its weight —
 *   `fma(dot·scale, w, sum)` — in the groups' order; then the residual plus the sum, rounded to a half once. The routed
 *   path hands a position's picks in ascending expert index, so a position's down is one order on every side.
 * ⭐ ONE ROW OF IT, the definition both doors run: every group's dot over the block's lanes, then the row's sum. `width`
 *   is the door's own (the rows door's, a door a width) or 0, each group's `d` (the one-input door's). */
static __device__ inline void nn__matrix__zzprivate_grouped_sum_row(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                     const uint16_t* weight, const uint16_t* residual, uint64_t r,
                                                                     uint64_t columns, uint64_t width, unsigned int* overflowed) {
    float sum = 0.0f;
    for (uint64_t i = 0ull; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
        const uint64_t d = width != 0ull ? width : gate.d[i];
        const uint8_t* row_base = (const uint8_t*)(uintptr_t)gate.codes[i] + r * nn__turboquant__row_bytes(d, columns);
        const float dot = nn__turboquant__zzpackage_row_dot(d, row_base, values + i * columns, columns);
        const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
        const float scale = d == 16ull ? 1.0f
                          : nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2ull] | ((uint32_t)lut[r * 2ull + 1ull] << 8)));
        sum = nn_base__float__multiply_add(nn_base__float__multiply(dot, scale), nn__silicon__half_to_float(weight[gate.out_at[i]]), sum);
    }
    if (nn__silicon__lane() == 0ull) {
        bool hit = false;
        out[r] = nn__primitives__zzpackage_float_to_half(nn_base__float__add(nn__silicon__half_to_float(residual[r]), sum), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}
static __device__ inline void nn_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16_body(uint16_t* out, nn__matrix_groups gate,
                                                                         const uint16_t* values, const uint16_t* weight,
                                                                         const uint16_t* residual, uint64_t rows,
                                                                         uint64_t columns, unsigned int* overflowed) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks())
        nn__matrix__zzprivate_grouped_sum_row(out, gate, values, weight, residual, r, columns, 0ull, overflowed);
}

/* ⭐ THE WEIGHTED SUM OVER `length` INPUTS (NN-238), a door a width: input `k`'s `out`, `values`, `weight` and `residual` are
 *   each `k` of their strides on (in halves; a `weight_stride` 0 gives every input the same weights), and its answers are
 *   the one-input door's — the same row a block, the same lanes, the same fold — a block an (input, row) of the launch.
 *   Every group is the door's width: the caller's entry checks it, as it checks the rest of the groups. */
static __device__ inline void nn__matrix__zzprivate_grouped_sum_inputs(uint64_t width, uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                       const uint16_t* values, uint64_t values_stride,
                                                                       const uint16_t* weight, uint64_t weight_stride,
                                                                       const uint16_t* residual, uint64_t residual_stride, uint64_t rows,
                                                                       uint64_t columns, uint64_t length, unsigned int* overflowed) {
    for (uint64_t b = nn__silicon__block(); b < length * rows; b += nn__silicon__blocks()) {
        const uint64_t k = b / rows, r = b % rows;
        nn__matrix__zzprivate_grouped_sum_row(out + k * out_stride, gate, values + k * values_stride, weight + k * weight_stride,
                                              residual + k * residual_stride, r, columns, width, overflowed);
    }
}
static __device__ inline void nn_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16_body(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                          const uint16_t* values, uint64_t values_stride,
                                                                          const uint16_t* weight, uint64_t weight_stride,
                                                                          const uint16_t* residual, uint64_t residual_stride,
                                                                          uint64_t rows, uint64_t columns, uint64_t length,
                                                                          unsigned int* overflowed) {
    nn__matrix__zzprivate_grouped_sum_inputs(8ull, out, out_stride, gate, values, values_stride, weight, weight_stride, residual,
                                             residual_stride, rows, columns, length, overflowed);
}
static __device__ inline void nn_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16_body(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                          const uint16_t* values, uint64_t values_stride,
                                                                          const uint16_t* weight, uint64_t weight_stride,
                                                                          const uint16_t* residual, uint64_t residual_stride,
                                                                          uint64_t rows, uint64_t columns, uint64_t length,
                                                                          unsigned int* overflowed) {
    nn__matrix__zzprivate_grouped_sum_inputs(4ull, out, out_stride, gate, values, values_stride, weight, weight_stride, residual,
                                             residual_stride, rows, columns, length, overflowed);
}

/* ══ ⭐⭐⭐ THE EXPERT-MAJOR GEMM — AN EXPERT APPLIED TO A SET OF ROWS ══════════════════════════════════
 *
 * ⚖ *"we need expert major verbs"*. Every matrix is an expert — a slot of a collection, dense or routed — and
 * the unit of work is one applied to several rows of `x` at once, so each weight is read once for all of
 * them: a dense projection over a batch is an expert whose rows are all of it, a routed expert's are the
 * rows that picked it.
 * ⭐ `rows` IS A LIST OF PAIRS, `count` of them: pair `j` is `rows[2j]`, the row of `x` it reads (`cols` wide),
 *   and `rows[2j + 1]`, the row of `out` it writes (`out_rows` wide). The two differ where a batch's rows
 *   fan out — a row's eight picks each get their own row of gate_up — and fan back in: a pick's down result
 *   lands on the row that made it.
 * ⭐⭐ TILED BY THE SILICON'S OWN NUMBERS (`nn__silicon__gemm_tile`): a block takes `w_rows` rows of the matrix
 *   and walks the pairs `x_rows` at a time; each lane decodes one code of each of its rows and multiplies it
 *   into all `x_rows` rows of `x` before decoding the next. The lanes' parts are then folded, one fold per
 *   (row, pair) of the tile, which every lane of the block reaches together because the tile loops are the
 *   block's, not the lane's — the tile's sums folded together, `lanes_sums`, so the block waits once a tile.
 * ⛳ A ROW PAST WHAT `w_room` AND `l_room` HOLD IS COMPUTED AND NOT WRITTEN, so every lane still reaches every
 *   fold; the caller refuses such a matrix before launching, as it does for the gemv.
 * ⛳ ITS SUMS ARE ITS OWN ORDER, NOT THE GEMV's: with one lane each sum runs over the columns in order, a product and
 *   a sum each rounded, where the GEMV's leaves fuse them (⚖ 2026-12-15 *"i am ok at gemv vs gemm being different"*). */
static __device__ inline const uint16_t* nn_base__turboquant__levels(uint64_t d);   /* a width's levels — below */
static __device__ inline void nn__expert__zzprivate_rows(uint16_t* out, float* acc, const uint8_t* weights,
                                                         uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                         const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                         uint64_t count, uint64_t d, uint64_t out_rows,
                                                         uint64_t cols, unsigned int* overflowed) {
    const nn__gemm_tile tile = nn__silicon__gemm_tile();
    const uint32_t WR = tile.w_rows, XR = tile.x_rows;
    const uint64_t per = nn__turboquant__values_per_container(d), row_bytes = nn__turboquant__row_bytes(d, cols);
    const uint64_t units = nn__turboquant__zzpackage_units(cols, per), rows_held = row_bytes == 0ull ? 0ull : weights_room / row_bytes;
    const uint64_t held = d == 16ull || rows_held < scales_room / 2ull ? rows_held : scales_room / 2ull;
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint32_t mask = nn__turboquant__zzpackage_mask(d);
    /* ⭐ IN PAIRS where a container holds an even number of codes and a row of `values` an even number of columns — 4 and
     *   8 bits, every matrix of the models shipped — so a pair never straddles a container or a row's end, and `values`'s
     *   pair is one aligned word. `nn__silicon__dot2`; the codes' levels are the table's halves, as they are. */
    const bool pairs = d != 16ull && per % 2ull == 0ull && cols % 2ull == 0ull;
    /* …one aligned word where `values` lies on four bytes; elsewhere its two halves read apart into the same word (a card
     *   that faults on a misaligned word: NVIDIA's), the same dot of the same values */
    const bool word = ((uint64_t)(uintptr_t)values) % 4ull == 0ull;
    /* ⛳ AN OPENCL CARD'S TEXT NAMES A TABLE EVEN AT 16 BITS, WHICH READS NONE (`pairs` is false there): a pointer chosen
     *   between the table and null is a join of the table's address space and a generic null, which Qualcomm's OpenCL
     *   compiler refuses whole — "PHI node operands are not the same type as the result", the process aborted (`MEASURED`
     *   the Adreno 660, measurements/2026-11-11_nn184_adreno_razer_edge.md). The other compilers keep the null: the table
     *   named there too rescheduled fifteen of amd_rocm6_wave64's kernels, and the 2B decoded 1.1% slower on the MI50
     *   (`MEASURED` node03, measurements/2026-11-11_nn187_adreno_family_razer_edge.md). */
#if defined(__OPENCL_C_VERSION__)
    const uint16_t* levels = nn_base__turboquant__levels(d == 16ull ? 8ull : d);
#else
    const uint16_t* levels = d == 16ull ? 0 : nn_base__turboquant__levels(d);
#endif
    for (uint64_t r0 = (uint64_t)nn__silicon__block() * WR; r0 < out_rows; r0 += (uint64_t)nn__silicon__blocks() * WR) {
        const uint8_t* base[NN__GEMM_TILE__W_ROWS_MAX];
        for (uint32_t a = 0u; a < WR; ++a)
            base[a] = r0 + a < held && r0 + a < out_rows ? weights + (r0 + a) * row_bytes : 0;
        for (uint64_t j0 = 0ull; j0 < count; j0 += XR) {
            const uint16_t* xr[NN__GEMM_TILE__X_ROWS_MAX];
            for (uint32_t b = 0u; b < XR; ++b)
                xr[b] = j0 + b < count ? values + (uint64_t)rows[2ull * (j0 + b)] * cols : 0;
            float part[NN__GEMM_TILE__W_ROWS_MAX][NN__GEMM_TILE__X_ROWS_MAX];
            for (uint32_t a = 0u; a < WR; ++a)
                for (uint32_t b = 0u; b < XR; ++b) part[a][b] = 0.0f;
            for (uint64_t u = lane; u < units; u += lanes) {
                uint32_t unit[NN__GEMM_TILE__W_ROWS_MAX];
                for (uint32_t a = 0u; a < WR; ++a)
                    unit[a] = base[a] ? (uint32_t)base[a][u * 2ull] | ((uint32_t)base[a][u * 2ull + 1ull] << 8) : 0u;
                const uint64_t c0 = u * per;
                if (pairs) {
                    /* two codes at a time: their levels as two halves, `values`'s two columns as one word, one dot */
                    for (uint64_t s = 0ull; s < per && c0 + s < cols; s += 2ull) {
                        uint32_t xv2[NN__GEMM_TILE__X_ROWS_MAX];
                        for (uint32_t b = 0u; b < XR; ++b)
                            xv2[b] = !xr[b] ? 0u : word ? *(const uint32_t*)(const void*)(xr[b] + c0 + s)
                                                        : (uint32_t)xr[b][c0 + s] | ((uint32_t)xr[b][c0 + s + 1ull] << 16);
                        for (uint32_t a = 0u; a < WR; ++a) {
                            const uint32_t w2 = (uint32_t)levels[(unit[a] >> (uint32_t)(d * s)) & mask]
                                              | ((uint32_t)levels[(unit[a] >> (uint32_t)(d * (s + 1ull))) & mask] << 16);
                            for (uint32_t b = 0u; b < XR; ++b) part[a][b] = nn__silicon__dot2(w2, xv2[b], part[a][b]);
                        }
                    }
                    continue;
                }
                for (uint64_t s = 0ull; s < per && c0 + s < cols; ++s) {
                    float xv[NN__GEMM_TILE__X_ROWS_MAX];
                    for (uint32_t b = 0u; b < XR; ++b)
                        xv[b] = xr[b] ? nn__silicon__half_to_float(xr[b][c0 + s]) : 0.0f;
                    for (uint32_t a = 0u; a < WR; ++a) {
                        const float level = nn__turboquant__zzpackage_level(d, (unit[a] >> (uint32_t)(d * s)) & mask);
                        for (uint32_t b = 0u; b < XR; ++b) part[a][b] += level * xv[b];
                    }
                }
            }
            float sums[NN__GEMM_TILE__W_ROWS_MAX * NN__GEMM_TILE__X_ROWS_MAX];
            for (uint32_t a = 0u; a < WR; ++a)
                for (uint32_t b = 0u; b < XR; ++b) sums[a * XR + b] = part[a][b];
            nn__silicon__lanes_sums(sums, WR * XR);
            for (uint32_t a = 0u; a < WR; ++a)
                for (uint32_t b = 0u; b < XR; ++b) {
                    const float sum = sums[a * XR + b];
                    const uint64_t r = r0 + a, j = j0 + b;
                    if (lane != 0ull || !base[a] || j >= count) continue;
                    const float scale = d == 16ull ? 1.0f : nn__silicon__half_to_float(
                                            (uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
                    const uint64_t at = (uint64_t)rows[2ull * j + 1ull] * out_rows + r;
                    if (out) {
                        bool hit = false;
                        out[at] = nn__primitives__zzpackage_float_to_half(sum * scale, &hit);
                        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
                    } else {
                        acc[at] += sum * scale * nn__silicon__half_to_float(weight[rows[2ull * j]]);
                    }
                }
        }
    }
}

/* `out[pair's out row][r] = W[r] · x[pair's x row]`, rounded to a half, for every pair. */
static __device__ inline void nn_base__expert__rows_body(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                          const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                          const uint32_t* rows, uint64_t count, uint64_t d,
                                                          uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    nn__expert__zzprivate_rows(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, d, out_rows, columns, overflowed);
}

/* ⭐ AND WEIGHTED ONTO A RUNNING SUM: `acc[pair's out row][r] += w[pair's x row] · (W[r] · x[pair's x row])`, in
 *   fp32 — the MoE's down, one expert a launch, each pick's weight found at the pick's own row. The sum stays
 *   fp32 across every expert of the batch and is rounded once, by `rows_finish`, as the one-row sum door
 *   rounds once. ⛔ A CALL'S PAIRS NAME DISTINCT OUT ROWS — nn's contract, so a family may write a pair's sums without
 *   guarding against another pair of the same call (the MoE's down hands one expert's picks, a pick's row its own).
 *   This body owns a matrix row a block and adds a row's pairs in turn, so a repeat would not race here — a caller may
 *   not count on that. */
static __device__ inline void nn_base__expert__rows_sum_body(float* acc, const uint8_t* weights, uint64_t weights_room,
                                                              const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                              const uint32_t* rows, const uint16_t* weight, uint64_t count,
                                                              uint64_t d, uint64_t out_rows, uint64_t columns) {
    nn__expert__zzprivate_rows(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns, 0);
}

/* ⭐ SEVERAL EXPERTS, EACH OVER ITS OWN PAIRS, IN ONE LAUNCH — the batch's gate_ups, or a layer's q, k and v.
 *   Each group is the body above in turn; the groups write disjoint outputs and only read `x`, so every
 *   block makes the same calls in the same order and no block waits on another between them. */
static __device__ inline void nn_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16_body(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                            const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    for (uint64_t i = 0ull; i < gate.count && i < NN__EXPERT_GROUPS__MAX; ++i) {
        const uint64_t row_bytes = nn__turboquant__row_bytes(gate.d[i], columns);
        nn__expert__zzprivate_rows(out + gate.out_at[i], 0, (const uint8_t*)(uintptr_t)gate.codes[i], gate.out_rows[i] * row_bytes,
                                   (const uint8_t*)(uintptr_t)gate.luts[i], gate.out_rows[i] * 2ull, values, rows + 2ull * gate.pairs_at[i],
                                   0, gate.pairs[i], gate.d[i], gate.out_rows[i], columns, overflowed);
    }
}

/* ⭐ AND THE ROUNDING: `out[i] = residual[i] + acc[i]` as a half, and `acc[i]` back to zero for the next batch's
 *   sum. `residual` may be `out`: each element reads its own before writing it. */
static __device__ inline void nn_base__expert__rows_finish_body(uint16_t* out, float* acc, const uint16_t* residual,
                                                                 uint64_t length, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(residual[i]) + acc[i], &hit);
        acc[i] = 0.0f;
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ AND THE ROUNDING WHERE EACH PICK KEPT ITS OWN SUM: `acc` holds `n` rows of `k` picks of `cols` floats, a pick's slot
 *   written by its expert alone, and `out[t][c] = residual[t][c] + Σ_j acc[t][j][c]`, the picks added in their order, as a
 *   half; `acc` back to zero. ⭐ WHICH EXPERT RAN FIRST CHANGES NOTHING — the experts of a chunk run in whatever order
 *   suits the memory (the resident first), and a sum in that order would differ by an ulp from one run to the next. */
static __device__ inline void nn_base__expert__rows_reduce_body(uint16_t* out, float* acc, const uint16_t* residual, uint64_t length,
                                                                 uint64_t key, uint64_t columns, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length * columns; i += nn__kernels__zzprivate_stride()) {
        const uint64_t t = i / columns, c = i % columns;
        float s = 0.0f;
        for (uint64_t j = 0ull; j < key; ++j) {
            float* a = acc + (t * key + j) * columns + c;
            s += *a;
            *a = 0.0f;
        }
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(residual[i]) + s, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ══ ⭐⭐ A LAYER'S OTHER STEPS OVER `rows` POSITIONS AT ONCE — WHAT A PROMPT NEEDS BESIDE THE GEMM ══════════
 *
 * A prompt of `rows` positions goes through a layer as matrices, a row a position, and the steps that are not
 * a projection become these: each the one-position body run once a row inside one launch, so a row's answer
 * is what the one-position door gives for that position, bit for bit, and the check is that door called once
 * a row. Rows are `x_stride` / `o_stride` elements apart where a caller's layout needs it. */

/* Each row normed: a block a row, as the one-row door is one block. */
static __device__ inline void nn_base__matrix__rmsnorm_fp16_fp16_fp16_body(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length,
                                                           uint64_t rows, uint64_t x_stride, uint64_t o_stride,
                                                           float epsilon, unsigned int* overflowed) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks())
        nn_base__vector__rmsnorm_fp16_fp16_fp16_body(out + r * o_stride, values + r * x_stride, weight, length, epsilon, overflowed);
}

/* Each row's heads rotated by that row's own angles: row `r`'s angles are `cs + r·rot` (the `rot/2` cosines,
 * then the sines), and each of its `heads` heads, `head_stride` apart, has its first `rot` elements rotated —
 * the partial RoPE of one position, every position at once. `o` may be `x`. */
static __device__ inline void nn_base__matrix__rotate_halves_body(uint16_t* out, const uint16_t* values, const float* angles, uint64_t rows,
                                                        uint64_t heads, uint64_t head_stride, uint64_t row_stride,
                                                        uint64_t rotated, unsigned int* overflowed) {
    const uint64_t pairs = rotated / 2ull, per_row = heads * pairs, n = rows * per_row;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < n; i += nn__kernels__zzprivate_stride()) {
        const uint64_t r = i / per_row, rest = i - r * per_row, e = rest / pairs, k = rest - e * pairs;
        const uint64_t at = r * row_stride + e * head_stride + k;
        const float a = nn__silicon__half_to_float(values[at]), b = nn__silicon__half_to_float(values[at + pairs]);
        const float c = angles[r * rotated + k], s = angles[r * rotated + pairs + k];
        bool hit = false;
        out[at] = nn__primitives__zzpackage_float_to_half(a * c - b * s, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        hit = false;
        out[at + pairs] = nn__primitives__zzpackage_float_to_half(b * c + a * s, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ ROPE ON ADJACENT PAIRS — DeepSeek-V4's and GLM 5.3's `rope_interleave`: pair `k` of a head is its elements `2k` and
 * `2k + 1`, turned as the complex number `x[2k] + i·x[2k+1]` by the angle whose cosine `cs` holds at `k` and sine at
 * `rot/2 + k` (as `nn__vector__rope_angles` writes them). `x` and `o` point at the first rotated element of head 0 and a head is
 * `head_stride` halves on, so the rotated part may be a head's tail. `inverse` turns the other way — the sines negated. */
static __device__ inline void nn_base__vector__rotate_adjacent_pairs_body(uint16_t* out, const uint16_t* values, const float* angles, uint64_t heads,
                                                               uint64_t head_stride, uint64_t rotated, uint64_t inverse,
                                                               unsigned int* overflowed) {
    const uint64_t pairs = rotated / 2ull, n = heads * pairs;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < n; i += nn__kernels__zzprivate_stride()) {
        const uint64_t h = i / pairs, k = i - h * pairs, at = h * head_stride + 2ull * k;
        const float a = nn__silicon__half_to_float(values[at]), b = nn__silicon__half_to_float(values[at + 1ull]);
        const float c = angles[k], sn = inverse != 0ull ? -angles[pairs + k] : angles[pairs + k];
        bool hit = false;
        out[at] = nn__primitives__zzpackage_float_to_half(a * c - b * sn, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        hit = false;
        out[at + 1ull] = nn__primitives__zzpackage_float_to_half(b * c + a * sn, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* The same, each row by its own angles: row `r`'s values `row_stride` halves on, its angles at `angles + r·rotated` —
 * a chunk's positions turned in one launch, an element row `r`'s one-row door's to the bit. `out` may be `values`. */
static __device__ inline void nn_base__matrix__rotate_adjacent_pairs_body(uint16_t* out, const uint16_t* values, const float* angles, uint64_t rows,
                                                               uint64_t heads, uint64_t head_stride, uint64_t row_stride, uint64_t rotated,
                                                               uint64_t inverse, unsigned int* overflowed) {
    const uint64_t pairs = rotated / 2ull, per_row = heads * pairs, n = rows * per_row;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < n; i += nn__kernels__zzprivate_stride()) {
        const uint64_t r = i / per_row, rest = i - r * per_row, h = rest / pairs, k = rest - h * pairs;
        const uint64_t at = r * row_stride + h * head_stride + 2ull * k;
        const float a = nn__silicon__half_to_float(values[at]), b = nn__silicon__half_to_float(values[at + 1ull]);
        const float c = angles[r * rotated + k];
        const float sn = inverse != 0ull ? -angles[r * rotated + pairs + k] : angles[r * rotated + pairs + k];
        bool hit = false;
        out[at] = nn__primitives__zzpackage_float_to_half(a * c - b * sn, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        hit = false;
        out[at + 1ull] = nn__primitives__zzpackage_float_to_half(b * c + a * sn, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* The angles of positions `first .. first + rows`, row `r` at `cs + r·head_dim`: the one-position body's
 * arithmetic, item for item. */
static __device__ inline void nn_base__matrix__rope_angles_body(float* angles, uint64_t first, float theta, uint64_t head_dimension,
                                                               uint64_t rows) {
    const uint64_t pairs = head_dimension / 2ull, n = rows * pairs;
    const float r = nn__silicon__expf(-2.0f / (float)(uint32_t)head_dimension * nn__silicon__logf(theta));
    for (uint64_t i = nn__kernels__zzprivate_first(); i < n; i += nn__kernels__zzprivate_stride()) {
        const uint64_t row = i / pairs, k = i - row * pairs;
        float frequency = 1.0f;
        for (uint64_t m = 0ull; m < k; ++m) frequency *= r;
        const float angle = (float)(first + row) * frequency;
        angles[row * head_dimension + k] = nn__silicon__cosf(angle);
        angles[row * head_dimension + pairs + k] = nn__silicon__sinf(angle);
    }
}

/* ⭐ M-RoPE's ANGLES — a row's three positions, its time, its row and its column in an image (`positions + 3r`), each
 *   frequency taking one of them, interleaved: frequency `k` takes the row's when `k % 3 == 1` and `k < 3·h`, the
 *   column's when `k % 3 == 2` and `k < 3·w`, and the time's otherwise — `h` in the low 16 bits of `sections`, `w` in
 *   the next 16 (Qwen 3.5's 11 and 10). Laid out as `angles_rows`' and the same arithmetic item for item, so a row
 *   whose three positions are one position has that position's angles to the bit: text is RoPE as before. */
static __device__ inline void nn_base__matrix__rope_angles_multimodal_body(float* angles, const uint32_t* positions, float theta,
                                                                     uint64_t head_dimension, uint64_t rows, uint64_t sections) {
    const uint64_t pairs = head_dimension / 2ull, n = rows * pairs;
    const uint64_t by_row = sections & 0xFFFFull, by_column = (sections >> 16) & 0xFFFFull;
    const float r = nn__silicon__expf(-2.0f / (float)(uint32_t)head_dimension * nn__silicon__logf(theta));
    for (uint64_t i = nn__kernels__zzprivate_first(); i < n; i += nn__kernels__zzprivate_stride()) {
        const uint64_t row = i / pairs, k = i - row * pairs, third = k - (k / 3ull) * 3ull;
        const uint64_t which = (third == 1ull && k < 3ull * by_row) ? 1ull : (third == 2ull && k < 3ull * by_column) ? 2ull : 0ull;
        float frequency = 1.0f;
        for (uint64_t m = 0ull; m < k; ++m) frequency *= r;
        const float angle = (float)(uint64_t)positions[3ull * row + which] * frequency;
        angles[row * head_dimension + k] = nn__silicon__cosf(angle);
        angles[row * head_dimension + pairs + k] = nn__silicon__sinf(angle);
    }
}

/* ⭐ A VISION TOWER'S ANGLES — axial: a patch's row and its column (`positions + 2r`), the first half of the frequencies
 *   the row's and the second the column's, each half the same ladder (`theta^(-2k/(head_dim/2))`, Qwen 3.5's tower:
 *   18 and 18 of a 72-wide head), laid out as `angles_rows`' so `nn__matrix__rotate_halves` turns the whole head with them. */
static __device__ inline void nn_base__matrix__rope_angles_axial_body(float* angles, const uint32_t* positions, float theta,
                                                                     uint64_t head_dimension, uint64_t rows) {
    const uint64_t pairs = head_dimension / 2ull, per_axis = pairs / 2ull, n = rows * pairs;
    const float r = nn__silicon__expf(-2.0f / (float)(uint32_t)pairs * nn__silicon__logf(theta));
    for (uint64_t i = nn__kernels__zzprivate_first(); i < n; i += nn__kernels__zzprivate_stride()) {
        const uint64_t row = i / pairs, k = i - row * pairs, axis = k < per_axis ? 0ull : 1ull, kk = k - axis * per_axis;
        float frequency = 1.0f;
        for (uint64_t m = 0ull; m < kk; ++m) frequency *= r;
        const float angle = (float)(uint64_t)positions[2ull * row + axis] * frequency;
        angles[row * head_dimension + k] = nn__silicon__cosf(angle);
        angles[row * head_dimension + pairs + k] = nn__silicon__sinf(angle);
    }
}

/* ⭐ LAYERNORM, A ROW AT A TIME — the mean taken off and the variance's root divided, then the gain and the bias:
 *   `o = (x - mean) / sqrt(var + eps) · w + b`, in fp32 inside. A block a row, its lanes folded, as `nn__matrix__rmsnorm_fp16_fp16_fp16`;
 *   rows `x_stride` / `o_stride` elements apart. */
static __device__ inline void nn_base__matrix__layernorm_body(uint16_t* out, const uint16_t* values, const uint16_t* weight,
                                                             const uint16_t* b, uint64_t length, uint64_t rows,
                                                             uint64_t x_stride, uint64_t o_stride, float epsilon,
                                                             unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const uint16_t* xr = values + r * x_stride;
        uint16_t* orow = out + r * o_stride;
        const float mean = nn__reduce__zzpackage_partials(xr, 0, 1ull, 0, 0, 0ull, false, length) / (float)length;   /* 1a */
        nn__reduce__partials squares;                                    /* 1a: (x − mean)², a float term a unit */
        nn__reduce__zzpackage_open(&squares);
        for (uint64_t p = lane; p < NN__REDUCE__PARTIALS; p += lanes)
            for (uint64_t i = p; i < length; i += NN__REDUCE__PARTIALS) {
                const float d = nn__silicon__half_to_float(xr[i]) - mean;
                nn__reduce__zzpackage_take(d, d, i, length, 1ull, false, &squares);
            }
        const float sq = nn__reduce__zzpackage_close(&squares);
        const float inv = 1.0f / nn__silicon__sqrtf(sq / (float)length + epsilon);
        for (uint64_t i = lane; i < length; i += lanes) {
            const float v = (nn__silicon__half_to_float(xr[i]) - mean) * inv * nn__silicon__half_to_float(weight[i])
                          + nn__silicon__half_to_float(b[i]);
            bool hit = false;
            orow[i] = nn__primitives__zzpackage_float_to_half(v, &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
}

/* Every row of `n` with the bias `b` added — a layer's bias over its rows. `o` may be `x`. */
static __device__ inline void nn_base__matrix__add_bias_body(uint16_t* out, const uint16_t* values, const uint16_t* b,
                                                               uint64_t length, uint64_t rows, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length * rows; i += nn__kernels__zzprivate_stride()) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(values[i]) + nn__silicon__half_to_float(b[i % length]),
                                                       &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* erf, Abramowitz and Stegun's 7.1.26: within 1.5e-7 of it, from `expf` — nn's own, so every family's is this one. */
static __device__ inline float nn__vector__zzprivate_erf(float values) {
    const float a = values < 0.0f ? -values : values, t = 1.0f / (1.0f + 0.3275911f * a);
    const float y = 1.0f - ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f)
                         * t * nn__silicon__expf(-a * a);
    return values < 0.0f ? -y : y;
}

/* ⭐ GELU, ELEMENT BY ELEMENT — `exact` 1: `x/2 · (1 + erf(x/√2))`; 0: the tanh form,
 *   `x/2 · (1 + tanh(√(2/π)·(x + 0.044715·x³)))`, tanh from `expf` as `1 - 2/(e^{2z} + 1)`. `o` may be `x`. */
static __device__ inline void nn_base__vector__gelu_body(uint16_t* out, const uint16_t* values, uint64_t length, uint64_t exact,
                                                          unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const float v = nn__silicon__half_to_float(values[i]);
        float g;
        if (exact != 0ull) {
            g = 0.5f * v * (1.0f + nn__vector__zzprivate_erf(v * 0.70710678118654752f));
        } else {
            const float z = 0.79788456080286536f * (v + 0.044715f * v * v * v);
            g = 0.5f * v * (2.0f - 2.0f / (nn__silicon__expf(2.0f * z) + 1.0f));
        }
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(g, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* tanh, element by element, from `expf` as `1 - 2/(e^{2x} + 1)` — GELU's tanh form's: a diffusion transformer's gates.
 *   `o` may be `x`. */
static __device__ inline void nn_base__vector__tanh_fp16_fp16_body(uint16_t* out, const uint16_t* values, uint64_t length, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const float v = nn__silicon__half_to_float(values[i]);
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(1.0f - 2.0f / (nn__silicon__expf(2.0f * v) + 1.0f), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ A CONVOLUTION'S ROWS — a picture `x` kept a pixel a row (H x W pixels of C halves, row-major), and the rows a
 *   convolution multiplies: output pixel `r0 + r` of an Ho x Wo raster (Wo given) gets the kh x kw window its kernel
 *   reads, in the order (dy, dx, c) — so a matrix whose row is an output channel's kernel in that order is the
 *   convolution, as an ordinary product over rows. The window starts at (oy·stride − pad_top, ox·stride − pad_left) of
 *   the picture upsampled `up` times by its nearest pixel (1: as it is; 2: each pixel 2 x 2 — an upsampling layer and
 *   the convolution after it in one), and what falls outside it is 0 — the padding. `rows` output pixels from `r0`, a
 *   picture of any size a chunk at a time. */
static __device__ inline void nn_base__convolution__unfold_rows_body(uint16_t* out, const uint16_t* values, uint64_t H, uint64_t weights, uint64_t C,
                                                             uint64_t kh, uint64_t kw, uint64_t stride, uint64_t pad_top,
                                                             uint64_t pad_left, uint64_t up, uint64_t Wo, uint64_t r0,
                                                             uint64_t rows) {
    const uint64_t K = kh * kw * C, Hu = H * up, Wu = weights * up;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < rows * K; i += nn__kernels__zzprivate_stride()) {
        const uint64_t r = i / K, k = i - r * K, dy = k / (kw * C), dx = (k / C) % kw, c = k % C;
        const uint64_t p = r0 + r, oy = p / Wo, ox = p - oy * Wo;
        const uint64_t iy = oy * stride + dy, ix = ox * stride + dx;              /* in the padded picture */
        const bool inside = iy >= pad_top && ix >= pad_left && iy - pad_top < Hu && ix - pad_left < Wu;
        out[i] = inside ? values[(((iy - pad_top) / up) * weights + (ix - pad_left) / up) * C + c] : (uint16_t)0u;
    }
}

/* Channels to space: `x` (H x W pixels of f·f·C, channel (i·f + j)·C + c) to `o` (H·f x W·f pixels of C), pixel (y·f + i,
 *   x·f + j)'s channel c being x's pixel (y, x)'s channel (i·f + j)·C + c — a sub-pixel layer's shuffle. */
static __device__ inline void nn_base__convolution__depth_to_space_rows_body(uint16_t* out, const uint16_t* values, uint64_t H, uint64_t weights,
                                                                     uint64_t C, uint64_t f) {
    const uint64_t Wf = weights * f;
    for (uint64_t n = nn__kernels__zzprivate_first(); n < H * f * Wf * C; n += nn__kernels__zzprivate_stride()) {
        const uint64_t pix = n / C, c = n - pix * C, oy = pix / Wf, ox = pix - oy * Wf;
        const uint64_t y = oy / f, i = oy - y * f, xx = ox / f, j = ox - xx * f;
        out[n] = values[(y * weights + xx) * f * f * C + (i * f + j) * C + c];
    }
}

/* SiLU, element by element: x·sigmoid(x) = x / (1 + e^{-x}). `o` may be `x`. */
static __device__ inline void nn_base__vector__silu_body(uint16_t* out, const uint16_t* values, uint64_t length, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const float v = nn__silicon__half_to_float(values[i]);
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(v / (1.0f + nn_base__float__exp(-v)), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ ATTENTION OVER A SET — every row of it attends every row of it, no mask: a picture's patches. Each row of `qkv` is
 *   its query, key and value side by side (`[3][heads][head_dim]`); `o`'s row is the heads' answers. A block a (row,
 *   head): its lanes share the keys, each keeping its own running largest score, sum and weighted values (a softmax
 *   that never holds the scores), merged across the lanes at the end — so a set of any size costs its rows, not their
 *   square, in memory. `head_dim` at most `NN__ATTENTION__SET_HEAD_MAX`. */
#define NN__ATTENTION__SET_HEAD_MAX 128u
static __device__ inline void nn_base__matrix__attention_set_body(uint16_t* out, const uint16_t* qkv, uint64_t rows, uint64_t heads,
                                                            uint64_t head_dimension, unsigned int* overflowed) {
    const uint64_t H = heads * head_dimension, stride = 3ull * H;
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const float scale = 1.0f / nn__silicon__sqrtf((float)(uint32_t)head_dimension), none = -3.0e38f;
    for (uint64_t i = nn__silicon__block(); i < rows * heads; i += nn__silicon__blocks()) {
        const uint64_t r = i / heads, e = i - r * heads;
        const uint16_t* q = qkv + r * stride + e * head_dimension;
        float acc[NN__ATTENTION__SET_HEAD_MAX];
        for (uint64_t d = 0ull; d < head_dimension; ++d) acc[d] = 0.0f;
        float m = none, s = 0.0f;
        for (uint64_t j = lane; j < rows; j += lanes) {
            const uint16_t* k = qkv + j * stride + H + e * head_dimension;
            float dot = nn__reduce__zzpackage_partials_alone(q, 0, 1ull, k, 0, 1ull, false, head_dimension);   /* 1a */
            dot *= scale;
            if (dot > m) {
                const float f = nn__silicon__expf(m - dot);
                s *= f;
                for (uint64_t d = 0ull; d < head_dimension; ++d) acc[d] *= f;
                m = dot;
            }
            const float p = nn__silicon__expf(dot - m);
            s += p;
            const uint16_t* v = k + H;
            for (uint64_t d = 0ull; d < head_dimension; ++d) acc[d] += p * nn__silicon__half_to_float(v[d]);
        }
        const float largest = nn__silicon__lanes_max(m);
        const float f = m > none ? nn__silicon__expf(m - largest) : 0.0f;          /* a lane that had no key: nothing */
        s *= f;
        for (uint64_t d = 0ull; d < head_dimension; ++d) acc[d] *= f;
        const float total = nn__silicon__lanes_sum(s);
        nn__silicon__lanes_sums(acc, (uint32_t)head_dimension);
        for (uint64_t d = lane; d < head_dimension; d += lanes) {
            bool hit = false;
            out[r * H + e * head_dimension + d] = nn__primitives__zzpackage_float_to_half(acc[d] / total, &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
}

/* ⭐ ATTENTION OVER ROWS, EACH ROW'S KEYS AS FAR AS ITS LIMIT — query row `r` attends the key rows `0 .. limits[r]`: a
 *   diffusion transformer's sequence, its prompt causal (a row's limit itself plus one), a reference picture's rows its
 *   whole block (the block's end), the generated picture's every row (the whole length); and in a later step, the
 *   prompt's keys and values kept from the first, the picture's rows alone — `q` their rows, the keys every row. `q`, `k`
 *   and `v` rows `q_stride` / `kv_stride` apart, a row's heads side by side; `o`'s row the heads' answers. As `set`: a block
 *   a (row, head), its lanes keeping their own running largest score, sum and weighted values, merged at the end.
 *   `head_dim` at most `NN__ATTENTION__SET_HEAD_MAX`; a row whose limit is 0 answers zeros. */
static __device__ inline void nn_base__matrix__attention_limits_body(uint16_t* out, const uint16_t* query, const uint16_t* k,
                                                               const uint16_t* values, const uint32_t* limits, uint64_t rows,
                                                               uint64_t heads, uint64_t head_dimension, uint64_t q_stride,
                                                               uint64_t kv_stride, unsigned int* overflowed) {
    const uint64_t H = heads * head_dimension;
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const float scale = 1.0f / nn__silicon__sqrtf((float)(uint32_t)head_dimension), none = -3.0e38f;
    for (uint64_t i = nn__silicon__block(); i < rows * heads; i += nn__silicon__blocks()) {
        const uint64_t r = i / heads, e = i - r * heads, keys = (uint64_t)limits[r];
        const uint16_t* qr = query + r * q_stride + e * head_dimension;
        float acc[NN__ATTENTION__SET_HEAD_MAX];
        for (uint64_t d = 0ull; d < head_dimension; ++d) acc[d] = 0.0f;
        float m = none, s = 0.0f;
        for (uint64_t j = lane; j < keys; j += lanes) {
            const uint16_t* kr = k + j * kv_stride + e * head_dimension;
            float dot = nn__reduce__zzpackage_partials_alone(qr, 0, 1ull, kr, 0, 1ull, false, head_dimension);   /* 1a */
            dot *= scale;
            if (dot > m) {
                const float f = nn__silicon__expf(m - dot);
                s *= f;
                for (uint64_t d = 0ull; d < head_dimension; ++d) acc[d] *= f;
                m = dot;
            }
            const float p = nn__silicon__expf(dot - m);
            s += p;
            const uint16_t* vr = values + j * kv_stride + e * head_dimension;
            for (uint64_t d = 0ull; d < head_dimension; ++d) acc[d] += p * nn__silicon__half_to_float(vr[d]);
        }
        const float largest = nn__silicon__lanes_max(m);
        const float f = m > none ? nn__silicon__expf(m - largest) : 0.0f;          /* a lane that had no key: nothing */
        s *= f;
        for (uint64_t d = 0ull; d < head_dimension; ++d) acc[d] *= f;
        const float total = nn__silicon__lanes_sum(s);
        nn__silicon__lanes_sums(acc, (uint32_t)head_dimension);
        for (uint64_t d = lane; d < head_dimension; d += lanes) {
            bool hit = false;
            out[r * H + e * head_dimension + d] = nn__primitives__zzpackage_float_to_half(total > 0.0f ? acc[d] / total : 0.0f, &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
}

/* Every row of `n` of `y`, scaled channel by channel by `g`, added to `x`'s: `o = x + g·y` — a diffusion transformer's
 * gated residual, one gate a channel for every row. `o` may be `x`. */
static __device__ inline void nn_base__matrix__gated_add_body(uint16_t* out, const uint16_t* first, const uint16_t* second,
                                                                    const uint16_t* gate, uint64_t length, uint64_t rows,
                                                                    unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length * rows; i += nn__kernels__zzprivate_stride()) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(
                   nn__silicon__half_to_float(first[i]) + nn__silicon__half_to_float(gate[i % length]) * nn__silicon__half_to_float(second[i]),
                   &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ CAUSAL ATTENTION, `rows` QUERIES: row `r` is position `first + r` and attends the cache's rows
 *   `0 .. first + r`, so its keys and values must already be in the cache. A block a (row, query head); the
 *   weights go to `p + (r·q_heads + h)·(first + rows)`, and the second launch mixes them, as for one query. */
static __device__ inline void nn_base__matrix__attention_causal_scores_body(float* scores, const uint16_t* query, const uint16_t* keys,
                                                                       uint64_t query_heads, uint64_t key_value_heads,
                                                                       uint64_t head_dimension, uint64_t first, uint64_t rows) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension, span = first + rows;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension);
    for (uint64_t i = nn__silicon__block(); i < rows * query_heads; i += nn__silicon__blocks()) {
        const uint64_t r = i / query_heads, h = i - r * query_heads;
        nn__attention__zzprivate_scores_head(scores + i * span, query + i * head_dimension, keys + (h / group) * head_dimension, row, head_dimension,
                                             first + r + 1ull, scale);
    }
}

static __device__ inline void nn_base__matrix__attention_causal_mix_body(uint16_t* out, const float* scores, const uint16_t* values,
                                                                    uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                    uint64_t first, uint64_t rows, unsigned int* overflowed) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension, span = first + rows;
    for (uint64_t i = nn__silicon__block(); i < rows * query_heads; i += nn__silicon__blocks()) {
        const uint64_t r = i / query_heads, h = i - r * query_heads;
        nn__attention__zzprivate_mix_head(out + i * head_dimension, scores + i * span, values + (h / group) * head_dimension, row, head_dimension,
                                          first + r + 1ull, overflowed);
    }
}

/* ⭐ THE OUTPUT GATE OF GATED ATTENTION: `o = att · σ(gate)`, the gate the second half of each head's pair in `qg`
 *   (`[head][query · gate]`, as q_proj leaves them), over `heads` heads of every row. The sigmoid is rounded to a
 *   half before the multiply, as the one-position verbs round it. */
static __device__ inline void nn_base__matrix__attention_gate_body(uint16_t* out, const uint16_t* att, const uint16_t* qg,
                                                                  uint64_t heads, uint64_t head_dimension, unsigned int* overflowed) {
    const uint64_t n = heads * head_dimension;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < n; i += nn__kernels__zzprivate_stride()) {
        const uint64_t h = i / head_dimension, e = i - h * head_dimension;
        const float v = nn__silicon__half_to_float(qg[h * 2ull * head_dimension + head_dimension + e]);
        bool hit = false;
        const uint16_t gate = nn__primitives__zzpackage_float_to_half(1.0f / (1.0f + nn__silicon__expf(-v)), &hit);
        out[i] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(att[i]) * nn__silicon__half_to_float(gate), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ THE DELTANET'S GATES FOR EVERY ROW: `β = σ(b)` and `g = −e^{A_log} · softplus(a + dt_bias)`, head `h` of each
 *   row taking `A_log[h]` and `dt_bias[h]`. Each intermediate is rounded to a half where the one-position verbs
 *   round it, so a row's gates are theirs to the bit. */
static __device__ inline void nn_base__matrix__deltanet_gates_body(uint16_t* beta, uint16_t* gate, const uint16_t* first,
                                                                  const uint16_t* second, const uint16_t* a_log,
                                                                  const uint16_t* dt_bias, uint64_t heads, uint64_t rows,
                                                                  unsigned int* overflowed) {
    const uint64_t n = heads * rows;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < n; i += nn__kernels__zzprivate_stride()) {
        const uint64_t h = i % heads;
        bool hit = false;
        beta[i] = nn__primitives__zzpackage_float_to_half(1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(second[i]))), &hit);
        const float sum = nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(
                              nn__silicon__half_to_float(first[i]) + nn__silicon__half_to_float(dt_bias[h]), &hit));
        const float mag = (sum < 0.0f) ? -sum : sum, top = (sum > 0.0f) ? sum : 0.0f;
        const float sp = nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(
                             top + nn__silicon__logf(1.0f + nn__silicon__expf(-mag)), &hit));
        const float ea = nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(
                             nn__silicon__expf(nn__silicon__half_to_float(a_log[h])), &hit));
        const float prod = nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(sp * ea, &hit));
        gate[i] = nn__primitives__zzpackage_float_to_half(prod * -1.0f, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ THE CONV OVER `rows` POSITIONS IN ORDER: a lane a channel, as the one-position body, walking the positions
 *   itself — its window is its own, so position `t + 1` reads what `t` slid into it and no other lane is
 *   involved. `x` and `o` are `rows` rows of `ch`. */
static __device__ inline void nn_base__deltanet__conv_step_rows_body(uint16_t* out, uint16_t* window, const uint16_t* weight,
                                                                  const uint16_t* values, uint64_t channels, uint64_t rows,
                                                                  unsigned int* overflowed) {
    for (uint64_t c = nn__kernels__zzprivate_first(); c < channels; c += nn__kernels__zzprivate_stride()) {
        const uint16_t* wc = weight + c * NN__DELTANET__CONV_TAPS;
        uint16_t*       sc = window + c * NN__DELTANET__CONV_WINDOW;
        for (uint64_t t = 0ull; t < rows; ++t) {
            const uint16_t xt = values[t * channels + c];
            float acc = 0.0f;                                            /* one chain in the taps' order */
            for (unsigned k = 0u; k < NN__DELTANET__CONV_WINDOW; ++k)
                acc = nn_base__float__multiply_add(nn__silicon__half_to_float(wc[k]), nn__silicon__half_to_float(sc[k]), acc);
            acc = nn_base__float__multiply_add(nn__silicon__half_to_float(wc[NN__DELTANET__CONV_WINDOW]), nn__silicon__half_to_float(xt), acc);
            bool hit = false;
            out[t * channels + c] = nn__primitives__zzpackage_float_to_half(acc / (1.0f + nn__silicon__expf(-acc)), &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
            for (unsigned k = 0u; k + 1u < NN__DELTANET__CONV_WINDOW; ++k) sc[k] = sc[k + 1u];
            sc[NN__DELTANET__CONV_WINDOW - 1u] = xt;
        }
    }
}

/* ⭐⭐ THE DELTANET OVER `rows` POSITIONS IN ONE LAUNCH — ⚖ *"a for the deltanet"*: the recurrence is sequential,
 *   so each head's block walks the positions in order, its state carried from one to the next in place — the
 *   one-position step, `rows` times, with no launch between. Row `t` reads `conved`, `z`, `beta` and `g` at
 *   its own row and writes `out`'s. */
static __device__ inline void nn__deltanet__zzprivate_steps(float* state, const uint16_t* convolved, const uint16_t* z,
                                                            const uint16_t* beta, const uint16_t* g, const uint16_t* weight,
                                                            uint16_t* out, uint64_t key_heads, uint64_t value_heads,
                                                            uint64_t head_dimension, uint64_t rows, unsigned int gate,
                                                            unsigned int* overflowed) {
    const uint64_t d = head_dimension, rep = value_heads / key_heads, ch = (2ull * key_heads + value_heads) * d, vd = value_heads * d;
    bool hit = false;
    for (uint64_t h = nn__silicon__block(); h < value_heads; h += nn__silicon__blocks())
        for (uint64_t t = 0ull; t < rows; ++t) {
            const uint16_t* c = convolved + t * ch;
            nn__deltanet__zzprivate_step_head(state + h * d * d, c + (h / rep) * d, c + key_heads * d + (h / rep) * d,
                                              c + 2ull * key_heads * d + h * d, z + t * vd + h * d,
                                              nn__silicon__half_to_float(beta[t * value_heads + h]),
                                              nn__silicon__half_to_float(g[t * value_heads + h]), weight, out + t * vd + h * d, d,
                                              gate, &hit);
        }
    if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
}
static __device__ inline void nn_base__matrix__delta_update_readout_rmsnorm_gate_silu_body(float* state, const uint16_t* convolved, const uint16_t* z,
                                                             const uint16_t* beta, const uint16_t* gate, const uint16_t* weight,
                                                             uint16_t* out, uint64_t key_heads, uint64_t value_heads,
                                                             uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    nn__deltanet__zzprivate_steps(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, rows, NN__DELTANET__GATE_SILU,
                                  overflowed);
}

/* ⭐ THE SAME OVER `rows` POSITIONS WITH THE OUTPUT GATE NAMED — `gate` silu(z) or σ(z) (`NN__DELTANET__GATE_*`):
 *   Flash-Next's readout is gated by σ(z) where Qwen 3.5's is by silu(z), and the rest of the step is the same. */
static __device__ inline void nn_base__matrix__delta_update_readout_rmsnorm_gate_body(float* state, const uint16_t* convolved, const uint16_t* z,
                                                                  const uint16_t* beta, const uint16_t* g, const uint16_t* weight,
                                                                  uint16_t* out, uint64_t key_heads, uint64_t value_heads,
                                                                  uint64_t head_dimension, uint64_t rows, unsigned int gate,
                                                                  unsigned int* overflowed) {
    nn__deltanet__zzprivate_steps(state, convolved, z, beta, g, weight, out, key_heads, value_heads, head_dimension, rows, gate, overflowed);
}

/* ── THE HADAMARD ROTATION ──────────────────────────────────────────────────────────────────────── */
/* ⭐⭐ nn's ORDER: THE BUTTERFLY (NN-290 2a, ⚖ 2026-12-18 *"go with … 2a"*). A block of `b` (a power of two, at most 512):
 *   the signs applied first (`x_c · s_c`, two halves' product, exact); then log2(b) stages in floats, STRIDE 1 FIRST,
 *   then 2, 4, … b/2, each stage's pair `(x, y)` becoming `(x + y, x − y)` — x the lower element; then the one constant
 *   `1.0f / sqrtf(b)` (both correctly rounded) multiplied once, and the half rounded once. The inverse (`inverse`,
 *   Rᵀ = S ⊙ H·u) takes no signs first and multiplies its output by its sign after, as before.
 * ⭐ WIDE: A LANE PER OUTPUT, AND STILL THE BUTTERFLY'S SUMS. Output `r`'s value is the butterfly's tree over its block's
 *   terms, each presigned by `(−1)^popcount(r & c)` — a negation, exact, so a stage's `x − y` is the same `x + (−y)` —
 *   and summed pairwise in index order, adjacent pairs first (`nn__hadamard__zzpackage_push`): the tree the stages
 *   make, with no barrier between them. `out` overlapping `x` — rotating in place, which the verb allows — runs the
 *   stages themselves on one lane, which reaches `out` first and works there: the same sums.
 * ⭐ THE REFERENCE SHAPE, NOT THE FAST ONE (⚖ 2026-10-26 *"keep nn as is"*): `b` terms an output, a lane an output. Every
 *   family answers this door with the butterfly of its own, its stages through the block's shared memory, checked
 *   against this body by the door bench. */
static __device__ inline void nn_base__vector__hadamard_rotate_body(uint16_t* out, const uint16_t* in,
                                                               const uint16_t* sign, uint64_t length,
                                                               unsigned int* overflowed) {
    const uint64_t whole = length < NN__HADAMARD__WHOLE_BELOW ? 0ull : (length / NN__HADAMARD__WHOLE_BELOW) * NN__HADAMARD__WHOLE_BELOW;
    const uint64_t rest = length - whole;
    if (out < in + length && in < out + length) {
        if (nn__kernels__zzprivate_first() != 0ull) return;
        bool hit = false;
        if (whole == 0ull) nn__hadamard__zzpackage_one_block(out, in, sign, length, &hit);
        for (uint64_t a = 0ull; a < whole; a += NN__HADAMARD__WHOLE_BELOW)
            nn__hadamard__zzpackage_one_block(out + a, in + a, sign, NN__HADAMARD__WHOLE_BELOW, &hit);
        uint64_t a = whole;
        if (whole != 0ull && rest >= 256ull) { nn__hadamard__zzpackage_one_block(out + a, in + a, sign, 256ull, &hit); a += 256ull; }
        if (whole != 0ull && length - a >= 128ull) nn__hadamard__zzpackage_one_block(out + a, in + a, sign, 128ull, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        return;
    }
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        uint64_t a = 0ull, b = length;
        if (i < whole) { a = i - i % NN__HADAMARD__WHOLE_BELOW; b = NN__HADAMARD__WHOLE_BELOW; }
        else if (whole != 0ull) {
            if (rest >= 256ull && i < whole + 256ull) { a = whole; b = 256ull; }
            else { a = whole + (rest >= 256ull ? 256ull : 0ull); b = 128ull; }
        }
        const float sum = nn__hadamard__zzpackage_output(in + a, sign, b, i - a);
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(sum * (1.0f / nn__silicon__sqrtf((float)b)), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}


/* ══ ⭐⭐⭐ THE HELPERS THE LOOPS CALL ═════════════════════════════════════════════════════════════════
 *
 * ⛔⛔ EVERY FUNCTION A BODY ABOVE CALLS LIVES HERE TOO, NOT IN AN `*__impl.cuh` BESIDE THE VERBS. Each
 * is pure compute — `MEASURED`, zero `sys` references among them; `nn__silicon__sqrtf`, which is
 * the seam — so it belongs on the card side of the split. ⛳ NO COUNT HERE: everything below this banner.
 *
 * ⇒ ★★ AND ONLY A BUILD CAN CHECK THAT, NOT A READING. `kernels.cuh` is included into the same
 * translation unit as the verbs, so a call from a loop to a helper two files away resolves exactly as
 * well as a call to one next door: **a split that exists in the FILING and not in the BUILD** is
 * invisible to a normal compile.
 * ⛳ THE INSTRUMENT is compiling the device TU BY ITSELF and reading the LINKER.
 * ⛔⛔ `-fsyntax-only` ON THAT SAME TU CANNOT SEE THIS DEFECT: a declaration is all a syntax pass needs,
 * and it is the cheaper check, so it is the one that gets reached for. ⇒ ★★ **A GREEN FROM A PASS THAT
 * CANNOT SEE THE DEFECT CLASS IS NOT EVIDENCE** — `MEASURED`, the two passes disagreed 0 against 5 on
 * identical input.
 */

/* ⛔ THESE THREE COME FIRST AND THE ORDER IS LOAD-BEARING. Unlike the ones below, none of them is
 * DECLARED in a package header — they are private to TurboQuant, so in this file a definition is the
 * only declaration there is and it has to precede its callers (`zzprivate_weight` calls all three).
 * ⇒ ★ A PRIVATE HELPER'S DECLARATION IS WHEREVER IT IS DEFINED, and a file with no header to lean on
 * orders by dependency or not at all. */

/* ══ GAUSSIAN TABLE — GENERATED, BEGIN ══════════════════════════════════════════════════ */
/* ⛔⛔ GENERATED BY `scripts/nn_gaussian_tables.py` — DO NOT HAND-EDIT.
 * Regenerate with `--emit`; `--check` fails the build if this block and the script
 * disagree. ▶ that script for the construction, and for what it validates.
 * 318 fp16 entries: 2@D1 + 4@D2 + 8@D3 + 16@D4 + 32@D5 + 256@D8.
 * ⛳ THESE ARE THE SPECULAR LLOYD-MAX LEVELS (`lloyd_table`): `2^D` a width, mirrored about
 * zero, none on it. The verbatim bitsandbytes NF4 check is of the NF construction, which proves
 * the machinery and does not ship. */
static __device__ const uint16_t nn__turboquant__zzprivate_gaussian[318] = {
    /* D=1 — 2 levels, -1.0000 … +1.0000 */
    0xBC00, 0x3C00,
    /* D=2 — 4 levels, -1.0000 … +1.0000 */
    0xBC00, 0xB4CC, 0x34CC, 0x3C00,
    /* D=3 — 8 levels, -1.0000 … +1.0000 */
    0xBC00, 0xB8FF, 0xB59F, 0xAF4A, 0x2F4A, 0x359F, 0x38FF, 0x3C00,
    /* D=4 — 16 levels, -1.0000 … +1.0000 */
    0xBC00, 0xBA0F, 0xB8BD, 0xB75B, 0xB585, 0xB3B1, 0xB08B, 0xAA04,
    0x2A04, 0x308B, 0x33B1, 0x3585, 0x375B, 0x38BD, 0x3A0F, 0x3C00,
    /* D=5 — 32 levels, -1.0000 … +1.0000 */
    0xBC00, 0xBA9A, 0xB9B0, 0xB8FA, 0xB863, 0xB7BC, 0xB6CD, 0xB5F2,
    0xB525, 0xB464, 0xB355, 0xB1F0, 0xB094, 0xAE81, 0xABC6, 0xA52C,
    0x252C, 0x2BC6, 0x2E81, 0x3094, 0x31F0, 0x3355, 0x3464, 0x3525,
    0x35F2, 0x36CD, 0x37BC, 0x3863, 0x38FA, 0x39B0, 0x3A9A, 0x3C00,
    /* D=8 — 256 levels, -1.0000 … +1.0000 */
    0xBC00, 0xBB47, 0xBAD2, 0xBA7C, 0xBA37, 0xB9FC, 0xB9C9, 0xB99C,
    0xB974, 0xB94F, 0xB92C, 0xB90D, 0xB8EF, 0xB8D3, 0xB8B9, 0xB89F,
    0xB888, 0xB871, 0xB85B, 0xB846, 0xB832, 0xB81E, 0xB80B, 0xB7F2,
    0xB7CF, 0xB7AD, 0xB78B, 0xB76B, 0xB74B, 0xB72C, 0xB70E, 0xB6F0,
    0xB6D3, 0xB6B7, 0xB69B, 0xB680, 0xB666, 0xB64B, 0xB632, 0xB618,
    0xB5FF, 0xB5E7, 0xB5CF, 0xB5B7, 0xB5A0, 0xB589, 0xB572, 0xB55B,
    0xB545, 0xB52F, 0xB51A, 0xB504, 0xB4EF, 0xB4DA, 0xB4C5, 0xB4B1,
    0xB49D, 0xB489, 0xB475, 0xB461, 0xB44E, 0xB43A, 0xB427, 0xB414,
    0xB401, 0xB3DD, 0xB3B8, 0xB394, 0xB36F, 0xB34B, 0xB327, 0xB303,
    0xB2E0, 0xB2BC, 0xB299, 0xB276, 0xB254, 0xB231, 0xB20F, 0xB1ED,
    0xB1CB, 0xB1AA, 0xB188, 0xB167, 0xB146, 0xB125, 0xB104, 0xB0E3,
    0xB0C3, 0xB0A2, 0xB082, 0xB062, 0xB042, 0xB022, 0xB002, 0xAFC4,
    0xAF85, 0xAF46, 0xAF07, 0xAEC8, 0xAE8A, 0xAE4C, 0xAE0D, 0xADCF,
    0xAD92, 0xAD54, 0xAD16, 0xACD9, 0xAC9C, 0xAC5F, 0xAC21, 0xABC9,
    0xAB4F, 0xAAD6, 0xAA5C, 0xA9E3, 0xA96A, 0xA8F1, 0xA878, 0xA7FF,
    0xA70E, 0xA61C, 0xA52B, 0xA43B, 0xA294, 0xA0B3, 0x9DA3, 0x9784,
    0x1784, 0x1DA3, 0x20B3, 0x2294, 0x243B, 0x252B, 0x261C, 0x270E,
    0x27FF, 0x2878, 0x28F1, 0x296A, 0x29E3, 0x2A5C, 0x2AD6, 0x2B4F,
    0x2BC9, 0x2C21, 0x2C5F, 0x2C9C, 0x2CD9, 0x2D16, 0x2D54, 0x2D92,
    0x2DCF, 0x2E0D, 0x2E4C, 0x2E8A, 0x2EC8, 0x2F07, 0x2F46, 0x2F85,
    0x2FC4, 0x3002, 0x3022, 0x3042, 0x3062, 0x3082, 0x30A2, 0x30C3,
    0x30E3, 0x3104, 0x3125, 0x3146, 0x3167, 0x3188, 0x31AA, 0x31CB,
    0x31ED, 0x320F, 0x3231, 0x3254, 0x3276, 0x3299, 0x32BC, 0x32E0,
    0x3303, 0x3327, 0x334B, 0x336F, 0x3394, 0x33B8, 0x33DD, 0x3401,
    0x3414, 0x3427, 0x343A, 0x344E, 0x3461, 0x3475, 0x3489, 0x349D,
    0x34B1, 0x34C5, 0x34DA, 0x34EF, 0x3504, 0x351A, 0x352F, 0x3545,
    0x355B, 0x3572, 0x3589, 0x35A0, 0x35B7, 0x35CF, 0x35E7, 0x35FF,
    0x3618, 0x3632, 0x364B, 0x3666, 0x3680, 0x369B, 0x36B7, 0x36D3,
    0x36F0, 0x370E, 0x372C, 0x374B, 0x376B, 0x378B, 0x37AD, 0x37CF,
    0x37F2, 0x380B, 0x381E, 0x3832, 0x3846, 0x385B, 0x3871, 0x3888,
    0x389F, 0x38B9, 0x38D3, 0x38EF, 0x390D, 0x392C, 0x394F, 0x3974,
    0x399C, 0x39C9, 0x39FC, 0x3A37, 0x3A7C, 0x3AD2, 0x3B47, 0x3C00,
};

/* ⭐ THE SAME LEVELS AS int8 — round(127 x level), half away from zero — for the int8 gemv, which
 * multiplies them against x quantised to int8. One table, generated here, so every family's int8
 * body reads the same numbers. */
static __device__ const int8_t nn__turboquant__zzprivate_gaussian_i8[318] = {
    -127, 127,
    -127, -38, 38, 127,
    -127, -79, -45, -14, 14, 45, 79, 127,
    -127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127,
    -127, -105, -90, -79, -70, -61, -54, -47, -41, -35, -29, -24, -18, -13, -8, -3,
    3, 8, 13, 18, 24, 29, 35, 41, 47, 54, 61, 70, 79, 90, 105, 127,
    -127, -116, -108, -103, -99, -95, -92, -89, -87, -84, -82, -80, -78, -77, -75, -73,
    -72, -71, -69, -68, -67, -65, -64, -63, -62, -61, -60, -59, -58, -57, -56, -55,
    -54, -53, -52, -52, -51, -50, -49, -48, -48, -47, -46, -45, -45, -44, -43, -43,
    -42, -41, -40, -40, -39, -39, -38, -37, -37, -36, -35, -35, -34, -34, -33, -32,
    -32, -31, -31, -30, -30, -29, -28, -28, -27, -27, -26, -26, -25, -25, -24, -24,
    -23, -22, -22, -21, -21, -20, -20, -19, -19, -18, -18, -17, -17, -16, -16, -15,
    -15, -14, -14, -13, -13, -12, -12, -12, -11, -11, -10, -10, -9, -9, -8, -8,
    -7, -7, -6, -6, -5, -5, -4, -4, -3, -3, -3, -2, -2, -1, -1, 0,
    0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
    8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12, 13, 13, 14, 14, 15,
    15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23,
    24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 30, 30, 31, 31, 32,
    32, 33, 34, 34, 35, 35, 36, 37, 37, 38, 39, 39, 40, 40, 41, 42,
    43, 43, 44, 45, 45, 46, 47, 48, 48, 49, 50, 51, 52, 52, 53, 54,
    55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 68, 69, 71, 72,
    73, 75, 77, 78, 80, 82, 84, 87, 89, 92, 95, 99, 103, 108, 116, 127,
};

/* Where width `d`'s block starts. ⛔ A width with no table is a REFUSAL, not a zero:
 * every caller checks `nn__turboquant__rate_is_known` first, and this answers the widths that
 * check admits and nothing else. */
static __device__ inline uint64_t nn__turboquant__zzprivate_gaussian_at(uint64_t bits) {
    if (bits == 1ull) return 0ull;
    if (bits == 2ull) return 2ull;
    if (bits == 3ull) return 6ull;
    if (bits == 4ull) return 14ull;
    if (bits == 5ull) return 30ull;
    if (bits == 8ull) return 62ull;
    return 318ull;                                   /* unreachable past `rate_is_known` */
}
/* ══ GAUSSIAN TABLE — GENERATED, END ════════════════════════════════════════════════════ */

/* ⭐⭐ THE int8 GEMV — THE SAME MATRIX, MULTIPLIED IN INTEGERS. ⚖ *"it should be two different instructions
 *   so at boot time the lisp can decide how to write its defun"*: this is the second one, faster where
 *   integer dot products are cheap and ~1% of the rows' rms away from the exact gemv (`MEASURED` on the CPU,
 *   `measurements/2026-09-27_avx2_expert_gemv.md`). What every family's body must agree on:
 *     x         quantised in blocks of 32 columns from column 0: scale = max|x| / 127 over the block, each
 *               value rounded to the nearest int8, half away from zero
 *     levels    `nn__turboquant__zzprivate_gaussian_i8`, the generated table: round(127 x level)
 *     products  int8 x int8 summed in int32 over a block — exact; then the block's float scale, and the
 *               row's scale / 127 once the lanes are summed
 * ⛳ A LANE OWNS BLOCKS OF 32 COLUMNS — `lane`, `lane + lanes`, … — and quantises its own blocks of `x` once a
 *   kernel, holding the first two in registers (64 int8, 16 words) with their scales; the rest are
 *   quantised as they are met. Nothing crosses between lanes but the row's sum, so there is no scratch
 *   buffer and no second launch. */
#define NN__TURBOQUANT__INT8_BLOCK 32u
static __device__ inline float nn__turboquant__zzprivate_quantise(const uint16_t* values, uint64_t c0, uint32_t* query) {
    float mx = 0.0f;
    for (uint32_t i = 0u; i < NN__TURBOQUANT__INT8_BLOCK; ++i) {
        const float v = nn__silicon__half_to_float(values[c0 + i]);
        const float a = v < 0.0f ? -v : v;
        if (a > mx) mx = a;
    }
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    for (uint32_t w = 0u; w < NN__TURBOQUANT__INT8_BLOCK / 4u; ++w) {
        uint32_t packed = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            const float t = nn__silicon__half_to_float(values[c0 + 4u * w + b]) * inv;
            const int32_t v = t >= 0.0f ? (int32_t)(t + 0.5f) : -(int32_t)(-t + 0.5f);
            packed |= ((uint32_t)(uint8_t)(int8_t)v) << (8u * b);
        }
        query[w] = packed;
    }
    return mx / 127.0f;
}
static __device__ inline int32_t nn__turboquant__zzprivate_block_i8(const uint32_t D, const uint8_t* row, uint64_t c0,
                                                                    const uint32_t* query) {
    const uint32_t per = 16u / D;
    const uint64_t table = nn__turboquant__zzprivate_gaussian_at(D);
    int32_t acc = 0;
    for (uint32_t i = 0u; i < NN__TURBOQUANT__INT8_BLOCK; ++i) {
        const uint64_t c = c0 + i, u = nn__turboquant__zzpackage_unit_of(c, per);
        const uint32_t unit = (uint32_t)row[2ull * u] | ((uint32_t)row[2ull * u + 1ull] << 8);
        const uint32_t code = (unit >> (D * ((uint32_t)c % (uint32_t)per))) & ((1u << D) - 1u);
        const int32_t xv = (int32_t)(int8_t)(uint8_t)(query[i / 4u] >> (8u * (i % 4u)));
        acc += xv * (int32_t)nn__turboquant__zzprivate_gaussian_i8[table + code];
    }
    return acc;
}
static __device__ inline void nn__turboquant__zzprivate_rows_i8(const uint32_t D, uint16_t* out, const uint8_t* weights,
                                                                 const uint8_t* scales, const uint16_t* values, uint64_t rows,
                                                                 uint64_t columns, uint64_t rows_held, uint64_t scales_held,
                                                                 unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint64_t row_bytes = nn__turboquant__row_bytes(D, columns), blocks = columns / NN__TURBOQUANT__INT8_BLOCK;
    uint32_t q0[NN__TURBOQUANT__INT8_BLOCK / 4u], q1[NN__TURBOQUANT__INT8_BLOCK / 4u];
    const float s0 = lane < blocks ? nn__turboquant__zzprivate_quantise(values, lane * NN__TURBOQUANT__INT8_BLOCK, q0) : 0.0f;
    const float s1 = lane + lanes < blocks
                   ? nn__turboquant__zzprivate_quantise(values, (lane + lanes) * NN__TURBOQUANT__INT8_BLOCK, q1) : 0.0f;
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        if (r >= rows_held || r >= scales_held) continue;
        const uint8_t* row = weights + r * row_bytes;
        float part = 0.0f;
        if (lane < blocks)
            part += (float)nn__turboquant__zzprivate_block_i8(D, row, lane * NN__TURBOQUANT__INT8_BLOCK, q0) * s0;
        if (lane + lanes < blocks)
            part += (float)nn__turboquant__zzprivate_block_i8(D, row, (lane + lanes) * NN__TURBOQUANT__INT8_BLOCK, q1) * s1;
        for (uint64_t b = lane + 2ull * lanes; b < blocks; b += lanes) {
            uint32_t q[NN__TURBOQUANT__INT8_BLOCK / 4u];
            const float s = nn__turboquant__zzprivate_quantise(values, b * NN__TURBOQUANT__INT8_BLOCK, q);
            part += (float)nn__turboquant__zzprivate_block_i8(D, row, b * NN__TURBOQUANT__INT8_BLOCK, q) * s;
        }
        const float scale = nn__silicon__half_to_float(
                                (uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
        const float sum = nn__silicon__lanes_sum(part) * scale / 127.0f;
        if (lane == 0ull) {
            bool hit = false;
            out[r] = nn__primitives__zzpackage_float_to_half(sum, &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
}
/* ── ⭐ WHAT A FAMILY'S OVERRIDE OF A TURBOQUANT DOOR MAY USE ─────────────────────────────────────────
 * ⚖ *"a for the family bodies"*: a family may run its own body for a door (`silicon_families/<family>/
 * overrides/`), and it must compute what nn's does. These are nn's definitions, published for exactly that:
 * a width's levels, as fp16 and as int8, `x` quantised the way the int8 gemv says, and a result written the
 * way every body writes one — so an override reuses the definition rather than restating it. */
static __device__ inline const uint16_t* nn_base__turboquant__levels(uint64_t d) {
    return nn__turboquant__zzprivate_gaussian + nn__turboquant__zzprivate_gaussian_at(d);
}
static __device__ inline const int8_t* nn_base__turboquant__levels_int8(uint64_t d) {
    return nn__turboquant__zzprivate_gaussian_i8 + nn__turboquant__zzprivate_gaussian_at(d);
}
static __device__ inline float nn_base__turboquant__quantise(const uint16_t* x, uint64_t c0, uint32_t* q) {
    return nn__turboquant__zzprivate_quantise(x, c0, q);
}
/* A float as the half an output holds, the door's fault word raised if it overflowed. */
static __device__ inline uint16_t nn_base__half__from_float(float f, unsigned int* over) {
    bool hit = false;
    const uint16_t h = nn__primitives__zzpackage_float_to_half(f, &hit);
    if (hit) *over = NN__KERNELS__OVERFLOWED;
    return h;
}

/* ⛳ EACH CALL NAMES ITS WIDTH AS A LITERAL, as the exact gemv's does. The verb has refused a width with no
 *   table and columns not a multiple of 32, so every width reaching here has a block of the int8 table. */
static __device__ inline bool nn_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16_body(uint16_t* out, const uint8_t* weights,
                                                                    uint64_t weights_room, const uint8_t* scales,
                                                                    uint64_t scales_room, const uint16_t* values,
                                                                    uint64_t bits, uint64_t rows,
                                                                    uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(bits, columns);
    const uint64_t rows_held = row_bytes == 0ull ? 0ull : weights_room / row_bytes, scales_held = scales_room / 2ull;
    if (bits == 1ull)      nn__turboquant__zzprivate_rows_i8(1u, out, weights, scales, values, rows, columns, rows_held, scales_held, overflowed);
    else if (bits == 2ull) nn__turboquant__zzprivate_rows_i8(2u, out, weights, scales, values, rows, columns, rows_held, scales_held, overflowed);
    else if (bits == 3ull) nn__turboquant__zzprivate_rows_i8(3u, out, weights, scales, values, rows, columns, rows_held, scales_held, overflowed);
    else if (bits == 4ull) nn__turboquant__zzprivate_rows_i8(4u, out, weights, scales, values, rows, columns, rows_held, scales_held, overflowed);
    else if (bits == 5ull) nn__turboquant__zzprivate_rows_i8(5u, out, weights, scales, values, rows, columns, rows_held, scales_held, overflowed);
    else if (bits == 8ull) nn__turboquant__zzprivate_rows_i8(8u, out, weights, scales, values, rows, columns, rows_held, scales_held, overflowed);
    return true;
}

/* ══ ⭐⭐ THE EXPERTS' PRODUCTS IN INTEGERS WHOLE, IN int8 — A's doors (`…_int8_tq4_…`) (NN-272's variant A, a prototype) ═════════
 * Every row one integer from ONE scale a vector, in int8 — a row's answer the same bits whichever door, family or order
 *   computes it: the int8 gemv's arithmetic with its block the whole vector.
 *   x        one scale a vector: its largest magnitude `m`, each value `x · (127 / m)` rounded half away from zero — the
 *            int8 gemv's expression over the whole vector (`MEASURED` that expression's integers the same on the card and
 *            the CPU: the int8 doors' bench). A vector of zeros: every `q` 0.
 *   levels   the width's int8 levels, `nn__turboquant__zzprivate_gaussian_i8`, as the int8 gemv's.
 *   a row    `Σ q · level` over every column, one int32: |q · level| ≤ 127 · 127 = 16,129, so 133,143 columns stay under
 *            2^31 — every row a model here has. Then `nn_base__expert__int8_vector_value`'s float steps: the combined
 *            scale first, `c = m / 127`, `k = (c · the row's scale) · (1/127)`, then `(float)sum · k`
 *            (src/docs/design/pending/integer_experts.md §1).
 *   the downs' weighted sum   a position's: each pick's value `v` onto a sum from +0, one fused multiply-add with its
 *            weight, `fma(v, w, sum)`, in the groups' order, then the residual — the exact down's steps (NN-290, ▶
 *            `nn__matrix__zzprivate_grouped_sum_row`). The same steps whether one worker sums a position's picks or each
 *            worker keeps its picks' values apart, a slot a pick with its weight beside, and one sum takes them all after
 *            (the products door and `nn__expert__products_sum` below): the routed path hands the picks in ascending
 *            expert index, so a position's sum is one order on every side (src/docs/design/pending/integer_experts.md
 *            §2). A chunk's rows (the GEMM form, an operation of its own) add each pick's product `v · w`, rounded, into
 *            its own slot, and the slots in order after (`nn__expert__rows_reduce`).
 * `REASONED` the error: after the rotation a vector's largest is about four times its typical value, so its quantising
 * noise is ~41 dB under it, where the 4-bit weights' is ~20 dB — the claim the prototype tests against HF. */
/* The largest magnitude of `n` halves from `at`, a lane's share then the lanes' — as a half's bits less its sign. */
static __device__ inline uint32_t nn__expert__zzprivate_largest(const uint16_t* at, uint64_t n) {
    uint32_t mx = 0u;
    for (uint64_t c = nn__silicon__lane(); c < n; c += nn__silicon__lanes()) {
        const uint32_t m = (uint32_t)at[c] & 0x7FFFu;
        if (m > mx && m < 0x7C00u) mx = m;                               /* infinities and NaNs are not a scale */
    }
    return (uint32_t)nn__silicon__lanes_max((float)mx);              /* the bits as a float: exact under 2^24 */
}
/* The lanes' integers summed exactly: each lane's split at 2^15 into two floats whose sums over the lanes stay exact
 *   integers under 2^24 (a lane's low part under 2^15, 256 lanes at the most; the high parts' sum under 2^24 for rows of up
 *   to 16,384 columns), then joined. */
static __device__ inline int64_t nn__expert__zzprivate_lanes_sum_int(int64_t part) {
    const int64_t high = part >> 15, low = part - high * 32768;
    const float h = nn__silicon__lanes_sum((float)high), l = nn__silicon__lanes_sum((float)low);
    return (int64_t)h * 32768 + (int64_t)l;
}
static __device__ inline uint16_t nn__expert__zzprivate_row_scale(const uint8_t* lut, uint64_t r) {
    return (uint16_t)((uint32_t)lut[r * 2ull] | ((uint32_t)lut[r * 2ull + 1ull] << 8));
}
static __device__ inline float nn_base__expert__int8_vector_largest(uint32_t largest) {
    return nn__silicon__half_to_float((uint16_t)largest);
}
/* `127 / m`, once a vector: every value's integer is its half times it, rounded half away from zero. */
static __device__ inline float nn_base__expert__int8_vector_inverse(float largest) {
    return largest > 0.0f ? nn_base__float__divide(127.0f, largest) : 0.0f;
}
/* A value's integer: its half times `127 / m`, rounded half away from zero — the product and the half's sum each rounded by
 * itself (▶ `float.cuh`): fused into one rounding, a product just under a half's boundary would round the other way on a
 * card that fuses and not on a CPU that cannot. */
static __device__ inline int32_t nn_base__expert__int8_vector_quantise(uint16_t value, float inverse) {
    const float t = nn_base__float__multiply(nn__silicon__half_to_float(value), inverse);
    return t >= 0.0f ? (int32_t)nn_base__float__add(t, 0.5f) : -(int32_t)nn_base__float__add(-t, 0.5f);
}
/* The combined scale first, then one float times the integer — every family's answer calls this, so one order. */
static __device__ inline float nn_base__expert__int8_vector_value(int32_t sum, float largest, uint16_t row_scale) {
    const float c = nn_base__float__divide(largest, 127.0f);
    const float k = (c * nn__silicon__half_to_float(row_scale)) * (1.0f / 127.0f);
    return (float)sum * k;
}
static __device__ inline int32_t nn__expert__zzprivate_row_int8_vector(const uint32_t D, const uint8_t* row, const uint16_t* x, float largest,
                                                                       uint64_t columns) {
    const float inverse = nn_base__expert__int8_vector_inverse(largest);
    const uint32_t per = 16u / D, mask = (1u << D) - 1u;
    const uint64_t table = nn__turboquant__zzprivate_gaussian_at(D);
    int64_t sum = 0;
    for (uint64_t c = nn__silicon__lane(); c < columns; c += nn__silicon__lanes()) {
        const uint64_t u = nn__turboquant__zzpackage_unit_of(c, per);
        const uint32_t unit = (uint32_t)row[2ull * u] | ((uint32_t)row[2ull * u + 1ull] << 8);
        const int32_t level = (int32_t)nn__turboquant__zzprivate_gaussian_i8[table + ((unit >> (D * ((uint32_t)c % per))) & mask)];
        sum += (int64_t)(nn_base__expert__int8_vector_quantise(x[c], inverse) * level);
    }
    return (int32_t)nn__expert__zzprivate_lanes_sum_int(sum);
}
static __device__ inline void nn__expert__zzprivate_groups_int8(const uint32_t D, uint16_t* out, nn__matrix_groups gate,
                                                                                 const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    const float m = nn_base__expert__int8_vector_largest(nn__expert__zzprivate_largest(values, columns));
    for (uint64_t i = 0ull; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
        const uint64_t row_bytes = nn__turboquant__row_bytes(D, columns);
        for (uint64_t r = nn__silicon__block(); r < gate.rows[i]; r += nn__silicon__blocks()) {
            const int32_t sum = nn__expert__zzprivate_row_int8_vector(D, (const uint8_t*)(uintptr_t)gate.codes[i] + r * row_bytes, values, m, columns);
            if (nn__silicon__lane() != 0ull) continue;
            bool hit = false;
            out[gate.out_at[i] + r] = nn__primitives__zzpackage_float_to_half(
                nn_base__expert__int8_vector_value(sum, m, nn__expert__zzprivate_row_scale((const uint8_t*)(uintptr_t)gate.luts[i], r)), &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
}
static __device__ inline void nn__expert__zzprivate_groups_sum_int8(const uint32_t D, uint16_t* out, nn__matrix_groups gate,
                                                                                     const uint16_t* values, const uint16_t* weight,
                                                                                     const uint16_t* residual, uint64_t rows,
                                                                                     uint64_t columns, unsigned int* overflowed) {
    float m[NN__MATRIX_GROUPS__MAX];
    for (uint64_t i = 0ull; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i)
        m[i] = nn_base__expert__int8_vector_largest(nn__expert__zzprivate_largest(values + i * columns, columns));
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        float acc = 0.0f;
        for (uint64_t i = 0ull; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
            const uint8_t* row = (const uint8_t*)(uintptr_t)gate.codes[i] + r * nn__turboquant__row_bytes(D, columns);
            const int32_t sum = nn__expert__zzprivate_row_int8_vector(D, row, values + i * columns, m[i], columns);
            const float v = nn_base__expert__int8_vector_value(sum, m[i], nn__expert__zzprivate_row_scale((const uint8_t*)(uintptr_t)gate.luts[i], r));
            acc = nn_base__float__multiply_add(v, nn__silicon__half_to_float(weight[gate.out_at[i]]), acc);
        }
        if (nn__silicon__lane() != 0ull) continue;
        bool hit = false;
        out[r] = nn__primitives__zzpackage_float_to_half(nn_base__float__add(nn__silicon__half_to_float(residual[r]), acc), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}
static __device__ inline void nn__expert__zzprivate_rows_int8_vector(uint16_t* out, float* acc, const uint8_t* weights,
                                                                     uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                                     const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                                     uint64_t count, uint64_t d, uint64_t out_rows,
                                                                     uint64_t columns, unsigned int* overflowed) {
    const uint32_t D = (uint32_t)d;
    const uint64_t row_bytes = nn__turboquant__row_bytes(d, columns);
    const uint64_t rows_held = row_bytes == 0ull ? 0ull : weights_room / row_bytes, held = rows_held < scales_room / 2ull ? rows_held : scales_room / 2ull;
    for (uint64_t r = nn__silicon__block(); r < out_rows; r += nn__silicon__blocks()) {
        if (r >= held) continue;
        const uint8_t* row = weights + r * row_bytes;
        for (uint64_t j = 0ull; j < count; ++j) {
            const uint16_t* xr = values + (uint64_t)rows[2ull * j] * columns;
            const float m = nn_base__expert__int8_vector_largest(nn__expert__zzprivate_largest(xr, columns));
            const int32_t sum = nn__expert__zzprivate_row_int8_vector(D, row, xr, m, columns);
            if (nn__silicon__lane() != 0ull) continue;
            const float v = nn_base__expert__int8_vector_value(sum, m, nn__expert__zzprivate_row_scale(scales, r));
            const uint64_t at = (uint64_t)rows[2ull * j + 1ull] * out_rows + r;
            if (out) {
                bool hit = false;
                out[at] = nn__primitives__zzpackage_float_to_half(v, &hit);
                if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
            } else {
                acc[at] = nn_base__float__add(acc[at], nn_base__float__multiply(v, nn__silicon__half_to_float(weight[rows[2ull * j]])));
            }
        }
    }
}
/* ⭐ EACH PICK'S VALUE APART — `out[out_at[i]·stride + first + r] = W_i[r] · x_i` for the `rows` rows of the pick's
 *   down from `first` (the integer dot times its scales, rounded, before its weight), a slot of `stride` floats a pick,
 *   and the pick's weight beside the slots, `out[slots·stride + out_at[i]] = w[out_at[i]]` (NN-290, ⚖ 2026-12-18): what
 *   `nn__expert__products_sum` takes once every worker's slots are in, so the weighted sum is one fused multiply-add a pick
 *   wherever the pick was computed. A worker computing every row passes `stride` = `rows` and `first` 0; one of several
 *   holding a part of every expert's rows passes its own, and zeros for `w` unless it holds the first row, so the parts'
 *   slots added give each weight once. */
static __device__ inline void nn__expert__zzprivate_groups_products_int8(const uint32_t D, float* out, nn__matrix_groups gate,
                                                                          const uint16_t* values, const uint16_t* weight,
                                                                          uint64_t slots, uint64_t stride, uint64_t first,
                                                                          uint64_t rows, uint64_t columns) {
    float m[NN__MATRIX_GROUPS__MAX];
    for (uint64_t i = 0ull; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i)
        m[i] = nn_base__expert__int8_vector_largest(nn__expert__zzprivate_largest(values + i * columns, columns));
    if (nn__silicon__block() == 0ull && nn__silicon__lane() == 0ull)
        for (uint64_t i = 0ull; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i)
            out[slots * stride + gate.out_at[i]] = nn__silicon__half_to_float(weight[gate.out_at[i]]);
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        for (uint64_t i = 0ull; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
            const uint8_t* row = (const uint8_t*)(uintptr_t)gate.codes[i] + r * nn__turboquant__row_bytes(D, columns);
            const int32_t sum = nn__expert__zzprivate_row_int8_vector(D, row, values + i * columns, m[i], columns);
            if (nn__silicon__lane() != 0ull) continue;
            out[gate.out_at[i] * stride + first + r] = nn_base__expert__int8_vector_value(sum, m[i], nn__expert__zzprivate_row_scale((const uint8_t*)(uintptr_t)gate.luts[i], r));
        }
    }
}
/* ⭐ THE PICKS' VALUES, SUMMED — `out[r] = residual[r] + Σ_k w_k · v_k[r]`, `v_k` the value in the slot the `k`th of
 *   `count` four-bit fields of `order` names (the first in the lowest) and `w_k` that slot's weight, `count·rows` floats
 *   on: onto a sum from +0, one fused multiply-add a slot in that order, then the residual, rounded to a half once — the
 *   grouped sum's steps over the same values, so a position summed in one place and one whose picks two workers made are
 *   the same bits. A slot's value and weight are `products`' plus `others`' where another worker filled its own slots
 *   apart: one of the two is 0 — each pick a worker's, every slot zeroed first — so their sum is the value exactly. */
static __device__ inline void nn_base__expert__products_sum_body(uint16_t* out, const float* products, const float* others, uint64_t order,
                                                                  uint64_t count, const uint16_t* residual, uint64_t rows,
                                                                  unsigned int* overflowed) {
    for (uint64_t r = nn__kernels__zzprivate_first(); r < rows; r += nn__kernels__zzprivate_stride()) {
        float acc = 0.0f;
        for (uint64_t k = 0ull; k < count && k < 16ull; ++k) {
            const uint64_t slot = (order >> (4ull * k)) & 15ull, at = slot * rows + r, w_at = count * rows + slot;
            const float v = others != 0 ? nn_base__float__add(products[at], others[at]) : products[at];
            const float w = others != 0 ? nn_base__float__add(products[w_at], others[w_at]) : products[w_at];
            acc = nn_base__float__multiply_add(v, w, acc);
        }
        bool hit = false;
        out[r] = nn__primitives__zzpackage_float_to_half(nn_base__float__add(nn__silicon__half_to_float(residual[r]), acc), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}
/* ⭐ A's DOORS, ONE A WIDTH (src/docs/design/pending/integer_experts.md §4): each door's body is its width's, made from the
 *   one body above that takes the width — the entry (the routed path) has checked every expert at that width. */
static __device__ inline void nn_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16_body(uint16_t* out, nn__matrix_groups gate,
                                                                                 const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    nn__expert__zzprivate_groups_int8(4u, out, gate, values, columns, overflowed);
}
static __device__ inline void nn_base__vector__matrix_multiply_vector_grouped_int8_tq8_tqfp16_fp16_body(uint16_t* out, nn__matrix_groups gate,
                                                                                 const uint16_t* values, uint64_t columns, unsigned int* overflowed) {
    nn__expert__zzprivate_groups_int8(8u, out, gate, values, columns, overflowed);
}
static __device__ inline void nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16_body(uint16_t* out, nn__matrix_groups gate,
                                                                                     const uint16_t* values, const uint16_t* weight,
                                                                                     const uint16_t* residual, uint64_t rows,
                                                                                     uint64_t columns, unsigned int* overflowed) {
    nn__expert__zzprivate_groups_sum_int8(4u, out, gate, values, weight, residual, rows, columns, overflowed);
}
static __device__ inline void nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq8_tqfp16_fp16_body(uint16_t* out, nn__matrix_groups gate,
                                                                                     const uint16_t* values, const uint16_t* weight,
                                                                                     const uint16_t* residual, uint64_t rows,
                                                                                     uint64_t columns, unsigned int* overflowed) {
    nn__expert__zzprivate_groups_sum_int8(8u, out, gate, values, weight, residual, rows, columns, overflowed);
}
static __device__ inline void nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16_body(float* out, nn__matrix_groups gate,
                                                                                          const uint16_t* values, const uint16_t* weight,
                                                                                          uint64_t slots, uint64_t stride, uint64_t first,
                                                                                          uint64_t rows, uint64_t columns) {
    nn__expert__zzprivate_groups_products_int8(4u, out, gate, values, weight, slots, stride, first, rows, columns);
}
static __device__ inline void nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq8_tqfp16_fp16_body(float* out, nn__matrix_groups gate,
                                                                                          const uint16_t* values, const uint16_t* weight,
                                                                                          uint64_t slots, uint64_t stride, uint64_t first,
                                                                                          uint64_t rows, uint64_t columns) {
    nn__expert__zzprivate_groups_products_int8(8u, out, gate, values, weight, slots, stride, first, rows, columns);
}
static __device__ inline void nn__expert__zzprivate_pairs_int8(const uint32_t D, uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(D, columns);
    for (uint64_t i = 0ull; i < gate.count && i < NN__EXPERT_GROUPS__MAX; ++i)
        nn__expert__zzprivate_rows_int8_vector(out + gate.out_at[i], 0, (const uint8_t*)(uintptr_t)gate.codes[i], gate.out_rows[i] * row_bytes,
                                               (const uint8_t*)(uintptr_t)gate.luts[i], gate.out_rows[i] * 2ull, values, rows + 2ull * gate.pairs_at[i],
                                               0, gate.pairs[i], D, gate.out_rows[i], columns, overflowed);
}
static __device__ inline void nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16_body(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                        const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    nn__expert__zzprivate_pairs_int8(4u, out, gate, values, rows, columns, overflowed);
}
static __device__ inline void nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq8_tqfp16_fp16_body(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                        const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    nn__expert__zzprivate_pairs_int8(8u, out, gate, values, rows, columns, overflowed);
}
static __device__ inline void nn_base__expert__rows_sum_int8_tq4_body(float* acc, const uint8_t* weights, uint64_t weights_room,
                                                                       const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                       const uint32_t* rows, const uint16_t* weight, uint64_t count,
                                                                       uint64_t d, uint64_t out_rows, uint64_t columns) {
    (void)d;      /* the door's signature's; the body takes its width's */
    nn__expert__zzprivate_rows_int8_vector(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 4u, out_rows, columns, 0);
}
static __device__ inline void nn_base__expert__rows_sum_int8_tq8_body(float* acc, const uint8_t* weights, uint64_t weights_room,
                                                                       const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                       const uint32_t* rows, const uint16_t* weight, uint64_t count,
                                                                       uint64_t d, uint64_t out_rows, uint64_t columns) {
    (void)d;      /* the door's signature's; the body takes its width's */
    nn__expert__zzprivate_rows_int8_vector(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 8u, out_rows, columns, 0);
}


/* Little-endian, a byte at a time. ⛳ NOT A `uint16_t` LOAD THROUGH A CAST: a row begins at a stride
 * the producer aligns to two, but this verb is not the one that gets to assume it — an unaligned load
 * is undefined where this is merely slower, and the decode is not the hot path.
 * ⛳ IT WAS A 32-BIT WORD. ▶ `row_bytes` for why the container narrowed, and for the
 * measurement that says a denser packing would be faster on paper and slower on the card. */
static __device__ inline uint32_t nn__turboquant__zzprivate_unit(const uint8_t* scores) {
    return (uint32_t)scores[0] | ((uint32_t)scores[1] << 8);
}


/* ⭐ ONE BLOCK: the sign flip, the butterfly, the normalisation — over `out[0 .. b)` reading `sign[0 .. b)`.
 *
 * ⛔⛔ THE SIGN VECTOR IS READ FROM ITS **PREFIX** FOR EVERY BLOCK, NOT FROM AN OFFSET INTO IT. ⚖ The
 * ruled plane is 4096 signs for the WHOLE MODEL, so a vector of 18,944 has nowhere further along to read
 * — and nothing needs the patterns to differ between blocks, because the flip's job is to break alignment
 * with the Hadamard basis WITHIN one. ⇒ ★ SO THE SIGN BUFFER ONLY EVER NEEDS TO BE ONE BLOCK WIDE, which
 * is what makes a 512-byte plane enough for any width. The caller's bound is checked against the widest
 * BLOCK and not against `n`. */
static __device__ inline void nn__hadamard__zzpackage_one_block(uint16_t* out, const uint16_t* in,
                                                                const uint16_t* sign, uint64_t b,
                                                                bool* overflowed) {
    float v[NN__HADAMARD__WHOLE_BELOW];                               /* the stages in floats (b ≤ 512) */
    for (uint64_t i = 0ull; i < b; ++i) v[i] = nn__silicon__half_to_float(in[i]) * nn__silicon__half_to_float(sign[i]);
    for (uint64_t h = 1ull; h < b; h <<= 1) {
        for (uint64_t i = 0ull; i < b; i += (h << 1)) {
            for (uint64_t j = i; j < i + h; ++j) {
                const float a = v[j], c = v[j + h];
                v[j]     = nn_base__float__add(a, c);
                v[j + h] = nn_base__float__add(a, -c);
            }
        }
    }
    const float inv = 1.0f / nn__silicon__sqrtf((float)b);
    for (uint64_t i = 0ull; i < b; ++i) out[i] = nn__primitives__zzpackage_float_to_half(v[i] * inv, overflowed);
}

/* What a code means before the row's scale: an entry of width `d`'s block of the Gaussian table, the code
 * indexing the signed table whole (no sign bit), or at `d == 16` the half the code is. ⛳ The branch is on a
 * value constant for the whole row, so it hoists out of the loop the way every other per-row decision in
 * this file does. */
static __device__ inline float nn__turboquant__zzpackage_level(uint64_t bits, uint32_t code) {
    if (bits == 16ull) return nn__silicon__half_to_float((uint16_t)code);
    return nn__silicon__half_to_float(nn__turboquant__zzprivate_gaussian[nn__turboquant__zzprivate_gaussian_at(bits) + code]);
}

static __device__ inline float nn__turboquant__zzpackage_weight(const uint8_t* row_base, uint64_t d,
                                                          const uint8_t* lut_base, uint64_t c) {
    const uint64_t per   = nn__turboquant__values_per_container(d);
    const uint64_t unit_i = nn__turboquant__zzpackage_unit_of(c, per);
    const uint64_t slot   = c - unit_i * per;
    const uint32_t unit   = nn__turboquant__zzprivate_unit(row_base + unit_i * 2ull);
    const uint32_t code   = (unit >> (uint32_t)(d * slot)) & nn__turboquant__zzpackage_mask(d);
    /* ⛳ `D == 16` IS ONE VALUE A CONTAINER, so the arithmetic above already located it and the only
     * thing that differs is what the bits MEAN: the code IS the fp16, not an index into anything.
     * ⇒ ★ A SHAPE BRANCH AND AN INTERPRETATION BRANCH ARE DIFFERENT THINGS, AND ONLY THE SECOND IS
     * NEEDED HERE. `row_bytes` locates every width with one expression; this branch cannot go, because
     * key-as-value is a different claim about the bits and not a different way of finding them. */
    if (d == 16ull) return nn__silicon__half_to_float((uint16_t)code);
    /* ⭐⭐ THE WHOLE CODE INDEXES A SIGNED TABLE — there is no sign bit, and that recovered bit is the
     * family's entire reason for existing: `2^D` levels out of `D` bits where the retired codebook
     * family spent bit 0 on a sign and indexed `2^(D-1)` magnitudes.
     * ⛳ The table is a build constant — no VRAM read, and the same value for every lane of a wave —
     * and the row's parameter block is ONE fp16, its scale. ▶ `contracts/objects/turboquant.cuh` for what a
     * sign bit and a per-row codebook cost, measured. */
    const uint16_t entry = nn__turboquant__zzprivate_gaussian[nn__turboquant__zzprivate_gaussian_at(d) + code];
    const float scale = nn__silicon__half_to_float(
                            (uint16_t)((uint32_t)lut_base[0] | ((uint32_t)lut_base[1] << 8)));
    return nn__silicon__half_to_float(entry) * scale;
}

/* ── THE PER-ROW LOCATION AND ITS BOUND ──────────────────────────────────────────────────────────────
 * ⛔⛔ THIS IS THE GUARD THAT STOPS A ROW READING SOMEBODY ELSE'S SPAN AND ANSWERING HAPPILY. Written
 * twice it would be checked twice and could be WEAKER in one of them — so the decode and the gemv
 * share it, and a bound that holds in the more permissive of two places is a bound that holds.
 *
 * ⭐⭐ IT TAKES NO PLANES ANY MORE, AND THAT IS THE WHOLE OF THE COLLAPSE. With ONE width
 * for the tensor, three of the five planes were pure arithmetic and existed only so a row could
 * differ from its neighbour:
 * ```
 *     vbr_offsets[r]     == r * row_bytes          a stride
 *     vbr_lut_offsets[r] == r                      one fp16 a row, in order
 *     bitrates[r]        == (family << 5) | d      one constant, now an argument
 * ```
 * `MEASURED`: they cost 9 bytes a row — **0.1406 b/w at 512 columns, 0.0352 at 2048** — which is MORE
 * than the per-row width ladder they existed to support could ever have earned (<= 0.058 b/w over 16
 * real 35B tensors, and 0.000 on most). ⇒ ★★ THE KNOB COST MORE IN BOOKKEEPING THAN IT EARNED IN
 * CODES, and the gap is widest on the narrow rows where the ladder was weakest.
 * ⛳ THE ARITHMETIC REPLACING THEM IS ALSO A BOUND THAT CANNOT BE FOOLED BY DATA: an offset plane is a
 * number a producer wrote and this verb had to distrust; `r * row_bytes` is a number this verb
 * computed. ⇒ ★ A FIELD YOU DERIVE NEEDS NO VALIDATION, WHICH IS A SECOND SAVING NOBODY PRICED. */
static __device__ inline bool nn__turboquant__zzpackage_row(const uint8_t* weights, uint64_t weights_room,
                                                      const uint8_t* scales, uint64_t scales_room,
                                                      uint64_t bits, uint64_t r, uint64_t columns,
                                                      const uint8_t** row_base,
                                                      const uint8_t** lut_base) {
    const uint64_t need = nn__turboquant__row_bytes(bits, columns);
    /* ⛳ DIVISION, NOT MULTIPLICATION, SO NOTHING CAN WRAP INTO THE ROOM: `(r+1)*need <= weights_room` is
     * the test, and `r+1 <= weights_room/need` is the same test with no product to overflow. */
    if (need == 0ull || need > weights_room || r + 1ull > weights_room / need) return false;
    *row_base = weights + r * need;
    /* ⛔ A `D == 16` ROW HAS NO PARAMETER BLOCK AT ALL — key-as-value carries its own magnitude, so
     * there is no scale to point at and asking for one would bound-check a plane the producer had no
     * reason to write. */
    if (bits == 16ull) { *lut_base = scales; return true; }
    if (scales_room < 2ull || r + 1ull > scales_room / 2ull) return false;
    *lut_base = scales + r * 2ull;
    return true;
}

/* ── ⭐⭐ THE TWO CONVERSIONS, AND THEY DO NOT SHARE AN ARGUMENT ──────────────────────────────────────
 * ⚖ A BODY READS A HALF THROUGH THE SEAM, `nn__silicon__half_to_float`, AND THE ONE BELOW IS
 * WHAT THE HOST'S OWN CODE READS WITH. The exactness argument below holds — every correct conversion gives
 * the same bits, a signalling NaN aside — and it is exactly why crossing costs nothing: the families differ in speed and in
 * nothing else, and at the fp16 matvec the speed was 188 against 570 GB/s. ▶ `contracts/abi/gpu.cuh`.
 * ⛔⛔ THE REASON `half_to_float` WAS NOT A SEAM VERB DOES **NOT** TRANSFER TO ITS INVERSE, AND A READER
 * FOLLOWING IT WOULD REACH THE WRONG CONCLUSION. The stated argument was *"every fp16 is exactly
 * representable in fp32, so this rounds nothing … an exact conversion has no backend"*. Going the
 * other way DISCARDS 13 mantissa bits and must decide what to do with them.
 * ⇒ ★★ A TRUE CONCLUSION BY A FALSE ROUTE — the conclusion still holds, for a different reason:
 * round-to-nearest-even is fixed by IEEE 754, so the answer is determined rather than backend-chosen,
 * and a hand-written version is the SAME answer everywhere while `__float2half_rn` is one more name
 * each backend must publish. ⛳ The seam's rule is "what crosses is what DIFFERS", and nothing differs.
 * ⛔ WHAT WOULD FALSIFY THAT: a backend whose float->half is not RNE. Nothing in HIP or CUDA is. */
static __device__ inline float nn__primitives__zzpackage_half_to_float(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp  = ((uint32_t)h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;                                            /* +0 / -0 */
        } else {
            /* A half subnormal is `mant * 2^-24`. Find its top set bit, and that exponent and the
             * remainder below it are a normal float — no loop of decrements, no off-by-one to make. */
            uint32_t top = 0u, walk = mant;
            while ((walk >> 1) != 0u) { walk >>= 1; top += 1u; }
            bits = sign | ((uint32_t)((int)top - 24 + 127) << 23)
                        | ((mant - (1u << top)) << (23u - top));
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);                   /* inf, and NaN with its payload */
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);          /* 127 - 15 = 112 */
    }
    union { uint32_t u; float f; } cast;                            /* the one legal pun in C++ here */
    cast.u = bits;
    return cast.f;
}

/* ⛔ THE SUBNORMAL ARM IS NOT DEAD WEIGHT HERE EITHER, AND IT IS THE ARM A TEST IS LEAST LIKELY TO
 * REACH: a quantised weight is `level * scale`, and a small level times a small scale lands under
 * 2^-14 routinely. Flushing those to zero would zero the SMALLEST weights, which is the direction an
 * error hides best — the pooled metrics this codec is judged by would not move. */
static __device__ inline uint16_t nn__primitives__zzpackage_float_to_half(float f, bool* overflowed) {
    union { float f; uint32_t u; } cast;
    cast.f = f;
    const uint32_t bits = cast.u;
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t e    = (bits >> 23) & 0xFFu;
    uint32_t       m    = bits & 0x7FFFFFu;

    if (e == 0xFFu) {
        /* ⛳ AN INPUT THAT IS ALREADY inf OR NaN IS NOT AN OVERFLOW OF THIS CONVERSION — it arrived
         *   broken, and flagging it here would report the wrong verb. Passed through unchanged. */
        return (uint16_t)(sign | 0x7C00u | (m != 0u ? ((m >> 13) | 0x200u) : 0u));
    }
    int32_t he = (int32_t)e - 127 + 15;
    if (he >= 0x1F) {                                  /* larger than a half can hold */
        if (overflowed) *overflowed = true;
        return (uint16_t)(sign | 0x7C00u);
    }
    if (he > 0) {
        uint32_t mh  = m >> 13;
        const uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (mh & 1u) != 0u)) {
            mh += 1u;
            if (mh == 0x400u) {                         /* the round carried out of the mantissa */
                mh = 0u;
                he += 1;
                /* ⛳ AND THE CARRY PATH FLAGS TOO. A value just under the ceiling that ROUNDS overflowed it
                 *   is an overflow by exactly the same argument, and it is the arm a test is least
                 *   likely to reach. */
                if (he >= 0x1F) { if (overflowed) *overflowed = true; return (uint16_t)(sign | 0x7C00u); }
            }
        }
        return (uint16_t)(sign | ((uint32_t)he << 10) | mh);
    }
    if (he < -10) return (uint16_t)sign;                /* below half of the smallest subnormal */
    m |= 0x800000u;                                     /* the implicit one, now explicit */
    const uint32_t shift = (uint32_t)(14 - he);
    uint32_t mh = m >> shift;
    const uint32_t rem  = m & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    if (rem > halfway || (rem == halfway && (mh & 1u) != 0u)) mh += 1u;
    /* ⛳ `mh` REACHING 0x400 HERE IS CORRECT AND NEEDS NO CARRY: it lands in the exponent field as 1,
     * which is exactly the smallest NORMAL half, and that is the right answer for a subnormal that
     * rounded up past the top of its range. */
    return (uint16_t)(sign | mh);
}

static __device__ inline uint64_t nn__turboquant__values_per_container(uint64_t d) {
    return (uint64_t)(16u / (uint32_t)d);               /* past `rate_is_known`, never zero; in 32 bits (▶ zzpackage_units) */
}

/* ⭐ A ROW'S CONTAINERS, AND THE CONTAINER COLUMN `c` IS IN — the quotients by a width's `per` (1 to 16 codes a container)
 *   taken in 32 bits: a TurboQuant row is under 2^32 columns (`REASONED`: a row is a matrix's, the packs' widest 2^18), so
 *   the quotient is the 64-bit one. Intel's compiler for OpenCL crashes on these divisions in 64 bits, both OpenCL
 *   generators' forms, its newest included (IGC 2.42, driver 26.40, on a Gen12 GPU: `MEASURED`,
 *   measurements/2026-11-25_nn214_intel_opencl_phoenixnap.md). */
static __device__ inline uint64_t nn__turboquant__zzpackage_units(uint64_t columns, uint64_t per) {
    return (uint64_t)(((uint32_t)columns + (uint32_t)per - 1u) / (uint32_t)per);
}
static __device__ inline uint64_t nn__turboquant__zzpackage_unit_of(uint64_t c, uint64_t per) {
    return (uint64_t)((uint32_t)c / (uint32_t)per);
}
/* A width's code mask, `d` bits — in 32 bits for the same reason, and a second: on that GPU, which has no 64-bit integers,
 *   `(1ull << d) - 1` with `d` known only at run time came back 0, so every code read as 0 — no crash, the wrong answer
 *   (`MEASURED`, the record above: nn's decode at 3, 4, 5 and 8 bits, every element; exact in 32 bits). `d` is 1 to 16. */
static __device__ inline uint32_t nn__turboquant__zzpackage_mask(uint64_t bits) {
    return (1u << (uint32_t)bits) - 1u;
}

static __device__ inline uint64_t nn__turboquant__row_bytes(uint64_t d, uint64_t cols) {
    const uint64_t per = nn__turboquant__values_per_container(d);
    return nn__turboquant__zzpackage_units(cols, per) * 2ull;
}

/* ══ ⭐⭐ THE KV CACHE IN TIERS — rotated from the start, then TurboQuant 8 and 4 as positions age ══════════════
 * ⚖ *"rotated from the start, tq8 for the warm tier … and tq4 for the cold (the remaining part)"* · *"the most recent
 * quarter, excluding the first 256 tokens and the most recent 4k tokens"*. A head's key and value are kept as R·k and
 * R·v, R the rotation over one head's width, and `q·k = (R·q)·(R·k)`: the query is rotated once a step and every key
 * read as it lies, and the weighted sum of rotated values is un-rotated once a step. Three things are new to nn: the
 * rotation a head at a time, the codec's quantisation of a row that is already rotated, and a residual whose keys and
 * values are TurboQuant rows. */

/* The rotation in blocks of `block` (at most 512, a power of two), each on its own; `inverse` applies Rᵀ = S ⊙ H·u
 * rather than R = H·(S ⊙ u). `out` and `in` must not overlap: a lane reads the whole block it writes into. */
static __device__ inline void nn_base__vector__hadamard_blocks_body(uint16_t* out, const uint16_t* in, const uint16_t* sign,
                                                               uint64_t length, uint64_t block, uint64_t inverse,
                                                               unsigned int* overflowed) {
    const float norm = 1.0f / nn__silicon__sqrtf((float)(uint32_t)block);
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const uint64_t a = i - i % block, r = i - a;
        float sum = nn__hadamard__zzpackage_output(in + a, inverse == 0ull ? sign : 0, block, r) * norm;
        if (inverse != 0ull) sum *= nn__silicon__half_to_float(sign[r]);
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(sum, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ THE ROTATION ROW BY ROW IN THE PACK'S LADDER — a row of `cols` (a multiple of 128) in blocks of 512, then a 256 and
 *   a 128 for what is left (1152: 512 · 512 · 128), each block `R = H·(S ⊙ u)` with the first `block` of `sign`, as the
 *   packer rotated a matrix whose rows are that wide (`nn_compressor.blocks_for`) — what a row multiplied by such a
 *   matrix's codes is rotated by first. `out` and `in` must not overlap. */
static __device__ inline void nn_base__matrix__hadamard_ladder_body(uint16_t* out, const uint16_t* in, const uint16_t* sign,
                                                                    uint64_t columns, uint64_t rows, unsigned int* overflowed) {
    const uint64_t whole = columns - columns % 512ull, rest = columns - whole;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < rows * columns; i += nn__kernels__zzprivate_stride()) {
        const uint64_t row = i / columns, c = i - row * columns;
        uint64_t start, block;
        if (c < whole) { start = c - c % 512ull; block = 512ull; }
        else if (rest >= 256ull && c < whole + 256ull) { start = whole; block = 256ull; }
        else { start = whole + (rest >= 256ull ? 256ull : 0ull); block = 128ull; }
        const float sum = nn__hadamard__zzpackage_output(in + row * columns + start, sign, block, c - start);
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(sum * (1.0f / nn__silicon__sqrtf((float)(uint32_t)block)), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* The codec's own clip for a width: a row's scale is `fp16(clip · rms)`. Only the cache's two widths. */
#define NN__TURBOQUANT__CLIP_4  2.7325895709952577f
#define NN__TURBOQUANT__CLIP_8  4.6036453045214065f
#define NN__TURBOQUANT__FP16_MIN_NORMAL 6.103515625e-05f

/* A code: how many of the level table's midpoints lie below `v` — the codec's `searchsorted(mid, v)`. */
static __device__ inline uint32_t nn__turboquant__zzprivate_nearest(uint64_t bits, float vector) {
    uint32_t lo = 0u, hi = (1u << (uint32_t)bits) - 1u;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        const float m = 0.5f * (nn__turboquant__zzpackage_level(bits, mid) + nn__turboquant__zzpackage_level(bits, mid + 1u));
        if (m < vector) lo = mid + 1u; else hi = mid;
    }
    return lo;
}

/* `rows` rows of `cols` halves, already rotated, as TurboQuant rows of width `d` (4 or 8): a block a row, its scale
 * from the row's rms, a lane a container. A row whose scale is below a normal half is stored as zeros, as the codec
 * stores one. */
/* One row of `columns` halves at `xr`, already rotated, as a TurboQuant row of width `bits` (4 or 8) into `cr`, its scale into
 * `*scale` (on the first lane): its scale from the row's rms, a lane a container. Every lane of the block calls it. */
static __device__ inline void nn__turboquant__zzpackage_encode_row(uint8_t* cr, uint16_t* scale, const uint16_t* xr, uint64_t columns,
                                                                   uint64_t bits, bool* hit) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint64_t per = nn__turboquant__values_per_container(bits), row_bytes = nn__turboquant__row_bytes(bits, columns);
    const uint64_t units = row_bytes / 2ull;
    const float clip = bits == 4ull ? NN__TURBOQUANT__CLIP_4 : NN__TURBOQUANT__CLIP_8;
    const float rms = nn__silicon__sqrtf(nn__reduce__zzpackage_partials(xr, 0, 1ull, 0, 0, 0ull, true, columns) / (float)columns);
    uint16_t sh = nn__primitives__zzpackage_float_to_half(clip * rms, hit);
    float row_scale = nn__silicon__half_to_float(sh);
    const bool dead = row_scale < NN__TURBOQUANT__FP16_MIN_NORMAL;
    if (dead) { sh = 0u; row_scale = 0.0f; }
    if (lane == 0ull) *scale = sh;
    for (uint64_t u = lane; u < units; u += lanes) {
        uint32_t unit = 0u;
        for (uint64_t s = 0ull; s < per; ++s) {
            const uint64_t c = u * per + s;
            if (c >= columns || dead) continue;
            unit |= nn__turboquant__zzprivate_nearest(bits, nn__silicon__half_to_float(xr[c]) / row_scale) << (uint32_t)(bits * s);
        }
        cr[u * 2ull] = (uint8_t)(unit & 0xffu);
        cr[u * 2ull + 1ull] = (uint8_t)((unit >> 8) & 0xffu);
    }
}

static __device__ inline void nn_base__matrix__convert_tqfp16_tq_body(uint8_t* codes, uint16_t* scales, const uint16_t* values,
                                                                     uint64_t rows, uint64_t columns, uint64_t bits,
                                                                     unsigned int* overflowed) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(bits, columns);
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        bool hit = false;
        nn__turboquant__zzpackage_encode_row(codes + r * row_bytes, scales + r, values + r * columns, columns, bits, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* One element of a TurboQuant row: its level times the row's scale. */
static __device__ inline float nn__turboquant__zzprivate_element(const uint8_t* row, float scale, uint64_t bits, uint64_t c) {
    const uint64_t per = nn__turboquant__values_per_container(bits);
    const uint64_t at = nn__turboquant__zzpackage_unit_of(c, per) * 2ull;
    const uint32_t unit = (uint32_t)row[at] | ((uint32_t)row[at + 1ull] << 8);
    return scale * nn__turboquant__zzpackage_level(bits, (unit >> ((uint32_t)bits * ((uint32_t)c % (uint32_t)per))) & nn__turboquant__zzpackage_mask(bits));
}

/* A residual's first pass over TurboQuant keys: `nn__vector__attention_weights`, a key row `t · kv_heads + g`. `q` is rotated. */
static __device__ inline void nn_base__vector__attention_weights_tq_body(float* scores, float* residual, const uint16_t* query,
                                                                    const uint8_t* codes, const uint16_t* scales,
                                                                    uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                    uint64_t length, uint64_t d) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint64_t group = query_heads / key_value_heads, row_bytes = nn__turboquant__row_bytes(d, head_dimension);
    const float inv = 1.0f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);
    const uint64_t per = nn__turboquant__values_per_container(d);
    const uint32_t mask = (1u << (uint32_t)d) - 1u;
    /* whole words of whole containers, every element a real one, and the rows on eight bytes */
    const bool words = d < 16ull && head_dimension % (4ull * per) == 0ull && row_bytes % 8ull == 0ull && ((uintptr_t)codes) % 8u == 0u;
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        const uint16_t* qh = query + h * head_dimension;
        const uint64_t g = h / group;
        float* ph = scores + h * length;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) {
            const uint64_t row = t * key_value_heads + g;
            const uint8_t* kr = codes + row * row_bytes;
            const float scale = nn__silicon__half_to_float(scales[row]);
            float dot = 0.0f;                                            /* nn's order (1a) over the head, a float term a unit */
            nn__reduce__partials partials;
            nn__reduce__zzpackage_open(&partials);
            if (words) {
                /* ⛳ EIGHT BYTES OF THE KEY A LOAD, each container's codes taken once: the same products in the same order */
                const uint64_t* kw = (const uint64_t*)kr;
                for (uint64_t w = 0ull; w < row_bytes / 8ull; ++w) {
                    const uint64_t word = kw[w];
                    for (uint64_t k = 0ull; k < 4ull; ++k) {
                        const uint32_t unit = (uint32_t)(word >> (16ull * k)) & 0xffffu;
                        for (uint64_t s = 0ull; s < per; ++s)
                            nn__reduce__zzpackage_step(nn__silicon__half_to_float(qh[(w * 4ull + k) * per + s]),
                                                       nn_base__float__multiply(scale, nn__turboquant__zzpackage_level(d, (unit >> (uint32_t)(d * s)) & mask)),
                                                       (w * 4ull + k) * per + s, head_dimension, 1ull, &partials, &dot);
                    }
                }
            } else {
                for (uint64_t e = 0ull; e < head_dimension; ++e)
                    nn__reduce__zzpackage_step(nn__silicon__half_to_float(qh[e]), nn__turboquant__zzprivate_element(kr, scale, d, e),
                                               e, head_dimension, 1ull, &partials, &dot);
            }
            ph[t] = dot * inv;
            if (ph[t] > top) top = ph[t];
        }
        top = nn__silicon__lanes_max(top);
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] = nn__silicon__expf(ph[t] - top);
        const float sum = nn__attention__zzprivate_chunks_sum(ph, length);
        if (lane == 0ull) {
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension)] = top;
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 1ull] = sum;
        }
    }
}

/* Its second pass: `acc`, the weights times the TurboQuant values. ⛳ THE WEIGHTS ARE THE PASS'S ONCE IT HAS READ THEM:
 *   a family may keep its own sums in them (AMD's mix over a long tier's slices, NN-118), so no caller reads `p` after
 *   it — the tiers' verbs and the prompt's rows take the residual alone. */
static __device__ inline void nn_base__vector__attention_residual_mix_tq_body(float* residual, const float* scores, const uint8_t* codes,
                                                                         const uint16_t* scales, uint64_t query_heads,
                                                                         uint64_t key_value_heads, uint64_t head_dimension,
                                                                         uint64_t length, uint64_t d) {
    const uint64_t group = query_heads / key_value_heads, row_bytes = nn__turboquant__row_bytes(d, head_dimension);
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        const float* ph = scores + h * length;
        const uint64_t g = h / group;
        float* acc = residual + h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 2ull;
        for (uint64_t e = nn__silicon__lane(); e < head_dimension; e += nn__silicon__lanes()) {
            float sum = 0.0f;                                                         /* the chunks in order (▶ NN__ATTENTION__SUM_CHUNK) */
            for (uint64_t c0 = 0ull; c0 < length; c0 += NN__ATTENTION__SUM_CHUNK) {      /* a chunk: its fused multiply-adds in order */
                const uint64_t c1 = length - c0 < NN__ATTENTION__SUM_CHUNK ? length : c0 + NN__ATTENTION__SUM_CHUNK;
                float part = 0.0f;
                for (uint64_t t = c0; t < c1; ++t) {
                    const uint64_t row = t * key_value_heads + g;
                    part = nn_base__float__multiply_add(ph[t], nn__turboquant__zzprivate_element(codes + row * row_bytes,
                                                                                                nn__silicon__half_to_float(scales[row]), d, e), part);
                }
                sum = nn_base__attention__sum_in_order(sum, c0 / NN__ATTENTION__SUM_CHUNK, part);
            }
            acc[e] = sum;
        }
    }
}

/* ══ ⭐⭐ THE HYPER-CONNECTION — a residual of several streams, collapsed before a sublayer and mixed after ══════════
 * Manifold-constrained hyper-connections (GLM 5.3 Flash, DeepSeek V4): the residual is `mult` streams of `hidden`.
 * Before a sublayer, one small map of the streams — rms-normalised, flattened — gives three things: `pre` (a weight a
 * stream, the sublayer's input their weighted sum), `post` (where its output goes, a weight a stream) and `comb` (how the
 * streams mix), made doubly stochastic by Sinkhorn's alternating normalisation. After it, stream j becomes
 * `post_j · y + Σ_i comb_ij · stream_i`. ⛳ Every number but the map is a handful, so one block does it all. */
#define NN__HYPER__MULT_MAX 4u
#define NN__HYPER__MIX(m)   ((2u + (m)) * (m))

/* One block: the rms of the flattened streams, the map's rows against them, the three weights, the collapse into `out`.
 * `mix` receives `pre` (m) · `post` (m) · `comb` (m·m, row i the stream mixed from), as floats. `fn`, `base` and `scale`
 * are halves: the map's `mix × m·hidden` weights, its `mix` biases and its three scales. */
/* ⭐ THE MAP'S LOGITS, A BLOCK A ROW: `lg[r] = (fn_r · streams) / rms(streams)` — the four streams flattened. Each block
 * takes the rms itself, which is one more read of the streams, rather than waiting on another launch for it. */
static __device__ inline void nn_base__vector__attention_hyper_connection_logits_body(float* lg, const uint16_t* streams, const uint16_t* fn,
                                                            uint64_t hidden, uint64_t mult, float norm_eps) {
    const uint64_t lane = nn__silicon__lane(), n = mult * hidden, rows = NN__HYPER__MIX(mult);
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const float sq = nn__reduce__zzpackage_partials(streams, 0, 1ull, 0, 0, 0ull, true, n);   /* 1a */
        const float dot = nn__reduce__zzpackage_partials(fn + r * n, 0, 1ull, streams, 0, 1ull, false, n);
        const float inv = 1.0f / nn__silicon__sqrtf(sq / (float)n + norm_eps);
        const float got = dot * inv;
        if (lane == 0ull) lg[r] = got;
    }
}

/* The weights from the logits `lg` (at `mix + (2 + mult)·mult`): `pre = σ(·scale₀ + base) + eps`, `post = 2σ(·scale₁ + base)`,
 * `comb` a row-softmax then `iters` Sinkhorn steps — written into `mix` by the first index alone — and the collapse
 * `out = Σ pre_i · stream_i`, wide: every index takes `pre` for itself, four sigmoids. */
/* `pre`, a weight a stream, from the logits: every index of a collapse takes it for itself. */
static __device__ inline void nn__hyper__zzprivate_pre(float* pre, const float* lg, const uint16_t* base, float s0,
                                                       uint64_t mult, float epsilon) {
    for (uint64_t i = 0ull; i < mult; ++i)
        pre[i] = 1.0f / (1.0f + nn__silicon__expf(-(lg[i] * s0 + nn__silicon__half_to_float(base[i])))) + epsilon;
}

/* `pre`, `post` and `comb` into `mix`, by one index of a collapse. */
static __device__ inline void nn__hyper__zzprivate_weights(float* mix, const float* lg, const float* pre, const uint16_t* base,
                                                           float s1, float s2, uint64_t mult, uint64_t iters, float epsilon) {
    float post[NN__HYPER__MULT_MAX], comb[NN__HYPER__MULT_MAX * NN__HYPER__MULT_MAX];
    for (uint64_t i = 0ull; i < mult; ++i)
        post[i] = 2.0f / (1.0f + nn__silicon__expf(-(lg[mult + i] * s1 + nn__silicon__half_to_float(base[mult + i]))));
    for (uint64_t i = 0ull; i < mult; ++i) {                /* each row a softmax over its columns, plus epsilon */
        float top = -NN__KERNELS__INFINITY, sum = 0.0f;
        for (uint64_t j = 0ull; j < mult; ++j) {
            const uint64_t k = 2ull * mult + i * mult + j;
            comb[i * mult + j] = lg[k] * s2 + nn__silicon__half_to_float(base[k]);
            if (comb[i * mult + j] > top) top = comb[i * mult + j];
        }
        for (uint64_t j = 0ull; j < mult; ++j) { comb[i * mult + j] = nn__silicon__expf(comb[i * mult + j] - top); sum += comb[i * mult + j]; }
        for (uint64_t j = 0ull; j < mult; ++j) comb[i * mult + j] = comb[i * mult + j] / sum + epsilon;
    }
    for (uint64_t it = 0ull; it < iters; ++it) {            /* the columns, then — past the first — rows and columns */
        if (it != 0ull)
            for (uint64_t i = 0ull; i < mult; ++i) {
                float sum = 0.0f;
                for (uint64_t j = 0ull; j < mult; ++j) sum += comb[i * mult + j];
                for (uint64_t j = 0ull; j < mult; ++j) comb[i * mult + j] /= sum + epsilon;
            }
        for (uint64_t j = 0ull; j < mult; ++j) {
            float sum = 0.0f;
            for (uint64_t i = 0ull; i < mult; ++i) sum += comb[i * mult + j];
            for (uint64_t i = 0ull; i < mult; ++i) comb[i * mult + j] /= sum + epsilon;
        }
    }
    for (uint64_t i = 0ull; i < mult; ++i) { mix[i] = pre[i]; mix[mult + i] = post[i]; }
    for (uint64_t k = 0ull; k < mult * mult; ++k) mix[2ull * mult + k] = comb[k];
}

static __device__ inline void nn_base__vector__attention_hyper_connection_pre_body(uint16_t* out, float* mix, const uint16_t* streams,
                                                         const uint16_t* base, const uint16_t* scale, uint64_t hidden, uint64_t mult,
                                                         uint64_t iters, float epsilon, unsigned int* overflowed) {
    const float* lg = mix + NN__HYPER__MIX(mult);
    const float s0 = nn__silicon__half_to_float(scale[0]), s1 = nn__silicon__half_to_float(scale[1]);
    const float s2 = nn__silicon__half_to_float(scale[2]);
    float pre[NN__HYPER__MULT_MAX];
    nn__hyper__zzprivate_pre(pre, lg, base, s0, mult, epsilon);
    const uint64_t first = nn__kernels__zzprivate_first();
    if (first == 0ull) nn__hyper__zzprivate_weights(mix, lg, pre, base, s1, s2, mult, iters, epsilon);
    for (uint64_t e = first; e < hidden; e += nn__kernels__zzprivate_stride()) {
        float sum = 0.0f;
        for (uint64_t i = 0ull; i < mult; ++i) sum = nn_base__float__multiply_add(pre[i], nn__silicon__half_to_float(streams[i * hidden + e]), sum);
        bool hit = false;
        out[e] = nn__primitives__zzpackage_float_to_half(sum, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* After the sublayer: stream j becomes `post_j · y + Σ_i comb_ij · stream_i`, an element of every stream a lane — so `out`
 * may be `streams` itself. */
static __device__ inline void nn_base__vector__attention_hyper_connection_post_body(uint16_t* out, const uint16_t* streams, const uint16_t* y, const float* mix,
                                                          uint64_t hidden, uint64_t mult, unsigned int* overflowed) {
    for (uint64_t e = nn__kernels__zzprivate_first(); e < hidden; e += nn__kernels__zzprivate_stride()) {
        float s[NN__HYPER__MULT_MAX];
        for (uint64_t i = 0ull; i < mult; ++i) s[i] = nn__silicon__half_to_float(streams[i * hidden + e]);
        const float ye = nn__silicon__half_to_float(y[e]);
        for (uint64_t j = 0ull; j < mult; ++j) {
            float sum = mix[mult + j] * ye;
            for (uint64_t i = 0ull; i < mult; ++i) sum = nn_base__float__multiply_add(mix[2ull * mult + i * mult + j], s[i], sum);
            bool hit = false;
            out[j * hidden + e] = nn__primitives__zzpackage_float_to_half(sum, &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
}

/* ══ ⭐ THE STREAMS AS FLOATS — DeepSeek-V4.1's, whose sink tokens pass fp16's range ══════════════════════════════════
 * The begin-of-sentence token's largest |stream| passes 300,000 over DeepSeek-V4.1's 40 layers in the model's own code
 * (`MEASURED` node03 2026-10-21, measurements/2026-10-21_deepseek_streams_fp32_node03.md): bf16 holds it, a half stops at
 * 65,504. The arithmetic is the halves' doors' above — the map's logits, `pre`, `post` and `comb` the same functions —
 * with the streams read and written as floats, and the collapse a float too: it is as large as the streams until it is
 * normed (`nn_base__vector__rmsnorm_fp32_fp16_fp16_body`). Nothing here rounds to a half, so nothing here overflows one. */
static __device__ inline void nn_base__vector__attention_hyper_connection_logits_fp32_body(float* lg, const float* streams, const uint16_t* fn,
                                                                 uint64_t hidden, uint64_t mult, float norm_eps) {
    const uint64_t lane = nn__silicon__lane(), n = mult * hidden, rows = NN__HYPER__MIX(mult);
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const float sq = nn__reduce__zzpackage_partials(0, streams, 1ull, 0, 0, 0ull, true, n);   /* 1a */
        const float dot = nn__reduce__zzpackage_partials(fn + r * n, 0, 1ull, 0, streams, 1ull, false, n);
        const float inv = 1.0f / nn__silicon__sqrtf(sq / (float)n + norm_eps);
        const float got = dot * inv;
        if (lane == 0ull) lg[r] = got;
    }
}

static __device__ inline void nn_base__vector__attention_hyper_connection_pre_fp32_body(float* out, float* mix, const float* streams, const uint16_t* base,
                                                              const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters,
                                                              float epsilon) {
    const float* lg = mix + NN__HYPER__MIX(mult);
    const float s0 = nn__silicon__half_to_float(scale[0]), s1 = nn__silicon__half_to_float(scale[1]);
    const float s2 = nn__silicon__half_to_float(scale[2]);
    float pre[NN__HYPER__MULT_MAX];
    nn__hyper__zzprivate_pre(pre, lg, base, s0, mult, epsilon);
    const uint64_t first = nn__kernels__zzprivate_first();
    if (first == 0ull) nn__hyper__zzprivate_weights(mix, lg, pre, base, s1, s2, mult, iters, epsilon);
    for (uint64_t e = first; e < hidden; e += nn__kernels__zzprivate_stride()) {
        float sum = 0.0f;
        for (uint64_t i = 0ull; i < mult; ++i) sum = nn_base__float__multiply_add(pre[i], streams[i * hidden + e], sum);
        out[e] = sum;
    }
}

/* Stream j becomes `post_j · y + Σ_i comb_ij · stream_i` — `y` the sublayer's output, a half — an element of every
 * stream a lane, so `out` may be `streams` itself. */
static __device__ inline void nn_base__vector__attention_hyper_connection_post_fp32_body(float* out, const float* streams, const uint16_t* y, const float* mix,
                                                               uint64_t hidden, uint64_t mult) {
    for (uint64_t e = nn__kernels__zzprivate_first(); e < hidden; e += nn__kernels__zzprivate_stride()) {
        float s[NN__HYPER__MULT_MAX];
        for (uint64_t i = 0ull; i < mult; ++i) s[i] = streams[i * hidden + e];
        const float ye = nn__silicon__half_to_float(y[e]);
        for (uint64_t j = 0ull; j < mult; ++j) {
            float sum = mix[mult + j] * ye;
            for (uint64_t i = 0ull; i < mult; ++i) sum = nn_base__float__multiply_add(mix[2ull * mult + i * mult + j], s[i], sum);
            out[j * hidden + e] = sum;
        }
    }
}

/* ⭐ THE SAME FOR `rows` ROWS AT ONCE (NN-234): row `t`'s streams at `streams + t·mult·hidden`, its sublayer's output at
 * `y + t·hidden`, its post weights at `post + t·post_row` and its comb at `comb + t·comb_row` (`comb_row` 0: one comb
 * every row's — Flash-Next's identity; a row's own mix's — DeepSeek-V4's) — each element row `t`'s one-row door's to the
 * bit, its mix those post weights and that comb. A row at a time was a launch a row and a site — `MEASURED` node03,
 * one MI50, Flash-Next's 20k prompt: 1.96 million launches, 12.9 s of the card's 158.6 s
 * (measurements/2026-11-30_flash_next_group_node03.md ④). */
static __device__ inline void nn_base__matrix__attention_hyper_connection_post_fp32_body(float* out, const float* streams, const uint16_t* y, const float* post,
                                                                    uint64_t post_row, const float* comb, uint64_t comb_row, uint64_t hidden,
                                                                    uint64_t mult, uint64_t rows) {
    for (uint64_t ie = nn__kernels__zzprivate_first(); ie < rows * hidden; ie += nn__kernels__zzprivate_stride()) {
        const uint64_t t = ie / hidden, e = ie - t * hidden;
        const float* st = streams + t * mult * hidden;
        const float* pt = post + t * post_row;
        const float* ct = comb + t * comb_row;
        float* ot = out + t * mult * hidden;
        float s[NN__HYPER__MULT_MAX];
        for (uint64_t i = 0ull; i < mult; ++i) s[i] = st[i * hidden + e];
        const float ye = nn__silicon__half_to_float(y[ie]);
        for (uint64_t j = 0ull; j < mult; ++j) {
            float sum = pt[j] * ye;
            for (uint64_t i = 0ull; i < mult; ++i) sum = nn_base__float__multiply_add(ct[i * mult + j], s[i], sum);
            ot[j * hidden + e] = sum;
        }
    }
}

/* ⭐ THE LOGITS AND THE COLLAPSE FOR `rows` ROWS AT ONCE, the streams floats: row `t`'s streams at `streams +
 * t·mult·hidden`, its logits at `lg + t·lg_stride`, its weights a record at `mix + t·mix_stride` — `pre · post · comb`,
 * then the logits the map gave — and its collapse at `out + t·hidden`: each the one-row door's to the bit. */
/* ⭐ A ROW'S STREAMS AGAINST SEVEN ROWS OF `fn` AT ONCE, ON A BLOCK OF AT LEAST 64 LANES: lane `p` makes partial `p` of the
 *   streams' sum of squares and of each of the seven dots — element i onto partial i mod 64, the same chains as
 *   `nn__reduce__zzpackage_partials` makes them one at a time — reading the row's streams once for all eight sums, and nn's
 *   tree over the lanes ends the eight at once (`lanes_trees`); then each logit as the one-at-a-time body computes it. */
#define NN__HYPER__DOTS_AT_ONCE 7u
static __device__ inline void nn__hyper__zzprivate_logits_group(float* lg_t, const float* st, const uint16_t* fn, uint64_t n, uint64_t r0,
                                                                uint32_t m, float norm_eps) {
    const uint64_t lane = nn__silicon__lane();
    float acc[NN__HYPER__DOTS_AT_ONCE + 1u];
    for (uint32_t k = 0u; k <= NN__HYPER__DOTS_AT_ONCE; ++k) acc[k] = 0.0f;
    /* four steps' values loaded before the first is added, so the loads wait together; then each step's, in order */
    if (lane < NN__REDUCE__PARTIALS)
        for (uint64_t i0 = lane; i0 < n; i0 += NN__REDUCE__PARTIALS * NN__KERNELS__STEPS_AHEAD) {
            float xs[NN__KERNELS__STEPS_AHEAD];
            uint16_t fh[NN__KERNELS__STEPS_AHEAD][NN__HYPER__DOTS_AT_ONCE];
            NN__REDUCE__UNROLL
            for (uint32_t a = 0u; a < NN__KERNELS__STEPS_AHEAD; ++a) {
                const uint64_t i = i0 + NN__REDUCE__PARTIALS * a;
                xs[a] = i < n ? st[i] : 0.0f;
                NN__REDUCE__UNROLL
                for (uint32_t k = 0u; k < NN__HYPER__DOTS_AT_ONCE; ++k) fh[a][k] = k < m && i < n ? fn[(r0 + k) * n + i] : (uint16_t)0u;
            }
            NN__REDUCE__UNROLL
            for (uint32_t a = 0u; a < NN__KERNELS__STEPS_AHEAD; ++a) {
                if (i0 + NN__REDUCE__PARTIALS * a >= n) break;
                const float x = xs[a];
                acc[0] = nn_base__float__multiply_add(x, x, acc[0]);
                NN__REDUCE__UNROLL
                for (uint32_t k = 0u; k < NN__HYPER__DOTS_AT_ONCE; ++k)
                    if (k < m) acc[1u + k] = nn_base__float__multiply_add(nn__silicon__half_to_float(fh[a][k]), x, acc[1u + k]);
            }
        }
    nn__silicon__lanes_trees(acc, m + 1u);
    const float inv = 1.0f / nn__silicon__sqrtf(acc[0] / (float)n + norm_eps);
    if (lane == 0ull)
        for (uint32_t k = 0u; k < m; ++k) lg_t[r0 + k] = acc[1u + k] * inv;
}
static __device__ inline void nn_base__matrix__attention_hyper_connection_logits_fp32_body(float* lg, const float* streams, const uint16_t* fn,
                                                                      uint64_t hidden, uint64_t mult, float norm_eps, uint64_t rows,
                                                                      uint64_t lg_stride) {
    const uint64_t lane = nn__silicon__lane(), n = mult * hidden, mix = NN__HYPER__MIX(mult);
    if (NN__REDUCE__PARTIALS == 64ull && nn__silicon__lanes() >= NN__REDUCE__PARTIALS) {
        const uint64_t groups = (mix + NN__HYPER__DOTS_AT_ONCE - 1ull) / NN__HYPER__DOTS_AT_ONCE;
        for (uint64_t b = nn__silicon__block(); b < rows * groups; b += nn__silicon__blocks()) {
            const uint64_t t = b / groups, r0 = (b - t * groups) * NN__HYPER__DOTS_AT_ONCE;
            const uint32_t m = mix - r0 < NN__HYPER__DOTS_AT_ONCE ? (uint32_t)(mix - r0) : NN__HYPER__DOTS_AT_ONCE;
            nn__hyper__zzprivate_logits_group(lg + t * lg_stride, streams + t * n, fn, n, r0, m, norm_eps);
        }
        return;
    }
    for (uint64_t tr = nn__silicon__block(); tr < rows * mix; tr += nn__silicon__blocks()) {
        const uint64_t t = tr / mix, r = tr - t * mix;
        const float* st = streams + t * n;
        const float sq = nn__reduce__zzpackage_partials(0, st, 1ull, 0, 0, 0ull, true, n);   /* 1a */
        const float dot = nn__reduce__zzpackage_partials(fn + r * n, 0, 1ull, 0, st, 1ull, false, n);
        const float inv = 1.0f / nn__silicon__sqrtf(sq / (float)n + norm_eps);
        const float got = dot * inv;
        if (lane == 0ull) lg[t * lg_stride + r] = got;
    }
}

static __device__ inline void nn_base__matrix__attention_hyper_connection_pre_fp32_body(float* out, float* mix, const float* streams,
                                                                   const uint16_t* base, const uint16_t* scale, uint64_t hidden,
                                                                   uint64_t mult, uint64_t iters, float epsilon, uint64_t rows,
                                                                   uint64_t mix_stride) {
    const float s0 = nn__silicon__half_to_float(scale[0]), s1 = nn__silicon__half_to_float(scale[1]);
    const float s2 = nn__silicon__half_to_float(scale[2]);
    for (uint64_t i = nn__kernels__zzprivate_first(); i < rows * hidden; i += nn__kernels__zzprivate_stride()) {
        const uint64_t t = i / hidden, e = i - t * hidden;
        float* mt = mix + t * mix_stride;
        const float* lg = mt + NN__HYPER__MIX(mult);
        float pre[NN__HYPER__MULT_MAX];
        nn__hyper__zzprivate_pre(pre, lg, base, s0, mult, epsilon);
        if (e == 0ull) nn__hyper__zzprivate_weights(mt, lg, pre, base, s1, s2, mult, iters, epsilon);
        const float* st = streams + t * mult * hidden;
        float sum = 0.0f;
        for (uint64_t k = 0ull; k < mult; ++k) sum = nn_base__float__multiply_add(pre[k], st[k * hidden + e], sum);
        out[i] = sum;
    }
}

/* The streams collapsed by the `pre` weights a mix already holds (its first `mult` floats) — DeepSeek-V4's sites, each of
 * which collapses by the weights the site before it computed: `out = Σ_i mix_i · stream_i`. */
static __device__ inline void nn_base__vector__attention_hyper_connection_collapse_fp32_body(float* out, const float* mix, const float* streams, uint64_t hidden,
                                                                   uint64_t mult) {
    for (uint64_t e = nn__kernels__zzprivate_first(); e < hidden; e += nn__kernels__zzprivate_stride()) {
        float sum = 0.0f;
        for (uint64_t i = 0ull; i < mult; ++i) sum = nn_base__float__multiply_add(mix[i], streams[i * hidden + e], sum);
        out[e] = sum;
    }
}

/* ⭐ AN N-GRAM MEMORY'S WRITE INTO THE STREAMS — DeepSeek-V4's engram, the streams floats (▶ THE STREAMS AS FLOATS). `kv`
 * is the looked-up rows through their map: a key for each of the `mult` streams (`hidden` halves each), then one value.
 * Stream `j` takes the value, gated by how well it matches its key: the dot of the stream with `w_j ⊙ key_j` (`w` the
 * gate's two maps' product, a row a stream), over both their rms and √hidden; the gate σ of its signed square root (its
 * size at least 1e-6) — the model's `Engram`, normalised a stream at a time, not over the streams together. A block a
 * stream. */
static __device__ inline void nn_base__vector__engram_gate_fp32_body(float* streams, const uint16_t* kv, const uint16_t* weight, uint64_t hidden,
                                                               uint64_t mult, float epsilon) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint16_t* value = kv + mult * hidden;
    for (uint64_t j = nn__silicon__block(); j < mult; j += nn__silicon__blocks()) {
        float* s = streams + j * hidden;
        const uint16_t* key = kv + j * hidden;
        const uint16_t* wj = weight + j * hidden;
        const float hh = nn__reduce__zzpackage_partials(0, s, 1ull, 0, 0, 0ull, true, hidden);   /* 1a */
        const float kk = nn__reduce__zzpackage_partials(key, 0, 1ull, 0, 0, 0ull, true, hidden);
        nn__reduce__partials dots;                                       /* the term h · w (rounded) times k, a float term a unit */
        nn__reduce__zzpackage_open(&dots);
        for (uint64_t p = lane; p < NN__REDUCE__PARTIALS; p += lanes)
            for (uint64_t c = p; c < hidden; c += NN__REDUCE__PARTIALS)
                nn__reduce__zzpackage_take(nn_base__float__multiply(s[c], nn__silicon__half_to_float(wj[c])), nn__silicon__half_to_float(key[c]),
                                           c, hidden, 1ull, false, &dots);
        const float dot = nn__reduce__zzpackage_close(&dots);
        const float n = (float)(uint32_t)hidden;
        const float d = dot / nn__silicon__sqrtf(hh / n + epsilon) / nn__silicon__sqrtf(kk / n + epsilon) / nn__silicon__sqrtf(n);
        const float a = d < 0.0f ? -d : d;
        const float root = nn__silicon__sqrtf(a > 1e-6f ? a : 1e-6f);
        const float gate = 1.0f / (1.0f + nn__silicon__expf(d < 0.0f ? root : -root));
        for (uint64_t c = lane; c < hidden; c += lanes) s[c] += gate * nn__silicon__half_to_float(value[c]);
    }
}

/* ⭐ THE SAME THREE OVER `rows` ROWS — a row a position, its streams `mult · hidden` halves, its output `hidden`, and its
 * weights a record of `mix_stride` floats: `pre · post · comb`, then the logits the map gives. */
static __device__ inline void nn_base__matrix__attention_hyper_connection_logits_body(float* lg, const uint16_t* streams, const uint16_t* fn,
                                                                 uint64_t hidden, uint64_t mult, float norm_eps, uint64_t rows,
                                                                 uint64_t lg_stride) {
    const uint64_t lane = nn__silicon__lane(), n = mult * hidden, mix = NN__HYPER__MIX(mult);
    for (uint64_t tr = nn__silicon__block(); tr < rows * mix; tr += nn__silicon__blocks()) {
        const uint64_t t = tr / mix, r = tr - t * mix;
        const uint16_t* st = streams + t * n;
        const float sq = nn__reduce__zzpackage_partials(st, 0, 1ull, 0, 0, 0ull, true, n);   /* 1a */
        const float dot = nn__reduce__zzpackage_partials(fn + r * n, 0, 1ull, st, 0, 1ull, false, n);
        const float inv = 1.0f / nn__silicon__sqrtf(sq / (float)n + norm_eps);
        const float got = dot * inv;
        if (lane == 0ull) lg[t * lg_stride + r] = got;
    }
}

static __device__ inline void nn_base__matrix__attention_hyper_connection_pre_body(uint16_t* out, float* mix, const uint16_t* streams,
                                                              const uint16_t* base, const uint16_t* scale, uint64_t hidden,
                                                              uint64_t mult, uint64_t iters, float epsilon, uint64_t rows,
                                                              uint64_t mix_stride, unsigned int* overflowed) {
    const float s0 = nn__silicon__half_to_float(scale[0]), s1 = nn__silicon__half_to_float(scale[1]);
    const float s2 = nn__silicon__half_to_float(scale[2]);
    for (uint64_t i = nn__kernels__zzprivate_first(); i < rows * hidden; i += nn__kernels__zzprivate_stride()) {
        const uint64_t t = i / hidden, e = i - t * hidden;
        float* mt = mix + t * mix_stride;
        const float* lg = mt + NN__HYPER__MIX(mult);
        float pre[NN__HYPER__MULT_MAX];
        nn__hyper__zzprivate_pre(pre, lg, base, s0, mult, epsilon);
        if (e == 0ull) nn__hyper__zzprivate_weights(mt, lg, pre, base, s1, s2, mult, iters, epsilon);
        const uint16_t* st = streams + t * mult * hidden;
        float sum = 0.0f;
        for (uint64_t k = 0ull; k < mult; ++k) sum = nn_base__float__multiply_add(pre[k], nn__silicon__half_to_float(st[k * hidden + e]), sum);
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(sum, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

static __device__ inline void nn_base__matrix__attention_hyper_connection_post_body(uint16_t* out, const uint16_t* streams, const uint16_t* y,
                                                               const float* mix, uint64_t hidden, uint64_t mult, uint64_t rows,
                                                               uint64_t mix_stride, unsigned int* overflowed) {
    for (uint64_t ie = nn__kernels__zzprivate_first(); ie < rows * hidden; ie += nn__kernels__zzprivate_stride()) {
        const uint64_t t = ie / hidden, e = ie - t * hidden;
        const float* mt = mix + t * mix_stride;
        const uint16_t* st = streams + t * mult * hidden;
        uint16_t* ot = out + t * mult * hidden;
        float s[NN__HYPER__MULT_MAX];
        for (uint64_t i = 0ull; i < mult; ++i) s[i] = nn__silicon__half_to_float(st[i * hidden + e]);
        const float ye = nn__silicon__half_to_float(y[ie]);
        for (uint64_t j = 0ull; j < mult; ++j) {
            float sum = mt[mult + j] * ye;
            for (uint64_t i = 0ull; i < mult; ++i) sum = nn_base__float__multiply_add(mt[2ull * mult + i * mult + j], s[i], sum);
            bool hit = false;
            ot[j * hidden + e] = nn__primitives__zzpackage_float_to_half(sum, &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
}

/* ══ ⭐⭐ KDA — KIMI DELTA ATTENTION, ONE STEP, EVERY HEAD (GLM 5.3 Flash's linear attention) ════════════════════════
 * DeltaNet's recurrence with the decay a VECTOR per head, one number per key channel. For head `h` of `d`, with `q`, `k`,
 * `v` cut from the conv's output (the conv and its SiLU already applied):
 *   g_i = lower · σ(e^{A_log[h]} · (f_i + dt_bias_i))   the forget gate, bounded below by `lower`
 *   β   = σ(b[h])
 *   kn  = k / |k| · qs = q / |q| / √d                  (eps 1e-6 under the root)
 *   S   ← diag(e^g) · S · δ = (v − Sᵀkn) · β · S ← S + kn δᵀ          (the model's order: decay first)
 *   ⭐ nn's ORDER (NN-290, ⚖ 2026-12-18 "the deltanet fma form"): the norms and dots by 1a (▶ `nn__reduce__zzpackage_partials`),
 *     a column's sums by its lane alone, the readout's squares in the columns' order; (Sᵀkn)_j = Σ_i fma(S_ij · k_i, inv_k, ·)
 *     with S_ij · k_i rounded first; δ_j = (v_j − (Sᵀkn)_j) · β; S_ij ← fma(k_i · inv_k, δ_j, S_ij) with k_i · inv_k rounded
 *     first; o_j = Σ_i S_ij · q_i over the new state.
 *   o   = rmsnorm(Sᵀqs) · w · σ(gate)                   (eps `eps` in the mean — the gated norm's sigmoid, not SiLU)
 * A block a head and a lane a column `j` of its state, as `nn__vector__delta_update_readout_rmsnorm_gate`: a lane reads and writes its columns alone. */
static __device__ inline void nn__kda__zzprivate_out(uint16_t* oh, const uint16_t* gate, const uint16_t* w, uint64_t d, float eps,
                                                     float oo, bool* hit);
static __device__ inline void nn__kda__zzprivate_step_head(float* Sh, const uint16_t* query, const uint16_t* key, const uint16_t* vector,
                                                           const uint16_t* f, const uint16_t* dt, float a, float beta,
                                                           const uint16_t* gate, const uint16_t* weight, uint16_t* oh, uint64_t d,
                                                           float lower, float epsilon, bool* hit_out) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const float inv_q = 1.0f / nn__silicon__sqrtf(nn__reduce__zzpackage_partials(query, 0, 1ull, 0, 0, 0ull, true, d) + 1e-6f) / nn__silicon__sqrtf((float)d);
    const float inv_k = 1.0f / nn__silicon__sqrtf(nn__reduce__zzpackage_partials(key, 0, 1ull, 0, 0, 0ull, true, d) + 1e-6f);
    bool hit = false;
    for (uint64_t j = lane; j < d; j += lanes) {
        float kv = 0.0f;                                                 /* 1a over the keys, a float term a unit */
        nn__reduce__partials partials;
        nn__reduce__zzpackage_open(&partials);
        for (uint64_t i = 0ull; i < d; ++i) {
            const float gi = lower / (1.0f + nn__silicon__expf(-a * (nn__silicon__half_to_float(f[i]) + nn__silicon__half_to_float(dt[i]))));
            Sh[i * d + j] *= nn__silicon__expf(gi);
            nn__reduce__zzpackage_step(nn_base__float__multiply(Sh[i * d + j], nn__silicon__half_to_float(key[i])), inv_k, i, d, 1ull, &partials, &kv);
        }
        const float delta = nn_base__float__multiply(nn_base__float__add(nn__silicon__half_to_float(vector[j]), -kv), beta);
        float o = 0.0f;
        nn__reduce__zzpackage_open(&partials);
        for (uint64_t i = 0ull; i < d; ++i) {
            const float s = nn_base__float__multiply_add(nn_base__float__multiply(nn__silicon__half_to_float(key[i]), inv_k), delta, Sh[i * d + j]);
            Sh[i * d + j] = s;
            nn__reduce__zzpackage_step(s, nn__silicon__half_to_float(query[i]), i, d, 1ull, &partials, &o);
        }
        oh[j] = nn__primitives__zzpackage_float_to_half(o * inv_q, &hit);
    }
    nn__kda__zzprivate_out(oh, gate, weight, d, epsilon, nn__reduce__zzpackage_owned_squares(oh, d), &hit);
    if (hit) *hit_out = true;
}

/* A head's output normed — `oo` its sum of squares, nn's order — and gated, in place. */
static __device__ inline void nn__kda__zzprivate_out(uint16_t* oh, const uint16_t* gate, const uint16_t* weight, uint64_t d, float epsilon,
                                                     float oo, bool* hit) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const float scale = 1.0f / nn__silicon__sqrtf(oo / (float)d + epsilon);
    for (uint64_t j = lane; j < d; j += lanes) {
        const float gz = nn__silicon__half_to_float(gate[j]);
        oh[j] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(oh[j]) * scale * nn__silicon__half_to_float(weight[j])
                                                        / (1.0f + nn__silicon__expf(-gz)), hit);
    }
}

/* ⭐ A ROW'S STEP WITH ITS DECAYS MADE BEFORE (NN-115 ③): `step_head`'s, each state row's decay read from `eg` — written by
 * `nn__matrix__attention_kimi_delta_decays`, the same expressions — where every column made it again: `head_dim`² exponentials a head a row. */
static __device__ inline void nn__kda__zzprivate_step_head_decayed(float* Sh, const uint16_t* query, const uint16_t* key, const uint16_t* vector,
                                                                   const float* eg, float beta, const uint16_t* gate, const uint16_t* weight,
                                                                   uint16_t* oh, uint64_t d, float epsilon, bool* hit_out) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const float inv_q = 1.0f / nn__silicon__sqrtf(nn__reduce__zzpackage_partials(query, 0, 1ull, 0, 0, 0ull, true, d) + 1e-6f) / nn__silicon__sqrtf((float)d);
    const float inv_k = 1.0f / nn__silicon__sqrtf(nn__reduce__zzpackage_partials(key, 0, 1ull, 0, 0, 0ull, true, d) + 1e-6f);
    bool hit = false;
    for (uint64_t j = lane; j < d; j += lanes) {
        float kv = 0.0f;                                                 /* 1a over the keys, a float term a unit */
        nn__reduce__partials partials;
        nn__reduce__zzpackage_open(&partials);
        for (uint64_t i = 0ull; i < d; ++i) {
            Sh[i * d + j] *= eg[i];
            nn__reduce__zzpackage_step(nn_base__float__multiply(Sh[i * d + j], nn__silicon__half_to_float(key[i])), inv_k, i, d, 1ull, &partials, &kv);
        }
        const float delta = nn_base__float__multiply(nn_base__float__add(nn__silicon__half_to_float(vector[j]), -kv), beta);
        float o = 0.0f;
        nn__reduce__zzpackage_open(&partials);
        for (uint64_t i = 0ull; i < d; ++i) {
            const float s = nn_base__float__multiply_add(nn_base__float__multiply(nn__silicon__half_to_float(key[i]), inv_k), delta, Sh[i * d + j]);
            Sh[i * d + j] = s;
            nn__reduce__zzpackage_step(s, nn__silicon__half_to_float(query[i]), i, d, 1ull, &partials, &o);
        }
        oh[j] = nn__primitives__zzpackage_float_to_half(o * inv_q, &hit);
    }
    nn__kda__zzprivate_out(oh, gate, weight, d, epsilon, nn__reduce__zzpackage_owned_squares(oh, d), &hit);
    if (hit) *hit_out = true;
}

/* ⭐ EVERY ROW'S DECAYS AT ONCE (NN-115 ③): `eg[t·width + h·d + i] = exp(lower · σ(a_h · (f + dt)))`, `a_h = exp(a_log[h])` —
 * the factor `step_head` multiplies state row `i` of head `h` by at row `t`, by the same expressions. */
static __device__ inline void nn_base__matrix__attention_kimi_delta_decays_body(float* eg, const uint16_t* f, const uint16_t* dt, const uint16_t* a_log,
                                                         uint64_t heads, uint64_t head_dimension, float lower, uint64_t rows) {
    const uint64_t width = heads * head_dimension, all = rows * width;
    for (uint64_t x = nn__kernels__zzprivate_first(); x < all; x += nn__kernels__zzprivate_stride()) {
        const uint64_t c = x % width, h = c / head_dimension;
        const float a = nn__silicon__expf(nn__silicon__half_to_float(a_log[h]));
        const float gi = lower / (1.0f + nn__silicon__expf(-a * (nn__silicon__half_to_float(f[x]) + nn__silicon__half_to_float(dt[c]))));
        eg[x] = nn__silicon__expf(gi);
    }
}

static __device__ inline void nn_base__vector__attention_kimi_delta_step_body(float* state, const uint16_t* convolved, const uint16_t* f, const uint16_t* b,
                                                        const uint16_t* dt, const uint16_t* a_log, const uint16_t* gate,
                                                        const uint16_t* weight, uint16_t* out, uint64_t heads, uint64_t head_dimension,
                                                        float lower, float epsilon, unsigned int* overflowed) {
    const uint64_t d = head_dimension;
    bool hit = false;
    for (uint64_t h = nn__silicon__block(); h < heads; h += nn__silicon__blocks()) {
        const float beta = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(b[h])));
        nn__kda__zzprivate_step_head(state + h * d * d, convolved + h * d, convolved + heads * d + h * d, convolved + 2ull * heads * d + h * d,
                                     f + h * d, dt + h * d, nn__silicon__expf(nn__silicon__half_to_float(a_log[h])), beta,
                                     gate + h * d, weight, out + h * d, d, lower, epsilon, &hit);
    }
    if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
}

/* ⭐ THE STEP OVER `rows` POSITIONS IN ORDER, ONE LAUNCH: a block a head walks them, its state its own. `conved` is the
 * rows' `q`, then their `k`, then their `v`; row `t` of each, of `f`, `gate` and `out` is `heads · head_dim` wide, of `b`
 * `heads`. */
static __device__ inline void nn_base__matrix__attention_kimi_delta_step_body(float* state, const uint16_t* convolved, const uint16_t* f, const uint16_t* b,
                                                         const uint16_t* dt,
                                                         const uint16_t* a_log, const uint16_t* gate, const uint16_t* weight,
                                                         uint16_t* out, uint64_t heads, uint64_t head_dimension, float lower, float epsilon,
                                                         uint64_t rows, unsigned int* overflowed) {
    const uint64_t d = head_dimension, width = heads * d;
    const uint16_t* q = convolved;
    const uint16_t* k = convolved + rows * width;
    const uint16_t* v = convolved + 2ull * rows * width;
    bool hit = false;
    for (uint64_t h = nn__silicon__block(); h < heads; h += nn__silicon__blocks()) {
        const float a = nn__silicon__expf(nn__silicon__half_to_float(a_log[h]));
        for (uint64_t t = 0ull; t < rows; ++t) {
            const uint64_t at = t * width + h * d;
            const float beta = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(b[t * heads + h])));
            nn__kda__zzprivate_step_head(state + h * d * d, q + at, k + at, v + at, f + at, dt + h * d, a, beta, gate + at, weight,
                                         out + at, d, lower, epsilon, &hit);
        }
    }
    if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
}

/* `steps` with every row's decays made before (▶ `nn__matrix__attention_kimi_delta_decays`): `eg` rows × heads × head_dim, each the bits `steps` makes. */
static __device__ inline void nn_base__matrix__attention_kimi_delta_step_decayed_body(float* state, const uint16_t* convolved, const float* eg, const uint16_t* b,
                                                                const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads,
                                                                uint64_t head_dimension, float epsilon, uint64_t rows, unsigned int* overflowed) {
    const uint64_t d = head_dimension, width = heads * d;
    const uint16_t* q = convolved;
    const uint16_t* k = convolved + rows * width;
    const uint16_t* v = convolved + 2ull * rows * width;
    bool hit = false;
    for (uint64_t h = nn__silicon__block(); h < heads; h += nn__silicon__blocks())
        for (uint64_t t = 0ull; t < rows; ++t) {
            const uint64_t at = t * width + h * d;
            const float beta = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(b[t * heads + h])));
            nn__kda__zzprivate_step_head_decayed(state + h * d * d, q + at, k + at, v + at, eg + at, beta, gate + at, weight, out + at, d, epsilon, &hit);
        }
    if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
}

/* ══ ⭐ THE BIASED SIGMOID ROUTER AND THE CLAMPED SWIGLU — GLM 5.3 Flash's MoE ══════════════════════════════════════
 * The router chooses the `k` experts whose σ(logit) + bias is largest — the bias steers the choice and nothing else —
 * and weighs them by σ(logit) alone, normalised to one and scaled. One block, the tie rule `top_k`'s: the lowest index. */
static __device__ inline void nn__vector__zzprivate_top_k_biased_one(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                     const uint16_t* x, const uint16_t* bias, uint64_t n,
                                                                     uint64_t k, float scale);
static __device__ inline void nn_base__vector__top_k_biased_body(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                   const uint16_t* x, const uint16_t* bias, uint64_t length,
                                                                   uint64_t k, float scale) {
    if (nn__silicon__block() != 0u) return;
    nn__vector__zzprivate_top_k_biased_one(values, stride, weights, x, bias, length, k, scale);
}

/* ⭐ THE SAME OVER `rows` ROWS AT ONCE (NN-115 ③): row `t`'s logits at `x + t·n`, its picks written from `values +
 * t·values_row` (`stride` apart) and its weights from `weights + t·weights_row` — a block a row, each the one-row door's
 * to the bit: a prompt's router a launch a chunk. */
static __device__ inline void nn_base__matrix__top_k_biased_body(uint64_t* values, uint64_t stride, uint64_t values_row,
                                                                        uint16_t* weights, uint64_t weights_row,
                                                                        const uint16_t* x, const uint16_t* bias, uint64_t length,
                                                                        uint64_t k, float scale, uint64_t rows) {
    for (uint64_t t = nn__silicon__block(); t < rows; t += nn__silicon__blocks())
        nn__vector__zzprivate_top_k_biased_one(values + t * values_row, stride, weights + t * weights_row, x + t * length, bias, length, k, scale);
}

/* One block's choice of one row's `k` (▶ `top_k_biased`), its first lane writing the picks and their weights. */
static __device__ inline void nn__vector__zzprivate_top_k_biased_one(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                     const uint16_t* x, const uint16_t* bias, uint64_t length,
                                                                     uint64_t k, float scale) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    uint64_t chosen[NN__VECTOR__ROUTER_K_MAX];
    for (uint64_t r = 0ull; r < k; ++r) {
        uint64_t best_i = length;
        float    best_v = -NN__KERNELS__INFINITY;
        for (uint64_t i = lane; i < length; i += lanes) {
            bool taken = false;
            for (uint64_t q = 0ull; q < r; ++q) taken = taken || chosen[q] == i;
            const float v = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(x[i]))) + nn__silicon__half_to_float(bias[i]);
            if (taken || v != v) continue;
            if (best_i == length || v > best_v) { best_v = v; best_i = i; }
        }
        const float top = nn__silicon__lanes_max(best_v);
        const float first = nn__silicon__lanes_max(best_i != length && best_v == top ? -(float)(uint32_t)best_i
                                                                                : -NN__KERNELS__INFINITY);
        chosen[r] = first == -NN__KERNELS__INFINITY ? length : (uint64_t)(-first);
    }
    if (lane != 0ull) return;
    float s[NN__VECTOR__ROUTER_K_MAX], sum = 0.0f;
    for (uint64_t r = 0ull; r < k; ++r) {
        s[r] = chosen[r] < length ? 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(x[chosen[r]]))) : 0.0f;
        sum += s[r];
    }
    for (uint64_t r = 0ull; r < k; ++r) {
        values[r * stride] = chosen[r];
        bool hit = false;
        weights[r] = nn__primitives__zzpackage_float_to_half(s[r] / (sum + 1e-20f) * scale, &hit);
    }
}

/* A router's score of a logit: the logit itself, its sigmoid (GLM's, DeepSeek-V3's) or √softplus (DeepSeek-V4's), softplus
 * the logit itself past 20 as torch's is. ▶ `NN__VECTOR__SCORE_*`. */
static __device__ inline float nn__vector__zzprivate_score(float values, uint64_t score) {
    if (score == NN__VECTOR__SCORE_SIGMOID) return 1.0f / (1.0f + nn__silicon__expf(-values));
    if (score == NN__VECTOR__SCORE_SQRT_SOFTPLUS) return nn__silicon__sqrtf(values > 20.0f ? values : nn__silicon__logf(1.0f + nn__silicon__expf(values)));
    return values;
}

/* ⭐ THE BIASED ROUTER, ITS SCORE A CHOICE — `top_k_biased`'s rule with the score `score` names: the `k` experts whose
 * score + bias is largest, weighed by their scores alone, normalised to one (+1e-20) and scaled. */
static __device__ inline void nn_base__vector__top_k_scored_body(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                  const uint16_t* x, const uint16_t* bias, uint64_t length,
                                                                  uint64_t k, float scale, uint64_t score) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    uint64_t chosen[NN__VECTOR__ROUTER_K_MAX];
    for (uint64_t r = 0ull; r < k; ++r) {
        uint64_t best_i = length;
        float    best_v = -NN__KERNELS__INFINITY;
        for (uint64_t i = lane; i < length; i += lanes) {
            bool taken = false;
            for (uint64_t q = 0ull; q < r; ++q) taken = taken || chosen[q] == i;
            const float v = nn__vector__zzprivate_score(nn__silicon__half_to_float(x[i]), score) + nn__silicon__half_to_float(bias[i]);
            if (taken || v != v) continue;
            if (best_i == length || v > best_v) { best_v = v; best_i = i; }
        }
        const float top = nn__silicon__lanes_max(best_v);
        const float first = nn__silicon__lanes_max(best_i != length && best_v == top ? -(float)(uint32_t)best_i
                                                                                : -NN__KERNELS__INFINITY);
        chosen[r] = first == -NN__KERNELS__INFINITY ? length : (uint64_t)(-first);
    }
    if (lane != 0ull || nn__silicon__block() != 0u) return;
    float s[NN__VECTOR__ROUTER_K_MAX], sum = 0.0f;
    for (uint64_t r = 0ull; r < k; ++r) {
        s[r] = chosen[r] < length ? nn__vector__zzprivate_score(nn__silicon__half_to_float(x[chosen[r]]), score) : 0.0f;
        sum += s[r];
    }
    for (uint64_t r = 0ull; r < k; ++r) {
        values[r * stride] = chosen[r];
        bool hit = false;
        weights[r] = nn__primitives__zzpackage_float_to_half(s[r] / (sum + 1e-20f) * scale, &hit);
    }
}

/* ⭐ THE SCORED ROUTER OVER TWO ROUTERS' LOGITS — ERNIE 5.5's: an expert's score is the sum of its two logits' scores, `x`
 *   the first router's `length` logits and then the second's. `top_k_scored`'s rule on that sum — the `k` experts whose
 *   score + bias is largest, weighed by their scores alone, normalised to one (+1e-20) — and each weight then times its
 *   expert's own `factor`. */
static __device__ inline float nn__vector__zzprivate_score_pair(const uint16_t* x, uint64_t length, uint64_t i, uint64_t score) {
    return nn__vector__zzprivate_score(nn__silicon__half_to_float(x[i]), score)
         + nn__vector__zzprivate_score(nn__silicon__half_to_float(x[length + i]), score);
}
static __device__ inline void nn__vector__zzprivate_top_k_scored_pair_one(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                          const uint16_t* x, const uint16_t* bias, const uint16_t* factor,
                                                                          uint64_t length, uint64_t k, uint64_t score);
static __device__ inline void nn_base__vector__top_k_scored_pair_body(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                       const uint16_t* x, const uint16_t* bias, const uint16_t* factor,
                                                                       uint64_t length, uint64_t k, uint64_t score) {
    if (nn__silicon__block() != 0u) return;
    nn__vector__zzprivate_top_k_scored_pair_one(values, stride, weights, x, bias, factor, length, k, score);
}

/* ⭐ THE SAME OVER `rows` ROWS AT ONCE: row `t`'s two routers' logits at `x + t·2·length`, its picks written from
 * `values + t·values_row` (`stride` apart) and its weights from `weights + t·weights_row` — a block a row, each the
 * one-row door's to the bit: a prompt's router a launch a chunk, where a launch a row cost ERNIE 5.5's 3,043-position
 * prompt 6.2 s of the card's time (`MEASURED` rocprof, node-01's MI50, 48 µs a call). */
static __device__ inline void nn_base__matrix__top_k_scored_pair_body(uint64_t* values, uint64_t stride, uint64_t values_row,
                                                                       uint16_t* weights, uint64_t weights_row, const uint16_t* x,
                                                                       const uint16_t* bias, const uint16_t* factor, uint64_t length,
                                                                       uint64_t k, uint64_t score, uint64_t rows) {
    for (uint64_t t = nn__silicon__block(); t < rows; t += nn__silicon__blocks())
        nn__vector__zzprivate_top_k_scored_pair_one(values + t * values_row, stride, weights + t * weights_row, x + t * 2ull * length, bias, factor,
                                                    length, k, score);
}

/* One block's choice of one row's `k` (▶ `top_k_scored_pair`), its first lane writing the picks and their weights. */
static __device__ inline void nn__vector__zzprivate_top_k_scored_pair_one(uint64_t* values, uint64_t stride, uint16_t* weights,
                                                                          const uint16_t* x, const uint16_t* bias, const uint16_t* factor,
                                                                          uint64_t length, uint64_t k, uint64_t score) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    uint64_t chosen[NN__VECTOR__ROUTER_K_MAX];
    for (uint64_t r = 0ull; r < k; ++r) {
        uint64_t best_i = length;
        float    best_v = -NN__KERNELS__INFINITY;
        for (uint64_t i = lane; i < length; i += lanes) {
            bool taken = false;
            for (uint64_t q = 0ull; q < r; ++q) taken = taken || chosen[q] == i;
            const float v = nn__vector__zzprivate_score_pair(x, length, i, score) + nn__silicon__half_to_float(bias[i]);
            if (taken || v != v) continue;
            if (best_i == length || v > best_v) { best_v = v; best_i = i; }
        }
        const float top = nn__silicon__lanes_max(best_v);
        const float first = nn__silicon__lanes_max(best_i != length && best_v == top ? -(float)(uint32_t)best_i
                                                                                : -NN__KERNELS__INFINITY);
        chosen[r] = first == -NN__KERNELS__INFINITY ? length : (uint64_t)(-first);
    }
    if (lane != 0ull) return;
    float s[NN__VECTOR__ROUTER_K_MAX], sum = 0.0f;
    for (uint64_t r = 0ull; r < k; ++r) {
        s[r] = chosen[r] < length ? nn__vector__zzprivate_score_pair(x, length, chosen[r], score) : 0.0f;
        sum += s[r];
    }
    for (uint64_t r = 0ull; r < k; ++r) {
        values[r * stride] = chosen[r];
        const float own = chosen[r] < length ? nn__silicon__half_to_float(factor[chosen[r]]) : 0.0f;
        bool hit = false;
        weights[r] = nn__primitives__zzpackage_float_to_half(s[r] / (sum + 1e-20f) * own, &hit);
    }
}

/* ⭐ MULTIMAX — ERNIE 5.5's head: a logit `y` bent past four knees,
 *   `y + t₀·relu(r₀ − y) + t₁·relu(y − r₁) + t₂·relu(r₂ − y)² + t₃·relu(y − r₃)²` — `knees` the four `r`, then the four
 *   `t`. `out` may be `values`. */
static __device__ inline void nn_base__vector__multimax_body(uint16_t* out, const uint16_t* values, const uint16_t* knees, uint64_t length,
                                                             unsigned int* overflowed) {
    const float r0 = nn__silicon__half_to_float(knees[0]), r1 = nn__silicon__half_to_float(knees[1]);
    const float r2 = nn__silicon__half_to_float(knees[2]), r3 = nn__silicon__half_to_float(knees[3]);
    const float t0 = nn__silicon__half_to_float(knees[4]), t1 = nn__silicon__half_to_float(knees[5]);
    const float t2 = nn__silicon__half_to_float(knees[6]), t3 = nn__silicon__half_to_float(knees[7]);
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const float y = nn__silicon__half_to_float(values[i]);
        const float below0 = r0 > y ? r0 - y : 0.0f, above1 = y > r1 ? y - r1 : 0.0f;
        const float below2 = r2 > y ? r2 - y : 0.0f, above3 = y > r3 ? y - r3 : 0.0f;
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half(y + t0 * below0 + t1 * above1 + t2 * below2 * below2 + t3 * above3 * above3, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* `act = silu(min(g, limit)) · clamp(u, −limit, limit)` — GLM's clamped swiglu — for `pairs` pairs, each its gate then its
 * up, `n` each, as the grouped gate-and-up launch leaves them. */
static __device__ inline void nn_base__vector__clamp_silu_multiply_body(uint16_t* act, const uint16_t* gu, uint64_t pairs, uint64_t length,
                                                              float limit, unsigned int* overflowed) {
    const uint64_t all = pairs * length;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < all; i += nn__kernels__zzprivate_stride()) {
        const uint64_t p = i / length, j = i - p * length;
        float g = nn__silicon__half_to_float(gu[p * 2ull * length + j]), u = nn__silicon__half_to_float(gu[p * 2ull * length + length + j]);
        g = g > limit ? limit : g;
        u = u > limit ? limit : (u < -limit ? -limit : u);
        bool hit = false;
        act[i] = nn__primitives__zzpackage_float_to_half(g / (1.0f + nn_base__float__exp(-g)) * u, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* `cap · tanh(v / cap)`: a value held under `cap` smoothly. The tanh is `1 − 2/(e^{2x} + 1)` — and below 0.1 its series,
 * `x − x³/3 + 2x⁵/15`, since the first form subtracts two numbers next to 1 there and keeps few of a small `x`'s digits.
 * The exponential is nn's and the series' products and sums are rounded one by one (▶ `float.cuh`), so a card and a CPU
 * give the same bits. */
static __device__ inline float nn__swiglu__zzprivate_softcap(float vector, float cap) {
    const float x = vector / cap, x2 = x * x;
    if (x2 < 0.01f)
        return cap * x * nn_base__float__add(1.0f, -nn_base__float__multiply(x2, nn_base__float__add(0.33333334f, -nn_base__float__multiply(x2, 0.13333334f))));
    return cap * (1.0f - 2.0f / (nn_base__float__exp(2.0f * x) + 1.0f));
}

/* `act = gate_cap·tanh(g / gate_cap) · σ(g) · up_cap·tanh(u / up_cap)` — Inkling 2's soft-capped swiglu — for `pairs` pairs,
 * each its gate then its up, `n` each, as the grouped gate-and-up launch leaves them. The sigmoid reads the gate as it
 * is. */
static __device__ inline void nn_base__vector__softcap_silu_multiply_body(uint16_t* act, const uint16_t* gu, uint64_t pairs, uint64_t length,
                                                                 float gate_cap, float up_cap, unsigned int* overflowed) {
    const uint64_t all = pairs * length;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < all; i += nn__kernels__zzprivate_stride()) {
        const uint64_t p = i / length, j = i - p * length;
        const float g = nn__silicon__half_to_float(gu[p * 2ull * length + j]), u = nn__silicon__half_to_float(gu[p * 2ull * length + length + j]);
        bool hit = false;
        act[i] = nn__primitives__zzpackage_float_to_half(nn__swiglu__zzprivate_softcap(g, gate_cap) / (1.0f + nn_base__float__exp(-g))
                                                         * nn__swiglu__zzprivate_softcap(u, up_cap), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ── MULTI-HEAD LATENT ATTENTION — THE KEYS AND VALUES OF EVERY HEAD FROM ONE CACHED LATENT ────────────────
 * `W` is the latent's expansion, `heads · stride` rows of `latent`: a head's `stride` rows are its key rows, then its
 * value rows. A query is ABSORBED into the latent — `Wₖᵀ q` a head — so its scores are dot products with the latent
 * itself, and the latent is the values too; the answer, a latent a head, is EXPANDED by the head's value rows. */

/* `out[h·latent + c] = scale · Σᵢ W[(h·stride + i)·latent + c] · q[h·nope + i]`, a block a head, a lane a column. */
/* One head `h` of an absorb (▶ `absorb`), its lanes each their latent columns. */
static __device__ inline void nn__attention__zzprivate_absorb_head(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t h,
                                                                  uint64_t nope, uint64_t latent, uint64_t stride, float scale,
                                                                  unsigned int* overflowed) {
    const uint16_t* qh = query + h * nope;
    for (uint64_t c = nn__silicon__lane(); c < latent; c += nn__silicon__lanes()) {
        const uint16_t* w = weights + h * stride * latent + c;
        const float sum = nn__reduce__zzpackage_partials_alone(w, 0, latent, qh, 0, 1ull, false, nope);   /* 1a */
        bool hit = false;
        out[h * latent + c] = nn__primitives__zzpackage_float_to_half(sum * scale, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

static __device__ inline void nn_base__vector__attention_absorb_body(uint16_t* out, const uint16_t* query, const uint16_t* weights,
                                                                uint64_t heads, uint64_t nope, uint64_t latent,
                                                                uint64_t stride, float scale, unsigned int* overflowed) {
    for (uint64_t h = nn__silicon__block(); h < heads; h += nn__silicon__blocks())
        nn__attention__zzprivate_absorb_head(out, query, weights, h, nope, latent, stride, scale, overflowed);
}

/* ⭐ THE SAME OVER `rows` QUERIES AT ONCE (NN-115 ③): row `t`'s heads from `q + t·heads·nope` into `out + t·heads·latent`
 * — a block a (row, head), each the one-row door's to the bit: a prompt's block of rows a launch. */
static __device__ inline void nn_base__matrix__attention_absorb_body(uint16_t* out, const uint16_t* query, const uint16_t* weights,
                                                                     uint64_t heads, uint64_t nope, uint64_t latent,
                                                                     uint64_t stride, float scale, uint64_t rows, unsigned int* overflowed) {
    for (uint64_t i = nn__silicon__block(); i < rows * heads; i += nn__silicon__blocks()) {
        const uint64_t t = i / heads, h = i - t * heads;
        nn__attention__zzprivate_absorb_head(out + t * heads * latent, query + t * heads * nope, weights, h, nope, latent, stride, scale, overflowed);
    }
}

/* `out[h·width + j] = Σ_c W[(h·stride + offset + j)·latent + c] · o[h·latent + c]`, a block a row, its lanes summing. */
/* One output `r` of an expand (▶ `expand`), its lanes summing. */
static __device__ inline void nn__attention__zzprivate_expand_one(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t r,
                                                                 uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset,
                                                                 unsigned int* overflowed) {
    const uint64_t h = r / width;
    const uint16_t* row = weights + (h * stride + offset + r % width) * latent;
    const uint16_t* x = o + h * latent;
    const float sum = nn__reduce__zzpackage_partials(row, 0, 1ull, x, 0, 1ull, false, latent);   /* 1a */
    if (nn__silicon__lane() == 0ull) {
        bool hit = false;
        out[r] = nn__primitives__zzpackage_float_to_half(sum, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

static __device__ inline void nn_base__vector__attention_expand_body(uint16_t* out, const uint16_t* o, const uint16_t* weights,
                                                                uint64_t heads, uint64_t width, uint64_t latent,
                                                                uint64_t stride, uint64_t offset, unsigned int* overflowed) {
    for (uint64_t r = nn__silicon__block(); r < heads * width; r += nn__silicon__blocks())
        nn__attention__zzprivate_expand_one(out, o, weights, r, width, latent, stride, offset, overflowed);
}

/* ⭐ THE SAME OVER `rows` ROWS AT ONCE (NN-115 ③): row `t`'s latents at `o + t·heads·latent` into `out + t·heads·width` — a
 * block an output of a row, each the one-row door's to the bit. */
static __device__ inline void nn_base__matrix__attention_expand_body(uint16_t* out, const uint16_t* o, const uint16_t* weights,
                                                                     uint64_t heads, uint64_t width, uint64_t latent,
                                                                     uint64_t stride, uint64_t offset, uint64_t rows, unsigned int* overflowed) {
    const uint64_t per = heads * width;
    for (uint64_t i = nn__silicon__block(); i < rows * per; i += nn__silicon__blocks()) {
        const uint64_t t = i / per;
        nn__attention__zzprivate_expand_one(out + t * per, o + t * heads * latent, weights, i - t * per, width, latent, stride, offset, overflowed);
    }
}

/* ── THE SPARSE ATTENTION'S INDEXER (DeepSeek's DSA, pooled as GLM 5.3 Flash pools it) ─────────────────────────────
 * A query attends only the positions an indexer picks: every position keeps a small key and a gate, a pool of `kpool`
 * positions is scored as one — its key the positions' keys weighed by a softmax of their gates — and the top pools'
 * positions, and the positions of the pool still filling, are the ones attended. These are its pieces. */

/* `o = (x - mean) / √(var + eps) · w + b` — a LayerNorm, over one row of `n`, a block. */
static __device__ inline void nn_base__vector__layernorm_body(uint16_t* out, const uint16_t* values, const uint16_t* weight, const uint16_t* b,
                                                              uint64_t length, float epsilon, unsigned int* overflowed) {
    if (nn__silicon__block() != 0ull) return;
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const float mean = nn__reduce__zzpackage_partials(values, 0, 1ull, 0, 0, 0ull, false, length) / (float)length;   /* 1a */
    nn__reduce__partials squares;                                        /* 1a: (x − mean)², a float term a unit */
    nn__reduce__zzpackage_open(&squares);
    for (uint64_t p = lane; p < NN__REDUCE__PARTIALS; p += lanes)
        for (uint64_t i = p; i < length; i += NN__REDUCE__PARTIALS) {
            const float d = nn__silicon__half_to_float(values[i]) - mean;
            nn__reduce__zzpackage_take(d, d, i, length, 1ull, false, &squares);
        }
    const float sq = nn__reduce__zzpackage_close(&squares);
    const float inv = 1.0f / nn__silicon__sqrtf(sq / (float)length + epsilon);
    for (uint64_t i = lane; i < length; i += lanes) {
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half((nn__silicon__half_to_float(values[i]) - mean) * inv * nn__silicon__half_to_float(weight[i])
                                                       + nn__silicon__half_to_float(b[i]), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* Pools `first .. first + pools`: each channel `c` of pool `p` the softmax over its `kpool` positions of gate + ape,
 * weighing their keys — `keys` and `gates` a row of `dim` a position, `ape` a row a place in the pool. */
static __device__ inline void nn_base__vector__attention_index_pool_body(uint16_t* pooled, const uint16_t* keys, const uint16_t* gates,
                                                         const uint16_t* ape, uint64_t first, uint64_t pools, uint64_t dim,
                                                         uint64_t kpool, unsigned int* overflowed) {
    for (uint64_t e = nn__kernels__zzprivate_first(); e < pools * dim; e += nn__kernels__zzprivate_stride()) {
        const uint64_t p = first + e / dim, c = e % dim;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t i = 0ull; i < kpool; ++i) {
            const float l = nn__silicon__half_to_float(gates[(p * kpool + i) * dim + c]) + nn__silicon__half_to_float(ape[i * dim + c]);
            if (l > top) top = l;
        }
        float den = 0.0f, num = 0.0f;
        for (uint64_t i = 0ull; i < kpool; ++i) {
            const float wgt = nn__silicon__expf(nn__silicon__half_to_float(gates[(p * kpool + i) * dim + c])
                                                + nn__silicon__half_to_float(ape[i * dim + c]) - top);
            den += wgt;
            num += wgt * nn__silicon__half_to_float(keys[(p * kpool + i) * dim + c]);
        }
        bool hit = false;
        pooled[p * dim + c] = nn__primitives__zzpackage_float_to_half(num / den, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* Head `h`'s dot with pool `p`'s key, `q_h · K_p`, in the partials' order. Not inlined: the heads' sum below holds partials
 * of its own, and with this one's unrolled inside it CUDA 13.3's ptxas grew past 50 GB on each of the two score kernels
 * (MEASURED on the GB10, sm_121 and sm_120 alike, measurements/2026-12-22_six_arm_gb10_rental.md); a call keeps the two
 * apart and computes the same bits. */
static __device__ SYS__NOINLINE float nn__index__zzprivate_head_dot(const uint16_t* query, const uint16_t* pooled, uint64_t dim) {
    return nn__reduce__zzpackage_partials_alone(query, 0, 1ull, pooled, 0, 1ull, false, dim);
}

/* Pool `p`'s score by one block: `Σ_h w_h / √heads · relu(q_h · K_p · scale)` — `q` a row of `dim` a head. */
static __device__ inline void nn__index__zzprivate_score(float* scores, const uint16_t* query, const uint16_t* weight, const uint16_t* pooled,
                                                         uint64_t heads, uint64_t dim, uint64_t p, float scale) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const float per_head = 1.0f / nn__silicon__sqrtf((float)heads);
    nn__reduce__partials terms;                                           /* 1a: the heads' terms (floats), each head's dot too */
    nn__reduce__zzpackage_open(&terms);
    for (uint64_t q = lane; q < NN__REDUCE__PARTIALS; q += lanes)
        for (uint64_t h = q; h < heads; h += NN__REDUCE__PARTIALS) {
            const float dot = nn__index__zzprivate_head_dot(query + h * dim, pooled + p * dim, dim) * scale;
            nn__reduce__zzpackage_take(nn_base__float__multiply(nn_base__float__multiply(dot > 0.0f ? dot : 0.0f, nn__silicon__half_to_float(weight[h])),
                                                                per_head), 1.0f, h, heads, 1ull, false, &terms);
        }
    const float got = nn__reduce__zzpackage_close(&terms);
    if (lane == 0ull) scores[p] = got;
}

/* A pool's score, a block a pool. */
static __device__ inline void nn_base__vector__attention_index_scores_body(float* scores, const uint16_t* query, const uint16_t* weight, const uint16_t* pooled,
                                                           uint64_t heads, uint64_t dim, uint64_t pools, float scale) {
    for (uint64_t p = nn__silicon__block(); p < pools; p += nn__silicon__blocks())
        nn__index__zzprivate_score(scores, query, weight, pooled, heads, dim, p, scale);
}

/* ⭐ THE SAME FOR `rows` ROWS AT ONCE (NN-115 ③): row `u` is position `len0 + u − 1` — its query at `q + u·heads·dim`, its
 * weights at `w + u·heads` — scoring the `(len0 + u) / kpool` pools finished at it into `scores + u·scores_row`; a block a
 * (row, pool), each the one-row door's to the bit. */
static __device__ inline void nn_base__matrix__attention_index_scores_body(float* scores, uint64_t scores_row, const uint16_t* query, const uint16_t* weight,
                                                                const uint16_t* pooled, uint64_t heads, uint64_t dim, uint64_t len0,
                                                                uint64_t kpool, uint64_t rows, float scale) {
    /* a row at a time, its pools across the blocks: no quotient of a quotient, which Intel's compiler for OpenCL crashes
     * on (▶ `nn__turboquant__zzpackage_units`); each (row, pool) the same score into the same place */
    for (uint64_t u = 0ull; u < rows; ++u) {
        const uint64_t finished = (len0 + u) / kpool;
        for (uint64_t p = nn__silicon__block(); p < finished; p += nn__silicon__blocks())
            nn__index__zzprivate_score(scores + u * scores_row, query + u * heads * dim, weight + u * heads, pooled, heads, dim, p, scale);
    }
}

/* A score as a key that orders as the score does: larger floats, larger keys. */
static __device__ inline uint32_t nn__index__zzprivate_key(float f) {
    union { float f; uint32_t u; } cast;
    cast.f = f;
    return (cast.u & 0x80000000u) != 0u ? ~cast.u : (cast.u | 0x80000000u);
}

/* ⭐ THE TOP `k` OF `pools` SCORES, AS POSITIONS — one block. The `k`-th largest key is found a bit at a time from the top
 * (a count across the lanes a bit), then the pools above it, and those equal to it by lowest index until `k` are
 * chosen, in index order; each chosen pool's `kpool` positions are written to `index`, then the `tail` positions from
 * `tail_first`. Answers the count in `count[0]`. With `pools <= k` every pool is chosen. */
static __device__ inline void nn__index__zzprivate_select(uint32_t* index, uint32_t* count, const float* scores, uint64_t pools,
                                                         uint64_t k, uint64_t kpool, uint64_t tail_first, uint64_t tail);
static __device__ inline void nn_base__vector__attention_index_select_body(uint32_t* index, uint32_t* count, const float* scores, uint64_t pools,
                                                           uint64_t keys, uint64_t kpool, uint64_t tail_first, uint64_t tail) {
    if (nn__silicon__block() != 0ull) return;
    nn__index__zzprivate_select(index, count, scores, pools, keys, kpool, tail_first, tail);
}

/* ⭐ THE SAME FOR `rows` ROWS AT ONCE (NN-115 ③): row `u` scores `len0 + u` positions — its `(len0 + u) / kpool` finished
 * pools' scores at `scores + u·scores_row` — and chooses among them, then takes its unfinished pool's positions and the
 * `tail` positions after its scored ones (a window, ERNIE 5.5's; GLM's none); its positions into `index + u·index_row` and
 * their count into `counts[u]` — a block a row, each the one-row door's to the bit, the one-row tail running from the
 * row's first unfinished position through `len0 + u + tail − 1`. */
static __device__ inline void nn_base__matrix__attention_index_select_body(uint32_t* index, uint64_t index_row, uint32_t* counts, const float* scores,
                                                                uint64_t scores_row, uint64_t keys, uint64_t kpool, uint64_t len0,
                                                                uint64_t rows, uint64_t tail) {
    for (uint64_t u = nn__silicon__block(); u < rows; u += nn__silicon__blocks()) {
        const uint64_t len = len0 + u, pools = len / kpool;
        nn__index__zzprivate_select(index + u * index_row, counts + u, scores + u * scores_row, pools, keys, kpool, pools * kpool,
                                    len - pools * kpool + tail);
    }
}

/* One block's choice of one row's (▶ `select`). */
static __device__ inline void nn__index__zzprivate_select(uint32_t* index, uint32_t* count, const float* scores, uint64_t pools,
                                                         uint64_t k, uint64_t kpool, uint64_t tail_first, uint64_t tail) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    uint32_t cut = 0u;
    if (pools > k) {
        for (int bit = 31; bit >= 0; --bit) {
            const uint32_t want = cut | (1u << (uint32_t)bit);
            float have = 0.0f;
            for (uint64_t p = lane; p < pools; p += lanes) have += nn__index__zzprivate_key(scores[p]) >= want ? 1.0f : 0.0f;
            if (nn__silicon__lanes_sum(have) >= (float)k) cut = want;
        }
    }
    if (lane != 0ull) return;
    uint64_t above = 0ull, n = 0ull;
    if (pools > k)
        for (uint64_t p = 0ull; p < pools; ++p) above += nn__index__zzprivate_key(scores[p]) > cut ? 1ull : 0ull;
    uint64_t ties = pools > k ? k - above : 0ull;
    for (uint64_t p = 0ull; p < pools; ++p) {
        bool take = pools <= k;
        if (!take) {
            const uint32_t key = nn__index__zzprivate_key(scores[p]);
            if (key > cut) take = true;
            else if (key == cut && ties != 0ull) { take = true; --ties; }
        }
        if (take)
            for (uint64_t i = 0ull; i < kpool; ++i) index[n++] = (uint32_t)(p * kpool + i);
    }
    for (uint64_t i = 0ull; i < tail; ++i) index[n++] = (uint32_t)(tail_first + i);
    count[0] = (uint32_t)n;
}

/* Each block of `block` scores' largest into `out` — `pools` scores, the last block what is left of them: the first level of
 * a two-level top k scores a block by its best position (DeepSeek's candidate blocks). */
static __device__ inline void nn_base__vector__attention_index_blocks_body(float* out, const float* scores, uint64_t pools, uint64_t block) {
    /* in 32 bits (▶ `nn__turboquant__zzpackage_units`): `pools` is a count of a context's pools, far under 2^32 */
    const uint64_t blocks = (uint64_t)(((uint32_t)pools + (uint32_t)block - 1u) / (uint32_t)block);
    for (uint64_t b = nn__kernels__zzprivate_first(); b < blocks; b += nn__kernels__zzprivate_stride()) {
        const uint64_t end = (b + 1ull) * block < pools ? (b + 1ull) * block : pools;
        float best = scores[b * block];
        for (uint64_t p = b * block + 1ull; p < end; ++p) best = scores[p] > best ? scores[p] : best;
        out[b] = best;
    }
}

/* Rows `index[0 .. n)` of `src`, `row` halves each, into `out` one after another. */
static __device__ inline void nn_base__vector__attention_index_gather_body(uint16_t* out, const uint16_t* source, const uint32_t* index, uint64_t length,
                                                           uint64_t row) {
    for (uint64_t e = nn__kernels__zzprivate_first(); e < length * row; e += nn__kernels__zzprivate_stride())
        out[e] = source[(uint64_t)index[e / row] * row + e % row];
}

/* The same for `rows` rows (NN-115 ③): row `u`'s `counts[u]` positions at `index + u·index_row` into `out + u·out_row`;
 * `most` the largest count. */
static __device__ inline void nn_base__matrix__attention_index_gather_body(uint16_t* out, uint64_t out_row, const uint16_t* source, const uint32_t* index,
                                                                uint64_t index_row, const uint32_t* counts, uint64_t most, uint64_t row,
                                                                uint64_t rows) {
    const uint64_t per = most * row;
    for (uint64_t e = nn__kernels__zzprivate_first(); e < rows * per; e += nn__kernels__zzprivate_stride()) {
        const uint64_t u = e / per, f = e - u * per, i = f / row;
        if (i < (uint64_t)counts[u]) out[u * out_row + f] = source[(uint64_t)index[u * index_row + i] * row + f % row];
    }
}

/* ⭐ A WINDOW'S RING AND ITS POOLED ROWS, GATHERED FOR `rows` QUERIES — row `u`, at position `from + u`, attends the
 * `min(from + u + 1, window)` places of the ring in place order and after them the `(from + u + 1) / ratio` pooled rows: into
 * `out + u·out_row`, those rows of `width` halves one after another, and their count into `lens[u]`. Place `t` holds the
 * last position at or before the row's that is `t` past a multiple of `window`: one from `first` on is `fresh`'s row
 * (`fresh` the row of position `first`), an older one the ring's own row `t`. So every row reads its keys as a position
 * at a time reads the ring after its own was written, and the ring is written after the rows (ERNIE 5.5's compressed
 * attention). */
static __device__ inline void nn_base__matrix__attention_ring_gather_body(uint16_t* out, uint64_t out_row, uint32_t* lens, const uint16_t* ring,
                                                                          const uint16_t* fresh, const uint16_t* pooled, uint64_t window,
                                                                          uint64_t ratio, uint64_t width, uint64_t first, uint64_t from,
                                                                          uint64_t most, uint64_t rows) {
    const uint64_t per = most * width;
    for (uint64_t e = nn__kernels__zzprivate_first(); e < rows * per; e += nn__kernels__zzprivate_stride()) {
        const uint64_t u = e / per, f = e - u * per, t = f / width, c = f - t * width, pos = from + u;
        const uint64_t len = pos + 1ull < window ? pos + 1ull : window, length = len + (pos + 1ull) / ratio;
        if (f == 0ull) lens[u] = (uint32_t)length;
        if (t >= length) continue;
        const uint16_t* row;
        if (t < len) {
            const uint64_t q = pos - (pos - t) % window;           /* the position place `t` holds */
            row = q >= first ? fresh + (q - first) * width : ring + t * width;
        } else {
            row = pooled + (t - len) * width;
        }
        out[u * out_row + f] = row[c];
    }
}

/* `out[i] = in[i]` for `n` halves — a gather's rows moved into place. */
/* Halves into floats, each exactly: a vector into a residual kept as floats (▶ THE STREAMS AS FLOATS). */
static __device__ inline void nn_base__vector__convert_fp16_fp32_body(float* out, const uint16_t* values, uint64_t length) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) out[i] = nn__silicon__half_to_float(values[i]);
}

/* `z[i] = x[i] + y[i]` for `n` floats — what a model adds to an attention's scores before their softmax. `z` may be `x`
 * or `y`. */
static __device__ inline void nn_base__vector__add_fp32_fp32_fp32_body(float* out, const float* first, const float* second, uint64_t length) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) out[i] = first[i] + second[i];
}

/* ⭐ A KV CACHE'S POSITION (`nn__kv_cache__write`): the key's and the value's `width` halves copied into their rows — none
 *   where `keys_row` is 0 — and the cache's `length` stored by one lane where `length_at` is not 0, so a body launched after
 *   it reads the length it leaves. */
static __device__ inline void nn_base__kv_cache__write_body(uint16_t* keys_row, uint16_t* values_row, const uint16_t* key, const uint16_t* value,
                                                           uint64_t width, uint64_t* length_at, uint64_t length) {
    if (keys_row != 0)
        for (uint64_t i = nn__kernels__zzprivate_first(); i < width; i += nn__kernels__zzprivate_stride()) {
            keys_row[i] = key[i];
            values_row[i] = value[i];
        }
    if (length_at != 0 && nn__kernels__zzprivate_first() == 0ull) *length_at = length;
}

/* ⭐ TWO VECTORS OF ANY FLOAT DATATYPES ADDED, THE SUM IN OUT'S — ⚖ 2026-12-23 *"convert them to float and then add them …
 *   and then reconverted in the same output type as the out, as the gemm gemv do now"*: each operand given by the one of
 *   its two pointers that is not 0 (its halves or its floats), each element read as the float it is, the two added in
 *   float, and the sum written once in out's datatype — rounded once to a half where out is fp16. Over fp16 operands and
 *   out it is `nn__vector__add_fp16_fp16_fp16`'s arithmetic, over fp32 `add_fp32_fp32_fp32`'s. Out may be either operand. */
static __device__ inline void nn_base__vector__add_float_body(uint16_t* out_halves, float* out_floats,
                                                             const uint16_t* first_halves, const float* first_floats,
                                                             const uint16_t* second_halves, const float* second_floats,
                                                             uint64_t length, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const float sum = (first_halves != 0 ? nn__silicon__half_to_float(first_halves[i]) : first_floats[i])
                        + (second_halves != 0 ? nn__silicon__half_to_float(second_halves[i]) : second_floats[i]);
        if (out_halves != 0) {
            bool hit = false;
            out_halves[i] = nn__primitives__zzpackage_float_to_half(sum, &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        } else {
            out_floats[i] = sum;
        }
    }
}

/* ⭐ A SHORT CAUSAL CONVOLUTION'S STEP, A CHANNEL ITS OWN TAPS — a position's output from its input and the `count − 1`
 *   inputs before it: `o[c] = scale · (x[c] + Σ tap[lag][c] · x_lag[c])`, `x_0` this position's and `x_lag` the one
 *   `lag` positions back. `w` is the taps, a row a lag, this position's first; `s` the inputs before this one, a row a
 *   lag, the newest first — and the step slides it: this input in, the oldest out.
 *   With `group` not zero a run of `group` channels — an attention's head — has taps of its own for this position as
 *   well, `made`'s `count` halves a run, and they join the layer's: `tap[lag][c] + made[(c / group)·count + lag]`.
 *   With `group` zero `made` is not read.
 * ⛳ A LANE PER CHANNEL, as `nn__deltanet__conv_step`: a channel's column of the inputs is read and slid inside one lane,
 *   and no other lane touches it. `o` and `x` are not `s`.
 * The sum is kept in floats and rounded to a half once. `MEASURED` on the MI50 (node03): the same step as twelve of
 * nn's words — four products, three sums, the input added, the scale, three copies — was twelve kernels of 2 to 3 µs
 * (▶ measurements/2026-11-24_nn207_inkling2_rates_node03.md). */
static __device__ inline void nn_base__convolution__step_body(uint16_t* out, uint16_t* window, const uint16_t* weight, const uint16_t* made,
                                                               const uint16_t* values, uint64_t width, uint64_t count, uint64_t group,
                                                               float scale, unsigned int* overflowed) {
    for (uint64_t c = nn__kernels__zzprivate_first(); c < width; c += nn__kernels__zzprivate_stride()) {
        const uint64_t run = group != 0ull ? (c / group) * count : 0ull;
        const float xc = nn__silicon__half_to_float(values[c]);
        float tap = nn__silicon__half_to_float(weight[c]);
        if (group != 0ull) tap += nn__silicon__half_to_float(made[run]);
        float sum = nn_base__float__multiply(tap, xc);                    /* one chain in the lags' order */
        for (uint64_t lag = 1ull; lag < count; ++lag) {
            tap = nn__silicon__half_to_float(weight[lag * width + c]);
            if (group != 0ull) tap += nn__silicon__half_to_float(made[run + lag]);
            sum = nn_base__float__multiply_add(tap, nn__silicon__half_to_float(window[(lag - 1ull) * width + c]), sum);
        }
        bool hit = false;
        out[c] = nn__primitives__zzpackage_float_to_half((sum + xc) * scale, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        for (uint64_t lag = count - 1ull; lag > 1ull; --lag) window[(lag - 1ull) * width + c] = window[(lag - 2ull) * width + c];
        if (count > 1ull) window[c] = values[c];
    }
}

/* ⭐ …AND ITS OUTPUT ADDED TO A VECTOR, IN THE SAME LAUNCH — `nn__convolution__step` into `o`, then `sum[c] = add[c] + o[c]` as
 *   `nn__vector__add_fp16_fp16_fp16` takes it: the step rounded to a half, the two halves added in floats and rounded once. What a layer does
 *   with a residual: the convolution's output kept, the stream it joins made. With `add` zero `sum` is the step's output
 *   itself. `sum` is none of `o`, `s` and `x`; it may be `add`. */
static __device__ inline void nn_base__convolution__step_add_body(uint16_t* o, uint16_t* sum, uint16_t* window, const uint16_t* weight, const uint16_t* made,
                                                                   const uint16_t* values, const uint16_t* add, uint64_t width, uint64_t count,
                                                                   uint64_t group, float scale, unsigned int* overflowed) {
    for (uint64_t c = nn__kernels__zzprivate_first(); c < width; c += nn__kernels__zzprivate_stride()) {
        const uint64_t run = group != 0ull ? (c / group) * count : 0ull;
        const float xc = nn__silicon__half_to_float(values[c]);
        float tap = nn__silicon__half_to_float(weight[c]);
        if (group != 0ull) tap += nn__silicon__half_to_float(made[run]);
        float total = tap * xc;
        for (uint64_t lag = 1ull; lag < count; ++lag) {
            tap = nn__silicon__half_to_float(weight[lag * width + c]);
            if (group != 0ull) tap += nn__silicon__half_to_float(made[run + lag]);
            total += tap * nn__silicon__half_to_float(window[(lag - 1ull) * width + c]);
        }
        bool hit = false;
        const uint16_t out = nn__primitives__zzpackage_float_to_half((total + xc) * scale, &hit);
        o[c] = out;
        if (add != 0) sum[c] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(add[c]) + nn__silicon__half_to_float(out), &hit);
        else sum[c] = out;
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        for (uint64_t lag = count - 1ull; lag > 1ull; --lag) window[(lag - 1ull) * width + c] = window[(lag - 2ull) * width + c];
        if (count > 1ull) window[c] = values[c];
    }
}

/* ⭐ …OVER A CHUNK'S POSITIONS IN ONE LAUNCH — `n` steps in order, position `p`'s input from `x + p·width`, its output to
 *   `o + p·width` and, where `sum` is not zero, `sum + p·width` as `nn__convolution__step_add` makes it (`add + p·width`
 *   added, or none where `add` is zero); its made taps, with `group` not zero, from `made + p·made_stride`. A lane per
 *   channel slides that channel's inputs through every position in turn, as the one-position door's lane does a
 *   position, so each position's output is that door's, bit for bit, and `s` is left as the `n` steps leave it.
 *   `o`, `sum` and `x` are not `s`. */
static __device__ inline void nn_base__convolution__step_rows_body(uint16_t* o, uint16_t* sum, uint16_t* window, const uint16_t* weight, const uint16_t* made,
                                                                const uint16_t* values, const uint16_t* add, uint64_t width, uint64_t count,
                                                                uint64_t group, float scale, uint64_t length, uint64_t made_stride,
                                                                unsigned int* overflowed) {
    for (uint64_t c = nn__kernels__zzprivate_first(); c < width; c += nn__kernels__zzprivate_stride()) {
        const uint64_t run = group != 0ull ? (c / group) * count : 0ull;
        for (uint64_t p = 0ull; p < length; ++p) {
            const uint64_t at = p * width + c;
            const uint16_t* mp = made + (group != 0ull ? p * made_stride : 0ull);
            const float xc = nn__silicon__half_to_float(values[at]);
            float tap = nn__silicon__half_to_float(weight[c]);
            if (group != 0ull) tap += nn__silicon__half_to_float(mp[run]);
            float total = tap * xc;
            for (uint64_t lag = 1ull; lag < count; ++lag) {
                tap = nn__silicon__half_to_float(weight[lag * width + c]);
                if (group != 0ull) tap += nn__silicon__half_to_float(mp[run + lag]);
                total += tap * nn__silicon__half_to_float(window[(lag - 1ull) * width + c]);
            }
            bool hit = false;
            const uint16_t out = nn__primitives__zzpackage_float_to_half((total + xc) * scale, &hit);
            o[at] = out;
            if (sum != 0) {
                if (add != 0) sum[at] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(add[at]) + nn__silicon__half_to_float(out), &hit);
                else sum[at] = out;
            }
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
            for (uint64_t lag = count - 1ull; lag > 1ull; --lag) window[(lag - 1ull) * width + c] = window[(lag - 2ull) * width + c];
            if (count > 1ull) window[c] = values[at];
        }
    }
}

/* ⭐ A GATE BETWEEN TWO VECTORS, EACH SIDE ITS OWN TANH: `o[i] = (1 − tanh(forget[i]))·x[i] + tanh(gain[i])·y[i]` — how a
 *   model lets a message into a state: what it forgets of the state, what it takes of the message. tanh as
 *   `nn__vector__tanh` has it; the sum kept in floats and rounded to a half once. `o` may be `x` or `y`. */
static __device__ inline void nn_base__vector__gate_tanh_body(uint16_t* out, const uint16_t* first, const uint16_t* second, const uint16_t* forget,
                                                               const uint16_t* gain, uint64_t length, unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const float f = 1.0f - 2.0f / (nn__silicon__expf(2.0f * nn__silicon__half_to_float(forget[i])) + 1.0f);
        const float g = 1.0f - 2.0f / (nn__silicon__expf(2.0f * nn__silicon__half_to_float(gain[i])) + 1.0f);
        bool hit = false;
        out[i] = nn__primitives__zzpackage_float_to_half((1.0f - f) * nn__silicon__half_to_float(first[i]) + g * nn__silicon__half_to_float(second[i]), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ A FEW QUERIES OVER A FEW STATES, EACH AS WIDE AS THE MODEL, IN ONE LAUNCH — a learned query's mix: query `h`'s
 *   scores over `rows` states of `width` halves and — `with_current` 1 — one more, `current` normed with no weight
 *   (as `rmsnorm` norms, rounded to a half as a stored state is); the scores over √width, their softmax, and the states
 *   weighed by it into `o`, a row a query.
 * ⛳ ONE LAUNCH WHERE `nn__vector__attention_scores` AND `nn__vector__attention_mix` ARE TWO, because here the weights fit a lane's registers:
 *   at most `NN__ATTENTION__STATES_MAX` states, their sums folded together, so every lane of a block holds the whole
 *   softmax and needs no other lane's writes. A lane sums its own slice of the width, a block a query.
 * `MEASURED` on the MI50 (node03) at four states and the current one of 2,304: the norm, the scores and the mix as
 * three launches 7 + 28 + 15 µs (▶ measurements/2026-11-24_nn207_inkling2_rates_node03.md). `o` is none of the others. */
#define NN__ATTENTION__STATES_MAX 8u
/* A query's weights over its states (1a): each stored state's dot with the query, and the current state's — its half
 *   as the norm rounds it, `half(current · gain)` — each over the width in nn's order; and the gain, the current's
 *   sum of squares in nn's order. */
static __device__ inline float nn__attention__zzprivate_states_gain(const uint16_t* current, uint64_t width, float epsilon) {
    return 1.0f / nn__silicon__sqrtf(nn__reduce__zzpackage_partials(current, 0, 1ull, 0, 0, 0ull, true, width) / (float)width + epsilon);
}
static __device__ inline void nn__attention__zzprivate_states_weights(float* weight, const uint16_t* qh, const uint16_t* states,
                                                                      const uint16_t* current, uint32_t stored, uint64_t with_current,
                                                                      float gain, uint64_t width) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    for (uint32_t t = 0u; t < stored; ++t)
        weight[t] = nn__reduce__zzpackage_partials(qh, 0, 1ull, states + t * width, 0, 1ull, false, width);
    if (with_current == 0ull) return;
    nn__reduce__partials dots;                                            /* 1a: halves both, two a unit */
    nn__reduce__zzpackage_open(&dots);
    for (uint64_t p = lane; p < NN__REDUCE__PARTIALS; p += lanes)
        for (uint64_t first = p * 2ull; first < width; first += NN__REDUCE__PARTIALS * 2ull)
            for (uint64_t e = first; e < first + 2ull && e < width; ++e) {
                bool hit = false;
                nn__reduce__zzpackage_take(nn__silicon__half_to_float(qh[e]), nn__silicon__half_to_float(
                           nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(current[e]) * gain, &hit)), e, width, 2ull, true, &dots);
            }
    weight[stored] = nn__reduce__zzpackage_close(&dots);
}
static __device__ inline void nn_base__vector__attention_states_body(uint16_t* out, const uint16_t* query, const uint16_t* states, const uint16_t* current,
                                                               uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current,
                                                               float epsilon, unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint32_t stored = (uint32_t)rows, count = stored + (with_current != 0ull ? 1u : 0u);
    const float gain = with_current != 0ull ? nn__attention__zzprivate_states_gain(current, width, epsilon) : 0.0f;
    const float scale = 1.0f / nn__silicon__sqrtf((float)width);
    for (uint64_t h = nn__silicon__block(); h < queries; h += nn__silicon__blocks()) {
        const uint16_t* qh = query + h * width;
        float weight[NN__ATTENTION__STATES_MAX];
        nn__attention__zzprivate_states_weights(weight, qh, states, current, stored, with_current, gain, width);
        float top = -NN__KERNELS__INFINITY, total = 0.0f;
        for (uint32_t t = 0u; t < count; ++t) {
            weight[t] *= scale;
            if (weight[t] > top) top = weight[t];
        }
        for (uint32_t t = 0u; t < count; ++t) {
            weight[t] = nn__silicon__expf(weight[t] - top);
            total += weight[t];
        }
        for (uint64_t e = lane; e < width; e += lanes) {
            float sum = 0.0f;
            for (uint32_t t = 0u; t < stored; ++t) sum = nn_base__float__multiply_add(weight[t], nn__silicon__half_to_float(states[t * width + e]), sum);
            bool hit = false;
            if (with_current != 0ull)
                sum = nn_base__float__multiply_add(weight[stored], nn__silicon__half_to_float(
                    nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(current[e]) * gain, &hit)), sum);
            hit = false;
            out[h * width + e] = nn__primitives__zzpackage_float_to_half(sum / total, &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
}

/* ⭐ …OVER A CHUNK'S POSITIONS IN ONE LAUNCH — `nn__vector__attention_states` for each of `n` positions: position `p`'s states from
 *   `states + p·states_stride`, its current from `current + p·current_stride`, its answers from `o + p·o_stride`, the
 *   queries every position's. A block a position's query, each as the one-position door's block makes it, so a row is
 *   that door's for its position, bit for bit, where a family answers both with these bodies. A prompt read as rows:
 *   each position mixes its own block states. */
static __device__ inline void nn_base__matrix__attention_states_body(uint16_t* out, const uint16_t* query, const uint16_t* states,
                                                                    const uint16_t* current, uint64_t queries, uint64_t width, uint64_t rows,
                                                                    uint64_t with_current, float epsilon, uint64_t length, uint64_t states_stride,
                                                                    uint64_t current_stride, uint64_t o_stride, unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint32_t stored = (uint32_t)rows, count = stored + (with_current != 0ull ? 1u : 0u), each = (uint32_t)queries;
    const float scale = 1.0f / nn__silicon__sqrtf((float)width);
    for (uint64_t b = nn__silicon__block(); b < length * queries; b += nn__silicon__blocks()) {
        const uint32_t p = (uint32_t)b / each, h = (uint32_t)b - p * each;
        const uint16_t* sp = states + (uint64_t)p * states_stride;
        const uint16_t* cp = current + (uint64_t)p * current_stride;
        uint16_t* op = out + (uint64_t)p * o_stride + (uint64_t)h * width;
        const float gain = with_current != 0ull ? nn__attention__zzprivate_states_gain(cp, width, epsilon) : 0.0f;
        const uint16_t* qh = query + (uint64_t)h * width;
        float weight[NN__ATTENTION__STATES_MAX];
        nn__attention__zzprivate_states_weights(weight, qh, sp, cp, stored, with_current, gain, width);
        float top = -NN__KERNELS__INFINITY, total = 0.0f;
        for (uint32_t t = 0u; t < count; ++t) {
            weight[t] *= scale;
            if (weight[t] > top) top = weight[t];
        }
        for (uint32_t t = 0u; t < count; ++t) {
            weight[t] = nn__silicon__expf(weight[t] - top);
            total += weight[t];
        }
        for (uint64_t e = lane; e < width; e += lanes) {
            float sum = 0.0f;
            for (uint32_t t = 0u; t < stored; ++t) sum = nn_base__float__multiply_add(weight[t], nn__silicon__half_to_float(sp[t * width + e]), sum);
            bool hit = false;
            if (with_current != 0ull)
                sum = nn_base__float__multiply_add(weight[stored], nn__silicon__half_to_float(
                    nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(cp[e]) * gain, &hit)), sum);
            hit = false;
            op[e] = nn__primitives__zzpackage_float_to_half(sum / total, &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
}

/* ⭐ ROWS SCALED, HELD TO A LENGTH AND TIMES A FACTOR, IN ONE LAUNCH — Inkling 2's query and its bias state, a row a
 *   head: each of `rows` rows of `n` halves multiplied element by element by `scale` (as long as all the rows) and rounded
 *   as `nn__vector__pointwise_multiply_fp16_fp16_fp16` rounds; the row held to a length as `nn__matrix__l2_clip` holds it — the same lanes' sums, the
 *   same fold — and rounded; then times `factor` as `nn__vector__scale_fp16_fp16` multiplies, and rounded. So `o` is, to the bit, the three
 *   doors one after the other on a family whose bodies they are, in one launch where they were three; a factor of one
 *   leaves the clipped row as it is. A row's sum is whole before its first write, and a lane writes only what it read, so
 *   `o` may be `x`. */
static __device__ inline void nn_base__matrix__pointwise_multiply_l2_clip_scale_body(uint16_t* out, const uint16_t* values, const uint16_t* scale, uint64_t rows,
                                                                   uint64_t length, float limit, float factor, unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const uint16_t* xr = values + r * length;
        const uint16_t* sr = scale + r * length;
        nn__reduce__partials squares;                                     /* 1a: halves, two a unit */
        nn__reduce__zzpackage_open(&squares);
        for (uint64_t p = lane; p < NN__REDUCE__PARTIALS; p += lanes)
            for (uint64_t first = p * 2ull; first < length; first += NN__REDUCE__PARTIALS * 2ull)
                for (uint64_t i = first; i < first + 2ull && i < length; ++i) {
                    bool hit = false;
                    const float v = nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(
                                        nn__silicon__half_to_float(xr[i]) * nn__silicon__half_to_float(sr[i]), &hit));
                    nn__reduce__zzpackage_take(v, v, i, length, 2ull, true, &squares);
                }
        const float total = nn__reduce__zzpackage_close(&squares);
        const float ratio = limit / (nn__silicon__sqrtf(total) + 1e-6f);
        const float clip = ratio < 1.0f ? ratio : 1.0f;
        for (uint64_t i = lane; i < length; i += lanes) {
            bool hit = false;
            const uint16_t scaled = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(xr[i]) * nn__silicon__half_to_float(sr[i]), &hit);
            const uint16_t clipped = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(scaled) * clip, &hit);
            out[r * length + i] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(clipped) * factor, &hit);
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
        }
    }
}

/* ⭐ A VECTOR GATED BY THE SIGMOID OF ANOTHER — `o = x · σ(gate)`, Inkling 2's attention answer through its output gate:
 *   σ as `sigmoid` takes it and rounded to a half, then the product as `nn__vector__pointwise_multiply_fp16_fp16_fp16` rounds it — the two doors'
 *   bits in one launch. `o` may be `x` or `gate`. */
static __device__ inline void nn_base__vector__gate_sigmoid_body(uint16_t* out, const uint16_t* values, const uint16_t* gate, uint64_t length,
                                                                  unsigned int* overflowed) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) {
        const float v = nn__silicon__half_to_float(gate[i]);
        bool hit = false;
        const uint16_t g = nn__primitives__zzpackage_float_to_half(1.0f / (1.0f + nn__silicon__expf(-v)), &hit);
        out[i] = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(values[i]) * nn__silicon__half_to_float(g), &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* ⭐ THE ROW SOFTMAX WITH A SINK OF THE SCORES PLUS A BIAS — `nn__vector__attention_softmax_sink` over `p + bias`, each sum a float as
 *   `nn__vector__add_fp32_fp32_fp32` takes it and left in `p` as that door leaves it: Inkling 2's scores and its position's bias, two
 *   launches as one, their bits. `bias` is laid as `p` is, a row `length` apart. */
static __device__ inline void nn_base__vector__attention_softmax_sink_bias_body(float* scores, const float* bias, const uint16_t* sink, uint64_t rows,
                                                                          uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        float* ph = scores + r * length;
        const float* bh = bias + r * length;
        const float sk = nn__silicon__half_to_float(sink[r]);
        float top = sk;
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) {
            ph[t] = ph[t] + bh[t];
            if (ph[t] > top) top = ph[t];
        }
        top = nn__silicon__lanes_max(top);
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] = nn__silicon__expf(ph[t] - top);
        const float inv = 1.0f / (nn__attention__zzprivate_chunks_sum(ph, length) + nn__silicon__expf(sk - top));
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] *= inv;
    }
}

/* ⭐⭐ INKLING 2'S ATTENTION OVER A CHUNK — A WINDOW A ROW. Row `u` of `rows` reads `len0 + u·step` key rows from
 *   `k + u·k_row` (a key row `kv_heads · head_dim` halves), the last of them its own position: the cache itself where it
 *   is laid a row a position, or a chunk's keys after the window before them, each row's window then one row further on.
 *   Its position's bias is the table laid a row a distance, the furthest first, whose row `last` is distance 0 — key
 *   `t`'s at row `last − (length − 1 − t)`. Three doors, each the one-position door's work a row:
 *   `nn__matrix__attention_window_scores` the query heads' scores and the bias state's (`rank` halves a head), each over the root of
 *   its width, added as floats — `nn__vector__attention_score` twice and the add of `nn__vector__attention_softmax_sink_bias`;
 *   `nn__matrix__attention_window_softmax` the softmax with the sink, a head's own; `nn__matrix__attention_window_mix` the values weighed.
 *   Row `u`'s scores at `p + u·p_row`, a query head's `length` apart; its queries and its bias states rows of their
 *   heads, one after another. The items are counted in 32 bits. */
static __device__ inline void nn_base__matrix__attention_window_scores_body(float* scores, uint64_t p_row, const uint16_t* query, const uint16_t* keys,
                                                                      uint64_t k_row, const uint16_t* bq, const uint16_t* table, uint64_t last,
                                                                      uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads,
                                                                      uint64_t head_dimension, uint64_t rank, uint64_t rows) {
    const uint32_t group = (uint32_t)(query_heads / key_value_heads), most = (uint32_t)(len0 + (rows - 1ull) * step);
    const uint32_t tiles = (most + NN__ATTENTION__GROUP_SPAN - 1u) / NN__ATTENTION__GROUP_SPAN, per = (uint32_t)key_value_heads * tiles * group;
    const uint64_t row = key_value_heads * head_dimension, q_row = query_heads * head_dimension, bq_row = query_heads * rank;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension), bias_scale = 1.0f / nn__silicon__sqrtf((float)rank);
    for (uint64_t it = nn__kernels__zzprivate_first(); it < rows * per; it += nn__kernels__zzprivate_stride()) {
        const uint32_t u = (uint32_t)it / per, rem = (uint32_t)it - u * per;
        const uint64_t length = len0 + (uint64_t)u * step;
        const uint32_t hg = rem % group, rest = rem / group, tile = rest % tiles, g = rest / tiles;
        const uint64_t h = (uint64_t)g * group + hg, t0 = (uint64_t)tile * NN__ATTENTION__GROUP_SPAN;
        if (t0 >= length) continue;
        float dot[NN__ATTENTION__GROUP_SPAN], bias[NN__ATTENTION__GROUP_SPAN];
        const uint64_t span = length - t0 < NN__ATTENTION__GROUP_SPAN ? length - t0 : NN__ATTENTION__GROUP_SPAN;
        nn__attention__zzprivate_dots(dot, query + u * q_row + h * head_dimension, keys + u * k_row + (uint64_t)g * head_dimension, row, head_dimension, t0, span);
        nn__attention__zzprivate_dots(bias, bq + u * bq_row + h * rank, table + (last - (length - 1ull)) * rank, rank, rank, t0, span);
        for (uint64_t j = 0ull; j < span; ++j) scores[u * p_row + h * length + t0 + j] = dot[j] * scale + bias[j] * bias_scale;
    }
}

/* …each row's heads' softmax over its window with the sink — `nn__vector__attention_softmax_sink`, head `h` of row `u` its own sink,
 *   `sink + u·sink_row + h`. A block a (row, head). */
static __device__ inline void nn_base__matrix__attention_window_softmax_body(float* scores, uint64_t p_row, const uint16_t* sink, uint64_t sink_row,
                                                                       uint64_t len0, uint64_t step, uint64_t heads, uint64_t rows) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    for (uint64_t b = nn__silicon__block(); b < rows * heads; b += nn__silicon__blocks()) {
        const uint32_t u = (uint32_t)b / (uint32_t)heads, h = (uint32_t)b - u * (uint32_t)heads;
        const uint64_t length = len0 + (uint64_t)u * step;
        float* ph = scores + u * p_row + h * length;
        const float sk = nn__silicon__half_to_float(sink[u * sink_row + h]);
        float top = sk;
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) if (ph[t] > top) top = ph[t];
        top = nn__silicon__lanes_max(top);
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] = nn__silicon__expf(ph[t] - top);
        const float inv = 1.0f / (nn__attention__zzprivate_chunks_sum(ph, length) + nn__silicon__expf(sk - top));
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] *= inv;
    }
}

/* …and each row's values weighed: row `u`'s window of value rows at `v + u·v_row`, its heads' answers at `o + u·o_row` —
 *   `nn__vector__attention_mix`, a block a (row, query head). */
static __device__ inline void nn_base__matrix__attention_window_mix_body(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row,
                                                                   const uint16_t* values, uint64_t v_row, uint64_t len0, uint64_t step,
                                                                   uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t rows,
                                                                   unsigned int* overflowed) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    for (uint64_t b = nn__silicon__block(); b < rows * query_heads; b += nn__silicon__blocks()) {
        const uint32_t u = (uint32_t)b / (uint32_t)query_heads, h = (uint32_t)b - u * (uint32_t)query_heads;
        const uint64_t length = len0 + (uint64_t)u * step;
        nn__attention__zzprivate_mix_head(out + u * o_row + h * head_dimension, scores + u * p_row + h * length, values + u * v_row + (h / group) * head_dimension,
                                          row, head_dimension, length, overflowed);
    }
}

/* ⭐ A RESIDUAL FROM SCORES WITH A BIAS AND A SINK (Inkling 2's full layers in tiers — their hot window, where the position
 * bias is): `p`, a query head's `length` scores apart, each given its bias, then exponentiated against the head's largest
 * — the sink's among them — and their total, the sink's share in it, kept in the residual: `nn__vector__attention_weights`' pair for
 * `nn__vector__attention_residual_mix`, so a window with a bias and a sink merges with the tiers without one (`nn__vector__attention_merge`). The
 * positions below `first` take no bias — the first positions laid before the window, too far back for the bias to reach —
 * and `bias` holds a head's `length − first` scores, from `first` on. */
static __device__ inline void nn_base__vector__attention_residual_sink_bias_body(float* scores, float* residual, const float* bias, const uint16_t* sink,
                                                                            uint64_t query_heads, uint64_t head_dimension, uint64_t first,
                                                                            uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        float* ph = scores + h * length;
        const float* bh = bias + h * (length - first);
        const float sk = nn__silicon__half_to_float(sink[h]);
        float top = sk;
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) {
            if (t >= first) ph[t] += bh[t - first];
            if (ph[t] > top) top = ph[t];
        }
        top = nn__silicon__lanes_max(top);
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK) for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] = nn__silicon__expf(ph[t] - top);
        const float sum = nn__attention__zzprivate_chunks_sum(ph, length) + nn__silicon__expf(sk - top);
        if (lane == 0ull) {
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension)] = top;
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 1ull] = sum;
        }
    }
}

static __device__ inline void nn_base__vector__copy_body(uint16_t* out, const uint16_t* in, uint64_t length) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < length; i += nn__kernels__zzprivate_stride()) out[i] = in[i];
}

/* A run of `n` pairs as the GEMM doors read them, a row of `x` and a row of `out` each: pair `t` is
 * `(x_step · t + x_at, out_step · t + out_at)` — a chunk's rows into their own (`(t, t)`), a gate's answer and an up's side
 * by side (`(t, 2t)`, `(t, 2t + 1)`), a row's heads of one group (`(g·t + j, g·t + j)`), a run of positions from one place
 * into another. Written on the card, so a model's rows sites queue them like any launch: a copy from the host waits for
 * everything queued before it. */
static __device__ inline void nn_base__expert__pairs_rows_body(uint32_t* pairs, uint64_t length, uint64_t x_step, uint64_t x_at,
                                                                uint64_t out_step, uint64_t out_at) {
    for (uint64_t t = nn__kernels__zzprivate_first(); t < length; t += nn__kernels__zzprivate_stride()) {
        pairs[2u * t] = (uint32_t)(x_step * t + x_at);
        pairs[2u * t + 1u] = (uint32_t)(out_step * t + out_at);
    }
}

/* `rows` rows of `width` halves from `in` (`in_row` halves apart) to `out` (`out_row` apart) — a chunk's rows into the
 * rows of a wider record, in one launch. */
static __device__ inline void nn_base__matrix__copy_body(uint16_t* out, uint64_t out_row, const uint16_t* in,
                                                               uint64_t in_row, uint64_t width, uint64_t rows) {
    const uint64_t all = rows * width;
    for (uint64_t i = nn__kernels__zzprivate_first(); i < all; i += nn__kernels__zzprivate_stride()) {
        const uint64_t t = i / width, j = i - t * width;
        out[t * out_row + j] = in[t * in_row + j];
    }
}

/* ══ ⭐ A RANK-1 MASK — `W' = W + r·vᵀ`, APPLIED BESIDE THE MATRIX IT CHANGES ═══════════════════════════════
 *
 * A changed model kept as the one direction each of its matrices moved (an abliteration, ▶ `python/nn_rank1_mask.py`)
 * adds `r · (v · x)` to what `W · x` gave. Three steps, so that every caller keeps its own layout of picks and rows:
 * the dots, then either rounded onto rows of halves or spread onto an fp32 sum.
 * ⛳ `v` is kept rotated as the matrix's input is, so each dot is taken on the rotated input the verb already has. */

/* `s[j] = w_j · (v_j · x_j)`, a block a `j`: `x_j` is at `x + j · x_stride`, `v_j` is row `which[j]` of `v` (row 0 when
 * `which` is null), and `w_j` is the half `w[w_at[j]]` — `w[j · w_stride]` when `w_at` is null, 1 when `w` is. */
static __device__ inline void nn_base__vector__rank_1_dots_body(float* s, const uint16_t* vector, const uint32_t* element, const uint16_t* values,
                                                        const uint16_t* weight, const uint32_t* w_at, uint64_t length, uint64_t columns,
                                                        uint64_t x_stride, uint64_t w_stride) {
    for (uint64_t j = nn__silicon__block(); j < length; j += nn__silicon__blocks()) {
        const uint16_t* vj = vector + (element != 0 ? (uint64_t)element[j] : 0ull) * columns;
        const uint16_t* xj = values + j * x_stride;
        const float dot = nn__reduce__zzpackage_partials(vj, 0, 1ull, xj, 0, 1ull, false, columns);   /* 1a */
        if (nn__silicon__lane() == 0ull) {
            const float wj = weight == 0 ? 1.0f : nn__silicon__half_to_float(weight[w_at != 0 ? (uint64_t)w_at[j] : j * w_stride]);
            s[j] = wj * dot;
        }
    }
}

/* `out[t · out_stride + i] += r[i] · (s[t·per] + … + s[t·per + per - 1])` for `n` rows of `rows` halves, rounded once. */
static __device__ inline void nn_base__matrix__rank_1_add_body(uint16_t* out, const uint16_t* r, const float* s, uint64_t length, uint64_t per,
                                                       uint64_t rows, uint64_t out_stride, unsigned int* overflowed) {
    for (uint64_t e = nn__kernels__zzprivate_first(); e < length * rows; e += nn__kernels__zzprivate_stride()) {
        const uint64_t t = e / rows, i = e - t * rows;
        float st = 0.0f;
        for (uint64_t k = 0ull; k < per; ++k) st += s[t * per + k];
        uint16_t* o = out + t * out_stride + i;
        bool hit = false;
        *o = nn__primitives__zzpackage_float_to_half(nn__silicon__half_to_float(*o) + nn__silicon__half_to_float(r[i]) * st, &hit);
        if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* `acc[row_of[j · row_stride] · rows + i] += r[i] · s[j]` for every `j`, onto an fp32 sum. A lane an element, walking
 * the `j` in order, so two picks of one row never race and the sum's order is fixed. */
static __device__ inline void nn_base__matrix__rank_1_spread_body(float* acc, const uint16_t* r, const float* s, const uint32_t* row_of,
                                                          uint64_t length, uint64_t rows, uint64_t row_stride) {
    for (uint64_t i = nn__kernels__zzprivate_first(); i < rows; i += nn__kernels__zzprivate_stride()) {
        const float ri = nn__silicon__half_to_float(r[i]);
        for (uint64_t j = 0ull; j < length; ++j) acc[(uint64_t)row_of[j * row_stride] * rows + i] += ri * s[j];
    }
}


/* ══ ⭐⭐ THE FAST GEMM (NN-311) — `nn__matrix__matrix_multiply_fast_…`: A PRODUCT OF HALVES SUMMED IN fp32 IN THE HARDWARE'S ORDER ══
 * A matrix product whose every operand is a half and whose products are summed in fp32 in whatever order a family's
 *   hardware sums them — a matrix engine's (Intel's XMX, ▶ khronos_opencl1_base) or a lane's. Every product of two halves
 *   is exact in fp32 (11 bits by 11 into 24), so two answers differ only by their sums' orders.
 * ⛔ NOT nn's BYTES: this body is the door's reference — each sum one chain from +0 in the columns' order — and a family's
 *   answer is held to it within the bench's bound, not to the bit (▶ test/src_gemv_27b_bench.cpp's fast cases: the
 *   `K − 1` additions of a sum, each off by at most `2^-23` of the running sum's magnitude in any order, allowed twice
 *   that for an engine's own rounding, `K · 2^-22 · Σ|a · b|`, then one ulp of the half the answer is rounded to). A family
 *   answers it with a fixed tiling and no sum split over workers that race, so one call on one card gives the same bits
 *   every time. Nothing nn rules calls it: a model reaches it where a family's own arm sends a product there.
 *   · `…_fp16_fp16_fp16` — `out[i][j] = half(Σ_k a[i][k] · b[j][k])`: `a` is `rows` × `inner`, `b` is `columns` × `inner` (a
 *     linear layer's layout, each output row `a`'s row against every row of `b`), `out` is `rows` × `columns`.
 *   · `…_tq8_tqfp16_fp16`, `…_tq4_tqfp16_fp16` — the operands `nn__expert__rows` reads at 8 and 4 bits: `out[pair's out row][r]
 *     = half(s_r · Σ_c level(code[r][c]) · x[pair's x row][c])`, the level a half of TurboQuant's table and the row's scale
 *     `s_r` applied once after the sum, as the exact body applies it — the two differ only by the sum's order. A row past
 *     the codes or scales held writes nothing.
 *   · `nn__expert__rows_sum_fast_tq8`, `…_tq4` — the MoE's downs, `nn__expert__rows_sum`'s operands: `acc[pair's out row][r] =
 *     acc + (s_r · sum) · w[pair's x row]`, each step rounded. */
static __device__ inline void nn_base__matrix__matrix_multiply_fast_fp16_fp16_fp16_body(uint16_t* out, const uint16_t* a, const uint16_t* b,
                                                                                         uint64_t rows, uint64_t columns, uint64_t inner,
                                                                                         unsigned int* overflowed) {
    for (uint64_t e = nn__kernels__zzprivate_first(); e < rows * columns; e += nn__kernels__zzprivate_stride()) {
        const uint16_t* ai = a + (e / columns) * inner;
        const uint16_t* bj = b + (e % columns) * inner;
        float sum = 0.0f;
        for (uint64_t k = 0ull; k < inner; ++k)
            sum = nn_base__float__multiply_add(nn__silicon__half_to_float(ai[k]), nn__silicon__half_to_float(bj[k]), sum);
        out[e] = nn_base__half__from_float(sum, overflowed);
    }
}
/* The coded forms' one body, a width `D` of 4 or 8: each answer `s_r · Σ_c level(code[r][c]) · x[c]`, written as a half
 *   (`out`) or added onto the running fp32 sum with the pick's weight, `acc + (s_r · sum) · w`, each step rounded (`acc`, the
 *   MoE's downs — a call's pairs naming distinct out rows, as `nn__expert__rows_sum`'s). */
static __device__ inline void nn__matrix__zzprivate_fast_codes(const uint32_t D, uint16_t* out, float* acc, const uint8_t* weights, uint64_t weights_room,
                                                               const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                               const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows,
                                                               uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(D, columns);
    const uint64_t rows_held = row_bytes == 0ull ? 0ull : weights_room / row_bytes, held = rows_held < scales_room / 2ull ? rows_held : scales_room / 2ull;
    const uint16_t* levels = nn_base__turboquant__levels(D);
    const uint32_t mask = (1u << D) - 1u;
    for (uint64_t e = nn__kernels__zzprivate_first(); e < count * out_rows; e += nn__kernels__zzprivate_stride()) {
        const uint64_t j = e / out_rows, r = e % out_rows;
        if (r >= held) continue;
        const uint8_t* code = weights + r * row_bytes;
        const uint16_t* x = values + (uint64_t)rows[2ull * j] * columns;
        float sum = 0.0f;
        for (uint64_t c = 0ull; c < columns; ++c) {
            const uint32_t k = ((uint32_t)code[(c * D) / 8ull] >> (uint32_t)((c * D) % 8ull)) & mask;
            sum = nn_base__float__multiply_add(nn__silicon__half_to_float(levels[k]), nn__silicon__half_to_float(x[c]), sum);
        }
        const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
        const uint64_t at = (uint64_t)rows[2ull * j + 1ull] * out_rows + r;
        if (out) out[at] = nn_base__half__from_float(nn_base__float__multiply(sum, scale), overflowed);
        else acc[at] = nn_base__float__add(acc[at], nn_base__float__multiply(nn_base__float__multiply(sum, scale), nn__silicon__half_to_float(weight[rows[2ull * j]])));
    }
}
static __device__ inline void nn_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16_body(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                         const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                                         const uint32_t* rows, uint64_t count, uint64_t out_rows,
                                                                                         uint64_t columns, unsigned int* overflowed) {
    nn__matrix__zzprivate_fast_codes(8u, out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, overflowed);
}
static __device__ inline void nn_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16_body(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                         const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                                         const uint32_t* rows, uint64_t count, uint64_t out_rows,
                                                                                         uint64_t columns, unsigned int* overflowed) {
    nn__matrix__zzprivate_fast_codes(4u, out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, overflowed);
}
static __device__ inline void nn_base__expert__rows_sum_fast_tq8_body(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                       uint64_t scales_room, const uint16_t* values, const uint32_t* rows,
                                                                       const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t columns) {
    nn__matrix__zzprivate_fast_codes(8u, 0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, 0);
}
static __device__ inline void nn_base__expert__rows_sum_fast_tq4_body(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                       uint64_t scales_room, const uint16_t* values, const uint32_t* rows,
                                                                       const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t columns) {
    nn__matrix__zzprivate_fast_codes(4u, 0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, 0);
}

/* ══ ⭐⭐ fastGEMMint8 (NN-314) — `nn__matrix__matrix_multiply_fast_int8_…`: tqint8 × tqint8, AN EXACT INTEGER SUM ══
 * ⚖ 2026-12-21 the user: *"if we do an int8 product now it becomes a tqint8 x tqint8"*; the architect: each operand carries its
 *   own dequantisation scale, and the epilogue is `(s_b · s_a) · sum` (src/docs/design/nn_six_products_contracts.md).
 *   x        a pair's vector in tqint8: its largest magnitude `m` (a half's, infinities and NaNs not a scale), `s_a = m / 127`
 *            in fp32, each value `x · (127 / m)` rounded half away from zero (▶ `nn_base__expert__int8_vector_quantise`); a
 *            vector of zeros has scale 0 and zeros.
 *   weights  the codes' int8 levels, `nn__turboquant__zzprivate_gaussian_i8` (tq8's staged once, tq4's expanded where a tile
 *            brings them on chip: the same numbers either way), and the row's own scale `s_b = s_r / 127` in fp32.
 *   a sum    `Σ_c q[c] · level[c]`, one int32, exact in any order (|q · level| ≤ 16,129: 133,143 columns under 2^31).
 *   the answer  `half((s_b · s_a) · (float) sum)`, each product rounded by itself; the downs' form adds it onto the running
 *            fp32 sum with the pick's weight, `acc + answer · w`, each step rounded, as the fast float downs do.
 * Every family that answers these gives this body's bytes: the integers are exact, the float steps one fixed order.
 * Nothing nn rules calls them: a model reaches them where a family's own arm sends a product there. */
static __device__ inline float nn_base__matrix__fast_int8_scale(uint32_t largest) {
    return nn__silicon__half_to_float((uint16_t)largest) / 127.0f;
}
/* A tq row's scale as int8's `s_b`: its half's float over 127, once a row (where the levels are staged, or here) */
static __device__ inline float nn_base__matrix__fast_int8_row_scale(uint16_t row_scale) {
    return nn__silicon__half_to_float(row_scale) / 127.0f;
}
static __device__ inline float nn_base__matrix__fast_int8_answer(int32_t sum, float row_scale, float vector_scale) {
    return nn_base__float__multiply(nn_base__float__multiply(row_scale, vector_scale), (float)sum);
}
static __device__ inline void nn__matrix__zzprivate_fast_int8(const uint32_t D, uint16_t* out, float* acc, const uint8_t* weights, uint64_t weights_room,
                                                              const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                              const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows,
                                                              uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(D, columns);
    const uint64_t rows_held = row_bytes == 0ull ? 0ull : weights_room / row_bytes, held = rows_held < scales_room / 2ull ? rows_held : scales_room / 2ull;
    const int8_t* levels = nn_base__turboquant__levels_int8(D);
    const uint32_t mask = (1u << D) - 1u;
    for (uint64_t e = nn__kernels__zzprivate_first(); e < count * out_rows; e += nn__kernels__zzprivate_stride()) {
        const uint64_t j = e / out_rows, r = e % out_rows;
        if (r >= held) continue;
        const uint8_t* code = weights + r * row_bytes;
        const uint16_t* x = values + (uint64_t)rows[2ull * j] * columns;
        uint32_t largest = 0u;
        for (uint64_t c = 0ull; c < columns; ++c) {
            const uint32_t m = (uint32_t)x[c] & 0x7FFFu;
            if (m > largest && m < 0x7C00u) largest = m;
        }
        const float inverse = nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(largest));
        int32_t sum = 0;
        for (uint64_t c = 0ull; c < columns; ++c) {
            const uint32_t k = ((uint32_t)code[(c * D) / 8ull] >> (uint32_t)((c * D) % 8ull)) & mask;
            sum += nn_base__expert__int8_vector_quantise(x[c], inverse) * (int32_t)levels[k];
        }
        const float row_scale = nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
        const float answer = nn_base__matrix__fast_int8_answer(sum, row_scale, nn_base__matrix__fast_int8_scale(largest));
        const uint64_t at = (uint64_t)rows[2ull * j + 1ull] * out_rows + r;
        if (out) out[at] = nn_base__half__from_float(answer, overflowed);
        else acc[at] = nn_base__float__add(acc[at], nn_base__float__multiply(answer, nn__silicon__half_to_float(weight[rows[2ull * j]])));
    }
}
static __device__ inline void nn_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16_body(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                              const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                                              const uint32_t* rows, uint64_t count, uint64_t out_rows,
                                                                                              uint64_t columns, unsigned int* overflowed) {
    nn__matrix__zzprivate_fast_int8(8u, out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, overflowed);
}
static __device__ inline void nn_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16_body(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                              const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                                              const uint32_t* rows, uint64_t count, uint64_t out_rows,
                                                                                              uint64_t columns, unsigned int* overflowed) {
    nn__matrix__zzprivate_fast_int8(4u, out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, overflowed);
}
static __device__ inline void nn_base__expert__rows_sum_fast_int8_tq8_body(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                            uint64_t scales_room, const uint16_t* values, const uint32_t* rows,
                                                                            const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t columns) {
    nn__matrix__zzprivate_fast_int8(8u, 0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, 0);
}
static __device__ inline void nn_base__expert__rows_sum_fast_int8_tq4_body(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                            uint64_t scales_room, const uint16_t* values, const uint32_t* rows,
                                                                            const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t columns) {
    nn__matrix__zzprivate_fast_int8(4u, 0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, 0);
}

/* ══ ⭐⭐ fastGEMVint8 (NN-314) — `nn__vector__matrix_multiply_vector_…_fast_int8_…`: fastGEMMint8 a vector at a time ══
 * The same arithmetic as fastGEMMint8 above, for one vector: x in tqint8 (one scale a vector, `s_a = m / 127`), each row's
 *   int8 levels and `s_b = s_r / 127`, one exact int32 a row, `(s_b · s_a) · sum`. The three forms are the float GEMVs', and take
 *   their operands:
 *   · `…_fast_int8_tq_tqfp16_fp16` — one matrix of `rows` × `columns` at width `bits` (4 or 8): `out[r] = half(answer)`;
 *   · `…_grouped_fast_int8_tq_tqfp16_fp16` — several matrices against the same vector, group `i`'s rows into `out + out_at[i]`;
 *   · `…_grouped_sum_fast_int8_tq_tqfp16_fp16` — several matrices of `rows` rows onto a residual with a weight each, as the exact
 *     door's steps: group `i` against its own vector `values + i · columns` (a routed layer's downs, an expert's activation
 *     each), quantised by its own largest; `sum = fma(answer_i, w[out_at[i]], sum)` in the groups' order from +0, then
 *     `out[r] = half(residual[r] + sum)`.
 * A group at another width writes nothing. Every family that answers them gives this body's bytes. */
static __device__ inline int32_t nn__vector__zzprivate_int8_row(const uint32_t D, const uint8_t* code, const uint16_t* x, float inverse, uint64_t columns) {
    const int8_t* levels = nn_base__turboquant__levels_int8(D);
    const uint32_t mask = (1u << D) - 1u;
    int32_t sum = 0;
    for (uint64_t c = 0ull; c < columns; ++c) {
        const uint32_t k = ((uint32_t)code[(c * D) / 8ull] >> (uint32_t)((c * D) % 8ull)) & mask;
        sum += nn_base__expert__int8_vector_quantise(x[c], inverse) * (int32_t)levels[k];
    }
    return sum;
}
static __device__ inline uint32_t nn__vector__zzprivate_int8_largest(const uint16_t* x, uint64_t columns) {
    uint32_t largest = 0u;
    for (uint64_t c = 0ull; c < columns; ++c) {
        const uint32_t m = (uint32_t)x[c] & 0x7FFFu;
        if (m > largest && m < 0x7C00u) largest = m;
    }
    return largest;
}
static __device__ inline float nn__vector__zzprivate_int8_answer(const uint32_t D, const uint8_t* codes, const uint8_t* scales, uint64_t r, const uint16_t* x,
                                                                 float inverse, float vector_scale, uint64_t columns) {
    const int32_t sum = nn__vector__zzprivate_int8_row(D, codes + r * nn__turboquant__row_bytes(D, columns), x, inverse, columns);
    const float row_scale = nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
    return nn_base__matrix__fast_int8_answer(sum, row_scale, vector_scale);
}
static __device__ inline void nn_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16_body(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                                    const uint8_t* scales, uint64_t scales_room,
                                                                                                    const uint16_t* values, uint64_t bits, uint64_t rows,
                                                                                                    uint64_t columns, unsigned int* overflowed) {
    if (bits != 4ull && bits != 8ull) return;
    const uint64_t row_bytes = nn__turboquant__row_bytes(bits, columns);
    const uint64_t rows_held = row_bytes == 0ull ? 0ull : weights_room / row_bytes, held = rows_held < scales_room / 2ull ? rows_held : scales_room / 2ull;
    const uint32_t largest = nn__vector__zzprivate_int8_largest(values, columns);
    const float inverse = nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(largest)), sa = nn_base__matrix__fast_int8_scale(largest);
    for (uint64_t r = nn__kernels__zzprivate_first(); r < rows && r < held; r += nn__kernels__zzprivate_stride())
        out[r] = nn_base__half__from_float(nn__vector__zzprivate_int8_answer(bits == 8ull ? 8u : 4u, weights, scales, r, values, inverse, sa, columns), overflowed);
}
static __device__ inline void nn_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16_body(uint16_t* out, nn__matrix_groups gate,
                                                                                                            const uint16_t* values, uint64_t columns,
                                                                                                            unsigned int* overflowed) {
    const uint32_t largest = nn__vector__zzprivate_int8_largest(values, columns);
    const float inverse = nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(largest)), sa = nn_base__matrix__fast_int8_scale(largest);
    for (uint64_t i = 0ull; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
        if (gate.d[i] != 4ull && gate.d[i] != 8ull) continue;
        for (uint64_t r = nn__kernels__zzprivate_first(); r < gate.rows[i]; r += nn__kernels__zzprivate_stride())
            out[gate.out_at[i] + r] = nn_base__half__from_float(
                nn__vector__zzprivate_int8_answer(gate.d[i] == 8ull ? 8u : 4u, (const uint8_t*)(uintptr_t)gate.codes[i], (const uint8_t*)(uintptr_t)gate.luts[i],
                                                  r, values, inverse, sa, columns), overflowed);
    }
}
static __device__ inline void nn_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16_body(uint16_t* out, nn__matrix_groups gate,
                                                                                                                const uint16_t* values, const uint16_t* weight,
                                                                                                                const uint16_t* residual, uint64_t rows,
                                                                                                                uint64_t columns, unsigned int* overflowed) {
    float inverse[NN__MATRIX_GROUPS__MAX], sa[NN__MATRIX_GROUPS__MAX];
    for (uint64_t i = 0ull; i < NN__MATRIX_GROUPS__MAX; ++i) {
        const uint32_t largest = i < gate.count ? nn__vector__zzprivate_int8_largest(values + i * columns, columns) : 0u;
        inverse[i] = nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(largest));
        sa[i] = nn_base__matrix__fast_int8_scale(largest);
    }
    for (uint64_t r = nn__kernels__zzprivate_first(); r < rows; r += nn__kernels__zzprivate_stride()) {
        float sum = 0.0f;
        for (uint64_t i = 0ull; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
            if (gate.d[i] != 4ull && gate.d[i] != 8ull) continue;
            const float answer = nn__vector__zzprivate_int8_answer(gate.d[i] == 8ull ? 8u : 4u, (const uint8_t*)(uintptr_t)gate.codes[i],
                                                                   (const uint8_t*)(uintptr_t)gate.luts[i], r, values + i * columns, inverse[i], sa[i],
                                                                   columns);
            sum = nn_base__float__multiply_add(answer, nn__silicon__half_to_float(weight[gate.out_at[i]]), sum);
        }
        out[r] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(residual[r]), sum), overflowed);
    }
}

/* ⭐ THE FAST GEMM OVER SEVERAL MATRICES AT ONCE — `nn__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16`, the operands
 *   `nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16` takes (a routed layer's experts' gates and ups): each group the
 *   coded form above at its own width, 4 or 8 bits, into `out + out_at[i]` — so a family may give the whole call's groups one
 *   launch. A group at another width writes nothing. Its answers are held to this body within the fast GEMM's bound. */
static __device__ inline void nn_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16_body(uint16_t* out, nn__expert_groups gate,
                                                                                                    const uint16_t* values, const uint32_t* rows,
                                                                                                    uint64_t columns, unsigned int* overflowed) {
    for (uint64_t i = 0ull; i < gate.count && i < NN__EXPERT_GROUPS__MAX; ++i) {
        if (gate.d[i] != 4ull && gate.d[i] != 8ull) continue;
        const uint64_t row_bytes = nn__turboquant__row_bytes(gate.d[i], columns);
        nn__matrix__zzprivate_fast_codes(gate.d[i] == 8ull ? 8u : 4u, out + gate.out_at[i], 0, (const uint8_t*)(uintptr_t)gate.codes[i],
                                         gate.out_rows[i] * row_bytes, (const uint8_t*)(uintptr_t)gate.luts[i], gate.out_rows[i] * 2ull, values,
                                         rows + 2ull * gate.pairs_at[i], 0, gate.pairs[i], gate.out_rows[i], columns, overflowed);
    }
}

/* ══ ⭐⭐ THE TYPED LIST OF PRODUCTS — `nn__vector__products` (src/docs/design/nn_six_products_contracts.md §2, §2b, §4, §5) ══
 * nn's definition, which every family's answer gives: each entry `out[i][j] = finish(Σ_k a[i][k] · b[j][k])` (▶
 * `nn__products_table` in `contracts/abi/gpu.cuh`), its operands read through their views and expanded by their formats:
 *   exact and fast float  the GEMV's row dot in nn's order (NN-290, ▶ `nn__turboquant__zzpackage_row_dot`) over `a`'s halves
 *                         and `b`'s levels as halves (tq4, tq8) or its halves (fp16), times the row's scale (none for halves);
 *                         a GEMV's fast float answer is the exact one (§7).
 *   fast int8             tqint8 × tqint8 (▶ fastGEMVint8 above): `a` quantised by its largest (`s_a = half(m) / 127`) or
 *                         read as it is (tqint8, its stored scale), `b`'s levels as int8 (tq4, tq8: `vector_tq4totqint8`'s
 *                         numbers; tqint8 as it is) with `s_b = s_r / 127` (tqint8: its stored scale), one exact int32,
 *                         then `(s_b · s_a) · sum`.
 * Then the entry's steps in order (`nn_base__products__apply`), each an fp32 rounding, and one store by `out`'s format:
 * halves, floats, or — tqint8, tq8 — halves into the entry's scratch, which the second pass quantises into `out`. */

/* A float from the 32 bits a step's parameter carries. */
static __device__ inline float nn__products__zzprivate_constant(uint64_t parameter) {
    union { float f; uint32_t u; } cast; cast.u = (uint32_t)parameter; return cast.f;
}

/* ⭐ A FINAL STEP OF A TYPED LIST: output (`i`, `j`)'s fp32 answer `t` through step `kind` and its parameter — a vector of
 *   halves (`bias`, `scale_feature` its `j`th; `scale_position`, `decay` its `i`th; a gate's `g[i · width + j]`), an fp32
 *   constant's bits (`scale`, `softcap`), or none — `old` the output's value before the store (`accumulate`, `decay`). Each
 *   is the arithmetic of the one-element verb it stands for, each product and sum rounded by itself. Families answering
 *   `nn__vector__products` call it, so a step means one thing everywhere. */
/* Where step `kind` reads its operand's half for output (`i`, `j`): its address, or 0 where it reads none. A family may read it
 *   before the row's sum and hand it to `nn_base__products__apply_read` — the same arithmetic, the load off the row's tail. */
static __device__ inline uint64_t nn_base__products__operand_at(uint64_t kind, uint64_t parameter, uint64_t i, uint64_t j, uint64_t width) {
    if (kind == NN__PRODUCTS__STEP_BIAS || kind == NN__PRODUCTS__STEP_SCALE_FEATURE) return parameter + 2ull * j;
    if (kind == NN__PRODUCTS__STEP_SCALE_POSITION || kind == NN__PRODUCTS__STEP_DECAY) return parameter + 2ull * i;
    if (kind == NN__PRODUCTS__STEP_GATE_SIGMOID || kind == NN__PRODUCTS__STEP_GATE_SILU || kind == NN__PRODUCTS__STEP_GATE)
        return parameter + 2ull * (i * width + j);
    return 0ull;
}
/* Step `kind` with its operand's half `operand` already read (▶ `nn_base__products__operand_at`; 0 where it reads none). */
static __device__ inline float nn_base__products__apply_read(uint64_t kind, uint64_t parameter, uint16_t operand, float old, float t, bool* hit) {
    const float v = nn__silicon__half_to_float(operand);
    if (kind == NN__PRODUCTS__STEP_ROUND) return nn__silicon__half_to_float(nn__primitives__zzpackage_float_to_half(t, hit));
    if (kind == NN__PRODUCTS__STEP_BIAS) return nn_base__float__add(t, v);
    if (kind == NN__PRODUCTS__STEP_SCALE_FEATURE || kind == NN__PRODUCTS__STEP_SCALE_POSITION) return nn_base__float__multiply(t, v);
    if (kind == NN__PRODUCTS__STEP_SOFTPLUS) {
        const float mag = (t < 0.0f) ? -t : t, top = (t > 0.0f) ? t : 0.0f;
        return top + nn__silicon__logf(1.0f + nn__silicon__expf(-mag));
    }
    if (kind == NN__PRODUCTS__STEP_SIGMOID) return 1.0f / (1.0f + nn__silicon__expf(-t));
    if (kind == NN__PRODUCTS__STEP_SCALE) return nn_base__float__multiply(t, nn__products__zzprivate_constant(parameter));
    if (kind == NN__PRODUCTS__STEP_SILU) return t / (1.0f + nn_base__float__exp(-t));
    if (kind == NN__PRODUCTS__STEP_TANH) return 1.0f - 2.0f / (nn__silicon__expf(2.0f * t) + 1.0f);
    if (kind == NN__PRODUCTS__STEP_SOFTCAP) return nn__swiglu__zzprivate_softcap(t, nn__products__zzprivate_constant(parameter));
    if (kind == NN__PRODUCTS__STEP_ACCUMULATE) return nn_base__float__add(old, t);
    if (kind == NN__PRODUCTS__STEP_DECAY) return nn_base__float__add(nn_base__float__multiply(v, old), t);
    if (kind == NN__PRODUCTS__STEP_GATE_SIGMOID || kind == NN__PRODUCTS__STEP_GATE_SILU || kind == NN__PRODUCTS__STEP_GATE) {
        const float f = kind == NN__PRODUCTS__STEP_GATE_SIGMOID ? 1.0f / (1.0f + nn__silicon__expf(-v))
                      : kind == NN__PRODUCTS__STEP_GATE_SILU ? v / (1.0f + nn_base__float__exp(-v)) : v;
        return nn_base__float__multiply(t, f);
    }
    return t;
}
static __device__ inline float nn_base__products__apply(uint64_t kind, uint64_t parameter, uint64_t i, uint64_t j, uint64_t width, float old,
                                                        float t, bool* hit) {
    const uint64_t at = nn_base__products__operand_at(kind, parameter, i, j, width);
    return nn_base__products__apply_read(kind, parameter, at != 0ull ? *(const uint16_t*)(uintptr_t)at : (uint16_t)0u, old, t, hit);
}

/* An element's bytes in an operand of `format`, and a column's offset into a row (a TurboQuant row's, its containers'). */
static __device__ inline uint64_t nn__products__zzpackage_column_bytes(uint64_t format, uint64_t column) {
    if (format == NN__DATATYPE_FP32) return 4ull * column;
    if (format == NN__DATATYPE_TQINT8) return column;
    if (format == NN__DATATYPE_TQ4) return nn__turboquant__row_bytes(4ull, column);
    if (format == NN__DATATYPE_TQ8) return nn__turboquant__row_bytes(8ull, column);
    return 2ull * column;
}
/* Row `r` of an operand's view: the address of its first column. */
static __device__ inline uint64_t nn__products__zzpackage_row(const nn__operand* o, uint64_t r) {
    return o->at + (o->row_start + r) * o->stride + nn__products__zzpackage_column_bytes(o->format, o->column_start);
}
/* Row `r`'s scale as a float: a TurboQuant row's half, a tqint8 row's fp32; 1 for elements. */
static __device__ inline float nn__products__zzpackage_scale(const nn__operand* o, uint64_t r) {
    const uint64_t at = o->row_start + r;
    if (o->format == NN__DATATYPE_TQINT8)
        return *(const float*)(uintptr_t)(o->scales + at * (o->scales_stride != 0ull ? o->scales_stride : 4ull));
    if (o->format != NN__DATATYPE_TQ4 && o->format != NN__DATATYPE_TQ8) return 1.0f;
    const uint8_t* scale = (const uint8_t*)(uintptr_t)(o->scales + at * (o->scales_stride != 0ull ? o->scales_stride : 2ull));
    return nn__silicon__half_to_float((uint16_t)((uint32_t)scale[0] | ((uint32_t)scale[1] << 8)));
}
/* The last of `b`'s rows out row `io` reads under the causal mode (▶ `nn__products_entry`), or ~0 where the entry has none. */
static __device__ inline uint64_t nn__products__zzpackage_causal_last(const nn__products_entry* e, uint64_t io) {
    if (e->causal_group == 0ull) return ~0ull;
    const uint64_t length = *(const uint64_t*)(uintptr_t)e->causal_at, chunk = e->a.rows / e->causal_group;
    return (length >= chunk ? length - chunk : 0ull) + io / e->causal_group;
}
/* The rows of `matrix` an entry computes: all of them, or — a KV cache's head (`live`) — up to the length the cache holds. */
static __device__ inline uint64_t nn__products__zzpackage_rows(const nn__products_entry* e, const nn__operand* matrix) {
    if (e->live == 0ull) return matrix->rows;
    const uint64_t length = *(const uint64_t*)(uintptr_t)e->live;
    return length < matrix->rows ? length : matrix->rows;
}
/* A matrix's codes' width for the row dot: 4 or 8 for TurboQuant, 16 for halves. */
static __device__ inline uint64_t nn__products__zzpackage_bits(uint64_t format) {
    return format == NN__DATATYPE_TQ4 ? 4ull : format == NN__DATATYPE_TQ8 ? 8ull : 16ull;
}
/* Whether an out operand is quantised: its answers go through the entry's scratch and the second pass. */
static __device__ inline bool nn__products__zzpackage_quantised(uint64_t format) {
    return format == NN__DATATYPE_TQINT8 || format == NN__DATATYPE_TQ4 || format == NN__DATATYPE_TQ8;
}

/* Out row `row`'s element `j` of entry `e` finished: its steps (`i` the product's place: 0, or its pair's), then its one store. */
static __device__ inline void nn__products__zzprivate_finish(const nn__products_entry* e, const nn__products_step* steps, uint64_t i, uint64_t row,
                                                             uint64_t j, float t, unsigned int* overflowed) {
    const uint64_t width = e->out.columns;
    const bool quantised = nn__products__zzpackage_quantised(e->out.format);
    const uint64_t at = e->state != 0ull ? e->scratch + (row * width + j) * 4ull
                      : quantised ? e->scratch + (row * width + j) * 2ull
                                  : nn__products__zzpackage_row(&e->out, row) + nn__products__zzpackage_column_bytes(e->out.format, j);
    bool hit = false;
    for (uint64_t k = 0ull; k < e->steps; ++k) {
        const uint64_t kind = steps[e->steps_at + k].kind, parameter = steps[e->steps_at + k].parameter;
        float old = 0.0f;
        if (kind == NN__PRODUCTS__STEP_ACCUMULATE || kind == NN__PRODUCTS__STEP_DECAY)
            old = e->out.format == NN__DATATYPE_FP32 ? *(const float*)(uintptr_t)at : nn__silicon__half_to_float(*(const uint16_t*)(uintptr_t)at);
        t = nn_base__products__apply(kind, parameter, i, j, width, old, t, &hit);
    }
    if (e->out.format == NN__DATATYPE_FP32 || e->state != 0ull) *(float*)(uintptr_t)at = t;
    else *(uint16_t*)(uintptr_t)at = nn__primitives__zzpackage_float_to_half(t, &hit);
    if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
}

/* Out row `row`'s element `j` past the causal mode's last: −∞, stored as the element its out takes (a float into a softmax's
 *   scratch, a half's −∞, a float's), no step applied. */
static __device__ inline void nn__products__zzprivate_masked(const nn__products_entry* e, uint64_t row, uint64_t j) {
    const uint64_t width = e->out.columns;
    if (e->state != 0ull) { *(float*)(uintptr_t)(e->scratch + (row * width + j) * 4ull) = -NN__KERNELS__INFINITY; return; }
    const uint64_t at = nn__products__zzpackage_quantised(e->out.format) ? e->scratch + (row * width + j) * 2ull
                      : nn__products__zzpackage_row(&e->out, row) + nn__products__zzpackage_column_bytes(e->out.format, j);
    if (e->out.format == NN__DATATYPE_FP32) *(float*)(uintptr_t)at = -NN__KERNELS__INFINITY;
    else *(uint16_t*)(uintptr_t)at = (uint16_t)0xFC00u;
}

/* `a`'s row `ia` times `matrix` into out row `io` under the exact (and the fast float) contract: a block a row of the matrix,
 *   its lanes the row's dot, the first lane the row's answer. Every lane of a block takes the same rows, so the dot's folds
 *   meet; a block takes the same rows for every product, so an out row's additions land in the products' order. */
static __device__ inline void nn__products__zzprivate_exact(const nn__products_entry* e, const nn__operand* matrix, const nn__products_step* steps,
                                                            uint64_t i, uint64_t ia, uint64_t io, unsigned int* overflowed) {
    const uint64_t bits = nn__products__zzpackage_bits(matrix->format);
    const uint16_t* x = (const uint16_t*)(uintptr_t)nn__products__zzpackage_row(&e->a, ia);
    const uint64_t rows = nn__products__zzpackage_rows(e, matrix), last = nn__products__zzpackage_causal_last(e, io);
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        if (r > last) { if (nn__silicon__lane() == 0ull) nn__products__zzprivate_masked(e, io, r); continue; }
        /* halves: the same sum by the block's partials with none in a lane's memory (two halves a unit, as the row's dot) */
        const float dot = bits == 16ull
            ? nn__reduce__zzpackage_partials(x, 0, 1ull, (const uint16_t*)(uintptr_t)nn__products__zzpackage_row(matrix, r), 0, 1ull, false, matrix->columns)
            : nn__turboquant__zzpackage_row_dot(bits, (const uint8_t*)(uintptr_t)nn__products__zzpackage_row(matrix, r), x, matrix->columns);
        const float t = bits == 16ull ? dot : nn_base__float__multiply(dot, nn__products__zzpackage_scale(matrix, r));
        if (nn__silicon__lane() == 0ull) nn__products__zzprivate_finish(e, steps, i, io, r, t, overflowed);
    }
}

/* The same under the int8 contract: a lane a row of the matrix, each row one exact int32 (▶ fastGEMVint8). */
static __device__ inline void nn__products__zzprivate_int8(const nn__products_entry* e, const nn__operand* matrix, const nn__products_step* steps,
                                                           uint64_t i, uint64_t ia, uint64_t io, unsigned int* overflowed) {
    const uint64_t columns = matrix->columns;
    const bool a8 = e->a.format == NN__DATATYPE_TQINT8, b8 = matrix->format == NN__DATATYPE_TQINT8;
    const uint64_t a_at = nn__products__zzpackage_row(&e->a, ia);
    const uint16_t* x = (const uint16_t*)(uintptr_t)a_at;
    const int8_t* xq = (const int8_t*)(uintptr_t)a_at;
    float inverse = 0.0f, sa = 0.0f;
    if (a8) sa = nn__products__zzpackage_scale(&e->a, ia);
    else {
        const uint32_t largest = nn__vector__zzprivate_int8_largest(x, columns);
        inverse = nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(largest));
        sa = nn_base__matrix__fast_int8_scale(largest);
    }
    const uint64_t bits = nn__products__zzpackage_bits(matrix->format);
    const int8_t* levels = nn_base__turboquant__levels_int8(bits == 4ull ? 4ull : 8ull);
    const uint32_t mask = (1u << (uint32_t)(bits & 15ull)) - 1u;
    const uint64_t rows = nn__products__zzpackage_rows(e, matrix), last = nn__products__zzpackage_causal_last(e, io);
    for (uint64_t r = nn__kernels__zzprivate_first(); r < rows; r += nn__kernels__zzprivate_stride()) {
        if (r > last) { nn__products__zzprivate_masked(e, io, r); continue; }
        const uint8_t* code = (const uint8_t*)(uintptr_t)nn__products__zzpackage_row(matrix, r);
        int32_t sum = 0;
        for (uint64_t c = 0ull; c < columns; ++c) {
            const int32_t q = a8 ? (int32_t)xq[c] : nn_base__expert__int8_vector_quantise(x[c], inverse);
            const int32_t level = b8 ? (int32_t)((const int8_t*)code)[c]
                                     : (int32_t)levels[((uint32_t)code[(c * bits) / 8ull] >> (uint32_t)((c * bits) % 8ull)) & mask];
            sum += q * level;
        }
        const float sb = b8 ? nn__products__zzpackage_scale(matrix, r) : nn__products__zzpackage_scale(matrix, r) / 127.0f;
        nn__products__zzprivate_finish(e, steps, i, io, r, nn_base__matrix__fast_int8_answer(sum, sb, sa), overflowed);
    }
}

/* ⭐ THE TRANSPOSED PRODUCT (block 2): `a`'s row `ia` against `matrix`'s rows as the summed axis, into out row `io`: a block a
 *   column `j` of `matrix`, its lanes the sum over the positions in nn's order — a TurboQuant row's scale onto its input
 *   (`x'[k] = a[k] · s[k]`, one position a unit), halves two positions a unit — through the row's steps. Where the block has
 *   a lane a partial, each lane's partial is one chain in a register, handed to the others by the tree's fold; else the
 *   partials of nn's reduction. The positions summed the cache's (`live`), and under the causal mode the row's own. */
/* Position `k`'s element of column `j` (its container `u`, its place `sh` in it) as the float the sum takes: its level. */
static __device__ inline float nn__products__zzprivate_transposed_term(const nn__operand* matrix, uint64_t k, uint64_t bits, uint64_t u, uint64_t sh,
                                                                       uint32_t mask) {
    const uint8_t* row = (const uint8_t*)(uintptr_t)nn__products__zzpackage_row(matrix, k);
    const uint32_t container = (uint32_t)row[u * 2ull] | ((uint32_t)row[u * 2ull + 1ull] << 8);
    return nn__turboquant__zzpackage_level(bits, (container >> (uint32_t)(bits * sh)) & mask);
}
static __device__ inline void nn__products__zzprivate_transposed(const nn__products_entry* e, const nn__operand* matrix, const nn__products_step* steps,
                                                                 uint64_t i, uint64_t ia, uint64_t io, unsigned int* overflowed) {
    const uint64_t bits = nn__products__zzpackage_bits(matrix->format);
    const uint64_t in_container = nn__turboquant__values_per_container(bits);
    const uint32_t mask = nn__turboquant__zzpackage_mask(bits);
    const bool halves = bits == 16ull;
    const uint16_t* x = (const uint16_t*)(uintptr_t)nn__products__zzpackage_row(&e->a, ia);
    uint64_t positions = nn__products__zzpackage_rows(e, matrix);
    const uint64_t last = nn__products__zzpackage_causal_last(e, io);
    if (last != ~0ull && last + 1ull < positions) positions = last + 1ull;
    const uint64_t per = halves ? 2ull : 1ull;
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    for (uint64_t j = nn__silicon__block(); j < matrix->columns; j += nn__silicon__blocks()) {
        const uint64_t u = j / in_container, sh = j - u * in_container;
        float t = 0.0f;
        if (NN__REDUCE__PARTIALS == 64ull && lanes >= NN__REDUCE__PARTIALS) {
            float chain = 0.0f;                                        /* lane p: partial p alone, its units in order */
            if (lane < NN__REDUCE__PARTIALS)
                for (uint64_t first = lane * per; first < positions; first += NN__REDUCE__PARTIALS * per)
                    for (uint64_t k = first; k < first + per && k < positions; ++k) {
                        const float input = halves ? nn__silicon__half_to_float(x[k])
                                                   : nn_base__float__multiply(nn__silicon__half_to_float(x[k]), nn__products__zzpackage_scale(matrix, k));
                        chain = nn_base__float__multiply_add(input, nn__products__zzprivate_transposed_term(matrix, k, bits, u, sh, mask), chain);
                    }
            nn__silicon__lanes_trees(&chain, 1u);
            t = chain;
        } else {
            nn__reduce__partials s;
            nn__reduce__zzpackage_open(&s);
            for (uint64_t p = lane; p < NN__REDUCE__PARTIALS; p += lanes)
                for (uint64_t first = p * per; first < positions; first += NN__REDUCE__PARTIALS * per)
                    for (uint64_t k = first; k < first + per && k < positions; ++k) {
                        const float input = halves ? nn__silicon__half_to_float(x[k])
                                                   : nn_base__float__multiply(nn__silicon__half_to_float(x[k]), nn__products__zzpackage_scale(matrix, k));
                        nn__reduce__zzpackage_take(input, nn__products__zzprivate_transposed_term(matrix, k, bits, u, sh, mask), k, positions, per,
                                                   halves, &s);
                    }
            t = nn__reduce__zzpackage_close(&s);
        }
        if (lane == 0ull) nn__products__zzprivate_finish(e, steps, i, io, j, t, overflowed);
    }
}

/* One product of entry `e` by its contract. */
static __device__ inline void nn__products__zzprivate_product(const nn__products_entry* e, const nn__operand* matrix, const nn__products_step* steps,
                                                              uint64_t i, uint64_t ia, uint64_t io, unsigned int* overflowed) {
    if (e->transposed != 0ull) nn__products__zzprivate_transposed(e, matrix, steps, i, ia, io, overflowed);
    else if (e->contract == NN__PRODUCTS__CONTRACT_FAST_INT8) nn__products__zzprivate_int8(e, matrix, steps, i, ia, io, overflowed);
    else nn__products__zzprivate_exact(e, matrix, steps, i, ia, io, overflowed);
}

/* ⭐⭐ THE ENTRIES — `count` of them, entry `chosen[k]` (or `k` where `chosen` is 0): a plain one its product; a routed one each
 *   pair's, in the pairs' order, the pairs' count read where the router wrote it. */
static __device__ inline void nn_base__vector__products_entries_body(const nn__products_entry* entries, const uint64_t* chosen, uint64_t count,
                                                                     const nn__products_step* steps, const nn__operand* matrices,
                                                                     unsigned int* overflowed) {
    for (uint64_t k = 0ull; k < count; ++k) {
        const nn__products_entry e = entries[chosen == 0 ? k : chosen[k]];
        if (e.pairs == 0ull) {                                        /* a GEMV, or a GEMM a row of `a` at a time */
            for (uint64_t ia = 0ull; ia < e.a.rows; ++ia) nn__products__zzprivate_product(&e, &e.b, steps, ia, ia, ia, overflowed);
            continue;
        }
        const uint32_t* pairs = (const uint32_t*)(uintptr_t)e.pairs;
        const uint64_t n = (uint64_t)pairs[0];
        for (uint64_t p = 0ull; p < n; ++p) {
            const uint64_t ia = pairs[1ull + 3ull * p], m = pairs[2ull + 3ull * p], io = pairs[3ull + 3ull * p];
            if (ia >= e.a.rows || m >= e.group || io >= e.out.rows) continue;
            const nn__operand matrix = matrices[e.group_at + m];
            nn__products__zzprivate_product(&e, &matrix, steps, p, ia, io, overflowed);
        }
    }
}

/* ⭐ THE SECOND PASS — each chosen entry whose out is quantised, a block a row of `out`: its halves in the scratch into
 *   `out`'s format — tqint8 by its largest (`s_a = half(m) / 127`, each value `round(h · 127 / m)`, ▶ fastGEMVint8), tq4 and
 *   tq8 by nn's encoder (`fp16(clip · rms)`, the Lloyd codes, ▶ `nn__matrix__convert_tqfp16_tq`). */
static __device__ inline void nn_base__vector__products_quantise_body(const nn__products_entry* entries, const uint64_t* chosen, uint64_t count,
                                                                      unsigned int* overflowed) {
    for (uint64_t k = 0ull; k < count; ++k) {
        const nn__products_entry e = entries[chosen == 0 ? k : chosen[k]];
        if (!nn__products__zzpackage_quantised(e.out.format)) continue;
        const uint64_t columns = e.out.columns;
        for (uint64_t i = nn__silicon__block(); i < e.out.rows; i += nn__silicon__blocks()) {
            const uint16_t* h = (const uint16_t*)(uintptr_t)(e.scratch + i * columns * 2ull);
            const uint64_t row = nn__products__zzpackage_row(&e.out, i);
            if (e.out.format == NN__DATATYPE_TQINT8) {
                const uint32_t largest = nn__vector__zzprivate_int8_largest(h, columns);
                const float inverse = nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(largest));
                int8_t* q = (int8_t*)(uintptr_t)row;
                for (uint64_t c = nn__silicon__lane(); c < columns; c += nn__silicon__lanes())
                    q[c] = (int8_t)nn_base__expert__int8_vector_quantise(h[c], inverse);
                if (nn__silicon__lane() == 0ull) ((float*)(uintptr_t)e.out.scales)[e.out.row_start + i] = nn_base__matrix__fast_int8_scale(largest);
            } else {
                bool hit = false;
                nn__turboquant__zzpackage_encode_row((uint8_t*)(uintptr_t)row, (uint16_t*)(uintptr_t)e.out.scales + e.out.row_start + i, h, columns,
                                                     nn__products__zzpackage_bits(e.out.format), &hit);
                if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
            }
        }
    }
}

/* ⭐ THE SOFTMAX'S PASS (`softmax_partial`, v4 part 2 block 1; ⚖ 2026-12-24) — each chosen entry with a state, a block an out
 *   row (a query head): its scores `s`, the floats its products and steps left in the entry's scratch, over its columns —
 *   all of them, or a KV cache's `*live` — a tile the whole entry: `m` their largest; `P = exp(s − m)` rounded to a half and
 *   stored in `out`, where the mix reads it; `l` the sum of those halves as they are stored, in nn's order (NN-290: two
 *   halves a unit, unit u onto partial u mod 64, the partials' tree), so the weights sum to their normalizer exactly; then
 *   `m` and `l` into the state's row, `acc` left to the mix. A lane makes the halves of the units of the partials it holds
 *   and sums only those, so no lane reads what another wrote. An empty row leaves `m` −∞ and `l` 0. */
static __device__ inline void nn_base__vector__products_softmax_body(const nn__products_entry* entries, const uint64_t* chosen, uint64_t count,
                                                                     unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    for (uint64_t k = 0ull; k < count; ++k) {
        const nn__products_entry e = entries[chosen == 0 ? k : chosen[k]];
        if (e.state == 0ull) continue;
        const uint64_t width = e.out.columns;
        uint64_t n = width;
        if (e.live != 0ull) { const uint64_t held = *(const uint64_t*)(uintptr_t)e.live; n = held < width ? held : width; }
        const uint64_t state_row = NN__ATTENTION__RESIDUAL_FLOATS(e.b.columns);
        for (uint64_t i = nn__silicon__block(); i < e.out.rows; i += nn__silicon__blocks()) {
            const float* s = (const float*)(uintptr_t)(e.scratch + i * width * 4ull);
            uint16_t* p = (uint16_t*)(uintptr_t)nn__products__zzpackage_row(&e.out, i);
            float top = -NN__KERNELS__INFINITY;
            for (uint64_t j = lane; j < n; j += lanes) top = s[j] > top ? s[j] : top;
            top = nn__silicon__lanes_max(top);
            bool hit = false;
            for (uint64_t q = lane; q < NN__REDUCE__PARTIALS; q += lanes)          /* the partials this lane holds, their units */
                for (uint64_t j = 2ull * q; j < n; j += 2ull * NN__REDUCE__PARTIALS) {
                    p[j] = nn__primitives__zzpackage_float_to_half(nn__silicon__expf(s[j] - top), &hit);
                    if (j + 1ull < n) p[j + 1ull] = nn__primitives__zzpackage_float_to_half(nn__silicon__expf(s[j + 1ull] - top), &hit);
                }
            if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
            const float sum = nn__reduce__zzpackage_partials(p, 0, 1ull, 0, 0, 1ull, false, n);
            if (lane == 0ull) {
                float* state = (float*)(uintptr_t)e.state + i * state_row;
                state[0] = top;
                state[1] = sum;
            }
        }
    }
}

#endif /* SILVANN__PACKAGES_NN_GPU_KERNELS_KERNELS_CUH */
