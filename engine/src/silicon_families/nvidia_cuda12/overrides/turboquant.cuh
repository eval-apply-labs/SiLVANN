#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_TURBOQUANT_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_TURBOQUANT_CUH
/* ══ turboquant's DOORS — nvidia_cuda12 ════════════════════════════════════════════════════════════════════════════════
 * nn's turboquant doors (`nn/cpu/opcodes/turboquant__abi.cuh`), where this family covers them: the gemv — one matrix,
 * several over one `x` or over several inputs, or several, each over its own `x`, weighted into a sum onto a residual,
 * at 4 and 8 bits and a router's matrix of halves — in NN-290's order, and the int8 gemv at 4 bits. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ══ ⭐⭐ THE GEMV IN NN-290's ORDER: UNIT PARTIALS AT P = 64 ═══════════════════════════════════════════════════════════
 * ⚖ 2026-12-18 *"go with P=64"* (NN-290): a row's 4-byte units — 8 columns at 4 bits, 4 at 8, 2 at 16 — dealt round-robin to
 * 64 partials, unit u to partial u mod 64; each partial an fma chain from +0 over its units in order, a unit's columns in
 * order; then partial[i] += partial[i + h] for h = 32, 16, 8, 4, 2, 1; × the row's scale (none at 16 bits, a router's
 * halves), rounded to a half once. The weighted sum onto a residual: acc = fma(dot · scale, w, acc) over the group's
 * matrices in order from +0, then half(residual + acc). Every product, every add and its order are the rule's, so every
 * family that keeps it answers these doors to the bit.
 *   · a WARP takes a row: lane j holds partials 2j and 2j + 1, so a step — the row's next 64 units, 256 bytes — is one
 *     8-byte load a lane; four steps' codes are loaded before their products
 *   · the tree: partial i + 32 is lane j + 16's, … partial i + 2 lane j + 1's — five shuffles of each of the lane's two —
 *     then the lane's two added, partial 0 + partial 1
 *   · nn's levels as floats in shared memory, staged once a block (a router's halves need none); `x` read as halves through
 *     the read-only cache, a unit's columns one load
 *   · the down: at a row's start every matrix's first bytes of it are asked of L2 and lane m reads matrix m's scale and
 *     weight, so a matrix's short row — the 35B's experts' downs are 256 bytes — waits on neither
 * `MEASURED` precision (RTX 5060 Ti, sm_120; measurements/2026-12-17_nn290_x86_avx2_precision.md): two warps a row (the
 *   tree's first step their combine), four or eight partials a lane, two rows a warp, `x` widened in shared memory and a
 *   4-bit pair table each slower than this on the models' shapes. What bounds it is the products: a code's level read, its
 *   `x` widened and an fma, on the CUDA cores in the rule's order — the 35B's down, rows of 256 bytes, ran 25 µs with
 *   them and 17 without (a diagnosis, wrong bits), the read of its 5 MB 12 µs at the card's peak.
 * Covers 4 and 8 bits and the plain door's 16, a row's units even, codes and `x` on sixteen bytes, a sum's group at most
 * a warp's lanes; anything else is nn's door. */
#define NVIDIA_CUDA12__ZZPRIVATE_UP_STEPS 4u
/* A row's scale, its two bytes. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_scale(const uint8_t* lut, uint64_t r) {
    return nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8)));
}
/* One unit's columns into `acc`: `w` its codes, `xs` its x. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_up_unit(uint32_t d, uint32_t w, const uint16_t* xs, const float* lev4,
                                                                         const float* lev8, float acc) {
    if (d == 4u) {
        const uint4 v = __ldg((const uint4*)(const void*)xs);
        const uint32_t xw[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i)
            acc = fmaf(lev4[(w >> (4u * i)) & 15u], nn__silicon__half_to_float((uint16_t)(xw[i / 2u] >> (16u * (i & 1u)))), acc);
    } else if (d == 8u) {
        const uint2 v = __ldg((const uint2*)(const void*)xs);
        const uint32_t xw[2] = { v.x, v.y };
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i)
            acc = fmaf(lev8[(w >> (8u * i)) & 255u], nn__silicon__half_to_float((uint16_t)(xw[i / 2u] >> (16u * (i & 1u)))), acc);
    } else {
        const uint32_t xv = __ldg((const uint32_t*)(const void*)xs);
        acc = fmaf(nn__silicon__half_to_float((uint16_t)(w & 0xFFFFu)), nn__silicon__half_to_float((uint16_t)(xv & 0xFFFFu)), acc);
        acc = fmaf(nn__silicon__half_to_float((uint16_t)(w >> 16)), nn__silicon__half_to_float((uint16_t)(xv >> 16)), acc);
    }
    return acc;
}
/* A row's two partials on lane `jl`. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_up_walk(uint32_t D, const uint8_t* row, const uint16_t* x, uint64_t units,
                                                                        uint32_t jl, const float* lev4, const float* lev8, float a[2]) {
    const uint32_t kk = 32u / D;
    a[0] = 0.0f; a[1] = 0.0f;
    for (uint64_t s0 = 0u; 64u * s0 < units; s0 += NVIDIA_CUDA12__ZZPRIVATE_UP_STEPS) {
        uint2 c[NVIDIA_CUDA12__ZZPRIVATE_UP_STEPS];
#pragma unroll
        for (uint32_t k = 0u; k < NVIDIA_CUDA12__ZZPRIVATE_UP_STEPS; ++k) {
            const uint64_t u = 64u * (s0 + k) + 2u * jl;
            c[k] = u < units ? __ldcs((const uint2*)(const void*)(row + 4u * u)) : make_uint2(0u, 0u);
        }
#pragma unroll
        for (uint32_t k = 0u; k < NVIDIA_CUDA12__ZZPRIVATE_UP_STEPS; ++k) {
            const uint64_t u = 64u * (s0 + k) + 2u * jl;
            if (u < units) {
                a[0] = nvidia_cuda12__zzprivate_up_unit(D, c[k].x, x + u * kk, lev4, lev8, a[0]);
                a[1] = nvidia_cuda12__zzprivate_up_unit(D, c[k].y, x + (u + 1u) * kk, lev4, lev8, a[1]);
            }
        }
    }
}
typedef struct nvidia_cuda12__up_job {
    uint64_t codes[NN__MATRIX_GROUPS__MAX], luts[NN__MATRIX_GROUPS__MAX], rows[NN__MATRIX_GROUPS__MAX];
    uint64_t d[NN__MATRIX_GROUPS__MAX], out_at[NN__MATRIX_GROUPS__MAX], first[NN__MATRIX_GROUPS__MAX + 1];
    uint64_t count, cols, sum;                    /* `first`: each matrix's first row in the walk (a sum's rows the first matrix's) */
    uint16_t* out; const uint16_t* x; const uint16_t* w; const uint16_t* residual; unsigned int* over;
} nvidia_cuda12__up_job;
/* ⛳ THE BARRIER: the block waits once, after staging nn's levels — every thread reaches it, before any row. */
#define NVIDIA_CUDA12__ZZPRIVATE_UP_BOUNDS __launch_bounds__(256)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_UP_BOUNDS void nvidia_cuda12__zzprivate_up_gemv(nvidia_cuda12__up_job j) {
    __shared__ float lev4[16], lev8[256];
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint32_t jl = lane % NVIDIA_CUDA12__ZZPACKAGE_WARP, warps = lanes / NVIDIA_CUDA12__ZZPACKAGE_WARP;
    if (j.d[0] != 16u) {                                   /* a router's halves need no levels */
        for (uint32_t e = lane; e < 256u; e += lanes) {
            lev8[e] = nn__silicon__half_to_float(nn_base__turboquant__levels(8u)[e]);
            if (e < 16u) lev4[e] = nn__silicon__half_to_float(nn_base__turboquant__levels(4u)[e]);
        }
        __syncthreads();
    }
    const uint64_t total = j.sum ? j.first[1] : j.first[j.count];
    for (uint64_t t = (uint64_t)nn__silicon__block() * warps + lane / NVIDIA_CUDA12__ZZPACKAGE_WARP; t < total;
         t += (uint64_t)nn__silicon__blocks() * warps) {
        float a[2];
        if (!j.sum) {                                      /* row `t` of the group's rows, matrix after matrix */
            uint64_t i = 0u;
            while (t >= j.first[i + 1u]) ++i;
            const uint64_t r = t - j.first[i], D = j.d[i], units = j.cols * D / 32u;
            const float sc = jl == 0u && D != 16u ? nvidia_cuda12__zzprivate_scale((const uint8_t*)(uintptr_t)j.luts[i], r) : 1.0f;
            nvidia_cuda12__zzprivate_up_walk((uint32_t)D, (const uint8_t*)(uintptr_t)j.codes[i] + r * units * 4u, j.x, units, jl, lev4, lev8, a);
            const float dot = nvidia_cuda12__zzpackage_up_tree(a);
            if (jl == 0u) j.out[j.out_at[i] + r] = nn_base__half__from_float(D == 16u ? dot : dot * sc, j.over);
            continue;
        }
        const uint64_t r = t;                              /* row `t` of every matrix, weighted onto the residual */
        float msc = 0.0f, mw = 0.0f, acc = 0.0f;
        if (jl < j.count) {                                /* lane m: matrix m's scale and weight */
            msc = nvidia_cuda12__zzprivate_scale((const uint8_t*)(uintptr_t)j.luts[jl], r);
            mw = nn__silicon__half_to_float(j.w[j.out_at[jl]]);
        }
        for (uint64_t m = 0u; m < j.count; ++m) {          /* every matrix's first bytes of the row asked of L2 */
            const uint64_t units = j.cols * j.d[m] / 32u;
            if (2u * jl < units) asm volatile("prefetch.global.L2 [%0];" :: "l"((const uint8_t*)(uintptr_t)j.codes[m] + (r * units + 2u * jl) * 4u));
        }
        for (uint64_t m = 0u; m < j.count; ++m) {
            const uint64_t D = j.d[m], units = j.cols * D / 32u;
            nvidia_cuda12__zzprivate_up_walk((uint32_t)D, (const uint8_t*)(uintptr_t)j.codes[m] + r * units * 4u, j.x + m * j.cols, units, jl, lev4, lev8, a);
            const float dot = nvidia_cuda12__zzpackage_up_tree(a);
            const float sm = __shfl_sync(0xFFFFFFFFu, msc, (int)m), wm = __shfl_sync(0xFFFFFFFFu, mw, (int)m);
            if (jl == 0u) acc = fmaf(dot * sm, wm, acc);
        }
        if (jl == 0u) j.out[r] = nn_base__half__from_float(nn__silicon__half_to_float(j.residual[r]) + acc, j.over);
    }
}
/* A job checked — 4 or 8 bits (or the plain door's 16), a row's units even, codes and `x` on sixteen bytes, a sum's group
 * at most a warp's lanes — and launched; false, and nothing launched, where one does not fit. */
static inline bool nvidia_cuda12__zzprivate_up(nvidia_cuda12__up_job* j) {
    if (j->count == 0u || j->count > NN__MATRIX_GROUPS__MAX || j->count > NVIDIA_CUDA12__ZZPACKAGE_WARP || j->cols == 0u
     || ((uint64_t)(uintptr_t)j->x) % 16u != 0u) return false;
    j->first[0] = 0u;
    for (uint64_t i = 0u; i < j->count; ++i) {
        const uint64_t D = j->d[i];
        if ((D != 4u && D != 8u && !(D == 16u && j->count == 1u && !j->sum)) || (j->cols * D) % 64u != 0u
         || ((uint64_t)(uintptr_t)j->codes[i]) % 16u != 0u) return false;
        if (j->sum && j->rows[i] != j->rows[0]) return false;
        j->first[i + 1u] = j->sum ? j->rows[0] : j->first[i] + j->rows[i];
    }
    const uint64_t total = j->sum ? j->first[1] : j->first[j->count];
    if (total == 0u) return true;
    const uint64_t want = (total + 7u) / 8u;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { j };
    const size_t sizes[] = { sizeof *j };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_up_gemv, "nvidia_cuda12__zzprivate_up_gemv", blocks, 256u, args, sizes, 1u);
    return true;
}

static void nn_nvidia_cuda12__vector__matrix_multiply_vector_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                    uint64_t scales_room, const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t columns,
                                                    unsigned int* overflowed) {
    const uint64_t row_bytes = columns * bits / 8u;
    if ((bits == 4u || bits == 8u || bits == 16u) && rows != 0u && row_bytes != 0u && rows <= weights_room / row_bytes
     && (bits == 16u || rows <= scales_room / 2u)) {
        nvidia_cuda12__up_job j = {};
        j.codes[0] = (uint64_t)(uintptr_t)weights; j.luts[0] = (uint64_t)(uintptr_t)scales; j.rows[0] = rows; j.d[0] = bits; j.out_at[0] = 0u;
        j.count = 1u; j.cols = columns; j.sum = 0u; j.out = out; j.x = values; j.w = 0; j.residual = 0; j.over = overflowed;
        if (nvidia_cuda12__zzprivate_up(&j)) return;
    }
    nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed);
}

static void nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                           unsigned int* overflowed) {
    nvidia_cuda12__up_job j = {};
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
        j.codes[i] = gate.codes[i]; j.luts[i] = gate.luts[i]; j.rows[i] = gate.rows[i]; j.d[i] = gate.d[i]; j.out_at[i] = gate.out_at[i];
    }
    j.count = gate.count; j.cols = columns; j.sum = 0u; j.out = out; j.x = values; j.w = 0; j.residual = 0; j.over = overflowed;
    if (nvidia_cuda12__zzprivate_up(&j)) return;
    nn_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
}

static void nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                               const uint16_t* residual, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    nvidia_cuda12__up_job j = {};
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
        j.codes[i] = gate.codes[i]; j.luts[i] = gate.luts[i]; j.rows[i] = rows; j.d[i] = gate.d[i]; j.out_at[i] = gate.out_at[i];
    }
    j.count = gate.count; j.cols = columns; j.sum = 1u; j.out = out; j.x = values; j.w = weight; j.residual = residual; j.over = overflowed;
    if (nvidia_cuda12__zzprivate_up(&j)) return;
    nn_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
}

/* ⭐⭐ A LIST OF PRODUCTS IN ONE LAUNCH (§2b): the gemv above over every entry's rows, matrix after matrix, each entry
 *   with its own input and its own out, its answer through the entry's final steps (nn's `nn_base__products__finish`)
 *   before its one store — the dot the gemv's to the bit, the scale and the steps nn's, so the door answers nn's bytes.
 *   An entry that does not fit (4 or 8 bits, a row's units even, codes and `x` on sixteen bytes) goes to nn's body with
 *   the others that do not, in a second launch. */
typedef struct nvidia_cuda12__products_job {
    nn__products list;
    uint64_t first[NN__PRODUCTS__MAX + 1u];     /* each entry's first row in the walk */
    unsigned int* over;
} nvidia_cuda12__products_job;
static __global__ NVIDIA_CUDA12__ZZPRIVATE_UP_BOUNDS void nvidia_cuda12__zzprivate_products_gemv(nvidia_cuda12__products_job j) {
    __shared__ float lev4[16], lev8[256];
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint32_t jl = lane % NVIDIA_CUDA12__ZZPACKAGE_WARP, warps = lanes / NVIDIA_CUDA12__ZZPACKAGE_WARP;
    for (uint32_t e = lane; e < 256u; e += lanes) {
        lev8[e] = nn__silicon__half_to_float(nn_base__turboquant__levels(8u)[e]);
        if (e < 16u) lev4[e] = nn__silicon__half_to_float(nn_base__turboquant__levels(4u)[e]);
    }
    __syncthreads();
    const uint64_t total = j.first[j.list.count];
    for (uint64_t t = (uint64_t)nn__silicon__block() * warps + lane / NVIDIA_CUDA12__ZZPACKAGE_WARP; t < total;
         t += (uint64_t)nn__silicon__blocks() * warps) {
        uint64_t i = 0u;
        while (t >= j.first[i + 1u]) ++i;
        const uint64_t r = t - j.first[i], D = j.list.d[i], units = j.list.columns[i] * D / 32u;
        float a[2];
        const float sc = jl == 0u ? nvidia_cuda12__zzprivate_scale((const uint8_t*)(uintptr_t)j.list.luts[i], r) : 1.0f;
        nvidia_cuda12__zzprivate_up_walk((uint32_t)D, (const uint8_t*)(uintptr_t)j.list.codes[i] + r * units * 4u,
                                         (const uint16_t*)(uintptr_t)j.list.x[i], units, jl, lev4, lev8, a);
        const float dot = nvidia_cuda12__zzpackage_up_tree(a);
        if (jl == 0u) {
            bool hit = false;
            ((uint16_t*)(uintptr_t)j.list.out[i])[r] = nn_base__products__finish(&j.list, i, r, nn_base__float__multiply(dot, sc), &hit);
            if (hit) *j.over = NN__KERNELS__OVERFLOWED;
        }
    }
}

static void nn_nvidia_cuda12__vector__products_tq_tqfp16_fp16(nn__products list, unsigned int* overflowed) {
    nvidia_cuda12__products_job j = {};
    nn__products rest = {};
    for (uint64_t i = 0u; i < list.count && i < NN__PRODUCTS__MAX; ++i) {
        const uint64_t D = list.d[i];
        const bool fits = (D == 4u || D == 8u) && list.columns[i] != 0u && (list.columns[i] * D) % 64u == 0u
                       && list.codes[i] % 16u == 0u && list.x[i] % 16u == 0u;
        nn__products* to = fits ? &j.list : &rest;
        const uint64_t k = to->count++;
        to->codes[k] = list.codes[i]; to->luts[k] = list.luts[i]; to->rows[k] = list.rows[i]; to->columns[k] = list.columns[i];
        to->d[k] = D; to->x[k] = list.x[i]; to->out[k] = list.out[i];
        for (uint64_t s = 0u; s < NN__PRODUCTS__STEPS; ++s) {
            to->step[k * NN__PRODUCTS__STEPS + s] = list.step[i * NN__PRODUCTS__STEPS + s];
            to->operand[k * NN__PRODUCTS__STEPS + s] = list.operand[i * NN__PRODUCTS__STEPS + s];
        }
    }
    if (j.list.count != 0u) {
        j.first[0] = 0u;
        for (uint64_t i = 0u; i < j.list.count; ++i) j.first[i + 1u] = j.first[i] + j.list.rows[i];
        j.over = overflowed;
        const uint64_t total = j.first[j.list.count];
        if (total != 0u) {
            const uint64_t want = (total + 7u) / 8u;
            const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
            void* args[] = { &j };
            const size_t sizes[] = { sizeof j };
            nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_products_gemv, "nvidia_cuda12__zzprivate_products_gemv", blocks, 256u,
                                args, sizes, 1u);
        }
    }
    if (rest.count != 0u) nn_base__vector__products_tq_tqfp16_fp16(rest, overflowed);
}

/* ══ ⭐⭐ THE TYPED LIST (`nn__vector__products`, §2 – §5): its exact and fast float entries in one launch ════════════════════
 * The list's plan is made at its first call from the table's RAM mirror and kept on the card in the table's slot: a record an
 *   entry the kernel takes — `b`'s first row and its scales, its shape and width, `a`'s first element, where row `r`'s answer
 *   goes and in which format, its steps' place, its first row in the walk — the records' sentinel after them, then the places of
 *   the entries it does not take. The kernel is the list door's above: a warp a row, the gemv's walk and tree to the bit (NN-290's
 *   order), the row's scale unfused, the entry's steps by nn's `nn_base__products__apply`, one store by the out's format (halves,
 *   floats, or halves into the entry's scratch for a quantised out) — nn's bytes. Taken: the exact and the fast float contracts
 *   (a GEMV's fast float answer is the exact one), `b` tq4 or tq8 with whole 64-bit rows and no column view, codes and `a` on 16
 *   bytes; everything else — the int8 entries, the routed ones, the views — nn's body over their places, then nn's quantising
 *   pass where an out is quantised. */
typedef struct nvidia_cuda12__typed_record {
    uint64_t codes, luts, rows, columns, d, x;
    uint64_t out, out_format, out_width, steps_at, steps, first;
} nvidia_cuda12__typed_record;
#define NVIDIA_CUDA12__ZZPRIVATE_TYPED_MARK 0xC0DA0001ull           /* the plan in a table's slot is this kernel's */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_UP_BOUNDS void nvidia_cuda12__zzprivate_typed_gemv(const nvidia_cuda12__typed_record* plan, uint64_t count,
                                                                                            const nn__products_step* steps, unsigned int* over) {
    __shared__ float lev4[16], lev8[256];
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint32_t jl = lane % NVIDIA_CUDA12__ZZPACKAGE_WARP, warps = lanes / NVIDIA_CUDA12__ZZPACKAGE_WARP;
    for (uint32_t e = lane; e < 256u; e += lanes) {
        lev8[e] = nn__silicon__half_to_float(nn_base__turboquant__levels(8u)[e]);
        if (e < 16u) lev4[e] = nn__silicon__half_to_float(nn_base__turboquant__levels(4u)[e]);
    }
    __syncthreads();
    const uint64_t total = plan[count].first;
    for (uint64_t t = (uint64_t)nn__silicon__block() * warps + lane / NVIDIA_CUDA12__ZZPACKAGE_WARP; t < total;
         t += (uint64_t)nn__silicon__blocks() * warps) {
        uint64_t lo = 0u, hi = count;                 /* the record whose rows hold row t: the last whose first is at most t */
        while (hi - lo > 1u) { const uint64_t mid = (lo + hi) / 2u; if (plan[mid].first <= t) lo = mid; else hi = mid; }
        const nvidia_cuda12__typed_record* rec = plan + lo;
        const uint64_t r = t - rec->first, D = rec->d, units = rec->columns * D / 32u;
        float a[2];
        const float sc = jl == 0u ? nvidia_cuda12__zzprivate_scale((const uint8_t*)(uintptr_t)rec->luts, r) : 1.0f;
        nvidia_cuda12__zzprivate_up_walk((uint32_t)D, (const uint8_t*)(uintptr_t)rec->codes + r * units * 4u, (const uint16_t*)(uintptr_t)rec->x, units,
                                         jl, lev4, lev8, a);
        const float dot = nvidia_cuda12__zzpackage_up_tree(a);
        if (jl == 0u) {
            const bool floats = rec->out_format == NN__DATATYPE_FP32;
            const uint64_t at = rec->out + r * (floats ? 4u : 2u);
            float v = nn_base__float__multiply(dot, sc);
            bool hit = false;
            for (uint64_t k = 0u; k < rec->steps; ++k) {
                const uint64_t kind = steps[rec->steps_at + k].kind, parameter = steps[rec->steps_at + k].parameter;
                float old = 0.0f;
                if (kind == NN__PRODUCTS__STEP_ACCUMULATE || kind == NN__PRODUCTS__STEP_DECAY)
                    old = floats ? *(const float*)(uintptr_t)at : nn__silicon__half_to_float(*(const uint16_t*)(uintptr_t)at);
                v = nn_base__products__apply(kind, parameter, 0u, r, rec->out_width, old, v, &hit);
            }
            if (floats) *(float*)(uintptr_t)at = v;
            else *(uint16_t*)(uintptr_t)at = nn_base__half__from_float(v, over);
            if (hit) *over = NN__KERNELS__OVERFLOWED;
        }
    }
}
/* Whether the kernel takes entry `e`, and its width. */
static inline bool nvidia_cuda12__zzprivate_typed_takes(const nn__products_entry* e, uint64_t* d) {
    const uint64_t bf = e->b.format, af = e->a.format, columns = e->b.columns;
    if (e->contract == NN__PRODUCTS__CONTRACT_FAST_INT8 || e->pairs != 0u || e->group != 0u) return false;
    if (e->live != 0u || e->state != 0u || e->b.scales_stride != 0u || e->a.rows != 1u || e->causal_group != 0u || e->transposed != 0u)
        return false;   /* a KV cache's head, a softmax's, a GEMM's, a causal or a transposed entry: nn's body */
    *d = bf == NN__DATATYPE_TQ4 ? 4u : bf == NN__DATATYPE_TQ8 ? 8u : 0u;
    if (*d == 0u || (af != NN__DATATYPE_FP16 && af != NN__DATATYPE_TQFP16) || e->b.column_start != 0u || e->a.column_start != 0u) return false;
    if (columns == 0u || (columns * *d) % 64u != 0u || e->b.rows == 0u || e->b.stride != columns * *d / 8u || e->a.columns != columns) return false;
    const uint64_t codes = e->b.at + e->b.row_start * e->b.stride, x = e->a.at + e->a.row_start * e->a.stride;
    return codes % 16u == 0u && x % 16u == 0u;
}
static inline bool nvidia_cuda12__zzprivate_typed_quantised(uint64_t format) {
    return format == NN__DATATYPE_TQINT8 || format == NN__DATATYPE_TQ4 || format == NN__DATATYPE_TQ8;
}
/* The plan on the card: the records, the sentinel, then the rest's places. False where the card had no room (nothing kept). */
static bool nvidia_cuda12__zzprivate_typed_plan(nn__products_table* table, uint64_t taken, uint64_t rest_count) {
    const uint64_t records_bytes = (taken + 1u) * sizeof(nvidia_cuda12__typed_record), bytes = records_bytes + (rest_count + 1u) * sizeof(uint64_t);
    uint8_t* ram = (uint8_t*)calloc(1u, (size_t)bytes);
    if (ram == 0) return false;
    nvidia_cuda12__typed_record* recs = (nvidia_cuda12__typed_record*)ram;
    uint64_t* rest = (uint64_t*)(ram + records_bytes);
    uint64_t k = 0u, n = 0u, first = 0u;
    for (uint64_t i = 0u; i < table->count; ++i) {
        const nn__products_entry* e = &((const nn__products_entry*)(uintptr_t)table->entries_ram)[i];
        uint64_t d = 0u;
        if (!nvidia_cuda12__zzprivate_typed_takes(e, &d)) { rest[n++] = i; continue; }
        nvidia_cuda12__typed_record* r = &recs[k++];
        const bool quantised = nvidia_cuda12__zzprivate_typed_quantised(e->out.format);
        r->codes = e->b.at + e->b.row_start * e->b.stride;
        r->luts = e->b.scales + e->b.row_start * 2u;
        r->rows = e->b.rows; r->columns = e->b.columns; r->d = d;
        r->x = e->a.at + e->a.row_start * e->a.stride;
        r->out_format = quantised ? NN__DATATYPE_FP16 : e->out.format;
        r->out = quantised ? e->scratch : e->out.at + e->out.row_start * e->out.stride + e->out.column_start * (e->out.format == NN__DATATYPE_FP32 ? 4u : 2u);
        r->out_width = e->out.columns;
        r->steps_at = e->steps_at; r->steps = e->steps; r->first = first;
        first += e->b.rows;
    }
    recs[k].first = first;
    void* card = 0;
    if (!sys_nvidia_cuda12__memory__allocate(&card, (size_t)bytes) || cudaMemcpy(card, ram, (size_t)bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        if (card != 0) sys_nvidia_cuda12__memory__free(card);
        free(ram);
        return false;
    }
    free(ram);
    table->plan_at = (uint64_t)(uintptr_t)card;
    table->plan_bytes = bytes;
    table->plan_family = NVIDIA_CUDA12__ZZPRIVATE_TYPED_MARK;
    return true;
}
static void nn_nvidia_cuda12__vector__products(nn__products_table* table, unsigned int* overflowed) {
    if (table == 0 || table->count == 0u) return;
    uint64_t taken = 0u, rows = 0u;
    bool quantised = false;
    for (uint64_t i = 0u; i < table->count; ++i) {      /* a pass over the RAM mirror each call: what the plan holds */
        const nn__products_entry* e = &((const nn__products_entry*)(uintptr_t)table->entries_ram)[i];
        uint64_t d = 0u;
        if (nvidia_cuda12__zzprivate_typed_quantised(e->out.format)) quantised = true;
        if (nvidia_cuda12__zzprivate_typed_takes(e, &d)) { ++taken; rows += e->b.rows; }
    }
    const nn__products_entry* entries = (const nn__products_entry*)(uintptr_t)table->entries;
    const nn__products_step* steps = (const nn__products_step*)(uintptr_t)table->steps;
    const nn__operand* matrices = (const nn__operand*)(uintptr_t)table->matrices;
    if (taken == 0u || (table->plan_family != NVIDIA_CUDA12__ZZPRIVATE_TYPED_MARK
                        && (table->plan_at != 0u || !nvidia_cuda12__zzprivate_typed_plan(table, taken, table->count - taken)))) {
        nn_base__vector__products_entries(entries, 0, table->count, steps, matrices, overflowed);
        if (quantised) nn_base__vector__products_quantise(entries, 0, table->count, overflowed);
        if (table->softmax != 0u) nn_base__vector__products_softmax(entries, 0, table->count, overflowed);
        return;
    }
    const nvidia_cuda12__typed_record* plan = (const nvidia_cuda12__typed_record*)(uintptr_t)table->plan_at;
    if (rows != 0u) {
        const uint64_t want = (rows + 7u) / 8u;
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        uint64_t count = taken;
        void* args[] = { &plan, &count, &steps, &overflowed };
        const size_t sizes[] = { sizeof plan, sizeof count, sizeof steps, sizeof overflowed };
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_typed_gemv, "nvidia_cuda12__zzprivate_typed_gemv", blocks, 256u, args, sizes, 4u);
    }
    const uint64_t rest = table->count - taken;
    if (rest != 0u) nn_base__vector__products_entries(entries, (const uint64_t*)(uintptr_t)(table->plan_at + (taken + 1u) * sizeof(nvidia_cuda12__typed_record)),
                                                      rest, steps, matrices, overflowed);
    if (quantised) nn_base__vector__products_quantise(entries, 0, table->count, overflowed);
    if (table->softmax != 0u) nn_base__vector__products_softmax(entries, 0, table->count, overflowed);
}

/* ⭐ THE GROUPS OVER `n` INPUTS — `x`'s rows `cols` apart, their answers `out_stride` apart, or with `out_stride` 0 each
 *   group's answers one input after another (the rows verbs' layout) — a draft's check: several positions through every
 *   matrix of a step at once. Here an input at a time through the one-input door above, so each answer is that door's to
 *   the bit. */
static void nn_nvidia_cuda12__matrix__matrix_multiply_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                             uint64_t length, uint64_t out_stride, unsigned int* overflowed) {
    for (uint64_t k = 0u; k < length; ++k) {
        uint16_t* o = out;
        const nn__matrix_groups gk = nn__matrix_groups__input(&gate, &o, k, out_stride);
        nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(o, gk, values + k * columns, columns, overflowed);
    }
}

/* ⭐ THE WEIGHTED SUM OVER `n` INPUTS, a door a width — a prompt's shared expert's down over every row of a chunk:
 *   `out`, `values`, `weight` and `residual` each `k` strides on (in halves), a `weight_stride` 0 one weight for all. Here an
 *   input at a time through the one-input sum door above, so each answer is that door's to the bit, as nn's contract asks;
 *   one body answers both widths' doors (the one-input door reads
 *   each group's width from the groups). */
static void nvidia_cuda12__zzprivate_grouped_sum_inputs(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                        uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                        const uint16_t* residual, uint64_t residual_stride, uint64_t rows, uint64_t columns,
                                                        uint64_t length, unsigned int* overflowed) {
    for (uint64_t k = 0u; k < length; ++k)
        nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out + k * out_stride, gate, values + k * values_stride,
                                                                                   weight + k * weight_stride, residual + k * residual_stride,
                                                                                   rows, columns, overflowed);
}
static void nn_nvidia_cuda12__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                                const uint16_t* values, uint64_t values_stride,
                                                                                const uint16_t* weight, uint64_t weight_stride,
                                                                                const uint16_t* residual, uint64_t residual_stride,
                                                                                uint64_t rows, uint64_t columns, uint64_t length,
                                                                                unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_grouped_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual,
                                                residual_stride, rows, columns, length, overflowed);
}
static void nn_nvidia_cuda12__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                                const uint16_t* values, uint64_t values_stride,
                                                                                const uint16_t* weight, uint64_t weight_stride,
                                                                                const uint16_t* residual, uint64_t residual_stride,
                                                                                uint64_t rows, uint64_t columns, uint64_t length,
                                                                                unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_grouped_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual,
                                                residual_stride, rows, columns, length, overflowed);
}

/* ══ ⭐ THE int8 GEMV AT 4 BITS — a warp a row ═════════════════════════════════════════════════════════════════════════
 * nn's definition (`nn/gpu/kernels/kernels.cuh`, `rows_i8`): `x` quantised in blocks of 32 columns (nn's
 * `zzabi_quantise`), each block's int8 products with the int8 levels summed in int32 — exact — then the block's float scale,
 * and the row's scale / 127 once the parts are summed. nn's body gives a row a block of 256 lanes, a lane a block of 32
 * columns at a time, each code decoded alone. Here, as amd_rocm6_wave64's `int8_rows4`: a warp a row, eight rows a block,
 * a lane's blocks `l, l + 32, …` of `x` quantised once a kernel and held in registers, and four codes a step decoded into
 * four int8 levels by two `__byte_perm`s over the sixteen levels held in four registers — AMD's `v_perm_b32`, whose CUDA
 * form takes its selectors as nibbles, so a row's 16 bits of codes are the selector as they stand — and multiplied by
 * `__dp4a`. The products are exact; the parts are added in the lane's blocks' order and then by the warp's butterfly, so
 * the sum's last bits are this kernel's own, as AMD's are. Whole blocks of 32 columns up to 32 · 32 · `INT8_HELD`, codes
 * on eight bytes, the rows and scales the rooms hold; anything else is nn's. */
#define NVIDIA_CUDA12__ZZPRIVATE_INT8_HELD  8u         /* blocks of x a lane holds: up to 32 · 8 · 32 = 8192 columns */
#define NVIDIA_CUDA12__ZZPRIVATE_INT8_WARPS 8u
/* The int8 levels of four codes — 16 bits of a row, low nibble first — packed as four bytes. */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_levels4_i8(const uint32_t* lev, uint32_t codes) {
    const uint32_t sel = codes & 0x7777u, t = (codes >> 3) & 0x1111u;
    const uint32_t top = ((t & 0x1u) | ((t & 0x10u) << 4) | ((t & 0x100u) << 8) | ((t & 0x1000u) << 12)) * 0xFFu;
    const uint32_t low = __byte_perm(lev[0], lev[1], sel), high = __byte_perm(lev[2], lev[3], sel);
    return (low & ~top) | (high & top);
}
#define NVIDIA_CUDA12__ZZPRIVATE_INT8_BOUNDS __launch_bounds__(256)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_INT8_BOUNDS void nvidia_cuda12__zzprivate_int8_4(uint16_t* out, const uint8_t* weights, const uint8_t* scales,
                                                                               const uint16_t* values, uint64_t rows, uint64_t cols,
                                                                               unsigned int* overflowed) {
    const int8_t* table = nn_base__turboquant__levels_int8(4u);
    uint32_t lev[4];
#pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w)
        lev[w] = (uint32_t)(uint8_t)table[4u * w] | ((uint32_t)(uint8_t)table[4u * w + 1u] << 8)
               | ((uint32_t)(uint8_t)table[4u * w + 2u] << 16) | ((uint32_t)(uint8_t)table[4u * w + 3u] << 24);
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t warp = (uint32_t)nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint64_t blocks = cols / 32u, row_bytes = cols / 2u;
    uint32_t q[NVIDIA_CUDA12__ZZPRIVATE_INT8_HELD][8];
    float s[NVIDIA_CUDA12__ZZPRIVATE_INT8_HELD];
#pragma unroll
    for (uint32_t k = 0u; k < NVIDIA_CUDA12__ZZPRIVATE_INT8_HELD; ++k) {
        const uint64_t b = lane + (uint64_t)k * NVIDIA_CUDA12__ZZPACKAGE_WARP;
        s[k] = b < blocks ? nn_base__turboquant__quantise(values, b * 32u, q[k]) : 0.0f;
    }
    for (uint64_t r = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_INT8_WARPS + warp; r < rows;
         r += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_INT8_WARPS) {
        const uint8_t* row = weights + r * row_bytes;
        float part = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < NVIDIA_CUDA12__ZZPRIVATE_INT8_HELD; ++k) {
            const uint64_t b = lane + (uint64_t)k * NVIDIA_CUDA12__ZZPACKAGE_WARP;
            if (b < blocks) {
                const uint64_t* codes = (const uint64_t*)(const void*)(row + b * 16u);    /* 32 columns: 16 bytes */
                int acc = 0;
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint64_t c = codes[e];
#pragma unroll
                    for (uint32_t f = 0u; f < 4u; ++f)
                        acc = __dp4a((int)nvidia_cuda12__zzprivate_levels4_i8(lev, (uint32_t)(c >> (16u * f)) & 0xFFFFu),
                                     (int)q[k][4u * e + f], acc);
                }
                part += (float)acc * s[k];
            }
        }
        part = nvidia_cuda12__zzpackage_warp_sum(part);
        if (lane == 0u) {
            const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ull] | ((uint32_t)scales[r * 2ull + 1ull] << 8)));
            out[r] = nvidia_cuda12__zzpackage_to_half(part * scale / 127.0f, overflowed);
        }
    }
}
/* The blocks the card holds at once, asked once a card: a block quantises its lanes' `x` once, so a grid larger than the
 * card holds would quantise it again for every block that waits. 0 where they cannot be asked. */
static inline uint64_t nvidia_cuda12__zzprivate_int8_resident(void) {
    static int sms[64], blocks[64];
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64) return 0u;
    if (sms[d] == 0 && cudaDeviceGetAttribute(&sms[d], cudaDevAttrMultiProcessorCount, d) != cudaSuccess) sms[d] = 0;
    if (blocks[d] == 0 && cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks[d], nvidia_cuda12__zzprivate_int8_4,
                              NVIDIA_CUDA12__ZZPRIVATE_INT8_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, 0) != cudaSuccess) blocks[d] = 0;
    return sms[d] > 0 && blocks[d] > 0 ? (uint64_t)sms[d] * (uint64_t)blocks[d] : 0u;
}
static void nn_nvidia_cuda12__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                         uint64_t scales_room, const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t columns,
                                                         unsigned int* overflowed) {
    const uint64_t row_bytes = columns * bits / 8u;
    if (bits != 4u || columns == 0u || columns % 32u != 0u || columns > 32u * NVIDIA_CUDA12__ZZPACKAGE_WARP * NVIDIA_CUDA12__ZZPRIVATE_INT8_HELD
     || ((uint64_t)(uintptr_t)weights) % 8u != 0u || rows > weights_room / row_bytes || rows > scales_room / 2u) {
        nn_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed);
        return;
    }
    if (rows == 0u) return;
    const uint64_t want = (rows + NVIDIA_CUDA12__ZZPRIVATE_INT8_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_INT8_WARPS;
    const uint64_t most = nvidia_cuda12__zzprivate_int8_resident();
    const uint64_t cap = most != 0u && most < NN__KERNELS__BLOCKS_MAX ? most : NN__KERNELS__BLOCKS_MAX;
    const uint32_t blocks = (uint32_t)(want < cap ? want : cap);
    void* args[] = { &out, &weights, &scales, &values, &rows, &columns, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof weights, sizeof scales, sizeof values, sizeof rows, sizeof columns, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_int8_4, "nvidia_cuda12__zzprivate_int8_4", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_INT8_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 7u);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_TURBOQUANT_CUH */
