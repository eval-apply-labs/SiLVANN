#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_KERNELS_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_KERNELS_CUH
/* ══ WHAT THE OVERRIDES SHARE — nvidia_cuda12 ═════════════════════════════════════════════════════════════════════════
 * What more than one file beside this is written with: the warp's width and the tensor cores' one product, as nn's
 * bodies share theirs in `nn/gpu/kernels/kernels.cuh`. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include <stdlib.h>         /* getenv, for the order's arm */

#define NVIDIA_CUDA12__ZZPACKAGE_WARP 32u

/* ⭐ A FLOAT AS THE HALF AN OUTPUT HOLDS — nn's `zzabi_to_half`, the same bits and the same fault word, without its
 *   branches where the answer is a normal half: a float from 2^-14 up to 65520 is a normal half, rounded to nearest even
 *   at the 13th bit of its mantissa, in integers on the float's bits; anything else, and so every subnormal, zero,
 *   infinity, NaN and overflow, is nn's own conversion. amd_rocm6_wave64's `zzpackage_to_half`, the same integers —
 *   `MEASURED` there over all 2^32 floats, 0 halves and 0 fault words apart from nn's; `REASONED` the same here, since only
 *   integer arithmetic on the float's bits decides it. ⛔ NOT `__float2half_rn`, though it rounds the same way: a multiply
 *   before a conversion may then be folded into one rounding where nn's has two, and integers cannot be folded. */
static __device__ __forceinline__ uint16_t nvidia_cuda12__zzpackage_to_half(float f, unsigned int* overflowed) {
    const uint32_t u = __float_as_uint(f), a = u & 0x7FFFFFFFu;
    if (a - 0x38800000u < 0x477FF000u - 0x38800000u)    /* 2^-14 <= |f| < 65520 */
        return (uint16_t)(((u >> 16) & 0x8000u) | (((a + 0x0FFFu + ((a >> 13) & 1u)) >> 13) - (112u << 10)));
    return nn_base__half__from_float(f, overflowed);
}

/* The sum of `v` over the warp's 32 lanes, handed to every lane: partners one lane apart, then two, … then sixteen — the
 * pairs of the block's fold over those 32 lanes, so the same float the fold makes of them. */
static __device__ __forceinline__ float nvidia_cuda12__zzpackage_warp_sum(float vector) {
#pragma unroll
    for (uint32_t m = 1u; m < NVIDIA_CUDA12__ZZPACKAGE_WARP; m <<= 1) vector += __shfl_xor_sync(0xFFFFFFFFu, vector, (int)m);
    return vector;
}

/* ⭐ THE TENSOR CORES' PRODUCT: `c += A · B`, A sixteen rows by sixteen columns of halves, B sixteen columns by eight of
 *   halves, `c` sixteen by eight floats — `mma.sync.aligned.m16n8k16`, the warp's 32 lanes each holding a part of every
 *   operand. Lane `4g + t` holds, of A, rows `g` and `g + 8` at columns `2t, 2t + 1` (`a0`, `a1`) and `2t + 8, 2t + 9`
 *   (`a2`, `a3`), two halves a register, the lower column low; of B, columns `g` at the same rows (`b0`, `b1`); of `c`,
 *   rows `g` (`c[0]`, `c[1]`) and `g + 8` (`c[2]`, `c[3]`) at columns `2t` and `2t + 1`. The products of two halves are
 *   exact in a float; the order the tensor core adds them in is its own.
 * ⛳ TURING (`sm_75`) HAS NO k16 SHAPE: there it is the same product as two k8 steps, the first eight columns and then the
 *   last eight. `REASONED` from the PTX ISA's fragment layouts; the family is tested on `sm_120` only.
 * ⭐ VOLTA (`sm_70`, NN-235) HAS ONLY m8n8k4: each of the warp's four quad-pairs (lanes 4q … 4q+3 and 4q+16 … 4q+19) an
 *   8 × 8 × 4 product of its own, a lane holding a whole row of its A (rows u and 4 + u of the quad-pair's lanes u and
 *   16 + u) and a whole column of its B the same way, and of D, at r = (u & 1) + 4·hi and b = 2·(u >> 1), rows r and r + 2
 *   at columns b, b + 1, b + 4, b + 5 — `MEASURED` on a Tesla V100-SXM2 (test/src_volta_mma_probe.cu: every one of 256
 *   random products the layout's within 7.6e-4, measurements/2026-11-30_volta_cuda_runpod.md). So the product here is two
 *   of them: quad-pair q takes rows 8·(q >> 1) … and the k-blocks (q & 1) and (q & 1) + 2, its A row and B column shuffled
 *   from the lanes that hold them; the two quad-pairs of a row block add their sums, and each lane takes its four outputs
 *   from where they landed. */
static __device__ __forceinline__ void nvidia_cuda12__zzpackage_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                                     uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    uint32_t L;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(L));                 /* the lane, whatever the block's shape */
    const uint32_t u = L & 3u, hi = L >> 4, q = (L >> 2) & 3u, R = q >> 1, odd = q & 1u;
    const uint32_t ra = u + 4u * hi;                           /* this lane's row of A and column of B in its quad-pair */
    const int sa = (int)(4u * ra + 2u * odd), sb = (int)(4u * ra + 2u * odd);
    float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (uint32_t step = 0u; step < 2u; ++step) {
        /* k-block (q & 1) + 2·step: its four columns of A row 8R + ra, two lanes' registers — a0/a1 below column 8, a2/a3 past */
        const uint32_t lo_r0 = step == 0u ? a0 : a2, lo_r1 = step == 0u ? a1 : a3;
        const uint32_t x00 = __shfl_sync(0xFFFFFFFFu, lo_r0, sa), x01 = __shfl_sync(0xFFFFFFFFu, lo_r0, sa + 1);
        const uint32_t x10 = __shfl_sync(0xFFFFFFFFu, lo_r1, sa), x11 = __shfl_sync(0xFFFFFFFFu, lo_r1, sa + 1);
        const uint32_t xa = R == 0u ? x00 : x10, xb = R == 0u ? x01 : x11;
        const uint32_t bb = step == 0u ? b0 : b1;
        const uint32_t ya = __shfl_sync(0xFFFFFFFFu, bb, sb), yb = __shfl_sync(0xFFFFFFFFu, bb, sb + 1);
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                     "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                     : "r"(xa), "r"(xb), "r"(ya), "r"(yb));
    }
    /* the row block's two quad-pairs, the k-blocks each summed, add theirs: quad-pair q ^ 1 is four lanes away */
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) d[i] += __shfl_xor_sync(0xFFFFFFFFu, d[i], 4);
    /* this lane's outputs: C[g][2t, 2t + 1] from quad-pair 0's lane at u = (g & 1) + 2·(t & 1), hi = g >> 2, registers j, j + 1
     *   with j = 2·((g >> 1) & 1) + 4·(t >> 1) — and C[g + 8][…] from quad-pair 2's; each lane sends every pair, a round a pair */
    const uint32_t g = L >> 2, t = L & 3u;
    const int src0 = (int)(((g & 1u) + 2u * (t & 1u)) + 16u * (g >> 2)), src1 = src0 + 8;
    const uint32_t want = ((g >> 1) & 1u) + 2u * (t >> 1);    /* the pair: registers 2·want, 2·want + 1 */
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const float p0 = __shfl_sync(0xFFFFFFFFu, d[2u * k], src0), p1 = __shfl_sync(0xFFFFFFFFu, d[2u * k + 1u], src0);
        const float p2 = __shfl_sync(0xFFFFFFFFu, d[2u * k], src1), p3 = __shfl_sync(0xFFFFFFFFu, d[2u * k + 1u], src1);
        if (k == want) { c[0] += p0; c[1] += p1; c[2] += p2; c[3] += p3; }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a2), "r"(a3), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

/* ⭐ THE 4-BIT LEVELS IN REGISTERS (NN-168) — nn's sixteen levels (`nn_base__turboquant__levels(4)`) as two tables of
 *   bytes, four registers each: `tl` their low bytes, `th` their high bytes, level `4w + b` at byte `b` of word `w`. A word's
 *   eight 4-bit codes become four A registers by byte permutes alone — no table in shared memory, no load to wait for.
 *   `__byte_perm` reads a selector nibble's low three bits, so a code `k` picks byte `k & 7` from levels 0-7 and from
 *   levels 8-15 alike, and a third permute takes the one its top bit names (llama.cpp's 16-entry table, a byte table a
 *   half). Pair `i` is the levels of codes `2i` and `2i + 1`, the lower code's in the low half: the register the
 *   pair table gave for byte `i`. The levels are nn's, bit for bit. `MEASURED` the door bench on a B200 (sm_100,
 *   measurements/2026-11-08_nn168_levels_in_registers_b200.md): where every lane looked a byte up in a 256-entry table
 *   in shared memory, the 27B's MLP gate and up at 4 bits moved 1.15 TB/s; with the codes used raw (no lookup, wrong
 *   answers) 2.15; the table copied once a bank (no conflict) 0.96-1.20; looked up in registers 1.41. */
static __device__ __forceinline__ void nvidia_cuda12__zzpackage_levels4(uint32_t tl[4], uint32_t th[4]) {
    const uint16_t* lev4 = nn_base__turboquant__levels(4u);
#pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        tl[w] = th[w] = 0u;
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            tl[w] |= (uint32_t)(lev4[4u * w + b] & 0xFFu) << (8u * b);
            th[w] |= (uint32_t)(lev4[4u * w + b] >> 8) << (8u * b);
        }
    }
}
static __device__ __forceinline__ void nvidia_cuda12__zzpackage_levels4_pairs(uint32_t query, const uint32_t tl[4], const uint32_t th[4],
                                                                              uint32_t h[4]) {
    const uint32_t upper = 0x32103210u | ((query & 0x88888888u) >> 1);  /* a code's byte from the upper eight where its top bit is set */
    uint32_t lo[2], hi[2];
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t sh = 16u * i;
        lo[i] = __byte_perm(__byte_perm(tl[0], tl[1], query >> sh), __byte_perm(tl[2], tl[3], query >> sh), upper >> sh);
        hi[i] = __byte_perm(__byte_perm(th[0], th[1], query >> sh), __byte_perm(th[2], th[3], query >> sh), upper >> sh);
    }
    h[0] = __byte_perm(lo[0], hi[0], 0x5140u); h[1] = __byte_perm(lo[0], hi[0], 0x7362u);
    h[2] = __byte_perm(lo[1], hi[1], 0x5140u); h[3] = __byte_perm(lo[1], hi[1], 0x7362u);
}

/* ⭐ THE TILES' ORDER (NN-328): tile `b` of a GEMM of `bands` bands of matrix rows by `along` tiles of pairs, as `*band`, `*at`. The
 *   bands go in groups of `group`; within a group the band moves fastest, then the pairs' tile, so the blocks running at once
 *   share a few bands' rows and a few tiles of `x`, and each tile of `x` is read once a group, not once a band. `group` 1 is
 *   the bands one at a time with the pairs fastest. The order decides only which block answers a tile when, never a tile's
 *   sums, so every group gives the same bytes. `MEASURED` the reason (the Precision, RTX 5060 Ti, Nsight Compute, NN-328): with
 *   the pairs fastest, wo_b's 5,120 × 8,192 at 8,192 pairs read 5.3 GB from DRAM a call in the fast tile and 2.6 GB in the int8
 *   tile — its `x` once a band — against 0.76 and 0.06 GB at 2,048 pairs, where `x` sits in the 32 MB L2. */
static __host__ __device__ __forceinline__ void nvidia_cuda12__zzpackage_tile_at(uint64_t b, uint64_t along, uint64_t bands, uint64_t group,
                                                                                 uint64_t* at, uint64_t* band) {
    const uint64_t g = group > 0u ? group : 1u, per = g * along, first = (b / per) * g;
    const uint64_t here = bands - first < g ? bands - first : g, i = b % per;
    *band = first + i % here; *at = i / here;
}
/* The group for a GEMM whose `x` is `x_bytes` over `bands` bands: 1 while all of `x` fits in three quarters of the card's L2 — the
 *   pairs fastest then read each operand once, `x` staying while each band's rows go past them in the rest — else 4 bands.
 *   `MEASURED` (the Precision, RTX 5060 Ti, 32 MB of L2, PEAK_SWEEP's seven shapes at 512 – 16,384 pairs,
 *   measurements/2026-12-23_nn328_cuda_large_precision.md): against the best of the groups 1, 4, 8, 16 and half the L2's worth of
 *   bands at each of the 84 points, this rule is within 4 % everywhere; `x` the whole L2 with the pairs fastest, 0.89; half the
 *   L2's worth of bands, 32 – 102, as little as 0.54. The L2 asked once a device. */
static inline uint64_t nvidia_cuda12__zzpackage_tile_group(uint64_t x_bytes, uint64_t bands) {
    static int known[64], l2[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 1u;
    if (!known[dev]) {
        if (cudaDeviceGetAttribute(&l2[dev], cudaDevAttrL2CacheSize, dev) != cudaSuccess) l2[dev] = 0;
        known[dev] = 1;
    }
    uint64_t g = l2[dev] > 0 && x_bytes > (uint64_t)l2[dev] / 4u * 3u ? 4u : 1u;
    return g < bands ? g : (bands > 0u ? bands : 1u);
}

/* ⭐ SIXTEEN BYTES INTO SHARED MEMORY WITHOUT A REGISTER — `cp.async`, Ampere's (`sm_80`) and on: the copy is issued and
 *   the lane goes on; `copies_issued` closes the lane's copies so far into a group, and `copies_landed` waits until at
 *   most `pending` groups (0 or 1) are still on their way. `valid` false writes sixteen zero bytes and reads nothing.
 *   Both addresses on sixteen bytes. On Turing there is no such copy: the lane loads and stores, and the waits are empty. */
static __device__ __forceinline__ void nvidia_cuda12__zzpackage_copy16(void* shared, const void* global, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t at = (uint32_t)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(at), "l"(global), "r"(valid ? 16u : 0u) : "memory");
#else
    *(uint4*)shared = valid ? *(const uint4*)global : make_uint4(0u, 0u, 0u, 0u);
#endif
}
static __device__ __forceinline__ void nvidia_cuda12__zzpackage_copies_issued(void) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
static __device__ __forceinline__ void nvidia_cuda12__zzpackage_copies_landed(uint32_t pending) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (pending == 0u) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    else               asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#else
    (void)pending;
#endif
}

/* NN-290's tree over a warp's 64 partials, lane j holding partials 2j and 2j + 1: partial[i] += partial[i + h] for h = 32,
 * 16, 8, 4, 2 by the shuffles, then partial 0 + partial 1 — the sum on lane 0 (the GEMV's dots, the norms' squares). */
static __device__ __forceinline__ float nvidia_cuda12__zzpackage_up_tree(float a[2]) {
#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1) {
        a[0] += __shfl_down_sync(0xFFFFFFFFu, a[0], (int)off);
        a[1] += __shfl_down_sync(0xFFFFFFFFu, a[1], (int)off);
    }
    return a[0] + a[1];
}

/* ⭐ A WARP's SUM IN nn's ORDER (NN-290 1a, ▶ nn's `nn__reduce__zzpackage_stream` and `_partials`): units of `PER` elements
 *   (two where every operand is a half, else one), unit u onto partial u mod 64, each partial a chain of fused multiply-adds
 *   from +0 taking its units in order and a unit's elements in order, then the halving tree. Lane `l` chains partials l and
 *   l + 32 — units l + 64k and l + 32 + 64k, the warp's loads side by side — adds them as the tree's first step does, and
 *   the shuffles 16, 8 … 1 apart are the tree's other five; lane 0 holds the sum. `FOLD` is where nn's body passes values
 *   through the block's fold, whose zeros make a −0 +0 and leave every other value as it is: 0 nowhere (a lone lane's
 *   reduction, `stream`), 1 the tree's eight values after its step 8 (`partials` over eight lanes or more, its spread),
 *   2 every partial before the tree (`close`). The terms (`KIND`): */
#define NVIDIA_CUDA12__ZZPACKAGE_ORDER_DOT            0u   /* a · b, both halves: units of two */
#define NVIDIA_CUDA12__ZZPACKAGE_ORDER_SQUARES        1u   /* a · a, a half: units of two */
#define NVIDIA_CUDA12__ZZPACKAGE_ORDER_SUM            2u   /* a · 1, a half: units of two */
#define NVIDIA_CUDA12__ZZPACKAGE_ORDER_DOT_FLOAT      3u   /* a half · b float: units of one */
#define NVIDIA_CUDA12__ZZPACKAGE_ORDER_SQUARES_FLOAT  4u   /* a · a, a float: units of one */
#define NVIDIA_CUDA12__ZZPACKAGE_ORDER_DEVIATIONS     5u   /* (a half − m)², the difference rounded: units of one */
template <uint32_t KIND>
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_order_term(const uint16_t* a, const float* af, const uint16_t* b,
                                                                             const float* bf, float m, uint64_t i, float chain) {
    if (KIND == NVIDIA_CUDA12__ZZPACKAGE_ORDER_DOT) return __fmaf_rn(nn__silicon__half_to_float(a[i]), nn__silicon__half_to_float(b[i]), chain);
    if (KIND == NVIDIA_CUDA12__ZZPACKAGE_ORDER_SQUARES) { const float v = nn__silicon__half_to_float(a[i]); return __fmaf_rn(v, v, chain); }
    if (KIND == NVIDIA_CUDA12__ZZPACKAGE_ORDER_SUM) return __fmaf_rn(nn__silicon__half_to_float(a[i]), 1.0f, chain);
    if (KIND == NVIDIA_CUDA12__ZZPACKAGE_ORDER_DOT_FLOAT) return __fmaf_rn(nn__silicon__half_to_float(a[i]), bf[i], chain);
    if (KIND == NVIDIA_CUDA12__ZZPACKAGE_ORDER_SQUARES_FLOAT) { const float v = af[i]; return __fmaf_rn(v, v, chain); }
    const float d = __fsub_rn(nn__silicon__half_to_float(a[i]), m);
    return __fmaf_rn(d, d, chain);
}
template <uint32_t KIND, uint32_t FOLD>
static __device__ __forceinline__ float nvidia_cuda12__zzpackage_order_sum(const uint16_t* a, const float* af, const uint16_t* b,
                                                                            const float* bf, float m, uint64_t n) {
    const uint64_t PER = KIND <= NVIDIA_CUDA12__ZZPACKAGE_ORDER_SUM ? 2u : 1u;
    const uint32_t l = (uint32_t)threadIdx.x % NVIDIA_CUDA12__ZZPACKAGE_WARP;
    float lo = 0.0f, hi = 0.0f;
#pragma unroll 4
    for (uint64_t u = 0u; u * PER < n; u += 64u) {
        const uint64_t i0 = (u + l) * PER, i1 = (u + l + 32u) * PER;
        if (i0 < n) {
            lo = nvidia_cuda12__zzprivate_order_term<KIND>(a, af, b, bf, m, i0, lo);
            if (PER == 2u && i0 + 1u < n) lo = nvidia_cuda12__zzprivate_order_term<KIND>(a, af, b, bf, m, i0 + 1u, lo);
        }
        if (i1 < n) {
            hi = nvidia_cuda12__zzprivate_order_term<KIND>(a, af, b, bf, m, i1, hi);
            if (PER == 2u && i1 + 1u < n) hi = nvidia_cuda12__zzprivate_order_term<KIND>(a, af, b, bf, m, i1 + 1u, hi);
        }
    }
    if (FOLD == 2u) { lo = __fadd_rn(lo, 0.0f); hi = __fadd_rn(hi, 0.0f); }
    float sum = __fadd_rn(lo, hi);
#pragma unroll
    for (uint32_t s = 16u; s >= 1u; s >>= 1) {
        sum = __fadd_rn(sum, __shfl_down_sync(0xFFFFFFFFu, sum, (int)s));
        if (FOLD == 1u && s == 8u) sum = __fadd_rn(sum, 0.0f);
    }
    return sum;
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_KERNELS_CUH */
