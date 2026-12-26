#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_INT8_FAST_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_INT8_FAST_CUH
/* ══ fastGEMMint8 (NN-314) — tqint8 × tqint8 ON THE TENSOR CORES, nn's BYTES — nvidia_cuda12 ═══════════════════════════════
 * nn's doors `nn__matrix__matrix_multiply_fast_int8_tq{8,4}_tqfp16_fp16` and `nn__expert__rows_sum_fast_int8_tq{8,4}` (▶ nn's
 *   kernels.cuh `fast_int8`): each pair's vector in tqint8 (one scale a vector, `s_a = m / 127`), the codes' int8 levels with the
 *   row's `s_b = s_r / 127`, an exact int32 sum, then `half((s_b · s_a) · sum)` — or, for the downs, onto `acc` with the pick's
 *   weight. The integers are exact in any order and the float steps are nn's own functions, so every answer here is nn's body's
 *   bytes.
 * What is this family's own:
 *   · the pairs' vectors quantised once a call into a scratch of the card's (`int8_quantise`, a block a vector);
 *   · a tq8 matrix staged once as its int8 levels and its rows' `s_b` (`int8_stage8`), kept by its codes' address until the
 *     buffer holding them is freed (▶ sys.cuh's `released` hook) — the staging the contract places at load, made at the
 *     matrix's first call here. `MEASURED` (the Precision, t8e.cu, 2026-12-21): expanding 8-bit codes on chip through a 256-byte
 *     table in shared memory runs 0.55 – 0.75 of the staged tile, so 8 bits stage;
 *   · a tq4 matrix stays 4 bits: a slice's codes are loaded into registers a slice ahead, expanded by three byte permutes a
 *     four codes against nn's 4-bit int8 levels held in four registers, and stored to shared memory as int8 while the
 *     previous slice's products run (`MEASURED` 0.83 – 1.00 of cuBLASLt over the expanded levels,
 *     measurements/2026-12-21_cuda_tqint8_gemm_precision.md ②);
 *   · the tile (`int8_tile`): both operands in shared memory by `cp.async` (or the expansion), 64 bytes a row a slice in four
 *     swizzled 16-byte pieces, `ldmatrix` fragments double-buffered across the k steps, `mma.m16n8k32.s8.s8.s32`, the halves
 *     written through shared memory 16 bytes at a time. Three shapes, by the card's multiprocessors (▶ `int8_plan`): 128 × 128
 *     (4 warps of 64 × 64, 3 stages, two blocks a multiprocessor) where its blocks fill the card's waves, else 64 × 128 or
 *     64 × 64 (4 stages). `MEASURED` 0.92 – 1.10 of cuBLASLt on every shape tested, ibid ①.
 * Ampere (`sm_80`) and on: `cp.async` and the k32 integer product. Before it, and on every shape these do not fit, nn's body. */

#include <stdint.h>
#include <stdlib.h>         /* getenv, for the arm */
#include "kernels.cuh"      /* the warp, the half's conversion, the copies */
#include "expert.cuh"       /* the rows doors the arm sits in front of */

#define NVIDIA_CUDA12__ZZPRIVATE_I8_BK 64u          /* the int8 columns a slice */
#define NVIDIA_CUDA12__ZZPRIVATE_I8_LANES 128u      /* lanes a tile's block: 4 warps */
#define NVIDIA_CUDA12__ZZPRIVATE_I8_QLANES 256u     /* lanes a quantising block */
#define NVIDIA_CUDA12__ZZPRIVATE_I8_QUANTISE_BOUNDS __launch_bounds__(256)
#define NVIDIA_CUDA12__ZZPRIVATE_I8_TILE_BOUNDS __launch_bounds__(128)   /* every shape's 4 warps */

typedef struct nvidia_cuda12__int8_job {
    const int8_t* x;          /* the pairs' tqint8 values, pair p at p · K */
    const float* sx;          /* s_a, a pair */
    const uint8_t* w;         /* 8 bits: the staged levels, N × K; 4 bits: the codes, N × K/2 */
    const float* sw;          /* 8 bits: the staged s_b, a row; 4 bits: none */
    const uint8_t* scales;    /* 4 bits: the rows' halves */
    const uint32_t* rows;     /* the pairs: x's row, out's row */
    const uint16_t* weight;   /* the downs' weights, by x's row */
    uint16_t* out;
    float* acc;
    unsigned int* over;
    uint32_t M, N, K, out_rows, tm, tn;
    uint32_t vec16;           /* out's rows on 16 bytes: 16-byte stores */
    uint32_t group;           /* the tiles' order: weight bands a group (▶ kernels.cuh's `tile_at`); 0 or 1, the pairs fastest */
} nvidia_cuda12__int8_job;

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define NVIDIA_CUDA12__ZZPRIVATE_I8_ON 1
#else
#define NVIDIA_CUDA12__ZZPRIVATE_I8_ON 0
#endif

/* ⭐ THE QUANTISING — pair `p`'s vector, `values` row `rows[2p]` (or row `p` with no pairs, a GEMV's one vector), as nn's body makes it: its largest magnitude (a half's, an
 *   infinity or a NaN not a scale), `s_a = m / 127`, each value `x · (127 / m)` rounded half away from zero. A block a vector;
 *   the warps' largest through shared memory, one wait every lane reaches, then the values (`STAGING`'s `int8_quantise`).
 *   A vector of whole sixteens of columns, at most `I8_HELD` of them a lane, on 16 bytes is read once: each lane loads its
 *   sixteens' halves by 16 bytes into registers, takes their largest, and after the wait writes their int8 values 16 bytes at a
 *   time from the registers. Any other vector reads its halves twice, two bytes a lane. The largest of the same halves and the
 *   same functions on each: the same bytes either way. `MEASURED` on the RTX 5060 Ti (Nsight Systems' kernel times,
 *   measurements/2026-12-24_nn331_step2_cuda_int8_precision.md): 16,384 vectors of 5,120 columns in 608 µs, ~414 GB/s of the
 *   card's 448; 8,192 in 285 µs, ~439. */
#define NVIDIA_CUDA12__ZZPRIVATE_I8_HELD 4u         /* sixteens of columns a lane holds: 16,384 columns a block of 256 */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_int8_pair_largest(uint32_t two, uint32_t mx) {
    const uint32_t lo = two & 0x7FFFu, hi = (two >> 16) & 0x7FFFu;
    if (lo > mx && lo < 0x7C00u) mx = lo;
    if (hi > mx && hi < 0x7C00u) mx = hi;
    return mx;
}
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_int8_four(uint32_t a, uint32_t b, float inverse) {
    return ((uint32_t)(uint8_t)(int8_t)nn_base__expert__int8_vector_quantise((uint16_t)(a & 0xFFFFu), inverse))
         | ((uint32_t)(uint8_t)(int8_t)nn_base__expert__int8_vector_quantise((uint16_t)(a >> 16), inverse) << 8)
         | ((uint32_t)(uint8_t)(int8_t)nn_base__expert__int8_vector_quantise((uint16_t)(b & 0xFFFFu), inverse) << 16)
         | ((uint32_t)(uint8_t)(int8_t)nn_base__expert__int8_vector_quantise((uint16_t)(b >> 16), inverse) << 24);
}
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_int8_quantise_one(int8_t* qp, float* sxp, const uint16_t* x, uint64_t columns,
                                                                                 uint32_t* most) {
    const uint32_t lane = threadIdx.x, W = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint64_t sixteens = columns / 16u;
    const bool held = columns % 16u == 0u && sixteens <= (uint64_t)NVIDIA_CUDA12__ZZPRIVATE_I8_HELD * blockDim.x
                   && ((uint64_t)(uintptr_t)x | (uint64_t)(uintptr_t)qp) % 16u == 0u;
    uint4 h[2u * NVIDIA_CUDA12__ZZPRIVATE_I8_HELD];
    uint32_t mx = 0u;
    if (held) {
        const uint4* x16 = (const uint4*)(const void*)x;
#pragma unroll
        for (uint32_t i = 0u; i < NVIDIA_CUDA12__ZZPRIVATE_I8_HELD; ++i) {
            const uint64_t s = lane + (uint64_t)i * blockDim.x;
            if (s < sixteens) {
                h[2u * i] = x16[2u * s];
                h[2u * i + 1u] = x16[2u * s + 1u];
                mx = nvidia_cuda12__zzprivate_int8_pair_largest(h[2u * i].x, mx);
                mx = nvidia_cuda12__zzprivate_int8_pair_largest(h[2u * i].y, mx);
                mx = nvidia_cuda12__zzprivate_int8_pair_largest(h[2u * i].z, mx);
                mx = nvidia_cuda12__zzprivate_int8_pair_largest(h[2u * i].w, mx);
                mx = nvidia_cuda12__zzprivate_int8_pair_largest(h[2u * i + 1u].x, mx);
                mx = nvidia_cuda12__zzprivate_int8_pair_largest(h[2u * i + 1u].y, mx);
                mx = nvidia_cuda12__zzprivate_int8_pair_largest(h[2u * i + 1u].z, mx);
                mx = nvidia_cuda12__zzprivate_int8_pair_largest(h[2u * i + 1u].w, mx);
            }
        }
    } else {
        for (uint64_t c = lane; c < columns; c += blockDim.x) {
            const uint32_t m = (uint32_t)x[c] & 0x7FFFu;
            if (m > mx && m < 0x7C00u) mx = m;
        }
    }
#pragma unroll
    for (uint32_t s = 16u; s >= 1u; s >>= 1) { const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, mx, (int)s); mx = o > mx ? o : mx; }
    if (lane % W == 0u) most[lane / W] = mx;
    __syncthreads();
    uint32_t largest = 0u;
    for (uint32_t w = 0u; w < blockDim.x / W; ++w) largest = most[w] > largest ? most[w] : largest;
    __syncthreads();
    const float inverse = nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(largest));
    if (held) {
        uint4* q16 = (uint4*)(void*)qp;
#pragma unroll
        for (uint32_t i = 0u; i < NVIDIA_CUDA12__ZZPRIVATE_I8_HELD; ++i) {
            const uint64_t s = lane + (uint64_t)i * blockDim.x;
            if (s < sixteens) {
                const uint4 a = h[2u * i], b = h[2u * i + 1u];
                q16[s] = make_uint4(nvidia_cuda12__zzprivate_int8_four(a.x, a.y, inverse), nvidia_cuda12__zzprivate_int8_four(a.z, a.w, inverse),
                                    nvidia_cuda12__zzprivate_int8_four(b.x, b.y, inverse), nvidia_cuda12__zzprivate_int8_four(b.z, b.w, inverse));
            }
        }
    } else {
        for (uint64_t c = lane; c < columns; c += blockDim.x) qp[c] = (int8_t)nn_base__expert__int8_vector_quantise(x[c], inverse);
    }
    if (lane == 0u) *sxp = nn_base__matrix__fast_int8_scale(largest);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_I8_QUANTISE_BOUNDS void nvidia_cuda12__zzprivate_int8_quantise(
        int8_t* q, float* sx, const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t columns) {
    __shared__ uint32_t most[NVIDIA_CUDA12__ZZPRIVATE_I8_QLANES / NVIDIA_CUDA12__ZZPACKAGE_WARP];
    for (uint64_t p = blockIdx.x; p < count; p += gridDim.x)    /* no pairs: the vector itself */
        nvidia_cuda12__zzprivate_int8_quantise_one(q + p * columns, sx + p, values + (rows ? (uint64_t)rows[2u * p] : p) * columns, columns, most);
}

/* ⭐ A CALL'S GROUPS' PAIRS, ONE AFTER ANOTHER: group `i`'s pairs (`rows[i]`, its own pair list) from vector `first[i]` of the
 *   call's tqint8 scratch, so a call of several experts quantises its pairs in one launch. */
typedef struct nvidia_cuda12__int8_spans {
    const uint32_t* rows[NN__EXPERT_GROUPS__MAX];
    uint64_t first[NN__EXPERT_GROUPS__MAX];
    uint64_t count, total;
} nvidia_cuda12__int8_spans;
static __global__ NVIDIA_CUDA12__ZZPRIVATE_I8_QUANTISE_BOUNDS void nvidia_cuda12__zzprivate_int8_quantise_spans(
        int8_t* q, float* sx, const uint16_t* values, nvidia_cuda12__int8_spans spans, uint64_t columns) {
    __shared__ uint32_t most[NVIDIA_CUDA12__ZZPRIVATE_I8_QLANES / NVIDIA_CUDA12__ZZPACKAGE_WARP];
    for (uint64_t v = blockIdx.x; v < spans.total; v += gridDim.x) {
        const uint32_t* rows = spans.rows[0];
        uint64_t first = 0u;
#pragma unroll
        for (uint32_t i = 1u; i < NN__EXPERT_GROUPS__MAX; ++i)
            if (i < spans.count && v >= spans.first[i]) { rows = spans.rows[i]; first = spans.first[i]; }
        nvidia_cuda12__zzprivate_int8_quantise_one(q + v * columns, sx + v, values + (uint64_t)rows[2u * (v - first)] * columns, columns, most);
    }
}

/* A tq8 matrix's staging: each code its int8 level, each row its `s_b`, nn's functions. */
static __global__ void nvidia_cuda12__zzprivate_int8_stage8(int8_t* levels, float* row_scales, const uint8_t* codes, const uint8_t* scales,
                                                     uint64_t rows, uint64_t columns) {
    const int8_t* lv = nn_base__turboquant__levels_int8(8u);
    const uint64_t n = rows * columns, step = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) levels[i] = lv[codes[i]];
    for (uint64_t r = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += step)
        row_scales[r] = nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)scales[2u * r] | ((uint32_t)scales[2u * r + 1u] << 8)));
}

/* Four 4-bit codes (`q`'s low four nibbles) as their four int8 levels: the low three bits pick a byte among levels 0 – 7 and
 *   among 8 – 15, the top bit which. */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_i8_levels4(uint32_t q, const uint32_t tl[4]) {
    const uint32_t sel = q & 0x7777u, upper = 0x3210u | ((q & 0x8888u) >> 1);
    return __byte_perm(__byte_perm(tl[0], tl[1], sel), __byte_perm(tl[2], tl[3], sel), upper);
}
#if NVIDIA_CUDA12__ZZPRIVATE_I8_ON
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_i8_ldsm4(uint32_t r[4], const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_i8_mma(int32_t* c, const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int N>
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_i8_landed(void) { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
/* A row's 64 bytes as four 16-byte pieces, piece `c` of row `r` at its swizzled place: `ldmatrix`'s eight rows meet no bank twice. */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_i8_at(uint32_t r, uint32_t c) {
    return r * 64u + ((c ^ ((r >> 1) & 3u)) * 16u);
}
#endif

/* ⭐ AN ANSWER AS ITS HALF, nn's conversion's bits — the card's `cvt.rn.f16.f32` (round to nearest even, subnormals kept, an
 *   overflow infinite: nn's rounding) with a NaN's payload kept as nn keeps it, and an overflow of a finite answer gathered in
 *   `over` for one write of the fault word a tile. ⛳ NO BRANCH: the family's `zzpackage_to_half` takes nn's conversion where an
 *   answer is not a normal half, and that code beside the tile's accumulators re-plans its registers — `MEASURED` (the Precision,
 *   RTX 5060 Ti, t8d.cu, 2026-12-21): 237 registers and 207 µs for the 4B's gate at 512 pairs, against 255 and 175 µs this way.
 *   `MEASURED` the same bits and fault words as nn's conversion over all 2^32 floats (ibid, `T8_ALL_HALVES`: 0 and 0). */
static __device__ __forceinline__ uint16_t nvidia_cuda12__zzprivate_i8_half(float f, uint32_t& over) {
    const uint32_t u = __float_as_uint(f), a = u & 0x7FFFFFFFu;
    const uint16_t h = __half_as_ushort(__float2half_rn(f));
    over |= (uint32_t)(a >= 0x477FF000u && a < 0x7F800000u);       /* 65520 and up, finite: a half's infinity */
    return a > 0x7F800000u ? (uint16_t)(((u >> 16) & 0x8000u) | 0x7C00u | ((a & 0x7FFFFFu) >> 13) | 0x200u) : h;
}

/* Row `n`'s `s_b`: staged at 8 bits, from its half at 4 (nn's function either way). */
template <bool Q4>
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_i8_scale_of(const nvidia_cuda12__int8_job& j, uint32_t n) {
    if (Q4) return nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)j.scales[2u * n] | ((uint32_t)j.scales[2u * n + 1u] << 8)));
    return j.sw[n];
}

/* The shared memory a tile's shape takes: its stages — each its pairs' and its rows' int8, and with `RAW` its rows' 4-bit codes as
 *   they arrive — or its answers' staging where that is more. */
template <int WM, int WN, int MI, int NI, int ST, bool RAW>
static __host__ __device__ constexpr int nvidia_cuda12__zzprivate_i8_tile_bytes(void) {
    return ST * ((WM * MI * 16 + WN * NI * 8) * 64 + (RAW ? WN * NI * 8 * 32 : 0)) > WM * MI * 16 * (WN * NI * 8 * 2 + 16)
               ? ST * ((WM * MI * 16 + WN * NI * 8) * 64 + (RAW ? WN * NI * 8 * 32 : 0)) : WM * MI * 16 * (WN * NI * 8 * 2 + 16);
}
/* nn's 4-bit int8 levels as four registers of four bytes, for the byte permutes. */
template <bool Q4>
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_i8_table4(uint32_t tl[4]) {
    tl[0] = tl[1] = tl[2] = tl[3] = 0u;
    if (Q4) {
        const int8_t* l4 = nn_base__turboquant__levels_int8(4u);
#pragma unroll
        for (int w = 0; w < 4; ++w)
            tl[w] = (uint32_t)(uint8_t)l4[4 * w] | ((uint32_t)(uint8_t)l4[4 * w + 1] << 8) | ((uint32_t)(uint8_t)l4[4 * w + 2] << 16)
                  | ((uint32_t)(uint8_t)l4[4 * w + 3] << 24);
    }
}

/* ⭐ THE TILE: a block a `BM` × `BN` tile of pairs by weight rows, `ST` slices of 64 columns in flight — tile `b` of `j`'s `tm` ×
 *   `tn`. The waits are a stage's: every lane of the block reaches each, the slices' count the block's alike (`STAGING`'s
 *   `int8_tile`). A 4-bit slice's codes come one of two ways: into registers a slice ahead, expanded as they are stored; or, with
 *   `RAW`, by `cp.async` into the stage's own room for them `ST − 1` slices ahead, as the pairs' do, and expanded in shared memory
 *   the slice before their products — a wait more a slice, for codes in flight `ST − 1` deep. */
template <int WM, int WN, int MI, int NI, int ST, bool Q4, bool RAW>
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_int8_tile_one(const nvidia_cuda12__int8_job& j, uint32_t b, uint8_t* smem,
                                                                             const uint32_t tl[4]) {
#if NVIDIA_CUDA12__ZZPRIVATE_I8_ON
    constexpr int T = WM * WN * 32, BM = WM * MI * 16, BN = WN * NI * 8, BK = 64, PC = BK / 16, KK = BK / 32, ER = BN * 2 + 16;
    constexpr int STAGE = (BM + BN) * BK + (RAW ? BN * BK / 2 : 0);
    static_assert(!RAW || Q4, "the raw codes are 4 bits'");
    constexpr int QC = BK / 32, IT = (BN * QC + T - 1) / T;
    static_assert(NI % 2 == 0, "pairs of n8");
    static_assert(T == (int)NVIDIA_CUDA12__ZZPRIVATE_I8_LANES, "the bounds' 128 lanes");
    static_assert(!Q4 || (BN * QC) % T == 0, "a slice's codes over the block");
    const uint32_t tid = threadIdx.x, lane = tid % 32u, warp = tid / 32u, wm = warp / WN, wn = warp % WN;
    const uint64_t KB = Q4 ? j.K / 2u : j.K;
    const int nk = (int)(j.K / BK);
    {
        uint64_t at = 0u, band = 0u;
        nvidia_cuda12__zzpackage_tile_at(b, j.tm, j.tn, j.group, &at, &band);
        const uint32_t m0 = (uint32_t)at * BM, n0 = (uint32_t)band * BN;
        int32_t acc[MI][NI][4];
#pragma unroll
        for (int a = 0; a < MI; ++a)
#pragma unroll
            for (int c = 0; c < NI; ++c) acc[a][c][0] = acc[a][c][1] = acc[a][c][2] = acc[a][c][3] = 0;
        auto loadA = [&](int kt, int st) {
            uint8_t* As = smem + (size_t)st * STAGE;
            const uint64_t k0 = (uint64_t)kt * BK;
#pragma unroll
            for (uint32_t e = tid; e < (uint32_t)(BM * PC); e += T) {
                const uint32_t r = e / PC, c = e % PC;
                const bool v = m0 + r < j.M;
                nvidia_cuda12__zzpackage_copy16(As + nvidia_cuda12__zzprivate_i8_at(r, c), v ? (const void*)(j.x + (uint64_t)(m0 + r) * j.K + k0 + 16u * c) : (const void*)j.x, v);
            }
            if (!Q4) {
                uint8_t* Bs = As + BM * BK;
#pragma unroll
                for (uint32_t e = tid; e < (uint32_t)(BN * PC); e += T) {
                    const uint32_t r = e / PC, c = e % PC;
                    const bool v = n0 + r < j.N;
                    nvidia_cuda12__zzpackage_copy16(Bs + nvidia_cuda12__zzprivate_i8_at(r, c), v ? (const void*)(j.w + (uint64_t)(n0 + r) * KB + k0 + 16u * c) : (const void*)j.w, v);
                }
            }
        };
        uint4 raw[Q4 && !RAW ? IT : 1];
        auto fetchB = [&](int kt) {
            if (!Q4 || RAW) return;
            const uint64_t q0 = (uint64_t)kt * (BK / 2);
#pragma unroll
            for (int i = 0; i < IT; ++i) {
                const uint32_t e = tid + (uint32_t)i * T, r = e / QC, c = e % QC;
                raw[i] = n0 + r < j.N ? __ldg((const uint4*)(j.w + (uint64_t)(n0 + r) * KB + q0 + 16u * c)) : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto expand16 = [&](uint8_t* Bs, uint32_t r, uint32_t c, uint4 piece) {   /* 32 codes, row r's piece c, as their int8 levels */
            const uint32_t w[4] = { piece.x, piece.y, piece.z, piece.w };
            uint32_t o[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                o[2 * q] = nvidia_cuda12__zzprivate_i8_levels4(w[q], tl);
                o[2 * q + 1] = nvidia_cuda12__zzprivate_i8_levels4(w[q] >> 16, tl);
            }
            *(uint4*)(Bs + nvidia_cuda12__zzprivate_i8_at(r, 2u * c)) = make_uint4(o[0], o[1], o[2], o[3]);
            *(uint4*)(Bs + nvidia_cuda12__zzprivate_i8_at(r, 2u * c + 1u)) = make_uint4(o[4], o[5], o[6], o[7]);
        };
        auto storeB = [&](int st) {
            if (!Q4 || RAW) return;
            uint8_t* Bs = smem + (size_t)st * STAGE + BM * BK;
#pragma unroll
            for (int i = 0; i < IT; ++i) {
                const uint32_t e = tid + (uint32_t)i * T;
                expand16(Bs, e / QC, e % QC, raw[i]);
            }
        };
        auto loadRaw = [&](int kt, int st) {     /* RAW: a slice's codes, 32 bytes a row, as they are */
            if (!RAW) return;
            uint8_t* Rs = smem + (size_t)st * STAGE + (BM + BN) * BK;
            const uint64_t q0 = (uint64_t)kt * (BK / 2);
#pragma unroll
            for (uint32_t e = tid; e < (uint32_t)(BN * QC); e += T) {
                const uint32_t r = e / QC, c = e % QC;
                const bool v = n0 + r < j.N;
                nvidia_cuda12__zzpackage_copy16(Rs + r * (BK / 2) + 16u * c, v ? (const void*)(j.w + (uint64_t)(n0 + r) * KB + q0 + 16u * c) : (const void*)j.w, v);
            }
        };
        auto expandRaw = [&](int st) {           /* RAW: the slice's codes, landed, as int8 levels in its stage */
            if (!RAW) return;
            uint8_t* Bs = smem + (size_t)st * STAGE + BM * BK;
            const uint8_t* Rs = Bs + BN * BK;
#pragma unroll
            for (uint32_t e = tid; e < (uint32_t)(BN * QC); e += T) {
                const uint32_t r = e / QC, c = e % QC;
                expand16(Bs, r, c, *(const uint4*)(Rs + r * (BK / 2) + 16u * c));
            }
        };
        uint32_t af[2][MI][4], bf[2][NI][2];
        auto frags = [&](int st, int kk, int f) {
            const uint8_t* As = smem + (size_t)st * STAGE;
            const uint8_t* Bs = As + BM * BK;
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
                nvidia_cuda12__zzprivate_i8_ldsm4(af[f][mi], As + nvidia_cuda12__zzprivate_i8_at(wm * MI * 16 + mi * 16 + lane % 16u, kk * 2 + lane / 16u));
#pragma unroll
            for (int nj = 0; nj < NI / 2; ++nj) {
                uint32_t r[4];
                nvidia_cuda12__zzprivate_i8_ldsm4(r, Bs + nvidia_cuda12__zzprivate_i8_at(wn * NI * 8 + nj * 16 + (lane / 16u) * 8u + lane % 8u, kk * 2 + (lane / 8u) % 2u));
                bf[f][2 * nj][0] = r[0]; bf[f][2 * nj][1] = r[1]; bf[f][2 * nj + 1][0] = r[2]; bf[f][2 * nj + 1][1] = r[3];
            }
        };
        /* the first ST − 1 slices; a tq4 slice's codes fetched and expanded in place, the next one's fetched ahead */
#pragma unroll
        for (int st = 0; st < ST - 1; ++st) {
            if (st < nk) { loadA(st, st); loadRaw(st, st); fetchB(st); storeB(st); }
            nvidia_cuda12__zzpackage_copies_issued();
        }
        if (Q4 && !RAW && ST - 1 < nk) fetchB(ST - 1);
        if (nk > 0) {
            nvidia_cuda12__zzprivate_i8_landed<ST - 2>();
            if (Q4 && !RAW && ST - 1 < nk) storeB(ST - 1);
            __syncthreads();
            if (RAW) { expandRaw(0); __syncthreads(); }
            if (ST - 1 < nk) { loadA(ST - 1, ST - 1); loadRaw(ST - 1, ST - 1); }
            nvidia_cuda12__zzpackage_copies_issued();
            if (Q4 && !RAW && ST < nk) fetchB(ST);
            frags(0, 0, 0);
        }
        for (int kt = 0; kt < nk; ++kt) {
#pragma unroll
            for (int kk = 0; kk < KK; ++kk) {
                const int f = kk & 1;
                if (kk + 1 < KK) frags(kt % ST, kk + 1, f ^ 1);
                else if (kt + 1 < nk) {
                    nvidia_cuda12__zzprivate_i8_landed<ST - 2>();
                    __syncthreads();
                    if (RAW) { expandRaw((kt + 1) % ST); __syncthreads(); }
                    const int nx = kt + ST;
                    if (nx < nk) { loadA(nx, nx % ST); loadRaw(nx, nx % ST); storeB(nx % ST); }
                    nvidia_cuda12__zzpackage_copies_issued();
                    if (Q4 && !RAW && nx + 1 < nk) fetchB(nx + 1);
                    frags((kt + 1) % ST, 0, f ^ 1);
                }
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni) nvidia_cuda12__zzprivate_i8_mma(acc[mi][ni], af[f][mi], bf[f][ni][0], bf[f][ni][1]);
            }
        }
        nvidia_cuda12__zzprivate_i8_landed<0>();
        __syncthreads();
        /* the answers: `(s_b · s_a) · sum`, nn's function — onto `acc` with the pick's weight, or two halves at a time into shared
         *   memory and then out to the pair's row, 16 bytes at a time where the row allows (a padding row or column's scales 0) */
        const uint32_t g = lane / 4u, t = lane % 4u;
        if (j.acc) {
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const uint32_t p = m0 + wm * MI * 16 + mi * 16 + g + 8u * hh;
                    if (p >= j.M) continue;
                    const float sa = j.sx[p], wp = nn__silicon__half_to_float(j.weight[j.rows[2u * p]]);
                    float* to = j.acc + (uint64_t)j.rows[2u * p + 1u] * j.out_rows;
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const uint32_t n = n0 + wn * NI * 8 + ni * 8 + 2u * t + (uint32_t)e;
                            if (n >= j.N) continue;
                            const float answer = nn_base__matrix__fast_int8_answer(acc[mi][ni][2 * hh + e], nvidia_cuda12__zzprivate_i8_scale_of<Q4>(j, n), sa);
                            to[n] = nn_base__float__add(to[n], nn_base__float__multiply(answer, wp));
                        }
                }
        } else {
            uint32_t over = 0u;
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const uint32_t pr = wm * MI * 16 + mi * 16 + g + 8u * hh, p = m0 + pr;
                    const float sa = p < j.M ? j.sx[p] : 0.0f;
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni) {
                        const uint32_t nr = wn * NI * 8 + ni * 8 + 2u * t, n = n0 + nr;
                        const float s0 = n < j.N ? nvidia_cuda12__zzprivate_i8_scale_of<Q4>(j, n) : 0.0f;
                        const float s1 = n + 1u < j.N ? nvidia_cuda12__zzprivate_i8_scale_of<Q4>(j, n + 1u) : 0.0f;
                        *(uint32_t*)(smem + pr * ER + nr * 2u) =
                            (uint32_t)nvidia_cuda12__zzprivate_i8_half(nn_base__matrix__fast_int8_answer(acc[mi][ni][2 * hh], s0, sa), over)
                          | ((uint32_t)nvidia_cuda12__zzprivate_i8_half(nn_base__matrix__fast_int8_answer(acc[mi][ni][2 * hh + 1], s1, sa), over) << 16);
                    }
                }
            if (over) *j.over = NN__KERNELS__OVERFLOWED;
            __syncthreads();
            constexpr int CH = BN / 8;
            for (uint32_t e = tid; e < (uint32_t)(BM * CH); e += T) {
                const uint32_t r = e / CH, c = e % CH, p = m0 + r, n = n0 + 8u * c;
                if (p >= j.M || n >= j.N) continue;
                uint16_t* to = j.out + (uint64_t)j.rows[2u * p + 1u] * j.out_rows + n;
                if (j.vec16 && n + 8u <= j.N) *(uint4*)to = *(const uint4*)(smem + r * ER + c * 16u);
                else for (uint32_t k = 0u; k < 8u && n + k < j.N; ++k) to[k] = *(const uint16_t*)(smem + r * ER + c * 16u + 2u * k);
            }
        }
        __syncthreads();
    }
#else
    (void)j; (void)b; (void)smem; (void)tl;
#endif
}
/* One matrix's tiles. */
template <int WM, int WN, int MI, int NI, int ST, bool Q4>
static __global__ NVIDIA_CUDA12__ZZPRIVATE_I8_TILE_BOUNDS void nvidia_cuda12__zzprivate_int8_tile(nvidia_cuda12__int8_job j) {
#if NVIDIA_CUDA12__ZZPRIVATE_I8_ON
    __shared__ __align__(128) uint8_t smem[nvidia_cuda12__zzprivate_i8_tile_bytes<WM, WN, MI, NI, ST, false>()];
    uint32_t tl[4];
    nvidia_cuda12__zzprivate_i8_table4<Q4>(tl);
    const uint32_t tiles = j.tm * j.tn;
    for (uint32_t b = blockIdx.x; b < tiles; b += gridDim.x) nvidia_cuda12__zzprivate_int8_tile_one<WM, WN, MI, NI, ST, Q4, false>(j, b, smem, tl);
#else
    (void)j;
#endif
}

/* ⭐ A CALL OF SEVERAL MATRICES (a layer's experts), EVERY TILE OF EVERY GROUP IN ONE LAUNCH: group `i`'s tiles from tile
 *   `first[i]` of the call's, each group its own operands — its pairs' tqint8 vectors and scales, its matrix, its pair list, its
 *   answers — over the call's `K`, weights and fault word. A group's answers are the one-matrix tile's: the integers exact, the
 *   float steps nn's, so a group's bytes are its own call's. */
typedef struct nvidia_cuda12__int8_group {
    const int8_t* x;
    const float* sx;
    const uint8_t* w;
    const float* sw;
    const uint8_t* scales;
    const uint32_t* rows;
    uint16_t* out;
    float* acc;
    uint32_t M, N, tm, tn, first, vec16;
} nvidia_cuda12__int8_group;
typedef struct nvidia_cuda12__int8_groups {
    nvidia_cuda12__int8_job call;
    nvidia_cuda12__int8_group group[NN__EXPERT_GROUPS__MAX];
    uint32_t count, tiles;
} nvidia_cuda12__int8_groups;
template <int WM, int WN, int MI, int NI, int ST, bool Q4, bool RAW>
static __global__ NVIDIA_CUDA12__ZZPRIVATE_I8_TILE_BOUNDS void nvidia_cuda12__zzprivate_int8_tiles(nvidia_cuda12__int8_groups gs) {
#if NVIDIA_CUDA12__ZZPRIVATE_I8_ON
    __shared__ __align__(128) uint8_t smem[nvidia_cuda12__zzprivate_i8_tile_bytes<WM, WN, MI, NI, ST, RAW>()];
    uint32_t tl[4];
    nvidia_cuda12__zzprivate_i8_table4<Q4>(tl);
    for (uint32_t b = blockIdx.x; b < gs.tiles; b += gridDim.x) {
        nvidia_cuda12__int8_job j = gs.call;
        uint32_t first = 0u;
#pragma unroll
        for (uint32_t i = 0u; i < NN__EXPERT_GROUPS__MAX; ++i)
            if (i < gs.count && b >= gs.group[i].first) {
                const nvidia_cuda12__int8_group& g = gs.group[i];
                j.x = g.x; j.sx = g.sx; j.w = g.w; j.sw = g.sw; j.scales = g.scales; j.rows = g.rows; j.out = g.out; j.acc = g.acc;
                j.M = g.M; j.N = g.N; j.out_rows = g.N; j.tm = g.tm; j.tn = g.tn; j.vec16 = g.vec16; first = g.first;
            }
        nvidia_cuda12__zzprivate_int8_tile_one<WM, WN, MI, NI, ST, Q4, RAW>(j, b - first, smem, tl);
    }
#else
    (void)gs;
#endif
}

/* ── THE HOST'S SIDE ─────────────────────────────────────────────────────────────────────────────────────────────────── */

/* ⭐ A tq8 MATRIX's STAGED LEVELS, by its codes' address on its card, until the buffer holding the codes is freed or the codes
 *   are written again. */
typedef struct nvidia_cuda12__int8_staged {
    uint32_t card;
    const uint8_t* codes;
    uint64_t rows, columns;
    int8_t* levels;
    float* row_scales;
} nvidia_cuda12__int8_staged;
#define NVIDIA_CUDA12__ZZPRIVATE_I8_STAGED_MAX 4096u
static nvidia_cuda12__int8_staged nvidia_cuda12__zzprivate_i8_staged[NVIDIA_CUDA12__ZZPRIVATE_I8_STAGED_MAX];
static uint64_t nvidia_cuda12__zzprivate_i8_staged_count = 0u;
static sys_os__lock nvidia_cuda12__zzprivate_i8_lock = SYS_OS__LOCK_INIT;
/* A freed buffer's staged copies go with it: every entry whose codes lie in the buffer's span (the driver's, asked only while
 *   anything is staged), freed once the card has run what was queued (a launch still waiting may read them). The span comes
 *   from the driver's `cuMemGetAddressRange` through the runtime's entry point, so nothing links the driver. It is asked by
 *   version (12.0's, the `_v2` every driver since has; the runtime's call for it from CUDA 12.5), as CUDA 13's runtime answers
 *   the unversioned ask "invalid argument" (`MEASURED` the Precision, 13.5.1). Where the span cannot be learned, every staged
 *   copy goes: a copy kept past its buffer is read for the next matrix staged at the same address and shape. */
typedef int (*nvidia_cuda12__address_range)(unsigned long long* base, size_t* bytes, unsigned long long at);
static nvidia_cuda12__address_range nvidia_cuda12__zzprivate_i8_range(void) {
    static nvidia_cuda12__address_range range = 0;
    if (range) return range;
    void* fn = 0;
    cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
    if (cudaGetDriverEntryPointByVersion("cuMemGetAddressRange", &fn, 12000u, cudaEnableDefault, &found) == cudaSuccess
        && found == cudaDriverEntryPointSuccess)
        range = (nvidia_cuda12__address_range)fn;
    return range;
}
static void nvidia_cuda12__zzprivate_i8_released(void* freed) {
    if (nvidia_cuda12__zzprivate_i8_staged_count == 0u) return;
    const nvidia_cuda12__address_range range = nvidia_cuda12__zzprivate_i8_range();
    unsigned long long base = 0ull;
    size_t bytes = 0u;
    const bool spanned = range && range(&base, &bytes, (unsigned long long)(uintptr_t)freed) == 0;
    sys_os__lock__take(&nvidia_cuda12__zzprivate_i8_lock);
    for (uint64_t i = 0u; i < nvidia_cuda12__zzprivate_i8_staged_count;) {
        const nvidia_cuda12__int8_staged e = nvidia_cuda12__zzprivate_i8_staged[i];
        const unsigned long long codes = (unsigned long long)(uintptr_t)e.codes;
        if (!spanned || (codes >= base && codes < base + bytes)) {
            (void)cudaFree(e.levels);        /* cudaFree waits for the card's queued work first */
            (void)cudaFree(e.row_scales);
            nvidia_cuda12__zzprivate_i8_staged[i] = nvidia_cuda12__zzprivate_i8_staged[--nvidia_cuda12__zzprivate_i8_staged_count];
        } else {
            ++i;
        }
    }
    sys_os__lock__give(&nvidia_cuda12__zzprivate_i8_lock);
}
/* Codes written again take their staged copies with them: every entry whose codes (`rows` × `columns` bytes) meet the span a
 *   copy from the host is about to write. A region's span is carved again for the next matrix with no free between (the bench's
 *   region mode read the old levels for the new codes: `MEASURED` the Precision, three 8-bit checks), as amd_rocm_base drops its
 *   copies of a span written again. */
static void nvidia_cuda12__zzprivate_i8_written(const void* to, size_t bytes) {
    if (nvidia_cuda12__zzprivate_i8_staged_count == 0u || bytes == 0u) return;
    const uint64_t from = (uint64_t)(uintptr_t)to;
    sys_os__lock__take(&nvidia_cuda12__zzprivate_i8_lock);
    for (uint64_t i = 0u; i < nvidia_cuda12__zzprivate_i8_staged_count;) {
        const nvidia_cuda12__int8_staged e = nvidia_cuda12__zzprivate_i8_staged[i];
        const uint64_t codes = (uint64_t)(uintptr_t)e.codes;
        if (codes < from + bytes && from < codes + e.rows * e.columns) {
            (void)cudaFree(e.levels);        /* cudaFree waits for the card's queued work first */
            (void)cudaFree(e.row_scales);
            nvidia_cuda12__zzprivate_i8_staged[i] = nvidia_cuda12__zzprivate_i8_staged[--nvidia_cuda12__zzprivate_i8_staged_count];
        } else {
            ++i;
        }
    }
    sys_os__lock__give(&nvidia_cuda12__zzprivate_i8_lock);
}
/* The staged levels of `rows` × `columns` tq8 codes at `codes`, made on the first call that asks; false where they cannot be. */
static bool nvidia_cuda12__zzprivate_i8_stage(const uint8_t* codes, const uint8_t* scales, uint64_t rows, uint64_t columns, const int8_t** levels,
                                              const float** row_scales) {
    const uint32_t card = sys_nvidia_cuda12__device__bound();
    bool found = false;
    nvidia_cuda12__zzpackage_released = nvidia_cuda12__zzprivate_i8_released;
    nvidia_cuda12__zzpackage_written = nvidia_cuda12__zzprivate_i8_written;
    sys_os__lock__take(&nvidia_cuda12__zzprivate_i8_lock);
    for (uint64_t i = 0u; i < nvidia_cuda12__zzprivate_i8_staged_count && !found; ++i) {
        const nvidia_cuda12__int8_staged* e = &nvidia_cuda12__zzprivate_i8_staged[i];
        if (e->card == card && e->codes == codes && e->rows == rows && e->columns == columns) {
            *levels = e->levels; *row_scales = e->row_scales; found = true;
        }
    }
    if (!found && nvidia_cuda12__zzprivate_i8_staged_count < NVIDIA_CUDA12__ZZPRIVATE_I8_STAGED_MAX) {
        void* made = 0;
        void* scaled = 0;
        if (sys_nvidia_cuda12__memory__allocate(&made, (size_t)(rows * columns)) && sys_nvidia_cuda12__memory__allocate(&scaled, (size_t)(rows * 4u))) {
            int8_t* lv = (int8_t*)made;
            float* rs = (float*)scaled;
            void* args[] = { &lv, &rs, &codes, &scales, &rows, &columns };
            const size_t sizes[] = { sizeof lv, sizeof rs, sizeof codes, sizeof scales, sizeof rows, sizeof columns };
            const uint64_t blocks = (rows * columns / 4u + 255u) / 256u;
            nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_int8_stage8, "nvidia_cuda12__zzprivate_int8_stage8",
                                (uint32_t)(blocks < NN__KERNELS__BLOCKS_MAX ? blocks : NN__KERNELS__BLOCKS_MAX), 256u, args, sizes, 6u);
            nvidia_cuda12__int8_staged* e = &nvidia_cuda12__zzprivate_i8_staged[nvidia_cuda12__zzprivate_i8_staged_count++];
            e->card = card; e->codes = codes; e->rows = rows; e->columns = columns; e->levels = lv; e->row_scales = rs;
            *levels = lv; *row_scales = rs; found = true;
        } else if (made) {
            sys_nvidia_cuda12__memory__free(made);
        }
    }
    sys_os__lock__give(&nvidia_cuda12__zzprivate_i8_lock);
    return found;
}

/* ⭐ THE PAIRS' SCRATCH: their tqint8 values and scales, a card's own, grown as a call needs — the old one freed once the card
 *   has run what was queued over it. */
#define NVIDIA_CUDA12__ZZPRIVATE_I8_CARDS 16u
static uint8_t* nvidia_cuda12__zzprivate_i8_room[NVIDIA_CUDA12__ZZPRIVATE_I8_CARDS];
static uint64_t nvidia_cuda12__zzprivate_i8_room_bytes[NVIDIA_CUDA12__ZZPRIVATE_I8_CARDS];
static uint8_t* nvidia_cuda12__zzprivate_i8_scratch(uint32_t card, uint64_t bytes) {
    if (card >= NVIDIA_CUDA12__ZZPRIVATE_I8_CARDS) return 0;
    if (nvidia_cuda12__zzprivate_i8_room_bytes[card] < bytes) {
        if (nvidia_cuda12__zzprivate_i8_room[card]) { (void)cudaDeviceSynchronize(); sys_nvidia_cuda12__memory__free(nvidia_cuda12__zzprivate_i8_room[card]); }
        nvidia_cuda12__zzprivate_i8_room[card] = 0; nvidia_cuda12__zzprivate_i8_room_bytes[card] = 0u;
        void* made = 0;
        const uint64_t want = bytes + (bytes >> 2);
        if (!sys_nvidia_cuda12__memory__allocate(&made, (size_t)want)) return 0;
        nvidia_cuda12__zzprivate_i8_room[card] = (uint8_t*)made; nvidia_cuda12__zzprivate_i8_room_bytes[card] = want;
    }
    return nvidia_cuda12__zzprivate_i8_room[card];
}

/* ⭐ THE SHAPE, by the card: 128 × 128 where its blocks fill at least 0.7 of the waves they take (two blocks a multiprocessor),
 *   else of 64 × 128 and 64 × 64 the one whose waves are fuller (64 × 128 on a tie). `MEASURED` (t8_summary.txt, the 5060 Ti's
 *   36): the rule picks the best of the three on every shape of measurements/2026-12-21_cuda_tqint8_gemm_precision.md ①. */
typedef struct nvidia_cuda12__int8_shape { uint32_t BM, BN, kind; } nvidia_cuda12__int8_shape;
static inline double nvidia_cuda12__zzprivate_i8_fill(uint64_t tiles, uint64_t slots) {
    const uint64_t waves = (tiles + slots - 1u) / slots;
    return slots == 0u || waves == 0u ? 0.0 : (double)tiles / (double)(waves * slots);
}
static inline nvidia_cuda12__int8_shape nvidia_cuda12__zzprivate_i8_plan(uint64_t M, uint64_t N, int sms) {
    const uint64_t s = (uint64_t)(sms > 0 ? sms : 1);
    const double f128 = nvidia_cuda12__zzprivate_i8_fill(((M + 127u) / 128u) * ((N + 127u) / 128u), 2u * s);
    const double f64x128 = nvidia_cuda12__zzprivate_i8_fill(((M + 63u) / 64u) * ((N + 127u) / 128u), 2u * s);
    const double f64x64 = nvidia_cuda12__zzprivate_i8_fill(((M + 63u) / 64u) * ((N + 63u) / 64u), 3u * s);
    /* the three shapes named, not written as compound literals: MSVC, nvcc's host compiler on Windows, has none in C++ */
    const nvidia_cuda12__int8_shape tile_128_128 = {128u, 128u, 0u}, tile_64_128 = {64u, 128u, 1u}, tile_64_64 = {64u, 64u, 2u};
    const nvidia_cuda12__int8_shape planned = f128 >= 0.7 ? tile_128_128 : f64x64 > f64x128 ? tile_64_64 : tile_64_128;
    return planned;
}
/* The bound card's multiprocessors and whether it is Ampere or on, asked once a card. */
static inline bool nvidia_cuda12__zzprivate_i8_card(uint32_t card, int* sms) {
    static int known_sms[NVIDIA_CUDA12__ZZPRIVATE_I8_CARDS], known_major[NVIDIA_CUDA12__ZZPRIVATE_I8_CARDS];
    if (card >= NVIDIA_CUDA12__ZZPRIVATE_I8_CARDS) return false;
    if (known_sms[card] == 0) {
        int dev = 0, m = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&m, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess
         || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        known_major[card] = major; known_sms[card] = m > 0 ? m : 1;
    }
    *sms = known_sms[card];
    return known_major[card] >= 8;
}

/* One call: its pairs quantised, then the tile. False, and nothing launched, where it does not fit: a card before Ampere, a
 *   width but 4 and 8, columns not whole 64s, the codes off 16 bytes. */
static bool nvidia_cuda12__zzprivate_int8_launch(uint16_t* out, float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                 uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                 uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    const uint32_t card = sys_nvidia_cuda12__device__bound();
    int sms = 0;
    if ((d != 8u && d != 4u) || count == 0u || out_rows == 0u || columns == 0u || columns % NVIDIA_CUDA12__ZZPRIVATE_I8_BK != 0u
     || ((uint64_t)(uintptr_t)weights) % 16u != 0u || count > 0xFFFFFFFFull || out_rows > 0xFFFFFFFFull || columns > 0xFFFFFFFFull
     || !nvidia_cuda12__zzprivate_i8_card(card, &sms))
        return false;
    const uint64_t row_bytes = columns * d / 8u, held_codes = weights_room / row_bytes, held_scales = scales_room / 2u;
    const uint64_t held = held_codes < held_scales ? held_codes : held_scales, real = out_rows < held ? out_rows : held;
    if (real == 0u) return true;
    const int8_t* levels = 0;
    const float* row_scales = 0;
    if (d == 8u && !nvidia_cuda12__zzprivate_i8_stage(weights, scales, real, columns, &levels, &row_scales)) return false;
    const uint64_t q_bytes = (count * columns + 15u) / 16u * 16u;
    uint8_t* room = nvidia_cuda12__zzprivate_i8_scratch(card, q_bytes + count * 4u);
    if (room == 0) return false;
    int8_t* q = (int8_t*)room;
    float* sx = (float*)(void*)(room + q_bytes);
    {
        void* args[] = { &q, &sx, &values, &rows, &count, &columns };
        const size_t sizes[] = { sizeof q, sizeof sx, sizeof values, sizeof rows, sizeof count, sizeof columns };
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_int8_quantise, "nvidia_cuda12__zzprivate_int8_quantise",
                            (uint32_t)(count < NN__KERNELS__BLOCKS_MAX ? count : NN__KERNELS__BLOCKS_MAX), NVIDIA_CUDA12__ZZPRIVATE_I8_QLANES, args, sizes, 6u);
    }
    nvidia_cuda12__int8_job j = {};
    j.x = q; j.sx = sx; j.w = d == 8u ? (const uint8_t*)levels : weights; j.sw = row_scales; j.scales = scales; j.rows = rows; j.weight = weight;
    j.out = out; j.acc = acc; j.over = overflowed;
    j.M = (uint32_t)count; j.N = (uint32_t)real; j.K = (uint32_t)columns; j.out_rows = (uint32_t)out_rows;
    j.vec16 = (out != 0 && out_rows % 8u == 0u && ((uint64_t)(uintptr_t)out) % 16u == 0u) ? 1u : 0u;
    const nvidia_cuda12__int8_shape s = nvidia_cuda12__zzprivate_i8_plan(count, real, sms);
    j.tm = (uint32_t)((count + s.BM - 1u) / s.BM); j.tn = (uint32_t)((real + s.BN - 1u) / s.BN);
    j.group = (uint32_t)nvidia_cuda12__zzpackage_tile_group(count * columns, j.tn);
    const uint64_t tiles = (uint64_t)j.tm * j.tn;
    const uint32_t blocks = (uint32_t)(tiles < NN__KERNELS__BLOCKS_MAX ? tiles : NN__KERNELS__BLOCKS_MAX);
    void* args[] = { &j };
    const size_t sizes[] = { sizeof j };
    const void* kernel = d == 4u ? (s.kind == 0u ? (const void*)nvidia_cuda12__zzprivate_int8_tile<2, 2, 4, 8, 3, true>
                                   : s.kind == 1u ? (const void*)nvidia_cuda12__zzprivate_int8_tile<2, 2, 2, 8, 4, true>
                                                  : (const void*)nvidia_cuda12__zzprivate_int8_tile<2, 2, 2, 4, 4, true>)
                                 : (s.kind == 0u ? (const void*)nvidia_cuda12__zzprivate_int8_tile<2, 2, 4, 8, 3, false>
                                   : s.kind == 1u ? (const void*)nvidia_cuda12__zzprivate_int8_tile<2, 2, 2, 8, 4, false>
                                                  : (const void*)nvidia_cuda12__zzprivate_int8_tile<2, 2, 2, 4, 4, false>);
    nn__silicon__launch(kernel, "nvidia_cuda12__zzprivate_int8_tile", blocks, NVIDIA_CUDA12__ZZPRIVATE_I8_LANES, args, sizes, 1u);
    return true;
}

#define NVIDIA_CUDA12__ZZPRIVATE_I8_NOT_ONE 99u   /* the plan's answer for a call a group at a time takes */
/* ⭐ A CALL OF SEVERAL MATRICES' SHAPE: a group's few pairs want a tile of few rows — 16 to a mean of 24 pairs a group, 32 to 128;
 *   more (a prompt's dense products, a chunk's rows a group), and the call is not one launch's. 64 weight rows, whose tiles are
 *   twice the 128's in flight; 4 stages, three blocks a multiprocessor at 4 bits against two at the 6 the 48 KB holds. `MEASURED`
 *   (the Precision, RTX 5060 Ti, BENCH_INT8_GROUPED_ONLY, measurements/2026-12-21_six_int8_groups_cuda_precision.md): these the
 *   best or within 10 % of it on every 4-bit shape there, the matrices read from memory. `SILVANN_CUDA12_I8_GROUP_SHAPE`
 *   (internal) names one for every call: 0 – 7 as `nvidia_cuda12__zzprivate_i8_group_kernel` lists them, `n` none (a group at a
 *   time). */
static inline uint32_t nvidia_cuda12__zzprivate_i8_group_plan(uint64_t total, uint64_t used) {
    const uint64_t mean = (total + used - 1u) / used;
    return mean <= 24u ? 5u : mean <= 128u ? 6u : NVIDIA_CUDA12__ZZPRIVATE_I8_NOT_ONE;
}
/* The shapes, rows × weight rows, and at 4 bits the codes' way and the stages — the deepest the 48 KB of a block's static shared
 *   memory holds: 0 16 × 64 (raw, 6 stages), 1 16 × 128 (raw, 3), 2 32 × 64 (raw, 5), 3 32 × 128 (raw, 3), 4 64 × 128 (registers,
 *   4), 5 16 × 64 (raw, 4), 6 32 × 64 (raw, 4), 7 64 × 64 (raw, 4). At 8 bits, 4 stages by `cp.async`, as the one-matrix tile. */
template <bool Q4>
static inline const void* nvidia_cuda12__zzprivate_i8_group_kernel(uint32_t kind, uint32_t* bm, uint32_t* bn) {
    switch (kind) {
    case 0u: *bm = 16u; *bn = 64u;  return Q4 ? (const void*)nvidia_cuda12__zzprivate_int8_tiles<1, 4, 1, 2, 6, Q4, Q4> : (const void*)nvidia_cuda12__zzprivate_int8_tiles<1, 4, 1, 2, 4, Q4, false>;
    case 1u: *bm = 16u; *bn = 128u; return Q4 ? (const void*)nvidia_cuda12__zzprivate_int8_tiles<1, 4, 1, 4, 3, Q4, Q4> : (const void*)nvidia_cuda12__zzprivate_int8_tiles<1, 4, 1, 4, 4, Q4, false>;
    case 2u: *bm = 32u; *bn = 64u;  return Q4 ? (const void*)nvidia_cuda12__zzprivate_int8_tiles<1, 4, 2, 2, 5, Q4, Q4> : (const void*)nvidia_cuda12__zzprivate_int8_tiles<1, 4, 2, 2, 4, Q4, false>;
    case 3u: *bm = 32u; *bn = 128u; return Q4 ? (const void*)nvidia_cuda12__zzprivate_int8_tiles<1, 4, 2, 4, 3, Q4, Q4> : (const void*)nvidia_cuda12__zzprivate_int8_tiles<1, 4, 2, 4, 4, Q4, false>;
    case 5u: *bm = 16u; *bn = 64u;  return (const void*)nvidia_cuda12__zzprivate_int8_tiles<1, 4, 1, 2, 4, Q4, Q4>;
    case 6u: *bm = 32u; *bn = 64u;  return (const void*)nvidia_cuda12__zzprivate_int8_tiles<1, 4, 2, 2, 4, Q4, Q4>;
    case 7u: *bm = 64u; *bn = 64u;  return (const void*)nvidia_cuda12__zzprivate_int8_tiles<2, 2, 2, 4, 4, Q4, Q4>;
    default: *bm = 64u; *bn = 128u; return (const void*)nvidia_cuda12__zzprivate_int8_tiles<2, 2, 2, 8, 4, Q4, false>;
    }
}
/* ⭐ ONE CALL OF SEVERAL MATRICES (`nn__expert_groups`: a layer's experts, gate with up, or their downs onto `acc`): every group's
 *   pairs quantised in one launch, then every group's tiles in one more — two launches a call, where a group at a time is two a
 *   group. Each group's bytes are its own call's (`int8_launch`'s). False, and nothing launched, where it does not fit: a card
 *   before Ampere, groups of other widths than one of 4 and 8, columns not whole 64s, a matrix's codes off 16 bytes — and a call
 *   of many pairs a group (a prompt's dense products), which a group at a time takes on its own call's larger tiles. */
static bool nvidia_cuda12__zzprivate_int8_launch_groups(uint16_t* out, float* acc, const nn__expert_groups* g, const uint16_t* values,
                                                        const uint32_t* rows, const uint16_t* weight, uint64_t columns, unsigned int* overflowed) {
    const uint32_t card = sys_nvidia_cuda12__device__bound();
    int sms = 0;
    if (g->count == 0u || g->count > NN__EXPERT_GROUPS__MAX || (g->d[0] != 4u && g->d[0] != 8u) || columns == 0u
     || columns % NVIDIA_CUDA12__ZZPRIVATE_I8_BK != 0u || columns > 0xFFFFFFFFull || !nvidia_cuda12__zzprivate_i8_card(card, &sms))
        return false;
    const uint64_t d = g->d[0];
    uint64_t total = 0u, used = 0u;
    for (uint64_t i = 0u; i < g->count; ++i) {
        if (g->d[i] != d || ((uint64_t)g->codes[i]) % 16u != 0u || g->out_rows[i] > 0xFFFFFFFFull || g->pairs[i] > 0xFFFFFFFFull) return false;
        if (g->pairs[i] > 0u && g->out_rows[i] > 0u) { total += g->pairs[i]; ++used; }
    }
    if (used == 0u) return true;
    const uint32_t kind = nvidia_cuda12__zzprivate_i8_group_plan(total, used);
    if (kind == NVIDIA_CUDA12__ZZPRIVATE_I8_NOT_ONE) return false;
    const int8_t* levels[NN__EXPERT_GROUPS__MAX] = {};
    const float* row_scales[NN__EXPERT_GROUPS__MAX] = {};
    for (uint64_t i = 0u; i < g->count && d == 8u; ++i)
        if (g->pairs[i] > 0u && g->out_rows[i] > 0u
         && !nvidia_cuda12__zzprivate_i8_stage((const uint8_t*)(uintptr_t)g->codes[i], (const uint8_t*)(uintptr_t)g->luts[i], g->out_rows[i], columns,
                                               &levels[i], &row_scales[i]))
            return false;
    const uint64_t q_bytes = (total * columns + 15u) / 16u * 16u;
    uint8_t* room = nvidia_cuda12__zzprivate_i8_scratch(card, q_bytes + total * 4u);
    if (room == 0) return false;
    int8_t* q = (int8_t*)room;
    float* sx = (float*)(void*)(room + q_bytes);
    uint32_t bm = 0u, bn = 0u;
    const void* kernel = d == 4u ? nvidia_cuda12__zzprivate_i8_group_kernel<true>(kind, &bm, &bn) : nvidia_cuda12__zzprivate_i8_group_kernel<false>(kind, &bm, &bn);
    nvidia_cuda12__int8_spans spans = {};
    nvidia_cuda12__int8_groups gs = {};
    gs.call.weight = weight; gs.call.over = overflowed; gs.call.K = (uint32_t)columns;
    uint64_t at = 0u, tiles = 0u;
    for (uint64_t i = 0u; i < g->count; ++i) {
        if (g->pairs[i] == 0u || g->out_rows[i] == 0u) continue;
        const uint32_t* pr = rows + 2u * g->pairs_at[i];
        spans.rows[spans.count] = pr; spans.first[spans.count] = at; ++spans.count;
        nvidia_cuda12__int8_group* e = &gs.group[gs.count++];
        e->x = q + at * columns; e->sx = sx + at; e->rows = pr;
        e->w = d == 8u ? (const uint8_t*)levels[i] : (const uint8_t*)(uintptr_t)g->codes[i]; e->sw = row_scales[i];
        e->scales = (const uint8_t*)(uintptr_t)g->luts[i];
        e->out = out ? out + g->out_at[i] : 0; e->acc = acc ? acc + g->out_at[i] : 0;
        e->M = (uint32_t)g->pairs[i]; e->N = (uint32_t)g->out_rows[i];
        e->tm = (uint32_t)((g->pairs[i] + bm - 1u) / bm); e->tn = (uint32_t)((g->out_rows[i] + bn - 1u) / bn);
        e->first = (uint32_t)tiles;
        e->vec16 = (e->out != 0 && e->N % 8u == 0u && ((uint64_t)(uintptr_t)e->out) % 16u == 0u) ? 1u : 0u;
        tiles += (uint64_t)e->tm * e->tn;
        at += g->pairs[i];
    }
    spans.total = total;
    if (tiles > 0xFFFFFFFFull) return false;
    gs.tiles = (uint32_t)tiles;
    {
        void* args[] = { &q, &sx, &values, &spans, &columns };
        const size_t sizes[] = { sizeof q, sizeof sx, sizeof values, sizeof spans, sizeof columns };
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_int8_quantise_spans, "nvidia_cuda12__zzprivate_int8_quantise_spans",
                            (uint32_t)(total < NN__KERNELS__BLOCKS_MAX ? total : NN__KERNELS__BLOCKS_MAX), NVIDIA_CUDA12__ZZPRIVATE_I8_QLANES, args, sizes, 5u);
    }
    void* args[] = { &gs };
    const size_t sizes[] = { sizeof gs };
    nn__silicon__launch(kernel, "nvidia_cuda12__zzprivate_int8_tiles", (uint32_t)(tiles < NN__KERNELS__BLOCKS_MAX ? tiles : NN__KERNELS__BLOCKS_MAX),
                        NVIDIA_CUDA12__ZZPRIVATE_I8_LANES, args, sizes, 1u);
    return true;
}

static void nn_nvidia_cuda12__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                               const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                               const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns,
                                                                               unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_int8_launch(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, 8u, out_rows, columns, overflowed))
        nn_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns,
                                                                   overflowed);
}
static void nn_nvidia_cuda12__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                               const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                               const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns,
                                                                               unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_int8_launch(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, 4u, out_rows, columns, overflowed))
        nn_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns,
                                                                   overflowed);
}
static void nn_nvidia_cuda12__expert__rows_sum_fast_int8_tq8(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                             uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                             uint64_t count, uint64_t out_rows, uint64_t columns) {
    if (!nvidia_cuda12__zzprivate_int8_launch(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 8u, out_rows, columns, 0))
        nn_base__expert__rows_sum_fast_int8_tq8(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}
static void nn_nvidia_cuda12__expert__rows_sum_fast_int8_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                             uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                             uint64_t count, uint64_t out_rows, uint64_t columns) {
    if (!nvidia_cuda12__zzprivate_int8_launch(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 4u, out_rows, columns, 0))
        nn_base__expert__rows_sum_fast_int8_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}

/* ══ fastGEMVint8 (NN-314) — fastGEMMint8 A VECTOR AT A TIME, nn's BYTES ═══════════════════════════════════════════════════
 * nn's three doors `nn__vector__matrix_multiply_vector{,_grouped,_grouped_sum}_fast_int8_tq_tqfp16_fp16` (▶ nn's kernels.cuh,
 *   fastGEMVint8): `x` quantised once a call by the GEMM's pass (a block a vector, one scale each; the grouped sum's group `i` its
 *   own vector `values + i · columns`), then a warp a row — each lane 16 bytes of
 *   the row a step against the same bytes of `x` (read through the cache: every warp reads the same `x`), `__dp4a` into an int32,
 *   the lanes' int32s added by shuffles (exact in any order), then nn's answer. A tq8 group reads the GEMM's staged levels and
 *   `s_b`s (the same copies); a tq4 group its codes, four codes into four levels by the tile's three byte permutes. The grouped sum
 *   adds each group's answer for a row with its weight, `fma` in the groups' order from +0, then onto the residual — nn's steps.
 *   `MEASURED` (the Precision, gv.cu, 2026-12-21): a warp a row reads at 0.99 of the card's read bandwidth at 8 bits, 0.93 – 0.97 at
 *   4 bits. No block-wide wait: nothing is shared but `x`, read from global memory. */
static __device__ __forceinline__ uint4 nvidia_cuda12__zzprivate_i8_stream(const void* at) {   /* weights read once: not kept in L1 */
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(at));
    return r;
}
/* Row `r` of group `i`: its exact int32 over the warp, and nn's answer (every lane holds it). */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_i8_gemv_row(const nn__matrix_groups& g, uint64_t i, uint64_t r, const int8_t* x, float sa,
                                                                         uint64_t columns, uint32_t lane, const uint32_t tl[4]) {
    int32_t sum = 0;
    float sb;
    if (g.d[i] == 8u) {
        const int8_t* w = (const int8_t*)(uintptr_t)g.codes[i] + r * columns;
        for (uint64_t c = (uint64_t)lane * 16u; c < columns; c += 512u) {
            const uint4 v = nvidia_cuda12__zzprivate_i8_stream(w + c), xv = __ldg((const uint4*)(x + c));
            sum = __dp4a((int)v.x, (int)xv.x, sum); sum = __dp4a((int)v.y, (int)xv.y, sum);
            sum = __dp4a((int)v.z, (int)xv.z, sum); sum = __dp4a((int)v.w, (int)xv.w, sum);
        }
        sb = ((const float*)(uintptr_t)g.luts[i])[r];
    } else {
        const uint8_t* w = (const uint8_t*)(uintptr_t)g.codes[i] + r * (columns / 2u);
        for (uint64_t b = (uint64_t)lane * 16u; b < columns / 2u; b += 512u) {
            const uint4 v = nvidia_cuda12__zzprivate_i8_stream(w + b);
            const uint4 x0 = __ldg((const uint4*)(x + 2u * b)), x1 = __ldg((const uint4*)(x + 2u * b + 16u));
            const uint32_t q[4] = { v.x, v.y, v.z, v.w }, xs[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                sum = __dp4a((int)nvidia_cuda12__zzprivate_i8_levels4(q[k], tl), (int)xs[2 * k], sum);
                sum = __dp4a((int)nvidia_cuda12__zzprivate_i8_levels4(q[k] >> 16, tl), (int)xs[2 * k + 1], sum);
            }
        }
        const uint8_t* h = (const uint8_t*)(uintptr_t)g.luts[i];
        sb = nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)h[2u * r] | ((uint32_t)h[2u * r + 1u] << 8)));
    }
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, (int)m);
    return nn_base__matrix__fast_int8_answer(sum, sb, sa);
}
/* The three forms: each group's rows into `out + out_at[i]`, or (`sum`) `rows` rows, each the groups' weighted answers onto
 *   `residual`. A group at another width writes nothing. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_I8_QUANTISE_BOUNDS void nvidia_cuda12__zzprivate_int8_gemv(uint16_t* out, nn__matrix_groups g, const int8_t* x,
                                                                                                    const float* sx, const uint16_t* weight,
                                                                                                    const uint16_t* residual, uint64_t rows, uint64_t columns,
                                                                                                    uint64_t sum, unsigned int* overflowed) {
    const uint32_t lane = threadIdx.x % NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint64_t first = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) / NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint64_t warps = (uint64_t)gridDim.x * blockDim.x / NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const int8_t* l4 = nn_base__turboquant__levels_int8(4u);
    uint32_t tl[4];
#pragma unroll
    for (int w = 0; w < 4; ++w)
        tl[w] = (uint32_t)(uint8_t)l4[4 * w] | ((uint32_t)(uint8_t)l4[4 * w + 1] << 8) | ((uint32_t)(uint8_t)l4[4 * w + 2] << 16)
              | ((uint32_t)(uint8_t)l4[4 * w + 3] << 24);
    uint64_t total = 0u;
    if (sum) total = rows;
    else for (uint64_t i = 0u; i < g.count && i < NN__MATRIX_GROUPS__MAX; ++i) total += g.rows[i];
    for (uint64_t e = first; e < total; e += warps) {
        if (sum) {
            float s = 0.0f;
            for (uint64_t i = 0u; i < g.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
                if (g.d[i] != 4u && g.d[i] != 8u) continue;
                const float answer = nvidia_cuda12__zzprivate_i8_gemv_row(g, i, e, x + i * columns, sx[i], columns, lane, tl);
                s = nn_base__float__multiply_add(answer, nn__silicon__half_to_float(weight[g.out_at[i]]), s);
            }
            if (lane == 0u) out[e] = nvidia_cuda12__zzpackage_to_half(nn_base__float__add(nn__silicon__half_to_float(residual[e]), s), overflowed);
        } else {
            uint64_t i = 0u, r = e;
            while (i + 1u < g.count && r >= g.rows[i]) { r -= g.rows[i]; ++i; }
            if (g.d[i] != 4u && g.d[i] != 8u) continue;
            const float answer = nvidia_cuda12__zzprivate_i8_gemv_row(g, i, r, x, *sx, columns, lane, tl);
            if (lane == 0u) out[g.out_at[i] + r] = nvidia_cuda12__zzpackage_to_half(answer, overflowed);
        }
    }
}
/* One call: `x` quantised, each tq8 group's staged copies found or made, then the rows. False, and nothing launched, where it
 *   does not fit: no group at 4 or 8 bits, columns not whole 64s, a group's codes off 16 bytes. */
static bool nvidia_cuda12__zzprivate_int8_gemv_launch(uint16_t* out, const nn__matrix_groups* gate, const uint16_t* values, const uint16_t* weight,
                                                      const uint16_t* residual, uint64_t rows, uint64_t columns, uint64_t sum, unsigned int* overflowed) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % NVIDIA_CUDA12__ZZPRIVATE_I8_BK != 0u) return false;
    const uint32_t card = sys_nvidia_cuda12__device__bound();
    nn__matrix_groups staged = *gate;
    uint64_t total = 0u, usable = 0u;
    for (uint64_t i = 0u; i < gate->count; ++i) {
        const uint64_t n = sum ? rows : gate->rows[i];
        if (gate->d[i] != 4u && gate->d[i] != 8u) continue;
        if (gate->codes[i] % 16u != 0u) return false;
        ++usable;
        if (gate->d[i] == 8u && n != 0u) {
            const int8_t* levels = 0;
            const float* row_scales = 0;
            if (!nvidia_cuda12__zzprivate_i8_stage((const uint8_t*)(uintptr_t)gate->codes[i], (const uint8_t*)(uintptr_t)gate->luts[i], n, columns, &levels,
                                                   &row_scales)) return false;
            staged.codes[i] = (uint64_t)(uintptr_t)levels;
            staged.luts[i] = (uint64_t)(uintptr_t)row_scales;
        }
        total += n;
    }
    if (usable == 0u) return false;
    if (sum) total = rows;
    if (total == 0u) return true;
    const uint64_t vectors = sum ? gate->count : 1u;                /* the grouped sum: group i's own x, values + i · columns */
    const uint64_t q_bytes = (vectors * columns + 15u) / 16u * 16u;
    uint8_t* room = nvidia_cuda12__zzprivate_i8_scratch(card, q_bytes + 4u * vectors + 16u);
    if (room == 0) return false;
    int8_t* q = (int8_t*)room;
    float* sx = (float*)(void*)(room + q_bytes);
    {
        const uint32_t* no_pairs = 0;
        void* args[] = { &q, &sx, &values, &no_pairs, (void*)&vectors, &columns };
        const size_t sizes[] = { sizeof q, sizeof sx, sizeof values, sizeof no_pairs, sizeof vectors, sizeof columns };
        nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_int8_quantise, "nvidia_cuda12__zzprivate_int8_quantise", (uint32_t)vectors,
                            NVIDIA_CUDA12__ZZPRIVATE_I8_QLANES, args, sizes, 6u);
    }
    const int8_t* qx = q;
    const float* qs = sx;
    void* args[] = { &out, &staged, &qx, &qs, &weight, &residual, &rows, &columns, &sum, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof staged, sizeof qx, sizeof qs, sizeof weight, sizeof residual, sizeof rows, sizeof columns, sizeof sum,
                             sizeof overflowed };
    const uint64_t blocks = (total + 7u) / 8u;   /* 8 warps a block, a warp a row */
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_int8_gemv, "nvidia_cuda12__zzprivate_int8_gemv",
                        (uint32_t)(blocks < NN__KERNELS__BLOCKS_MAX ? blocks : NN__KERNELS__BLOCKS_MAX), NVIDIA_CUDA12__ZZPRIVATE_I8_QLANES, args, sizes, 10u);
    return true;
}
static void nn_nvidia_cuda12__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                    const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                                    uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = columns * bits / 8u, held_codes = row_bytes == 0u ? 0u : weights_room / row_bytes, held_scales = scales_room / 2u;
    const uint64_t held = held_codes < held_scales ? held_codes : held_scales;
    nn__matrix_groups one = {};
    one.codes[0] = (uint64_t)(uintptr_t)weights; one.luts[0] = (uint64_t)(uintptr_t)scales; one.rows[0] = rows < held ? rows : held; one.d[0] = bits;
    one.count = 1u;
    if (!nvidia_cuda12__zzprivate_int8_gemv_launch(out, &one, values, 0, 0, 0u, columns, 0u, overflowed))
        nn_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed);
}
static void nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                            uint64_t columns, unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_int8_gemv_launch(out, &gate, values, 0, 0, 0u, columns, 0u, overflowed))
        nn_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
}
static void nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                                const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                                                uint64_t columns, unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_int8_gemv_launch(out, &gate, values, weight, residual, rows, columns, 1u, overflowed))
        nn_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
}

/* `SILVANN_CUDA12_FAST_INT8=1` (internal): whether the family's 8-bit products go to the int8 doors — the prompt's GEMMs to
 *   fastGEMMint8, the GEMVs (every group at 8 bits) to fastGEMVint8 — their rate and their error measured in a model, as the B70's
 *   `SILVANN_OPENCL1_FAST_INT8`; off, the doors as they ship. */
static bool nvidia_cuda12__zzprivate_int8_arm(void) {
    static int int8 = 0;
    return int8 != 0;
}
static void nn_nvidia_cuda12__expert__rows_armed(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                 const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t d, uint64_t out_rows,
                                                 uint64_t columns, unsigned int* overflowed) {
    if (nvidia_cuda12__zzprivate_int8_arm() && d == 8u) {
        nn_nvidia_cuda12__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows,
                                                                           columns, overflowed);
        return;
    }
    nn_nvidia_cuda12__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, d, out_rows, columns, overflowed);
}
static void nn_nvidia_cuda12__expert__rows_sum_armed(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                     uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                     uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns) {
    if (nvidia_cuda12__zzprivate_int8_arm() && d == 8u) {
        nn_nvidia_cuda12__expert__rows_sum_fast_int8_tq8(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
        return;
    }
    nn_nvidia_cuda12__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns);
}

/* Whether every group of a call is at 8 bits: what the arm sends to fastGEMVint8. */
static bool nvidia_cuda12__zzprivate_int8_eights(const nn__matrix_groups* gate) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX) return false;
    for (uint64_t i = 0u; i < gate->count; ++i) if (gate->d[i] != 8u) return false;
    return true;
}
static void nn_nvidia_cuda12__vector__matrix_multiply_vector_tq_tqfp16_fp16_armed(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                                uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    if (nvidia_cuda12__zzprivate_int8_arm() && bits == 8u) {
        nn_nvidia_cuda12__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns,
                                                                               overflowed);
        return;
    }
    nn_nvidia_cuda12__vector__matrix_multiply_vector_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed);
}
static void nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16_armed(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                        uint64_t columns, unsigned int* overflowed) {
    if (nvidia_cuda12__zzprivate_int8_arm() && nvidia_cuda12__zzprivate_int8_eights(&gate)) {
        nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
        return;
    }
    nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
}
static void nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16_armed(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                            const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                                            uint64_t columns, unsigned int* overflowed) {
    if (nvidia_cuda12__zzprivate_int8_arm() && nvidia_cuda12__zzprivate_int8_eights(&gate)) {
        nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
}

/* A prompt's grouped GEMMs (gate with up, q with k and v, a layer's experts): every group in one launch at one width of 4 and
 *   8 (`int8_launch_groups`); else, every group at 8 bits, each group fastGEMMint8. */
static void nn_nvidia_cuda12__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16_armed(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                                       const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    if (nvidia_cuda12__zzprivate_int8_arm() && nvidia_cuda12__zzprivate_int8_launch_groups(out, 0, &gate, values, rows, 0, columns, overflowed)) return;
    bool eights = nvidia_cuda12__zzprivate_int8_arm() && gate.count > 0u && gate.count <= NN__EXPERT_GROUPS__MAX;
    for (uint64_t i = 0u; eights && i < gate.count; ++i) eights = gate.d[i] == 8u;
    if (eights) {
        for (uint64_t i = 0u; i < gate.count; ++i)
            nn_nvidia_cuda12__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16(out + gate.out_at[i], (const uint8_t*)(uintptr_t)gate.codes[i],
                                                                               gate.out_rows[i] * columns,   /* 8 bits: a byte a column */
                                                                               (const uint8_t*)(uintptr_t)gate.luts[i], gate.out_rows[i] * 2u, values,
                                                                               rows + 2u * gate.pairs_at[i], gate.pairs[i], gate.out_rows[i], columns, overflowed);
        return;
    }
    nn_nvidia_cuda12__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
}
/* A routed layer's downs, several experts a call, onto `acc` (each pick its own slot): every group in one launch at one width of 4
 *   and 8; else nn's door, a group at a time through the family's one-expert door. */
static void nn_nvidia_cuda12__expert__rows_sum_grouped_armed(float* acc, nn__expert_groups down, const uint16_t* values, const uint32_t* rows,
                                                             const uint16_t* weight, uint64_t columns) {
    if (nvidia_cuda12__zzprivate_int8_arm() && nvidia_cuda12__zzprivate_int8_launch_groups(0, acc, &down, values, rows, weight, columns, 0)) return;
    nn_base__expert__rows_sum_grouped(acc, down, values, rows, weight, columns);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_INT8_FAST_CUH */
