#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_NN_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_NN_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "../../packages/nn/contracts/defaults.cuh"   /* NN__ARITHMETIC__FAST */
#include "../../packages/nn/contracts/abi/gpu.cuh"    /* what is answered here, and NN__SILICON__LANES_MAX */

#ifndef NN__ARITHMETIC__FAST
#define NN__ARITHMETIC__FAST 0
#endif

/* ══ nn's REQUESTS, ANSWERED — amd_rocm_base ═══════════════════════════════════════════════════════
 * What nn asks a family for (`nn/contracts/abi/gpu.cuh`), and only that: the call that starts a kernel,
 * and the arithmetic its bodies use. nn's kernels and doors are nn's own (`nn/gpu/doors.cuh`) and are
 * written against these, so this file is the whole of what HIP adds to them. */

/* Start `kernel` on `blocks` blocks of `threads` threads, with `args` holding a pointer to each of its
 * arguments, in order — HIP's own launch by pointer. It returns once the launch is queued; the work is
 * waited for with sys's `sys__device__completed`. A launch over no blocks has nothing to do and is not made (HIP
 * refuses an empty grid); a launch HIP refuses is named on stderr and remembered for its device's next wait, which
 * then answers that the work did not complete (▶ sys.cuh, `launch_refused`). */
static inline void nn_amd_rocm_base__silicon__launch(const void* kernel, const char* name, uint32_t blocks, uint32_t threads,
                                       void** args, const size_t* sizes, uint32_t count) {
    (void)sizes; (void)count;   /* a launch by pointer needs only the address */
    if (blocks == 0u) return;
    const hipError_t e = hipLaunchKernel(kernel, dim3(blocks), dim3(threads), args, 0, 0);
    amd_rocm_base__zzpackage_queued = 1u;   /* the calling verb returns before the card has run it (▶ sys.cuh) */
    if (e != hipSuccess) {
        fprintf(stderr, AMD_ROCM_BASE__NAME ": %s did not launch (%u blocks of %u): %s\n", name, blocks, threads, hipGetErrorString(e));
        amd_rocm_base__zzpackage_launch_refused();
    }
}
#define NN__SILICON__LAUNCH__ANSWER nn_amd_rocm_base__silicon__launch

/* The arithmetic, from HIP's device library: the precise functions unless nn's `NN__ARITHMETIC__FAST`
 * asks for the card's fast ones, for the reasons nn gives. */
static __device__ inline float nn_amd_rocm_base__silicon__expf(float x) {
#if NN__ARITHMETIC__FAST
    return __expf(x);
#else
    return expf(x);
#endif
}
#define NN__SILICON__EXPF__ANSWER nn_amd_rocm_base__silicon__expf
static __device__ inline float nn_amd_rocm_base__silicon__logf(float x) {
#if NN__ARITHMETIC__FAST
    return __logf(x);
#else
    return logf(x);
#endif
}
#define NN__SILICON__LOGF__ANSWER nn_amd_rocm_base__silicon__logf

/* Which lane of its block a body runs on, and how many the block has. */
static __device__ inline uint32_t nn_amd_rocm_base__silicon__lane(void)  { return (uint32_t)threadIdx.x; }
#define NN__SILICON__LANE__ANSWER nn_amd_rocm_base__silicon__lane
static __device__ inline uint32_t nn_amd_rocm_base__silicon__lanes(void) { return (uint32_t)blockDim.x; }
#define NN__SILICON__LANES__ANSWER nn_amd_rocm_base__silicon__lanes
static __device__ inline uint32_t nn_amd_rocm_base__silicon__block(void)  { return (uint32_t)blockIdx.x; }
#define NN__SILICON__BLOCK__ANSWER nn_amd_rocm_base__silicon__block
static __device__ inline uint32_t nn_amd_rocm_base__silicon__blocks(void) { return (uint32_t)gridDim.x; }
#define NN__SILICON__BLOCKS__ANSWER nn_amd_rocm_base__silicon__blocks

/* ⛳ A LANE'S VALUE FROM ANOTHER LANE OF THE WAVE — every shuffle of this family is written as one of these two. On RDNA3
 *   built in wave64 (gfx1100 – gfx1102) the shuffle, `ds_bpermute`, reaches only the caller's own half of 32 lanes:
 *   `__shfl_xor(v, 32)` answers the lane's own value, `__shfl` from the other half the same lane of its own half; DPP, the
 *   swizzles, readlane, ballot and `v_permlane64` reach the whole wave (`MEASURED` an RX 7800 XT, ROCm 7.2, 2026-12-02: a
 *   probe of every cross-lane operation of this family, measurements/2026-12-02_rdna3_wave64.md). There a value is moved a
 *   32-bit word at a time: `v_permlane64` swaps the halves, and a lane of the other half is read through the swapped word.
 * ⛔ ON EVERY OTHER CARD THEY ARE HIP'S OWN SHUFFLES, WRITTEN OUT BY THE PREPROCESSOR, so the code there is the code the
 *   shuffles made before to the instruction. A function forwarding to them, inlined or not, moved the scheduling of ten
 *   kernels on gfx906 (`MEASURED`, the same record ①). */
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
/* ⛔ `v_permlane64` WRITTEN AS ASSEMBLY THE COMPILER MAY NOT MOVE: ROCm 7.2's compiler, given the builtin, moved it — and the
 *   add before it — into a branch only lane 0 of each wave takes (`if (me % 64 == 0) parts[me / 64] = x` after a wave's
 *   sum), where it read the other half's lanes that had not done that add: a wave's sum three quarters of itself, every
 *   norm, softmax, dot product and GEMV of the family wrong by it (`MEASURED` an RX 7800 XT: nn's dot product body 0.749
 *   of the host's sum with every lane's part right; as assembly 1.000; the same record ②). */
static __device__ inline uint32_t amd_rocm_base__zzprivate_halves_swapped(uint32_t weight) {
    uint32_t r;
    asm volatile("v_permlane64_b32 %0, %1" : "=v"(r) : "v"(weight));
    return r;
}
static __device__ inline uint32_t amd_rocm_base__zzprivate_word_from(uint32_t weight, int source) {
    const uint32_t mine = (uint32_t)__shfl((int)weight, source);
    const uint32_t across = (uint32_t)__shfl((int)amd_rocm_base__zzprivate_halves_swapped(weight), source);
    return (((uint32_t)source ^ (uint32_t)__lane_id()) & 32u) == 0u ? mine : across;
}
static __device__ inline uint32_t amd_rocm_base__zzprivate_word_xor(uint32_t weight, int m) {
    const uint32_t near = (m & 31) != 0 ? (uint32_t)__shfl_xor((int)weight, m & 31) : weight;
    return (m & 32) != 0 ? amd_rocm_base__zzprivate_halves_swapped(near) : near;
}
/* The value of lane `src`, a word at a time. */
template <typename T>
static __device__ inline T amd_rocm_base__zzpackage_halves_shfl(T vector, int source) {
    uint32_t w[sizeof(T) / 4u];
    __builtin_memcpy(w, &vector, sizeof(T));
    for (uint32_t k = 0u; k < sizeof(T) / 4u; ++k) w[k] = amd_rocm_base__zzprivate_word_from(w[k], source);
    __builtin_memcpy(&vector, w, sizeof(T));
    return vector;
}
/* The value of lane `me ^ m`, `m` under 64, a word at a time. */
template <typename T>
static __device__ inline T amd_rocm_base__zzpackage_halves_shfl_xor(T vector, int m) {
    uint32_t w[sizeof(T) / 4u];
    __builtin_memcpy(w, &vector, sizeof(T));
    for (uint32_t k = 0u; k < sizeof(T) / 4u; ++k) w[k] = amd_rocm_base__zzprivate_word_xor(w[k], m);
    __builtin_memcpy(&vector, w, sizeof(T));
    return vector;
}
#define AMD_ROCM_BASE__ZZPACKAGE_SHFL(v, src)  amd_rocm_base__zzpackage_halves_shfl(v, src)
#define AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(v, m)  amd_rocm_base__zzpackage_halves_shfl_xor(v, m)
#else
#define AMD_ROCM_BASE__ZZPACKAGE_SHFL(v, src)  __shfl(v, src)
#define AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(v, m)  __shfl_xor(v, m)
#endif

/* The block's sums or largests, handed to every lane: each part is folded pairwise in a fixed order (so a run is
 * repeatable, and a value's answer is the same folded alone or with others), and every lane reads the results. In a
 * block of whole waves, a power of two of them, the folds inside a wave are its lanes' exchanges — lane `me` and lane
 * `me + w` added as the block-shared tree adds them, the same two floats in the same order on the lanes the tree keeps —
 * and only the waves' sums go through block-shared memory, eight parts at a time, with one wait; any other block folds
 * every level through block-shared memory, a wait a level.
 * ⛳ THE LAST WAIT IS WHAT LETS THE NEXT CALL REUSE THE SAME MEMORY: without it a fast lane could write
 * its next part before a slow one had read this answer. */
#define AMD_ROCM_BASE__ZZPRIVATE_FOLDS 8u
#define AMD_ROCM_BASE__ZZPRIVATE_FOLD_WAVE 64u
#define AMD_ROCM_BASE__ZZPRIVATE_FOLD_WAVES 16u     /* the waves of the largest block this family launches, 1024 lanes */
static __device__ inline void amd_rocm_base__zzprivate_fold(float* part, uint32_t length, bool largest) {
    __shared__ float parts[AMD_ROCM_BASE__ZZPRIVATE_FOLDS][NN__SILICON__LANES_MAX];
    const uint32_t me = (uint32_t)threadIdx.x, lanes = (uint32_t)blockDim.x;
    const uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_FOLD_WAVE, waves = lanes / W;
    if (lanes % W == 0u && (waves & (waves - 1u)) == 0u && waves <= AMD_ROCM_BASE__ZZPRIVATE_FOLD_WAVES) {
        for (uint32_t k0 = 0u; k0 < length; k0 += AMD_ROCM_BASE__ZZPRIVATE_FOLDS) {
            const uint32_t m = length - k0 < AMD_ROCM_BASE__ZZPRIVATE_FOLDS ? length - k0 : AMD_ROCM_BASE__ZZPRIVATE_FOLDS;
            for (uint32_t k = 0u; k < m; ++k) {
                float x = part[k0 + k];
                for (uint32_t w = 1u; w < W; w <<= 1) {
                    const float y = AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(x, (int)w);
                    x = largest ? fmaxf(x, y) : x + y;
                }
                if (me % W == 0u) parts[k][me / W] = x;
            }
            __syncthreads();
            for (uint32_t k = 0u; k < m; ++k) {
                float v[AMD_ROCM_BASE__ZZPRIVATE_FOLD_WAVES];
                for (uint32_t i = 0u; i < waves; ++i) v[i] = parts[k][i];
                for (uint32_t w = 1u; w < waves; w <<= 1)
                    for (uint32_t i = 0u; i + w < waves; i += 2u * w) v[i] = largest ? fmaxf(v[i], v[i + w]) : v[i] + v[i + w];
                part[k0 + k] = v[0];
            }
            __syncthreads();
        }
        return;
    }
    for (uint32_t k0 = 0u; k0 < length; k0 += AMD_ROCM_BASE__ZZPRIVATE_FOLDS) {
        const uint32_t m = length - k0 < AMD_ROCM_BASE__ZZPRIVATE_FOLDS ? length - k0 : AMD_ROCM_BASE__ZZPRIVATE_FOLDS;
        for (uint32_t k = 0u; k < m; ++k) parts[k][me] = part[k0 + k];
        __syncthreads();
        for (uint32_t w = 1u; w < lanes; w <<= 1) {
            if ((me % (2u * w)) == 0u && me + w < lanes)
                for (uint32_t k = 0u; k < m; ++k)
                    parts[k][me] = largest ? fmaxf(parts[k][me], parts[k][me + w]) : parts[k][me] + parts[k][me + w];
            __syncthreads();
        }
        for (uint32_t k = 0u; k < m; ++k) part[k0 + k] = parts[k][0];
        __syncthreads();
    }
}
static __device__ inline float nn_amd_rocm_base__silicon__lanes_sum(float part) { amd_rocm_base__zzprivate_fold(&part, 1u, false); return part; }
#define NN__SILICON__LANES_SUM__ANSWER nn_amd_rocm_base__silicon__lanes_sum
static __device__ inline float nn_amd_rocm_base__silicon__lanes_max(float part) { amd_rocm_base__zzprivate_fold(&part, 1u, true); return part; }
#define NN__SILICON__LANES_MAX__ANSWER nn_amd_rocm_base__silicon__lanes_max
/* Several sums, a tile of eight waiting for the block as often as one does. */
static __device__ inline void nn_amd_rocm_base__silicon__lanes_sums(float* part, uint32_t n) { amd_rocm_base__zzprivate_fold(part, n, false); }
#define NN__SILICON__LANES_SUMS__ANSWER nn_amd_rocm_base__silicon__lanes_sums
/* nn's tree over the partials: the first wave's 64 lanes hold them, and each step of the tree is a shuffle down — lane i adds
 * lane i + h's for i < h, h = 32 … 1, the tree's own additions in its order, no wait — so lane 0 holds each sum; the family's
 * fold then hands lane 0's sums to every lane, the other lanes adding zeros (exact), its one wait for eight sums. */
static __device__ inline void nn_amd_rocm_base__silicon__lanes_trees(float* parts, uint32_t n) {
    const uint32_t me = (uint32_t)threadIdx.x, lane = me % AMD_ROCM_BASE__ZZPRIVATE_FOLD_WAVE;
    for (uint32_t k = 0u; k < n; ++k) {
        float t = parts[k];
#pragma unroll
        for (uint32_t h = NN__SILICON__TREE_PARTIALS / 2u; h >= 1u; h /= 2u) {
            const float other = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(t), (int)(lane + h)));
            if (lane < h) t = t + other;
            if (h == 1u) break;
        }
        parts[k] = me == 0u ? t : 0.0f;
    }
    amd_rocm_base__zzprivate_fold(parts, n, false);
}
#define NN__SILICON__LANES_TREES__ANSWER nn_amd_rocm_base__silicon__lanes_trees
/* The GEMM's tile: four rows of the matrix a block, each decoded code multiplied into eight rows of `x`, so each
 * value of `x` a lane reads serves four rows. `MEASURED` on the 27B, a layer over 64 rows: 172 ms at one row a
 * block, 98 ms at four. */
static __device__ inline nn__gemm_tile nn_amd_rocm_base__silicon__gemm_tile(void) { nn__gemm_tile t = {4u, 8u}; return t; }
#define NN__SILICON__GEMM_TILE__ANSWER nn_amd_rocm_base__silicon__gemm_tile

/* A half as a float: the card's own conversion, one instruction. */
static __device__ inline float nn_amd_rocm_base__silicon__half_to_float(uint16_t h) { return (float)__builtin_bit_cast(_Float16, h); }
#define NN__SILICON__HALF_TO_FLOAT__ANSWER nn_amd_rocm_base__silicon__half_to_float
/* Two halves by two halves onto a float: the card's dot instruction (`v_dot2_f32_f16`) where the target has it —
 * gfx906 and gfx908, as the overrides' own dot says, and the Radeons `amd_rocm10` takes (RDNA3: `MEASURED` an RX 7800 XT,
 * the instruction against the host's on 64 lanes, measurements/2026-12-02_rdna3_wave64.md; RDNA4: `MEASURED` an
 * RX 9070 XT, the instruction against the two products one rounding apart, 7.6e-6 at most over a million pairs of halves
 * below 4, measurements/2026-11-10_amd_radeon_wave64.md) — and the two products widened and added on any other. */
typedef _Float16 amd_rocm_base__half2 __attribute__((ext_vector_type(2)));   /* two halves, one register */
static __device__ inline float nn_amd_rocm_base__silicon__dot2(uint32_t a, uint32_t b, float c) {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(amd_rocm_base__half2, a),
                                  __builtin_bit_cast(amd_rocm_base__half2, b), c, false);
#else
    c += nn_amd_rocm_base__silicon__half_to_float((uint16_t)(a & 0xFFFFu)) * nn_amd_rocm_base__silicon__half_to_float((uint16_t)(b & 0xFFFFu));
    c += nn_amd_rocm_base__silicon__half_to_float((uint16_t)(a >> 16)) * nn_amd_rocm_base__silicon__half_to_float((uint16_t)(b >> 16));
    return c;
#endif
}
#define NN__SILICON__DOT2__ANSWER nn_amd_rocm_base__silicon__dot2

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_NN_CUH */
