#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_NN_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_NN_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <cuda_fp16.h>
#include "../../packages/nn/contracts/defaults.cuh"   /* NN__ARITHMETIC__FAST */
#include "../../packages/nn/contracts/abi/gpu.cuh"    /* what is answered here, and NN__SILICON__LANES_MAX */

#ifndef NN__ARITHMETIC__FAST
#define NN__ARITHMETIC__FAST 0
#endif

/* ══ nn's REQUESTS, ANSWERED — nvidia_cuda12 ══════════════════════════════════════════════════════════
 * What nn asks a family for (`nn/contracts/abi/gpu.cuh`), and only that: the call that starts a kernel,
 * and the arithmetic its bodies use. nn's kernels and doors are nn's own (`nn/gpu/doors.cuh`) and are
 * written against these, so this file is the whole of what CUDA adds to them. */

/* Start `kernel` on `blocks` blocks of `threads` threads, with `args` holding a pointer to each of its
 * arguments, in order — CUDA's own launch by pointer. It returns once the launch is queued; the work is
 * waited for with sys's `sys__device__completed`. A launch over no blocks has nothing to do and is not made (CUDA
 * refuses an empty grid); a launch CUDA refuses is named on stderr and remembered for its device's next wait, which
 * then answers that the work did not complete (▶ sys.cuh, `launch_refused`). */
static inline void nn_nvidia_cuda12__silicon__launch(const void* kernel, const char* name, uint32_t blocks, uint32_t threads,
                                       void** args, const size_t* sizes, uint32_t count) {
    (void)sizes; (void)count;   /* a launch by pointer needs only the address */
    if (blocks == 0u) return;
    const cudaError_t e = cudaLaunchKernel(kernel, dim3(blocks), dim3(threads), args, 0, 0);
    nvidia_cuda12__zzpackage_queued = 1u;   /* the calling verb returns before the card has run it (▶ sys.cuh) */
    if (e != cudaSuccess) {
        fprintf(stderr, "nvidia_cuda12: %s did not launch (%u blocks of %u): %s\n", name, blocks, threads, cudaGetErrorString(e));
        nvidia_cuda12__zzpackage_launch_refused();
    }
}
#define NN__SILICON__LAUNCH__ANSWER nn_nvidia_cuda12__silicon__launch

/* The arithmetic, from CUDA's device library: the precise functions unless nn's `NN__ARITHMETIC__FAST`
 * asks for the card's fast ones, for the reasons nn gives. */
static __device__ inline float nn_nvidia_cuda12__silicon__expf(float x) {
#if NN__ARITHMETIC__FAST
    return __expf(x);
#else
    return expf(x);
#endif
}
#define NN__SILICON__EXPF__ANSWER nn_nvidia_cuda12__silicon__expf
static __device__ inline float nn_nvidia_cuda12__silicon__logf(float x) {
#if NN__ARITHMETIC__FAST
    return __logf(x);
#else
    return logf(x);
#endif
}
#define NN__SILICON__LOGF__ANSWER nn_nvidia_cuda12__silicon__logf

/* Which lane of its block a body runs on, and how many the block has. */
static __device__ inline uint32_t nn_nvidia_cuda12__silicon__lane(void)  { return (uint32_t)threadIdx.x; }
#define NN__SILICON__LANE__ANSWER nn_nvidia_cuda12__silicon__lane
static __device__ inline uint32_t nn_nvidia_cuda12__silicon__lanes(void) { return (uint32_t)blockDim.x; }
#define NN__SILICON__LANES__ANSWER nn_nvidia_cuda12__silicon__lanes
static __device__ inline uint32_t nn_nvidia_cuda12__silicon__block(void)  { return (uint32_t)blockIdx.x; }
#define NN__SILICON__BLOCK__ANSWER nn_nvidia_cuda12__silicon__block
static __device__ inline uint32_t nn_nvidia_cuda12__silicon__blocks(void) { return (uint32_t)gridDim.x; }
#define NN__SILICON__BLOCKS__ANSWER nn_nvidia_cuda12__silicon__blocks

/* The block's sums or largests, handed to every lane: each lane's parts go into block-shared memory, eight at a time,
 * each is folded pairwise in a fixed order (so a run is repeatable, and a value's answer is the same folded alone or
 * with others), and every lane reads the results. Or nn's tree (`NVIDIA_CUDA12__ZZPRIVATE_TREE`): lane i's part is
 * partial i of NN__SILICON__TREE_PARTIALS, the lanes past them adding nothing and a partial no lane holds +0, folded by
 * nn's halving tree — partial i + partial i + h for every i < h, h = P/2 … 1, a wait a step — partial 0 the sum.
 * ⛳ THE LAST WAIT IS WHAT LETS THE NEXT CALL REUSE THE SAME MEMORY: without it a fast lane could write
 * its next part before a slow one had read this answer. */
#define NVIDIA_CUDA12__ZZPRIVATE_FOLDS 8u
#define NVIDIA_CUDA12__ZZPRIVATE_SUM 0u
#define NVIDIA_CUDA12__ZZPRIVATE_LARGEST 1u
#define NVIDIA_CUDA12__ZZPRIVATE_TREE 2u
static __device__ inline void nvidia_cuda12__zzprivate_fold(float* part, uint32_t length, uint32_t how) {
    __shared__ float parts[NVIDIA_CUDA12__ZZPRIVATE_FOLDS][NN__SILICON__LANES_MAX];
    const uint32_t me = (uint32_t)threadIdx.x, lanes = (uint32_t)blockDim.x;
    for (uint32_t k0 = 0u; k0 < length; k0 += NVIDIA_CUDA12__ZZPRIVATE_FOLDS) {
        const uint32_t m = length - k0 < NVIDIA_CUDA12__ZZPRIVATE_FOLDS ? length - k0 : NVIDIA_CUDA12__ZZPRIVATE_FOLDS;
        for (uint32_t k = 0u; k < m; ++k) parts[k][me] = part[k0 + k];
        if (how == NVIDIA_CUDA12__ZZPRIVATE_TREE)
            for (uint32_t j = me + lanes; j < NN__SILICON__TREE_PARTIALS; j += lanes)
                for (uint32_t k = 0u; k < m; ++k) parts[k][j] = 0.0f;
        __syncthreads();
        if (how == NVIDIA_CUDA12__ZZPRIVATE_TREE) {
            for (uint32_t h = NN__SILICON__TREE_PARTIALS / 2u; h >= 1u; h /= 2u) {
                if (me < h)
                    for (uint32_t k = 0u; k < m; ++k) parts[k][me] = parts[k][me] + parts[k][me + h];
                __syncthreads();
            }
        } else {
            for (uint32_t w = 1u; w < lanes; w <<= 1) {
                if ((me % (2u * w)) == 0u && me + w < lanes)
                    for (uint32_t k = 0u; k < m; ++k)
                        parts[k][me] = how == NVIDIA_CUDA12__ZZPRIVATE_LARGEST ? fmaxf(parts[k][me], parts[k][me + w])
                                                                               : parts[k][me] + parts[k][me + w];
                __syncthreads();
            }
        }
        for (uint32_t k = 0u; k < m; ++k) part[k0 + k] = parts[k][0];
        __syncthreads();
    }
}
static __device__ inline float nn_nvidia_cuda12__silicon__lanes_sum(float part) { nvidia_cuda12__zzprivate_fold(&part, 1u, NVIDIA_CUDA12__ZZPRIVATE_SUM); return part; }
#define NN__SILICON__LANES_SUM__ANSWER nn_nvidia_cuda12__silicon__lanes_sum
static __device__ inline float nn_nvidia_cuda12__silicon__lanes_max(float part) { nvidia_cuda12__zzprivate_fold(&part, 1u, NVIDIA_CUDA12__ZZPRIVATE_LARGEST); return part; }
#define NN__SILICON__LANES_MAX__ANSWER nn_nvidia_cuda12__silicon__lanes_max
/* Several sums, a tile of eight waiting for the block as often as one does. */
static __device__ inline void nn_nvidia_cuda12__silicon__lanes_sums(float* part, uint32_t n) { nvidia_cuda12__zzprivate_fold(part, n, NVIDIA_CUDA12__ZZPRIVATE_SUM); }
#define NN__SILICON__LANES_SUMS__ANSWER nn_nvidia_cuda12__silicon__lanes_sums
/* ⭐ nn's tree over the partials in one fold, eight sums a round (nn's own answer folds the block 64 times a sum, a fold a
 *   partial: `MEASURED` the precision's 5060 Ti, Inkling 2 Mini's 20k prompt, nn's pointwise_multiply_l2_clip_scale body
 *   0.33 s of the card with a block's one `lanes_sum`, 13.65 s with nn's tree by nn's answer). */
static __device__ inline void nn_nvidia_cuda12__silicon__lanes_trees(float* parts, uint32_t n) { nvidia_cuda12__zzprivate_fold(parts, n, NVIDIA_CUDA12__ZZPRIVATE_TREE); }
#define NN__SILICON__LANES_TREES__ANSWER nn_nvidia_cuda12__silicon__lanes_trees
/* The GEMM's tile: one row of the matrix a block, as the gemv, each decoded code multiplied into eight rows
 * of `x`. */
static __device__ inline nn__gemm_tile nn_nvidia_cuda12__silicon__gemm_tile(void) { nn__gemm_tile t = {1u, 8u}; return t; }
#define NN__SILICON__GEMM_TILE__ANSWER nn_nvidia_cuda12__silicon__gemm_tile

/* A half as a float: the card's own conversion, one instruction. */
static __device__ inline float nn_nvidia_cuda12__silicon__half_to_float(uint16_t h) { return __half2float(__ushort_as_half(h)); }
#define NN__SILICON__HALF_TO_FLOAT__ANSWER nn_nvidia_cuda12__silicon__half_to_float

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_NN_CUH */
