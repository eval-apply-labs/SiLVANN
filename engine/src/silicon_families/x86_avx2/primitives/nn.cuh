#ifndef SILVANN__SILICON_FAMILIES_X86_AVX2_PRIMITIVES_NN_CUH
#define SILVANN__SILICON_FAMILIES_X86_AVX2_PRIMITIVES_NN_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#include "../../../packages/nn/contracts/defaults.cuh"   /* NN__ARITHMETIC__FAST */
#include "../../../packages/nn/contracts/abi/gpu.cuh"    /* what is answered here */
#include "pool.cuh"                                      /* where a launch's blocks run */

/* ══ nn's REQUESTS, ANSWERED — x86_avx2 ═════════════════════════════════════════════════════════════════
 * ⭐ A BLOCK IS ONE THREAD RUNNING THE BODY ON ONE LANE: `lanes()` is 1, so a body's lane loop is the whole
 * row and its combine step is the identity, exactly as on the host — and `blocks()` is the launch's own
 * count, spread over the pool, so a body that strides rows by block (every matvec) runs them in parallel.
 * The arithmetic is libm's, and a half is widened by F16C. */

/* One launch: every block of the door's struct-taking block function, on the pool, returning when done.
 * `args[0]` is the door's struct (`packages/nn/gpu/doors.cuh`, the host-threads form). */
static inline void nn_x86_avx2__silicon__launch(const void* kernel, const char* name, uint32_t blocks, uint32_t threads,
                                       void** args, const size_t* sizes, uint32_t count) {
    (void)name; (void)threads; (void)sizes; (void)count;
    x86_avx2__zzpackage_run(blocks, (void (*)(void*))kernel, args[0]);
}
#define NN__SILICON__LAUNCH__ANSWER nn_x86_avx2__silicon__launch

static __device__ inline uint32_t nn_x86_avx2__silicon__block(void)  { return x86_avx2__zzpackage_block; }
#define NN__SILICON__BLOCK__ANSWER nn_x86_avx2__silicon__block
static __device__ inline uint32_t nn_x86_avx2__silicon__blocks(void) { return x86_avx2__zzpackage_blocks; }
#define NN__SILICON__BLOCKS__ANSWER nn_x86_avx2__silicon__blocks
/* The GEMM's tile: four rows of the matrix by four of `x`, sixteen running sums — what AVX2's sixteen
 * registers hold. */
static __device__ inline nn__gemm_tile nn_x86_avx2__silicon__gemm_tile(void) { nn__gemm_tile t = {4u, 4u}; return t; }
#define NN__SILICON__GEMM_TILE__ANSWER nn_x86_avx2__silicon__gemm_tile

#ifndef X86_AVX2__F16C
#define X86_AVX2__F16C 1                          /* F16C's widening; x86_base, built for processors without it, says 0 */
#endif
/* A half as a float: F16C's own conversion — or, without it (x86_base), in C: the sign, the exponent rebased, a subnormal
 *   normalised, an infinity or a NaN kept, exact, as every half is a float. */
static __device__ inline float nn_x86_avx2__silicon__half_to_float(uint16_t h) {
#if X86_AVX2__F16C
    return _cvtsh_ss(h);
#else
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exponent = (uint32_t)(h >> 10) & 0x1fu, mantissa = (uint32_t)h & 0x3ffu;
    uint32_t bits = sign;
    if (exponent == 0x1fu) {
        bits |= 0x7f800000u | (mantissa << 13);
    } else if (exponent != 0u) {
        bits |= ((exponent + 112u) << 23) | (mantissa << 13);
    } else if (mantissa != 0u) {
        uint32_t m = mantissa, shifts = 0u;
        while ((m & 0x400u) == 0u) { m <<= 1; ++shifts; }
        bits |= ((113u - shifts) << 23) | ((m & 0x3ffu) << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
#endif
}
#define NN__SILICON__HALF_TO_FLOAT__ANSWER nn_x86_avx2__silicon__half_to_float

#endif /* SILVANN__SILICON_FAMILIES_X86_AVX2_PRIMITIVES_NN_CUH */
