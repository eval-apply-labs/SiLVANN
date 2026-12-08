#ifndef SILVANN__SILICON_FAMILIES_ARM_BASE_PRIMITIVES_NN_CUH
#define SILVANN__SILICON_FAMILIES_ARM_BASE_PRIMITIVES_NN_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include "../../../packages/nn/contracts/defaults.cuh"   /* NN__ARITHMETIC__FAST */
#include "../../../packages/nn/contracts/abi/gpu.cuh"    /* what is answered here */
#include "pool.cuh"                                      /* where a launch's blocks run */

/* ══ nn's REQUESTS, ANSWERED — arm_base ═══════════════════════════════════════════════════════════════════
 * ⭐ A BLOCK IS ONE THREAD RUNNING THE BODY ON ONE LANE: `lanes()` is 1, so a body's lane loop is the whole
 * row and its combine step is the identity, exactly as on the host — and `blocks()` is the launch's own
 * count, spread over the pool, so a body that strides rows by block (every matvec) runs them in parallel.
 * The arithmetic is libm's, and a half is widened by the processor's own conversion (`__fp16`, Armv8's FCVT). */

/* One launch: every block of the door's struct-taking block function, on the pool, returning when done.
 * `args[0]` is the door's struct (`packages/nn/gpu/doors.cuh`, the host-threads form). */
static inline void nn_arm_base__silicon__launch(const void* kernel, const char* name, uint32_t blocks, uint32_t threads,
                                       void** args, const size_t* sizes, uint32_t count) {
    (void)name; (void)threads; (void)sizes; (void)count;
    arm_base__zzpackage_run(blocks, (void (*)(void*))kernel, args[0]);
}
#define NN__SILICON__LAUNCH__ANSWER nn_arm_base__silicon__launch


static __device__ inline uint32_t nn_arm_base__silicon__block(void)  { return arm_base__zzpackage_block; }
#define NN__SILICON__BLOCK__ANSWER nn_arm_base__silicon__block
static __device__ inline uint32_t nn_arm_base__silicon__blocks(void) { return arm_base__zzpackage_blocks; }
#define NN__SILICON__BLOCKS__ANSWER nn_arm_base__silicon__blocks
/* The GEMM's tile: four rows of the matrix by four of `x`, sixteen running sums — as `x86_avx2`'s; Armv8 has 32
 * vector registers, room for a larger one where an override measures it. */
static __device__ inline nn__gemm_tile nn_arm_base__silicon__gemm_tile(void) { nn__gemm_tile t = {4u, 4u}; return t; }
#define NN__SILICON__GEMM_TILE__ANSWER nn_arm_base__silicon__gemm_tile

/* A half as a float: the processor's own conversion. */
static __device__ inline float nn_arm_base__silicon__half_to_float(uint16_t h) {
    union { uint16_t u; __fp16 f; } v;
    v.u = h;
    return (float)v.f;
}
#define NN__SILICON__HALF_TO_FLOAT__ANSWER nn_arm_base__silicon__half_to_float

#endif /* SILVANN__SILICON_FAMILIES_ARM_BASE_PRIMITIVES_NN_CUH */
