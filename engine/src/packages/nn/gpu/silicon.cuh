#ifndef SILVANN__PACKAGES_NN_GPU_SILICON_CUH
#define SILVANN__PACKAGES_NN_GPU_SILICON_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "../contracts/abi/gpu.cuh"   /* the primitives' declarations, and the tile's type */
#ifndef __OPENCL_C_VERSION__
#include <stddef.h>
#include <stdint.h>
#endif
/* ⛔ libm's header only where no card's compiler brings its own math: in C++ it puts `using std::…` for every function
 *   of it into the global namespace, where a later call may take another overload. Without it a card's compile reads
 *   what it read before these doors, to the token (`MEASURED` node03 12-07: gfx906's preprocessed unit, the doors'
 *   names mapped back, is main's but for nn's unused bases; with it, 97 `using std::…` more). */
#if !defined(__OPENCL_C_VERSION__) && !defined(__HIPCC__) && !defined(__CUDACC__)
#include <math.h>
#endif

/* ══ ⭐⭐ nn's SILICON PRIMITIVES — EACH A DOOR, ITS BASE nn's, A FAMILY'S ANSWER WHERE IT HAS ONE ══════════════════
 *
 * ⚖ 2026-12-07 *"i think we can create the nn_base of all these silicon primitives, and simply throw an error in them if
 * we expect them to be overwritten. it is more because each door needs to be resolved from nn"*. A body asks for its
 * arithmetic, its lane and its combine step by the primitives `contracts/abi/gpu.cuh` declares, and for each:
 *     nn__silicon__<p>             the door, what every body calls — defined here, once, for every build
 *     nn_base__silicon__<p>        nn's own answer: a body as one lane of one block, libm's arithmetic — the serial loop
 *                                  the body is, correct on every family, the host's reference among them
 *     nn_<family>__silicon__<p>    a family's answer, where its silicon does it its own way — the card's lane and fold,
 *                                  its fast exponent, its half conversion, a CPU pool's blocks — named by the family as
 *                                  `#define NN__SILICON__<P>__ANSWER nn_<family>__silicon__<p>` before this file
 * ⛳ RESOLVED WHEN THE FAMILY IS COMPILED, NOT WHEN IT RUNS: a primitive runs inside a kernel, a lane at a time, so it is
 *   no table's pointer — the door is a name, `#define nn__silicon__<p> NN__SILICON__<P>__ANSWER`, and a body's call is
 *   the answer's own call. ⛔ NOT A FUNCTION FORWARDING TO IT: a forwarding function, inlined or not, moved the
 *   scheduling of ten kernels on gfx906 (`MEASURED`, ▶ `amd_rocm_base/nn.cuh`'s shuffles), so a body here calls what it
 *   called before under its new name. A family's own code, written before this file, calls its own answers by name.
 * ⛳ LAUNCH IS THE ONE WITHOUT A BASE ON A CARD: it starts a body on the device, which only the family's runtime can do.
 *   Where the doors are host functions (`SYS__SILICON_FAMILY__RUNS_ON_HOST_THREADS`, the CPU families) its base runs the
 *   door's block function once on the calling thread — block 0 of 1, what the base `block` and `blocks` answer, so the
 *   body walks every row itself; a family that answers `block` or `blocks` answers `launch` too. Where the doors are
 *   kernels a family that does not answer it does not build (▶ `doors.cuh`).
 * ⛳ OpenCL C has its own spellings for the arithmetic (`exp`, not `expf`), so an OpenCL family's generated source
 *   answers every primitive in its prelude (`scripts/opencl_kernel_source.py`) and the bases are not compiled there. */

#ifndef __OPENCL_C_VERSION__
/* ── nn's own answers ─────────────────────────────────────────────────────────────────────────────────────────────
 * ⚠ NOT BIT-IDENTICAL TO A CARD'S: a device `expf` is the card's own, not libm's, so an oracle comparing softmax or
 * rmsnorm across the two to the last bit will find that out — a tolerance, not a reimplementation. */
static __device__ inline float nn_base__silicon__expf(float x)  { return expf(x); }
static __device__ inline float nn_base__silicon__sqrtf(float x) { return sqrtf(x); }
static __device__ inline float nn_base__silicon__logf(float x)  { return logf(x); }
static __device__ inline float nn_base__silicon__cosf(float x)  { return cosf(x); }
static __device__ inline float nn_base__silicon__sinf(float x)  { return sinf(x); }

/* One lane of one block, so a body runs as the serial loop it is. */
static __device__ inline uint32_t nn_base__silicon__lane(void)   { return 0u; }
static __device__ inline uint32_t nn_base__silicon__lanes(void)  { return 1u; }
static __device__ inline uint32_t nn_base__silicon__block(void)  { return 0u; }
static __device__ inline uint32_t nn_base__silicon__blocks(void) { return 1u; }
/* One lane holds the whole of the block's work, so its part is already the answer. */
static __device__ inline float nn_base__silicon__lanes_sum(float part) { return part; }
static __device__ inline float nn_base__silicon__lanes_max(float part) { return part; }
static __device__ inline void nn_base__silicon__lanes_sums(float* parts, uint32_t n) { (void)parts; (void)n; }

/* A half as a float, without a half type: the half's exponent and mantissa, moved into a float's place, are the half's
 * value times 2^-112 — for a subnormal too — so one multiply puts it right; infinity and NaN keep their payload.
 * `MEASURED`: bit-identical to nn's own conversion on all 65,536 halves. */
static __device__ inline float nn_base__silicon__half_to_float(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16, rest = (uint32_t)h & 0x7FFFu;
    union { uint32_t u; float f; } v;
    if (rest >= 0x7C00u) {
        v.u = sign | 0x7F800000u | ((rest & 0x3FFu) << 13);
    } else {
        v.u = rest << 13;
        v.f *= 0x1p112f;
        v.u |= sign;
    }
    return v.f;
}
/* The GEMM's tile: small, so a body run as one lane still runs the tile loops a card runs, with more than one row of
 * each. */
static __device__ inline nn__gemm_tile nn_base__silicon__gemm_tile(void) { nn__gemm_tile t = {2u, 4u}; return t; }

/* The doors as host functions: the block function once, on the calling thread. */
#ifdef SYS__SILICON_FAMILY__RUNS_ON_HOST_THREADS
static inline void nn_base__silicon__launch(const void* kernel, const char* name, uint32_t blocks, uint32_t threads,
                                            void** args, const size_t* sizes, uint32_t count) {
    (void)name; (void)blocks; (void)threads; (void)sizes; (void)count;
    ((void (*)(void*))kernel)(args[0]);
}
#  ifndef NN__SILICON__LAUNCH__ANSWER
#  define NN__SILICON__LAUNCH__ANSWER nn_base__silicon__launch
#  endif
#endif

/* ── each answer: the family's where it named one, nn's otherwise ─────────────────────────────────────────────── */
#ifndef NN__SILICON__EXPF__ANSWER
#define NN__SILICON__EXPF__ANSWER           nn_base__silicon__expf
#endif
#ifndef NN__SILICON__SQRTF__ANSWER
#define NN__SILICON__SQRTF__ANSWER          nn_base__silicon__sqrtf
#endif
#ifndef NN__SILICON__LOGF__ANSWER
#define NN__SILICON__LOGF__ANSWER           nn_base__silicon__logf
#endif
#ifndef NN__SILICON__COSF__ANSWER
#define NN__SILICON__COSF__ANSWER           nn_base__silicon__cosf
#endif
#ifndef NN__SILICON__SINF__ANSWER
#define NN__SILICON__SINF__ANSWER           nn_base__silicon__sinf
#endif
#ifndef NN__SILICON__LANE__ANSWER
#define NN__SILICON__LANE__ANSWER           nn_base__silicon__lane
#endif
#ifndef NN__SILICON__LANES__ANSWER
#define NN__SILICON__LANES__ANSWER          nn_base__silicon__lanes
#endif
#ifndef NN__SILICON__BLOCK__ANSWER
#define NN__SILICON__BLOCK__ANSWER          nn_base__silicon__block
#endif
#ifndef NN__SILICON__BLOCKS__ANSWER
#define NN__SILICON__BLOCKS__ANSWER         nn_base__silicon__blocks
#endif
#ifndef NN__SILICON__LANES_SUM__ANSWER
#define NN__SILICON__LANES_SUM__ANSWER      nn_base__silicon__lanes_sum
#endif
#ifndef NN__SILICON__LANES_MAX__ANSWER
#define NN__SILICON__LANES_MAX__ANSWER      nn_base__silicon__lanes_max
#endif
#ifndef NN__SILICON__LANES_SUMS__ANSWER
#define NN__SILICON__LANES_SUMS__ANSWER     nn_base__silicon__lanes_sums
#endif
#ifndef NN__SILICON__LANES_TREES__ANSWER
#define NN__SILICON__LANES_TREES__ANSWER    nn_base__silicon__lanes_trees
#endif
#ifndef NN__SILICON__HALF_TO_FLOAT__ANSWER
#define NN__SILICON__HALF_TO_FLOAT__ANSWER  nn_base__silicon__half_to_float
#endif
#ifndef NN__SILICON__DOT2__ANSWER
#define NN__SILICON__DOT2__ANSWER           nn_base__silicon__dot2
#endif
#ifndef NN__SILICON__GEMM_TILE__ANSWER
#define NN__SILICON__GEMM_TILE__ANSWER      nn_base__silicon__gemm_tile
#endif
#endif /* not OpenCL C */

/* ── the doors: each the name every body calls, its answer the family's or nn's ─────────────────────────────────── */
#define nn__silicon__expf           NN__SILICON__EXPF__ANSWER
#define nn__silicon__sqrtf          NN__SILICON__SQRTF__ANSWER
#define nn__silicon__logf           NN__SILICON__LOGF__ANSWER
#define nn__silicon__cosf           NN__SILICON__COSF__ANSWER
#define nn__silicon__sinf           NN__SILICON__SINF__ANSWER
#define nn__silicon__lane           NN__SILICON__LANE__ANSWER
#define nn__silicon__lanes          NN__SILICON__LANES__ANSWER
#define nn__silicon__block          NN__SILICON__BLOCK__ANSWER
#define nn__silicon__blocks         NN__SILICON__BLOCKS__ANSWER
#define nn__silicon__lanes_sum      NN__SILICON__LANES_SUM__ANSWER
#define nn__silicon__lanes_max      NN__SILICON__LANES_MAX__ANSWER
#define nn__silicon__lanes_sums     NN__SILICON__LANES_SUMS__ANSWER
#define nn__silicon__lanes_trees    NN__SILICON__LANES_TREES__ANSWER
#define nn__silicon__half_to_float  NN__SILICON__HALF_TO_FLOAT__ANSWER
#define nn__silicon__dot2           NN__SILICON__DOT2__ANSWER
#define nn__silicon__gemm_tile      NN__SILICON__GEMM_TILE__ANSWER
#if !defined(__OPENCL_C_VERSION__) && defined(NN__SILICON__LAUNCH__ANSWER)
#define nn__silicon__launch         NN__SILICON__LAUNCH__ANSWER
#endif

#ifndef __OPENCL_C_VERSION__
/* Two halves by two halves onto a float, in the order a sum over the columns has; the halves through the door, so a
 * family's own conversion is the one used — which is why it is defined after the doors. */
static __device__ inline float nn_base__silicon__dot2(uint32_t a, uint32_t b, float c) {
    return (c + nn__silicon__half_to_float((uint16_t)(a & 0xffffu)) * nn__silicon__half_to_float((uint16_t)(b & 0xffffu)))
         + nn__silicon__half_to_float((uint16_t)(a >> 16)) * nn__silicon__half_to_float((uint16_t)(b >> 16));
}
#endif

#ifndef __OPENCL_C_VERSION__
/* nn's answer for any family: each partial handed to every lane by a fold the other lanes add zeros to (a partial and zeros
 * sum to the partial exactly), then the tree — correct wherever `lanes_sums` is, a fold a partial; a family with its block's
 * shared memory answers it in two waits. */
static __device__ inline void nn_base__silicon__lanes_trees(float* parts, uint32_t n) {
    const uint32_t lane = nn__silicon__lane();
    for (uint32_t k = 0u; k < n; ++k) {
        float t[NN__SILICON__TREE_PARTIALS];
        for (uint32_t i = 0u; i < NN__SILICON__TREE_PARTIALS; ++i) t[i] = i == lane ? parts[k] : 0.0f;
        nn__silicon__lanes_sums(t, NN__SILICON__TREE_PARTIALS);
        for (uint32_t h = NN__SILICON__TREE_PARTIALS / 2u; h >= 1u; h /= 2u)
            for (uint32_t i = 0u; i < h; ++i) t[i] = t[i] + t[i + h];
        parts[k] = t[0];
    }
}
#endif

#endif /* SILVANN__PACKAGES_NN_GPU_SILICON_CUH */
