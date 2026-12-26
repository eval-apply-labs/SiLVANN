#ifndef SILVANN__PACKAGES_NN_GPU_KERNELS_FLOAT_CUH
#define SILVANN__PACKAGES_NN_GPU_KERNELS_FLOAT_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#ifndef __OPENCL_C_VERSION__
#include <stdint.h>
#include <math.h>                          /* fmaf, where no builtin says it */
#endif

/* ══ ⭐⭐ nn's OWN FLOAT ARITHMETIC — THE SAME BITS ON EVERY DEVICE ══════════════════════════════════════════════════
 *
 * ⚖ 2026-12-09 *"yes do the exp for the activation"*: a card and a CPU computing the same activation from the same
 * input give the same bytes. A library's `expf` is its own — HIP's device library and libm's are an ulp apart in one
 * element of a few thousand (`MEASURED` node03, measurements/2026-12-09_nn272_a_gemm_node03.md, the localisation) — so
 * the exponential here is nn's, one algorithm in floats that every compiler runs as written.
 *
 * ⛳ A PRODUCT AND A SUM ARE EACH ROUNDED BY THEMSELVES. A fused multiply-add rounds once where the two round twice, so
 *   a compiler that fuses gives other bits, and a processor without FMA (Ivy Bridge, `x86_base`) cannot fuse at all.
 *   HIP's and nvcc's defaults fuse across statements, and GCC's does in C++, so every product and sum meant to be the
 *   same everywhere is written with the two below, and each compiler is told in its own words:
 *     HIP                  `fp contract(off)` for the function: HIP's `__fmul_rn` is a plain `x * y`, which it fuses
 *                          (`MEASURED` node03: written with it, gfx906's compile of this exponential held eight
 *                          `v_fmac_f32` and a `v_fma_f32`; with the pragma none — ▶ the record named below)
 *     CUDA                 `__fmul_rn` and `__fadd_rn`, intrinsics nvcc never fuses
 *     OpenCL C             `FP_CONTRACT OFF` for the function
 *     GCC and clang        the result through an empty `asm` that holds it in a register: nothing fuses across it,
 *                          whatever `-ffp-contract` says
 *     MSVC                 plain: it fuses only under `/fp:contract`, which no build here names (`ASSUMED`: Visual
 *                          Studio 2022's documented default; a Windows build fused would show as the host's bytes
 *                          differing from the card's in `test/src_nn_float.cpp`). */
static __device__ inline float nn_base__float__multiply(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang fp contract(off)
    return a * b;
#elif defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#elif defined(__OPENCL_C_VERSION__)
#pragma OPENCL FP_CONTRACT OFF
    return a * b;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    float product = a * b;
    __asm__("" : "+x"(product));
    return product;
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    float product = a * b;
    __asm__("" : "+w"(product));
    return product;
#elif defined(__GNUC__) || defined(__clang__)
    float product = a * b;
    __asm__("" : "+m"(product));
    return product;
#else
    return a * b;
#endif
}
static __device__ inline float nn_base__float__add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang fp contract(off)
    return a + b;
#elif defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#elif defined(__OPENCL_C_VERSION__)
#pragma OPENCL FP_CONTRACT OFF
    return a + b;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    float sum = a + b;
    __asm__("" : "+x"(sum));
    return sum;
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    float sum = a + b;
    __asm__("" : "+w"(sum));
    return sum;
#elif defined(__GNUC__) || defined(__clang__)
    float sum = a + b;
    __asm__("" : "+m"(sum));
    return sum;
#else
    return a + b;
#endif
}
/* A quotient, rounded once to the nearest — what `/` is on every compiler here at its default flags. On CUDA it is
 *   written `__fdiv_rn`, the same rounding, because nvcc 13.1 to 13.5 compiles a plain `/` in nn's int8 GEMV body so that
 *   each block's loop starts a stride late and its last pass reads past the matrix (`MEASURED` on a GB10, sm_121 and sm_120:
 *   13.0.3 and 12.9.1 correct, 13.1.2 to 13.5.1 an invalid read; with `__fdiv_rn` 13.3's whole bench 872 · 0 —
 *   measurements/2026-12-22_six_arm_gb10_rental.md, its nvidia_repro/). A division is never fused, so elsewhere it is plain. */
static __device__ inline float nn_base__float__divide(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}
/* ...and a fused multiply-add, `a · b + c` rounded once — NN-274's leaves (⚖ 2026-12-14 *"yes, rewrite it with FMA leaves of
 *   4 and the tree"*) — said in each compiler's own words, never left to its contraction: on a processor without FMA (Ivy
 *   Bridge, `x86_base`) the library's `fmaf`, which rounds once all the same. */
static __device__ inline float nn_base__float__multiply_add(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_fmaf(a, b, c);
#elif defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#elif defined(__OPENCL_C_VERSION__)
    return fma(a, b, c);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_fmaf(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

/* The float whose 32 bits are `bits`. */
static __device__ inline float nn__float__zzprivate_from_bits(uint32_t bits) {
    union { float f; uint32_t u; } cast;
    cast.u = bits;
    return cast.f;
}

/* ⭐ e^x, nn's own: every product and sum rounded by itself (▶ above), so every device gives the same bits for the same x.
 *   ① x = k·ln2 + r, k the nearest integer to x·log₂e, so |r| ≤ ln2/2 (a little over where x·log₂e rounds the other
 *     way near a half). ln2 is two floats (Cody and Waite): the first, 0.693359375, has nine bits, so k times it is
 *     exact for every k here and x less it is exact too (the two are within a factor of two); the second part's
 *     product, k·2.121944417e-4, stays apart and is added after the polynomial, so the rounding of r costs the answer
 *     nothing at its own scale.
 *   ② e^r = 1 + r + r²·P(r), P of degree 5 fitted to e^r's relative error on |r| ≤ 0.354 (1.3e-9 with its float
 *     coefficients, 0.02 of an ulp of 1). 1 + r's first part is a sum and its rounding, both exact (Dekker's: 1 is the
 *     larger), so the answer rounds at its own scale once, where the small parts are added last.
 *   ③ times 2^k, made from its exponent's bits — exact, except where the answer is below the smallest normal float:
 *     there it is scaled in two steps, the first exact, so it rounds once.
 *   Beyond 88.7228317 the answer is the infinity, below −104 zero, and a NaN is itself.
 *   Within 1 ulp of e^x for every float x: `MEASURED` (`test/src_nn_float.cpp`, against libm's `exp` in doubles over
 *   all 2³² floats; ▶ measurements/2026-12-09_nn272_a_gemm_node03.md, the exponential). */
static __device__ inline float nn_base__float__exp(float x) {
    if (x != x) return x;
    if (x > 88.72283172607421875f) return nn__float__zzprivate_from_bits(0x7F800000u);
    if (x < -104.0f) return 0.0f;
    const float scaled = nn_base__float__multiply(x, 1.44269502162933349609375f);           /* x·log₂e */
    int k = (int)nn_base__float__add(scaled, scaled < 0.0f ? -0.5f : 0.5f);
    const float kf = (float)k;
    const float high = nn_base__float__add(x, -nn_base__float__multiply(kf, 0.693359375f)); /* exact */
    const float low = nn_base__float__multiply(kf, 2.121944417e-4f);                          /* −k·(ln2 − 0.693359375) */
    const float r = nn_base__float__add(high, low);
    float p = 1.978815126e-4f;
    p = nn_base__float__add(nn_base__float__multiply(p, r), 1.394687570e-3f);
    p = nn_base__float__add(nn_base__float__multiply(p, r), 8.333510719e-3f);
    p = nn_base__float__add(nn_base__float__multiply(p, r), 4.166626558e-2f);
    p = nn_base__float__add(nn_base__float__multiply(p, r), 1.666666567e-1f);
    p = nn_base__float__add(nn_base__float__multiply(p, r), 0.5f);
    const float tail = nn_base__float__add(low, nn_base__float__multiply(nn_base__float__multiply(r, r), p));
    const float head = nn_base__float__add(1.0f, high);
    const float lost = nn_base__float__add(high, -nn_base__float__add(head, -1.0f));        /* exact: 1 + high's rounding */
    float y = nn_base__float__add(head, nn_base__float__add(lost, tail));
    if (k > 127) {                                    /* 2^128 is no float: one factor of two first, exactly */
        y = nn_base__float__multiply(y, 2.0f);
        k = 127;
    }
    if (k < -126) {                                   /* below the normals: exact to 2^−24 or so, then one rounding */
        y = nn_base__float__multiply(y, nn__float__zzprivate_from_bits((uint32_t)(k + 126 + 127) << 23));
        k = -126;
    }
    return nn_base__float__multiply(y, nn__float__zzprivate_from_bits((uint32_t)(k + 127) << 23));
}

#endif /* SILVANN__PACKAGES_NN_GPU_KERNELS_FLOAT_CUH */
