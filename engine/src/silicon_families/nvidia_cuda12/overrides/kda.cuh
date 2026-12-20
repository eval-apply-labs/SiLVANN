#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_KDA_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_KDA_CUH
/* ══ KDA's DOORS, RUN FASTER — nvidia_cuda12 ══════════════════════════════════════════════════════════════════════════
 * nn's KDA doors (`nn/cpu/opcodes/kda__abi.cuh`), where this family covers them: the steps over a prompt's rows with their
 * decays made before, and a decoded position's step, at a head of 128. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ══ ⭐⭐ nn's ORDER AT A HEAD OF 128 (NN-290's 1a, ⚖ 2026-12-18 "go with P=64") ════════════════════════════════════
 * Every sum of a step is 1a's: its 4-byte units dealt round-robin to 64 partials, each an fma chain from +0, then the
 * halving tree (▶ nn's `nn__kda__zzprivate_step_head`) — so these kernels and nn's body agree to the bit:
 *   · |q|² and |k|²: 128 halves, 64 units of two, a unit a partial — every warp takes the whole sum, lane j's units 2j and
 *     2j + 1 (`up_norms`), and has it on every lane: no exchange across the block
 *   · (Sᵀk)_j and o_j: a float term a unit, so partial p is terms p and p + 64 — fma(t_{p+64}, ·, fma(t_p, ·, +0)) — and the
 *     tree, in the lane's registers (`up_column`); the +0 is the chain's start (a zero state's −0 products sum to +0)
 *   · the update S_ij ← fma(k_i · inv_k, δ_j, S_ij), its product rounded first, written as nn writes it
 *   · the readout's squares: the head's 128 halves, every lane's own — written to shared memory, one wait every lane of the
 *     block reaches (a buffer a row's parity, so a block one row ahead never writes what another still reads), then every
 *     warp the whole sum as |q|²
 * What is this family's own: the column stays in the lane's registers for every row of the call, read once and written
 * once, where nn's body reads and writes it through memory; the block is the 128 lanes that own a column. */
#define NVIDIA_CUDA12__ZZPRIVATE_KDA_D 128u
#define NVIDIA_CUDA12__ZZPRIVATE_KDA_BOUNDS __launch_bounds__(128)
/* Four elements' squares, lane j's units 2j and 2j + 1 of a vector of 128, each unit a partial: the sum, 1a's, on every lane. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_up_norms(float x0, float x1, float x2, float x3) {
    float a[2] = { __fmaf_rn(x1, x1, __fmaf_rn(x0, x0, 0.0f)), __fmaf_rn(x3, x3, __fmaf_rn(x2, x2, 0.0f)) };
    return __shfl_sync(0xFFFFFFFFu, nvidia_cuda12__zzpackage_up_tree(a), 0);
}
/* |v|² of a head's 128 halves at `v`, by the calling warp, on every lane of it. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_up_norms_halves(const uint16_t* v) {
    const uint32_t l = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint2 w = *(const uint2*)(const void*)(v + 4u * l);
    return nvidia_cuda12__zzprivate_up_norms(nn__silicon__half_to_float((uint16_t)(w.x & 0xFFFFu)), nn__silicon__half_to_float((uint16_t)(w.x >> 16)),
                                             nn__silicon__half_to_float((uint16_t)(w.y & 0xFFFFu)), nn__silicon__half_to_float((uint16_t)(w.y >> 16)));
}
/* The update of a column already decayed: (Sᵀk)_j, δ_j, the new column, o_j — each sum 1a's over 128 float terms. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_up_column(float* col, const uint16_t* q, const uint16_t* k, float vj, float beta,
                                                                          float inv_k) {
    float p[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float lo = __fmaf_rn(__fmul_rn(col[i + 64u], nn__silicon__half_to_float(k[i + 64u])), inv_k,
                                   __fmaf_rn(__fmul_rn(col[i], nn__silicon__half_to_float(k[i])), inv_k, 0.0f));
        const float hi = __fmaf_rn(__fmul_rn(col[i + 96u], nn__silicon__half_to_float(k[i + 96u])), inv_k,
                                   __fmaf_rn(__fmul_rn(col[i + 32u], nn__silicon__half_to_float(k[i + 32u])), inv_k, 0.0f));
        p[i] = __fadd_rn(lo, hi);
    }
#pragma unroll
    for (uint32_t h = 16u; h >= 1u; h /= 2u)
#pragma unroll
        for (uint32_t i = 0u; i < h; ++i) p[i] = __fadd_rn(p[i], p[i + h]);
    const float delta = __fmul_rn(__fadd_rn(vj, -p[0]), beta);
#pragma unroll
    for (uint32_t i = 0u; i < 128u; ++i) col[i] = __fmaf_rn(__fmul_rn(nn__silicon__half_to_float(k[i]), inv_k), delta, col[i]);
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float lo = __fmaf_rn(col[i + 64u], nn__silicon__half_to_float(q[i + 64u]), __fmaf_rn(col[i], nn__silicon__half_to_float(q[i]), 0.0f));
        const float hi = __fmaf_rn(col[i + 96u], nn__silicon__half_to_float(q[i + 96u]), __fmaf_rn(col[i + 32u], nn__silicon__half_to_float(q[i + 32u]), 0.0f));
        p[i] = __fadd_rn(lo, hi);
    }
#pragma unroll
    for (uint32_t h = 16u; h >= 1u; h /= 2u)
#pragma unroll
        for (uint32_t i = 0u; i < h; ++i) p[i] = __fadd_rn(p[i], p[i + h]);
    return p[0];
}
/* The readout's sum of squares: the head's 128 halves `oj`, a lane's own, through `buffer` (128 floats) — one wait. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_up_readout(float* buffer, float oj) {
    const uint32_t l = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP;
    buffer[nn__silicon__lane()] = oj;
    __syncthreads();
    return nvidia_cuda12__zzprivate_up_norms(buffer[4u * l], buffer[4u * l + 1u], buffer[4u * l + 2u], buffer[4u * l + 3u]);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_KDA_BOUNDS void nvidia_cuda12__zzprivate_kda_steps_decayed128(
    float* state, const uint16_t* convolved, const float* eg, const uint16_t* b, const uint16_t* gate, const uint16_t* weight, uint16_t* out,
    uint64_t heads, float epsilon, uint64_t rows, unsigned int* overflowed) {
    const uint32_t D = NVIDIA_CUDA12__ZZPRIVATE_KDA_D;
    const uint64_t j = nn__silicon__lane(), width = heads * D;
    const uint16_t* qs = convolved;
    const uint16_t* ks = convolved + rows * width;
    const uint16_t* vs = convolved + 2ull * rows * width;
    __shared__ float buffer[2][NVIDIA_CUDA12__ZZPRIVATE_KDA_D];
    for (uint64_t h = nn__silicon__block(); h < heads; h += nn__silicon__blocks()) {
        float* Sh = state + h * D * D;
        float col[NVIDIA_CUDA12__ZZPRIVATE_KDA_D];
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) col[i] = Sh[i * D + j];
        for (uint64_t t = 0ull; t < rows; ++t) {
            const uint64_t r = t * width + h * D;
            const uint16_t* q = qs + r;
            const uint16_t* k = ks + r;
            const float* e = eg + r;
            const float beta = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(b[t * heads + h])));
            const float inv_q = 1.0f / nn__silicon__sqrtf(nvidia_cuda12__zzprivate_up_norms_halves(q) + 1e-6f) / nn__silicon__sqrtf((float)D);
            const float inv_k = 1.0f / nn__silicon__sqrtf(nvidia_cuda12__zzprivate_up_norms_halves(k) + 1e-6f);
#pragma unroll
            for (uint32_t i = 0u; i < D; ++i) col[i] = __fmul_rn(col[i], e[i]);
            const float o = nvidia_cuda12__zzprivate_up_column(col, q, k, nn__silicon__half_to_float(vs[r + j]), beta, inv_k);
            const float oj = nn__silicon__half_to_float(nn_base__half__from_float(o * inv_q, overflowed));   /* rounded, as nn's readout is */
            const float oo = nvidia_cuda12__zzprivate_up_readout(buffer[t & 1u], oj);
            const float scale = 1.0f / nn__silicon__sqrtf(oo / (float)D + epsilon);
            const float gz = nn__silicon__half_to_float(gate[r + j]);
            out[r + j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(weight[j]) / (1.0f + nn__silicon__expf(-gz)), overflowed);
        }
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) Sh[i * D + j] = col[i];
    }
}
/* A head of 128, and `out` and the state apart from what the steps read; anything else is nn's. */
static void nn_nvidia_cuda12__matrix__attention_kimi_delta_step_decayed(float* state, const uint16_t* convolved, const float* eg, const uint16_t* b,
                                                      const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads,
                                                      uint64_t head_dimension, float epsilon, uint64_t rows, unsigned int* overflowed) {
    const uint64_t width = heads * head_dimension;
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + 3u * rows * width * 2u;
    const uint64_t e0 = (uint64_t)(uintptr_t)eg, e1 = e0 + rows * width * 4u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * width * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0) && (o1 <= e0 || e1 <= o0) && (s1 <= e0 || e1 <= s0);
    if (head_dimension != NVIDIA_CUDA12__ZZPRIVATE_KDA_D || heads == 0u || !apart) {
        nn_base__matrix__attention_kimi_delta_step_decayed(state, convolved, eg, b, gate, weight, out, heads, head_dimension, epsilon, rows, overflowed);
        return;
    }
    const uint32_t blocks = heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &state, &convolved, &eg, &b, &gate, &weight, &out, &heads, &epsilon, &rows, &overflowed };
    const size_t sizes[] = { sizeof state, sizeof convolved, sizeof eg, sizeof b, sizeof gate, sizeof weight, sizeof out, sizeof heads,
                             sizeof epsilon, sizeof rows, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_kda_steps_decayed128, "nvidia_cuda12__zzprivate_kda_steps_decayed128", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_KDA_D, args, sizes, 11u);
}

/* ⭐ ONE KDA STEP AT A HEAD OF 128 — nn's `nn__vector__attention_kimi_delta_step`, a decoded position's: the steps above at one row, each state row's
 *   decay made by nn's expressions (▶ nn's `nn__kda__zzprivate_step_head`: `lower · σ(e^{A_log} · (f_i + dt_i))`, then its
 *   exponential) and its sums 1a's (▶ above) — so a position decoded here and the prompt's rows agree to the bit, and both
 *   with nn's body. What is this family's own (a buffer a head's parity, as the steps' a row's):
 *   · each row's decay made once a warp, not once a lane: a lane makes rows `j % 32 + 32·m`, four of them, and each row's
 *     is read by a shuffle from the lane that made it — nn's body makes all 128 in every lane, 256 exponentials a lane
 *   · the column held in the lane's registers between the decay's pass and the update's, each state element stored as
 *     made: one row, so final */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_KDA_BOUNDS void nvidia_cuda12__zzprivate_kda_step128(
    float* state, const uint16_t* convolved, const uint16_t* f, const uint16_t* b, const uint16_t* dt, const uint16_t* a_log,
    const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads, float lower, float epsilon, unsigned int* overflowed) {
    const uint32_t D = NVIDIA_CUDA12__ZZPRIVATE_KDA_D, WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP, ROWS = D / WARP;
    const uint64_t j = nn__silicon__lane();
    __shared__ float buffer[2][NVIDIA_CUDA12__ZZPRIVATE_KDA_D];
    for (uint64_t h = nn__silicon__block(); h < heads; h += nn__silicon__blocks()) {
        float* Sh = state + h * D * D;
        const uint16_t* q = convolved + h * D;
        const uint16_t* k = convolved + heads * D + h * D;
        const uint16_t* v = convolved + 2ull * heads * D + h * D;
        const uint16_t* fh = f + h * D;
        const uint16_t* dh = dt + h * D;
        const float a = nn__silicon__expf(nn__silicon__half_to_float(a_log[h]));
        const float beta = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(b[h])));
        const float inv_q = 1.0f / nn__silicon__sqrtf(nvidia_cuda12__zzprivate_up_norms_halves(q) + 1e-6f) / nn__silicon__sqrtf((float)D);
        const float inv_k = 1.0f / nn__silicon__sqrtf(nvidia_cuda12__zzprivate_up_norms_halves(k) + 1e-6f);
        const uint32_t r = (uint32_t)(j % WARP);
        float eg[NVIDIA_CUDA12__ZZPRIVATE_KDA_D / NVIDIA_CUDA12__ZZPACKAGE_WARP];
#pragma unroll
        for (uint32_t m = 0u; m < ROWS; ++m) {
            const float gi = lower / (1.0f + nn__silicon__expf(-a * (nn__silicon__half_to_float(fh[r + m * WARP])
                                                                     + nn__silicon__half_to_float(dh[r + m * WARP]))));
            eg[m] = nn__silicon__expf(gi);
        }
        float col[NVIDIA_CUDA12__ZZPRIVATE_KDA_D];
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) col[i] = Sh[i * D + j];
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) col[i] = __fmul_rn(col[i], __shfl_sync(0xFFFFFFFFu, eg[i / WARP], (int)(i % WARP)));
        const float o = nvidia_cuda12__zzprivate_up_column(col, q, k, nn__silicon__half_to_float(v[j]), beta, inv_k);
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) Sh[i * D + j] = col[i];
        const float oj = nn__silicon__half_to_float(nn_base__half__from_float(o * inv_q, overflowed));   /* rounded, as nn's readout is */
        const float oo = nvidia_cuda12__zzprivate_up_readout(buffer[h & 1u], oj);
        const float scale = 1.0f / nn__silicon__sqrtf(oo / (float)D + epsilon);
        const float gz = nn__silicon__half_to_float(gate[h * D + j]);
        out[h * D + j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(weight[j]) / (1.0f + nn__silicon__expf(-gz)), overflowed);
    }
}
/* A head of 128, and `out` and the state apart from what the step reads; anything else is nn's. */
static void nn_nvidia_cuda12__vector__attention_kimi_delta_step(float* state, const uint16_t* convolved, const uint16_t* f, const uint16_t* b, const uint16_t* dt,
                                             const uint16_t* a_log, const uint16_t* gate, const uint16_t* weight, uint16_t* out,
                                             uint64_t heads, uint64_t head_dimension, float lower, float epsilon, unsigned int* overflowed) {
    const uint64_t width = heads * head_dimension;
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + 3u * width * 2u;
    const uint64_t f0 = (uint64_t)(uintptr_t)f, f1 = f0 + width * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + width * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0) && (o1 <= f0 || f1 <= o0) && (s1 <= f0 || f1 <= s0);
    if (head_dimension != NVIDIA_CUDA12__ZZPRIVATE_KDA_D || heads == 0u || !apart) {
        nn_base__vector__attention_kimi_delta_step(state, convolved, f, b, dt, a_log, gate, weight, out, heads, head_dimension, lower, epsilon, overflowed);
        return;
    }
    const uint32_t blocks = heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &state, &convolved, &f, &b, &dt, &a_log, &gate, &weight, &out, &heads, &lower, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof state, sizeof convolved, sizeof f, sizeof b, sizeof dt, sizeof a_log, sizeof gate, sizeof weight, sizeof out,
                             sizeof heads, sizeof lower, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_kda_step128, "nvidia_cuda12__zzprivate_kda_step128", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_KDA_D, args, sizes, 13u);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_KDA_CUH */
