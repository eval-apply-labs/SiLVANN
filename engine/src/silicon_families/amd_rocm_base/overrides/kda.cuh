#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_KDA_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_KDA_CUH
/* ══ KDA's DOORS, RUN FASTER — amd_rocm_base ═══════════════════════════════════════════════════════════════════════
 * nn's KDA doors, where this family covers them: the steps over a prompt's rows with their decays made before, and a
 * decoded position's step, at a head of 128. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* Float `i` of `at`, read by the scalar unit, on `zzpackage_scalar_half`'s premise. */
static __device__ inline float amd_rocm_base__zzprivate_scalar_float(const float* at, uint32_t i) {
    return ((const __attribute__((address_space(4))) float*)(const void*)at)[i];
}

/* ⭐ KDA's STEPS OVER A PROMPT'S ROWS AT A HEAD OF 128 — nn's `nn__matrix__attention_kimi_delta_step_decayed`, a block a head and a lane a column of its
 *   state, the same operations in the same order as nn's card body, so the two agree to the bit. What is this family's
 *   own, as in deltanet's steps:
 *   · the column stays in the lane's registers for every row of the call, read once and written once, where nn's body
 *     reads and writes it through memory an element at a time, each read waited for before the next
 *   · `q`, `k` and the row's decays are the same for every lane of the block, so they are read by the scalar unit
 *   · every sum in nn's order (NN-290's 1a, ▶ kernels.cuh's `zzpackage_column128_1a`): |q|² and |k|² a unit a lane of
 *     each wave, the tree across it (`zzpackage_squares128_1a`), no wait for the block; (Sᵀk)_j and o_j the lane's own, its
 *     64 partials and the tree in its registers; the readout's squares through shared memory (`kda_readout`), one wait
 *     every lane of the block reaches — a buffer a row's parity, so a block a row ahead never writes what another reads
 *   · the block is the two waves that own a column */
/* The readout's sum of squares: the head's 128 halves `oj`, a lane's own, staged in `buffer` (128 floats), one wait, then
 *   every wave its units — nn's `nn__reduce__zzpackage_owned_squares`, on every lane. */
static __device__ inline float amd_rocm_base__zzprivate_kda_readout(float* buffer, float oj) {
    const uint32_t l = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    buffer[nn__silicon__lane()] = oj;
    __syncthreads();
    return amd_rocm_base__zzpackage_unit_squares(buffer[2u * l], buffer[2u * l + 1u]);
}
#define AMD_ROCM_BASE__ZZPRIVATE_KDA_LANES   128u     /* a lane a column of a head of 128 */
#define AMD_ROCM_BASE__ZZPRIVATE_KDA_BOUNDS  __launch_bounds__(AMD_ROCM_BASE__ZZPRIVATE_KDA_LANES)
static __global__ AMD_ROCM_BASE__ZZPRIVATE_KDA_BOUNDS void amd_rocm_base__zzprivate_kda_steps_decayed128(
    float* state, const uint16_t* convolved, const float* eg, const uint16_t* b, const uint16_t* gate, const uint16_t* weight, uint16_t* out,
    uint64_t heads, float epsilon, uint64_t rows, unsigned int* overflowed) {
    const uint32_t D = 128u;
    const uint32_t j = (uint32_t)nn__silicon__lane();
    const uint64_t width = heads * D;
    const uint16_t* qs = convolved;
    const uint16_t* ks = convolved + rows * width;
    const uint16_t* vs = convolved + 2ull * rows * width;
    __shared__ float buffer[2][128];
    uint32_t turn = 0u;
    for (uint64_t h = nn__silicon__block(); h < heads; h += nn__silicon__blocks()) {
        float* Sh = state + h * D * D;
        const uint32_t at = j * (uint32_t)sizeof(float);
        float col[128];
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) col[i] = *(const float*)((const char*)(Sh + i * D) + at);
        for (uint64_t t = 0ull; t < rows; ++t) {
            const uint64_t r = t * width + h * D;
            const uint16_t* q = qs + r;
            const uint16_t* k = ks + r;
            const float* e = eg + r;
            const float beta = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(b[t * heads + h])));
            const float inv_q = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzpackage_squares128_1a(q) + 1e-6f) / nn__silicon__sqrtf((float)D);
            const float inv_k = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzpackage_squares128_1a(k) + 1e-6f);
#pragma unroll
            for (uint32_t i = 0u; i < D; ++i) col[i] = nn_base__float__multiply(col[i], amd_rocm_base__zzprivate_scalar_float(e, i));
            const float kv = amd_rocm_base__zzpackage_column128_1a<true>(col, amd_rocm_base__zzpackage_afresh(k), inv_k);
            const float delta = nn_base__float__multiply(nn_base__float__add(nn__silicon__half_to_float(vs[r + j]), -kv), beta);
            const uint16_t* k2 = amd_rocm_base__zzpackage_afresh(k);
#pragma unroll
            for (uint32_t i = 0u; i < D; ++i)
                col[i] = nn_base__float__multiply_add(nn_base__float__multiply(amd_rocm_base__zzpackage_scalar_half(k2, i), inv_k), delta, col[i]);
            const float o = amd_rocm_base__zzpackage_column128_1a<false>(col, amd_rocm_base__zzpackage_afresh(q), 0.0f);
            const uint16_t first = nn_base__half__from_float(o * inv_q, overflowed);   /* rounded to a half, as nn's readout is */
            const float oj = nn__silicon__half_to_float(first);
            const float scale = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzprivate_kda_readout(buffer[turn++ & 1u], oj) / (float)D + epsilon);
            const float gz = nn__silicon__half_to_float(gate[r + j]);
            out[r + j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(weight[j]) / (1.0f + nn__silicon__expf(-gz)), overflowed);
        }
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) *(float*)((char*)(Sh + i * D) + at) = col[i];
    }
}
/* A head of 128, `conved` on 4 bytes for the scalar reads, and `out` and the state apart from what the steps read;
 * anything else is nn's. */
static void nn_amd_rocm_base__matrix__attention_kimi_delta_step_decayed(float* state, const uint16_t* convolved, const float* eg, const uint16_t* b,
                                                         const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads,
                                                         uint64_t head_dimension, float epsilon, uint64_t rows, unsigned int* overflowed) {
    const uint64_t width = heads * head_dimension;
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + 3u * rows * width * 2u;
    const uint64_t e0 = (uint64_t)(uintptr_t)eg, e1 = e0 + rows * width * 4u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * width * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0) && (o1 <= e0 || e1 <= o0) && (s1 <= e0 || e1 <= s0);
    if (head_dimension != 128u || heads == 0u || c0 % 4u != 0u || e0 % 4u != 0u || !apart) {
        nn_base__matrix__attention_kimi_delta_step_decayed(state, convolved, eg, b, gate, weight, out, heads, head_dimension, epsilon, rows, overflowed);
        return;
    }
    const uint32_t blocks = heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &state, &convolved, &eg, &b, &gate, &weight, &out, &heads, &epsilon, &rows, &overflowed };
    const size_t sizes[] = { sizeof state, sizeof convolved, sizeof eg, sizeof b, sizeof gate, sizeof weight, sizeof out, sizeof heads,
                             sizeof epsilon, sizeof rows, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_kda_steps_decayed128, "amd_rocm_base__zzprivate_kda_steps_decayed128",
                        blocks, AMD_ROCM_BASE__ZZPRIVATE_KDA_LANES, args, sizes, 11u);
}

/* ⭐ ONE KDA STEP AT A HEAD OF 128 — nn's `nn__vector__attention_kimi_delta_step`, a decoded position's: the steps above at one row, each state row's
 *   decay made in place by nn's expressions (▶ nn's `nn__kda__zzprivate_step_head`: `lower · σ(e^{A_log} · (f_i + dt_i))`,
 *   then its exponential), `f` and `dt` the same for every lane and read by the scalar unit — so a position decoded here
 *   and the prompt's rows agree to the bit. `MEASURED` with rocprof on a GLM ring machine (node03): nn's body 112 us a
 *   layer, a lane walking its column through memory an element at a time. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_KDA_BOUNDS void amd_rocm_base__zzprivate_kda_step128(
    float* state, const uint16_t* convolved, const uint16_t* f, const uint16_t* b, const uint16_t* dt, const uint16_t* a_log,
    const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads, float lower, float epsilon, unsigned int* overflowed) {
    const uint32_t D = 128u;
    const uint32_t j = (uint32_t)nn__silicon__lane();
    __shared__ float buffer[2][128];
    uint32_t turn = 0u;
    for (uint64_t h = nn__silicon__block(); h < heads; h += nn__silicon__blocks()) {
        float* Sh = state + h * D * D;
        const uint16_t* q = convolved + h * D;
        const uint16_t* k = convolved + heads * D + h * D;
        const uint16_t* v = convolved + 2ull * heads * D + h * D;
        const uint16_t* fh = f + h * D;
        const uint16_t* dh = dt + h * D;
        const uint32_t at = j * (uint32_t)sizeof(float);
        const float a = nn__silicon__expf(nn__silicon__half_to_float(a_log[h]));
        const float beta = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(b[h])));
        const float inv_q = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzpackage_squares128_1a(q) + 1e-6f) / nn__silicon__sqrtf((float)D);
        const float inv_k = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzpackage_squares128_1a(k) + 1e-6f);
        /* ⭐ EACH ROW'state DECAY MADE ONCE A WAVE, NOT ONCE A LANE: a lane makes rows `j % 64` and `j % 64 + 64` — nn's
         *   expressions — and each row's is read from the lane that made it into a scalar register, as the steps above
         *   read theirs. Made by every lane for every row (nn's way), the 128 decays stayed alive together and the column
         *   spilled: 256 registers a lane and 580 bytes of scratch, slower than nn's body */
        const uint32_t r = j % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
        const float e_lo = nn__silicon__expf(lower / (1.0f + nn__silicon__expf(-a * (nn__silicon__half_to_float(fh[r])
                                                                                      + nn__silicon__half_to_float(dh[r])))));
        const float e_hi = nn__silicon__expf(lower / (1.0f + nn__silicon__expf(-a * (nn__silicon__half_to_float(fh[r + 64u])
                                                                                      + nn__silicon__half_to_float(dh[r + 64u])))));
        /* the column read only now, every scalar of the row made: its 128 registers are not live while the norms are summed */
        float col[128];
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) col[i] = *(const float*)((const char*)(Sh + i * D) + at);
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) {
            const float ei = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, i < 64u ? e_lo : e_hi),
                                                                                 (int)(i % 64u)));
            col[i] = nn_base__float__multiply(col[i], ei);
        }
        const float kv = amd_rocm_base__zzpackage_column128_1a<true>(col, amd_rocm_base__zzpackage_afresh(k), inv_k);
        const float delta = nn_base__float__multiply(nn_base__float__add(nn__silicon__half_to_float(v[j]), -kv), beta);
        const uint16_t* k2 = amd_rocm_base__zzpackage_afresh(k);
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) {
            col[i] = nn_base__float__multiply_add(nn_base__float__multiply(amd_rocm_base__zzpackage_scalar_half(k2, i), inv_k), delta, col[i]);
            *(float*)((char*)(Sh + i * D) + at) = col[i];         /* stored as made, as deltanet's step: one row, so final */
        }
        const float o = amd_rocm_base__zzpackage_column128_1a<false>(col, amd_rocm_base__zzpackage_afresh(q), 0.0f);
        const uint16_t first = nn_base__half__from_float(o * inv_q, overflowed);   /* rounded to a half, as nn's readout is */
        const float oj = nn__silicon__half_to_float(first);
        const float scale = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzprivate_kda_readout(buffer[turn++ & 1u], oj) / (float)D + epsilon);
        const float gz = nn__silicon__half_to_float(gate[h * D + j]);
        out[h * D + j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(weight[j]) / (1.0f + nn__silicon__expf(-gz)), overflowed);
    }
}
/* A head of 128, `conved`, `f` and `dt` on 4 bytes for the scalar reads, and `out` and the state apart from what the step
 * reads; anything else is nn's. */
static void nn_amd_rocm_base__vector__attention_kimi_delta_step(float* state, const uint16_t* convolved, const uint16_t* f, const uint16_t* b, const uint16_t* dt,
                                                const uint16_t* a_log, const uint16_t* gate, const uint16_t* weight, uint16_t* out,
                                                uint64_t heads, uint64_t head_dimension, float lower, float epsilon, unsigned int* overflowed) {
    const uint64_t width = heads * head_dimension;
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + 3u * width * 2u;
    const uint64_t f0 = (uint64_t)(uintptr_t)f, f1 = f0 + width * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + width * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0) && (o1 <= f0 || f1 <= o0) && (s1 <= f0 || f1 <= s0);
    if (head_dimension != 128u || heads == 0u || c0 % 4u != 0u || f0 % 4u != 0u || ((uint64_t)(uintptr_t)dt) % 4u != 0u || !apart) {
        nn_base__vector__attention_kimi_delta_step(state, convolved, f, b, dt, a_log, gate, weight, out, heads, head_dimension, lower, epsilon, overflowed);
        return;
    }
    const uint32_t blocks = heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &state, &convolved, &f, &b, &dt, &a_log, &gate, &weight, &out, &heads, &lower, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof state, sizeof convolved, sizeof f, sizeof b, sizeof dt, sizeof a_log, sizeof gate, sizeof weight, sizeof out,
                             sizeof heads, sizeof lower, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_kda_step128, "amd_rocm_base__zzprivate_kda_step128", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_KDA_LANES, args, sizes, 13u);
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_KDA_CUH */
