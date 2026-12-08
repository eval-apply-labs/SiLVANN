#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_DELTANET_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_DELTANET_CUH
/* ══ deltanet's DOORS, RUN FASTER — amd_rocm_base ══════════════════════════════════════════════════════════════════
 * nn's deltanet doors (`nn/cpu/opcodes/deltanet__abi.cuh`), where this family covers them: the step at a head of
 * 128, over a prompt's rows and one position at a time, its output gated by silu(z) or, where the door names it, σ(z). */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ⭐ ONE DELTANET STEP AT A HEAD OF 128 — nn's `nn__vector__delta_update_readout_rmsnorm_gate`, a block a head and a lane a column of its state, the same
 *   operations in the same order as nn's card body, so a position decoded here and the prompt's rows above agree to the
 *   bit. What is this family's own:
 *   · the column is read into the lane's registers in one go, every load in flight together, where nn's body reads
 *     and writes it through memory an element at a time, each read waited for before the next
 *   · `q` and `k` are the same for every lane of the block, so the two passes read them by the scalar unit, into
 *     registers the lanes share, rather than every lane into its own
 *   · the norms of `q` and `k` are summed inside each wave, in the fold's order, so only the output's norm waits for
 *     the block
 *   · the block is the two waves that own a column; nn's door gives a head 256 lanes, the upper 128 adding zeros to the
 *     fold, which changes nothing in the order the rest are added in
 *   `MEASURED` (test/src_gemv_27b_bench.cpp, one MI50, rocprof): a step at the 27B's 48 heads 102 -> 14.7 us warm and
 *   back to back, 94 -> 15.5 with the L2 cold as a model meets it; the 35B's 32 97 -> 12.9 (cold 90 -> 13.6); the 122B's
 *   64 113 -> 18.4-18.7 (cold 105 -> 18.9). Output and state byte-identical to nn's card body, and to the rows kernel
 *   below, at one row and over many positions with `conved` rewritten between them. */
#define AMD_ROCM_BASE__ZZPRIVATE_STEP_LANES  128u     /* a lane a column of a head of 128 */
#define AMD_ROCM_BASE__ZZPRIVATE_STEP_BOUNDS __launch_bounds__(AMD_ROCM_BASE__ZZPRIVATE_STEP_LANES)
static __device__ inline void amd_rocm_base__zzprivate_deltanet_step128_body(
    float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* g, const uint16_t* weight, uint16_t* out,
    uint64_t key_heads, uint64_t value_heads, unsigned int gate, unsigned int* overflowed) {
    const uint32_t D = 128u;
    const uint32_t j = (uint32_t)nn__silicon__lane();
    const uint64_t rep = value_heads / key_heads;
    for (uint64_t h = nn__silicon__block(); h < value_heads; h += nn__silicon__blocks()) {
        float* Sh = state + h * D * D;
        const uint16_t* q = convolved + (h / rep) * D;
        const uint16_t* k = convolved + key_heads * D + (h / rep) * D;
        const uint16_t* v = convolved + 2ull * key_heads * D + h * D;
        uint16_t* oh = out + h * D;
        /* a row's address is the block's and a lane's place in it a 32-bit offset, so the loads and the stores below take one
         * register a lane for their addresses rather than two a row */
        const uint32_t at = j * (uint32_t)sizeof(float);
        float col[128];
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) col[i] = *(const float*)((const char*)(Sh + i * D) + at);
        const float b = nn__silicon__half_to_float(beta[h]), g_h = nn__silicon__half_to_float(g[h]);
        const float inv_q = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzpackage_squares128(q) + 1e-6f) / nn__silicon__sqrtf((float)D);
        const float inv_k = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzpackage_squares128(k) + 1e-6f);
        const float decay = nn__silicon__expf(g_h);
        float kv = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) kv += col[i] * amd_rocm_base__zzpackage_scalar_half(k, i);
        const float delta = (nn__silicon__half_to_float(v[j]) - decay * kv * inv_k) * b;
        const uint16_t* k2 = amd_rocm_base__zzpackage_afresh(k);
        float o = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) {
            const float sn = decay * col[i] + amd_rocm_base__zzpackage_scalar_half(k2, i) * inv_k * delta;
            *(float*)((char*)(Sh + i * D) + at) = sn;
            o += sn * amd_rocm_base__zzpackage_scalar_half(q, i);
        }
        const uint16_t first = nn_base__half__from_float(o * inv_q, overflowed);   /* rounded to a half, as nn's readout is */
        const float oj = nn__silicon__half_to_float(first);
        const float scale = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(oj * oj) / (float)D + 1e-6f);
        const float zr = nn__silicon__half_to_float(z[h * D + j]);
        const float zc = (zr < -88.0f) ? -88.0f : ((zr > 88.0f) ? 88.0f : zr);
        const float gz = gate == NN__DELTANET__GATE_SIGMOID ? 1.0f / (1.0f + nn__silicon__expf(-zc))
                                                            : zc / (1.0f + nn__silicon__expf(-zc));
        oh[j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(weight[j]) * gz, overflowed);
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_STEP_BOUNDS void amd_rocm_base__zzprivate_deltanet_step128(
    float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* gate, const uint16_t* weight, uint16_t* out,
    uint64_t key_heads, uint64_t value_heads, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_deltanet_step128_body(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, NN__DELTANET__GATE_SILU, overflowed);
}
/* ⭐ …WITH THE OUTPUT GATE NAMED, AT ONE ROW — a call of the rows doors below at one row runs here: the rows kernel holds
 *   the column across rows and spills, which one position pays without a row to share it with. `MEASURED` 2026-11-01
 *   node03 (rocprof over a decode, measurements/2026-11-01_deltanet_step_node03.md): Flash-Next's 48 heads 34.0 -> 18.0 µs
 *   a position, every output and state the bytes the rows kernel wrote. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_STEP_BOUNDS void amd_rocm_base__zzprivate_deltanet_step128_gate(
    float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* g, const uint16_t* weight, uint16_t* out,
    uint64_t key_heads, uint64_t value_heads, unsigned int gate, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_deltanet_step128_body(state, convolved, z, beta, g, weight, out, key_heads, value_heads, gate, overflowed);
}
/* A head of 128, whole key groups, `conved` on 4 bytes for the scalar reads, and `out` and the state apart from what the
 * step reads; anything else is nn's. */
static void nn_amd_rocm_base__vector__delta_update_readout_rmsnorm_gate(float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta,
                                                     const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t key_heads,
                                                     uint64_t value_heads, uint64_t head_dimension, unsigned int* overflowed) {
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + (2u * key_heads + value_heads) * head_dimension * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + value_heads * head_dimension * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + value_heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0);
    if (head_dimension != 128u || key_heads == 0u || value_heads % key_heads != 0u || ((uint64_t)(uintptr_t)convolved) % 4u != 0u || !apart) {
        nn_base__vector__delta_update_readout_rmsnorm_gate(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, overflowed);
        return;
    }
    const uint32_t blocks = value_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)value_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &state, &convolved, &z, &beta, &gate, &weight, &out, &key_heads, &value_heads, &overflowed };
    const size_t sizes[] = { sizeof state, sizeof convolved, sizeof z, sizeof beta, sizeof gate, sizeof weight, sizeof out, sizeof key_heads,
                             sizeof value_heads, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_deltanet_step128, "amd_rocm_base__zzprivate_deltanet_step128", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_STEP_LANES, args, sizes, 10u);
}

/* ⭐ THE DELTANET OVER A PROMPT'S ROWS AT A HEAD OF 128 — nn's `nn__matrix__delta_update_readout_rmsnorm_gate_silu`: the step above a row at a time, its
 *   operations in its order, so a prompt read as rows and the same prompt a position at a time agree to the bit. The
 *   column stays in the lane's registers for every row of the call, read once and written once; `q` and `k` are read by
 *   the scalar unit, as the step reads them — held in every lane beside the column, they spilled the column to scratch
 *   (315 registers, 1,212 bytes a lane: 15.7 us a row at any number of heads). `MEASURED` gtasanandrea 2026-10-16
 *   (BENCH_DELTANET_ONLY=1 BENCH_BURST=20 scripts/src_gemv_27b_bench.sh): a 256-row call at the 27B's 48 heads 4.03 ->
 *   2.10 ms, at 12 1.92; every output the same bytes. It still spills 44 registers in the state's update. */
static __device__ inline void amd_rocm_base__zzprivate_deltanet_steps128_body(
    float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* g, const uint16_t* weight, uint16_t* out,
    uint64_t key_heads, uint64_t value_heads, uint64_t rows, unsigned int gate, unsigned int* overflowed) {
    const uint32_t D = 128u;
    const uint32_t j = (uint32_t)nn__silicon__lane();
    const uint64_t rep = value_heads / key_heads, ch = (2ull * key_heads + value_heads) * D, vd = value_heads * D;
    for (uint64_t h = nn__silicon__block(); h < value_heads; h += nn__silicon__blocks()) {
        float* Sh = state + h * D * D;
        const uint32_t at = j * (uint32_t)sizeof(float);
        float col[128];
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) col[i] = *(const float*)((const char*)(Sh + i * D) + at);
        for (uint64_t t = 0ull; t < rows; ++t) {
            const uint16_t* c = convolved + t * ch;
            const uint16_t* q = c + (h / rep) * D;
            const uint16_t* k = c + key_heads * D + (h / rep) * D;
            const uint16_t* v = c + 2ull * key_heads * D + h * D;
            const float b = nn__silicon__half_to_float(beta[t * value_heads + h]), g_h = nn__silicon__half_to_float(g[t * value_heads + h]);
            const float inv_q = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzpackage_squares128(q) + 1e-6f) / nn__silicon__sqrtf((float)D);
            const float inv_k = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzpackage_squares128(k) + 1e-6f);
            const float decay = nn__silicon__expf(g_h);
            float kv = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < D; ++i) kv += col[i] * amd_rocm_base__zzpackage_scalar_half(k, i);
            const float delta = (nn__silicon__half_to_float(v[j]) - decay * kv * inv_k) * b;
            float o = 0.0f;
#pragma unroll
            for (uint32_t c0 = 0u; c0 < D; c0 += 32u) {
                const uint16_t* k2 = amd_rocm_base__zzpackage_afresh(k);
                const uint16_t* q2 = amd_rocm_base__zzpackage_afresh(q);
#pragma unroll
                for (uint32_t i = c0; i < c0 + 32u; ++i) {
                    const float sn = decay * col[i] + amd_rocm_base__zzpackage_scalar_half(k2, i) * inv_k * delta;
                    col[i] = sn;
                    o += sn * amd_rocm_base__zzpackage_scalar_half(q2, i);
                }
            }
            const uint16_t first = nn_base__half__from_float(o * inv_q, overflowed);
            const float oj = nn__silicon__half_to_float(first);
            const float scale = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(oj * oj) / (float)D + 1e-6f);
            const float zr = nn__silicon__half_to_float(z[t * vd + h * D + j]);
            const float zc = (zr < -88.0f) ? -88.0f : ((zr > 88.0f) ? 88.0f : zr);
            const float gz = gate == NN__DELTANET__GATE_SIGMOID ? 1.0f / (1.0f + nn__silicon__expf(-zc))
                                                                : zc / (1.0f + nn__silicon__expf(-zc));
            out[t * vd + h * D + j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(weight[j]) * gz, overflowed);
        }
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) *(float*)((char*)(Sh + i * D) + at) = col[i];
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_STEP_BOUNDS void amd_rocm_base__zzprivate_deltanet_steps128(
    float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* gate, const uint16_t* weight, uint16_t* out,
    uint64_t key_heads, uint64_t value_heads, uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_deltanet_steps128_body(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, rows, NN__DELTANET__GATE_SILU,
                                                       overflowed);
}
/* ⭐ …AND WITH THE OUTPUT GATE NAMED — nn's `nn__matrix__delta_update_readout_rmsnorm_gate`: σ(z), Flash-Next's, where silu(z) is Qwen 3.5's; the
 *   rest of the step the kernel above's. Every Flash-Next DeltaNet layer, a position's and a prompt's rows, ran nn's body
 *   without it — `MEASURED` 2026-11-01 node03 (rocprof, measurements/2026-11-01_flash_next_card_side_node03.md): 36 a
 *   token, 109 µs each, 3.9 ms of the card's 37.6. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_STEP_BOUNDS void amd_rocm_base__zzprivate_deltanet_steps128_gate(
    float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* g, const uint16_t* weight, uint16_t* out,
    uint64_t key_heads, uint64_t value_heads, uint64_t rows, unsigned int gate, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_deltanet_steps128_body(state, convolved, z, beta, g, weight, out, key_heads, value_heads, rows, gate, overflowed);
}
/* A head of 128, whole key groups, `conved` on 4 bytes for the scalar reads, and `out` and the state apart from what the
 * rows read; anything else is nn's. */
static void nn_amd_rocm_base__matrix__delta_update_readout_rmsnorm_gate_silu(float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta,
                                                      const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t key_heads,
                                                      uint64_t value_heads, uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + rows * (2u * key_heads + value_heads) * head_dimension * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * value_heads * head_dimension * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + value_heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0);
    if (head_dimension != 128u || key_heads == 0u || value_heads % key_heads != 0u || ((uint64_t)(uintptr_t)convolved) % 4u != 0u || !apart) {
        nn_base__matrix__delta_update_readout_rmsnorm_gate_silu(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, rows, overflowed);
        return;
    }
    const uint32_t blocks = value_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)value_heads : NN__KERNELS__BLOCKS_MAX;
    if (rows == 1u) {
        void* one[] = { &state, &convolved, &z, &beta, &gate, &weight, &out, &key_heads, &value_heads, &overflowed };
        const size_t one_sizes[] = { sizeof state, sizeof convolved, sizeof z, sizeof beta, sizeof gate, sizeof weight, sizeof out, sizeof key_heads,
                                     sizeof value_heads, sizeof overflowed };
        nn__silicon__launch((const void*)amd_rocm_base__zzprivate_deltanet_step128, "amd_rocm_base__zzprivate_deltanet_step128",
                            blocks, AMD_ROCM_BASE__ZZPRIVATE_STEP_LANES, one, one_sizes, 10u);
        return;
    }
    void* args[] = { &state, &convolved, &z, &beta, &gate, &weight, &out, &key_heads, &value_heads, &rows, &overflowed };
    const size_t sizes[] = { sizeof state, sizeof convolved, sizeof z, sizeof beta, sizeof gate, sizeof weight, sizeof out, sizeof key_heads,
                             sizeof value_heads, sizeof rows, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_deltanet_steps128, "amd_rocm_base__zzprivate_deltanet_steps128", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_STEP_LANES, args, sizes, 11u);
}
/* The same fits as the rows above, the gate one nn names; anything else is nn's. */
static void nn_amd_rocm_base__matrix__delta_update_readout_rmsnorm_gate(float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta,
                                                           const uint16_t* g, const uint16_t* weight, uint16_t* out, uint64_t key_heads,
                                                           uint64_t value_heads, uint64_t head_dimension, uint64_t rows, unsigned int gate,
                                                           unsigned int* overflowed) {
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + rows * (2u * key_heads + value_heads) * head_dimension * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * value_heads * head_dimension * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + value_heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0);
    if (head_dimension != 128u || key_heads == 0u || value_heads % key_heads != 0u || ((uint64_t)(uintptr_t)convolved) % 4u != 0u || !apart
     || (gate != NN__DELTANET__GATE_SILU && gate != NN__DELTANET__GATE_SIGMOID)) {
        nn_base__matrix__delta_update_readout_rmsnorm_gate(state, convolved, z, beta, g, weight, out, key_heads, value_heads, head_dimension, rows, gate, overflowed);
        return;
    }
    const uint32_t blocks = value_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)value_heads : NN__KERNELS__BLOCKS_MAX;
    if (rows == 1u) {
        void* one[] = { &state, &convolved, &z, &beta, &g, &weight, &out, &key_heads, &value_heads, &gate, &overflowed };
        const size_t one_sizes[] = { sizeof state, sizeof convolved, sizeof z, sizeof beta, sizeof g, sizeof weight, sizeof out, sizeof key_heads,
                                     sizeof value_heads, sizeof gate, sizeof overflowed };
        nn__silicon__launch((const void*)amd_rocm_base__zzprivate_deltanet_step128_gate,
                            "amd_rocm_base__zzprivate_deltanet_step128_gate", blocks, AMD_ROCM_BASE__ZZPRIVATE_STEP_LANES, one,
                            one_sizes, 11u);
        return;
    }
    void* args[] = { &state, &convolved, &z, &beta, &g, &weight, &out, &key_heads, &value_heads, &rows, &gate, &overflowed };
    const size_t sizes[] = { sizeof state, sizeof convolved, sizeof z, sizeof beta, sizeof g, sizeof weight, sizeof out, sizeof key_heads,
                             sizeof value_heads, sizeof rows, sizeof gate, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_deltanet_steps128_gate,
                        "amd_rocm_base__zzprivate_deltanet_steps128_gate", blocks, AMD_ROCM_BASE__ZZPRIVATE_STEP_LANES, args,
                        sizes, 12u);
}

/* ⭐ THE GATES OVER ROWS — nn's `nn__matrix__deltanet_gates`, β = σ(b) and g = −exp(A_log)·softplus(a + dt_bias), a lane an
 *   element as nn's body, its six roundings through the family's `to_half` (nn's conversion's bits and fault word,
 *   ▶ kernels.cuh) where nn's body takes its branches. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_deltanet_gates_rows(uint16_t* beta, uint16_t* gate, const uint16_t* first,
                                                                                                         const uint16_t* second, const uint16_t* a_log,
                                                                                                         const uint16_t* dt_bias, uint64_t heads,
                                                                                                         uint64_t rows, unsigned int* overflowed) {
    const uint64_t n = heads * rows, stride = (uint64_t)nn__silicon__blocks() * nn__silicon__lanes();
    for (uint64_t i = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); i < n; i += stride) {
        const uint64_t h = i % heads;
        beta[i] = amd_rocm_base__zzpackage_to_half(1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(second[i]))), overflowed);
        const float sum = nn__silicon__half_to_float(amd_rocm_base__zzpackage_to_half(
                              nn__silicon__half_to_float(first[i]) + nn__silicon__half_to_float(dt_bias[h]), overflowed));
        const float mag = (sum < 0.0f) ? -sum : sum, top = (sum > 0.0f) ? sum : 0.0f;
        const float sp = nn__silicon__half_to_float(amd_rocm_base__zzpackage_to_half(
                             top + nn__silicon__logf(1.0f + nn__silicon__expf(-mag)), overflowed));
        const float ea = nn__silicon__half_to_float(amd_rocm_base__zzpackage_to_half(
                             nn__silicon__expf(nn__silicon__half_to_float(a_log[h])), overflowed));
        const float prod = nn__silicon__half_to_float(amd_rocm_base__zzpackage_to_half(sp * ea, overflowed));
        gate[i] = amd_rocm_base__zzpackage_to_half(prod * -1.0f, overflowed);
    }
}
/* nn's launch's lanes and the same arguments: every call is this family's. */
static void nn_amd_rocm_base__matrix__deltanet_gates(uint16_t* beta, uint16_t* gate, const uint16_t* first, const uint16_t* second,
                                                           const uint16_t* a_log, const uint16_t* dt_bias, uint64_t heads, uint64_t rows,
                                                           unsigned int* overflowed) {
    const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t want = (heads * rows + threads - 1u) / threads;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &beta, &gate, &first, &second, &a_log, &dt_bias, &heads, &rows, &overflowed };
    const size_t sizes[] = { sizeof beta, sizeof gate, sizeof first, sizeof second, sizeof a_log, sizeof dt_bias, sizeof heads, sizeof rows, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_deltanet_gates_rows, "amd_rocm_base__zzprivate_deltanet_gates_rows",
                        blocks, threads, args, sizes, 9u);
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_DELTANET_CUH */
