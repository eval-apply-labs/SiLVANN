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

/* ⭐ THE SQUARES OF ONE ROW OF 128 HALVES, IN ONE LANE — the sum `zzpackage_squares128` makes across a wave, made by a
 *   lane alone: each square rounded on its own, then pairs, pairs of pairs, … up to the 64 of each half, and the two
 *   halves added — the tree the wave's exchanges build, a lane's partial and its partner's added in either order being the
 *   same float. So 64 lanes hold 64 rows' sums at once, where the wave made one row's with twelve exchanges, each waited
 *   for. The row is read a word (two halves) at a time: `conved` is on 4 bytes, which the doors check. */
static __device__ inline float amd_rocm_base__zzprivate_row_squares128(const uint16_t* values) {
#pragma clang fp contract(off)
    const uint32_t* words = (const uint32_t*)(const void*)values;
    float halves[2];
#pragma unroll
    for (uint32_t s = 0u; s < 2u; ++s) {
        float eights[8];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            float squares[8];
#pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const uint32_t word = words[32u * s + 4u * e + w];
                const float low = nn__silicon__half_to_float((uint16_t)(word & 0xFFFFu)), high = nn__silicon__half_to_float((uint16_t)(word >> 16));
                squares[2u * w] = low * low;
                squares[2u * w + 1u] = high * high;
            }
            eights[e] = ((squares[0] + squares[1]) + (squares[2] + squares[3])) + ((squares[4] + squares[5]) + (squares[6] + squares[7]));
        }
        halves[s] = ((eights[0] + eights[1]) + (eights[2] + eights[3])) + ((eights[4] + eights[5]) + (eights[6] + eights[7]));
    }
    return halves[0] + halves[1];
}
/* A float the lane `from` of this wave holds, read by every lane. */
static __device__ inline float amd_rocm_base__zzprivate_from_lane(float value, uint32_t from) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, value), (int)from));
}
#define AMD_ROCM_BASE__ZZPRIVATE_NORM_ROWS 64u      /* rows whose norms a wave makes before it walks them: a lane a row */

/* ⭐ THE DELTANET OVER A PROMPT'S ROWS AT A HEAD OF 128 — nn's `nn__matrix__delta_update_readout_rmsnorm_gate_silu`: the step above a row at a time, its
 *   operations in its order, so a prompt read as rows and the same prompt a position at a time agree to the bit. A block
 *   a head (the door launches one for each), a lane a column of its state, held in the lane's registers for every row of
 *   the call, read once and written once; `q` and `k` read by the scalar unit, as the step reads them. A row's walk
 *   waits for its loads one after another, so its length is the call's at any number of heads: `MEASURED` node03 MI50
 *   (BENCH_DELTANET_ONLY=1, measurements/2026-12-09_nn243_deltanet_rows_node03.md) a 256-row call 2,239 · 2,245 · 2,253
 *   us at 48 · 24 · 12 heads. What is taken off the walk, each the same operations on the same values:
 *   · `q`'s and `k`'s norms, which read the row alone: made for 64 rows before they are walked, a lane a row
 *     (`row_squares128`), and read by every lane from the row's lane (`from_lane`), where the walk made them by twelve
 *     exchanges a row, each waited for
 *   · from 64 rows (`AHEAD`), a row's `v` and `z` asked for a row before the row needs them, and the weight read once:
 *     a row's loads are then in flight while the row before is summed; the values a row then holds across the walk cost
 *     a call a fixed ~40 us (`MEASURED` on the record's variants: 2 rows 53 · 77 us without, 88 · 126 with), so a
 *     shorter call walks without them
 *   `MEASURED` (BENCH_DELTANET_ROWS_AT, 16 key heads and 48 value heads, the silu gate · σ, three interleaved repeats):
 *   2 rows 74 · 75 → 55 · 57 us, 8 rows 130 · 130 → 84 – 96 · 95 – 100, 63 rows 580 – 589 · 581 – 641 → 438 – 443 ·
 *   459 – 461, 64 rows 590 · 591 → 382 – 406 · 395 – 397 (the read-ahead form from here), 256 rows 2,245 – 2,260 · 2,245 –
 *   2,253 → 1,459 – 1,464 · 1,460 – 1,475, at 32 value heads 2,287 – 2,304 → 1,467 – 1,471; every output and the state the
 *   same bytes as before. */
template <bool AHEAD>
static __device__ inline void amd_rocm_base__zzprivate_deltanet_steps128_body(
    float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* g, const uint16_t* weight, uint16_t* out,
    uint64_t key_heads, uint64_t value_heads, uint64_t rows, unsigned int gate, unsigned int* overflowed) {
    const uint32_t D = 128u;
    const uint32_t j = (uint32_t)nn__silicon__lane();
    const uint32_t wave_lane = j % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t rep = value_heads / key_heads, ch = (2ull * key_heads + value_heads) * D, vd = value_heads * D;
    const uint64_t h = nn__silicon__block();
    if (h >= value_heads) return;
    float* Sh = state + h * D * D;
    const uint32_t at = j * (uint32_t)sizeof(float);
    float col[128];
#pragma unroll
    for (uint32_t i = 0u; i < D; ++i) col[i] = *(const float*)((const char*)(Sh + i * D) + at);
    const uint16_t* v_at = convolved + 2ull * key_heads * D + h * D + j;
    const uint16_t* z_at = z + h * D + j;
    float weight_j = 0.0f;
    uint16_t v_next = 0u, z_next = 0u;
    if (AHEAD) {
        weight_j = nn__silicon__half_to_float(weight[j]);
        v_next = v_at[0];
        z_next = z_at[0];
    }
    for (uint64_t t0 = 0ull; t0 < rows; t0 += AMD_ROCM_BASE__ZZPRIVATE_NORM_ROWS) {
        /* `q`'s and `k`'s norms for the next rows, a lane a row: they read the row alone, never the state */
        float my_inv_q = 0.0f, my_inv_k = 0.0f;
        if (t0 + wave_lane < rows) {
            const uint16_t* c = convolved + (t0 + wave_lane) * ch;
            my_inv_q = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzprivate_row_squares128(c + (h / rep) * D) + 1e-6f) / nn__silicon__sqrtf((float)D);
            my_inv_k = 1.0f / nn__silicon__sqrtf(amd_rocm_base__zzprivate_row_squares128(c + key_heads * D + (h / rep) * D) + 1e-6f);
        }
        const uint64_t t1 = rows - t0 < AMD_ROCM_BASE__ZZPRIVATE_NORM_ROWS ? rows : t0 + AMD_ROCM_BASE__ZZPRIVATE_NORM_ROWS;
        for (uint64_t t = t0; t < t1; ++t) {
            const uint16_t* c = convolved + t * ch;
            const uint16_t* q = c + (h / rep) * D;
            const uint16_t* k = c + key_heads * D + (h / rep) * D;
            uint16_t v_now, z_now;
            if (AHEAD) {
                v_now = v_next;
                z_now = z_next;
                if (t + 1u < rows) { v_next = v_at[(t + 1u) * ch]; z_next = z_at[(t + 1u) * vd]; }
            } else {
                v_now = v_at[t * ch];
                z_now = 0u;
            }
            const float b = nn__silicon__half_to_float(beta[t * value_heads + h]), g_h = nn__silicon__half_to_float(g[t * value_heads + h]);
            const float inv_q = amd_rocm_base__zzprivate_from_lane(my_inv_q, (uint32_t)(t - t0));
            const float inv_k = amd_rocm_base__zzprivate_from_lane(my_inv_k, (uint32_t)(t - t0));
            const float decay = nn__silicon__expf(g_h);
            float kv = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < D; ++i) kv += col[i] * amd_rocm_base__zzpackage_scalar_half(k, i);
            const float delta = (nn__silicon__half_to_float(v_now) - decay * kv * inv_k) * b;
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
            const float zr = nn__silicon__half_to_float(AHEAD ? z_now : z_at[t * vd]);
            const float zc = (zr < -88.0f) ? -88.0f : ((zr > 88.0f) ? 88.0f : zr);
            const float gz = gate == NN__DELTANET__GATE_SIGMOID ? 1.0f / (1.0f + nn__silicon__expf(-zc))
                                                                : zc / (1.0f + nn__silicon__expf(-zc));
            const float w = AHEAD ? weight_j : nn__silicon__half_to_float(weight[j]);
            out[t * vd + h * D + j] = nn_base__half__from_float(oj * scale * w * gz, overflowed);
        }
    }
#pragma unroll
    for (uint32_t i = 0u; i < D; ++i) *(float*)((char*)(Sh + i * D) + at) = col[i];
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_STEP_BOUNDS void amd_rocm_base__zzprivate_deltanet_steps128(
    float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* gate, const uint16_t* weight, uint16_t* out,
    uint64_t key_heads, uint64_t value_heads, uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_deltanet_steps128_body<false>(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, rows,
                                                              NN__DELTANET__GATE_SILU, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_STEP_BOUNDS void amd_rocm_base__zzprivate_deltanet_steps128_ahead(
    float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* gate, const uint16_t* weight, uint16_t* out,
    uint64_t key_heads, uint64_t value_heads, uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_deltanet_steps128_body<true>(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, rows,
                                                             NN__DELTANET__GATE_SILU, overflowed);
}
/* ⭐ …AND WITH THE OUTPUT GATE NAMED — nn's `nn__matrix__delta_update_readout_rmsnorm_gate`: σ(z), Flash-Next's, where silu(z) is Qwen 3.5's; the
 *   rest of the step the kernel above's. Every Flash-Next DeltaNet layer, a position's and a prompt's rows, ran nn's body
 *   without it — `MEASURED` 2026-11-01 node03 (rocprof, measurements/2026-11-01_flash_next_card_side_node03.md): 36 a
 *   token, 109 µs each, 3.9 ms of the card's 37.6. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_STEP_BOUNDS void amd_rocm_base__zzprivate_deltanet_steps128_gate(
    float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* g, const uint16_t* weight, uint16_t* out,
    uint64_t key_heads, uint64_t value_heads, uint64_t rows, unsigned int gate, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_deltanet_steps128_body<false>(state, convolved, z, beta, g, weight, out, key_heads, value_heads, rows, gate, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_STEP_BOUNDS void amd_rocm_base__zzprivate_deltanet_steps128_gate_ahead(
    float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* g, const uint16_t* weight, uint16_t* out,
    uint64_t key_heads, uint64_t value_heads, uint64_t rows, unsigned int gate, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_deltanet_steps128_body<true>(state, convolved, z, beta, g, weight, out, key_heads, value_heads, rows, gate, overflowed);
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
    if (head_dimension != 128u || key_heads == 0u || value_heads % key_heads != 0u || value_heads > NN__KERNELS__BLOCKS_MAX || ((uint64_t)(uintptr_t)convolved) % 4u != 0u || !apart) {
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
    const bool ahead = rows >= AMD_ROCM_BASE__ZZPRIVATE_NORM_ROWS;            /* ▶ the body's fixed cost of reading ahead */
    nn__silicon__launch(ahead ? (const void*)amd_rocm_base__zzprivate_deltanet_steps128_ahead : (const void*)amd_rocm_base__zzprivate_deltanet_steps128,
                        ahead ? "amd_rocm_base__zzprivate_deltanet_steps128_ahead" : "amd_rocm_base__zzprivate_deltanet_steps128", blocks,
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
    if (head_dimension != 128u || key_heads == 0u || value_heads % key_heads != 0u || value_heads > NN__KERNELS__BLOCKS_MAX || ((uint64_t)(uintptr_t)convolved) % 4u != 0u || !apart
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
    const bool ahead = rows >= AMD_ROCM_BASE__ZZPRIVATE_NORM_ROWS;            /* ▶ the body's fixed cost of reading ahead */
    nn__silicon__launch(ahead ? (const void*)amd_rocm_base__zzprivate_deltanet_steps128_gate_ahead : (const void*)amd_rocm_base__zzprivate_deltanet_steps128_gate,
                        ahead ? "amd_rocm_base__zzprivate_deltanet_steps128_gate_ahead" : "amd_rocm_base__zzprivate_deltanet_steps128_gate", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_STEP_LANES, args, sizes, 12u);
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
