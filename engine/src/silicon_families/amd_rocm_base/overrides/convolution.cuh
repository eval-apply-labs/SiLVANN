#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_CONVOLUTION_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_CONVOLUTION_CUH
/* ══ nn's short convolution's DOOR, RUN FASTER — amd_rocm_base ═════════════════════════════════════════════════════
 * nn's `nn__convolution__step_rows` (`nn/gpu/kernels/kernels.cuh`), Inkling 2's short convolutions over a prompt's chunk: a lane a
 * position and a channel, where nn's gives a lane a channel and walks the chunk's positions in turn. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ⭐ A CHUNK'S POSITIONS AT ONCE (NN-240) — nn's body gives a lane a channel, 2,304 or 1,024 of them, so most of the card
 *   is idle, and each lane slides its channel's history through the chunk's positions one after another, through memory:
 *   `MEASURED` (rocprof, node03's MI50) Inkling 2's 20k prompt 15,153 launches, 9.30 s of the card's 150.8 busy
 *   (measurements/2026-12-01_inkling_trace_node03.md). A position's output reads its own input and the `count − 1` inputs
 *   before it — the chunk's own, or the history `s` before the chunk's first — and no output before it, so every position
 *   and channel is a lane of its own here, each summing as nn's lane does at that position: its first tap times its
 *   input, then each earlier input times its tap in order of lag, the input added and the sum scaled, rounded through the
 *   family's `to_half` (nn's bits and fault word, ▶ kernels.cuh). So the outputs and sums are nn's to the bit on the same
 *   card. The history the chunk leaves — its last `count − 1` inputs, or the old history moved along where the chunk is
 *   shorter — is a second launch, a lane a channel, once every lane of the first has read the old one. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_convolution_steps(
        uint16_t* o, uint16_t* sum, const uint16_t* window, const uint16_t* weight, const uint16_t* made, const uint16_t* values, const uint16_t* add,
        uint32_t width, uint32_t count, uint32_t group, float scale, uint32_t length, uint64_t made_stride, unsigned int* overflowed) {
    for (uint32_t e = (uint32_t)(nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane()); e < length * width;
         e += (uint32_t)(nn__silicon__blocks() * nn__silicon__lanes())) {
        const uint32_t p = e / width, c = e - p * width, run = group != 0u ? (c / group) * count : 0u;
        const uint16_t* mp = made + (group != 0u ? (uint64_t)p * made_stride : 0u);
        const float xc = nn__silicon__half_to_float(values[e]);
        float tap = nn__silicon__half_to_float(weight[c]);
        if (group != 0u) tap += nn__silicon__half_to_float(mp[run]);
        float total = tap * xc;
        for (uint32_t lag = 1u; lag < count; ++lag) {
            tap = nn__silicon__half_to_float(weight[lag * width + c]);
            if (group != 0u) tap += nn__silicon__half_to_float(mp[run + lag]);
            const uint16_t back = p >= lag ? values[e - lag * width] : window[(lag - 1u - p) * width + c];
            total += tap * nn__silicon__half_to_float(back);
        }
        const uint16_t out = amd_rocm_base__zzpackage_to_half((total + xc) * scale, overflowed);
        o[e] = out;
        if (sum != 0) sum[e] = add != 0 ? amd_rocm_base__zzpackage_to_half(nn__silicon__half_to_float(add[e]) + nn__silicon__half_to_float(out), overflowed)
                                        : out;
    }
}
/* The history after the chunk: row `j` the input `j + 1` positions before the next — the chunk's, or the old row `j − n`
 *   where the chunk is shorter, moved from the furthest row down so nothing is read after it is written. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_convolution_history(uint16_t* window, const uint16_t* values, uint32_t width,
                                                                                                     uint32_t count, uint32_t length) {
    for (uint32_t c = (uint32_t)(nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane()); c < width;
         c += (uint32_t)(nn__silicon__blocks() * nn__silicon__lanes()))
        for (uint32_t j = count - 1u; j-- > 0u;)
            window[j * width + c] = j >= length ? window[(j - length) * width + c] : values[(length - 1u - j) * width + c];
}
/* Two ranges of halves that do not meet. */
static inline bool amd_rocm_base__zzprivate_convolution_apart(const uint16_t* first, uint64_t a_n, const uint16_t* second, uint64_t b_n) {
    const uintptr_t a0 = (uintptr_t)first, b0 = (uintptr_t)second;
    return a0 + 2u * a_n <= b0 || b0 + 2u * b_n <= a0;
}
/* Through the lanes where the chunk's halves count in 32 bits and its outputs do not meet its inputs (nn's lane reads its
 * position's input before it writes there, and the history after); else nn's. */
static void nn_amd_rocm_base__convolution__step_rows(uint16_t* out, uint16_t* sum, uint16_t* window, const uint16_t* weight, const uint16_t* made,
                                                         const uint16_t* values, const uint16_t* add, uint64_t width, uint64_t count, uint64_t group,
                                                         float scale, uint64_t length, uint64_t made_stride, unsigned int* overflowed) {
    const uint64_t all = length * width;
    if (length == 0u || width == 0u || count == 0u || all >= (1ull << 31) || count * width >= (1ull << 31) || group >= (1ull << 31)
        || !amd_rocm_base__zzprivate_convolution_apart(out, all, values, all) || (sum != 0 && !amd_rocm_base__zzprivate_convolution_apart(sum, all, values, all))
        || (count > 1u && !amd_rocm_base__zzprivate_convolution_apart(window, (count - 1u) * width, values, all))) {
        nn_base__convolution__step_rows(out, sum, window, weight, made, values, add, width, count, group, scale, length, made_stride, overflowed);
        return;
    }
    const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    uint32_t w32 = (uint32_t)width, c32 = (uint32_t)count, g32 = (uint32_t)group, n32 = (uint32_t)length;
    const uint64_t want = (all + threads - 1u) / threads;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    const uint16_t* old = window;
    void* args[] = { &out, &sum, (void*)&old, (void*)&weight, (void*)&made, (void*)&values, (void*)&add, &w32, &c32, &g32, &scale, &n32, &made_stride, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof sum, sizeof old, sizeof weight, sizeof made, sizeof values, sizeof add, sizeof w32, sizeof c32, sizeof g32,
                             sizeof scale, sizeof n32, sizeof made_stride, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_convolution_steps, "amd_rocm_base__zzprivate_convolution_steps", blocks, threads,
                        args, sizes, 14u);
    if (count < 2u) return;
    const uint64_t hwant = (width + threads - 1u) / threads;
    const uint32_t hblocks = hwant < NN__KERNELS__BLOCKS_MAX ? (uint32_t)hwant : NN__KERNELS__BLOCKS_MAX;
    void* hargs[] = { &window, (void*)&values, &w32, &c32, &n32 };
    const size_t hsizes[] = { sizeof window, sizeof values, sizeof w32, sizeof c32, sizeof n32 };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_convolution_history, "amd_rocm_base__zzprivate_convolution_history", hblocks,
                        threads, hargs, hsizes, 5u);
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_CONVOLUTION_CUH */
