#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_CONV_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_CONV_CUH
/* ══ conv's DOORS — nvidia_cuda12 ═════════════════════════════════════════════════════════════════════════════════════
 * nn's convolution words (`nn/gpu/kernels/kernels.cuh`), where this family covers them: a convolution's rows, and a short
 * causal convolution's steps over a chunk. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>

/* ⭐ A CONVOLUTION'S ROWS, EIGHT CHANNELS A LANE — nn's `unfold_rows`: output pixel r's kh x kw window, (dy, dx, c), with
 *   the stride, the padding and a nearest upsampling folded in. nn's body writes a half a lane and finds it with six 64-bit
 *   divisions, which a card does in software. Here a lane copies eight channels of one cell of a window — sixteen bytes
 *   from the picture, or sixteen zero bytes past its edge — and finds them with 32-bit arithmetic: the same bytes as nn's.
 *   Channels a multiple of 8, `x` and `o` on sixteen bytes, every index under 2^32; anything else is nn's. */
static __global__ void nvidia_cuda12__zzprivate_unfold(uint4* o, const uint4* x, uint32_t W, uint32_t C8, uint32_t kw, uint32_t cells,
                                                       uint32_t stride, uint32_t pad_top, uint32_t pad_left, uint32_t up, uint32_t Hu,
                                                       uint32_t Wu, uint32_t Wo, uint32_t r0, uint32_t total) {
    const uint32_t step = (uint32_t)nn__silicon__blocks() * (uint32_t)nn__silicon__lanes();
    for (uint32_t i = (uint32_t)nn__silicon__block() * (uint32_t)nn__silicon__lanes() + (uint32_t)nn__silicon__lane(); i < total; i += step) {
        const uint32_t v = i % C8, rest = i / C8, cell = rest % cells, r = rest / cells;
        const uint32_t dy = cell / kw, dx = cell - dy * kw, p = r0 + r, oy = p / Wo, ox = p - oy * Wo;
        const uint32_t iy = oy * stride + dy, ix = ox * stride + dx;                  /* in the padded picture */
        const bool inside = iy >= pad_top && ix >= pad_left && iy - pad_top < Hu && ix - pad_left < Wu;
        o[i] = inside ? x[(((iy - pad_top) / up) * W + (ix - pad_left) / up) * C8 + v] : make_uint4(0u, 0u, 0u, 0u);
    }
}
static void nvidia_cuda12__override_unfold_rows(uint16_t* o, const uint16_t* x, uint64_t H, uint64_t W, uint64_t C, uint64_t kh,
                                                uint64_t kw, uint64_t stride, uint64_t pad_top, uint64_t pad_left, uint64_t up,
                                                uint64_t Wo, uint64_t r0, uint64_t rows) {
    const uint64_t most = 0xFFFFFFFFull, K = kh * kw * C;
    if (rows == 0u || C == 0u || C % 8u != 0u || kh == 0u || kw == 0u || stride == 0u || up == 0u || Wo == 0u
     || ((uint64_t)(uintptr_t)x) % 16u != 0u || ((uint64_t)(uintptr_t)o) % 16u != 0u
     || rows * K / 8u > most || H * W * C / 8u > most || (r0 + rows) > most || H * up + kh > most || W * up + kw > most
     || ((r0 + rows) / Wo) * stride + kh > most || Wo * stride + kw > most) {
        nn__conv__zzabi_launch_unfold_rows(o, x, H, W, C, kh, kw, stride, pad_top, pad_left, up, Wo, r0, rows);
        return;
    }
    uint32_t w = (uint32_t)W, c8 = (uint32_t)(C / 8u), kw32 = (uint32_t)kw, cells = (uint32_t)(kh * kw), st = (uint32_t)stride;
    uint32_t pt = (uint32_t)pad_top, pl = (uint32_t)pad_left, up32 = (uint32_t)up, hu = (uint32_t)(H * up), wu = (uint32_t)(W * up);
    uint32_t wo = (uint32_t)Wo, first = (uint32_t)r0, total = (uint32_t)(rows * K / 8u);
    const uint64_t want = (total + 255u) / 256u;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    uint4* o4 = (uint4*)(void*)o;
    const uint4* x4 = (const uint4*)(const void*)x;
    void* args[] = { &o4, &x4, &w, &c8, &kw32, &cells, &st, &pt, &pl, &up32, &hu, &wu, &wo, &first, &total };
    const size_t sizes[] = { sizeof o4, sizeof x4, sizeof w, sizeof c8, sizeof kw32, sizeof cells, sizeof st, sizeof pt, sizeof pl,
                             sizeof up32, sizeof hu, sizeof wu, sizeof wo, sizeof first, sizeof total };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_unfold, "nvidia_cuda12__zzprivate_unfold", blocks, 256u, args, sizes, 15u);
}

/* ⭐ A SHORT CAUSAL CONVOLUTION OVER A CHUNK, EVERY POSITION AT ONCE — nn's `convolution_steps`: position `p`'s output from
 *   its input and the `count − 1` before it, which are the chunk's own inputs `x + (p − lag)·width` from `p − lag` ≥ 0
 *   and the history's rows before that (its row `lag − p − 1`, the newest first). nn's body gives a channel one lane
 *   that walks the chunk's positions in turn, sliding the history through memory at each — a few blocks for the card.
 *   Here a block takes a position and its lanes the channels, each output summed as nn's body sums it: the first tap's
 *   product, then each lag's in order, the input added, the scale, rounded to a half once; the sum added to `add` and
 *   rounded once. A second launch, a lane a channel, leaves the history as the `n` steps leave it: the chunk's last
 *   `count − 1` inputs, or the old history's rows where the chunk is shorter. */
#define NVIDIA_CUDA12__ZZPRIVATE_CONV_TAPS 16u        /* the most taps the family takes; past it, nn's */
#define NVIDIA_CUDA12__ZZPRIVATE_CONV_BOUNDS __launch_bounds__(256)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_CONV_BOUNDS void nvidia_cuda12__zzprivate_convolution_steps(uint16_t* o, uint16_t* sum, const uint16_t* s,
                                                                                          const uint16_t* w, const uint16_t* made,
                                                                                          const uint16_t* x, const uint16_t* add,
                                                                                          uint64_t width, uint64_t count, uint64_t group,
                                                                                          float scale, uint64_t n, uint64_t made_stride,
                                                                                          unsigned int* over) {
    for (uint64_t p = nn__silicon__block(); p < n; p += nn__silicon__blocks()) {
        const uint16_t* mp = made + (group != 0ull ? p * made_stride : 0ull);
        for (uint64_t c = nn__silicon__lane(); c < width; c += nn__silicon__lanes()) {
            const uint64_t at = p * width + c;
            const uint64_t run = group != 0ull ? (uint64_t)((uint32_t)c / (uint32_t)group) * count : 0ull;
            const float xc = nn__silicon__half_to_float(x[at]);
            float tap = nn__silicon__half_to_float(w[c]);
            if (group != 0ull) tap += nn__silicon__half_to_float(mp[run]);
            float total = tap * xc;
            for (uint64_t lag = 1ull; lag < count; ++lag) {
                tap = nn__silicon__half_to_float(w[lag * width + c]);
                if (group != 0ull) tap += nn__silicon__half_to_float(mp[run + lag]);
                const uint16_t back = p >= lag ? x[at - lag * width] : s[(lag - p - 1ull) * width + c];
                total += tap * nn__silicon__half_to_float(back);
            }
            const uint16_t out = nn__kernels__zzabi_to_half((total + xc) * scale, over);
            o[at] = out;
            if (sum != 0) {
                if (add != 0) sum[at] = nn__kernels__zzabi_to_half(nn__silicon__half_to_float(add[at]) + nn__silicon__half_to_float(out), over);
                else sum[at] = out;
            }
        }
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_CONV_BOUNDS void nvidia_cuda12__zzprivate_convolution_history(uint16_t* s, const uint16_t* x, uint64_t width,
                                                                                            uint64_t count, uint64_t n) {
    for (uint64_t c = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); c < width;
         c += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        for (uint64_t k = count - 1ull; k-- > 0ull;)                 /* the oldest row first: it reads a row nearer the top */
            s[k * width + c] = k < n ? x[(n - 1ull - k) * width + c] : s[(k - n) * width + c];
    }
}
/* Taps 1 to 16, a group not larger than the width; anything else is nn's. */
static void nvidia_cuda12__override_convolution_steps(uint16_t* o, uint16_t* sum, uint16_t* s, const uint16_t* w, const uint16_t* made,
                                                      const uint16_t* x, const uint16_t* add, uint64_t width, uint64_t count,
                                                      uint64_t group, float scale, uint64_t n, uint64_t made_stride, unsigned int* over) {
    if (n == 0u || width == 0u || count == 0u || count > NVIDIA_CUDA12__ZZPRIVATE_CONV_TAPS || width > 0xFFFFFFFFull
     || (group != 0u && group > width)) {
        nn__convolution__zzabi_launch_steps(o, sum, s, w, made, x, add, width, count, group, scale, n, made_stride, over);
        return;
    }
    const uint32_t blocks = n < NN__KERNELS__BLOCKS_MAX ? (uint32_t)n : NN__KERNELS__BLOCKS_MAX;
    const uint16_t* sr = s;
    void* args[] = { &o, &sum, &sr, &w, &made, &x, &add, &width, &count, &group, &scale, &n, &made_stride, &over };
    const size_t sizes[] = { sizeof o, sizeof sum, sizeof sr, sizeof w, sizeof made, sizeof x, sizeof add, sizeof width, sizeof count,
                             sizeof group, sizeof scale, sizeof n, sizeof made_stride, sizeof over };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_convolution_steps, "nvidia_cuda12__zzprivate_convolution_steps", blocks,
                        256u, args, sizes, 14u);
    if (count < 2u) return;
    const uint64_t want = (width + 255u) / 256u;
    const uint32_t hblocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* hargs[] = { &s, &x, &width, &count, &n };
    const size_t hsizes[] = { sizeof s, sizeof x, sizeof width, sizeof count, sizeof n };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_convolution_history, "nvidia_cuda12__zzprivate_convolution_history",
                        hblocks, 256u, hargs, hsizes, 5u);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_CONV_CUH */
