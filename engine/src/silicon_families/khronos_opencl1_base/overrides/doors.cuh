#ifndef SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_DOORS_CUH
#define SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_DOORS_CUH
/* ══ THE OVERRIDES, INTO nn's TABLE — khronos_opencl1_base ════════════════════════════════════════════════════════════
 * Each door below launches its kernel from kernels.cuh by name, where the call fits it, and is nn's generic door for
 * everything else; every other door stays nn's. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../sys.cuh"           /* the cards, their devices, the bound one */

/* ⛳ AN INTEGRATED GPU OR A DISCRETE CARD — the two shapes of kernels.cuh: integrated where the device says its memory is the
 *   host's (`CL_DEVICE_HOST_UNIFIED_MEMORY`, asked once a card, whatever `SILVANN_OPENCL1_UNIFIED` says of the spans), and
 *   `SILVANN_OPENCL1_SHAPE=igpu` or `=discrete` asks for either — to check both shapes on one device. */
static inline bool khronos_opencl1_base__zzprivate_integrated(void) {
    static int kind[KHRONOS_OPENCL1_BASE__DEVICES_MAX];   /* 0 not yet asked, 1 discrete, 2 integrated */
    const char* say = getenv("SILVANN_OPENCL1_SHAPE");
    if (say && strcmp(say, "igpu") == 0) return true;
    if (say && strcmp(say, "discrete") == 0) return false;
    khronos_opencl1_base__state* s = khronos_opencl1_base__zzpackage_up();
    const uint32_t card = sys_khronos_opencl1_base__device__bound();
    if (s == 0 || card >= s->count || card >= KHRONOS_OPENCL1_BASE__DEVICES_MAX) return false;
    if (kind[card] == 0) {
        cl_bool unified = CL_FALSE;
        kind[card] = clGetDeviceInfo(s->device[card], CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof unified, &unified, 0) == CL_SUCCESS
                  && unified == CL_TRUE ? 2 : 1;
    }
    return kind[card] == 2;
}
static inline uint32_t khronos_opencl1_base__zzprivate_blocks(uint64_t items) {
    return items == 0u ? 1u : items < NN__KERNELS__BLOCKS_MAX ? (uint32_t)items : NN__KERNELS__BLOCKS_MAX;
}

/* KDA's steps: a head of 128, `out` and the state apart from what the steps read. */
static void nn_khronos_opencl1_base__matrix__attention_kimi_delta_step_decayed(float* state, const uint16_t* convolved, const float* eg, const uint16_t* b,
                                                             const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads,
                                                             uint64_t head_dimension, float epsilon, uint64_t rows, unsigned int* overflowed) {
    const uint64_t width = heads * head_dimension;
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + 3u * rows * width * 2u;
    const uint64_t e0 = (uint64_t)(uintptr_t)eg, e1 = e0 + rows * width * 4u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * width * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0) && (o1 <= e0 || e1 <= o0) && (s1 <= e0 || e1 <= s0);
    if (head_dimension != 128u || heads == 0u || !apart) {
        nn_base__matrix__attention_kimi_delta_step_decayed(state, convolved, eg, b, gate, weight, out, heads, head_dimension, epsilon, rows, overflowed);
        return;
    }
    void* args[] = { &state, &convolved, &eg, &b, &gate, &weight, &out, &heads, &epsilon, &rows, &overflowed };
    const size_t sizes[] = { sizeof state, sizeof convolved, sizeof eg, sizeof b, sizeof gate, sizeof weight, sizeof out, sizeof heads, sizeof epsilon,
                             sizeof rows, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_kda_steps__kernel", khronos_opencl1_base__zzprivate_blocks(heads), 128u,
                        args, sizes, 11u);
}

/* MLA's absorb: `out` apart from the queries. */
static void khronos_opencl1_base__zzprivate_absorb_launch(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                          uint64_t latent, uint64_t stride, float scale, uint64_t rows, unsigned int* overflowed) {
    /* a discrete card a row a work item: its queries are re-read from memory for every row either way, with no block-shared
     * memory to stage them in, so more rows a work item would only make fewer of them (`MEASURED`, the bench's 37 rows on
     * the RTX 5060 Ti: 824.0 us at eight against nn's 524.2) */
    const uint64_t R = rows == 1u || !khronos_opencl1_base__zzprivate_integrated() ? 1u : 16u;
    const char* name = R == 1u ? "khronos_opencl1_base__zzprivate_absorb1__kernel" : "khronos_opencl1_base__zzprivate_absorb16__kernel";
    const uint64_t items = heads * ((latent + 255u) / 256u) * ((rows + R - 1u) / R);
    void* args[] = { &out, &query, &weights, &heads, &nope, &latent, &stride, &scale, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof query, sizeof weights, sizeof heads, sizeof nope, sizeof latent, sizeof stride, sizeof scale,
                             sizeof rows, sizeof overflowed };
    nn__silicon__launch(0, name, khronos_opencl1_base__zzprivate_blocks(items), 256u, args, sizes, 10u);
}
static bool khronos_opencl1_base__zzprivate_absorb_fits(const uint16_t* out, const uint16_t* query, uint64_t heads, uint64_t nope,
                                                        uint64_t latent, uint64_t rows) {
    const uint64_t q0 = (uint64_t)(uintptr_t)query, q1 = q0 + rows * heads * nope * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * heads * latent * 2u;
    return heads != 0u && rows != 0u && nope != 0u && latent != 0u && (o1 <= q0 || q1 <= o0);
}
static void nn_khronos_opencl1_base__vector__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads,
                                                            uint64_t nope, uint64_t latent, uint64_t stride, float scale, unsigned int* overflowed) {
    if (!khronos_opencl1_base__zzprivate_absorb_fits(out, query, heads, nope, latent, 1u)) {
        nn_base__vector__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, overflowed);
        return;
    }
    khronos_opencl1_base__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, 1u, overflowed);
}
static void nn_khronos_opencl1_base__matrix__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads,
                                                                 uint64_t nope, uint64_t latent, uint64_t stride, float scale, uint64_t rows,
                                                                 unsigned int* overflowed) {
    if (!khronos_opencl1_base__zzprivate_absorb_fits(out, query, heads, nope, latent, rows)) {
        nn_base__matrix__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed);
        return;
    }
    khronos_opencl1_base__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed);
}

/* MLA's expand: a latent of at most 512 (nn's 256 lanes two columns each at most), outputs in whole eights. */
static void khronos_opencl1_base__zzprivate_expand_launch(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                          uint64_t latent, uint64_t stride, uint64_t offset, uint64_t rows, unsigned int* overflowed) {
    const uint64_t R = khronos_opencl1_base__zzprivate_integrated() ? 32u : 16u;
    const uint64_t items = heads * (width / 8u) * ((rows + R - 1u) / R);
    void* args[] = { &out, &o, &weights, &heads, &width, &latent, &stride, &offset, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o, sizeof weights, sizeof heads, sizeof width, sizeof latent, sizeof stride, sizeof offset,
                             sizeof rows, sizeof overflowed };
    nn__silicon__launch(0, R == 16u ? "khronos_opencl1_base__zzprivate_expand16__kernel" : "khronos_opencl1_base__zzprivate_expand32__kernel",
                        khronos_opencl1_base__zzprivate_blocks(items), 256u, args, sizes, 10u);
}
static void nn_khronos_opencl1_base__vector__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads,
                                                            uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset, unsigned int* overflowed) {
    if (latent == 0u || latent > 512u || heads == 0u || width == 0u || width % 8u != 0u) {
        nn_base__vector__attention_expand(out, o, weights, heads, width, latent, stride, offset, overflowed);
        return;
    }
    khronos_opencl1_base__zzprivate_expand_launch(out, o, weights, heads, width, latent, stride, offset, 1u, overflowed);
}
static void nn_khronos_opencl1_base__matrix__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads,
                                                                 uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset,
                                                                 uint64_t rows, unsigned int* overflowed) {
    if (latent == 0u || latent > 512u || heads == 0u || width == 0u || rows == 0u || width % 8u != 0u) {
        nn_base__matrix__attention_expand(out, o, weights, heads, width, latent, stride, offset, rows, overflowed);
        return;
    }
    khronos_opencl1_base__zzprivate_expand_launch(out, o, weights, heads, width, latent, stride, offset, rows, overflowed);
}

/* The indexer's pool scores: at most 64 heads, nn's lanes for them. */
static void khronos_opencl1_base__zzprivate_index_scores_launch(float* scores, uint64_t scores_row, const uint16_t* query, const uint16_t* weight,
                                                                const uint16_t* pooled, uint64_t heads, uint64_t dim, uint64_t len0,
                                                                uint64_t kpool, uint64_t rows, float scale) {
    const uint64_t G = khronos_opencl1_base__zzprivate_integrated() ? 16u : 8u;
    const uint64_t items = rows * (((len0 + rows - 1u) / kpool + G - 1u) / G);
    void* args[] = { &scores, &scores_row, &query, &weight, &pooled, &heads, &dim, &len0, &kpool, &rows, &scale };
    const size_t sizes[] = { sizeof scores, sizeof scores_row, sizeof query, sizeof weight, sizeof pooled, sizeof heads, sizeof dim, sizeof len0,
                             sizeof kpool, sizeof rows, sizeof scale };
    nn__silicon__launch(0, G == 8u ? "khronos_opencl1_base__zzprivate_index_scores8__kernel" : "khronos_opencl1_base__zzprivate_index_scores16__kernel",
                        khronos_opencl1_base__zzprivate_blocks(items), 64u, args, sizes, 11u);
}
static void nn_khronos_opencl1_base__vector__attention_index_scores(float* scores, const uint16_t* query, const uint16_t* weight, const uint16_t* pooled,
                                                        uint64_t heads, uint64_t dim, uint64_t pools, float scale) {
    /* one row's pools a block each on a discrete card, as nn's: a row's few hundred pools in blocks of eight leave it idle
     * (`MEASURED`, the bench's sparse rows a launch a row on the RTX 5060 Ti: 3019.3 us against nn's 2700.6) */
    if (pools == 0u || heads == 0u || heads > 64u || !khronos_opencl1_base__zzprivate_integrated()) {
        nn_base__vector__attention_index_scores(scores, query, weight, pooled, heads, dim, pools, scale);
        return;
    }
    khronos_opencl1_base__zzprivate_index_scores_launch(scores, 0u, query, weight, pooled, heads, dim, pools, 1u, 1u, scale);
}
static void nn_khronos_opencl1_base__matrix__attention_index_scores(float* scores, uint64_t scores_row, const uint16_t* query, const uint16_t* weight,
                                                             const uint16_t* pooled, uint64_t heads, uint64_t dim, uint64_t len0,
                                                             uint64_t kpool, uint64_t rows, float scale) {
    if (rows == 0u || kpool == 0u || (len0 + rows - 1u) / kpool == 0u || heads == 0u || heads > 64u) {
        nn_base__matrix__attention_index_scores(scores, scores_row, query, weight, pooled, heads, dim, len0, kpool, rows, scale);
        return;
    }
    khronos_opencl1_base__zzprivate_index_scores_launch(scores, scores_row, query, weight, pooled, heads, dim, len0, kpool, rows, scale);
}

/* The chosen rows gathered: rows of an even number of halves, every row's start on 4 bytes; anything else is nn's. */
static void nn_khronos_opencl1_base__matrix__attention_index_gather(uint16_t* out, uint64_t out_row, const uint16_t* source, const uint32_t* index,
                                                             uint64_t index_row, const uint32_t* counts, uint64_t most, uint64_t row,
                                                             uint64_t rows) {
    if (rows == 0u || most == 0u || row == 0u || row % 2u != 0u || out_row % 2u != 0u || ((uint64_t)(uintptr_t)out) % 4u != 0u
     || ((uint64_t)(uintptr_t)source) % 4u != 0u) {
        nn_base__matrix__attention_index_gather(out, out_row, source, index, index_row, counts, most, row, rows);
        return;
    }
    void* args[] = { &out, &out_row, &source, &index, &index_row, &counts, &most, &row, &rows };
    const size_t sizes[] = { sizeof out, sizeof out_row, sizeof source, sizeof index, sizeof index_row, sizeof counts, sizeof most,
                             sizeof row, sizeof rows };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_gather_rows__kernel", khronos_opencl1_base__zzprivate_blocks(rows * most), 64u,
                        args, sizes, 9u);
}

/* A short convolution's steps over a chunk: taps 1 to 16, a group no wider than the width; anything else is nn's. */
static void nn_khronos_opencl1_base__convolution__step_rows(uint16_t* out, uint16_t* sum, uint16_t* window, const uint16_t* weight, const uint16_t* made,
                                                             const uint16_t* values, const uint16_t* add, uint64_t width, uint64_t count,
                                                             uint64_t group, float scale, uint64_t length, uint64_t made_stride, unsigned int* overflowed) {
    if (length == 0u || width == 0u || count == 0u || count > 16u || width > 0xFFFFFFFFull || (group != 0u && group > width)) {
        nn_base__convolution__step_rows(out, sum, window, weight, made, values, add, width, count, group, scale, length, made_stride, overflowed);
        return;
    }
    const uint16_t* sr = window;
    void* args[] = { &out, &sum, &sr, &weight, &made, &values, &add, &width, &count, &group, &scale, &length, &made_stride, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof sum, sizeof sr, sizeof weight, sizeof made, sizeof values, sizeof add, sizeof width, sizeof count,
                             sizeof group, sizeof scale, sizeof length, sizeof made_stride, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_convolution_steps__kernel", khronos_opencl1_base__zzprivate_blocks(length), 256u,
                        args, sizes, 14u);
    if (count < 2u) return;
    void* hargs[] = { &window, &values, &width, &count, &length };
    const size_t hsizes[] = { sizeof window, sizeof values, sizeof width, sizeof count, sizeof length };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_convolution_history__kernel", khronos_opencl1_base__zzprivate_blocks((width + 255u) / 256u),
                        256u, hargs, hsizes, 5u);
}

/* The mix over rows of their own: whole groups. */
static void nn_khronos_opencl1_base__matrix__attention_mix(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                              uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
                                                              uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    if (rows == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension == 0u) {
        nn_base__matrix__attention_mix(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, head_dimension, rows, overflowed);
        return;
    }
    const uint64_t Q = khronos_opencl1_base__zzprivate_integrated() ? 16u : 8u;
    const uint64_t items = rows * key_value_heads * ((query_heads / key_value_heads + Q - 1u) / Q) * ((head_dimension + 255u) / 256u);
    void* args[] = { &out, &o_row, &scores, &p_row, &values, &v_row, &lens, &query_heads, &key_value_heads, &head_dimension, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o_row, sizeof scores, sizeof p_row, sizeof values, sizeof v_row, sizeof lens, sizeof query_heads,
                             sizeof key_value_heads, sizeof head_dimension, sizeof rows, sizeof overflowed };
    nn__silicon__launch(0, Q == 8u ? "khronos_opencl1_base__zzprivate_mix_rows8__kernel" : "khronos_opencl1_base__zzprivate_mix_rows16__kernel",
                        khronos_opencl1_base__zzprivate_blocks(items), 256u, args, sizes, 12u);
}

/* Into nn's table, once, when the family is first asked for it. */
/* ⭐ THE GEMV (▶ kernels.cuh): nn's levels as floats in the bound card's memory, made once a card — the 8 bits' 256 then the 4
 *   bits' 16 — and the groups launched when every matrix fits: 4 or 8 bits, whole blocks of 32 columns, codes and `x` on
 *   sixteen; anything else is nn's door. */
static const float* khronos_opencl1_base__zzprivate_gemv_levels(void) {
    static void* at[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
    static sys_os__lock lock = SYS_OS__LOCK_INIT;
    const uint32_t card = sys_khronos_opencl1_base__device__bound();
    if (card >= KHRONOS_OPENCL1_BASE__DEVICES_MAX) return 0;
    sys_os__lock__take(&lock);
    if (at[card] == 0) {
        float v[272];
        for (uint32_t e = 0u; e < 256u; ++e) v[e] = nn__silicon__half_to_float(nn_base__turboquant__levels(8u)[e]);
        for (uint32_t e = 0u; e < 16u; ++e) v[256u + e] = nn__silicon__half_to_float(nn_base__turboquant__levels(4u)[e]);
        void* made = 0;
        if (sys_khronos_opencl1_base__memory__allocate(&made, sizeof v) && sys_khronos_opencl1_base__memory__write(made, v, sizeof v)) at[card] = made;
    }
    sys_os__lock__give(&lock);
    return (const float*)at[card];
}
/* ⭐ THE PRODUCTS READ NARROW where a family defines this 1 (▶ intel_opencl1_igpu/unit.cuh; kernels.cuh says why) */
#ifndef KHRONOS_OPENCL1_BASE__GEMV_NARROW
#define KHRONOS_OPENCL1_BASE__GEMV_NARROW 0
#endif
/* sixteens of rows from which a run takes four, and two; the weighted sum's four — a family built from this source may set its
 *   own (▶ intel_opencl1_igpu/unit.cuh), each row's sum the same bytes whatever the run's rows */
#ifndef KHRONOS_OPENCL1_BASE__GEMV_FOUR
#define KHRONOS_OPENCL1_BASE__GEMV_FOUR 128u
#endif
#ifndef KHRONOS_OPENCL1_BASE__GEMV_TWO
#define KHRONOS_OPENCL1_BASE__GEMV_TWO  48u
#endif
#ifndef KHRONOS_OPENCL1_BASE__GEMV_SUM_FOUR
#define KHRONOS_OPENCL1_BASE__GEMV_SUM_FOUR 256u
#endif
/* A width these kernels read: 4 or 8 bits, whole blocks of 32 columns, so a row is `columns * d / 8` bytes, nn's
 * `nn__turboquant__row_bytes`, and whole sixteens of them. The gemv's doors and the weighted sum's all ask it. */
static inline bool khronos_opencl1_base__zzprivate_cols_fit(uint64_t d, uint64_t columns) {
    return (d == 4u || d == 8u) && columns != 0u && columns % 32u == 0u;
}
static bool khronos_opencl1_base__zzprivate_gemv_launch(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                        unsigned int* overflowed) {
    if (gate.count == 0u || gate.count > NN__MATRIX_GROUPS__MAX || ((uint64_t)(uintptr_t)values) % 16u != 0u) return false;
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) {
        if (!khronos_opencl1_base__zzprivate_cols_fit(gate.d[i], columns) || gate.codes[i] % 16u != 0u) return false;
        units += (gate.rows[i] + 15u) / 16u;
    }
    const float* levels = khronos_opencl1_base__zzprivate_gemv_levels();
    if (levels == 0) return false;
    if (units == 0u) return true;
    /* a run `R` rows (▶ kernels.cuh) by the matrices' sixteens of rows: four from 2,048 rows, two from 768, else one —
     * `MEASURED` on the RTX 5060 Ti, the bench at each (measurements/2026-10-28_opencl1_gemv_rows_precision.md): GLM's
     * attention output 4096 values 16384 at 4 bits 150 -> 87 us at four, 1,001 rows best at two, 517 at one. Bytes the same
     * at every `R`; `SILVANN_OPENCL1_GEMV_ROWS` names one */
    const uint64_t rule = units >= KHRONOS_OPENCL1_BASE__GEMV_FOUR ? 4u : units >= KHRONOS_OPENCL1_BASE__GEMV_TWO ? 2u : 1u;
    uint64_t R = rule;
    const char* say = getenv("SILVANN_OPENCL1_GEMV_ROWS");
    if (say && (say[0] == '1' || say[0] == '2' || say[0] == '4') && say[1] == 0) R = (uint64_t)(say[0] - '0');
    const uint64_t span = (KHRONOS_OPENCL1_BASE__GEMV_NARROW ? 32u : 16u) * R;   /* a block's rows: its runs (of 8 lanes narrow, ▶ kernels.cuh's NARROW_RUN, else 16) R each */
    uint64_t blocks = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) blocks += (gate.rows[i] + span - 1u) / span;
    void* args[] = { &out, &gate, &values, &columns, &levels, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof gate, sizeof values, sizeof columns, sizeof levels, sizeof overflowed };
    const char* name = KHRONOS_OPENCL1_BASE__GEMV_NARROW
        ? (R == 1u ? "khronos_opencl1_base__zzprivate_gemv_narrow__kernel" : R == 2u ? "khronos_opencl1_base__zzprivate_gemv2_narrow__kernel"
                                                                            : "khronos_opencl1_base__zzprivate_gemv4_narrow__kernel")
        : (R == 1u ? "khronos_opencl1_base__zzprivate_gemv__kernel" : R == 2u ? "khronos_opencl1_base__zzprivate_gemv2__kernel"
                                                                     : "khronos_opencl1_base__zzprivate_gemv4__kernel");
    nn__silicon__launch(0, name, khronos_opencl1_base__zzprivate_blocks(blocks), 256u, args, sizes, 6u);
    return true;
}
static void nn_khronos_opencl1_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                           uint64_t scales_room, const uint16_t* values, uint64_t bits, uint64_t rows, uint64_t columns,
                                                           unsigned int* overflowed) {
    const uint64_t row_bytes = columns * bits / 8u;
    if (bits == 16u && rows != 0u && columns != 0u && columns % 2u == 0u && rows <= weights_room / (columns * 2u)
     && ((uint64_t)(uintptr_t)weights) % 4u == 0u && ((uint64_t)(uintptr_t)values) % 4u == 0u) {     /* a router's halves (▶ `gemv16`) */
        const uint16_t* w = (const uint16_t*)(const void*)weights;
        void* args[] = { &out, &w, &values, &rows, &columns, &overflowed };
        const size_t sizes[] = { sizeof out, sizeof w, sizeof values, sizeof rows, sizeof columns, sizeof overflowed };
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_gemv16__kernel", khronos_opencl1_base__zzprivate_blocks((rows + 3u) / 4u),
                            256u, args, sizes, 6u);
        return;
    }
    if (bits != 16u && row_bytes != 0u && rows <= weights_room / row_bytes && rows <= scales_room / 2u) {
        nn__matrix_groups g = {};
        g.codes[0] = (uint64_t)(uintptr_t)weights; g.luts[0] = (uint64_t)(uintptr_t)scales; g.rows[0] = rows; g.d[0] = bits; g.out_at[0] = 0u;
        g.count = 1u;
        if (khronos_opencl1_base__zzprivate_gemv_launch(out, g, values, columns, overflowed)) return;
    }
    nn_base__vector__matrix_multiply_vector_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed);
}
static void nn_khronos_opencl1_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                  unsigned int* overflowed) {
    if (khronos_opencl1_base__zzprivate_gemv_launch(out, gate, values, columns, overflowed)) return;
    nn_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
}

/* The groups over `n` inputs: the one input's kernel for each, so each input's answers are the one-input door's bytes. */
static void nn_khronos_opencl1_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                    uint64_t length, uint64_t out_stride, unsigned int* overflowed) {
    bool fits = ((uint64_t)(uintptr_t)values) % 16u == 0u && (columns * 2u) % 16u == 0u;
    for (uint64_t i = 0u; fits && i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i)
        fits = khronos_opencl1_base__zzprivate_cols_fit(gate.d[i], columns) && gate.codes[i] % 16u == 0u;
    if (fits && gate.count != 0u && khronos_opencl1_base__zzprivate_gemv_levels() != 0) {
        for (uint64_t k = 0u; k < length; ++k) {
            uint16_t* o = out;
            const nn__matrix_groups gk = nn__matrix_groups__input(&gate, &o, k, out_stride);
            (void)khronos_opencl1_base__zzprivate_gemv_launch(o, gk, values + k * columns, columns, overflowed);
        }
        return;
    }
    nn_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16(out, gate, values, columns, length, out_stride, overflowed);
}
/* The weighted sum onto the residual, every matrix fitting as the gemv's, `x_i` on sixteen too. */
static void nn_khronos_opencl1_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                      const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                      uint64_t columns, unsigned int* overflowed) {
    bool fits = gate.count != 0u && gate.count <= NN__MATRIX_GROUPS__MAX && ((uint64_t)(uintptr_t)values) % 16u == 0u && (columns * 2u) % 16u == 0u;
    for (uint64_t i = 0u; fits && i < gate.count; ++i)
        fits = khronos_opencl1_base__zzprivate_cols_fit(gate.d[i], columns) && gate.codes[i] % 16u == 0u;
    const float* levels = fits ? khronos_opencl1_base__zzprivate_gemv_levels() : 0;
    if (levels == 0) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    /* a run `R` rows: four from 4,096 rows, two from 768, else one — a row here is every matrix's, so the blocks are the
     * rows' alone (`MEASURED` on the RTX 5060 Ti, measurements/2026-10-28_opencl1_gemv_rows_precision.md: the 35B's MoE
     * down, 2048 rows of nine matrices, 29.1 / 20.3 / 24.9 us at one / two / four rows, a 5120-row MLP down 175.6 / 154.6
     * / 142.6); `SILVANN_OPENCL1_GEMV_ROWS` names one */
    const uint64_t units = (rows + 15u) / 16u;
    /* read narrow, never four: `MEASURED` on the UHD P750 (measurements/2026-11-25_nn214_intel_opencl_phoenixnap.md,
     * `family_gemv.py`), two rows a run the fastest at every shape tried — 8 values 2304 values 1152 at 4 bits 506 / 442 / 574 us at one
     * / two / four, 5 values 1000 values 1152 197 / 152 / 188, 2 values 2304 values 2048 at 8 bits 296 / 295 / 450 */
    uint64_t R = units >= KHRONOS_OPENCL1_BASE__GEMV_SUM_FOUR && !KHRONOS_OPENCL1_BASE__GEMV_NARROW ? 4u
               : units >= KHRONOS_OPENCL1_BASE__GEMV_TWO ? 2u : 1u;
    const char* say = getenv("SILVANN_OPENCL1_GEMV_ROWS");
    if (say && (say[0] == '1' || say[0] == '2' || say[0] == '4') && say[1] == 0) R = (uint64_t)(say[0] - '0');
    void* args[] = { &out, &gate, &values, &weight, &residual, &rows, &columns, &levels, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof gate, sizeof values, sizeof weight, sizeof residual, sizeof rows, sizeof columns, sizeof levels, sizeof overflowed };
    const char* name = KHRONOS_OPENCL1_BASE__GEMV_NARROW
        ? (R == 1u ? "khronos_opencl1_base__zzprivate_gemv_sum_narrow__kernel" : R == 2u ? "khronos_opencl1_base__zzprivate_gemv_sum2_narrow__kernel"
                                                                                : "khronos_opencl1_base__zzprivate_gemv_sum4_narrow__kernel")
        : (R == 1u ? "khronos_opencl1_base__zzprivate_gemv_sum__kernel" : R == 2u ? "khronos_opencl1_base__zzprivate_gemv_sum2__kernel"
                                                                         : "khronos_opencl1_base__zzprivate_gemv_sum4__kernel");
    const uint64_t span = (KHRONOS_OPENCL1_BASE__GEMV_NARROW ? 32u : 16u) * R;   /* a block's rows: its runs (of 8 lanes narrow, ▶ kernels.cuh's NARROW_RUN, else 16) R each */
    nn__silicon__launch(0, name, khronos_opencl1_base__zzprivate_blocks((rows + span - 1u) / span), 256u, args, sizes, 9u);
}
/* ⭐ THE WEIGHTED SUM OVER `length` INPUTS (NN-238, the shared down over a chunk's rows), a door a width: each input through
 *   the one-input door above, `out`, `values`, `weight` and `residual` each `k` strides on (in halves), a `weight_stride` 0
 *   one weight for all — input `k` that door's bytes, its own kernel or nn's as that door's fit test finds it, as nn's
 *   contract asks, and `length` inputs the cost of `length` one-input launches. One body answers both widths' doors: the
 *   one-input door reads each group's width from the groups. */
static void khronos_opencl1_base__zzprivate_grouped_sum_inputs(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate, const uint16_t* values,
                                                               uint64_t values_stride, const uint16_t* weight, uint64_t weight_stride,
                                                               const uint16_t* residual, uint64_t residual_stride, uint64_t rows, uint64_t columns,
                                                               uint64_t length, unsigned int* overflowed) {
    for (uint64_t k = 0u; k < length; ++k)
        nn_khronos_opencl1_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16(out + k * out_stride, gate, values + k * values_stride,
                                                                                         weight + k * weight_stride, residual + k * residual_stride,
                                                                                         rows, columns, overflowed);
}
static void nn_khronos_opencl1_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                                      const uint16_t* values, uint64_t values_stride,
                                                                                      const uint16_t* weight, uint64_t weight_stride,
                                                                                      const uint16_t* residual, uint64_t residual_stride,
                                                                                      uint64_t rows, uint64_t columns, uint64_t length,
                                                                                      unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_grouped_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual,
                                                       residual_stride, rows, columns, length, overflowed);
}
static void nn_khronos_opencl1_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16(uint16_t* out, uint64_t out_stride, nn__matrix_groups gate,
                                                                                      const uint16_t* values, uint64_t values_stride,
                                                                                      const uint16_t* weight, uint64_t weight_stride,
                                                                                      const uint16_t* residual, uint64_t residual_stride,
                                                                                      uint64_t rows, uint64_t columns, uint64_t length,
                                                                                      unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_grouped_sum_inputs(out, out_stride, gate, values, values_stride, weight, weight_stride, residual,
                                                       residual_stride, rows, columns, length, overflowed);
}

/* ⭐ NN-272's A AT 4 BITS (▶ kernels.cuh): the int8 levels a byte of codes gives — 256 words, a byte's two columns' levels,
 *   the low nibble's the low byte — and the quotients the kernels look up rather than divide: for every half `m` (its bits
 *   less the sign), `127 / m` and then `m / 127`, each one IEEE division on the host, as nn's host body divides; 0 for `m` 0.
 *   Made once a card, each in its memory. */
static const uint16_t* khronos_opencl1_base__zzprivate_a_pairs(void) {
    static void* at[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
    static sys_os__lock lock = SYS_OS__LOCK_INIT;
    const uint32_t card = sys_khronos_opencl1_base__device__bound();
    if (card >= KHRONOS_OPENCL1_BASE__DEVICES_MAX) return 0;
    sys_os__lock__take(&lock);
    if (at[card] == 0) {
        uint16_t v[256];
        const int8_t* lev = nn_base__turboquant__levels_int8(4u);
        for (uint32_t b = 0u; b < 256u; ++b) v[b] = (uint16_t)((uint32_t)(uint8_t)lev[b & 15u] | ((uint32_t)(uint8_t)lev[b >> 4] << 8));
        void* made = 0;
        if (sys_khronos_opencl1_base__memory__allocate(&made, sizeof v) && sys_khronos_opencl1_base__memory__write(made, v, sizeof v)) at[card] = made;
    }
    sys_os__lock__give(&lock);
    return (const uint16_t*)at[card];
}
static const float* khronos_opencl1_base__zzprivate_a_quotients(void) {
    static void* at[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
    static sys_os__lock lock = SYS_OS__LOCK_INIT;
    const uint32_t card = sys_khronos_opencl1_base__device__bound();
    if (card >= KHRONOS_OPENCL1_BASE__DEVICES_MAX) return 0;
    sys_os__lock__take(&lock);
    if (at[card] == 0) {
        float* v = (float*)malloc(2u * 32768u * sizeof(float));
        if (v) {
            for (uint32_t h = 0u; h < 32768u; ++h) {
                const float m = h < 0x7C00u ? nn__silicon__half_to_float((uint16_t)h) : 0.0f;
                v[h] = m > 0.0f ? 127.0f / m : 0.0f;
                v[32768u + h] = m / 127.0f;
            }
            void* made = 0;
            if (sys_khronos_opencl1_base__memory__allocate(&made, 2u * 32768u * sizeof(float))
             && sys_khronos_opencl1_base__memory__write(made, v, 2u * 32768u * sizeof(float))) at[card] = made;
            free(v);
        }
    }
    sys_os__lock__give(&lock);
    return (const float*)at[card];
}
/* What A's kernels take: every group at 4 bits, its codes on sixteen bytes, rows of whole sixteen bytes, `x` on sixteen. */
static bool khronos_opencl1_base__zzprivate_a_fits(const nn__matrix_groups* gate, const uint16_t* values, uint64_t columns) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || ((uint64_t)(uintptr_t)values) % 16u != 0u || columns == 0u
     || (columns / 2u) % 16u != 0u || columns % 2u != 0u) return false;
    for (uint64_t i = 0u; i < gate->count; ++i)
        if (gate->d[i] != 4u || gate->codes[i] % 16u != 0u) return false;
    return true;
}
static void nn_khronos_opencl1_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                            uint64_t columns, unsigned int* overflowed) {
    const uint16_t* pairs = khronos_opencl1_base__zzprivate_a_fits(&gate, values, columns) ? khronos_opencl1_base__zzprivate_a_pairs() : 0;
    const float* quotients = pairs ? khronos_opencl1_base__zzprivate_a_quotients() : 0;
    if (quotients == 0) {
        nn_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16(out, gate, values, columns, overflowed);
        return;
    }
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) units += (gate.rows[i] + 15u) / 16u;
    /* a run `R` rows, as the exact gemv chooses them (▶ above) */
    uint64_t R = units >= KHRONOS_OPENCL1_BASE__GEMV_FOUR ? 4u : units >= KHRONOS_OPENCL1_BASE__GEMV_TWO ? 2u : 1u;
    const char* say = getenv("SILVANN_OPENCL1_GEMV_ROWS");
    if (say && (say[0] == '1' || say[0] == '2' || say[0] == '4') && say[1] == 0) R = (uint64_t)(say[0] - '0');
    const uint64_t span = 16u * R;
    uint64_t blocks = 0u;
    for (uint64_t i = 0u; i < gate.count; ++i) blocks += (gate.rows[i] + span - 1u) / span;
    float third = 1.0f / 127.0f;
    void* args[] = { &out, &gate, &values, &columns, &pairs, &quotients, &third, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof gate, sizeof values, sizeof columns, sizeof pairs, sizeof quotients, sizeof third, sizeof overflowed };
    nn__silicon__launch(0, R == 1u ? "khronos_opencl1_base__zzprivate_a_gemv__kernel" : R == 2u ? "khronos_opencl1_base__zzprivate_a_gemv2__kernel"
                                                                                         : "khronos_opencl1_base__zzprivate_a_gemv4__kernel",
                        khronos_opencl1_base__zzprivate_blocks(blocks), 256u, args, sizes, 8u);
}
/* The downs' launch: `products` 0 for the sum onto the residual, else each pick's value in its slot and its weight beside the
 * `slots` slots. */
static void khronos_opencl1_base__zzprivate_a_gemv_sum_launch(uint16_t* out, const nn__matrix_groups* group, const uint16_t* values, const uint16_t* weight,
                                                               const uint16_t* residual, uint64_t rows, uint64_t columns, const uint16_t* pairs,
                                                               const float* quotients, unsigned int* overflowed, float* products, uint64_t slots,
                                                               uint64_t R) {
    nn__matrix_groups gate = *group;
    float third = 1.0f / 127.0f;
    void* args[] = { &out, &gate, &values, &weight, &residual, &rows, &columns, &pairs, &quotients, &third, &overflowed, &products, &slots };
    const size_t sizes[] = { sizeof out, sizeof gate, sizeof values, sizeof weight, sizeof residual, sizeof rows, sizeof columns, sizeof pairs,
                             sizeof quotients, sizeof third, sizeof overflowed, sizeof products, sizeof slots };
    nn__silicon__launch(0, R == 1u ? "khronos_opencl1_base__zzprivate_a_gemv_sum__kernel" : R == 2u ? "khronos_opencl1_base__zzprivate_a_gemv_sum2__kernel"
                                                                                             : "khronos_opencl1_base__zzprivate_a_gemv_sum4__kernel",
                        khronos_opencl1_base__zzprivate_blocks((rows + 16u * R - 1u) / (16u * R)), 256u, args, sizes, 13u);
}
static void nn_khronos_opencl1_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate,
                                                                                                const uint16_t* values, const uint16_t* weight,
                                                                                                const uint16_t* residual, uint64_t rows, uint64_t columns,
                                                                                                unsigned int* overflowed) {
    const uint16_t* pairs = rows != 0u && khronos_opencl1_base__zzprivate_a_fits(&gate, values, columns) ? khronos_opencl1_base__zzprivate_a_pairs() : 0;
    const float* quotients = pairs ? khronos_opencl1_base__zzprivate_a_quotients() : 0;
    if (quotients == 0) {
        nn_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
        return;
    }
    const uint64_t units = (rows + 15u) / 16u;
    uint64_t R = units >= KHRONOS_OPENCL1_BASE__GEMV_SUM_FOUR ? 4u : units >= KHRONOS_OPENCL1_BASE__GEMV_TWO ? 2u : 1u;
    const char* say = getenv("SILVANN_OPENCL1_GEMV_ROWS");
    if (say && (say[0] == '1' || say[0] == '2' || say[0] == '4') && say[1] == 0) R = (uint64_t)(say[0] - '0');
    khronos_opencl1_base__zzprivate_a_gemv_sum_launch(out, &gate, values, weight, residual, rows, columns, pairs, quotients, overflowed, 0, 0u, R);
}
static void nn_khronos_opencl1_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(float* products, nn__matrix_groups gate,
                                                                                                     const uint16_t* values, const uint16_t* weight,
                                                                                                     uint64_t slots, uint64_t stride, uint64_t first,
                                                                                                     uint64_t rows, uint64_t columns) {
    /* the kernel writes whole slots: a part of every slot (`stride` past `rows`, or `first` past 0) is nn's body's */
    const uint16_t* pairs = rows != 0u && stride == rows && first == 0u && khronos_opencl1_base__zzprivate_a_fits(&gate, values, columns)
                          ? khronos_opencl1_base__zzprivate_a_pairs() : 0;
    const float* quotients = pairs ? khronos_opencl1_base__zzprivate_a_quotients() : 0;
    if (quotients == 0) {
        nn_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16(products, gate, values, weight, slots, stride, first, rows, columns);
        return;
    }
    const uint64_t units = (rows + 15u) / 16u;
    const uint64_t R = units >= KHRONOS_OPENCL1_BASE__GEMV_SUM_FOUR ? 4u : units >= KHRONOS_OPENCL1_BASE__GEMV_TWO ? 2u : 1u;
    khronos_opencl1_base__zzprivate_a_gemv_sum_launch(0, &gate, values, weight, 0, rows, columns, pairs, quotients, 0, products, slots, R);
}

/* The prompt's GEMM in A (▶ kernels.cuh): each pair's vector quantised once into card memory the family keeps — a card's,
 *   grown as a call needs more and never shrunk, the card waited for before an old one is released, since a launch still
 *   queued may read it — then the integers' GEMM. One group at a time, as nn's body takes them. */
static uint8_t* khronos_opencl1_base__zzprivate_a_room(uint64_t bytes) {
    static void* at[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
    static uint64_t held[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
    static sys_os__lock lock = SYS_OS__LOCK_INIT;
    const uint32_t card = sys_khronos_opencl1_base__device__bound();
    if (card >= KHRONOS_OPENCL1_BASE__DEVICES_MAX) return 0;
    sys_os__lock__take(&lock);
    if (held[card] < bytes) {
        if (at[card]) {
            (void)sys_khronos_opencl1_base__device__completed();
            sys_khronos_opencl1_base__memory__free(at[card]);
            at[card] = 0;
            held[card] = 0u;
        }
        void* made = 0;
        if (sys_khronos_opencl1_base__memory__allocate(&made, (size_t)bytes)) { at[card] = made; held[card] = bytes; }
    }
    uint8_t* room = (uint8_t*)at[card];
    sys_os__lock__give(&lock);
    return room;
}
/* One group: its pairs quantised, then the GEMM's items — a row by `A_P` pairs, a run of 16 lanes each. False, and nothing
 *   launched, where it does not fit: 4 bits, rows of whole sixteen bytes, the codes on sixteen, `x` on four. */
static bool khronos_opencl1_base__zzprivate_a_gemm_launch(uint16_t* out, float* acc, const uint8_t* weights, const uint8_t* scales, const uint16_t* values,
                                                          const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t d, uint64_t out_rows,
                                                          uint64_t columns, uint64_t held, unsigned int* overflowed) {
    if (d != 4u || count == 0u || out_rows == 0u || columns == 0u || (columns / 2u) % 16u != 0u || columns % 2u != 0u
     || ((uint64_t)(uintptr_t)weights) % 16u != 0u || ((uint64_t)(uintptr_t)values) % 4u != 0u) return false;
    const uint16_t* pairs = khronos_opencl1_base__zzprivate_a_pairs();
    const float* quotients = pairs ? khronos_opencl1_base__zzprivate_a_quotients() : 0;
    const uint64_t q_bytes = (count * columns + 15u) & ~15ull;
    uint8_t* q = quotients ? khronos_opencl1_base__zzprivate_a_room(q_bytes + count * 4u) : 0;
    if (q == 0) return false;
    uint32_t* bits = (uint32_t*)(void*)(q + q_bytes);
    void* qargs[] = { &q, &bits, &values, &rows, &count, &columns, &quotients };
    const size_t qsizes[] = { sizeof q, sizeof bits, sizeof values, sizeof rows, sizeof count, sizeof columns, sizeof quotients };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_a_quantise_rows__kernel", khronos_opencl1_base__zzprivate_blocks(count), 256u, qargs, qsizes, 7u);
    const uint8_t* qc = q;
    const uint32_t* bc = bits;
    float third = 1.0f / 127.0f;
    const uint64_t items = out_rows * ((count + 3u) / 4u);                     /* a row by four pairs (▶ kernels.cuh's A_P) */
    const uint32_t blocks = khronos_opencl1_base__zzprivate_blocks((items + 15u) / 16u);   /* sixteen runs a block */
    if (out) {
        void* args[] = { &out, &weights, &scales, &qc, &bc, &rows, &count, &out_rows, &columns, &pairs, &quotients, &third, &overflowed };
        const size_t sizes[] = { sizeof out, sizeof weights, sizeof scales, sizeof qc, sizeof bc, sizeof rows, sizeof count, sizeof out_rows, sizeof columns,
                                 sizeof pairs, sizeof quotients, sizeof third, sizeof overflowed };
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_a_gemm__kernel", blocks, 256u, args, sizes, 13u);
    } else {
        void* args[] = { &acc, &weights, &scales, &qc, &bc, &rows, &weight, &count, &out_rows, &columns, &held, &pairs, &quotients, &third };
        const size_t sizes[] = { sizeof acc, sizeof weights, sizeof scales, sizeof qc, sizeof bc, sizeof rows, sizeof weight, sizeof count, sizeof out_rows,
                                 sizeof columns, sizeof held, sizeof pairs, sizeof quotients, sizeof third };
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_a_gemm_sum__kernel", blocks, 256u, args, sizes, 14u);
    }
    return true;
}
static void nn_khronos_opencl1_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values,
                                                                                           const uint32_t* rows, uint64_t columns, unsigned int* overflowed) {
    bool fits = gate.count != 0u && gate.count <= NN__EXPERT_GROUPS__MAX;
    for (uint64_t i = 0u; fits && i < gate.count; ++i) fits = gate.d[i] == 4u && gate.codes[i] % 16u == 0u;
    if (!fits || (columns / 2u) % 16u != 0u || ((uint64_t)(uintptr_t)values) % 4u != 0u) {
        nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16(out, gate, values, rows, columns, overflowed);
        return;
    }
    for (uint64_t i = 0u; i < gate.count; ++i) {
        if (gate.pairs[i] == 0u || gate.out_rows[i] == 0u) continue;
        if (!khronos_opencl1_base__zzprivate_a_gemm_launch(out + gate.out_at[i], 0, (const uint8_t*)(uintptr_t)gate.codes[i],
                                                           (const uint8_t*)(uintptr_t)gate.luts[i], values, rows + 2u * gate.pairs_at[i], 0, gate.pairs[i], 4u,
                                                           gate.out_rows[i], columns, 0xFFFFFFFFFFFFFFFFull, overflowed)) {
            nn__expert_groups one = {};
            one.codes[0] = gate.codes[i]; one.luts[0] = gate.luts[i]; one.out_rows[0] = gate.out_rows[i]; one.d[0] = gate.d[i];
            one.out_at[0] = gate.out_at[i]; one.pairs_at[0] = gate.pairs_at[i]; one.pairs[0] = gate.pairs[i]; one.count = 1u;
            nn_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16(out, one, values, rows, columns, overflowed);
        }
    }
}
static void nn_khronos_opencl1_base__expert__rows_sum_int8_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                               uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                               uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns) {
    const uint64_t row_bytes = columns / 2u, rows_held = row_bytes == 0u ? 0u : weights_room / row_bytes;
    const uint64_t held = rows_held < scales_room / 2u ? rows_held : scales_room / 2u;
    if (!khronos_opencl1_base__zzprivate_a_gemm_launch(0, acc, weights, scales, values, rows, weight, count, 4u, out_rows, columns, held, 0))
        nn_base__expert__rows_sum_int8_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns);
}

/* ⭐ THE HADAMARD ROTATION (▶ kernels.cuh): `out` apart from `in` — rotating in place is nn's door, as nn's body runs it
 *   on one lane then — and a length nn's ladder places; a block of 256 lanes a block of the ladder. */
static void nn_khronos_opencl1_base__vector__hadamard_rotate(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t n,
                                                           unsigned int* overflowed) {
    const bool apart = out + n <= in || in + n <= out;
    /* a length the ladder places as nn's: whole 512s then a 256 and a 128, or one block of a power of two up to 256 */
    const bool ladder = n >= 512u ? (n % 128u == 0u) : (n >= 2u && (n & (n - 1u)) == 0u);
    if (!apart || !ladder) {
        nn_base__vector__hadamard_rotate(out, in, sign, n, overflowed);
        return;
    }
    void* args[] = { &out, &in, &sign, &n, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof in, sizeof sign, sizeof n, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_rotate__kernel", khronos_opencl1_base__zzprivate_blocks((n + 511u) / 512u + 2u), 256u,
                        args, sizes, 5u);
}

/* KDA's step a row: a head of 128, `out` and the state apart from the `q`, `k` and `v` the step reads. */
static void nn_khronos_opencl1_base__vector__attention_kimi_delta_step(float* state, const uint16_t* convolved, const uint16_t* f, const uint16_t* b, const uint16_t* dt,
                                                    const uint16_t* a_log, const uint16_t* gate, const uint16_t* weight, uint16_t* out,
                                                    uint64_t heads, uint64_t head_dimension, float lower, float epsilon, unsigned int* overflowed) {
    const uint64_t width = heads * head_dimension;
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + 3u * width * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + width * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0) && (s1 <= o0 || o1 <= s0);
    if (head_dimension != 128u || heads == 0u || !apart) {
        nn_base__vector__attention_kimi_delta_step(state, convolved, f, b, dt, a_log, gate, weight, out, heads, head_dimension, lower, epsilon, overflowed);
        return;
    }
    void* args[] = { &state, &convolved, &f, &b, &dt, &a_log, &gate, &weight, &out, &heads, &lower, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof state, sizeof convolved, sizeof f, sizeof b, sizeof dt, sizeof a_log, sizeof gate, sizeof weight, sizeof out,
                             sizeof heads, sizeof lower, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_kda_step__kernel", khronos_opencl1_base__zzprivate_blocks(heads), 128u,
                        args, sizes, 13u);
}

/* DeltaNet's step at a head of 128 (▶ the kernels' DELTANET's STEP), whole key groups, `out` and the state apart from what the step
 *   reads and from each other; anything else is nn's. `rows` 0 is a position's step. */
static bool khronos_opencl1_base__zzprivate_deltanet(float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta, const uint16_t* g,
                                                    const uint16_t* weight, uint16_t* out, uint64_t key_heads, uint64_t value_heads,
                                                    uint64_t head_dimension, uint64_t rows, unsigned int gate, unsigned int* overflowed) {
    const uint64_t n = rows == 0u ? 1u : rows;
    const uint64_t c0 = (uint64_t)(uintptr_t)convolved, c1 = c0 + n * (2u * key_heads + value_heads) * head_dimension * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + n * value_heads * head_dimension * 2u;
    const uint64_t s0 = (uint64_t)(uintptr_t)state, s1 = s0 + value_heads * head_dimension * head_dimension * 4u;
    const bool apart = (o1 <= c0 || c1 <= o0) && (s1 <= c0 || c1 <= s0) && (s1 <= o0 || o1 <= s0);
    if (head_dimension != 128u || key_heads == 0u || value_heads % key_heads != 0u || !apart
     || (gate != NN__DELTANET__GATE_SILU && gate != NN__DELTANET__GATE_SIGMOID)) return false;
    if (rows == 0u) {
        void* args[] = { &state, &convolved, &z, &beta, &g, &weight, &out, &key_heads, &value_heads, &gate, &overflowed };
        const size_t sizes[] = { sizeof state, sizeof convolved, sizeof z, sizeof beta, sizeof g, sizeof weight, sizeof out, sizeof key_heads,
                                 sizeof value_heads, sizeof gate, sizeof overflowed };
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_deltanet_step__kernel", khronos_opencl1_base__zzprivate_blocks(value_heads), 128u,
                            args, sizes, 11u);
    } else {
        void* args[] = { &state, &convolved, &z, &beta, &g, &weight, &out, &key_heads, &value_heads, &rows, &gate, &overflowed };
        const size_t sizes[] = { sizeof state, sizeof convolved, sizeof z, sizeof beta, sizeof g, sizeof weight, sizeof out, sizeof key_heads,
                                 sizeof value_heads, sizeof rows, sizeof gate, sizeof overflowed };
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_deltanet_steps__kernel", khronos_opencl1_base__zzprivate_blocks(value_heads), 128u,
                            args, sizes, 12u);
    }
    return true;
}
static void nn_khronos_opencl1_base__vector__delta_update_readout_rmsnorm_gate(float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta,
                                                                              const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t key_heads,
                                                                              uint64_t value_heads, uint64_t head_dimension, unsigned int* overflowed) {
    if (!khronos_opencl1_base__zzprivate_deltanet(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, 0u,
                                                  NN__DELTANET__GATE_SILU, overflowed))
        nn_base__vector__delta_update_readout_rmsnorm_gate(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, overflowed);
}
static void nn_khronos_opencl1_base__matrix__delta_update_readout_rmsnorm_gate_silu(float* state, const uint16_t* convolved, const uint16_t* z,
                                                                                   const uint16_t* beta, const uint16_t* gate, const uint16_t* weight,
                                                                                   uint16_t* out, uint64_t key_heads, uint64_t value_heads,
                                                                                   uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    if (rows == 0u || !khronos_opencl1_base__zzprivate_deltanet(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, rows,
                                                                NN__DELTANET__GATE_SILU, overflowed))
        nn_base__matrix__delta_update_readout_rmsnorm_gate_silu(state, convolved, z, beta, gate, weight, out, key_heads, value_heads, head_dimension, rows,
                                                                overflowed);
}
static void nn_khronos_opencl1_base__matrix__delta_update_readout_rmsnorm_gate(float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta,
                                                                              const uint16_t* g, const uint16_t* weight, uint16_t* out, uint64_t key_heads,
                                                                              uint64_t value_heads, uint64_t head_dimension, uint64_t rows, unsigned int gate,
                                                                              unsigned int* overflowed) {
    if (rows == 0u || !khronos_opencl1_base__zzprivate_deltanet(state, convolved, z, beta, g, weight, out, key_heads, value_heads, head_dimension, rows, gate,
                                                                overflowed))
        nn_base__matrix__delta_update_readout_rmsnorm_gate(state, convolved, z, beta, g, weight, out, key_heads, value_heads, head_dimension, rows, gate,
                                                           overflowed);
}
/* Each row normed: the row's norm a block a row (▶ the kernels' EACH ROW NORMED); a row normed in place, or rows apart. */
static void nn_khronos_opencl1_base__matrix__rmsnorm_fp16_fp16_fp16(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length,
                                                                   uint64_t rows, uint64_t x_stride, uint64_t o_stride, float epsilon,
                                                                   unsigned int* overflowed) {
    const uint64_t o0 = (uint64_t)(uintptr_t)out, x0 = (uint64_t)(uintptr_t)values;
    const uint64_t o1 = o0 + ((rows - 1u) * o_stride + length) * 2u, x1 = x0 + ((rows - 1u) * x_stride + length) * 2u;
    const bool fits = rows != 0u && length != 0u && ((out == values && o_stride == x_stride) || o1 <= x0 || x1 <= o0);
    if (!fits) {
        nn_base__matrix__rmsnorm_fp16_fp16_fp16(out, values, weight, length, rows, x_stride, o_stride, epsilon, overflowed);
        return;
    }
    void* args[] = { &out, &values, &weight, &length, &rows, &x_stride, &o_stride, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof length, sizeof rows, sizeof x_stride, sizeof o_stride, sizeof epsilon,
                             sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_norm_rows__kernel", khronos_opencl1_base__zzprivate_blocks(rows), 256u, args, sizes, 9u);
}

/* A site's map's logits: nn's door's blocks and lanes, so a lane's stride and the fold are nn's; any count of streams. */
static void nn_khronos_opencl1_base__vector__attention_hyper_connection_logits(float* lg, const uint16_t* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult,
                                                        float norm_eps) {
    const uint64_t rows = NN__HYPER__MIX(mult);
    if (rows == 0u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_logits(lg, streams, fn, hidden, mult, norm_eps);
        return;
    }
    void* args[] = { &lg, &streams, &fn, &hidden, &mult, &norm_eps };
    const size_t sizes[] = { sizeof lg, sizeof streams, sizeof fn, sizeof hidden, sizeof mult, sizeof norm_eps };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_hyper_logits__kernel", khronos_opencl1_base__zzprivate_blocks(rows), 256u,
                        args, sizes, 6u);
}

/* The map's logits over streams of floats: nn's door's blocks and lanes, as the halves' above. */
static void nn_khronos_opencl1_base__vector__attention_hyper_connection_logits_fp32(float* lg, const float* streams, const uint16_t* fn, uint64_t hidden,
                                                             uint64_t mult, float norm_eps) {
    const uint64_t rows = NN__HYPER__MIX(mult);
    if (rows == 0u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_logits_fp32(lg, streams, fn, hidden, mult, norm_eps);
        return;
    }
    void* args[] = { &lg, &streams, &fn, &hidden, &mult, &norm_eps };
    const size_t sizes[] = { sizeof lg, sizeof streams, sizeof fn, sizeof hidden, sizeof mult, sizeof norm_eps };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_hyper_logits_fp32__kernel", khronos_opencl1_base__zzprivate_blocks(rows), 256u,
                        args, sizes, 6u);
}

/* The norm of a row of halves: nn's door's one block of 256 lanes; a row normed in place, or apart from its output. */
static void nn_khronos_opencl1_base__vector__rmsnorm_fp16_fp16_fp16(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length, float epsilon, unsigned int* overflowed) {
    const bool apart = out == values || out + length <= values || values + length <= out;
    if (length == 0u || !apart) {
        nn_base__vector__rmsnorm_fp16_fp16_fp16(out, values, weight, length, epsilon, overflowed);
        return;
    }
    void* args[] = { &out, &values, &weight, &length, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof length, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_norm__kernel", 1u, 256u, args, sizes, 6u);
}

/* The norm of a row of floats: nn's door's one block of 256 lanes; a row written over its own floats is nn's door's. */
static void nn_khronos_opencl1_base__vector__rmsnorm_fp32_fp16_fp16(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length, float epsilon,
                                                        unsigned int* overflowed) {
    const uint64_t o0 = (uint64_t)(uintptr_t)out, x0 = (uint64_t)(uintptr_t)values;
    const bool apart = o0 + length * 2u <= x0 || x0 + length * 4u <= o0;
    if (length == 0u || !apart) {
        nn_base__vector__rmsnorm_fp32_fp16_fp16(out, values, weight, length, epsilon, overflowed);
        return;
    }
    void* args[] = { &out, &values, &weight, &length, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof values, sizeof weight, sizeof length, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_norm_fp32__kernel", 1u, 256u, args, sizes, 6u);
}

/* The scored router: up to four scores a lane of nn's 256, one to `NN__VECTOR__ROUTER_K_MAX` picks; anything else is nn's. */
static void nn_khronos_opencl1_base__vector__top_k_scored(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x,
                                                               const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score) {
    if (length == 0u || length > 4u * 256u || k == 0u || k > NN__VECTOR__ROUTER_K_MAX) {
        nn_base__vector__top_k_scored(values, stride, weights, x, bias, length, k, scale, score);
        return;
    }
    void* args[] = { &values, &stride, &weights, &x, &bias, &length, &k, &scale, &score };
    const size_t sizes[] = { sizeof values, sizeof stride, sizeof weights, sizeof x, sizeof bias, sizeof length, sizeof k, sizeof scale,
                             sizeof score };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_top_k_scored__kernel", 1u, 256u, args, sizes, 9u);
}

/* A site's `pre` at four streams, over halves and over floats; any other count is nn's. */
static void nn_khronos_opencl1_base__vector__attention_hyper_connection_pre(uint16_t* out, float* mix, const uint16_t* streams, const uint16_t* base,
                                                     const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters, float epsilon,
                                                     unsigned int* overflowed) {
    if (mult != 4u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_pre(out, mix, streams, base, scale, hidden, mult, iters, epsilon, overflowed);
        return;
    }
    void* args[] = { &out, &mix, &streams, &base, &scale, &hidden, &iters, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof mix, sizeof streams, sizeof base, sizeof scale, sizeof hidden, sizeof iters, sizeof epsilon,
                             sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_hyper_pre4__kernel", khronos_opencl1_base__zzprivate_blocks((hidden + 255u) / 256u),
                        256u, args, sizes, 9u);
}
static void nn_khronos_opencl1_base__vector__attention_hyper_connection_pre_fp32(float* out, float* mix, const float* streams, const uint16_t* base,
                                                          const uint16_t* scale, uint64_t hidden, uint64_t mult, uint64_t iters, float epsilon) {
    if (mult != 4u || hidden == 0u) {
        nn_base__vector__attention_hyper_connection_pre_fp32(out, mix, streams, base, scale, hidden, mult, iters, epsilon);
        return;
    }
    void* args[] = { &out, &mix, &streams, &base, &scale, &hidden, &iters, &epsilon };
    const size_t sizes[] = { sizeof out, sizeof mix, sizeof streams, sizeof base, sizeof scale, sizeof hidden, sizeof iters, sizeof epsilon };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_hyper_pre4_fp32__kernel",
                        khronos_opencl1_base__zzprivate_blocks((hidden + 255u) / 256u), 256u, args, sizes, 8u);
}

/* A one-query attention's grouped scores: the widest tile of one, two or four positions that still makes `ITEMS` items,
 *   and nn's door, whose tiles are eight, where eight do; nn's `dots` reading halves two to a word — an even width, `q`
 *   and `k` on four bytes — and the heads a whole number of groups, or nn's door. */
#define KHRONOS_OPENCL1_BASE__SCORES_ITEMS 8192u    /* items enough to fill a card: 32 blocks of 256 */
static void nn_khronos_opencl1_base__vector__attention_score(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                                    uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    uint64_t T = 1u;
    while (T < 8u && query_heads * ((length + 2u * T - 1u) / (2u * T)) >= KHRONOS_OPENCL1_BASE__SCORES_ITEMS) T *= 2u;
    if (T == 8u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension % 2u != 0u || ((uint64_t)(uintptr_t)query) % 4u != 0u
     || ((uint64_t)(uintptr_t)keys) % 4u != 0u || query_heads * length == 0u) {
        nn_base__vector__attention_score(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    const char* name = T == 1u ? "khronos_opencl1_base__zzprivate_scores1__kernel"
                     : T == 2u ? "khronos_opencl1_base__zzprivate_scores2__kernel" : "khronos_opencl1_base__zzprivate_scores4__kernel";
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &length };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length };
    nn__silicon__launch(0, name, khronos_opencl1_base__zzprivate_blocks((query_heads * ((length + T - 1u) / T) + 255u) / 256u), 256u,
                        args, sizes, 7u);
}

/* ⭐ THE PROMPT'S GEMM — `nn__expert__rows` through the runs of 32 (▶ kernels.cuh), 4- and 8-bit codes two at a time as nn's
 *   pairs are — a width of whole containers, `x` on four bytes, the codes on two — and `nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16` the same a group at
 *   a time, which is nn's body's order, and `nn__expert__rows_sum` the same tile onto the running sum; a group or a call outside
 *   that is nn's. */
static inline bool khronos_opencl1_base__zzprivate_gemm_fits(const uint8_t* weights, uint64_t weights_room, uint64_t scales_room, const uint16_t* values,
                                                             uint64_t d, uint64_t columns, uint64_t count, uint64_t out_rows) {
    return (d == 4u || d == 8u) && columns != 0u && columns % (16u / d) == 0u && ((uint64_t)(uintptr_t)values) % 4u == 0u
        && ((uint64_t)(uintptr_t)weights) % 2u == 0u && weights_room >= nn__turboquant__row_bytes(d, columns) && scales_room >= 2u
        && count != 0u && out_rows != 0u;
}
static void khronos_opencl1_base__zzprivate_gemm_launch(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                        uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t d,
                                                        uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    const float* table = khronos_opencl1_base__zzprivate_gemv_levels();
    if (table == 0) {
        nn_base__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, d, out_rows, columns, overflowed);
        return;
    }
    const uint64_t items = ((out_rows + 1u) / 2u) * ((count + 3u) / 4u);   /* tiles of 2 rows by 4 pairs (▶ kernels.cuh) */
    void* args[] = { &out, &weights, &weights_room, &scales, &scales_room, &values, &rows, &count, &out_rows, &columns, &table, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof weights, sizeof weights_room, sizeof scales, sizeof scales_room, sizeof values, sizeof rows, sizeof count,
                             sizeof out_rows, sizeof columns, sizeof table, sizeof overflowed };
    nn__silicon__launch(0, d == 4u ? "khronos_opencl1_base__zzprivate_gemm4__kernel" : "khronos_opencl1_base__zzprivate_gemm8__kernel",
                        khronos_opencl1_base__zzprivate_blocks((items + 7u) / 8u), 256u, args, sizes, 12u);
}
static void nn_khronos_opencl1_base__expert__rows(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales, uint64_t scales_room,
                                                       const uint16_t* values, const uint32_t* rows, uint64_t count, uint64_t d, uint64_t out_rows,
                                                       uint64_t columns, unsigned int* overflowed) {
    if (!khronos_opencl1_base__zzprivate_gemm_fits(weights, weights_room, scales_room, values, d, columns, count, out_rows)) {
        nn_base__expert__rows(out, weights, weights_room, scales, scales_room, values, rows, count, d, out_rows, columns, overflowed);
        return;
    }
    khronos_opencl1_base__zzprivate_gemm_launch(out, weights, weights_room, scales, scales_room, values, rows, count, d, out_rows, columns, overflowed);
}
static void nn_khronos_opencl1_base__expert__rows_sum(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                           uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                           uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns) {
    const float* table = khronos_opencl1_base__zzprivate_gemv_levels();
    if (table == 0 || !khronos_opencl1_base__zzprivate_gemm_fits(weights, weights_room, scales_room, values, d, columns, count, out_rows)) {
        nn_base__expert__rows_sum(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, d, out_rows, columns);
        return;
    }
    const uint64_t items = ((out_rows + 1u) / 2u) * ((count + 3u) / 4u);   /* tiles of 2 rows by 4 pairs (▶ kernels.cuh) */
    void* args[] = { &acc, &weights, &weights_room, &scales, &scales_room, &values, &rows, &weight, &count, &out_rows, &columns, &table };
    const size_t sizes[] = { sizeof acc, sizeof weights, sizeof weights_room, sizeof scales, sizeof scales_room, sizeof values, sizeof rows, sizeof weight,
                             sizeof count, sizeof out_rows, sizeof columns, sizeof table };
    nn__silicon__launch(0, d == 4u ? "khronos_opencl1_base__zzprivate_gemm_sum4__kernel" : "khronos_opencl1_base__zzprivate_gemm_sum8__kernel",
                        khronos_opencl1_base__zzprivate_blocks((items + 7u) / 8u), 256u, args, sizes, 12u);
}
static void nn_khronos_opencl1_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16(uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows,
                                                         uint64_t columns, unsigned int* overflowed) {
    for (uint64_t i = 0u; i < gate.count && i < NN__EXPERT_GROUPS__MAX; ++i) {
        const uint64_t row_bytes = nn__turboquant__row_bytes(gate.d[i], columns);
        nn_khronos_opencl1_base__expert__rows(out + gate.out_at[i], (const uint8_t*)(uintptr_t)gate.codes[i], gate.out_rows[i] * row_bytes,
                                                   (const uint8_t*)(uintptr_t)gate.luts[i], gate.out_rows[i] * 2u, values, rows + 2u * gate.pairs_at[i],
                                                   gate.pairs[i], gate.d[i], gate.out_rows[i], columns, overflowed);
    }
}

/* ⭐ A RANGE'S RESIDUAL, ONE QUERY (▶ kernels.cuh): the halves' scores the grouped ones above, a TurboQuant tier's an item a
 *   (head, position) — 4 or 8 bits, a head of whole containers on two bytes — then nn's softmax first half a block a head;
 *   each mix an item a (head, element). Anything else is nn's. */
static inline bool khronos_opencl1_base__zzprivate_residual_fits(uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d,
                                                                 const uint8_t* codes) {
    return key_value_heads != 0u && query_heads % key_value_heads == 0u && head_dimension != 0u && length != 0u
        && (d == 0u || ((d == 4u || d == 8u) && head_dimension % (16u / d) == 0u && ((uint64_t)(uintptr_t)codes) % 2u == 0u))
        && khronos_opencl1_base__zzprivate_gemv_levels() != 0;
}
/* The card memory a long tier's chunks' sums are kept in, a card's: grown as a call needs more, never shrunk, the card waited
 *   for before an old one is released, since a launch still queued may read it. */
static uint8_t* khronos_opencl1_base__zzprivate_sum_room(uint64_t bytes) {
    static void* at[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
    static uint64_t held[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
    static sys_os__lock lock = SYS_OS__LOCK_INIT;
    const uint32_t card = sys_khronos_opencl1_base__device__bound();
    if (card >= KHRONOS_OPENCL1_BASE__DEVICES_MAX) return 0;
    sys_os__lock__take(&lock);
    if (held[card] < bytes) {
        if (at[card]) {
            (void)sys_khronos_opencl1_base__device__completed();
            sys_khronos_opencl1_base__memory__free(at[card]);
            at[card] = 0;
            held[card] = 0u;
        }
        void* made = 0;
        if (sys_khronos_opencl1_base__memory__allocate(&made, (size_t)bytes)) { at[card] = made; held[card] = bytes; }
    }
    uint8_t* room = (uint8_t*)at[card];
    sys_os__lock__give(&lock);
    return room;
}
#ifndef KHRONOS_OPENCL1_BASE__CHUNKS_SOFTMAX
/* a head's chunks from 1,536 a call — `MEASURED` (the 5060 Ti through NVIDIA's OpenCL, BENCH_ATTENTION_ONLY, the coded weights):
 * 24 heads over 8 at 90,000 positions 2,057 us → 1,834, 16 over 4 at 28,672 834 → 807, and at 12,032 (1,128 chunks) 270 → 288 */
#define KHRONOS_OPENCL1_BASE__CHUNKS_SOFTMAX 1536u
#endif
static void khronos_opencl1_base__zzprivate_residual_head(float* scores, float* residual, uint64_t query_heads, uint64_t head_dimension, uint64_t length) {
    /* a long tier's chunks at once (▶ kernels.cuh), from enough of them to fill a card */
    const uint64_t chunks = (length + NN__ATTENTION__SUM_CHUNK - 1u) / NN__ATTENTION__SUM_CHUNK;
    float* part = query_heads * chunks >= KHRONOS_OPENCL1_BASE__CHUNKS_SOFTMAX ? (float*)(void*)khronos_opencl1_base__zzprivate_sum_room(query_heads * chunks * sizeof(float)) : 0;
    if (part) {
        void* targs[] = { &part, &scores, &query_heads, &length };
        const size_t tsizes[] = { sizeof part, sizeof scores, sizeof query_heads, sizeof length };
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_chunks_top__kernel", khronos_opencl1_base__zzprivate_blocks((query_heads * chunks + 255u) / 256u),
                            256u, targs, tsizes, 4u);
        void* hargs[] = { &residual, &part, &query_heads, &head_dimension, &length };
        const size_t hsizes[] = { sizeof residual, sizeof part, sizeof query_heads, sizeof head_dimension, sizeof length };
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_chunks_head_top__kernel", khronos_opencl1_base__zzprivate_blocks((query_heads + 255u) / 256u),
                            256u, hargs, hsizes, 5u);
        void* eargs[] = { &part, &scores, &residual, &query_heads, &head_dimension, &length };
        const size_t esizes[] = { sizeof part, sizeof scores, sizeof residual, sizeof query_heads, sizeof head_dimension, sizeof length };
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_chunks_exp__kernel", khronos_opencl1_base__zzprivate_blocks((query_heads * chunks + 255u) / 256u),
                            256u, eargs, esizes, 6u);
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_chunks_head_sum__kernel", khronos_opencl1_base__zzprivate_blocks((query_heads + 255u) / 256u),
                            256u, hargs, hsizes, 5u);
        return;
    }
    void* args[] = { &scores, &residual, &query_heads, &head_dimension, &length };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof query_heads, sizeof head_dimension, sizeof length };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_residual_weights__kernel", khronos_opencl1_base__zzprivate_blocks(query_heads), 256u,
                        args, sizes, 5u);
}
static void nn_khronos_opencl1_base__vector__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                             uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (!khronos_opencl1_base__zzprivate_residual_fits(query_heads, key_value_heads, head_dimension, length, 0u, 0)) {
        nn_base__vector__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    nn_khronos_opencl1_base__vector__attention_score(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
    khronos_opencl1_base__zzprivate_residual_head(scores, residual, query_heads, head_dimension, length);
}
static void nn_khronos_opencl1_base__vector__attention_weights_tq(float* scores, float* residual, const uint16_t* query, const uint8_t* codes, const uint16_t* scales,
                                                                uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d) {
    if (d == 0u || !khronos_opencl1_base__zzprivate_residual_fits(query_heads, key_value_heads, head_dimension, length, d, codes)) {
        nn_base__vector__attention_weights_tq(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d);
        return;
    }
    const float* table = khronos_opencl1_base__zzprivate_gemv_levels();
    void* args[] = { &scores, &query, &codes, &scales, &query_heads, &key_value_heads, &head_dimension, &length, &d, &table };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length,
                             sizeof d, sizeof table };
    /* each dot nn's in nn's order (NN-274: the weights nn's bytes) */
    /* an item a key row from 32,768 of them, else an item a (head, position) — `MEASURED` (the same bench): 24 heads over 8 at
     * 90,000 positions 3,256 us → 2,056, 16 over 4 at 28,672 982 → 837; 16 over 2 at 1,681 96 → 116, too few rows to fill
     * the card */
    if (query_heads / key_value_heads <= 16u && key_value_heads * length >= 32768u)
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_scores_tq_rows__kernel",
                            khronos_opencl1_base__zzprivate_blocks((key_value_heads * length + 255u) / 256u), 256u, args, sizes, 10u);
    else
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_scores_tq__kernel", khronos_opencl1_base__zzprivate_blocks((query_heads * length + 255u) / 256u),
                        256u, args, sizes, 10u);
    khronos_opencl1_base__zzprivate_residual_head(scores, residual, query_heads, head_dimension, length);
}
static void nn_khronos_opencl1_base__vector__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads,
                                                                  uint64_t head_dimension, uint64_t length) {
    if (!khronos_opencl1_base__zzprivate_residual_fits(query_heads, key_value_heads, head_dimension, length, 0u, 0)) {
        nn_base__vector__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    void* args[] = { &residual, &scores, &values, &query_heads, &key_value_heads, &head_dimension, &length };
    const size_t sizes[] = { sizeof residual, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_residual_mix16__kernel", khronos_opencl1_base__zzprivate_blocks((query_heads * head_dimension + 255u) / 256u),
                        256u, args, sizes, 7u);
}
static void nn_khronos_opencl1_base__vector__attention_residual_mix_tq(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                                     uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                     uint64_t d) {
    if (d == 0u || !khronos_opencl1_base__zzprivate_residual_fits(query_heads, key_value_heads, head_dimension, length, d, codes)) {
        nn_base__vector__attention_residual_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d);
        return;
    }
    const float* table = khronos_opencl1_base__zzprivate_gemv_levels();
    /* a long tier's chunks at once (▶ kernels.cuh): from two chunks, their sums in card memory the door keeps */
    const uint64_t chunks = (length + NN__ATTENTION__SUM_CHUNK - 1u) / NN__ATTENTION__SUM_CHUNK;
    float* part = chunks >= 2u ? (float*)(void*)khronos_opencl1_base__zzprivate_sum_room(query_heads * chunks * head_dimension * sizeof(float)) : 0;
    if (part) {
        void* pargs[] = { &part, &scores, &codes, &scales, &query_heads, &key_value_heads, &head_dimension, &length, &d, &table };
        const size_t psizes[] = { sizeof part, sizeof scores, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension,
                                  sizeof length, sizeof d, sizeof table };
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_mix_tq_chunks__kernel",
                            khronos_opencl1_base__zzprivate_blocks((query_heads * chunks * head_dimension + 255u) / 256u), 256u, pargs, psizes, 10u);
        const float* pc = part;
        void* aargs[] = { &residual, &pc, &query_heads, &head_dimension, &length };
        const size_t asizes[] = { sizeof residual, sizeof pc, sizeof query_heads, sizeof head_dimension, sizeof length };
        nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_mix_chunks_add__kernel",
                            khronos_opencl1_base__zzprivate_blocks((query_heads * head_dimension + 255u) / 256u), 256u, aargs, asizes, 5u);
        return;
    }
    void* args[] = { &residual, &scores, &codes, &scales, &query_heads, &key_value_heads, &head_dimension, &length, &d, &table };
    const size_t sizes[] = { sizeof residual, sizeof scores, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length,
                             sizeof d, sizeof table };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_residual_mix_tq__kernel", khronos_opencl1_base__zzprivate_blocks((query_heads * head_dimension + 255u) / 256u),
                        256u, args, sizes, 10u);
}

/* ⭐ DECODE'S ONE QUERY — `nn__vector__attention_scores` as the grouped scores above, then nn's own softmax a row a head (the one-call
 *   door's second half, the same arithmetic), and `nn__vector__attention_mix` an item a (head, element), nn's order. */
static void nn_khronos_opencl1_base__vector__attention_scores(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads, uint64_t key_value_heads,
                                                            uint64_t head_dimension, uint64_t length) {
    if (key_value_heads == 0u || query_heads % key_value_heads != 0u || length == 0u) {
        nn_base__vector__attention_scores(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    nn_khronos_opencl1_base__vector__attention_score(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
    nn_base__matrix__attention_softmax(scores, query_heads, length);
}
static void nn_khronos_opencl1_base__vector__attention_mix(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads,
                                                         uint64_t head_dimension, uint64_t length, unsigned int* overflowed) {
    if (key_value_heads == 0u || query_heads % key_value_heads != 0u || length == 0u || query_heads * head_dimension == 0u) {
        nn_base__vector__attention_mix(out, scores, values, query_heads, key_value_heads, head_dimension, length, overflowed);
        return;
    }
    void* args[] = { &out, &scores, &values, &query_heads, &key_value_heads, &head_dimension, &length, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_mix__kernel",
                        khronos_opencl1_base__zzprivate_blocks((query_heads * head_dimension + 255u) / 256u), 256u, args, sizes, 8u);
}

/* A sampler's top k: one to `NN__VECTOR__TOP_K_MAX` picks over more values than a router's, every index exact as a float
 *   (nn's folds take them so); anything else is nn's. */
#define KHRONOS_OPENCL1_BASE__TOP_K_SHORT 1024u     /* up to this many values, nn's rounds: a router's few */
static void nn_khronos_opencl1_base__vector__top_k(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, uint64_t length,
                                                        uint64_t k) {
    if (length <= KHRONOS_OPENCL1_BASE__TOP_K_SHORT || length > NN__KERNELS__INDEX_EXACT || k == 0u || k > NN__VECTOR__TOP_K_MAX) {
        nn_base__vector__top_k(values, stride, weights, x, length, k);
        return;
    }
    void* args[] = { &values, &stride, &weights, &x, &length, &k };
    const size_t sizes[] = { sizeof values, sizeof stride, sizeof weights, sizeof x, sizeof length, sizeof k };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_top_k__kernel", 1u, 256u, args, sizes, 6u);
}

/* ⭐ THE BIASED ROUTER IS THE SCORED ONE WITH ITS SIGMOID — nn's `top_k_biased` and `top_k_scored` at
 *   `NN__VECTOR__SCORE_SIGMOID` make the same picks and weights, as amd_rocm_base answers it; the scored kernel's fit. */
static void nn_khronos_opencl1_base__vector__top_k_biased(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x,
                                                               const uint16_t* bias, uint64_t length, uint64_t k, float scale) {
    if (length == 0u || length > 4u * 256u || k == 0u || k > NN__VECTOR__ROUTER_K_MAX || stride == 0u) {
        nn_base__vector__top_k_biased(values, stride, weights, x, bias, length, k, scale);
        return;
    }
    nn_khronos_opencl1_base__vector__top_k_scored(values, stride, weights, x, bias, length, k, scale, NN__VECTOR__SCORE_SIGMOID);
}

/* The rotation row by row in the ladder: rows whose width is whole 128s, `out` apart from `in`; anything else is nn's. */
static void nn_khronos_opencl1_base__matrix__hadamard_ladder(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t columns,
                                                                uint64_t rows, unsigned int* overflowed) {
    const uint64_t n = columns * rows;
    if (columns == 0u || rows == 0u || columns % 128u != 0u || !(out + n <= in || in + n <= out)) {
        nn_base__matrix__hadamard_ladder(out, in, sign, columns, rows, overflowed);
        return;
    }
    const uint64_t rest = columns % 512u, per = columns / 512u + (rest >= 256u ? 1u : 0u) + (rest % 256u != 0u ? 1u : 0u);
    void* args[] = { &out, &in, &sign, &columns, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof in, sizeof sign, sizeof columns, sizeof rows, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_rotate_rows__kernel", khronos_opencl1_base__zzprivate_blocks(rows * per), 256u,
                        args, sizes, 6u);
}

/* The rotation in blocks of 2 to 256, whole blocks, `out` apart from `in`; a block of 512 and anything else is nn's. */
static void nn_khronos_opencl1_base__vector__hadamard_blocks(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t length, uint64_t block,
                                                           uint64_t inverse, unsigned int* overflowed) {
    if (length == 0u || block < 2u || block > 256u || (block & (block - 1u)) != 0u || length % block != 0u || !(out + length <= in || in + length <= out)) {
        nn_base__vector__hadamard_blocks(out, in, sign, length, block, inverse, overflowed);
        return;
    }
    void* args[] = { &out, &in, &sign, &length, &block, &inverse, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof in, sizeof sign, sizeof length, sizeof block, sizeof inverse, sizeof overflowed };
    nn__silicon__launch(0, "khronos_opencl1_base__zzprivate_rotate_blocks__kernel", khronos_opencl1_base__zzprivate_blocks((length + 255u) / 256u),
                        256u, args, sizes, 7u);
}

static inline void khronos_opencl1_base__override_doors(nn__dispatcher* nn) {
    nn->nn__vector__attention_kimi_delta_step              = nn_khronos_opencl1_base__vector__attention_kimi_delta_step;
    nn->nn__vector__attention_hyper_connection_logits          = nn_khronos_opencl1_base__vector__attention_hyper_connection_logits;
    nn->nn__vector__attention_hyper_connection_pre             = nn_khronos_opencl1_base__vector__attention_hyper_connection_pre;
    nn->nn__vector__attention_hyper_connection_pre_fp32        = nn_khronos_opencl1_base__vector__attention_hyper_connection_pre_fp32;
    nn->nn__vector__attention_hyper_connection_logits_fp32     = nn_khronos_opencl1_base__vector__attention_hyper_connection_logits_fp32;
    nn->nn__vector__rmsnorm_fp32_fp16_fp16          = nn_khronos_opencl1_base__vector__rmsnorm_fp32_fp16_fp16;
    nn->nn__vector__rmsnorm_fp16_fp16_fp16               = nn_khronos_opencl1_base__vector__rmsnorm_fp16_fp16_fp16;
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16               = nn_khronos_opencl1_base__matrix__rmsnorm_fp16_fp16_fp16;
    nn->nn__vector__delta_update_readout_rmsnorm_gate    = nn_khronos_opencl1_base__vector__delta_update_readout_rmsnorm_gate;
    nn->nn__matrix__delta_update_readout_rmsnorm_gate_silu = nn_khronos_opencl1_base__matrix__delta_update_readout_rmsnorm_gate_silu;
    nn->nn__matrix__delta_update_readout_rmsnorm_gate    = nn_khronos_opencl1_base__matrix__delta_update_readout_rmsnorm_gate;
    nn->nn__vector__top_k_scored   = nn_khronos_opencl1_base__vector__top_k_scored;
    nn->nn__vector__top_k          = nn_khronos_opencl1_base__vector__top_k;
    nn->nn__vector__attention_score = nn_khronos_opencl1_base__vector__attention_score;
    nn->nn__vector__attention_scores         = nn_khronos_opencl1_base__vector__attention_scores;
    nn->nn__vector__attention_mix            = nn_khronos_opencl1_base__vector__attention_mix;
    nn->nn__expert__rows              = nn_khronos_opencl1_base__expert__rows;
    nn->nn__expert__rows_sum          = nn_khronos_opencl1_base__expert__rows_sum;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16            = nn_khronos_opencl1_base__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16;
    nn->nn__vector__attention_weights         = nn_khronos_opencl1_base__vector__attention_weights;
    nn->nn__vector__attention_weights_tq      = nn_khronos_opencl1_base__vector__attention_weights_tq;
    nn->nn__vector__attention_residual_mix    = nn_khronos_opencl1_base__vector__attention_residual_mix;
    nn->nn__vector__attention_residual_mix_tq = nn_khronos_opencl1_base__vector__attention_residual_mix_tq;
    nn->nn__vector__hadamard_rotate            = nn_khronos_opencl1_base__vector__hadamard_rotate;
    nn->nn__matrix__hadamard_ladder       = nn_khronos_opencl1_base__matrix__hadamard_ladder;
    nn->nn__vector__hadamard_blocks            = nn_khronos_opencl1_base__vector__hadamard_blocks;
    nn->nn__vector__top_k_biased        = nn_khronos_opencl1_base__vector__top_k_biased;
    nn->nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16   = nn_khronos_opencl1_base__matrix__matrix_multiply_grouped_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16 = nn_khronos_opencl1_base__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16 = nn_khronos_opencl1_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16 = nn_khronos_opencl1_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16 = nn_khronos_opencl1_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16 = nn_khronos_opencl1_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16 = nn_khronos_opencl1_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16 = nn_khronos_opencl1_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_int8_tq4 = nn_khronos_opencl1_base__expert__rows_sum_int8_tq4;
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16        = nn_khronos_opencl1_base__vector__matrix_multiply_vector_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16 = nn_khronos_opencl1_base__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16;
    nn->nn__matrix__attention_kimi_delta_step_decayed     = nn_khronos_opencl1_base__matrix__attention_kimi_delta_step_decayed;
    nn->nn__vector__attention_absorb      = nn_khronos_opencl1_base__vector__attention_absorb;
    nn->nn__matrix__attention_absorb = nn_khronos_opencl1_base__matrix__attention_absorb;
    nn->nn__vector__attention_expand      = nn_khronos_opencl1_base__vector__attention_expand;
    nn->nn__matrix__attention_expand = nn_khronos_opencl1_base__matrix__attention_expand;
    nn->nn__vector__attention_index_scores          = nn_khronos_opencl1_base__vector__attention_index_scores;
    nn->nn__matrix__attention_index_scores     = nn_khronos_opencl1_base__matrix__attention_index_scores;
    nn->nn__matrix__attention_index_gather     = nn_khronos_opencl1_base__matrix__attention_index_gather;
    nn->nn__convolution__step_rows     = nn_khronos_opencl1_base__convolution__step_rows;
    nn->nn__matrix__attention_mix    = nn_khronos_opencl1_base__matrix__attention_mix;
}

#endif /* SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_DOORS_CUH */
