#ifndef SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_KERNELS_CUH
#define SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_KERNELS_CUH
/* ══ THE OVERRIDES' KERNELS — khronos_opencl1_base ════════════════════════════════════════════════════════════════════
 * The card side of the doors this family runs faster than nn's generic body (▶ doors.cuh beside this). They are written in
 * nn's card dialect, against nn's helpers and the family's lane functions only — no shuffles, which OpenCL C 1.2 does not
 * have, and no block-shared memory but the folds' — and `scripts/opencl1_kernel_source.py` reads this file after nn's card
 * side, works out every pointer's space as it does nn's, and writes a `__kernel` for each row of
 * `KHRONOS_OPENCL1_BASE__OVERRIDE_ROWS`, called `<row>__kernel`, which the doors launch by name. Nothing here is compiled
 * into the family's binary.
 * ⭐ THE GEMVS AND THE ROTATION (NN-96) ARE NOT nn's BYTES: their products are nn's, added in an order of the family's own —
 *   a run of 16 lanes a row, folded together (`lanes_sum_each`); the butterfly (`lanes_hadamard`) — within the bench's
 *   bound of nn's host body, as `nvidia_cuda12`'s and `amd_rocm6_wave64`'s are. The two-input gemv runs the one-input
 *   kernel an input at a time, so its answers are the one-input door's bytes.
 * ⭐ EVERY OTHER OUTPUT IS nn's TO THE BIT: the same products added in the same order as nn's card body, and every sum
 *   across a block nn's fold of it over the same lanes (or over the lanes nn's door gives with the rest zeros, which the fold
 *   adds first, at its widest span). What is the family's own is what a lane keeps between rows and how many outputs a block
 *   makes:
 *   · KDA's steps — a lane's column of the state in its private memory for every row, read and written once a call
 *   · MLA's absorb — a weight loaded once for `R` rows on an integrated GPU, a row a work item on a discrete card
 *   · MLA's expand — a run of 32 lanes an output, its weights loaded once for `R` rows, nn's fold's first steps in a lane
 *   · the norm of a row of halves — a lane's sixteen reads in flight
 *   · the indexer's pool scores — a block `G` pools of a row
 *   · the mix over rows of their own — a value loaded once for `Q` heads
 *   · KDA's step a row — a lane's column in its private memory between the step's two passes
 *   · a site's map's logits — a lane's sixteen reads in flight; its `pre` — the mix in the first lane's registers
 *   · a one-query attention's grouped scores — a tile of one, two or four positions an item, not eight
 *   · DeepSeek's map's logits and norm over floats — a lane's sixteen reads in flight; its router — each score made once
 *   · a sampler's top `k` — a bar first, then nn's rounds over the values that reach it alone
 * ⛳ TWO SHAPES, AN INTEGRATED GPU'S AND A DISCRETE CARD'S: an integrated GPU shares the host's memory and its bandwidth,
 *   so each load serves twice as many outputs there (`G`, `Q` 16 against 8; the expand's rows 32 against 16; the
 *   absorb's 16 rows against one) — fewer
 *   loads for fewer, wider work items. The doors choose by the device (▶ doors.cuh). `REASONED` from that premise; tested
 *   on the RTX 5060 Ti through NVIDIA's OpenCL, each shape forced, never on an integrated GPU. */

/* ⭐ KDA's STEPS OVER A PROMPT'S ROWS AT A HEAD OF 128 — nn's `nn__matrix__attention_kimi_delta_step_decayed`, a block a head and a lane a column. */
static __device__ inline void khronos_opencl1_base__zzprivate_kda_steps(float* state, const uint16_t* convolved, const float* eg, const uint16_t* b,
                                                                        const uint16_t* gate, const uint16_t* weight, uint16_t* out, uint64_t heads,
                                                                        float epsilon, uint64_t rows, unsigned int* overflowed) {
    const uint64_t D = 128u, j = nn__silicon__lane(), width = heads * D;
    const uint16_t* qs = convolved;
    const uint16_t* ks = convolved + rows * width;
    const uint16_t* vs = convolved + 2u * rows * width;
    for (uint64_t h = nn__silicon__block(); h < heads; h += nn__silicon__blocks()) {
        float* Sh = state + h * D * D;
        float col[128];
        for (uint64_t i = 0u; i < D; ++i) col[i] = Sh[i * D + j];
        for (uint64_t t = 0u; t < rows; ++t) {
            const uint64_t r = t * width + h * D;
            const uint16_t* q = qs + r;
            const uint16_t* k = ks + r;
            const float* e = eg + r;
            const float beta = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(b[t * heads + h])));
            const float qi = nn__silicon__half_to_float(q[j]), ki = nn__silicon__half_to_float(k[j]);
            float qq = 0.0f, kk = 0.0f;
            qq += qi * qi;
            kk += ki * ki;
            const float inv_q = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(qq) + 1e-6f) / nn__silicon__sqrtf((float)D);
            const float inv_k = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(kk) + 1e-6f);
            float kv = 0.0f;
            for (uint64_t i = 0u; i < D; ++i) {
                col[i] *= e[i];
                kv += col[i] * nn__silicon__half_to_float(k[i]) * inv_k;
            }
            const float delta = (nn__silicon__half_to_float(vs[r + j]) - kv) * beta;
            float o = 0.0f;
            for (uint64_t i = 0u; i < D; ++i) {
                const float s = col[i] + nn__silicon__half_to_float(k[i]) * inv_k * delta;
                col[i] = s;
                o += s * nn__silicon__half_to_float(q[i]);
            }
            const float oj = nn__silicon__half_to_float(nn_base__half__from_float(o * inv_q, overflowed));   /* rounded, as nn's readout is */
            float oo = 0.0f;
            oo += oj * oj;
            const float scale = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(oo) / (float)D + epsilon);
            const float gz = nn__silicon__half_to_float(gate[r + j]);
            out[r + j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(weight[j]) / (1.0f + nn__silicon__expf(-gz)), overflowed);
        }
        for (uint64_t i = 0u; i < D; ++i) Sh[i * D + j] = col[i];
    }
}

/* ⭐ MLA's ABSORB — nn's `absorb` and `absorb_rows`: an item a head's `lanes` columns over `R` rows, a lane a column, its sums
 *   `Σᵢ W[i][c] · q[i]`, `i` rising, as nn's lane adds them. */
static __device__ inline void khronos_opencl1_base__zzprivate_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads,
                                                                     uint64_t nope, uint64_t latent, uint64_t stride, float scale,
                                                                     uint64_t rows, unsigned int* overflowed, const uint64_t R) {
    const uint64_t n = nn__silicon__lanes(), cgroups = (latent + n - 1u) / n, hc_all = heads * cgroups;
    const uint64_t items = hc_all * ((rows + R - 1u) / R);
    for (uint64_t x = nn__silicon__block(); x < items; x += nn__silicon__blocks()) {
        const uint64_t hc = x % hc_all, t0 = (x / hc_all) * R, h = hc / cgroups, c = (hc % cgroups) * n + nn__silicon__lane();
        if (c >= latent) continue;
        const uint16_t* w = weights + h * stride * latent + c;
        float sum[16];
        for (uint64_t r = 0u; r < R; ++r) sum[r] = 0.0f;
        for (uint64_t i = 0u; i < nope; ++i) {
            const float wf = nn__silicon__half_to_float(w[i * latent]);
            for (uint64_t r = 0u; r < R; ++r)
                if (t0 + r < rows) sum[r] += wf * nn__silicon__half_to_float(query[(t0 + r) * heads * nope + h * nope + i]);
        }
        for (uint64_t r = 0u; r < R; ++r)
            if (t0 + r < rows) out[(t0 + r) * heads * latent + h * latent + c] = nn_base__half__from_float(sum[r] * scale, overflowed);
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_absorb16(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads,
                                                                       uint64_t nope, uint64_t latent, uint64_t stride, float scale,
                                                                       uint64_t rows, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_absorb(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed, 16u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_absorb1(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads,
                                                                      uint64_t nope, uint64_t latent, uint64_t stride, float scale,
                                                                      uint64_t rows, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_absorb(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed, 1u);
}

/* ⭐ MLA's EXPAND OVER A LATENT OF AT MOST 512 — nn's `expand` and `expand_rows`: an output nn's fold over 256 lanes of lane
 *   `L`'s part over its columns `L` and `L + 256`. Here a run of 32 lanes makes an output, eight a block, its weights loaded
 *   once for `R` rows: lane `m` of a run makes the parts of nn's lanes `m + 32·q` (`q` below eight) and adds them as the fold's
 *   first three steps add them (lane `i` and lane `i + 128`, then `+ 64`, then `+ 32`), and the run's fold (`lanes_sum_each`)
 *   is the fold's last five steps over the same lanes — the same additions in the same order, so nn's bits, with five of the
 *   block's waits a row for eight outputs where folding each over the block is eight. */
static __device__ inline void khronos_opencl1_base__zzprivate_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads,
                                                                     uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset,
                                                                     uint64_t rows, unsigned int* overflowed, const uint64_t R) {
    const uint64_t J = 8u, RUN = 32u, l = nn__silicon__lane(), m = l % RUN, jr = l / RUN;
    const uint64_t per = width / J, outs = heads * per, items = outs * ((rows + R - 1u) / R);
    for (uint64_t x = nn__silicon__block(); x < items; x += nn__silicon__blocks()) {
        const uint64_t hj = x % outs, t0 = (x / outs) * R, h = hj / per, j = (hj % per) * J + jr;
        const uint16_t* row = weights + (h * stride + offset + j) * latent;
        float wv[16];                                       /* nn's lane `m + 32·q`'s two columns at `2q`, `2q + 1` */
        for (uint64_t q = 0u; q < 8u; ++q)
            for (uint64_t c = 0u; c < 2u; ++c) {
                const uint64_t col = m + RUN * q + 256u * c;
                wv[2u * q + c] = col < latent ? nn__silicon__half_to_float(row[col]) : 0.0f;
            }
        for (uint64_t r = 0u; r < R && t0 + r < rows; ++r) {
            const uint16_t* xr = o + (t0 + r) * heads * latent + h * latent;
            float p[8];
            for (uint64_t q = 0u; q < 8u; ++q) {
                float part = 0.0f;
                for (uint64_t c = 0u; c < 2u; ++c) {
                    const uint64_t col = m + RUN * q + 256u * c;
                    if (col < latent) part += wv[2u * q + c] * nn__silicon__half_to_float(xr[col]);
                }
                p[q] = part;
            }
            const float a0 = p[0] + p[4], a1 = p[1] + p[5], a2 = p[2] + p[6], a3 = p[3] + p[7];
            const float sum = khronos_opencl1_base__zzpackage_lanes_sum_each((a0 + a2) + (a1 + a3), (uint32_t)RUN);
            if (m == 0u) out[(t0 + r) * heads * width + h * width + j] = nn_base__half__from_float(sum, overflowed);
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_expand16(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads,
                                                                       uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset,
                                                                       uint64_t rows, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_expand(out, o, weights, heads, width, latent, stride, offset, rows, overflowed, 16u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_expand32(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads,
                                                                       uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset,
                                                                       uint64_t rows, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_expand(out, o, weights, heads, width, latent, stride, offset, rows, overflowed, 32u);
}

/* ⭐ THE INDEXER's POOL SCORES — nn's `nn__vector__attention_index_scores` and `nn__matrix__attention_index_scores`: a block of 64 lanes `G` pools of a row, lane `h` a
 *   head's chain of products over each as nn's lane makes it, and each pool's 64 parts folded as nn folds them. Row `u` is
 *   position `len0 + u − 1`, scoring its `(len0 + u) / kpool` finished pools; the one-row door is one row at `kpool` 1. */
static __device__ inline void khronos_opencl1_base__zzprivate_index_scores(float* scores, uint64_t scores_row, const uint16_t* query,
                                                                           const uint16_t* weight, const uint16_t* pooled, uint64_t heads,
                                                                           uint64_t dim, uint64_t len0, uint64_t kpool, uint64_t rows,
                                                                           float scale, const uint64_t G) {
    const uint64_t h = nn__silicon__lane(), most = (len0 + rows - 1u) / kpool, groups = (most + G - 1u) / G;
    const float per_head = 1.0f / nn__silicon__sqrtf((float)heads);
    for (uint64_t x = nn__silicon__block(); x < rows * groups; x += nn__silicon__blocks()) {
        const uint64_t u = x / groups, base = (x - u * groups) * G, pools = (len0 + u) / kpool;
        if (base >= pools) continue;                                     /* the same for every lane of the block */
        const uint16_t* qh = query + u * heads * dim + h * dim;
        const float wh = h < heads ? nn__silicon__half_to_float(weight[u * heads + h]) : 0.0f;
        float parts[16];
        for (uint64_t i = 0u; i < G; ++i) {
            const uint64_t p = base + i;
            float part = 0.0f;
            if (h < heads && p < pools) {
                float dot = 0.0f;
                for (uint64_t c = 0u; c < dim; ++c)
                    dot += nn__silicon__half_to_float(qh[c]) * nn__silicon__half_to_float(pooled[p * dim + c]);
                dot *= scale;
                part += (dot > 0.0f ? dot : 0.0f) * wh * per_head;
            }
            parts[i] = part;
        }
        nn__silicon__lanes_sums(parts, (uint32_t)G);
        if (h == 0u)
            for (uint64_t i = 0u; i < G; ++i)
                if (base + i < pools) scores[u * scores_row + base + i] = parts[i];
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_index_scores8(float* scores, uint64_t scores_row, const uint16_t* query,
                                                                            const uint16_t* weight, const uint16_t* pooled, uint64_t heads,
                                                                            uint64_t dim, uint64_t len0, uint64_t kpool, uint64_t rows,
                                                                            float scale) {
    khronos_opencl1_base__zzprivate_index_scores(scores, scores_row, query, weight, pooled, heads, dim, len0, kpool, rows, scale, 8u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_index_scores16(float* scores, uint64_t scores_row, const uint16_t* query,
                                                                             const uint16_t* weight, const uint16_t* pooled, uint64_t heads,
                                                                             uint64_t dim, uint64_t len0, uint64_t kpool, uint64_t rows,
                                                                             float scale) {
    khronos_opencl1_base__zzprivate_index_scores(scores, scores_row, query, weight, pooled, heads, dim, len0, kpool, rows, scale, 16u);
}

/* ⭐ THE CHOSEN ROWS GATHERED, A BLOCK A POSITION — nn's `nn__matrix__attention_index_gather` (a sparse attention's keys and values,
 *   Flash-Next's and GLM 5.3 Flash's): row `u`'s `counts[u]` positions at `index + u·index_row`, each `row` halves of `src`,
 *   into `out + u·out_row` one after another, nothing past a row's count written. nn's body walks every half of every row's
 *   `most` slots with a divide and a remainder each; here a block takes a slot, leaves at once past its row's count, and
 *   its lanes move the position's halves four bytes each — a copy, so the bytes are nn's. */
static __device__ inline void khronos_opencl1_base__zzprivate_gather_rows(uint16_t* out, uint64_t out_row, const uint16_t* source,
                                                                          const uint32_t* index, uint64_t index_row, const uint32_t* counts,
                                                                          uint64_t most, uint64_t row, uint64_t rows) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), pairs = row / 2u;
    for (uint64_t x = nn__silicon__block(); x < rows * most; x += nn__silicon__blocks()) {
        const uint64_t u = x / most, i = x - u * most;
        if (i >= (uint64_t)counts[u]) continue;                              /* the same for every lane of the block */
        const uint32_t* from = (const uint32_t*)(source + (uint64_t)index[u * index_row + i] * row);
        uint32_t* to = (uint32_t*)(out + u * out_row + i * row);
        for (uint64_t c = lane; c < pairs; c += lanes) to[c] = from[c];
    }
}

/* ⭐ A SHORT CAUSAL CONVOLUTION OVER A CHUNK, EVERY POSITION AT ONCE — nn's `nn__convolution__step_rows`: position `p`'s history is
 *   only the inputs before it — the chunk's own `x + (p − lag)·width` from `p − lag` ≥ 0, the history's row `lag − p − 1`
 *   before that — so a block takes a position and its lanes the channels, each output summed as nn's body sums it (the
 *   first tap's product, each lag's in order, the input added, the scale, rounded once; the sum added to `add` and rounded
 *   once). nn's body gives a channel one lane that walks the chunk's positions in turn, sliding the history through memory
 *   at each. `history` then leaves the history as the `n` steps leave it, a lane a channel, the oldest row first. */
static __device__ inline void khronos_opencl1_base__zzprivate_convolution_steps(uint16_t* o, uint16_t* sum, const uint16_t* window,
                                                                                const uint16_t* weight, const uint16_t* made, const uint16_t* values,
                                                                                const uint16_t* add, uint64_t width, uint64_t count,
                                                                                uint64_t group, float scale, uint64_t length, uint64_t made_stride,
                                                                                unsigned int* overflowed) {
    for (uint64_t p = nn__silicon__block(); p < length; p += nn__silicon__blocks()) {
        const uint16_t* mp = made + (group != 0u ? p * made_stride : 0u);
        for (uint64_t c = nn__silicon__lane(); c < width; c += nn__silicon__lanes()) {
            const uint64_t at = p * width + c;
            const uint64_t run = group != 0u ? (uint64_t)((uint32_t)c / (uint32_t)group) * count : 0u;
            const float xc = nn__silicon__half_to_float(values[at]);
            float tap = nn__silicon__half_to_float(weight[c]);
            if (group != 0u) tap += nn__silicon__half_to_float(mp[run]);
            float total = tap * xc;
            for (uint64_t lag = 1u; lag < count; ++lag) {
                tap = nn__silicon__half_to_float(weight[lag * width + c]);
                if (group != 0u) tap += nn__silicon__half_to_float(mp[run + lag]);
                const uint16_t back = p >= lag ? values[at - lag * width] : window[(lag - p - 1u) * width + c];
                total += tap * nn__silicon__half_to_float(back);
            }
            const uint16_t out = nn_base__half__from_float((total + xc) * scale, overflowed);
            o[at] = out;
            if (sum != 0) {
                if (add != 0) sum[at] = nn_base__half__from_float(nn__silicon__half_to_float(add[at]) + nn__silicon__half_to_float(out), overflowed);
                else sum[at] = out;
            }
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_convolution_history(uint16_t* window, const uint16_t* values, uint64_t width,
                                                                                  uint64_t count, uint64_t length) {
    for (uint64_t c = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); c < width;
         c += nn__silicon__blocks() * nn__silicon__lanes()) {
        for (uint64_t k = count - 1u; k-- > 0u;)                             /* the oldest row first: it reads a row nearer the top */
            window[k * width + c] = k < length ? values[(length - 1u - k) * width + c] : window[(k - length) * width + c];
    }
}

/* ⭐ THE MIX FOR `rows` QUERIES, EACH OVER VALUES OF ITS OWN — nn's `mix_rows`: an item `Q` of a row's query heads of one kv
 *   head by the block's `lanes` columns, a lane a column, each sum over the row's positions in order as nn's lane adds it. */
static __device__ inline void khronos_opencl1_base__zzprivate_mix_rows(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row,
                                                                       const uint16_t* vector, uint64_t v_row, const uint32_t* lens, uint64_t query_heads,
                                                                       uint64_t key_value_heads, uint64_t head_dimension, uint64_t rows, unsigned int* overflowed,
                                                                       const uint64_t Q) {
    const uint64_t n = nn__silicon__lanes(), group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    const uint64_t q_tiles = (group + Q - 1u) / Q, e_tiles = (head_dimension + n - 1u) / n, per = key_value_heads * q_tiles * e_tiles;
    for (uint64_t b = nn__silicon__block(); b < rows * per; b += nn__silicon__blocks()) {
        const uint64_t u = b / per, rest = b - u * per, et = rest % e_tiles, qt = (rest / e_tiles) % q_tiles, g = rest / (e_tiles * q_tiles);
        const uint64_t length = (uint64_t)lens[u], e = et * n + nn__silicon__lane(), h0 = g * group + qt * Q;
        const uint64_t qn = group - qt * Q < Q ? group - qt * Q : Q;
        if (e >= head_dimension) continue;
        const float* pu = scores + u * p_row;
        const uint16_t* vg = vector + u * v_row + g * head_dimension + e;
        float sum[16], part[16];                               /* in nn's chunks: a chunk's multiply-adds, then the chunks' sums in order */
        for (uint64_t a = 0u; a < Q; ++a) { sum[a] = 0.0f; part[a] = 0.0f; }
        for (uint64_t t = 0u; t < length; ++t) {
            const float vf = nn__silicon__half_to_float(vg[t * row]);
            for (uint64_t a = 0u; a < Q; ++a)
                if (a < qn) part[a] = nn_base__float__multiply_add(pu[(h0 + a) * length + t], vf, part[a]);
            if ((t + 1u) % NN__ATTENTION__SUM_CHUNK == 0u || t + 1u == length)
                for (uint64_t a = 0u; a < Q; ++a) { sum[a] = nn_base__attention__sum_in_order(sum[a], t / NN__ATTENTION__SUM_CHUNK, part[a]); part[a] = 0.0f; }
        }
        for (uint64_t a = 0u; a < qn; ++a) out[u * o_row + (h0 + a) * head_dimension + e] = nn_base__half__from_float(sum[a], overflowed);
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_mix_rows8(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row,
                                                                        const uint16_t* vector, uint64_t v_row, const uint32_t* lens, uint64_t query_heads,
                                                                        uint64_t key_value_heads, uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_mix_rows(out, o_row, scores, p_row, vector, v_row, lens, query_heads, key_value_heads, head_dimension, rows, overflowed, 8u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_mix_rows16(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row,
                                                                         const uint16_t* vector, uint64_t v_row, const uint32_t* lens, uint64_t query_heads,
                                                                         uint64_t key_value_heads, uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_mix_rows(out, o_row, scores, p_row, vector, v_row, lens, query_heads, key_value_heads, head_dimension, rows, overflowed, 16u);
}

/* The kernels, a row each — the body a `__kernel` runs and its parameters, as nn's door rows give them: read by
 * `scripts/opencl1_kernel_source.py`, which names each kernel `<body>__kernel`. */
#define KHRONOS_OPENCL1_BASE__GEMV_RUN 16u
/* A run's part of one row of one matrix: its lanes' columns, sixteen bytes a step (▶ the gemv below). */
static __device__ inline float khronos_opencl1_base__zzprivate_gemv_part(const uint8_t* row, const uint16_t* values, uint64_t d, uint64_t row_bytes,
                                                                        uint64_t j, const float* levels) {
    const uint64_t W = KHRONOS_OPENCL1_BASE__GEMV_RUN;
    float part = 0.0f;
    for (uint64_t at = 16u * j; at < row_bytes; at += 16u * W) {
        const uint32_t* cw = (const uint32_t*)(row + at);
        const uint32_t* xw = (const uint32_t*)(values + at * 8u / d);
        if (d == 8u) {
            for (uint64_t q = 0u; q < 4u; ++q) {
                const uint32_t c = cw[q], a = xw[2u * q], b = xw[2u * q + 1u];
                part += khronos_opencl1_base__zzpackage_level8(levels, c & 0xFFu) * nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu));
                part += khronos_opencl1_base__zzpackage_level8(levels, (c >> 8) & 0xFFu) * nn__silicon__half_to_float((uint16_t)(a >> 16));
                part += khronos_opencl1_base__zzpackage_level8(levels, (c >> 16) & 0xFFu) * nn__silicon__half_to_float((uint16_t)(b & 0xFFFFu));
                part += khronos_opencl1_base__zzpackage_level8(levels, c >> 24) * nn__silicon__half_to_float((uint16_t)(b >> 16));
            }
        } else {
            for (uint64_t q = 0u; q < 4u; ++q) {
                const uint32_t c = cw[q];
                for (uint64_t e = 0u; e < 4u; ++e) {
                    const uint32_t a = xw[4u * q + e];
                    part += khronos_opencl1_base__zzpackage_level4(levels, ((c >> (8u * e)) & 0xFu)) * nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu));
                    part += khronos_opencl1_base__zzpackage_level4(levels, ((c >> (8u * e + 4u)) & 0xFu)) * nn__silicon__half_to_float((uint16_t)(a >> 16));
                }
            }
        }
    }
    return part;
}
/* ⭐ THE GEMV, A RUN OF LANES A ROW — nn's `nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16` (and the gemv, one group), at 4 and 8 bits. nn's body
 *   makes a block one row and folds its 256 lanes for it, eight barriers an output; here a block is sixteen runs of 16
 *   lanes, a run a row: a lane reads sixteen bytes of the row's codes a step, the run's reads one stretch of the row, `x`'s
 *   halves two to a word, and the run's sixteen parts are folded together — all the block's rows at once
 *   (`lanes_sum_each`). The levels come as floats from the card's memory (`levels`: the 8 bits' 256, then the 4 bits' 16),
 *   not from the program's constants, which the card serves one lane at a time when the lanes ask for different ones —
 *   or, where the family's build holds them (`levels_stage` at the start, then `level`: Intel's), from the block's shared
 *   memory, the same floats. The products are nn's; the order they are added in is not, so an answer is within the bench's bound of nn's, not its
 *   bytes. Rows a multiple of sixteen bytes, codes and `x` on sixteen (▶ the door's fit). */
static __device__ inline void khronos_opencl1_base__zzprivate_gemv(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                   const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzpackage_levels_stage(levels);
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__GEMV_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) units += (gate.rows[i] + runs - 1u) / runs;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        uint64_t i = 0u, first = 0u;
        while (u >= first + (gate.rows[i] + runs - 1u) / runs) { first += (gate.rows[i] + runs - 1u) / runs; ++i; }
        const uint64_t d = gate.d[i], r = (u - first) * runs + lane / W, row_bytes = columns * d / 8u;
        const float part = r < gate.rows[i] ? khronos_opencl1_base__zzprivate_gemv_part((const uint8_t*)(uintptr_t)gate.codes[i] + r * row_bytes, values, d,
                                                                                    row_bytes, j, levels)
                                         : 0.0f;
        const float sum = khronos_opencl1_base__zzpackage_lanes_sum_each(part, (uint32_t)W);
        if (j == 0u && r < gate.rows[i]) {
            const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
            const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8)));
            out[gate.out_at[i] + r] = nn_base__half__from_float(sum * scale, overflowed);
        }
    }
}

/* ⭐ THE SAME, `R` ROWS A RUN — a lane reads `x`'s halves once for its `R` rows' codes, where a run a row reads them again
 *   for every row: `x` is four bytes for each byte of 4-bit codes, all through the cache. Each row's part is the one-row
 *   kernel's — the same products added in the same order by the same lane, folded by the same run — so the same bytes;
 *   the door chooses `R` by the matrices' rows (▶ doors.cuh). */
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_rows(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                        uint64_t columns, const float* levels, unsigned int* overflowed,
                                                                        const uint64_t R) {
    khronos_opencl1_base__zzpackage_levels_stage(levels);
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__GEMV_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t span = runs * R;
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) units += (gate.rows[i] + span - 1u) / span;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        uint64_t i = 0u, first = 0u;
        while (u >= first + (gate.rows[i] + span - 1u) / span) { first += (gate.rows[i] + span - 1u) / span; ++i; }
        const uint64_t d = gate.d[i], r0 = (u - first) * span + (lane / W) * R, row_bytes = columns * d / 8u, rows = gate.rows[i];
        const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[i] + r0 * row_bytes;
        float part[4];
        for (uint64_t k = 0u; k < R; ++k) part[k] = 0.0f;
        for (uint64_t at = 16u * j; at < row_bytes; at += 16u * W) {
            const uint32_t* xw = (const uint32_t*)(values + at * 8u / d);
            uint32_t cw[4][4];
            for (uint64_t k = 0u; k < R; ++k)
                for (uint64_t q = 0u; q < 4u; ++q) cw[k][q] = r0 + k < rows ? ((const uint32_t*)(codes + k * row_bytes + at))[q] : 0u;
            if (d == 8u) {
                for (uint64_t q = 0u; q < 4u; ++q) {
                    const uint32_t a = xw[2u * q], b = xw[2u * q + 1u];
                    const float x0 = nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), x1 = nn__silicon__half_to_float((uint16_t)(a >> 16));
                    const float x2 = nn__silicon__half_to_float((uint16_t)(b & 0xFFFFu)), x3 = nn__silicon__half_to_float((uint16_t)(b >> 16));
                    for (uint64_t k = 0u; k < R; ++k) {
                        const uint32_t c = cw[k][q];
                        part[k] += khronos_opencl1_base__zzpackage_level8(levels, c & 0xFFu) * x0;
                        part[k] += khronos_opencl1_base__zzpackage_level8(levels, (c >> 8) & 0xFFu) * x1;
                        part[k] += khronos_opencl1_base__zzpackage_level8(levels, (c >> 16) & 0xFFu) * x2;
                        part[k] += khronos_opencl1_base__zzpackage_level8(levels, c >> 24) * x3;
                    }
                }
            } else {
                for (uint64_t q = 0u; q < 4u; ++q)
                    for (uint64_t e = 0u; e < 4u; ++e) {
                        const uint32_t a = xw[4u * q + e];
                        const float x0 = nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), x1 = nn__silicon__half_to_float((uint16_t)(a >> 16));
                        for (uint64_t k = 0u; k < R; ++k) {
                            const uint32_t c = cw[k][q];
                            part[k] += khronos_opencl1_base__zzpackage_level4(levels, ((c >> (8u * e)) & 0xFu)) * x0;
                            part[k] += khronos_opencl1_base__zzpackage_level4(levels, ((c >> (8u * e + 4u)) & 0xFu)) * x1;
                        }
                    }
            }
        }
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            const float sum = khronos_opencl1_base__zzpackage_lanes_sum_each(r < rows ? part[k] : 0.0f, (uint32_t)W);
            if (j == 0u && r < rows) {
                const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
                const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8)));
                out[gate.out_at[i] + r] = nn_base__half__from_float(sum * scale, overflowed);
            }
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv2(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                    const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_rows(out, gate, values, columns, levels, overflowed, 2u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv4(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                    const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_rows(out, gate, values, columns, levels, overflowed, 4u);
}

/* ⭐ AND THE WEIGHTED SUM ONTO THE RESIDUAL — nn's `nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16`: a run a row, every matrix's part of it at
 *   that row (`x_i` at `x + i·cols`), scaled and weighted in the run's lanes, folded once. `residual` may be `out`: a row's
 *   one writer reads its element first. */
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                                       const uint16_t* residual, uint64_t rows, uint64_t columns,
                                                                       const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzpackage_levels_stage(levels);
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__GEMV_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t units = (rows + runs - 1u) / runs;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        const uint64_t r = u * runs + lane / W;
        float part = 0.0f;
        if (r < rows)
            for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
                const uint64_t d = gate.d[i], row_bytes = columns * d / 8u;
                const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
                const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8)));
                part += khronos_opencl1_base__zzprivate_gemv_part((const uint8_t*)(uintptr_t)gate.codes[i] + r * row_bytes, values + i * columns, d, row_bytes,
                                                                  j, levels)
                      * scale * nn__silicon__half_to_float(weight[gate.out_at[i]]);
            }
        const float sum = khronos_opencl1_base__zzpackage_lanes_sum_each(part, (uint32_t)W);
        if (j == 0u && r < rows) out[r] = nn_base__half__from_float(nn__silicon__half_to_float(residual[r]) + sum, overflowed);
    }
}

/* ⭐ AND THE WEIGHTED SUM, `R` ROWS A RUN — as the gemv's rows above: a lane reads each matrix's `x_i` once for its `R` rows'
 *   codes. Each row's part is the one-row kernel's — every matrix's part at that row made in the same order, scaled and
 *   weighted and added in the matrices' order, folded by the same run — so the same bytes; `residual` may be `out`, each
 *   row's one writer reading its element first. */
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum_rows(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                            const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                            uint64_t columns, const float* levels, unsigned int* overflowed,
                                                                            const uint64_t R) {
    khronos_opencl1_base__zzpackage_levels_stage(levels);
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__GEMV_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t span = runs * R, units = (rows + span - 1u) / span;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        const uint64_t r0 = u * span + (lane / W) * R;
        float part[4];
        for (uint64_t k = 0u; k < R; ++k) part[k] = 0.0f;
        for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
            const uint64_t d = gate.d[i], row_bytes = columns * d / 8u;
            const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[i] + r0 * row_bytes;
            const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
            const float wi = nn__silicon__half_to_float(weight[gate.out_at[i]]);
            float p[4];
            for (uint64_t k = 0u; k < R; ++k) p[k] = 0.0f;
            for (uint64_t at = 16u * j; at < row_bytes; at += 16u * W) {
                const uint32_t* xw = (const uint32_t*)(values + i * columns + at * 8u / d);
                uint32_t cw[4][4];
                for (uint64_t k = 0u; k < R; ++k)
                    for (uint64_t q = 0u; q < 4u; ++q) cw[k][q] = r0 + k < rows ? ((const uint32_t*)(codes + k * row_bytes + at))[q] : 0u;
                if (d == 8u) {
                    for (uint64_t q = 0u; q < 4u; ++q) {
                        const uint32_t a = xw[2u * q], b = xw[2u * q + 1u];
                        const float x0 = nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), x1 = nn__silicon__half_to_float((uint16_t)(a >> 16));
                        const float x2 = nn__silicon__half_to_float((uint16_t)(b & 0xFFFFu)), x3 = nn__silicon__half_to_float((uint16_t)(b >> 16));
                        for (uint64_t k = 0u; k < R; ++k) {
                            const uint32_t c = cw[k][q];
                            p[k] += khronos_opencl1_base__zzpackage_level8(levels, c & 0xFFu) * x0;
                            p[k] += khronos_opencl1_base__zzpackage_level8(levels, (c >> 8) & 0xFFu) * x1;
                            p[k] += khronos_opencl1_base__zzpackage_level8(levels, (c >> 16) & 0xFFu) * x2;
                            p[k] += khronos_opencl1_base__zzpackage_level8(levels, c >> 24) * x3;
                        }
                    }
                } else {
                    for (uint64_t q = 0u; q < 4u; ++q)
                        for (uint64_t e = 0u; e < 4u; ++e) {
                            const uint32_t a = xw[4u * q + e];
                            const float x0 = nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), x1 = nn__silicon__half_to_float((uint16_t)(a >> 16));
                            for (uint64_t k = 0u; k < R; ++k) {
                                const uint32_t c = cw[k][q];
                                p[k] += khronos_opencl1_base__zzpackage_level4(levels, ((c >> (8u * e)) & 0xFu)) * x0;
                                p[k] += khronos_opencl1_base__zzpackage_level4(levels, ((c >> (8u * e + 4u)) & 0xFu)) * x1;
                            }
                        }
                }
            }
            for (uint64_t k = 0u; k < R; ++k) {
                const uint64_t r = r0 + k;
                if (r < rows) {
                    const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8)));
                    part[k] += p[k] * scale * wi;
                }
            }
        }
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            const float sum = khronos_opencl1_base__zzpackage_lanes_sum_each(r < rows ? part[k] : 0.0f, (uint32_t)W);
            if (j == 0u && r < rows) out[r] = nn_base__half__from_float(nn__silicon__half_to_float(residual[r]) + sum, overflowed);
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum2(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                                        const uint16_t* residual, uint64_t rows, uint64_t columns,
                                                                        const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_sum_rows(out, gate, values, weight, residual, rows, columns, levels, overflowed, 2u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum4(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                                        const uint16_t* residual, uint64_t rows, uint64_t columns,
                                                                        const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_sum_rows(out, gate, values, weight, residual, rows, columns, levels, overflowed, 4u);
}

/* ⭐ THE SAME PRODUCTS READ NARROW — where a family defines `KHRONOS_OPENCL1_BASE__GEMV_NARROW` (Intel's, ▶ doors.cuh): the
 *   gemv and the weighted sum above, a run of sixteen lanes `R` rows, but a lane reads eight bytes of a row a step, so the
 *   run's sixteen read 128 contiguous bytes, and the halves of `x` they need are each lane's own 32 (4 bits) or 16 (8 bits)
 *   beside its neighbours'. Intel's compiler loads the wide reading's sixteen bytes a lane, and its 64 of `x`, four bytes
 *   at a time, every load's lanes on as many cache lines. `MEASURED` on a Rocket Lake's UHD P750
 *   (measurements/2026-11-25_nn214_intel_opencl_phoenixnap.md, `gemv_layout.py`: eight experts' gate and up, 4 bits, four
 *   rows a run): 18.7 GB/s of codes read wide, 33.1 narrow; the family's kernels (`family_gemv.py`), 1459 us wide, 1179
 *   narrow, then 984 a run of eight with no branch around a load, 865 the 4 bits' levels at the start of shared memory.
 *   Each row's part is the same at every `R` — the same products added in the same order by the same lane, folded by the
 *   same run — so the same bytes; not the wide reading's. */
#define KHRONOS_OPENCL1_BASE__NARROW_BYTES 8u
/* ⭐ A RUN EIGHT LANES, eight bytes each a step: 64 contiguous bytes of a row, a cache line, and twice the steps a block's
 *   rows take of a run of sixteen — what a block does once for its rows (its matrix found, its folds, its scales) spread
 *   over twice the reading. `MEASURED` (the record above, `family_gemv.py`, the experts' gate and up): 1070 us at sixteen,
 *   984 at eight. */
#define KHRONOS_OPENCL1_BASE__NARROW_RUN 8u
/* `part[k]` gains row `r0 + k`'s products for `k` below `R`: the stretches of eight bytes of the lane at `j` in its run,
 * `codes` the matrix's first byte. A row at or past `rows` reads the matrix's last row instead, its part the caller's to
 * drop: every lane loads, with no branch around a load. */
static __device__ inline void khronos_opencl1_base__zzprivate_narrow(float* part, const uint8_t* codes, const uint16_t* values, uint64_t d,
                                                                    uint64_t row_bytes, uint64_t r0, uint64_t rows, uint64_t j,
                                                                    const float* levels, const uint64_t R) {
    const uint32_t end = (uint32_t)row_bytes, step = KHRONOS_OPENCL1_BASE__NARROW_BYTES * KHRONOS_OPENCL1_BASE__NARROW_RUN;
    uint64_t row_at[4];
    for (uint32_t k = 0u; k < (uint32_t)R; ++k) row_at[k] = (r0 + k < rows ? r0 + k : rows - 1u) * row_bytes;
    for (uint32_t at = KHRONOS_OPENCL1_BASE__NARROW_BYTES * (uint32_t)j; at < end; at += step) {
        uint32_t cw[4][2];
        for (uint32_t k = 0u; k < (uint32_t)R; ++k)
            for (uint32_t h = 0u; h < 2u; ++h) cw[k][h] = ((const uint32_t*)(codes + row_at[k] + at))[h];
        if (d == 8u) {
            const uint32_t* xw = (const uint32_t*)(values + at);
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t a = xw[2u * h], b = xw[2u * h + 1u];
                const float x0 = nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), x1 = nn__silicon__half_to_float((uint16_t)(a >> 16));
                const float x2 = nn__silicon__half_to_float((uint16_t)(b & 0xFFFFu)), x3 = nn__silicon__half_to_float((uint16_t)(b >> 16));
                for (uint32_t k = 0u; k < (uint32_t)R; ++k) {
                    const uint32_t c = cw[k][h];
                    part[k] += khronos_opencl1_base__zzpackage_level8(levels, c & 0xFFu) * x0;
                    part[k] += khronos_opencl1_base__zzpackage_level8(levels, (c >> 8) & 0xFFu) * x1;
                    part[k] += khronos_opencl1_base__zzpackage_level8(levels, (c >> 16) & 0xFFu) * x2;
                    part[k] += khronos_opencl1_base__zzpackage_level8(levels, c >> 24) * x3;
                }
            }
        } else {
            const uint32_t* xw = (const uint32_t*)(values + 2u * at);
            for (uint32_t h = 0u; h < 2u; ++h)
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint32_t a = xw[4u * h + e];
                    const float x0 = nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), x1 = nn__silicon__half_to_float((uint16_t)(a >> 16));
                    for (uint32_t k = 0u; k < (uint32_t)R; ++k) {
                        const uint32_t c = cw[k][h];
                        part[k] += khronos_opencl1_base__zzpackage_level4(levels, ((c >> (8u * e)) & 0xFu)) * x0;
                        part[k] += khronos_opencl1_base__zzpackage_level4(levels, ((c >> (8u * e + 4u)) & 0xFu)) * x1;
                    }
                }
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_narrow_rows(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                               uint64_t columns, const float* levels, unsigned int* overflowed,
                                                                               const uint64_t R) {
    khronos_opencl1_base__zzpackage_levels_stage(levels);
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__NARROW_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t span = runs * R;
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) units += (gate.rows[i] + span - 1u) / span;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        uint64_t i = 0u, first = 0u;
        while (u >= first + (gate.rows[i] + span - 1u) / span) { first += (gate.rows[i] + span - 1u) / span; ++i; }
        const uint64_t d = gate.d[i], r0 = (u - first) * span + (lane / W) * R, row_bytes = columns * d / 8u, rows = gate.rows[i];
        float part[4];
        for (uint64_t k = 0u; k < R; ++k) part[k] = 0.0f;
        khronos_opencl1_base__zzprivate_narrow(part, (const uint8_t*)(uintptr_t)gate.codes[i], values, d, row_bytes, r0, rows, j,
                                               levels, R);
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            const float sum = khronos_opencl1_base__zzpackage_lanes_sum_each(r < rows ? part[k] : 0.0f, (uint32_t)W);
            if (j == 0u && r < rows) {
                const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
                const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8)));
                out[gate.out_at[i] + r] = nn_base__half__from_float(sum * scale, overflowed);
            }
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                          uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_narrow_rows(out, gate, values, columns, levels, overflowed, 1u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv2_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                           uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_narrow_rows(out, gate, values, columns, levels, overflowed, 2u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv4_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                           uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_narrow_rows(out, gate, values, columns, levels, overflowed, 4u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum_narrow_rows(uint16_t* out, nn__matrix_groups gate,
                                                                                   const uint16_t* values, const uint16_t* weight,
                                                                                   const uint16_t* residual, uint64_t rows,
                                                                                   uint64_t columns, const float* levels,
                                                                                   unsigned int* overflowed, const uint64_t R) {
    khronos_opencl1_base__zzpackage_levels_stage(levels);
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__NARROW_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t span = runs * R, units = (rows + span - 1u) / span;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        const uint64_t r0 = u * span + (lane / W) * R;
        float part[4];
        for (uint64_t k = 0u; k < R; ++k) part[k] = 0.0f;
        for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
            const uint64_t d = gate.d[i], row_bytes = columns * d / 8u;
            const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
            const float wi = nn__silicon__half_to_float(weight[gate.out_at[i]]);
            float p[4];
            for (uint64_t k = 0u; k < R; ++k) p[k] = 0.0f;
            khronos_opencl1_base__zzprivate_narrow(p, (const uint8_t*)(uintptr_t)gate.codes[i], values + i * columns, d, row_bytes, r0,
                                                   rows, j, levels, R);
            for (uint64_t k = 0u; k < R; ++k) {
                const uint64_t r = r0 + k;
                if (r < rows) {
                    const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8)));
                    part[k] += p[k] * scale * wi;
                }
            }
        }
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            const float sum = khronos_opencl1_base__zzpackage_lanes_sum_each(r < rows ? part[k] : 0.0f, (uint32_t)W);
            if (j == 0u && r < rows) out[r] = nn_base__half__from_float(nn__silicon__half_to_float(residual[r]) + sum, overflowed);
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                              const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                              uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_sum_narrow_rows(out, gate, values, weight, residual, rows, columns, levels, overflowed, 1u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum2_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                               const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                               uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_sum_narrow_rows(out, gate, values, weight, residual, rows, columns, levels, overflowed, 2u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum4_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                               const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                               uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_sum_narrow_rows(out, gate, values, weight, residual, rows, columns, levels, overflowed, 4u);
}

/* ⭐ THE HADAMARD ROTATION AS THE BUTTERFLY — nn's `nn__vector__hadamard_rotate`, `out = H·(s ⊙ in) / √b` over each block of the ladder
 *   (the 512s, then a 256, then a 128), a block of 256 lanes a block of the ladder: the butterfly's stages through the fold's
 *   scratch (`lanes_hadamard`), a 512's first stage in the lane (its halves' sum and difference, each half then a 256's).
 *   nn's body applies each output's row of the matrix directly — `b` terms an output, a lane an output — which leaves the
 *   card waiting on the lanes' chains; the butterfly is `log b` stages. The terms are nn's, added in the butterfly's order,
 *   so an answer is within the bench's bound of nn's, not its bytes. `out` apart from `in`, 256 lanes (▶ the door's fit). */
static __device__ inline void khronos_opencl1_base__zzprivate_rotate(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t length,
                                                                     unsigned int* overflowed) {
    const uint64_t B = NN__HADAMARD__WHOLE_BELOW, whole = length < B ? 0u : (length / B) * B, rest = length - whole;
    const uint64_t blocks = whole / B + (whole != 0u && rest >= 256u ? 1u : 0u)
                          + (whole != 0u && rest - (rest >= 256u ? 256u : 0u) >= 128u ? 1u : 0u) + (whole == 0u ? 1u : 0u);
    const uint32_t l = (uint32_t)nn__silicon__lane();
    for (uint64_t k = nn__silicon__block(); k < blocks; k += nn__silicon__blocks()) {
        uint64_t a = k * B, b = B;
        if (whole == 0u) { a = 0u; b = length; }
        else if (a >= whole) {
            if (rest >= 256u && a == whole) b = 256u;
            else { a = whole + (rest >= 256u ? 256u : 0u); b = 128u; }
        }
        const float norm = 1.0f / nn__silicon__sqrtf((float)b);
        if (b == B) {
            const float lo = l < 256u ? nn__silicon__half_to_float(in[a + l]) * nn__silicon__half_to_float(sign[l]) : 0.0f;
            const float hi = l < 256u ? nn__silicon__half_to_float(in[a + 256u + l]) * nn__silicon__half_to_float(sign[256u + l]) : 0.0f;
            const float y0 = khronos_opencl1_base__zzpackage_lanes_hadamard(lo + hi, 256u), y1 = khronos_opencl1_base__zzpackage_lanes_hadamard(lo - hi, 256u);
            if (l < 256u) {
                out[a + l] = nn_base__half__from_float(y0 * norm, overflowed);
                out[a + 256u + l] = nn_base__half__from_float(y1 * norm, overflowed);
            }
        } else {
            const float v = l < b ? nn__silicon__half_to_float(in[a + l]) * nn__silicon__half_to_float(sign[l]) : 0.0f;
            const float y = khronos_opencl1_base__zzpackage_lanes_hadamard(v, (uint32_t)b);
            if (l < b) out[a + l] = nn_base__half__from_float(y * norm, overflowed);
        }
    }
}

/* ⭐ KDA's STEP, ONE ROW AT A HEAD OF 128 — nn's `nn__vector__attention_kimi_delta_step`, a block a head and a lane a column, as `nn__matrix__attention_kimi_delta_step` above: the
 *   lane's column of the state in its private memory between the step's two passes, each state element read once and
 *   written once, where nn's body reads and writes it in memory in both. Each row's decay is nn's expression, made by every
 *   lane as nn's lane makes it. */
static __device__ inline void khronos_opencl1_base__zzprivate_kda_step(float* state, const uint16_t* convolved, const uint16_t* f, const uint16_t* b,
                                                                       const uint16_t* dt, const uint16_t* a_log, const uint16_t* gate,
                                                                       const uint16_t* weight, uint16_t* out, uint64_t heads, float lower, float epsilon,
                                                                       unsigned int* overflowed) {
    const uint64_t D = 128u, j = nn__silicon__lane(), width = heads * D;
    for (uint64_t h = nn__silicon__block(); h < heads; h += nn__silicon__blocks()) {
        float* Sh = state + h * D * D;
        const uint16_t* q = convolved + h * D;
        const uint16_t* k = convolved + width + h * D;
        const uint16_t* v = convolved + 2u * width + h * D;
        const uint16_t* fh = f + h * D;
        const uint16_t* dth = dt + h * D;
        const float a = nn__silicon__expf(nn__silicon__half_to_float(a_log[h]));
        const float beta = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(b[h])));
        const float qi = nn__silicon__half_to_float(q[j]), ki = nn__silicon__half_to_float(k[j]);
        float qq = 0.0f, kk = 0.0f;
        qq += qi * qi;
        kk += ki * ki;
        const float inv_q = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(qq) + 1e-6f) / nn__silicon__sqrtf((float)D);
        const float inv_k = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(kk) + 1e-6f);
        float col[128];
        for (uint64_t i = 0u; i < D; ++i) col[i] = Sh[i * D + j];   /* the column's reads all in flight */
        float kv = 0.0f;
        for (uint64_t i = 0u; i < D; ++i) {
            const float gi = lower / (1.0f + nn__silicon__expf(-a * (nn__silicon__half_to_float(fh[i]) + nn__silicon__half_to_float(dth[i]))));
            col[i] *= nn__silicon__expf(gi);
            kv += col[i] * nn__silicon__half_to_float(k[i]) * inv_k;
        }
        const float delta = (nn__silicon__half_to_float(v[j]) - kv) * beta;
        float o = 0.0f;
        for (uint64_t i = 0u; i < D; ++i) {
            const float s = col[i] + nn__silicon__half_to_float(k[i]) * inv_k * delta;
            Sh[i * D + j] = s;
            o += s * nn__silicon__half_to_float(q[i]);
        }
        const float oj = nn__silicon__half_to_float(nn_base__half__from_float(o * inv_q, overflowed));   /* rounded, as nn's readout is */
        float oo = 0.0f;
        oo += oj * oj;
        const float scale = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(oo) / (float)D + epsilon);
        const float gz = nn__silicon__half_to_float(gate[h * D + j]);
        out[h * D + j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(weight[j]) / (1.0f + nn__silicon__expf(-gz)), overflowed);
    }
}

/* ⭐ A SITE'S MAP'S LOGITS — nn's `nn__vector__attention_hyper_connection_logits`, a block a logit and a lane a stride of the streams, the same sums in the
 *   same order (a lane's squares and products element by element, then the block's fold), so the same bits. What is this
 *   family's own: a lane's elements read sixteen at a time, all in flight together, where nn's body waits for each before
 *   the next. */
#define KHRONOS_OPENCL1_BASE__HYPER_RUN 16u
static __device__ inline void khronos_opencl1_base__zzprivate_hyper_logits(float* lg, const uint16_t* streams, const uint16_t* fn,
                                                                           uint64_t hidden, uint64_t mult, float norm_eps) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), n = mult * hidden, rows = NN__HYPER__MIX(mult);
    const uint64_t RUN = KHRONOS_OPENCL1_BASE__HYPER_RUN;
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const uint16_t* row = fn + r * n;
        float sq = 0.0f, dot = 0.0f;
        uint64_t c = lane;
        for (; c + (RUN - 1u) * lanes < n; c += RUN * lanes) {
            float v[16], g[16];
            for (uint64_t u = 0u; u < RUN; ++u) {
                v[u] = nn__silicon__half_to_float(streams[c + u * lanes]);
                g[u] = nn__silicon__half_to_float(row[c + u * lanes]);
            }
            for (uint64_t u = 0u; u < RUN; ++u) {
                sq += v[u] * v[u];
                dot += g[u] * v[u];
            }
        }
        for (; c < n; c += lanes) {
            const float v = nn__silicon__half_to_float(streams[c]);
            sq += v * v;
            dot += nn__silicon__half_to_float(row[c]) * v;
        }
        const float inv = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(sq) / (float)n + norm_eps);
        const float got = nn__silicon__lanes_sum(dot) * inv;
        if (lane == 0u) lg[r] = got;
    }
}

/* The same over streams of floats — DeepSeek's (▶ nn's THE STREAMS AS FLOATS). */
static __device__ inline void khronos_opencl1_base__zzprivate_hyper_logits_fp32(float* lg, const float* streams, const uint16_t* fn,
                                                                                uint64_t hidden, uint64_t mult, float norm_eps) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), n = mult * hidden, rows = NN__HYPER__MIX(mult);
    const uint64_t RUN = KHRONOS_OPENCL1_BASE__HYPER_RUN;
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const uint16_t* row = fn + r * n;
        float sq = 0.0f, dot = 0.0f;
        uint64_t c = lane;
        for (; c + (RUN - 1u) * lanes < n; c += RUN * lanes) {
            float v[16], g[16];
            for (uint64_t u = 0u; u < RUN; ++u) {
                v[u] = streams[c + u * lanes];
                g[u] = nn__silicon__half_to_float(row[c + u * lanes]);
            }
            for (uint64_t u = 0u; u < RUN; ++u) {
                sq += v[u] * v[u];
                dot += g[u] * v[u];
            }
        }
        for (; c < n; c += lanes) {
            const float v = streams[c];
            sq += v * v;
            dot += nn__silicon__half_to_float(row[c]) * v;
        }
        const float inv = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(sq) / (float)n + norm_eps);
        const float got = nn__silicon__lanes_sum(dot) * inv;
        if (lane == 0u) lg[r] = got;
    }
}

/* ⭐ THE NORM OF A ROW OF FLOATS, INTO HALVES — nn's `nn__vector__rmsnorm_fp32_fp16_fp16` (DeepSeek's collapse): nn's block, lanes and fold, a
 *   lane's squares added element by element as nn's lane adds them, each element `(x · scale) · w` rounded once, its
 *   overflow in the fault word — so nn's bits; a lane's elements read sixteen at a time, all in flight together, where
 *   nn's body waits for each before the next, twice. */
static __device__ inline void khronos_opencl1_base__zzprivate_norm_fp32(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length, float epsilon,
                                                                        unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), RUN = KHRONOS_OPENCL1_BASE__HYPER_RUN;
    float part = 0.0f;
    uint64_t i = lane;
    for (; i + (RUN - 1u) * lanes < length; i += RUN * lanes) {
        float v[16];
        for (uint64_t u = 0u; u < RUN; ++u) v[u] = values[i + u * lanes];
        for (uint64_t u = 0u; u < RUN; ++u) part += v[u] * v[u];
    }
    for (; i < length; i += lanes) part += values[i] * values[i];
    const float mean  = nn__silicon__lanes_sum(part) / (float)length;
    const float scale = 1.0f / nn__silicon__sqrtf(mean + epsilon);
    i = lane;
    for (; i + (RUN - 1u) * lanes < length; i += RUN * lanes) {
        float v[16], g[16];
        for (uint64_t u = 0u; u < RUN; ++u) {
            v[u] = values[i + u * lanes];
            g[u] = nn__silicon__half_to_float(weight[i + u * lanes]);
        }
        for (uint64_t u = 0u; u < RUN; ++u) out[i + u * lanes] = nn_base__half__from_float((v[u] * scale) * g[u], overflowed);
    }
    for (; i < length; i += lanes) out[i] = nn_base__half__from_float((values[i] * scale) * nn__silicon__half_to_float(weight[i]), overflowed);
}

/* ⭐ THE NORM OF A ROW OF HALVES — nn's `rmsnorm`, as the floats' above: nn's block, lanes and fold, a lane's squares added
 *   element by element as nn's lane adds them, each element `(x · scale) · w` rounded once — nn's bits — a lane's elements
 *   read sixteen at a time, all in flight together, before the fold and after. A lane reads and writes its own elements
 *   alone, so a row normed in place is as nn's. */
static __device__ inline void khronos_opencl1_base__zzprivate_norm(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length, float epsilon,
                                                                   unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), RUN = KHRONOS_OPENCL1_BASE__HYPER_RUN;
    float part = 0.0f;
    uint64_t i = lane;
    for (; i + (RUN - 1u) * lanes < length; i += RUN * lanes) {
        float v[16];
        for (uint64_t u = 0u; u < RUN; ++u) v[u] = nn__silicon__half_to_float(values[i + u * lanes]);
        for (uint64_t u = 0u; u < RUN; ++u) part += v[u] * v[u];
    }
    for (; i < length; i += lanes) {
        const float v = nn__silicon__half_to_float(values[i]);
        part += v * v;
    }
    const float mean  = nn__silicon__lanes_sum(part) / (float)length;
    const float scale = 1.0f / nn__silicon__sqrtf(mean + epsilon);
    i = lane;
    for (; i + (RUN - 1u) * lanes < length; i += RUN * lanes) {
        float v[16], g[16];
        for (uint64_t u = 0u; u < RUN; ++u) {
            v[u] = nn__silicon__half_to_float(values[i + u * lanes]);
            g[u] = nn__silicon__half_to_float(weight[i + u * lanes]);
        }
        for (uint64_t u = 0u; u < RUN; ++u) out[i + u * lanes] = nn_base__half__from_float((v[u] * scale) * g[u], overflowed);
    }
    for (; i < length; i += lanes)
        out[i] = nn_base__half__from_float((nn__silicon__half_to_float(values[i]) * scale) * nn__silicon__half_to_float(weight[i]), overflowed);
}

/* ⭐ THE SCORED ROUTER — nn's `top_k_scored`: nn's `k` rounds of the block's two folds, each round's largest score + bias
 *   and the first index holding it, so nn's picks and nn's weights. What is this family's own: a lane makes each of its
 *   scores once — an exponential, a logarithm and a root for √softplus — and keeps them, where nn's body makes every
 *   score again each round; a pick leaves its lane's list. Up to four scores a lane (▶ the door). */
static __device__ inline float khronos_opencl1_base__zzprivate_score(float values, uint64_t score) {   /* nn's `zzprivate_score` */
    if (score == NN__VECTOR__SCORE_SIGMOID) return 1.0f / (1.0f + nn__silicon__expf(-values));
    if (score == NN__VECTOR__SCORE_SQRT_SOFTPLUS) return nn__silicon__sqrtf(values > 20.0f ? values : nn__silicon__logf(1.0f + nn__silicon__expf(values)));
    return values;
}
static __device__ inline void khronos_opencl1_base__zzprivate_top_k_scored(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x,
                                                                           const uint16_t* bias, uint64_t length, uint64_t k, float scale, uint64_t score) {
    if (nn__silicon__block() != 0u) return;
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    float v[4];
    bool live[4];
    for (uint64_t j = 0u; j < 4u; ++j) {
        const uint64_t i = lane + j * lanes;
        v[j] = i < length ? khronos_opencl1_base__zzprivate_score(nn__silicon__half_to_float(x[i]), score) + nn__silicon__half_to_float(bias[i]) : 0.0f;
        live[j] = i < length && v[j] == v[j];
    }
    uint64_t chosen[16];
    for (uint64_t r = 0u; r < k; ++r) {
        uint64_t best_i = length;
        float best_v = -NN__KERNELS__INFINITY;
        for (uint64_t j = 0u; j < 4u; ++j)
            if (live[j] && (best_i == length || v[j] > best_v)) { best_v = v[j]; best_i = lane + j * lanes; }
        const float top = nn__silicon__lanes_max(best_v);
        const float first = nn__silicon__lanes_max(best_i != length && best_v == top ? -(float)(uint32_t)best_i : -NN__KERNELS__INFINITY);
        chosen[r] = first == -NN__KERNELS__INFINITY ? length : (uint64_t)(-first);
        for (uint64_t j = 0u; j < 4u; ++j)
            if (lane + j * lanes == chosen[r]) live[j] = false;
    }
    if (lane != 0u) return;
    float s[16], sum = 0.0f;
    for (uint64_t r = 0u; r < k; ++r) {
        s[r] = chosen[r] < length ? khronos_opencl1_base__zzprivate_score(nn__silicon__half_to_float(x[chosen[r]]), score) : 0.0f;
        sum += s[r];
    }
    for (uint64_t r = 0u; r < k; ++r) {
        values[r * stride] = chosen[r];
        weights[r] = nn_base__half__from_float(s[r] / (sum + 1e-20f) * scale, 0);   /* nn's router raises no overflow either */
    }
}

/* ⭐ A SITE'S `pre` AT FOUR STREAMS — nn's `nn__vector__attention_hyper_connection_pre` and `nn__vector__attention_hyper_connection_pre_fp32`: nn's body sizes its arrays by the streams it is
 *   handed, and its first lane works the mix's Sinkhorn iterations on them out of memory while the rest collapse. Here the
 *   count is the kernel's own, four, so the first lane works them in its registers — nn's expressions in nn's order
 *   (▶ nn's `nn__hyper__zzprivate_weights`); the collapse is nn's loop. No shuffles in OpenCL C 1.2, so the mix is one
 *   lane's, as nn's is. */
#define KHRONOS_OPENCL1_BASE__HYPER_MULT 4u
static __device__ inline void khronos_opencl1_base__zzprivate_hyper_weights4(float* mix, const float* lg, const float* pre, const uint16_t* base,
                                                                             float s1, float s2, uint64_t iters, float epsilon) {
    const uint64_t M = KHRONOS_OPENCL1_BASE__HYPER_MULT;
    float post[4], comb[16];
    for (uint64_t i = 0u; i < M; ++i)
        post[i] = 2.0f / (1.0f + nn__silicon__expf(-(lg[M + i] * s1 + nn__silicon__half_to_float(base[M + i]))));
    for (uint64_t i = 0u; i < M; ++i) {                     /* each row a softmax over its columns, plus epsilon */
        float top = -NN__KERNELS__INFINITY, sum = 0.0f;
        for (uint64_t j = 0u; j < M; ++j) {
            const uint64_t k = 2u * M + i * M + j;
            comb[i * M + j] = lg[k] * s2 + nn__silicon__half_to_float(base[k]);
            if (comb[i * M + j] > top) top = comb[i * M + j];
        }
        for (uint64_t j = 0u; j < M; ++j) { comb[i * M + j] = nn__silicon__expf(comb[i * M + j] - top); sum += comb[i * M + j]; }
        for (uint64_t j = 0u; j < M; ++j) comb[i * M + j] = comb[i * M + j] / sum + epsilon;
    }
    for (uint64_t it = 0u; it < iters; ++it) {              /* the columns, then — past the first — rows and columns */
        if (it != 0u)
            for (uint64_t i = 0u; i < M; ++i) {
                float sum = 0.0f;
                for (uint64_t j = 0u; j < M; ++j) sum += comb[i * M + j];
                for (uint64_t j = 0u; j < M; ++j) comb[i * M + j] /= sum + epsilon;
            }
        for (uint64_t j = 0u; j < M; ++j) {
            float sum = 0.0f;
            for (uint64_t i = 0u; i < M; ++i) sum += comb[i * M + j];
            for (uint64_t i = 0u; i < M; ++i) comb[i * M + j] /= sum + epsilon;
        }
    }
    for (uint64_t i = 0u; i < M; ++i) { mix[i] = pre[i]; mix[M + i] = post[i]; }
    for (uint64_t k = 0u; k < M * M; ++k) mix[2u * M + k] = comb[k];
}
/* GLM's, the streams halves: the collapse nn's sum in nn's order, rounded to a half as nn rounds it, its overflow in the
 *   same fault word. */
static __device__ inline void khronos_opencl1_base__zzprivate_hyper_pre4(uint16_t* out, float* mix, const uint16_t* streams, const uint16_t* base,
                                                                         const uint16_t* scale, uint64_t hidden, uint64_t iters, float epsilon,
                                                                         unsigned int* overflowed) {
    const uint64_t M = KHRONOS_OPENCL1_BASE__HYPER_MULT;
    const float* lg = mix + (2u + M) * M;
    const float s0 = nn__silicon__half_to_float(scale[0]), s1 = nn__silicon__half_to_float(scale[1]);
    const float s2 = nn__silicon__half_to_float(scale[2]);
    float pre[4];
    for (uint64_t i = 0u; i < M; ++i)
        pre[i] = 1.0f / (1.0f + nn__silicon__expf(-(lg[i] * s0 + nn__silicon__half_to_float(base[i])))) + epsilon;
    const uint64_t first = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane();
    if (first == 0u) khronos_opencl1_base__zzprivate_hyper_weights4(mix, lg, pre, base, s1, s2, iters, epsilon);
    for (uint64_t e = first; e < hidden; e += nn__silicon__blocks() * nn__silicon__lanes()) {
        float sum = 0.0f;
        for (uint64_t i = 0u; i < M; ++i) sum += pre[i] * nn__silicon__half_to_float(streams[i * hidden + e]);
        out[e] = nn_base__half__from_float(sum, overflowed);
    }
}
/* DeepSeek's, the streams floats. */
static __device__ inline void khronos_opencl1_base__zzprivate_hyper_pre4_fp32(float* out, float* mix, const float* streams, const uint16_t* base,
                                                                              const uint16_t* scale, uint64_t hidden, uint64_t iters, float epsilon) {
    const uint64_t M = KHRONOS_OPENCL1_BASE__HYPER_MULT;
    const float* lg = mix + (2u + M) * M;
    const float s0 = nn__silicon__half_to_float(scale[0]), s1 = nn__silicon__half_to_float(scale[1]);
    const float s2 = nn__silicon__half_to_float(scale[2]);
    float pre[4];
    for (uint64_t i = 0u; i < M; ++i)
        pre[i] = 1.0f / (1.0f + nn__silicon__expf(-(lg[i] * s0 + nn__silicon__half_to_float(base[i])))) + epsilon;
    const uint64_t first = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane();
    if (first == 0u) khronos_opencl1_base__zzprivate_hyper_weights4(mix, lg, pre, base, s1, s2, iters, epsilon);
    for (uint64_t e = first; e < hidden; e += nn__silicon__blocks() * nn__silicon__lanes()) {
        float sum = 0.0f;
        for (uint64_t i = 0u; i < M; ++i) sum += pre[i] * streams[i * hidden + e];
        out[e] = sum;
    }
}

/* ⭐ A ONE-QUERY ATTENTION'S GROUPED SCORES — nn's `nn__vector__attention_score`, an item a (tile of `T` positions, query head),
 *   the heads innermost, as nn's items are with tiles of eight: each dot nn's, the same pairs added in the same order
 *   (`dot2`), so the same bits whatever the tile. At a decode's short context nn's tiles are few — sixty-four heads'
 *   one or two each for GLM's latent, each a long chain on one lane — so here a tile is one, two or four positions, as
 *   many items as fill the card (▶ the door), each reading its head's query once for its tile. Halves two to a word, as
 *   nn's `dots` reads them (▶ the door's fit). */
static __device__ inline void khronos_opencl1_base__zzprivate_scores_tile(float* scores, const uint16_t* query, const uint16_t* key, uint64_t query_heads,
                                                                          uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, const uint64_t T) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension, tiles = (length + T - 1u) / T;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension);
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < query_heads * tiles;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t h = it % query_heads, t0 = (it / query_heads) * T, span = length - t0 < T ? length - t0 : T;
        const uint32_t* q2 = (const uint32_t*)(query + h * head_dimension);
        const uint32_t* k2 = (const uint32_t*)(key + (h / group) * head_dimension);
        float dot[4];
        for (uint64_t j = 0u; j < T; ++j) dot[j] = 0.0f;
        for (uint64_t e = 0u; e < head_dimension / 2u; ++e) {
            const uint32_t qe = q2[e];
            for (uint64_t j = 0u; j < T; ++j)
                if (j < span) dot[j] = nn__silicon__dot2(qe, k2[((t0 + j) * row) / 2u + e], dot[j]);
        }
        for (uint64_t j = 0u; j < T; ++j)
            if (j < span) scores[h * length + t0 + j] = dot[j] * scale;
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_scores1(float* scores, const uint16_t* query, const uint16_t* key, uint64_t query_heads,
                                                                      uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    khronos_opencl1_base__zzprivate_scores_tile(scores, query, key, query_heads, key_value_heads, head_dimension, length, 1u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_scores2(float* scores, const uint16_t* query, const uint16_t* key, uint64_t query_heads,
                                                                      uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    khronos_opencl1_base__zzprivate_scores_tile(scores, query, key, query_heads, key_value_heads, head_dimension, length, 2u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_scores4(float* scores, const uint16_t* query, const uint16_t* key, uint64_t query_heads,
                                                                      uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    khronos_opencl1_base__zzprivate_scores_tile(scores, query, key, query_heads, key_value_heads, head_dimension, length, 4u);
}

/* ⭐⭐ THE EXPERT-MAJOR GEMM — nn's `nn__expert__rows` (and so `nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16`, a launch a group) and `nn__expert__rows_sum`, every sum
 *   nn's to the bit,
 *   without nn's fold a (row, pair). nn gives a matrix row a block of 256 lanes and folds each of its sums over the block,
 *   four pairs a fold of nine waits, and at a 5,120-wide row a lane's share is five containers, so the block waits more
 *   than it multiplies: `MEASURED` Ministral D4's prompt, 82 of its 85 s in these two doors
 *   (measurements/2026-10-29_ministral_opencl1_embedding_precision.md). Here a run of 32 lanes makes `GEMM_W` rows' sums
 *   over `GEMM_X` pairs: lane `m` makes the parts of nn's lanes `m + 32·q` (q 0 … 7), each over the same containers in the
 *   same order, two codes at a time in `dot2`'s expression, and adds them as the fold's first three steps do (`i` and `i + 128`,
 *   then `+ 64`, then `+ 32`); the run's fold (`lanes_sum_each`) is the fold's last five. A block's eight runs take
 *   neighbouring tiles of the same rows, so they read the rows' codes together; a container is one 16-bit read, and the
 *   code's width a constant of its own kernel (`gemm4`, `gemm8`). `MEASURED` on the RTX 5060 Ti: wider tiles (2 × 8, or
 *   four of nn's lanes in one pass) spill and lose; one fold for a tile's eight sums gains nothing.
 *   ⭐ THE WEIGHTED SUM (`gemm_sum4`, `gemm_sum8`) is the same tile, each sum added onto the running fp32 sum in nn's own
 *   expression — `acc += sum · scale · w`, a pick's weight at the pick's own row — where `nn__expert__rows` rounds it to a half.
 *   The MoE's down over a prompt is one such launch an expert: on nn's body, a block a matrix row, it held the 35B's
 *   prompt on a V100 (`MEASURED` 3.32 s of 6.08 in kernels, measurements/2026-11-10_nn140_v100_volta.md ④). nn's contract
 *   has a call's pairs name distinct out rows, and a sum here is written by the one lane holding it, so no two lanes of a
 *   launch add onto one element.  */
#define KHRONOS_OPENCL1_BASE__GEMM_W 2u
#define KHRONOS_OPENCL1_BASE__GEMM_X 4u
#define KHRONOS_OPENCL1_BASE__GEMM_WX 8u    /* GEMM_W × GEMM_X */
/* nn's lane `vl`'s parts, `o[a · GEMM_X + b]` for row `a` and pair `b` of the tile — its containers `vl`, `vl + 256` …,
 * `D` bits a code, `16 / D` codes a container (a constant: the shifts fold). Every row is a real one: a tile's rows and
 * pairs past the matrix read its first, and their sums are not written. */
static __device__ inline void khronos_opencl1_base__zzprivate_gemm_lane(float* out, const uint16_t* w0, const uint16_t* w1, const uint32_t* x0,
                                                                        const uint32_t* x1, const uint32_t* x2, const uint32_t* x3,
                                                                        const float* levels, uint32_t vl, uint32_t units, const uint32_t D) {
    const uint32_t per = 16u / D, mask = (1u << D) - 1u;
    for (uint32_t i = 0u; i < KHRONOS_OPENCL1_BASE__GEMM_WX; ++i) out[i] = 0.0f;
    for (uint32_t u = vl; u < units; u += 256u) {
        const uint32_t u0 = w0[u], u1 = w1[u], c = u * (per / 2u);
        for (uint32_t s = 0u; s < per; s += 2u) {
            /* x's two columns one word, each half widened once, then `dot2`'s own expression: (c + w·x) + w'·x' */
            const float wl0 = levels[(u0 >> (D * s)) & mask], wh0 = levels[(u0 >> (D * (s + 1u))) & mask];
            const float wl1 = levels[(u1 >> (D * s)) & mask], wh1 = levels[(u1 >> (D * (s + 1u))) & mask];
            const uint32_t p0 = x0[c + s / 2u], p1 = x1[c + s / 2u], p2 = x2[c + s / 2u], p3 = x3[c + s / 2u];
            const float l0 = nn__silicon__half_to_float((uint16_t)(p0 & 0xFFFFu)), h0 = nn__silicon__half_to_float((uint16_t)(p0 >> 16));
            const float l1 = nn__silicon__half_to_float((uint16_t)(p1 & 0xFFFFu)), h1 = nn__silicon__half_to_float((uint16_t)(p1 >> 16));
            const float l2 = nn__silicon__half_to_float((uint16_t)(p2 & 0xFFFFu)), h2 = nn__silicon__half_to_float((uint16_t)(p2 >> 16));
            const float l3 = nn__silicon__half_to_float((uint16_t)(p3 & 0xFFFFu)), h3 = nn__silicon__half_to_float((uint16_t)(p3 >> 16));
            out[0] = (out[0] + wl0 * l0) + wh0 * h0; out[1] = (out[1] + wl0 * l1) + wh0 * h1;
            out[2] = (out[2] + wl0 * l2) + wh0 * h2; out[3] = (out[3] + wl0 * l3) + wh0 * h3;
            out[4] = (out[4] + wl1 * l0) + wh1 * h0; out[5] = (out[5] + wl1 * l1) + wh1 * h1;
            out[6] = (out[6] + wl1 * l2) + wh1 * h2; out[7] = (out[7] + wl1 * l3) + wh1 * h3;
        }
    }
}
/* `SUM` a constant: 0 writes `out`'s halves (`over` its overflow), 1 adds onto `acc` with the picks' weights `w`. */
static __device__ inline void khronos_opencl1_base__zzprivate_gemm_tile(uint16_t* out, float* acc, const uint8_t* weights, uint64_t weights_room,
                                                                        const uint8_t* scales, uint64_t scales_room, const uint16_t* values, const uint32_t* rows,
                                                                        const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t columns,
                                                                        const float* table, unsigned int* overflowed, const uint32_t D, const uint32_t SUM) {
    const uint64_t row_bytes = nn__turboquant__row_bytes(D, columns), units = columns / (16u / D), rows_held = weights_room / row_bytes;
    const uint64_t held = rows_held < scales_room / 2u ? rows_held : scales_room / 2u;
    const float* levels = table + (D == 8u ? 0u : 256u);       /* nn's levels as floats: the 8 bits' 256, then the 4 bits' 16 */
    const uint64_t lane = nn__silicon__lane(), run = lane / 32u;
    const uint32_t m = (uint32_t)(lane % 32u), U = (uint32_t)units;
    const uint64_t row_tiles = (out_rows + KHRONOS_OPENCL1_BASE__GEMM_W - 1u) / KHRONOS_OPENCL1_BASE__GEMM_W;
    const uint64_t pair_tiles = (count + KHRONOS_OPENCL1_BASE__GEMM_X - 1u) / KHRONOS_OPENCL1_BASE__GEMM_X, items = row_tiles * pair_tiles;
    /* every lane of a block walks the same items, so every run reaches every fold; an item past the last is made, not written */
    for (uint64_t first = nn__silicon__block() * 8u; first < items; first += nn__silicon__blocks() * 8u) {
        const uint64_t it = first + run, r0 = (it / pair_tiles) * KHRONOS_OPENCL1_BASE__GEMM_W, j0 = (it % pair_tiles) * KHRONOS_OPENCL1_BASE__GEMM_X;
        const bool real = it < items;
        const bool v0 = real && r0 < held && r0 < out_rows, v1 = real && r0 + 1u < held && r0 + 1u < out_rows;
        const uint16_t* w0 = (const uint16_t*)(const void*)(weights + (v0 ? r0 : 0u) * row_bytes);
        const uint16_t* w1 = (const uint16_t*)(const void*)(weights + (v1 ? r0 + 1u : 0u) * row_bytes);
        const uint32_t* x0 = (const uint32_t*)(const void*)(values + (uint64_t)rows[real && j0 < count ? 2u * j0 : 0u] * columns);
        const uint32_t* x1 = (const uint32_t*)(const void*)(values + (uint64_t)rows[real && j0 + 1u < count ? 2u * (j0 + 1u) : 0u] * columns);
        const uint32_t* x2 = (const uint32_t*)(const void*)(values + (uint64_t)rows[real && j0 + 2u < count ? 2u * (j0 + 2u) : 0u] * columns);
        const uint32_t* x3 = (const uint32_t*)(const void*)(values + (uint64_t)rows[real && j0 + 3u < count ? 2u * (j0 + 3u) : 0u] * columns);
        /* nn's fold's first steps, its lanes m + 32q: ((q0 + q4) + (q2 + q6)) + ((q1 + q5) + (q3 + q7)) */
        float lo[KHRONOS_OPENCL1_BASE__GEMM_WX], hi[KHRONOS_OPENCL1_BASE__GEMM_WX], t[KHRONOS_OPENCL1_BASE__GEMM_WX], t2[KHRONOS_OPENCL1_BASE__GEMM_WX];
        khronos_opencl1_base__zzprivate_gemm_lane(lo, w0, w1, x0, x1, x2, x3, levels, m, U, D);
        khronos_opencl1_base__zzprivate_gemm_lane(t, w0, w1, x0, x1, x2, x3, levels, m + 128u, U, D);
        for (uint32_t i = 0u; i < KHRONOS_OPENCL1_BASE__GEMM_WX; ++i) lo[i] = lo[i] + t[i];
        khronos_opencl1_base__zzprivate_gemm_lane(t2, w0, w1, x0, x1, x2, x3, levels, m + 64u, U, D);
        khronos_opencl1_base__zzprivate_gemm_lane(t, w0, w1, x0, x1, x2, x3, levels, m + 192u, U, D);
        for (uint32_t i = 0u; i < KHRONOS_OPENCL1_BASE__GEMM_WX; ++i) lo[i] = lo[i] + (t2[i] + t[i]);
        khronos_opencl1_base__zzprivate_gemm_lane(hi, w0, w1, x0, x1, x2, x3, levels, m + 32u, U, D);
        khronos_opencl1_base__zzprivate_gemm_lane(t, w0, w1, x0, x1, x2, x3, levels, m + 160u, U, D);
        for (uint32_t i = 0u; i < KHRONOS_OPENCL1_BASE__GEMM_WX; ++i) hi[i] = hi[i] + t[i];
        khronos_opencl1_base__zzprivate_gemm_lane(t2, w0, w1, x0, x1, x2, x3, levels, m + 96u, U, D);
        khronos_opencl1_base__zzprivate_gemm_lane(t, w0, w1, x0, x1, x2, x3, levels, m + 224u, U, D);
        for (uint32_t i = 0u; i < KHRONOS_OPENCL1_BASE__GEMM_WX; ++i) hi[i] = hi[i] + (t2[i] + t[i]);
        for (uint32_t i = 0u; i < KHRONOS_OPENCL1_BASE__GEMM_WX; ++i) {
            const float sum = khronos_opencl1_base__zzpackage_lanes_sum_each(lo[i] + hi[i], 32u);
            const uint32_t a = i / KHRONOS_OPENCL1_BASE__GEMM_X, b = i % KHRONOS_OPENCL1_BASE__GEMM_X;
            if (m != 0u || !(a == 0u ? v0 : v1) || !real || j0 + b >= count) continue;
            const uint64_t r = r0 + a, at = (uint64_t)rows[2u * (j0 + b) + 1u] * out_rows + r;
            const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2u] | ((uint32_t)scales[r * 2u + 1u] << 8)));
            if (SUM) acc[at] += sum * scale * nn__silicon__half_to_float(weight[rows[2u * (j0 + b)]]);
            else out[at] = nn_base__half__from_float(sum * scale, overflowed);
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemm4(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                    uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                    uint64_t out_rows, uint64_t columns, const float* table, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemm_tile(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, table, overflowed, 4u, 0u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemm8(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                    uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                    uint64_t out_rows, uint64_t columns, const float* table, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemm_tile(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, table, overflowed, 8u, 0u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemm_sum4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                        uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                                        uint64_t count, uint64_t out_rows, uint64_t columns, const float* table) {
    khronos_opencl1_base__zzprivate_gemm_tile(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, table, 0, 4u, 1u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemm_sum8(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                        uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                                        uint64_t count, uint64_t out_rows, uint64_t columns, const float* table) {
    khronos_opencl1_base__zzprivate_gemm_tile(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, table, 0, 8u, 1u);
}

/* ⭐ A RANGE'S RESIDUAL, ONE QUERY — the tiered cache's decode and a prompt's rows over it (`nn__vector__attention_weights`,
 *   `nn__vector__attention_residual_mix` and their TurboQuant tiers'), nn's arithmetic and order. nn gives a head a block, a lane a
 *   position's whole dot and a value element's whole chain down the cache; here an item a (head, position) for the scores
 *   (the heads innermost, so a group's heads read a key row together), nn's softmax first half a block a head, and an item
 *   a (head, element) for the mix — each element's sum the positions one after another from the first, reading ahead.
 *   The TurboQuant levels as floats (the GEMV's table): an element is `scale · level`, as nn's. */
static __device__ inline void khronos_opencl1_base__zzprivate_scores_tq(float* scores, const uint16_t* query, const uint8_t* codes, const uint16_t* scales,
                                                                        uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                        uint64_t d, const float* table) {
    const uint64_t group = query_heads / key_value_heads, row_bytes = nn__turboquant__row_bytes(d, head_dimension);
    const uint32_t D = (uint32_t)d, per = 16u / D, mask = (1u << D) - 1u, units = (uint32_t)(head_dimension / per);
    const float* levels = table + (d == 8u ? 0u : 256u);
    const float inv = 1.0f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < query_heads * length;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t h = it % query_heads, t = it / query_heads, row = t * key_value_heads + h / group;
        const uint16_t* qh = query + h * head_dimension;
        const uint16_t* kr = (const uint16_t*)(const void*)(codes + row * row_bytes);
        const float scale = nn__silicon__half_to_float(scales[row]);
        float dot = 0.0f;
        for (uint32_t u = 0u; u < units; ++u) {
            const uint32_t unit = kr[u];
            for (uint32_t s = 0u; s < per; ++s)
                dot += nn__silicon__half_to_float(qh[u * per + s]) * (scale * levels[(unit >> (D * s)) & mask]);
        }
        scores[h * length + t] = dot * inv;
    }
}
/* A softmax's sum in nn's chunks (▶ nn's `NN__ATTENTION__SUM_CHUNK`): chunk `c` made and summed in turn by lane `c % lanes`,
 *   which every loop over the positions here gives it — no lane reads a term another wrote, as the folds keep the block's
 *   own memory alone in step — then the chunks' sums in order, chunk 0's the sum itself, each handed to every lane by a fold
 *   the others add zeros to. */
static __device__ inline float khronos_opencl1_base__zzprivate_chunks_sum(const float* ph, uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), chunks = (length + NN__ATTENTION__SUM_CHUNK - 1u) / NN__ATTENTION__SUM_CHUNK;
    float total = 0.0f;
    for (uint64_t r0 = 0u; r0 < chunks; r0 += lanes) {
        const uint64_t c = r0 + lane, c0 = c * NN__ATTENTION__SUM_CHUNK;
        float part = 0.0f;
        if (c < chunks)
            for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) part += ph[t];
        const uint64_t n = chunks - r0 < lanes ? chunks - r0 : lanes;
        for (uint64_t k = 0u; k < n; ++k) total = nn_base__attention__sum_in_order(total, r0 + k, nn__silicon__lanes_sum(lane == k ? part : 0.0f));
    }
    return total;
}
/* …and an item a key row: its codes read once and its group's dots kept side by side, each its elements in nn's order — the
 *   same terms in the same order as an item a (head, position), so the same bits, the codes read once a group. */
#define KHRONOS_OPENCL1_BASE__SCORES_GROUP 16u
static __device__ inline void khronos_opencl1_base__zzprivate_scores_tq_rows(float* scores, const uint16_t* query, const uint8_t* codes, const uint16_t* scales,
                                                                             uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                             uint64_t d, const float* table) {
    const uint64_t group = query_heads / key_value_heads, row_bytes = nn__turboquant__row_bytes(d, head_dimension);
    const uint32_t D = (uint32_t)d, per = 16u / D, mask = (1u << D) - 1u, units = (uint32_t)(head_dimension / per);
    const float* levels = table + (d == 8u ? 0u : 256u);
    const float inv = 1.0f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < key_value_heads * length;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t g = it % key_value_heads, t = it / key_value_heads;
        const uint16_t* kr = (const uint16_t*)(const void*)(codes + it * row_bytes);
        const uint16_t* qg = query + g * group * head_dimension;
        const float scale = nn__silicon__half_to_float(scales[it]);
        float dot[KHRONOS_OPENCL1_BASE__SCORES_GROUP];
        for (uint64_t i = 0u; i < group; ++i) dot[i] = 0.0f;
        for (uint32_t u = 0u; u < units; ++u) {
            const uint32_t unit = kr[u];
            for (uint32_t s = 0u; s < per; ++s) {
                const float lv = scale * levels[(unit >> (D * s)) & mask];
                for (uint64_t i = 0u; i < group; ++i) dot[i] += nn__silicon__half_to_float(qg[i * head_dimension + u * per + s]) * lv;
            }
        }
        for (uint64_t i = 0u; i < group; ++i) scores[(g * group + i) * length + t] = dot[i] * inv;
    }
}
/* nn's first pass's second half, a block a head: the largest score into `m`, `e^(score − m)` in place, their sum `l` in nn's
 *   chunks, a chunk's positions its lane's. */
static __device__ inline void khronos_opencl1_base__zzprivate_residual_weights(float* scores, float* residual, uint64_t query_heads, uint64_t head_dimension,
                                                                               uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        float* ph = scores + h * length;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK)
            for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) if (ph[t] > top) top = ph[t];
        top = nn__silicon__lanes_max(top);
        for (uint64_t c0 = lane * NN__ATTENTION__SUM_CHUNK; c0 < length; c0 += lanes * NN__ATTENTION__SUM_CHUNK)
            for (uint64_t t = c0; t < c0 + NN__ATTENTION__SUM_CHUNK && t < length; ++t) ph[t] = nn__silicon__expf(ph[t] - top);
        const float sum = khronos_opencl1_base__zzprivate_chunks_sum(ph, length);
        if (lane == 0u) {
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension)] = top;
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 1u] = sum;
        }
    }
}
/* …and over a long tier, its chunks at once: an item a (head, chunk) its chunk's largest, an item a head the head's (the
 *   largest whatever the order), an item a (head, chunk) its `e^(score − m)` in place and their sum in turn, an item a head
 *   the chunks' sums in turn — nn's terms in nn's order, so nn's bits. `part` holds a head's chunks' numbers. */
static __device__ inline void khronos_opencl1_base__zzprivate_chunks_top(float* part, const float* scores, uint64_t query_heads, uint64_t length) {
    const uint64_t chunks = (length + NN__ATTENTION__SUM_CHUNK - 1u) / NN__ATTENTION__SUM_CHUNK;
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < query_heads * chunks;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t c = it % chunks, h = it / chunks, t0 = c * NN__ATTENTION__SUM_CHUNK;
        const uint64_t t1 = length - t0 < NN__ATTENTION__SUM_CHUNK ? length : t0 + NN__ATTENTION__SUM_CHUNK;
        const float* ph = scores + h * length;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t t = t0; t < t1; ++t) if (ph[t] > top) top = ph[t];
        part[it] = top;
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_chunks_head_top(float* residual, const float* part, uint64_t query_heads, uint64_t head_dimension,
                                                                              uint64_t length) {
    const uint64_t chunks = (length + NN__ATTENTION__SUM_CHUNK - 1u) / NN__ATTENTION__SUM_CHUNK;
    for (uint64_t h = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); h < query_heads; h += nn__silicon__blocks() * nn__silicon__lanes()) {
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t c = 0u; c < chunks; ++c) if (part[h * chunks + c] > top) top = part[h * chunks + c];
        residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension)] = top;
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_chunks_exp(float* part, float* scores, const float* residual, uint64_t query_heads,
                                                                         uint64_t head_dimension, uint64_t length) {
    const uint64_t chunks = (length + NN__ATTENTION__SUM_CHUNK - 1u) / NN__ATTENTION__SUM_CHUNK;
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < query_heads * chunks;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t c = it % chunks, h = it / chunks, t0 = c * NN__ATTENTION__SUM_CHUNK;
        const uint64_t t1 = length - t0 < NN__ATTENTION__SUM_CHUNK ? length : t0 + NN__ATTENTION__SUM_CHUNK;
        const float top = residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension)];
        float* ph = scores + h * length;
        float sum = 0.0f;
        for (uint64_t t = t0; t < t1; ++t) {
            ph[t] = nn__silicon__expf(ph[t] - top);
            sum += ph[t];
        }
        part[it] = sum;
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_chunks_head_sum(float* residual, const float* part, uint64_t query_heads, uint64_t head_dimension,
                                                                              uint64_t length) {
    const uint64_t chunks = (length + NN__ATTENTION__SUM_CHUNK - 1u) / NN__ATTENTION__SUM_CHUNK;
    for (uint64_t h = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); h < query_heads; h += nn__silicon__blocks() * nn__silicon__lanes()) {
        float sum = 0.0f;
        for (uint64_t c = 0u; c < chunks; ++c) sum = nn_base__attention__sum_in_order(sum, c, part[h * chunks + c]);
        residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 1u] = sum;
    }
}
/* Its second pass, `acc`: over the halves' tier (`d` 0) or a TurboQuant one. */
static __device__ inline void khronos_opencl1_base__zzprivate_residual_mix_any(float* residual, const float* scores, const uint16_t* vector, const uint8_t* codes,
                                                                               const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                                               uint64_t head_dimension, uint64_t length, uint64_t d, const float* table) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    const uint64_t row_bytes = d ? nn__turboquant__row_bytes(d, head_dimension) : 0u;
    const uint32_t D = (uint32_t)d, per = d ? 16u / D : 1u, mask = d ? (1u << D) - 1u : 0u;
    const float* levels = table + (d == 8u ? 0u : 256u);
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < query_heads * head_dimension;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t h = it / head_dimension, e = it % head_dimension, g = h / group;
        const float* ph = scores + h * length;
        float sum = 0.0f, part = 0.0f;                         /* in nn's chunks: a chunk's multiply-adds, then the chunks' sums in order */
        if (!d) {
            const uint16_t* vh = vector + g * head_dimension + e;
            for (uint64_t t = 0u; t < length; ++t) {
                part = nn_base__float__multiply_add(*ph, nn__silicon__half_to_float(*vh), part);
                ++ph;
                vh += row;
                if ((t + 1u) % NN__ATTENTION__SUM_CHUNK == 0u || t + 1u == length) { sum = nn_base__attention__sum_in_order(sum, t / NN__ATTENTION__SUM_CHUNK, part); part = 0.0f; }
            }
        } else {
            /* element `e` of row `t · key_value_heads + g`: its container and its code's shift, the same each row */
            const uint64_t at = (e / per) * 2u, stride = key_value_heads * row_bytes;
            const uint32_t shift = D * (uint32_t)(e % per);
            const uint8_t* c = codes + g * row_bytes + at;
            const uint16_t* sc = scales + g;
            for (uint64_t t = 0u; t < length; ++t) {
                const uint32_t unit = (uint32_t)c[0] | ((uint32_t)c[1] << 8);
                part = nn_base__float__multiply_add(*ph, nn__silicon__half_to_float(*sc) * levels[(unit >> shift) & mask], part);
                ++ph;
                c += stride;
                sc += key_value_heads;
                if ((t + 1u) % NN__ATTENTION__SUM_CHUNK == 0u || t + 1u == length) { sum = nn_base__attention__sum_in_order(sum, t / NN__ATTENTION__SUM_CHUNK, part); part = 0.0f; }
            }
        }
        residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 2u + e] = sum;
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_residual_mix16(float* residual, const float* scores, const uint16_t* vector, uint64_t query_heads,
                                                                             uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    khronos_opencl1_base__zzprivate_residual_mix_any(residual, scores, vector, 0, 0, query_heads, key_value_heads, head_dimension, length, 0u, 0);
}
static __device__ inline void khronos_opencl1_base__zzprivate_residual_mix_tq(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                                              uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                              uint64_t d, const float* table) {
    khronos_opencl1_base__zzprivate_residual_mix_any(residual, scores, 0, codes, scales, query_heads, key_value_heads, head_dimension, length, d, table);
}

/* ⭐ …AND OVER A LONG TIER, ITS CHUNKS AT ONCE (NN-274): nn's mix sums each element in chunks of 256, so a chunk's sum is an item
 *   of its own — an item a (head, chunk, element), its chunk's terms in turn, as the pass above adds them, into card memory
 *   the door keeps — then an item a (head, element) adding its chunks' sums in turn into `acc`: the same terms in the same
 *   order as the pass above, so the same bits, a chunk's items where it had a chain. */
static __device__ inline void khronos_opencl1_base__zzprivate_mix_tq_chunks(float* part, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                                            uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                            uint64_t d, const float* table) {
    const uint64_t group = query_heads / key_value_heads, row_bytes = nn__turboquant__row_bytes(d, head_dimension);
    const uint64_t chunks = (length + NN__ATTENTION__SUM_CHUNK - 1u) / NN__ATTENTION__SUM_CHUNK;
    const uint32_t D = (uint32_t)d, per = 16u / D, mask = (1u << D) - 1u;
    const float* levels = table + (d == 8u ? 0u : 256u);
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < query_heads * chunks * head_dimension;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t e = it % head_dimension, rest = it / head_dimension, c = rest % chunks, h = rest / chunks, g = h / group;
        const uint64_t t0 = c * NN__ATTENTION__SUM_CHUNK, t1 = length - t0 < NN__ATTENTION__SUM_CHUNK ? length : t0 + NN__ATTENTION__SUM_CHUNK;
        const uint64_t at = (e / per) * 2u, stride = key_value_heads * row_bytes;
        const uint32_t shift = D * (uint32_t)(e % per);
        const float* ph = scores + h * length + t0;
        const uint8_t* cc = codes + (t0 * key_value_heads + g) * row_bytes + at;
        const uint16_t* sc = scales + t0 * key_value_heads + g;
        float sum = 0.0f;
        for (uint64_t t = t0; t < t1; ++t) {
            const uint32_t unit = (uint32_t)cc[0] | ((uint32_t)cc[1] << 8);
            sum = nn_base__float__multiply_add(*ph, nn__silicon__half_to_float(*sc) * levels[(unit >> shift) & mask], sum);
            ++ph;
            cc += stride;
            sc += key_value_heads;
        }
        part[it] = sum;
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_mix_chunks_add(float* residual, const float* part, uint64_t query_heads, uint64_t head_dimension,
                                                                             uint64_t length) {
    const uint64_t chunks = (length + NN__ATTENTION__SUM_CHUNK - 1u) / NN__ATTENTION__SUM_CHUNK;
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < query_heads * head_dimension;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t e = it % head_dimension, h = it / head_dimension;
        const float* pc = part + h * chunks * head_dimension + e;
        float sum = 0.0f;
        for (uint64_t c = 0u; c < chunks; ++c) sum = nn_base__attention__sum_in_order(sum, c, pc[c * head_dimension]);
        residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 2u + e] = sum;
    }
}

/* ⭐ A ONE-QUERY ATTENTION'S MIX — nn's `nn__vector__attention_mix`, an item a (query head, element): each element's sum the positions
 *   one after another from the first, nn's expression, so nn's bits. nn gives a head a block and its lanes the elements,
 *   each a chain down the whole cache with one read in flight; here `KHRONOS_OPENCL1_BASE__MIX_AHEAD` positions' weights
 *   and values are read before their products are added, in order. */
#define KHRONOS_OPENCL1_BASE__MIX_AHEAD 32u
static __device__ inline void khronos_opencl1_base__zzprivate_mix(uint16_t* out, const float* scores, const uint16_t* vector, uint64_t query_heads,
                                                                  uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, unsigned int* overflowed) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < query_heads * head_dimension;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t h = it / head_dimension, e = it % head_dimension;
        const float* ph = scores + h * length;
        const uint16_t* vh = vector + (h / group) * head_dimension + e;
        float sum = 0.0f;
        /* in nn's chunks: within each, a position's value a row on (the pointer steps, no index multiplied), read ahead */
        for (uint64_t c0 = 0u; c0 < length; c0 += NN__ATTENTION__SUM_CHUNK) {
        const uint64_t c1 = length - c0 < NN__ATTENTION__SUM_CHUNK ? length : c0 + NN__ATTENTION__SUM_CHUNK;
        float part = 0.0f;
        uint64_t t = c0;
        for (; t + KHRONOS_OPENCL1_BASE__MIX_AHEAD <= c1; t += KHRONOS_OPENCL1_BASE__MIX_AHEAD) {
            float w[KHRONOS_OPENCL1_BASE__MIX_AHEAD], x[KHRONOS_OPENCL1_BASE__MIX_AHEAD];
            for (uint32_t j = 0u; j < KHRONOS_OPENCL1_BASE__MIX_AHEAD; ++j) {
                w[j] = ph[j];
                x[j] = nn__silicon__half_to_float(*vh);
                vh += row;
            }
            ph += KHRONOS_OPENCL1_BASE__MIX_AHEAD;
            for (uint32_t j = 0u; j < KHRONOS_OPENCL1_BASE__MIX_AHEAD; ++j) part = nn_base__float__multiply_add(w[j], x[j], part);
        }
        for (; t < c1; ++t) {
            part = nn_base__float__multiply_add(*ph, nn__silicon__half_to_float(*vh), part);
            ++ph;
            vh += row;
        }
        sum = nn_base__attention__sum_in_order(sum, c0 / NN__ATTENTION__SUM_CHUNK, part);
        }
        out[h * head_dimension + e] = nn_base__half__from_float(sum, overflowed);
    }
}

/* ⭐ THE `k` LARGEST OF A LONG VECTOR — a vocabulary's logits, for a sampler: nn's `top_k`, its picks and weights to the bit.
 *   nn's `k` rounds each read every value: 20 rounds over 248,320 logits are 20 passes over half a megabyte, on one block.
 *   Here two passes do it, with no memory shared but the folds' scratch:
 *   ① each lane's largest value (a NaN never one), in its registers;
 *   ② a BAR, the largest half that at least `k` lanes' largest reach — sixteen folds bisecting the halves in order, each
 *     counting the lanes at or above — so `k` values reach it and every pick is at or above it (every valid value where
 *     fewer than `k` lanes hold one);
 *   ③ each lane's values at or above the bar, the `k` largest of them kept largest first and of equal values the first
 *     index first — the order nn's rounds take them in;
 *   ④ nn's `k` rounds over the lanes' heads alone: the largest head and the first index holding it, by nn's two folds, and
 *     the lane that held it moves to its next. A lane's `k` cover every one of its values the rounds can take, since no
 *     round takes more than `k`, so each round is nn's, and so are the picks; the weights are nn's expressions over them
 *     in their order. One block, 256 lanes, as nn's door. */
#define KHRONOS_OPENCL1_BASE__TOP_K_RUN 16u              /* a lane's reads in flight */
/* A half from its place in the halves' order (the largest last, a NaN past either end). */
static __device__ inline float khronos_opencl1_base__zzprivate_top_k_level(uint32_t order) {
    return nn__silicon__half_to_float((uint16_t)((order & 0x8000u) != 0u ? (order & 0x7FFFu) : (~order & 0xFFFFu)));
}
static __device__ inline void khronos_opencl1_base__zzprivate_top_k(uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x,
                                                                    uint64_t length, uint64_t k) {
    if (nn__silicon__block() != 0u) return;
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    const uint64_t RUN = KHRONOS_OPENCL1_BASE__TOP_K_RUN;
    /* ① */
    bool any = false;
    float most = -NN__KERNELS__INFINITY;
    for (uint64_t i0 = lane; i0 < length; i0 += RUN * lanes) {
        float v[16];
        for (uint64_t u = 0u; u < RUN; ++u) v[u] = i0 + u * lanes < length ? nn__silicon__half_to_float(x[i0 + u * lanes]) : 0.0f;
        for (uint64_t u = 0u; u < RUN; ++u)
            if (i0 + u * lanes < length && v[u] == v[u]) {
                if (!any || v[u] > most) most = v[u];
                any = true;
            }
    }
    /* ② the halves' order from -inf (0x03FF) to +inf (0xFC00): the largest place whose half `k` lanes' largest reach */
    uint32_t lo = 0x03FFu, hi = 0xFC00u;
    if (nn__silicon__lanes_sum(any ? 1.0f : 0.0f) >= (float)k)
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo + 1u) / 2u;
            const float level = khronos_opencl1_base__zzprivate_top_k_level(mid);
            if (nn__silicon__lanes_sum(any && most >= level ? 1.0f : 0.0f) >= (float)k) lo = mid;
            else hi = mid - 1u;
        }
    const float bar = khronos_opencl1_base__zzprivate_top_k_level(lo);
    /* ③ */
    float held_v[64];
    uint32_t held_i[64];
    uint64_t count = 0u;
    if (any && most >= bar)
        for (uint64_t i0 = lane; i0 < length; i0 += RUN * lanes) {
            float v[16];
            for (uint64_t u = 0u; u < RUN; ++u) v[u] = i0 + u * lanes < length ? nn__silicon__half_to_float(x[i0 + u * lanes]) : 0.0f;
            for (uint64_t u = 0u; u < RUN; ++u) {
                if (i0 + u * lanes >= length || v[u] != v[u] || !(v[u] >= bar) || (count == k && !(v[u] > held_v[k - 1u]))) continue;
                uint64_t p = count < k ? count : k - 1u;    /* full, the last is dropped */
                while (p > 0u && v[u] > held_v[p - 1u]) { held_v[p] = held_v[p - 1u]; held_i[p] = held_i[p - 1u]; --p; }
                held_v[p] = v[u];
                held_i[p] = (uint32_t)(i0 + u * lanes);
                if (count < k) ++count;
            }
        }
    /* ④ */
    uint64_t chosen[64];
    float chosen_v[64];
    uint64_t next = 0u;
    for (uint64_t r = 0u; r < k; ++r) {
        const bool has = next < count;
        const float mine = has ? held_v[next] : -NN__KERNELS__INFINITY;
        const float top = nn__silicon__lanes_max(mine);
        const float first = nn__silicon__lanes_max(has && mine == top ? -(float)held_i[next] : -NN__KERNELS__INFINITY);
        chosen[r] = first == -NN__KERNELS__INFINITY ? length : (uint64_t)(-first);
        chosen_v[r] = top;
        if (has && (uint64_t)held_i[next] == chosen[r]) ++next;
    }
    if (lane != 0u) return;
    float sum = 0.0f;
    for (uint64_t r = 0u; r < k; ++r) sum += nn__silicon__expf(chosen_v[r] - chosen_v[0]);
    for (uint64_t r = 0u; r < k; ++r) {
        values[r * stride] = chosen[r];
        weights[r] = nn_base__half__from_float(nn__silicon__expf(chosen_v[r] - chosen_v[0]) / sum, 0);   /* in [0, 1]: no overflow */
    }
}

/* ⭐ THE ROTATION ROW BY ROW IN THE PACK'S LADDER — nn's `nn__matrix__hadamard_ladder`: each row of `cols` in blocks of 512, then a
 *   256 and a 128 for what is left, each block's signs from the vector's start, a block of 256 lanes a block of a row as
 *   `rotate` above makes a vector's — every row's blocks in one launch, where nn's body gives a lane an output and `b`
 *   terms. The butterfly's order, within the bench's bound of nn's. `out` apart from `in` (▶ the door). */
static __device__ inline void khronos_opencl1_base__zzprivate_rotate_rows(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t columns,
                                                                          uint64_t rows, unsigned int* overflowed) {
    const uint64_t B = NN__HADAMARD__WHOLE_BELOW, whole = (columns / B) * B, rest = columns - whole;
    const uint64_t per = whole / B + (rest >= 256u ? 1u : 0u) + (rest % 256u != 0u ? 1u : 0u);
    const uint32_t l = (uint32_t)nn__silicon__lane();
    for (uint64_t u = nn__silicon__block(); u < rows * per; u += nn__silicon__blocks()) {
        const uint64_t row = u / per, k = u - row * per;
        uint64_t a = k * B, b = B;
        if (a >= whole) {
            if (rest >= 256u && a == whole) b = 256u;
            else { a = whole + (rest >= 256u ? 256u : 0u); b = 128u; }
        }
        a += row * columns;
        const float norm = 1.0f / nn__silicon__sqrtf((float)b);
        if (b == B) {
            const float lo = l < 256u ? nn__silicon__half_to_float(in[a + l]) * nn__silicon__half_to_float(sign[l]) : 0.0f;
            const float hi = l < 256u ? nn__silicon__half_to_float(in[a + 256u + l]) * nn__silicon__half_to_float(sign[256u + l]) : 0.0f;
            const float y0 = khronos_opencl1_base__zzpackage_lanes_hadamard(lo + hi, 256u), y1 = khronos_opencl1_base__zzpackage_lanes_hadamard(lo - hi, 256u);
            if (l < 256u) {
                out[a + l] = nn_base__half__from_float(y0 * norm, overflowed);
                out[a + 256u + l] = nn_base__half__from_float(y1 * norm, overflowed);
            }
        } else {
            const float v = l < b ? nn__silicon__half_to_float(in[a + l]) * nn__silicon__half_to_float(sign[l]) : 0.0f;
            const float y = khronos_opencl1_base__zzpackage_lanes_hadamard(v, (uint32_t)b);
            if (l < b) out[a + l] = nn_base__half__from_float(y * norm, overflowed);
        }
    }
}

/* ⭐ THE ROTATION IN SMALL BLOCKS — nn's `nn__vector__hadamard_blocks` at a block of 2 to 256 (Inkling 2's message gate rotates a rank of
 *   64): a block of 256 lanes takes 256 elements, `256 / block` blocks of them at once, each run of `block` lanes the
 *   butterfly (`lanes_hadamard`); `inverse` signs the outputs (Rᵀ = S ⊙ H·u) where the forward signs the inputs. nn's body
 *   gives a lane an output and `block` terms. The butterfly's order, within the bench's bound of nn's. `out` apart from
 *   `in`, as nn's door asks. */
static __device__ inline void khronos_opencl1_base__zzprivate_rotate_blocks(uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t length,
                                                                            uint64_t block, uint64_t inverse, unsigned int* overflowed) {
    const uint32_t l = (uint32_t)nn__silicon__lane();
    const uint64_t r = l % block;
    const float norm = 1.0f / nn__silicon__sqrtf((float)(uint32_t)block), s = nn__silicon__half_to_float(sign[r]);
    for (uint64_t base = (uint64_t)nn__silicon__block() * 256u; base < length; base += (uint64_t)nn__silicon__blocks() * 256u) {
        const uint64_t i = base + l;
        float v = i < length ? nn__silicon__half_to_float(in[i]) : 0.0f;
        if (inverse == 0u) v *= s;
        float y = khronos_opencl1_base__zzpackage_lanes_hadamard(v, (uint32_t)block) * norm;
        if (inverse != 0u) y *= s;
        if (i < length) out[i] = nn_base__half__from_float(y, overflowed);
    }
}

/* ⭐ NN-272's A AT 4 BITS — nn's `…_grouped_int8_tq4_tqfp16_fp16` and `…_grouped_sum_int8_tq4_tqfp16_fp16` (▶ nn's kernels.cuh,
 *   "THE EXPERTS' PRODUCTS IN INTEGERS WHOLE"): a row's `Σ q · level` an int32, the same in any order, so a run of 16 lanes
 *   a row's sixteen-byte stretches, four columns a `dot4` (`dp4a` where the card has it), the run's integers folded
 *   (`lanes_sum_each_int`). EVERY OUTPUT IS nn's TO THE BIT: the integers are, and the float steps — the quantising
 *   (`a_quantise`) and a row's value (`a_value`) — are nn's expressions with no product fused into the add after it; `127 / m`
 *   and `m / 127` are not divided here but looked up, made on the host for every half (`quotients`, ▶ doors.cuh), since
 *   OpenCL C 1.2's division need not round as nn's host does. A lane quantises its columns of `x` once for the run's `R`
 *   rows; a byte of codes is its two columns' int8 levels through `pairs` (256 words in the card's memory). */
static __device__ inline uint32_t khronos_opencl1_base__zzprivate_a_largest(const uint16_t* values, uint64_t columns) {
    uint32_t mx = 0u;
    for (uint64_t c = nn__silicon__lane(); c < columns; c += nn__silicon__lanes()) {
        const uint32_t m = (uint32_t)values[c] & 0x7FFFu;
        if (m > mx && m < 0x7C00u) mx = m;                     /* infinities and NaNs are not a scale */
    }
    return (uint32_t)nn__silicon__lanes_max((float)mx);         /* the bits as a float: exact under 2^24 */
}
/* A lane's 32 columns from `xs`, quantised: eight words, four columns a word, the first the low byte. */
static __device__ inline void khronos_opencl1_base__zzprivate_a_stage(uint32_t* qw, const uint16_t* xs, float inverse) {
    for (uint64_t w = 0u; w < 8u; ++w)
        qw[w] = khronos_opencl1_base__zzpackage_a_quantise(xs[4u * w], inverse) | (khronos_opencl1_base__zzpackage_a_quantise(xs[4u * w + 1u], inverse) << 8)
              | (khronos_opencl1_base__zzpackage_a_quantise(xs[4u * w + 2u], inverse) << 16)
              | (khronos_opencl1_base__zzpackage_a_quantise(xs[4u * w + 3u], inverse) << 24);
}
/* Sixteen bytes of codes (four words) against a lane's eight staged words: onto `acc`. */
static __device__ inline int32_t khronos_opencl1_base__zzprivate_a_dot(const uint32_t* cw, const uint32_t* qw, const uint16_t* pairs, int32_t acc) {
    for (uint64_t q = 0u; q < 4u; ++q) {
        const uint32_t b = cw[q];
        const uint32_t l0 = (uint32_t)pairs[b & 0xFFu] | ((uint32_t)pairs[(b >> 8) & 0xFFu] << 16);
        const uint32_t l1 = (uint32_t)pairs[(b >> 16) & 0xFFu] | ((uint32_t)pairs[b >> 24] << 16);
        acc = khronos_opencl1_base__zzpackage_dot4(l0, qw[2u * q], acc);
        acc = khronos_opencl1_base__zzpackage_dot4(l1, qw[2u * q + 1u], acc);
    }
    return acc;
}
static __device__ inline uint16_t khronos_opencl1_base__zzprivate_a_scale(const uint8_t* lut, uint64_t r) {
    return (uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8));
}
/* The gates and ups: every group's rows one list, a run `R` of them. */
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv_rows(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                          const uint16_t* pairs, const float* quotients, float third,
                                                                          unsigned int* overflowed, const uint64_t R) {
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__GEMV_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t span = runs * R, row_bytes = columns / 2u;
    const uint32_t bits = khronos_opencl1_base__zzprivate_a_largest(values, columns);
    const float inverse = quotients[bits], c = quotients[32768u + bits];
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) units += (gate.rows[i] + span - 1u) / span;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        uint64_t i = 0u, first = 0u;
        while (u >= first + (gate.rows[i] + span - 1u) / span) { first += (gate.rows[i] + span - 1u) / span; ++i; }
        const uint64_t r0 = (u - first) * span + (lane / W) * R, rows = gate.rows[i];
        const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[i] + r0 * row_bytes;
        int32_t part[4];
        for (uint64_t k = 0u; k < R; ++k) part[k] = 0;
        for (uint64_t at = 16u * j; at < row_bytes; at += 16u * W) {
            uint32_t qw[8];
            khronos_opencl1_base__zzprivate_a_stage(qw, values + at * 2u, inverse);
            for (uint64_t k = 0u; k < R; ++k)
                if (r0 + k < rows) part[k] = khronos_opencl1_base__zzprivate_a_dot((const uint32_t*)(codes + k * row_bytes + at), qw, pairs, part[k]);
        }
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            const int32_t sum = khronos_opencl1_base__zzpackage_lanes_sum_each_int(r < rows ? part[k] : 0, (uint32_t)W);
            if (j == 0u && r < rows)
                out[gate.out_at[i] + r] = nn_base__half__from_float(
                    khronos_opencl1_base__zzpackage_a_value(sum, c, khronos_opencl1_base__zzprivate_a_scale((const uint8_t*)(uintptr_t)gate.luts[i], r), third),
                    overflowed);
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                     const uint16_t* pairs, const float* quotients, float third, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_a_gemv_rows(out, gate, values, columns, pairs, quotients, third, overflowed, 1u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv2(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                      const uint16_t* pairs, const float* quotients, float third, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_a_gemv_rows(out, gate, values, columns, pairs, quotients, third, overflowed, 2u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv4(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                      const uint16_t* pairs, const float* quotients, float third, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_a_gemv_rows(out, gate, values, columns, pairs, quotients, third, overflowed, 4u);
}
/* The downs, weighted, onto the residual: a run `R` rows, each group's integers folded, then its value times its weight
 *   added to the row's sum in the groups' order from 0 — the product and the add each rounded by itself (nn's
 *   `nn_base__float__*`) — the residual added once, as nn's body. `residual` may be `out`: a row's one writer reads its
 *   element first. With `products`, each pick's product in its slot instead (`…_grouped_products_…`). */
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv_sum_rows(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                              const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                              uint64_t columns, const uint16_t* pairs, const float* quotients,
                                                                              float third, unsigned int* overflowed, float* products, const uint64_t R) {
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__GEMV_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t span = runs * R, units = (rows + span - 1u) / span, row_bytes = columns / 2u;
    uint32_t bits[NN__MATRIX_GROUPS__MAX];
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i)
        bits[i] = khronos_opencl1_base__zzprivate_a_largest(values + i * columns, columns);
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        const uint64_t r0 = u * span + (lane / W) * R;
        float acc[4];
        for (uint64_t k = 0u; k < R; ++k) acc[k] = 0.0f;
        for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
            const float inverse = quotients[bits[i]], c = quotients[32768u + bits[i]];
            const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[i] + r0 * row_bytes;
            const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
            const float wi = nn__silicon__half_to_float(weight[gate.out_at[i]]);
            int32_t part[4];
            for (uint64_t k = 0u; k < R; ++k) part[k] = 0;
            for (uint64_t at = 16u * j; at < row_bytes; at += 16u * W) {
                uint32_t qw[8];
                khronos_opencl1_base__zzprivate_a_stage(qw, values + i * columns + at * 2u, inverse);
                for (uint64_t k = 0u; k < R; ++k)
                    if (r0 + k < rows) part[k] = khronos_opencl1_base__zzprivate_a_dot((const uint32_t*)(codes + k * row_bytes + at), qw, pairs, part[k]);
            }
            for (uint64_t k = 0u; k < R; ++k) {
                const uint64_t r = r0 + k;
                const int32_t sum = khronos_opencl1_base__zzpackage_lanes_sum_each_int(r < rows ? part[k] : 0, (uint32_t)W);
                if (j == 0u && r < rows) {
                    const float pr = nn_base__float__multiply(khronos_opencl1_base__zzpackage_a_value(sum, c, khronos_opencl1_base__zzprivate_a_scale(lut, r), third), wi);
                    if (products) products[gate.out_at[i] * rows + r] = pr;
                    else acc[k] = nn_base__float__add(acc[k], pr);
                }
            }
        }
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            if (j == 0u && r < rows && !products) out[r] = nn_base__half__from_float(nn__silicon__half_to_float(residual[r]) + acc[k], overflowed);
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv_sum(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                                         const uint16_t* residual, uint64_t rows, uint64_t columns, const uint16_t* pairs,
                                                                         const float* quotients, float third, unsigned int* overflowed, float* products) {
    khronos_opencl1_base__zzprivate_a_gemv_sum_rows(out, gate, values, weight, residual, rows, columns, pairs, quotients, third, overflowed, products, 1u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv_sum2(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                                          const uint16_t* residual, uint64_t rows, uint64_t columns, const uint16_t* pairs,
                                                                          const float* quotients, float third, unsigned int* overflowed, float* products) {
    khronos_opencl1_base__zzprivate_a_gemv_sum_rows(out, gate, values, weight, residual, rows, columns, pairs, quotients, third, overflowed, products, 2u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv_sum4(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                                          const uint16_t* residual, uint64_t rows, uint64_t columns, const uint16_t* pairs,
                                                                          const float* quotients, float third, unsigned int* overflowed, float* products) {
    khronos_opencl1_base__zzprivate_a_gemv_sum_rows(out, gate, values, weight, residual, rows, columns, pairs, quotients, third, overflowed, products, 4u);
}

/* ⭐ …AND THE PROMPT'S GEMM, A AT 4 BITS — nn's `…_grouped_pairs_int8_tq4_tqfp16_fp16` and `nn__expert__rows_sum_int8_tq4`, in two launches. Here
 *   a lane cannot keep a staged vector for the rows after its own, so each pair's vector is quantised once first, a block a
 *   pair (`a_quantise_rows`: its largest's bits at `bits[j]`, its int8 values at `q + j · columns`, in the card's memory the
 *   door keeps), and the GEMM is integers alone: a run of 16 lanes a weight row and `A_P` pairs, each sixteen bytes of codes
 *   turned into levels once for all of them, each pair's 32 values two sixteen-byte reads, the run's integers folded. A
 *   pair's value is nn's (`a_value`): written as a half (`SUM` 0), or added (each step rounded) onto its out-row's running sum with the pair's
 *   weight (`SUM` 1), each out-row written by the one lane holding it. A row past `held` adds nothing. */
#define KHRONOS_OPENCL1_BASE__A_P 4u
static __device__ inline void khronos_opencl1_base__zzprivate_a_quantise_rows(uint8_t* q, uint32_t* bits, const uint16_t* values, const uint32_t* rows,
                                                                              uint64_t count, uint64_t columns, const float* quotients) {
    for (uint64_t j = nn__silicon__block(); j < count; j += nn__silicon__blocks()) {
        const uint16_t* x = values + (uint64_t)rows[2u * j] * columns;
        const uint32_t b = khronos_opencl1_base__zzprivate_a_largest(x, columns);
        const float inverse = quotients[b];
        uint32_t* qj = (uint32_t*)(void*)(q + j * columns);
        for (uint64_t w = nn__silicon__lane(); w < columns / 4u; w += nn__silicon__lanes())
            qj[w] = khronos_opencl1_base__zzpackage_a_quantise(x[4u * w], inverse) | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 1u], inverse) << 8)
                  | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 2u], inverse) << 16)
                  | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 3u], inverse) << 24);
        if (nn__silicon__lane() == 0u) bits[j] = b;
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemm_of(uint16_t* out, float* acc, const uint8_t* weights, const uint8_t* scales,
                                                                        const uint8_t* q, const uint32_t* bits, const uint32_t* rows, const uint16_t* weight,
                                                                        uint64_t count, uint64_t out_rows, uint64_t columns, uint64_t held,
                                                                        const uint16_t* pairs, const float* quotients, float third,
                                                                        unsigned int* overflowed, const uint32_t SUM) {
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__GEMV_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t P = KHRONOS_OPENCL1_BASE__A_P, tiles = (count + P - 1u) / P, items = out_rows * tiles, row_bytes = columns / 2u;
    /* every lane of a block walks the same items, so every run reaches every fold; an item past the last is made, not written */
    for (uint64_t first = nn__silicon__block() * runs; first < items; first += nn__silicon__blocks() * runs) {
        const uint64_t it = first + lane / W, r = it / tiles, p0 = (it % tiles) * P;
        const bool real = it < items && r < held;
        const uint8_t* row = weights + (real ? r : 0u) * row_bytes;
        int32_t part[4];
        for (uint64_t p = 0u; p < P; ++p) part[p] = 0;
        if (real)
            for (uint64_t at = 16u * j; at < row_bytes; at += 16u * W) {
                const uint32_t* cw = (const uint32_t*)(row + at);
                uint32_t lv[8];
                for (uint64_t g = 0u; g < 4u; ++g) {
                    const uint32_t b = cw[g];
                    lv[2u * g] = (uint32_t)pairs[b & 0xFFu] | ((uint32_t)pairs[(b >> 8) & 0xFFu] << 16);
                    lv[2u * g + 1u] = (uint32_t)pairs[(b >> 16) & 0xFFu] | ((uint32_t)pairs[b >> 24] << 16);
                }
                for (uint64_t p = 0u; p < P; ++p) {
                    if (p0 + p >= count) break;
                    const uint32_t* qw = (const uint32_t*)(q + (p0 + p) * columns + at * 2u);
                    int32_t a = part[p];
                    for (uint64_t w = 0u; w < 8u; ++w) a = khronos_opencl1_base__zzpackage_dot4(lv[w], qw[w], a);
                    part[p] = a;
                }
            }
        for (uint64_t p = 0u; p < P; ++p) {
            const int32_t sum = khronos_opencl1_base__zzpackage_lanes_sum_each_int(part[p], (uint32_t)W);
            if (j != 0u || !real || p0 + p >= count) continue;
            const uint64_t jj = p0 + p, at = (uint64_t)rows[2u * jj + 1u] * out_rows + r;
            const float v = khronos_opencl1_base__zzpackage_a_value(sum, quotients[32768u + bits[jj]], khronos_opencl1_base__zzprivate_a_scale(scales, r), third);
            if (SUM) acc[at] = nn_base__float__add(acc[at], nn_base__float__multiply(v, nn__silicon__half_to_float(weight[rows[2u * jj]])));
            else out[at] = nn_base__half__from_float(v, overflowed);
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemm(uint16_t* out, const uint8_t* weights, const uint8_t* scales, const uint8_t* q,
                                                                     const uint32_t* bits, const uint32_t* rows, uint64_t count, uint64_t out_rows,
                                                                     uint64_t columns, const uint16_t* pairs, const float* quotients, float third,
                                                                     unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_a_gemm_of(out, 0, weights, scales, q, bits, rows, 0, count, out_rows, columns, 0xFFFFFFFFFFFFFFFFull, pairs, quotients,
                                              third, overflowed, 0u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemm_sum(float* acc, const uint8_t* weights, const uint8_t* scales, const uint8_t* q,
                                                                         const uint32_t* bits, const uint32_t* rows, const uint16_t* weight, uint64_t count,
                                                                         uint64_t out_rows, uint64_t columns, uint64_t held, const uint16_t* pairs,
                                                                         const float* quotients, float third) {
    khronos_opencl1_base__zzprivate_a_gemm_of(0, acc, weights, scales, q, bits, rows, weight, count, out_rows, columns, held, pairs, quotients, third, 0,
                                              1u);
}

/* ⭐ THE GEMV OF HALVES — `d` 16, a router's matrix (Inkling 2's 128 × 2,304 an application), no scales:
 *   `out[r] = half(Σ_c W[r][c] · x[c])`. nn's body is the generic gemv, a block a row; here a block is four runs of 64
 *   lanes, a run a row — so a router's 128 rows are 32 blocks — each lane two halves a read through `dot2` and four
 *   sums of its pairs in flight, the runs folded at once (`lanes_sum_each`). The products are nn's, added in this
 *   kernel's order, within the bench's bound of nn's. Columns even, the matrix and `x` on four bytes (▶ the door). */
static __device__ inline void khronos_opencl1_base__zzprivate_gemv16(uint16_t* out, const uint16_t* weight, const uint16_t* values, uint64_t rows,
                                                                     uint64_t columns, unsigned int* overflowed) {
    const uint32_t l = (uint32_t)nn__silicon__lane(), run = l / 64u, j = l % 64u;
    const uint64_t pairs = columns / 2u;
    const uint32_t* x2 = (const uint32_t*)values;
    for (uint64_t r0 = (uint64_t)nn__silicon__block() * 4u; r0 < rows; r0 += (uint64_t)nn__silicon__blocks() * 4u) {
        const uint64_t r = r0 + run;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (r < rows) {
            const uint32_t* row = (const uint32_t*)(weight + r * columns);
            uint64_t c = j;
            for (; c + 192u < pairs; c += 256u) {
                const uint32_t a0 = row[c], a1 = row[c + 64u], a2 = row[c + 128u], a3 = row[c + 192u];
                const uint32_t b0 = x2[c], b1 = x2[c + 64u], b2 = x2[c + 128u], b3 = x2[c + 192u];
                s0 = nn__silicon__dot2(a0, b0, s0);
                s1 = nn__silicon__dot2(a1, b1, s1);
                s2 = nn__silicon__dot2(a2, b2, s2);
                s3 = nn__silicon__dot2(a3, b3, s3);
            }
            for (; c < pairs; c += 64u) s0 = nn__silicon__dot2(row[c], x2[c], s0);
        }
        const float sum = khronos_opencl1_base__zzpackage_lanes_sum_each((s0 + s1) + (s2 + s3), 64u);
        if (r < rows && j == 0u) out[r] = nn_base__half__from_float(sum, overflowed);
    }
}

#define KHRONOS_OPENCL1_BASE__OVERRIDE_ROWS(X) \
    X(khronos_opencl1_base__zzprivate_kda_step, (float* S, const uint16_t* conved, const uint16_t* f, const uint16_t* b, const uint16_t* dt, const uint16_t* a_log, const uint16_t* gate, const uint16_t* w, uint16_t* out, uint64_t heads, float lower, float eps, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_hyper_logits, (float* lg, const uint16_t* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult, float norm_eps)) \
    X(khronos_opencl1_base__zzprivate_hyper_pre4, (uint16_t* out, float* mix, const uint16_t* streams, const uint16_t* base, const uint16_t* scale, uint64_t hidden, uint64_t iters, float eps, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_hyper_pre4_fp32, (float* out, float* mix, const float* streams, const uint16_t* base, const uint16_t* scale, uint64_t hidden, uint64_t iters, float eps)) \
    X(khronos_opencl1_base__zzprivate_scores1, (float* p, const uint16_t* q, const uint16_t* k, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t length)) \
    X(khronos_opencl1_base__zzprivate_scores2, (float* p, const uint16_t* q, const uint16_t* k, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t length)) \
    X(khronos_opencl1_base__zzprivate_scores4, (float* p, const uint16_t* q, const uint16_t* k, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t length)) \
    X(khronos_opencl1_base__zzprivate_gemm4, (uint16_t* out, const uint8_t* weights, uint64_t w_room, const uint8_t* luts, uint64_t l_room, const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t cols, const float* table, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemm8, (uint16_t* out, const uint8_t* weights, uint64_t w_room, const uint8_t* luts, uint64_t l_room, const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t cols, const float* table, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemm_sum4, (float* acc, const uint8_t* weights, uint64_t w_room, const uint8_t* luts, uint64_t l_room, const uint16_t* x, const uint32_t* rows, const uint16_t* w, uint64_t count, uint64_t out_rows, uint64_t cols, const float* table)) \
    X(khronos_opencl1_base__zzprivate_gemm_sum8, (float* acc, const uint8_t* weights, uint64_t w_room, const uint8_t* luts, uint64_t l_room, const uint16_t* x, const uint32_t* rows, const uint16_t* w, uint64_t count, uint64_t out_rows, uint64_t cols, const float* table)) \
    X(khronos_opencl1_base__zzprivate_scores_tq, (float* p, const uint16_t* q, const uint8_t* codes, const uint16_t* scales, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t length, uint64_t d, const float* table)) \
    X(khronos_opencl1_base__zzprivate_residual_weights, (float* p, float* res, uint64_t q_heads, uint64_t head_dim, uint64_t length)) \
    X(khronos_opencl1_base__zzprivate_residual_mix16, (float* res, const float* p, const uint16_t* v, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t length)) \
    X(khronos_opencl1_base__zzprivate_residual_mix_tq, (float* res, const float* p, const uint8_t* codes, const uint16_t* scales, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t length, uint64_t d, const float* table)) \
    X(khronos_opencl1_base__zzprivate_mix, (uint16_t* o, const float* p, const uint16_t* v, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t length, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_hyper_logits_fp32, (float* lg, const float* streams, const uint16_t* fn, uint64_t hidden, uint64_t mult, float norm_eps)) \
    X(khronos_opencl1_base__zzprivate_norm, (uint16_t* o, const uint16_t* x, const uint16_t* w, uint64_t n, float eps, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_norm_fp32, (uint16_t* o, const float* x, const uint16_t* w, uint64_t n, float eps, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_top_k_scored, (uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, const uint16_t* bias, uint64_t n, uint64_t k, float scale, uint64_t score)) \
    X(khronos_opencl1_base__zzprivate_top_k, (uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, uint64_t n, uint64_t k)) \
    X(khronos_opencl1_base__zzprivate_gemv, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv2, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv4, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv_sum, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv_sum2, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv_sum4, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv_narrow, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv2_narrow, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv4_narrow, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv_sum_narrow, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv_sum2_narrow, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv_sum4_narrow, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_rotate, (uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t n, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_rotate_rows, (uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t cols, uint64_t rows, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_rotate_blocks, (uint16_t* out, const uint16_t* in, const uint16_t* sign, uint64_t n, uint64_t block, uint64_t inverse, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv16, (uint16_t* out, const uint16_t* w, const uint16_t* x, uint64_t rows, uint64_t cols, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_a_quantise_rows, (uint8_t* q, uint32_t* bits, const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t cols, const float* quotients)) \
    X(khronos_opencl1_base__zzprivate_a_gemm, (uint16_t* out, const uint8_t* w, const uint8_t* scales, const uint8_t* q, const uint32_t* bits, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_a_gemm_sum, (float* acc, const uint8_t* w, const uint8_t* scales, const uint8_t* q, const uint32_t* bits, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t cols, uint64_t held, const uint16_t* pairs, const float* quotients, float third)) \
    X(khronos_opencl1_base__zzprivate_a_gemv, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_a_gemv2, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_a_gemv4, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_a_gemv_sum, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over, float* products)) \
    X(khronos_opencl1_base__zzprivate_a_gemv_sum2, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over, float* products)) \
    X(khronos_opencl1_base__zzprivate_a_gemv_sum4, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over, float* products)) \
    X(khronos_opencl1_base__zzprivate_scores_tq_rows, (float* scores, const uint16_t* query, const uint8_t* codes, const uint16_t* scales, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t length, uint64_t d, const float* table)) \
    X(khronos_opencl1_base__zzprivate_chunks_top, (float* part, const float* scores, uint64_t q_heads, uint64_t length)) \
    X(khronos_opencl1_base__zzprivate_chunks_head_top, (float* residual, const float* part, uint64_t q_heads, uint64_t head_dim, uint64_t length)) \
    X(khronos_opencl1_base__zzprivate_chunks_exp, (float* part, float* scores, const float* residual, uint64_t q_heads, uint64_t head_dim, uint64_t length)) \
    X(khronos_opencl1_base__zzprivate_chunks_head_sum, (float* residual, const float* part, uint64_t q_heads, uint64_t head_dim, uint64_t length)) \
    X(khronos_opencl1_base__zzprivate_mix_tq_chunks, (float* part, const float* scores, const uint8_t* codes, const uint16_t* scales, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t length, uint64_t d, const float* table)) \
    X(khronos_opencl1_base__zzprivate_mix_chunks_add, (float* residual, const float* part, uint64_t q_heads, uint64_t head_dim, uint64_t length)) \
    X(khronos_opencl1_base__zzprivate_kda_steps, (float* S, const uint16_t* conved, const float* eg, const uint16_t* b, const uint16_t* gate, const uint16_t* w, uint16_t* out, uint64_t heads, float eps, uint64_t rows, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_absorb1, (uint16_t* out, const uint16_t* q, const uint16_t* W, uint64_t heads, uint64_t nope, uint64_t latent, uint64_t stride, float scale, uint64_t rows, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_absorb16, (uint16_t* out, const uint16_t* q, const uint16_t* W, uint64_t heads, uint64_t nope, uint64_t latent, uint64_t stride, float scale, uint64_t rows, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_expand16, (uint16_t* out, const uint16_t* o, const uint16_t* W, uint64_t heads, uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset, uint64_t rows, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_expand32, (uint16_t* out, const uint16_t* o, const uint16_t* W, uint64_t heads, uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset, uint64_t rows, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_index_scores8, (float* scores, uint64_t scores_row, const uint16_t* q, const uint16_t* w, const uint16_t* pooled, uint64_t heads, uint64_t dim, uint64_t len0, uint64_t kpool, uint64_t rows, float scale)) \
    X(khronos_opencl1_base__zzprivate_index_scores16, (float* scores, uint64_t scores_row, const uint16_t* q, const uint16_t* w, const uint16_t* pooled, uint64_t heads, uint64_t dim, uint64_t len0, uint64_t kpool, uint64_t rows, float scale)) \
    X(khronos_opencl1_base__zzprivate_mix_rows8, (uint16_t* o, uint64_t o_row, const float* p, uint64_t p_row, const uint16_t* v, uint64_t v_row, const uint32_t* lens, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rows, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_mix_rows16, (uint16_t* o, uint64_t o_row, const float* p, uint64_t p_row, const uint16_t* v, uint64_t v_row, const uint32_t* lens, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rows, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gather_rows, (uint16_t* out, uint64_t out_row, const uint16_t* src, const uint32_t* index, uint64_t index_row, const uint32_t* counts, uint64_t most, uint64_t row, uint64_t rows)) \
    X(khronos_opencl1_base__zzprivate_convolution_steps, (uint16_t* o, uint16_t* sum, const uint16_t* s, const uint16_t* w, const uint16_t* made, const uint16_t* x, const uint16_t* add, uint64_t width, uint64_t count, uint64_t group, float scale, uint64_t n, uint64_t made_stride, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_convolution_history, (uint16_t* s, const uint16_t* x, uint64_t width, uint64_t count, uint64_t n))

/* ⭐ THE KERNELS THAT READ THROUGH THE READ-ONLY ARENAS — each one whose pointers to `const` reach only memory no lane
 *   writes while it runs: the GEMVs' and the GEMMs' codes, row scales, levels, `x`, weights and rows. `residual` may be
 *   `out`, so its row above makes it a plain pointer, as the weighted GEMM's running sum `acc` is. The generator reads them from the arenas handed a second time,
 *   `const restrict`, on a card built with `KHRONOS_OPENCL1_BASE__READ_ONLY` (▶ nn.cuh, `scripts/opencl1_kernel_source.py`):
 *   NVIDIA's compiler then reads them through the lanes' read-only cache, the one a Pascal card keeps a read of its
 *   memory in. `MEASURED` on a rented GTX 1080 Ti (vast.ai, NVIDIA's OpenCL, driver 580.178.04): the 4-bit
 *   GEMV's loop, its loads as here, 12.3 GB/s of codes through the arenas against 68.6-70.5 through a switch over
 *   read-only ones (measurements/2026-11-09_ocl1_pascal_read_only.md). */
#define KHRONOS_OPENCL1_BASE__READ_ONLY_ROWS(X) \
    X(khronos_opencl1_base__zzprivate_gemv) X(khronos_opencl1_base__zzprivate_gemv2) X(khronos_opencl1_base__zzprivate_gemv4) \
    X(khronos_opencl1_base__zzprivate_gemv_sum) X(khronos_opencl1_base__zzprivate_gemv_sum2) X(khronos_opencl1_base__zzprivate_gemv_sum4) \
    X(khronos_opencl1_base__zzprivate_gemm4) X(khronos_opencl1_base__zzprivate_gemm8) \
    X(khronos_opencl1_base__zzprivate_gemm_sum4) X(khronos_opencl1_base__zzprivate_gemm_sum8) \
    X(khronos_opencl1_base__zzprivate_a_gemv) X(khronos_opencl1_base__zzprivate_a_gemv2) X(khronos_opencl1_base__zzprivate_a_gemv4) \
    X(khronos_opencl1_base__zzprivate_a_gemv_sum) X(khronos_opencl1_base__zzprivate_a_gemv_sum2) X(khronos_opencl1_base__zzprivate_a_gemv_sum4) \
    X(khronos_opencl1_base__zzprivate_a_gemm) X(khronos_opencl1_base__zzprivate_a_gemm_sum)

#endif /* SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_KERNELS_CUH */
