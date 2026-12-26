#ifndef SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_KERNELS_CUH
#define SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_KERNELS_CUH
/* ══ THE OVERRIDES' KERNELS — khronos_opencl1_base ════════════════════════════════════════════════════════════════════
 * The card side of the doors this family runs faster than nn's generic body (▶ doors.cuh beside this). They are written in
 * nn's card dialect, against nn's helpers and the family's lane functions only — no shuffles, which OpenCL C 1.2 does not
 * have, and no block-shared memory but the folds' — and `scripts/opencl1_kernel_source.py` reads this file after nn's card
 * side, works out every pointer's space as it does nn's, and writes a `__kernel` for each row of
 * `KHRONOS_OPENCL1_BASE__OVERRIDE_ROWS`, called `<row>__kernel`, which the doors launch by name. Nothing here is compiled
 * into the family's binary.
 * ⭐ EVERY OUTPUT IS nn's TO THE BIT where nn rules the order (NN-290, ⚖ 2026-12-18 "go with 1a, 2a, the deltanet fma form
 *   and 5" · "go with P=64"): every sum's 4-byte units dealt to 64 partials, each an fma chain from +0, the halving tree —
 *   the GEMVs, the norms, the dots, the logits, KDA's — and the rotations the butterfly, spans rising, 1/√b at the end. A
 *   partial's chain is one lane's; the tree is the lane's own steps and then a fold over lanes whose spans are its last
 *   ones, or the partials pushed as they come (▶ A LONE CHAIN'S TREE). The expert GEMM's sums are its own operation's
 *   (⚖ 2026-12-15), the same products added in the same order as nn's card body with every sum across a block nn's fold
 *   over the same lanes. The two-input gemv runs the one-input kernel an input at a time, so its answers are the
 *   one-input door's bytes. What is the family's own is what a lane keeps between rows and how many outputs a block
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

/* ⭐ A LONE CHAIN'S TREE AS ITS PARTIALS COME (NN-290's 1a): partials made one after another in the order 0, 32, 16, 48, 8, …
 *   (partial `reversed(n)` n-th, its six bits reversed) and each pushed — every pair, quad, … added as soon as it is whole,
 *   the lower first — leave the halving tree's sum in `stack[0]` after the 64th: tree step h adds partial i + partial i + h,
 *   and in this order those two are neighbours of the same height. Seven floats a sum where the tree holds 64. */
static __device__ inline uint32_t khronos_opencl1_base__zzprivate_reversed(uint32_t n) {
    return ((n & 1u) << 5) | ((n & 2u) << 3) | ((n & 4u) << 1) | ((n & 8u) >> 1) | ((n & 16u) >> 3) | ((n & 32u) >> 5);
}

/* ⭐ KDA's SUMS IN nn's ORDER AT A HEAD OF 128 (NN-290's 1a, ▶ nn's `nn__kda__zzprivate_step_head`), a block of 128 lanes a
 *   head and lane `j` column `j`:
 *   · |v|² of a head's 128 halves — 64 units of two, unit u partial u: lane u below 64 makes its unit's chain, and the
 *     block's fold (spans 64 … 1, the upper lanes' +0 first) is the halving tree; every lane has it
 *   · (Sᵀk)_j and o_j — a float term a unit, partial p terms p and p + 64, fma(t_{p+64}, ·, fma(t_p, ·, +0)), then the tree,
 *     in the lane's private memory; the update S_ij ← fma(k_i · inv_k, δ_j, S_ij), its product rounded first
 *   · the readout's squares — the lanes' own halves, unit u lanes 2u and 2u + 1: a fold over each pair (two exact squares
 *     rounded once, as the unit's chain), then the block's over the even lanes, the tree as above */
static __device__ inline float khronos_opencl1_base__zzprivate_kda_norm(const uint16_t* v) {
    const uint64_t u = nn__silicon__lane();
    float part = 0.0f;
    if (u < 64u) {
        const float a = nn__silicon__half_to_float(v[2u * u]), b = nn__silicon__half_to_float(v[2u * u + 1u]);
        part = nn_base__float__multiply_add(b, b, nn_base__float__multiply_add(a, a, 0.0f));
    }
    return nn__silicon__lanes_sum(part);
}
static __device__ inline float khronos_opencl1_base__zzprivate_kda_tree(float* p) {
    for (uint32_t h = 16u; h >= 1u; h /= 2u)
        for (uint32_t i = 0u; i < h; ++i) p[i] = nn_base__float__add(p[i], p[i + h]);
    return p[0];
}
static __device__ inline float khronos_opencl1_base__zzprivate_kda_column(float* col, const uint16_t* q, const uint16_t* k, float vj, float beta,
                                                                          float inv_k) {
    float p[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float lo = nn_base__float__multiply_add(nn_base__float__multiply(col[i + 64u], nn__silicon__half_to_float(k[i + 64u])), inv_k,
                         nn_base__float__multiply_add(nn_base__float__multiply(col[i], nn__silicon__half_to_float(k[i])), inv_k, 0.0f));
        const float hi = nn_base__float__multiply_add(nn_base__float__multiply(col[i + 96u], nn__silicon__half_to_float(k[i + 96u])), inv_k,
                         nn_base__float__multiply_add(nn_base__float__multiply(col[i + 32u], nn__silicon__half_to_float(k[i + 32u])), inv_k, 0.0f));
        p[i] = nn_base__float__add(lo, hi);
    }
    const float delta = nn_base__float__multiply(nn_base__float__add(vj, -khronos_opencl1_base__zzprivate_kda_tree(p)), beta);
    for (uint32_t i = 0u; i < 128u; ++i)
        col[i] = nn_base__float__multiply_add(nn_base__float__multiply(nn__silicon__half_to_float(k[i]), inv_k), delta, col[i]);
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float lo = nn_base__float__multiply_add(col[i + 64u], nn__silicon__half_to_float(q[i + 64u]),
                         nn_base__float__multiply_add(col[i], nn__silicon__half_to_float(q[i]), 0.0f));
        const float hi = nn_base__float__multiply_add(col[i + 96u], nn__silicon__half_to_float(q[i + 96u]),
                         nn_base__float__multiply_add(col[i + 32u], nn__silicon__half_to_float(q[i + 32u]), 0.0f));
        p[i] = nn_base__float__add(lo, hi);
    }
    return khronos_opencl1_base__zzprivate_kda_tree(p);
}
static __device__ inline float khronos_opencl1_base__zzprivate_kda_readout(float oj) {
    const float unit = khronos_opencl1_base__zzpackage_lanes_sum_each(nn_base__float__multiply(oj, oj), 2u);
    return nn__silicon__lanes_sum(nn__silicon__lane() % 2u == 0u ? unit : 0.0f);
}

/* ⭐ KDA's STEPS OVER A PROMPT'S ROWS AT A HEAD OF 128 — nn's `nn__matrix__attention_kimi_delta_step_decayed`, a block a head and a lane a column,
 *   its sums nn's (▶ above): nn's bytes. */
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
            const float inv_q = 1.0f / nn__silicon__sqrtf(khronos_opencl1_base__zzprivate_kda_norm(q) + 1e-6f) / nn__silicon__sqrtf((float)D);
            const float inv_k = 1.0f / nn__silicon__sqrtf(khronos_opencl1_base__zzprivate_kda_norm(k) + 1e-6f);
            for (uint64_t i = 0u; i < D; ++i) col[i] *= e[i];
            const float o = khronos_opencl1_base__zzprivate_kda_column(col, q, k, nn__silicon__half_to_float(vs[r + j]), beta, inv_k);
            const float oj = nn__silicon__half_to_float(nn_base__half__from_float(o * inv_q, overflowed));   /* rounded, as nn's readout is */
            const float scale = 1.0f / nn__silicon__sqrtf(khronos_opencl1_base__zzprivate_kda_readout(oj) / (float)D + epsilon);
            const float gz = nn__silicon__half_to_float(gate[r + j]);
            out[r + j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(weight[j]) / (1.0f + nn__silicon__expf(-gz)), overflowed);
        }
        for (uint64_t i = 0u; i < D; ++i) Sh[i * D + j] = col[i];
    }
}

/* ⭐ MLA's ABSORB — nn's `absorb` and `absorb_rows`: an item a head's `lanes` columns over `R` rows, a lane a column, its sums
 *   `Σᵢ W[i][c] · q[i]` nn's (1a: units of two halves, unit u partial u mod 64, each a chain of fused multiply-adds from +0,
 *   then the tree — ▶ nn's `nn__attention__zzprivate_absorb_head`, here as its partials come, ▶ A LONE CHAIN'S TREE), a
 *   unit's weights read once for the item's rows. */
static __device__ inline void khronos_opencl1_base__zzprivate_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads,
                                                                     uint64_t nope, uint64_t latent, uint64_t stride, float scale,
                                                                     uint64_t rows, unsigned int* overflowed, const uint64_t R) {
    const uint64_t n = nn__silicon__lanes(), cgroups = (latent + n - 1u) / n, hc_all = heads * cgroups;
    const uint64_t items = hc_all * ((rows + R - 1u) / R);
    for (uint64_t x = nn__silicon__block(); x < items; x += nn__silicon__blocks()) {
        const uint64_t hc = x % hc_all, t0 = (x / hc_all) * R, h = hc / cgroups, c = (hc % cgroups) * n + nn__silicon__lane();
        if (c >= latent) continue;
        const uint16_t* w = weights + h * stride * latent + c;
        float stack[16][7], part[16];
        uint32_t depth = 0u;
        for (uint32_t n = 0u; n < 64u; ++n) {
            for (uint64_t r = 0u; r < R; ++r) part[r] = 0.0f;
            for (uint64_t i = 2u * khronos_opencl1_base__zzprivate_reversed(n); i < nope; i += 128u)
                for (uint64_t e = i; e < i + 2u && e < nope; ++e) {
                    const float wf = nn__silicon__half_to_float(w[e * latent]);
                    for (uint64_t r = 0u; r < R; ++r)
                        if (t0 + r < rows)
                            part[r] = nn_base__float__multiply_add(wf, nn__silicon__half_to_float(query[(t0 + r) * heads * nope + h * nope + e]), part[r]);
                }
            for (uint32_t m = n + 1u; (m & 1u) == 0u; m >>= 1) {
                --depth;
                for (uint64_t r = 0u; r < R; ++r) part[r] = nn_base__float__add(stack[r][depth], part[r]);
            }
            for (uint64_t r = 0u; r < R; ++r) stack[r][depth] = part[r];
            ++depth;
        }
        for (uint64_t r = 0u; r < R; ++r)
            if (t0 + r < rows) out[(t0 + r) * heads * latent + h * latent + c] = nn_base__half__from_float(stack[r][0] * scale, overflowed);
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

/* ⭐ MLA's EXPAND OVER A LATENT OF AT MOST 512 — nn's `expand` and `expand_rows`: an output nn's block sum over the latent (1a:
 *   units of two halves, unit u partial u mod 64, each a chain of fused multiply-adds from +0, then the tree — ▶ nn's
 *   `nn__attention__zzprivate_expand_one`). Here a run of 32 lanes makes an output, eight a block, its weights loaded once
 *   for `R` rows: lane `m` of a run makes partials m and m + 32 — units m + 64k and m + 32 + 64k, at most four each — adds
 *   them as the tree's first step does, and the run's fold (`lanes_sum_each`, spans 16 … 1) is the tree's other five —
 *   nn's bits, with five of the block's waits a row for eight outputs. */
static __device__ inline void khronos_opencl1_base__zzprivate_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads,
                                                                     uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset,
                                                                     uint64_t rows, unsigned int* overflowed, const uint64_t R) {
    const uint64_t J = 8u, RUN = 32u, l = nn__silicon__lane(), m = l % RUN, jr = l / RUN;
    const uint64_t per = width / J, outs = heads * per, items = outs * ((rows + R - 1u) / R);
    for (uint64_t x = nn__silicon__block(); x < items; x += nn__silicon__blocks()) {
        const uint64_t hj = x % outs, t0 = (x / outs) * R, h = hj / per, j = (hj % per) * J + jr;
        const uint16_t* row = weights + (h * stride + offset + j) * latent;
        float wv[16];                                       /* partial m + 32q's units k: columns 2(m + 32q + 64k) and the next */
        for (uint64_t q = 0u; q < 2u; ++q)
            for (uint64_t k = 0u; k < 4u; ++k)
                for (uint64_t e = 0u; e < 2u; ++e) {
                    const uint64_t col = 2u * (m + RUN * q + 64u * k) + e;
                    wv[8u * q + 2u * k + e] = col < latent ? nn__silicon__half_to_float(row[col]) : 0.0f;
                }
        for (uint64_t r = 0u; r < R && t0 + r < rows; ++r) {
            const uint16_t* xr = o + (t0 + r) * heads * latent + h * latent;
            float p[2];
            for (uint64_t q = 0u; q < 2u; ++q) {
                float part = 0.0f;
                for (uint64_t k = 0u; k < 4u; ++k)
                    for (uint64_t e = 0u; e < 2u; ++e) {
                        const uint64_t col = 2u * (m + RUN * q + 64u * k) + e;
                        if (col < latent) part = nn_base__float__multiply_add(wv[8u * q + 2u * k + e], nn__silicon__half_to_float(xr[col]), part);
                    }
                p[q] = part;
            }
            const float sum = khronos_opencl1_base__zzpackage_lanes_sum_each(nn_base__float__add(p[0], p[1]), (uint32_t)RUN);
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
 *   head's dot with each (1a: units of two halves, as its partials come, ▶ A LONE CHAIN'S TREE) and its term as nn's
 *   (`relu(dot) · w_h · 1/√heads`, each product rounded), a head a partial; each pool's 64 terms then folded by the block,
 *   which is nn's tree over the heads' partials (▶ nn's `nn__index__zzprivate_score`). Row `u` is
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
                float stack[7];
                uint32_t depth = 0u;
                for (uint32_t n = 0u; n < 64u; ++n) {
                    float c = 0.0f;
                    for (uint64_t e0 = 2u * khronos_opencl1_base__zzprivate_reversed(n); e0 < dim; e0 += 128u)
                        for (uint64_t e = e0; e < e0 + 2u && e < dim; ++e)
                            c = nn_base__float__multiply_add(nn__silicon__half_to_float(qh[e]), nn__silicon__half_to_float(pooled[p * dim + e]), c);
                    for (uint32_t m = n + 1u; (m & 1u) == 0u; m >>= 1) c = nn_base__float__add(stack[--depth], c);
                    stack[depth++] = c;
                }
                const float dot = stack[0] * scale;
                part = nn_base__float__add(part, nn_base__float__multiply(nn_base__float__multiply(dot > 0.0f ? dot : 0.0f, wh), per_head));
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
#define KHRONOS_OPENCL1_BASE__NARROW_RUN 8u
/* A lane's read a step: sixteen bytes in runs of sixteen lanes wide, eight bytes in runs of eight narrow (▶ below).
 *   `MEASURED` on the RTX 5060 Ti (the door bench's GEMVs, one run each, 2026-12-19, ▶
 *   measurements/2026-12-19_nn290_opencl1_precision.md): `units16` 160 / 293 / 3264 us on the bench's first, second and the
 *   27B head's shapes, the general loop at the same read 187 / 367 / 3379, eight bytes in runs of thirty-two 219 / 425 /
 *   3359, four bytes in runs of sixteen 250 / 551 / 5318; the family's kernel in its own order 158 / 294 / 3291. */
#define KHRONOS_OPENCL1_BASE__GEMV_BYTES 16u
#define KHRONOS_OPENCL1_BASE__NARROW_BYTES 8u
/* ⭐ A ROW'S DOT IN nn's ORDER, A RUN OF `W` LANES (NN-290's 1a, ⚖ 2026-12-18 "go with P=64"; ▶ nn's
 *   `nn__turboquant__zzpackage_row_dot`): the row's 4-byte units of codes dealt to 64 partials, unit u to partial u mod 64,
 *   each a chain of fused multiply-adds from +0 over its units in order and a unit's columns in column order (8 at 4 bits,
 *   4 at 8); then the halving tree. Lane `j` of the run reads `B` bytes a step — `B/4` units — at byte `B·j` of each
 *   `B·W`, so the run's read is one contiguous stretch, and a row's 256 bytes (64 units, a partial each) are `256 / (B·W)`
 *   stretches. A partial's index is then the stretch's (its high bits), the lane's (the middle) and the unit's in the
 *   read (the low), and nn's tree, highest step first, is the lane's steps over its stretches (here), then each unit's fold
 *   over the run's lanes (`lanes_sum_each`, spans W/2 … 1: the caller), then the lane's steps over its units (the caller).
 *   `part[k·(B/4) + q]` gets row `r0 + k`'s unit `q` after the first stage, for k below R; a row at or past `rows` reads the
 *   matrix's last row, its part the caller's to drop — every lane loads, with no branch around a load. */
/* `units` at sixteen bytes a lane in a run of sixteen, its own loop: the run's stretch is the row's 256 bytes, so a lane's
 *   four words are its four partials and there is no stretch's step; the loop over a word's columns is the compiler's to
 *   keep in registers, where the general form's indexing costs up to a quarter of a GEMV's time (`MEASURED` above). */
static __device__ inline void khronos_opencl1_base__zzprivate_units16(float* part, const uint8_t* codes, const uint16_t* values, uint64_t d,
                                                                     uint64_t row_bytes, uint64_t r0, uint64_t rows, uint64_t j, const float* levels,
                                                                     const uint64_t R) {
    float p[4][4];
    uint64_t row_at[4];
    for (uint64_t k = 0u; k < R; ++k) {
        row_at[k] = (r0 + k < rows ? r0 + k : rows - 1u) * row_bytes;
        for (uint64_t q = 0u; q < 4u; ++q) p[k][q] = 0.0f;
    }
    for (uint64_t at = 16u * j; at < row_bytes; at += 256u) {
        const uint32_t* xw = (const uint32_t*)(values + at * 8u / d);
        uint32_t cw[4][4];
        for (uint64_t k = 0u; k < R; ++k)
            for (uint64_t q = 0u; q < 4u; ++q) cw[k][q] = ((const uint32_t*)(codes + row_at[k] + at))[q];
        if (d == 8u) {
            for (uint64_t q = 0u; q < 4u; ++q) {
                const uint32_t a = xw[2u * q], b = xw[2u * q + 1u];
                const float x0 = nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), x1 = nn__silicon__half_to_float((uint16_t)(a >> 16));
                const float x2 = nn__silicon__half_to_float((uint16_t)(b & 0xFFFFu)), x3 = nn__silicon__half_to_float((uint16_t)(b >> 16));
                for (uint64_t k = 0u; k < R; ++k) {
                    const uint32_t c = cw[k][q];
                    p[k][q] = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level8(levels, c & 0xFFu), x0, p[k][q]);
                    p[k][q] = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level8(levels, (c >> 8) & 0xFFu), x1, p[k][q]);
                    p[k][q] = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level8(levels, (c >> 16) & 0xFFu), x2, p[k][q]);
                    p[k][q] = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level8(levels, c >> 24), x3, p[k][q]);
                }
            }
        } else {
            for (uint64_t q = 0u; q < 4u; ++q)
                for (uint64_t e = 0u; e < 4u; ++e) {
                    const uint32_t a = xw[4u * q + e];
                    const float x0 = nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), x1 = nn__silicon__half_to_float((uint16_t)(a >> 16));
                    for (uint64_t k = 0u; k < R; ++k) {
                        const uint32_t c = cw[k][q];
                        p[k][q] = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level4(levels, (c >> (8u * e)) & 0xFu), x0, p[k][q]);
                        p[k][q] = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level4(levels, (c >> (8u * e + 4u)) & 0xFu), x1, p[k][q]);
                    }
                }
        }
    }
    for (uint64_t k = 0u; k < R; ++k)
        for (uint64_t q = 0u; q < 4u; ++q) part[k * 4u + q] = p[k][q];
}
static __device__ inline void khronos_opencl1_base__zzprivate_units(float* part, const uint8_t* codes, const uint16_t* values, uint64_t d,
                                                                   uint64_t row_bytes, uint64_t r0, uint64_t rows, uint64_t j, const float* levels,
                                                                   const uint64_t R, const uint64_t W, const uint64_t B) {
    const uint32_t U = (uint32_t)B / 4u, S = 256u / ((uint32_t)B * (uint32_t)W), end = (uint32_t)row_bytes;
    float p[4][4][4];
    uint64_t row_at[4];
    for (uint32_t k = 0u; k < (uint32_t)R; ++k) {
        row_at[k] = (r0 + k < rows ? r0 + k : rows - 1u) * row_bytes;
        for (uint32_t t = 0u; t < S; ++t)
            for (uint32_t q = 0u; q < U; ++q) p[k][t][q] = 0.0f;
    }
    for (uint32_t base = 0u; base < end; base += 256u)
        for (uint32_t t = 0u; t < S; ++t) {
            const uint32_t at = base + (uint32_t)B * ((uint32_t)W * t + (uint32_t)j);
            if (at < end) {                                       /* a read is whole: B divides the row's sixteens */
                uint32_t c[4][4];
                for (uint32_t k = 0u; k < (uint32_t)R; ++k)
                    for (uint32_t q = 0u; q < U; ++q) c[k][q] = ((const uint32_t*)(codes + row_at[k] + at))[q];
                for (uint32_t q = 0u; q < U; ++q) {
                    if (d == 8u) {
                        const uint32_t* xw = (const uint32_t*)(values + at + 4u * q);
                        const uint32_t a = xw[0], b = xw[1];
                        const float x0 = nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), x1 = nn__silicon__half_to_float((uint16_t)(a >> 16));
                        const float x2 = nn__silicon__half_to_float((uint16_t)(b & 0xFFFFu)), x3 = nn__silicon__half_to_float((uint16_t)(b >> 16));
                        for (uint32_t k = 0u; k < (uint32_t)R; ++k) {
                            float v = p[k][t][q];
                            v = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level8(levels, c[k][q] & 0xFFu), x0, v);
                            v = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level8(levels, (c[k][q] >> 8) & 0xFFu), x1, v);
                            v = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level8(levels, (c[k][q] >> 16) & 0xFFu), x2, v);
                            p[k][t][q] = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level8(levels, c[k][q] >> 24), x3, v);
                        }
                    } else {
                        const uint32_t* xw = (const uint32_t*)(values + 2u * (at + 4u * q));
                        for (uint32_t e = 0u; e < 4u; ++e) {
                            const uint32_t a = xw[e];
                            const float x0 = nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), x1 = nn__silicon__half_to_float((uint16_t)(a >> 16));
                            for (uint32_t k = 0u; k < (uint32_t)R; ++k) {
                                const float v = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level4(levels, (c[k][q] >> (8u * e)) & 0xFu), x0, p[k][t][q]);
                                p[k][t][q] = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_level4(levels, (c[k][q] >> (8u * e + 4u)) & 0xFu), x1, v);
                            }
                        }
                    }
                }
            }
        }
    for (uint32_t h = S / 2u; h >= 1u; h /= 2u)
        for (uint32_t k = 0u; k < (uint32_t)R; ++k)
            for (uint32_t t = 0u; t < h; ++t)
                for (uint32_t q = 0u; q < U; ++q) p[k][t][q] = nn_base__float__add(p[k][t][q], p[k][t + h][q]);
    for (uint32_t k = 0u; k < (uint32_t)R; ++k)
        for (uint32_t q = 0u; q < U; ++q) part[k * U + q] = p[k][0][q];
}
/* A row's dot from its lane's units after `units`: each unit's fold over the run, then the lane's steps over its units. A run
 *   of 16 folds through `run16_sum`, of 8 through `run8_sum` — the same tree, by the sub-group's shuffles where the kernel runs
 *   as sub-groups of 16. */
static __device__ inline float khronos_opencl1_base__zzprivate_units_dot(const float* part, const uint64_t W, const uint64_t B) {
    const uint32_t U = (uint32_t)B / 4u;
    float f[4];
    for (uint32_t q = 0u; q < U; ++q)
        f[q] = W == 16u ? khronos_opencl1_base__zzpackage_run16_sum(part[q])
             : W == 8u ? khronos_opencl1_base__zzpackage_run8_sum(part[q]) : khronos_opencl1_base__zzpackage_lanes_sum_each(part[q], (uint32_t)W);
    for (uint32_t h = U / 2u; h >= 1u; h /= 2u)
        for (uint32_t q = 0u; q < h; ++q) f[q] = nn_base__float__add(f[q], f[q + h]);
    return f[0];
}
/* A row's scale, the half at `lut + 2r`. */
static __device__ inline float khronos_opencl1_base__zzprivate_scale(const uint8_t* lut, uint64_t r) {
    return nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8)));
}
/* ⭐ THE GEMV — nn's `nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16` (and the gemv, one group), at 4 and 8 bits: a
 *   block `lanes / W` runs, a run `R` rows (▶ above), so its reads of `x` serve `R` rows' codes; each row's dot nn's, times
 *   its scale, rounded once — nn's bytes. nn's body makes a block one row; here a block makes `R · lanes / W`, the run's
 *   folds all the block's rows at once. The levels come as floats from the card's memory (`levels`: the 8 bits' 256, then
 *   the 4 bits' 16), not from the program's constants, which the card serves one lane at a time when the lanes ask for
 *   different ones — or, where the family's build holds them (`levels_stage` at the start, then `level`: Intel's), from the
 *   block's shared memory, the same floats. The door chooses `R` by the matrices' rows and `W` by the family: 16, or 8
 *   where it reads narrow (`KHRONOS_OPENCL1_BASE__GEMV_NARROW`, Intel's: a run's 32 bytes a load, its block's rows twice
 *   the wide one's — `MEASURED` on a Rocket Lake's UHD P750 before nn's order, measurements/2026-11-25_nn214_intel_opencl_phoenixnap.md).
 *   Rows a multiple of sixteen bytes, codes and `x` on sixteen (▶ the door's fit). */
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_run(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                       const float* levels, unsigned int* overflowed, const uint64_t R, const uint64_t W,
                                                                       const uint64_t B) {
    khronos_opencl1_base__zzpackage_levels_stage(levels);
    const uint64_t lane = nn__silicon__lane(), runs = nn__silicon__lanes() / W, j = lane % W, span = runs * R;
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) units += (gate.rows[i] + span - 1u) / span;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        uint64_t i = 0u, first = 0u;
        while (u >= first + (gate.rows[i] + span - 1u) / span) { first += (gate.rows[i] + span - 1u) / span; ++i; }
        const uint64_t d = gate.d[i], r0 = (u - first) * span + (lane / W) * R, row_bytes = columns * d / 8u, rows = gate.rows[i];
        float part[16];
        if (B == 16u && W == 16u) khronos_opencl1_base__zzprivate_units16(part, (const uint8_t*)(uintptr_t)gate.codes[i], values, d, row_bytes, r0, rows, j, levels, R);
        else khronos_opencl1_base__zzprivate_units(part, (const uint8_t*)(uintptr_t)gate.codes[i], values, d, row_bytes, r0, rows, j, levels, R, W, B);
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            const float dot = khronos_opencl1_base__zzprivate_units_dot(part + k * (B / 4u), W, B);
            if (j == 0u && r < rows)
                out[gate.out_at[i] + r] = nn_base__half__from_float(
                    nn_base__float__multiply(dot, khronos_opencl1_base__zzprivate_scale((const uint8_t*)(uintptr_t)gate.luts[i], r)), overflowed);
        }
    }
}
/* ⭐ THE GEMV'S 8-BIT CODES AGAINST AN int8 `x`, IN INTEGERS (an experiment, internal — ▶ the generator's `i16_rows`, doors.cuh's
 *   `SILVANN_OPENCL1_GEMV_INT16`): a run of 16 lanes two rows, a lane's partial its blocks' integers times their scales, the run's
 *   fold, then `1 / 32767` (the levels' grid) and the row's scale. Not nn's bytes: the levels on an int16 grid, `x` an int8 a
 *   block. Every matrix at 8 bits, columns whole 32s, at most 9,216. */
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_i16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
                                                                       const int16_t* table, uint64_t mode, unsigned int* overflowed) {
    khronos_opencl1_base__zzpackage_i16_stage(values, (uint32_t)columns, table, (uint32_t)mode);
    const uint64_t R = 2u, W = 16u, lane = nn__silicon__lane(), runs = nn__silicon__lanes() / W, j = lane % W, span = runs * R;
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) units += (gate.rows[i] + span - 1u) / span;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        uint64_t i = 0u, first = 0u;
        while (u >= first + (gate.rows[i] + span - 1u) / span) { first += (gate.rows[i] + span - 1u) / span; ++i; }
        const uint64_t r0 = (u - first) * span + (lane / W) * R, rows = gate.rows[i];
        float part[2];
        khronos_opencl1_base__zzpackage_i16_rows(part, (const uint8_t*)(uintptr_t)gate.codes[i], (uint32_t)columns, (uint32_t)r0, (uint32_t)rows, 2u,
                                                 (uint32_t)mode);
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            const float dot = khronos_opencl1_base__zzpackage_run16_sum(part[k]) * (1.0f / 32767.0f);
            if (j == 0u && r < rows)
                out[gate.out_at[i] + r] = nn_base__half__from_float(
                    nn_base__float__multiply(dot, khronos_opencl1_base__zzprivate_scale((const uint8_t*)(uintptr_t)gate.luts[i], r)), overflowed);
        }
    }
}
/* ⭐ AND THE WEIGHTED SUM ONTO THE RESIDUAL — nn's `nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16`: a run `R`
 *   rows of every matrix (`x_i` at `x + i·cols`), each matrix's dot nn's (▶ above), times its row's scale, onto a sum from
 *   +0 by one fused multiply-add with its weight `w[out_at[i]]`, in the matrices' order; then the residual plus the sum,
 *   rounded once — nn's bytes. `residual` may be `out`: a row's one writer reads its element first. */
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum_run(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                           const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                           uint64_t columns, const float* levels, unsigned int* overflowed,
                                                                           const uint64_t R, const uint64_t W, const uint64_t B) {
    khronos_opencl1_base__zzpackage_levels_stage(levels);
    const uint64_t lane = nn__silicon__lane(), runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t span = runs * R, units = (rows + span - 1u) / span;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        const uint64_t r0 = u * span + (lane / W) * R;
        float sum[4];
        for (uint64_t k = 0u; k < R; ++k) sum[k] = 0.0f;
        for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
            const uint64_t d = gate.d[i], row_bytes = columns * d / 8u;
            const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
            const float wi = nn__silicon__half_to_float(weight[gate.out_at[i]]);
            float part[16];
            if (B == 16u && W == 16u)
                khronos_opencl1_base__zzprivate_units16(part, (const uint8_t*)(uintptr_t)gate.codes[i], values + i * columns, d, row_bytes, r0, rows, j,
                                                        levels, R);
            else khronos_opencl1_base__zzprivate_units(part, (const uint8_t*)(uintptr_t)gate.codes[i], values + i * columns, d, row_bytes, r0, rows, j,
                                                       levels, R, W, B);
            for (uint64_t k = 0u; k < R; ++k) {
                const float dot = khronos_opencl1_base__zzprivate_units_dot(part + k * (B / 4u), W, B);
                if (r0 + k < rows)
                    sum[k] = nn_base__float__multiply_add(nn_base__float__multiply(dot, khronos_opencl1_base__zzprivate_scale(lut, r0 + k)), wi, sum[k]);
            }
        }
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            if (j == 0u && r < rows) out[r] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(residual[r]), sum[k]), overflowed);
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
        const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_run(out, gate, values, columns, levels, overflowed, 1u, KHRONOS_OPENCL1_BASE__GEMV_RUN, KHRONOS_OPENCL1_BASE__GEMV_BYTES);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv2(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
        const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_run(out, gate, values, columns, levels, overflowed, 2u, KHRONOS_OPENCL1_BASE__GEMV_RUN, KHRONOS_OPENCL1_BASE__GEMV_BYTES);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv4(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
        const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_run(out, gate, values, columns, levels, overflowed, 4u, KHRONOS_OPENCL1_BASE__GEMV_RUN, KHRONOS_OPENCL1_BASE__GEMV_BYTES);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
        const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_run(out, gate, values, columns, levels, overflowed, 1u, KHRONOS_OPENCL1_BASE__NARROW_RUN, KHRONOS_OPENCL1_BASE__NARROW_BYTES);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv2_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
        const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_run(out, gate, values, columns, levels, overflowed, 2u, KHRONOS_OPENCL1_BASE__NARROW_RUN, KHRONOS_OPENCL1_BASE__NARROW_BYTES);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv4_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, uint64_t columns,
        const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_run(out, gate, values, columns, levels, overflowed, 4u, KHRONOS_OPENCL1_BASE__NARROW_RUN, KHRONOS_OPENCL1_BASE__NARROW_BYTES);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
        const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_sum_run(out, gate, values, weight, residual, rows, columns, levels, overflowed, 1u, KHRONOS_OPENCL1_BASE__GEMV_RUN, KHRONOS_OPENCL1_BASE__GEMV_BYTES);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum2(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
        const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_sum_run(out, gate, values, weight, residual, rows, columns, levels, overflowed, 2u, KHRONOS_OPENCL1_BASE__GEMV_RUN, KHRONOS_OPENCL1_BASE__GEMV_BYTES);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum4(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
        const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_sum_run(out, gate, values, weight, residual, rows, columns, levels, overflowed, 4u, KHRONOS_OPENCL1_BASE__GEMV_RUN, KHRONOS_OPENCL1_BASE__GEMV_BYTES);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
        const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_sum_run(out, gate, values, weight, residual, rows, columns, levels, overflowed, 1u, KHRONOS_OPENCL1_BASE__NARROW_RUN, KHRONOS_OPENCL1_BASE__NARROW_BYTES);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum2_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
        const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_sum_run(out, gate, values, weight, residual, rows, columns, levels, overflowed, 2u, KHRONOS_OPENCL1_BASE__NARROW_RUN, KHRONOS_OPENCL1_BASE__NARROW_BYTES);
}
static __device__ inline void khronos_opencl1_base__zzprivate_gemv_sum4_narrow(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
        const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns, const float* levels, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_gemv_sum_run(out, gate, values, weight, residual, rows, columns, levels, overflowed, 4u, KHRONOS_OPENCL1_BASE__NARROW_RUN, KHRONOS_OPENCL1_BASE__NARROW_BYTES);
}

/* ⭐⭐ THE TYPED LIST (`nn__vector__products`, src/docs/design/nn_six_products_contracts.md §2 – §5): the exact and fast float
 *   entries of a list in one launch — the GEMV above over a plan of records rather than a call's groups. A record (▶ doors.cuh's
 *   `typed_plan`, `KHRONOS_OPENCL1_BASE__TYPED_WORDS` words) is an entry the kernel takes: `b`'s first row's codes and scales,
 *   its rows, columns and width, `a`'s row, where row `r`'s answer goes and as what (halves or floats; a quantised out's halves
 *   into the entry's scratch), the out's width, its steps' place and count. A block takes `16 · R` rows of one record, a run of
 *   16 lanes `R` of them, each row's dot nn's (▶ `units16`, `units_dot`), times its scale; then the entry's steps by nn's
 *   `nn_base__products__apply` and one store — nn's body's bytes (▶ nn's `nn__products__zzprivate_exact`). Each record reads
 *   its own `x` from the card's memory, as the one-matrix door does. */
#ifndef KHRONOS_OPENCL1_BASE__TYPED_WORDS
#define KHRONOS_OPENCL1_BASE__TYPED_WORDS 12u
#endif
/* The store of an answer `t` of out row `r`: `store` a record's last five words — where row 0's answer goes, as what, the out's
 *   width, its steps' place and count — the steps by nn's `nn_base__products__apply`, then one store by the out's format. */
static __device__ inline void khronos_opencl1_base__zzprivate_typed_store(const uint64_t* store, const nn__products_step* steps, uint64_t r, float t,
                                                                          unsigned int* overflowed) {
    const bool floats = store[1] == NN__DATATYPE_FP32;
    const uint64_t at = store[0] + r * (floats ? 4u : 2u), width = store[2], steps_at = store[3], count = store[4];
    bool hit = false;
    for (uint64_t k = 0u; k < count; ++k) {
        const uint64_t kind = steps[steps_at + k].kind, parameter = steps[steps_at + k].parameter;
        float old = 0.0f;
        if (kind == NN__PRODUCTS__STEP_ACCUMULATE || kind == NN__PRODUCTS__STEP_DECAY)
            old = floats ? *(const float*)(uintptr_t)at : nn__silicon__half_to_float(*(const uint16_t*)(uintptr_t)at);
        t = nn_base__products__apply(kind, parameter, 0u, r, width, old, t, &hit);
    }
    if (floats) *(float*)(uintptr_t)at = t;
    else *(uint16_t*)(uintptr_t)at = nn_base__half__from_float(t, overflowed);
    if (hit) *overflowed = NN__KERNELS__OVERFLOWED;
}
/* Row `r`'s dot through its scale, then its store */
static __device__ inline void khronos_opencl1_base__zzprivate_typed_finish(const uint64_t* record, const nn__products_step* steps, uint64_t r, float dot,
                                                                           unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_typed_store(record + 6, steps, r,
                                                nn_base__float__multiply(dot, khronos_opencl1_base__zzprivate_scale((const uint8_t*)(uintptr_t)record[1], r)),
                                                overflowed);
}
static __device__ inline void khronos_opencl1_base__zzprivate_typed_run(const uint64_t* plan, uint64_t count, const nn__products_step* steps,
                                                                        const float* levels, unsigned int* overflowed, const uint64_t R) {
    khronos_opencl1_base__zzpackage_levels_stage(levels);
    const uint64_t W = 16u, words = KHRONOS_OPENCL1_BASE__TYPED_WORDS;
    const uint64_t lane = nn__silicon__lane(), runs = nn__silicon__lanes() / W, j = lane % W, span = runs * R;
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < count; ++i) units += (plan[i * words + 2u] + span - 1u) / span;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        uint64_t i = 0u, first = 0u;
        while (u >= first + (plan[i * words + 2u] + span - 1u) / span) { first += (plan[i * words + 2u] + span - 1u) / span; ++i; }
        const uint64_t* record = plan + i * words;
        const uint64_t rows = record[2], d = record[4], row_bytes = record[3] * d / 8u, r0 = (u - first) * span + (lane / W) * R;
        float part[16];
        khronos_opencl1_base__zzprivate_units16(part, (const uint8_t*)(uintptr_t)record[0], (const uint16_t*)(uintptr_t)record[5], d, row_bytes, r0, rows, j,
                                                levels, R);
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            const float dot = khronos_opencl1_base__zzprivate_units_dot(part + k * 4u, W, 16u);
            if (j == 0u && r < rows) khronos_opencl1_base__zzprivate_typed_finish(record, steps, r, dot, overflowed);
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_typed(const uint64_t* plan, uint64_t count, const nn__products_step* steps, const float* levels,
                                                                    unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_typed_run(plan, count, steps, levels, overflowed, 1u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_typed2(const uint64_t* plan, uint64_t count, const nn__products_step* steps, const float* levels,
                                                                     unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_typed_run(plan, count, steps, levels, overflowed, 2u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_typed4(const uint64_t* plan, uint64_t count, const nn__products_step* steps, const float* levels,
                                                                     unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_typed_run(plan, count, steps, levels, overflowed, 4u);
}

/* ⭐ THE HADAMARD ROTATION AS THE BUTTERFLY — nn's `nn__vector__hadamard_rotate`, `out = H·(s ⊙ in) / √b` over each block of the ladder
 *   (the 512s, then a 256, then a 128), a block of 256 lanes a block of the ladder: the butterfly's stages through the fold's
 *   scratch (`lanes_hadamard`), spans 1, 2, 4, … — a 512's halves each a 256's, then its last stage in the lane (their sum
 *   and difference) — and 1/√b once at the end: nn's order (NN-290's 2a, ▶ nn's `nn__hadamard__zzpackage_one_block`), so
 *   nn's bytes. `out` apart from `in`, 256 lanes (▶ the door's fit). */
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
            const float hl = khronos_opencl1_base__zzpackage_lanes_hadamard(lo, 256u), hh = khronos_opencl1_base__zzpackage_lanes_hadamard(hi, 256u);
            const float y0 = nn_base__float__add(hl, hh), y1 = nn_base__float__add(hl, -hh);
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
 *   lane as nn's lane makes it, and its sums nn's (▶ KDA's SUMS above): nn's bytes. */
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
        const float inv_q = 1.0f / nn__silicon__sqrtf(khronos_opencl1_base__zzprivate_kda_norm(q) + 1e-6f) / nn__silicon__sqrtf((float)D);
        const float inv_k = 1.0f / nn__silicon__sqrtf(khronos_opencl1_base__zzprivate_kda_norm(k) + 1e-6f);
        float col[128];
        for (uint64_t i = 0u; i < D; ++i) col[i] = Sh[i * D + j];   /* the column's reads all in flight */
        for (uint64_t i = 0u; i < D; ++i) {
            const float gi = lower / (1.0f + nn__silicon__expf(-a * (nn__silicon__half_to_float(fh[i]) + nn__silicon__half_to_float(dth[i]))));
            col[i] *= nn__silicon__expf(gi);
        }
        const float o = khronos_opencl1_base__zzprivate_kda_column(col, q, k, nn__silicon__half_to_float(v[j]), beta, inv_k);
        for (uint64_t i = 0u; i < D; ++i) Sh[i * D + j] = col[i];
        const float oj = nn__silicon__half_to_float(nn_base__half__from_float(o * inv_q, overflowed));   /* rounded, as nn's readout is */
        const float scale = 1.0f / nn__silicon__sqrtf(khronos_opencl1_base__zzprivate_kda_readout(oj) / (float)D + epsilon);
        const float gz = nn__silicon__half_to_float(gate[h * D + j]);
        out[h * D + j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(weight[j]) / (1.0f + nn__silicon__expf(-gz)), overflowed);
    }
}

/* ⭐ DELTANET's STEP AT A HEAD OF 128 IN nn's ORDER — nn's `nn__deltanet__zzprivate_step_head`, a block of 128 lanes a value head and
 *   lane `j` column `j` of its state, its sums as KDA's above: |q|², |k|² the block's fold over 64 units (`kda_norm`); kv_j = Σ_i
 *   S_ij · k_i over the state as it stands, a term a unit, partial p the terms p and p + 64, the tree; δ_j = (v_j − (e^g · kv_j) ·
 *   inv_k) · β; S_ij ← fma(k_i · inv_k, δ_j, e^g · S_ij); o_j = Σ_i S_ij · q_i over the new state; the readout's squares
 *   (`kda_readout`) — each product and sum as nn writes it, so nn's bytes. The column stays in the lane's private memory
 *   between the passes, where nn's lane-alone chains walk it through memory with a 64-partial array each. */
static __device__ inline float khronos_opencl1_base__zzprivate_deltanet_column(float* col, const uint16_t* q, const uint16_t* k, float vj, float b,
                                                                               float decay, float inv_k) {
    float p[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float lo = nn_base__float__multiply_add(col[i + 64u], nn__silicon__half_to_float(k[i + 64u]),
                         nn_base__float__multiply_add(col[i], nn__silicon__half_to_float(k[i]), 0.0f));
        const float hi = nn_base__float__multiply_add(col[i + 96u], nn__silicon__half_to_float(k[i + 96u]),
                         nn_base__float__multiply_add(col[i + 32u], nn__silicon__half_to_float(k[i + 32u]), 0.0f));
        p[i] = nn_base__float__add(lo, hi);
    }
    const float kv = khronos_opencl1_base__zzprivate_kda_tree(p);
    const float delta = nn_base__float__multiply(nn_base__float__add(vj, -nn_base__float__multiply(nn_base__float__multiply(decay, kv), inv_k)), b);
    for (uint32_t i = 0u; i < 128u; ++i)
        col[i] = nn_base__float__multiply_add(nn_base__float__multiply(nn__silicon__half_to_float(k[i]), inv_k), delta,
                                              nn_base__float__multiply(decay, col[i]));
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float lo = nn_base__float__multiply_add(col[i + 64u], nn__silicon__half_to_float(q[i + 64u]),
                         nn_base__float__multiply_add(col[i], nn__silicon__half_to_float(q[i]), 0.0f));
        const float hi = nn_base__float__multiply_add(col[i + 96u], nn__silicon__half_to_float(q[i + 96u]),
                         nn_base__float__multiply_add(col[i + 32u], nn__silicon__half_to_float(q[i + 32u]), 0.0f));
        p[i] = nn_base__float__add(lo, hi);
    }
    return khronos_opencl1_base__zzprivate_kda_tree(p);
}
/* …and the same for one position, the column read from the state twice rather than held: kv's partials from the state as it
 *   stands, then each four elements i, i + 32, i + 64, i + 96 updated, written back and taken into o's partial i — every
 *   product and sum the held column's, so the same bits, with 32 floats a lane where the held column takes 128. */
static __device__ inline float khronos_opencl1_base__zzprivate_deltanet_column_streamed(float* Sh, uint64_t j, const uint16_t* q, const uint16_t* k,
                                                                                        float vj, float b, float decay, float inv_k) {
    const uint64_t D = 128u;
    float p[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float lo = nn_base__float__multiply_add(Sh[(i + 64u) * D + j], nn__silicon__half_to_float(k[i + 64u]),
                         nn_base__float__multiply_add(Sh[i * D + j], nn__silicon__half_to_float(k[i]), 0.0f));
        const float hi = nn_base__float__multiply_add(Sh[(i + 96u) * D + j], nn__silicon__half_to_float(k[i + 96u]),
                         nn_base__float__multiply_add(Sh[(i + 32u) * D + j], nn__silicon__half_to_float(k[i + 32u]), 0.0f));
        p[i] = nn_base__float__add(lo, hi);
    }
    const float kv = khronos_opencl1_base__zzprivate_kda_tree(p);
    const float delta = nn_base__float__multiply(nn_base__float__add(vj, -nn_base__float__multiply(nn_base__float__multiply(decay, kv), inv_k)), b);
    for (uint32_t i = 0u; i < 32u; ++i) {
        float c[4];
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t at = i + 32u * e;
            c[e] = nn_base__float__multiply_add(nn_base__float__multiply(nn__silicon__half_to_float(k[at]), inv_k), delta,
                                                nn_base__float__multiply(decay, Sh[at * D + j]));
            Sh[at * D + j] = c[e];
        }
        const float lo = nn_base__float__multiply_add(c[2], nn__silicon__half_to_float(q[i + 64u]),
                         nn_base__float__multiply_add(c[0], nn__silicon__half_to_float(q[i]), 0.0f));
        const float hi = nn_base__float__multiply_add(c[3], nn__silicon__half_to_float(q[i + 96u]),
                         nn_base__float__multiply_add(c[1], nn__silicon__half_to_float(q[i + 32u]), 0.0f));
        p[i] = nn_base__float__add(lo, hi);
    }
    return khronos_opencl1_base__zzprivate_kda_tree(p);
}
/* A head's output: the readout rounded to a half, normed in nn's order and gated by silu(z) or σ(z) (`gate`), z clamped at ±88. */
static __device__ inline void khronos_opencl1_base__zzprivate_deltanet_out(uint16_t* oh, float o, float inv_q, const uint16_t* zh,
                                                                           const uint16_t* weight, unsigned int gate, unsigned int* overflowed) {
    const uint64_t j = nn__silicon__lane(), D = 128u;
    const float oj = nn__silicon__half_to_float(nn_base__half__from_float(o * inv_q, overflowed));   /* rounded, as nn's readout is */
    const float scale = 1.0f / nn__silicon__sqrtf(khronos_opencl1_base__zzprivate_kda_readout(oj) / (float)D + 1e-6f);
    const float zr = nn__silicon__half_to_float(zh[j]);
    const float zc = (zr < -88.0f) ? -88.0f : ((zr > 88.0f) ? 88.0f : zr);
    const float gz = gate == NN__DELTANET__GATE_SIGMOID ? 1.0f / (1.0f + nn__silicon__expf(-zc)) : zc / (1.0f + nn__silicon__expf(-zc));
    oh[j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(weight[j]) * gz, overflowed);
}
/* ...a position's, every value head (nn's `nn__vector__delta_update_readout_rmsnorm_gate`, silu) */
static __device__ inline void khronos_opencl1_base__zzprivate_deltanet_step(float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta,
                                                                            const uint16_t* g, const uint16_t* weight, uint16_t* out, uint64_t key_heads,
                                                                            uint64_t value_heads, unsigned int gate, unsigned int* overflowed) {
    const uint64_t D = 128u, j = nn__silicon__lane(), rep = value_heads / key_heads;
    for (uint64_t h = nn__silicon__block(); h < value_heads; h += nn__silicon__blocks()) {
        float* Sh = state + h * D * D;
        const uint16_t* q = convolved + (h / rep) * D;
        const uint16_t* k = convolved + key_heads * D + (h / rep) * D;
        const uint16_t* v = convolved + 2u * key_heads * D + h * D;
        const float inv_q = 1.0f / nn__silicon__sqrtf(khronos_opencl1_base__zzprivate_kda_norm(q) + 1e-6f) / nn__silicon__sqrtf((float)D);
        const float inv_k = 1.0f / nn__silicon__sqrtf(khronos_opencl1_base__zzprivate_kda_norm(k) + 1e-6f);
        const float decay = nn__silicon__expf(nn__silicon__half_to_float(g[h]));
        const float o = khronos_opencl1_base__zzprivate_deltanet_column_streamed(Sh, j, q, k, nn__silicon__half_to_float(v[j]),
                                                                                 nn__silicon__half_to_float(beta[h]), decay, inv_k);
        khronos_opencl1_base__zzprivate_deltanet_out(out + h * D, o, inv_q, z + h * D, weight, gate, overflowed);
    }
}
/* ...over a prompt's `rows`, the column held across them (nn's `nn__matrix__delta_update_readout_rmsnorm_gate[_silu]`) */
static __device__ inline void khronos_opencl1_base__zzprivate_deltanet_steps(float* state, const uint16_t* convolved, const uint16_t* z, const uint16_t* beta,
                                                                             const uint16_t* g, const uint16_t* weight, uint16_t* out, uint64_t key_heads,
                                                                             uint64_t value_heads, uint64_t rows, unsigned int gate,
                                                                             unsigned int* overflowed) {
    const uint64_t D = 128u, j = nn__silicon__lane(), rep = value_heads / key_heads, ch = (2u * key_heads + value_heads) * D, vd = value_heads * D;
    for (uint64_t h = nn__silicon__block(); h < value_heads; h += nn__silicon__blocks()) {
        float* Sh = state + h * D * D;
        float col[128];
        for (uint64_t i = 0u; i < D; ++i) col[i] = Sh[i * D + j];
        for (uint64_t t = 0u; t < rows; ++t) {
            const uint16_t* c = convolved + t * ch;
            const uint16_t* q = c + (h / rep) * D;
            const uint16_t* k = c + key_heads * D + (h / rep) * D;
            const uint16_t* v = c + 2u * key_heads * D + h * D;
            const float inv_q = 1.0f / nn__silicon__sqrtf(khronos_opencl1_base__zzprivate_kda_norm(q) + 1e-6f) / nn__silicon__sqrtf((float)D);
            const float inv_k = 1.0f / nn__silicon__sqrtf(khronos_opencl1_base__zzprivate_kda_norm(k) + 1e-6f);
            const float decay = nn__silicon__expf(nn__silicon__half_to_float(g[t * value_heads + h]));
            const float o = khronos_opencl1_base__zzprivate_deltanet_column(col, q, k, nn__silicon__half_to_float(v[j]),
                                                                            nn__silicon__half_to_float(beta[t * value_heads + h]), decay, inv_k);
            khronos_opencl1_base__zzprivate_deltanet_out(out + t * vd + h * D, o, inv_q, z + t * vd + h * D, weight, gate, overflowed);
        }
        for (uint64_t i = 0u; i < D; ++i) Sh[i * D + j] = col[i];
    }
}

/* ⭐ A BLOCK'S SUM IN nn's ORDER (NN-290's 1a, ▶ nn's `nn__reduce__zzpackage_partials`): `Σ a_i · b_i` over `length` — `a`'s squares
 *   where there is no `b` — its 4-byte units dealt to 64 partials, unit u to partial u mod 64: two elements where every
 *   operand is a half, one where one is a float. A partial is one chain of fused multiply-adds from +0 over its units in
 *   order, so lane p below 64 makes partial p — its units read eight at a time, all in flight, where a chain waits for each
 *   product — and the block's fold (spans down to 1, the lanes from 64 adding +0 first) is the halving tree: nn's bytes,
 *   on every lane. A block of 64 lanes or more, every lane calling it. */
#define KHRONOS_OPENCL1_BASE__SUM_AHEAD 8u
static __device__ inline float khronos_opencl1_base__zzprivate_squares(const uint16_t* v, uint64_t length) {
    const uint64_t p = nn__silicon__lane(), A = KHRONOS_OPENCL1_BASE__SUM_AHEAD, units = (length + 1u) / 2u;
    float part = 0.0f;
    if (p < 64u) {
        uint64_t u = p;
        for (; u + (A - 1u) * 64u < units && 2u * (u + (A - 1u) * 64u) + 1u < length; u += A * 64u) {
            float x[16];
            for (uint64_t e = 0u; e < A; ++e) {
                x[2u * e] = nn__silicon__half_to_float(v[2u * (u + e * 64u)]);
                x[2u * e + 1u] = nn__silicon__half_to_float(v[2u * (u + e * 64u) + 1u]);
            }
            for (uint64_t e = 0u; e < 2u * A; ++e) part = nn_base__float__multiply_add(x[e], x[e], part);
        }
        for (; u < units; u += 64u)
            for (uint64_t i = 2u * u; i < 2u * u + 2u && i < length; ++i) {
                const float x = nn__silicon__half_to_float(v[i]);
                part = nn_base__float__multiply_add(x, x, part);
            }
    }
    return nn__silicon__lanes_sum(part);
}
static __device__ inline float khronos_opencl1_base__zzprivate_squares_fp32(const float* v, uint64_t length) {
    const uint64_t p = nn__silicon__lane(), A = KHRONOS_OPENCL1_BASE__SUM_AHEAD;
    float part = 0.0f;
    if (p < 64u) {
        uint64_t i = p;
        for (; i + (A - 1u) * 64u < length; i += A * 64u) {
            float x[8];
            for (uint64_t e = 0u; e < A; ++e) x[e] = v[i + e * 64u];
            for (uint64_t e = 0u; e < A; ++e) part = nn_base__float__multiply_add(x[e], x[e], part);
        }
        for (; i < length; i += 64u) part = nn_base__float__multiply_add(v[i], v[i], part);
    }
    return nn__silicon__lanes_sum(part);
}
static __device__ inline float khronos_opencl1_base__zzprivate_dot(const uint16_t* a, const uint16_t* b, uint64_t length) {
    const uint64_t p = nn__silicon__lane(), A = KHRONOS_OPENCL1_BASE__SUM_AHEAD, units = (length + 1u) / 2u;
    float part = 0.0f;
    if (p < 64u) {
        uint64_t u = p;
        for (; u + (A - 1u) * 64u < units && 2u * (u + (A - 1u) * 64u) + 1u < length; u += A * 64u) {
            float x[16], y[16];
            for (uint64_t e = 0u; e < A; ++e)
                for (uint64_t h = 0u; h < 2u; ++h) {
                    x[2u * e + h] = nn__silicon__half_to_float(a[2u * (u + e * 64u) + h]);
                    y[2u * e + h] = nn__silicon__half_to_float(b[2u * (u + e * 64u) + h]);
                }
            for (uint64_t e = 0u; e < 2u * A; ++e) part = nn_base__float__multiply_add(x[e], y[e], part);
        }
        for (; u < units; u += 64u)
            for (uint64_t i = 2u * u; i < 2u * u + 2u && i < length; ++i)
                part = nn_base__float__multiply_add(nn__silicon__half_to_float(a[i]), nn__silicon__half_to_float(b[i]), part);
    }
    return nn__silicon__lanes_sum(part);
}
static __device__ inline float khronos_opencl1_base__zzprivate_dot_fp32(const uint16_t* a, const float* b, uint64_t length) {
    const uint64_t p = nn__silicon__lane(), A = KHRONOS_OPENCL1_BASE__SUM_AHEAD;
    float part = 0.0f;
    if (p < 64u) {
        uint64_t i = p;
        for (; i + (A - 1u) * 64u < length; i += A * 64u) {
            float x[8], y[8];
            for (uint64_t e = 0u; e < A; ++e) { x[e] = nn__silicon__half_to_float(a[i + e * 64u]); y[e] = b[i + e * 64u]; }
            for (uint64_t e = 0u; e < A; ++e) part = nn_base__float__multiply_add(x[e], y[e], part);
        }
        for (; i < length; i += 64u) part = nn_base__float__multiply_add(nn__silicon__half_to_float(a[i]), b[i], part);
    }
    return nn__silicon__lanes_sum(part);
}

/* ⭐ A SITE'S MAP'S LOGITS — nn's `nn__vector__attention_hyper_connection_logits`, a block a logit: the streams' squares and the row's
 *   dot with them, each a block's sum in nn's order (▶ above), so nn's bits. */
static __device__ inline void khronos_opencl1_base__zzprivate_hyper_logits(float* lg, const uint16_t* streams, const uint16_t* fn,
                                                                           uint64_t hidden, uint64_t mult, float norm_eps) {
    const uint64_t n = mult * hidden, rows = NN__HYPER__MIX(mult);
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const float sq = khronos_opencl1_base__zzprivate_squares(streams, n);
        const float dot = khronos_opencl1_base__zzprivate_dot(fn + r * n, streams, n);
        const float inv = 1.0f / nn__silicon__sqrtf(sq / (float)n + norm_eps);
        const float got = dot * inv;
        if (nn__silicon__lane() == 0u) lg[r] = got;
    }
}

/* The same over streams of floats — DeepSeek's (▶ nn's THE STREAMS AS FLOATS). */
static __device__ inline void khronos_opencl1_base__zzprivate_hyper_logits_fp32(float* lg, const float* streams, const uint16_t* fn,
                                                                                uint64_t hidden, uint64_t mult, float norm_eps) {
    const uint64_t n = mult * hidden, rows = NN__HYPER__MIX(mult);
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) {
        const float sq = khronos_opencl1_base__zzprivate_squares_fp32(streams, n);
        const float dot = khronos_opencl1_base__zzprivate_dot_fp32(fn + r * n, streams, n);
        const float inv = 1.0f / nn__silicon__sqrtf(sq / (float)n + norm_eps);
        const float got = dot * inv;
        if (nn__silicon__lane() == 0u) lg[r] = got;
    }
}

/* ⭐ THE NORM OF A ROW OF FLOATS, INTO HALVES — nn's `nn__vector__rmsnorm_fp32_fp16_fp16` (DeepSeek's collapse): the squares a block's sum in
 *   nn's order (▶ above), each element `(x · scale) · w` rounded once, its overflow in the fault word — so nn's bits; a
 *   lane's elements read sixteen at a time, all in flight together. */
#define KHRONOS_OPENCL1_BASE__HYPER_RUN 16u
static __device__ inline void khronos_opencl1_base__zzprivate_norm_fp32(uint16_t* out, const float* values, const uint16_t* weight, uint64_t length, float epsilon,
                                                                        unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), RUN = KHRONOS_OPENCL1_BASE__HYPER_RUN;
    const float mean  = khronos_opencl1_base__zzprivate_squares_fp32(values, length) / (float)length;
    const float scale = 1.0f / nn__silicon__sqrtf(mean + epsilon);
    uint64_t i = lane;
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

/* ⭐ THE NORM OF A ROW OF HALVES — nn's `rmsnorm`, as the floats' above: the squares a block's sum in nn's order, each element
 *   `(x · scale) · w` rounded once — nn's bits. The sum reads the row before its fold and every lane writes only after it,
 *   so a row normed in place is as nn's. */
static __device__ inline void khronos_opencl1_base__zzprivate_norm(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length, float epsilon,
                                                                   unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), RUN = KHRONOS_OPENCL1_BASE__HYPER_RUN;
    const float mean  = khronos_opencl1_base__zzprivate_squares(values, length) / (float)length;
    const float scale = 1.0f / nn__silicon__sqrtf(mean + epsilon);
    uint64_t i = lane;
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
/* ⭐ EACH ROW NORMED — nn's `nn__matrix__rmsnorm_fp16_fp16_fp16`: a block a row, each the row's `norm` above, so a row's bytes are the
 *   one-row door's — where nn's generic body makes its block's sum a fold a partial, 64 folds a row. */
static __device__ inline void khronos_opencl1_base__zzprivate_norm_rows(uint16_t* out, const uint16_t* values, const uint16_t* weight, uint64_t length,
                                                                        uint64_t rows, uint64_t x_stride, uint64_t o_stride, float epsilon,
                                                                        unsigned int* overflowed) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks())
        khronos_opencl1_base__zzprivate_norm(out + r * o_stride, values + r * x_stride, weight, length, epsilon, overflowed);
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
/* GLM's, the streams halves: the collapse nn's — a fused multiply-add a stream onto +0, in the streams' order — rounded to a
 *   half as nn rounds it, its overflow in the same fault word. */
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
        for (uint64_t i = 0u; i < M; ++i) sum = nn_base__float__multiply_add(pre[i], nn__silicon__half_to_float(streams[i * hidden + e]), sum);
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
        for (uint64_t i = 0u; i < M; ++i) sum = nn_base__float__multiply_add(pre[i], streams[i * hidden + e], sum);
        out[e] = sum;
    }
}

/* ⭐ A ONE-QUERY ATTENTION'S GROUPED SCORES — nn's `nn__vector__attention_score`, an item a (tile of `T` positions, query head),
 *   the heads innermost, as nn's items are with tiles of eight: each dot nn's (▶ nn's `nn__attention__zzprivate_dots`: the
 *   head's units of two halves dealt to 64 partials, each a chain of fused multiply-adds from +0, the halving tree — here
 *   `dot_halves_alone`, nn's lone dot step for step, its partials in the lane's registers), so the same bits whatever the
 *   tile. At a decode's short context nn's tiles are few —
 *   sixty-four heads' one or two each for GLM's latent, each a long chain on one lane — so here a tile is one, two or four
 *   positions, as many items as fill the card (▶ the door). Halves two to a word, as nn's units are (▶ the door's fit). */
static __device__ inline void khronos_opencl1_base__zzprivate_scores_tile(float* scores, const uint16_t* query, const uint16_t* key, uint64_t query_heads,
                                                                          uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, const uint64_t T) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension, tiles = (length + T - 1u) / T;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension);
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < query_heads * tiles;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t h = it % query_heads, t0 = (it / query_heads) * T, span = length - t0 < T ? length - t0 : T;
        const uint32_t* q2 = (const uint32_t*)(query + h * head_dimension);
        const uint32_t* k2 = (const uint32_t*)(key + (h / group) * head_dimension);
        for (uint64_t j = 0u; j < T; ++j)
            if (j < span) {
                const float dot = khronos_opencl1_base__zzpackage_dot_halves_alone((const uint16_t*)(const void*)q2,
                                                                                   (const uint16_t*)(const void*)(k2 + ((t0 + j) * row) / 2u),
                                                                                   (uint32_t)head_dimension);
                scores[h * length + t0 + j] = dot * scale;
            }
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
 *   The TurboQuant levels as floats (the GEMV's table): an element is `scale · level`, as nn's, and a score's dot nn's
 *   (1a, a float term a unit: ▶ A LONE CHAIN'S TREE AS ITS PARTIALS COME). */
static __device__ inline void khronos_opencl1_base__zzprivate_scores_tq(float* scores, const uint16_t* query, const uint8_t* codes, const uint16_t* scales,
                                                                        uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                        uint64_t d, const float* table) {
    const uint64_t group = query_heads / key_value_heads, row_bytes = nn__turboquant__row_bytes(d, head_dimension);
    const uint32_t D = (uint32_t)d, per = 16u / D, mask = (1u << D) - 1u;
    const float* levels = table + (d == 8u ? 0u : 256u);
    const float inv = 1.0f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < query_heads * length;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t h = it % query_heads, t = it / query_heads, row = t * key_value_heads + h / group;
        const uint16_t* qh = query + h * head_dimension;
        const uint16_t* kr = (const uint16_t*)(const void*)(codes + row * row_bytes);
        const float scale = nn__silicon__half_to_float(scales[row]);
        float stack[7];
        uint32_t depth = 0u;
        for (uint32_t n = 0u; n < 64u; ++n) {
            float c = 0.0f;
            for (uint32_t e = khronos_opencl1_base__zzprivate_reversed(n); e < (uint32_t)head_dimension; e += 64u)
                c = nn_base__float__multiply_add(nn__silicon__half_to_float(qh[e]),
                                                 nn_base__float__multiply(scale, levels[((uint32_t)kr[e / per] >> (D * (e % per))) & mask]), c);
            for (uint32_t m = n + 1u; (m & 1u) == 0u; m >>= 1) c = nn_base__float__add(stack[--depth], c);
            stack[depth++] = c;
        }
        scores[h * length + t] = stack[0] * inv;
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
/* …and an item a key row: its codes read once and its group's dots kept side by side, each in nn's order — the same terms in
 *   the same order as an item a (head, position), so the same bits, each level read once a group. */
#define KHRONOS_OPENCL1_BASE__SCORES_GROUP 16u
static __device__ inline void khronos_opencl1_base__zzprivate_scores_tq_rows(float* scores, const uint16_t* query, const uint8_t* codes, const uint16_t* scales,
                                                                             uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                             uint64_t d, const float* table) {
    const uint64_t group = query_heads / key_value_heads, row_bytes = nn__turboquant__row_bytes(d, head_dimension);
    const uint32_t D = (uint32_t)d, per = 16u / D, mask = (1u << D) - 1u;
    const float* levels = table + (d == 8u ? 0u : 256u);
    const float inv = 1.0f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);
    for (uint64_t it = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < key_value_heads * length;
         it += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t g = it % key_value_heads, t = it / key_value_heads;
        const uint16_t* kr = (const uint16_t*)(const void*)(codes + it * row_bytes);
        const uint16_t* qg = query + g * group * head_dimension;
        const float scale = nn__silicon__half_to_float(scales[it]);
        float stack[KHRONOS_OPENCL1_BASE__SCORES_GROUP][7], c[KHRONOS_OPENCL1_BASE__SCORES_GROUP];
        uint32_t depth = 0u;
        for (uint32_t n = 0u; n < 64u; ++n) {
            for (uint64_t i = 0u; i < group; ++i) c[i] = 0.0f;
            for (uint32_t e = khronos_opencl1_base__zzprivate_reversed(n); e < (uint32_t)head_dimension; e += 64u) {
                const float lv = nn_base__float__multiply(scale, levels[((uint32_t)kr[e / per] >> (D * (e % per))) & mask]);
                for (uint64_t i = 0u; i < group; ++i) c[i] = nn_base__float__multiply_add(nn__silicon__half_to_float(qg[i * head_dimension + e]), lv, c[i]);
            }
            for (uint32_t m = n + 1u; (m & 1u) == 0u; m >>= 1) {
                --depth;
                for (uint64_t i = 0u; i < group; ++i) c[i] = nn_base__float__add(stack[i][depth], c[i]);
            }
            for (uint64_t i = 0u; i < group; ++i) stack[i][depth] = c[i];
            ++depth;
        }
        for (uint64_t i = 0u; i < group; ++i) scores[(g * group + i) * length + t] = stack[i][0] * inv;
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
 *   terms. The butterfly's order, nn's (2a): nn's bytes. `out` apart from `in` (▶ the door). */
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
            const float hl = khronos_opencl1_base__zzpackage_lanes_hadamard(lo, 256u), hh = khronos_opencl1_base__zzpackage_lanes_hadamard(hi, 256u);
            const float y0 = nn_base__float__add(hl, hh), y1 = nn_base__float__add(hl, -hh);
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
 *   gives a lane an output and `block` terms. The butterfly's order, nn's (2a): nn's bytes. `out` apart from `in`, as nn's
 *   door asks. */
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
        const uint32_t l0 = khronos_opencl1_base__zzpackage_a_pair(pairs, b & 0xFFu) | (khronos_opencl1_base__zzpackage_a_pair(pairs, (b >> 8) & 0xFFu) << 16);
        const uint32_t l1 = khronos_opencl1_base__zzpackage_a_pair(pairs, (b >> 16) & 0xFFu) | (khronos_opencl1_base__zzpackage_a_pair(pairs, b >> 24) << 16);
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
    khronos_opencl1_base__zzpackage_a_pairs_stage(pairs);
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
/* ⭐ A's `x` QUANTISED ONCE A CALL (the A/B of item 3, internal: `SILVANN_OPENCL1_A_X_ONCE=a|b`, ▶ doors.cuh) — `count` vectors of
 *   `columns` halves (`values + i · columns`) each to its int8 bytes (`q + i · columns`) and its largest's bits (`bits[i]`, the
 *   quotients' index), a block a vector: the largest by the block's fold (a tree, log of the lanes deep), then every column by
 *   `a_quantise` in parallel — the same bytes and the same bits as `a_stage`'s, so the GEMVs below read what each of their
 *   blocks made before. */
static __device__ inline void khronos_opencl1_base__zzprivate_a_quantise_vectors(uint8_t* q, uint32_t* bits, const uint16_t* values, uint64_t count,
                                                                                 uint64_t columns, const float* quotients) {
    for (uint64_t g = nn__silicon__block(); g < count; g += nn__silicon__blocks()) {
        const uint16_t* x = values + g * columns;
        const uint32_t b = khronos_opencl1_base__zzprivate_a_largest(x, columns);
        const float inverse = quotients[b];
        uint32_t* qg = (uint32_t*)(void*)(q + g * columns);
        for (uint64_t w = nn__silicon__lane(); w < columns / 4u; w += nn__silicon__lanes())
            qg[w] = khronos_opencl1_base__zzpackage_a_quantise(x[4u * w], inverse) | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 1u], inverse) << 8)
                  | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 2u], inverse) << 16)
                  | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 3u], inverse) << 24);
        if (nn__silicon__lane() == 0u) bits[g] = b;
    }
}
/* Sixteen bytes of codes (four words) against eight words of `x`'s int8 bytes: arm (a) by the product table, `level[c] · v` a
 * lookup a code; arm (b) a byte through the pairs table to its two int8 levels, four a word, and the four-byte dot. */
static __device__ inline int32_t khronos_opencl1_base__zzprivate_a_dot_arm(const uint32_t* cw, const uint32_t* qw, const uint16_t* pairs, int32_t acc,
                                                                          const uint64_t arm) {
    if (arm == 2u) return khronos_opencl1_base__zzprivate_a_dot(cw, qw, pairs, acc);
    for (uint64_t q = 0u; q < 4u; ++q) {
        const uint32_t b = cw[q], x0 = qw[2u * q], x1 = qw[2u * q + 1u];
        acc += khronos_opencl1_base__zzpackage_a_product(b & 15u, x0 & 0xFFu) + khronos_opencl1_base__zzpackage_a_product((b >> 4) & 15u, (x0 >> 8) & 0xFFu)
             + khronos_opencl1_base__zzpackage_a_product((b >> 8) & 15u, (x0 >> 16) & 0xFFu) + khronos_opencl1_base__zzpackage_a_product((b >> 12) & 15u, x0 >> 24)
             + khronos_opencl1_base__zzpackage_a_product((b >> 16) & 15u, x1 & 0xFFu) + khronos_opencl1_base__zzpackage_a_product((b >> 20) & 15u, (x1 >> 8) & 0xFFu)
             + khronos_opencl1_base__zzpackage_a_product((b >> 24) & 15u, (x1 >> 16) & 0xFFu) + khronos_opencl1_base__zzpackage_a_product(b >> 28, x1 >> 24);
    }
    return acc;
}
/* The gates and ups from `x` quantised once (▶ `a_quantise_vectors`, one vector): as `a_gemv_rows`, a run `R` rows, `x`'s words
 *   read where each block made them before; `arm` 1 the product table, 2 the pairs and the dot. */
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv_once(uint16_t* out, nn__matrix_groups gate, const uint8_t* q, const uint32_t* xbits,
                                                                          uint64_t columns, const uint16_t* pairs, const float* quotients, float third,
                                                                          unsigned int* overflowed, uint64_t R, uint64_t arm) {
    if (arm == 1u) khronos_opencl1_base__zzpackage_a_products_stage(pairs);
    else khronos_opencl1_base__zzpackage_a_pairs_stage(pairs);
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__GEMV_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t span = runs * R, row_bytes = columns / 2u;
    const float c = quotients[32768u + xbits[0]];
    const uint32_t* qx = (const uint32_t*)(const void*)q;
    uint64_t units = 0u;
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) units += (gate.rows[i] + span - 1u) / span;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        uint64_t i = 0u, first = 0u;
        while (u >= first + (gate.rows[i] + span - 1u) / span) { first += (gate.rows[i] + span - 1u) / span; ++i; }
        const uint64_t r0 = (u - first) * span + (lane / W) * R, rows = gate.rows[i];
        const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[i] + r0 * row_bytes;
        int32_t part[4] = { 0, 0, 0, 0 };
        for (uint64_t at = 16u * j; at < row_bytes; at += 16u * W) {
            uint32_t qw[8];
            for (uint64_t w = 0u; w < 8u; ++w) qw[w] = qx[at / 2u + w];
            for (uint64_t k = 0u; k < R; ++k)
                if (r0 + k < rows) part[k] = khronos_opencl1_base__zzprivate_a_dot_arm((const uint32_t*)(codes + k * row_bytes + at), qw, pairs, part[k], arm);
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
/* The downs from each group's `x` quantised once (▶ `a_quantise_vectors`, a vector a group): as `a_gemv_sum_rows` onto the
 *   residual, the groups' values in their order. */
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv_sum_once(uint16_t* out, nn__matrix_groups gate, const uint8_t* q, const uint32_t* xbits,
                                                                              const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns,
                                                                              const uint16_t* pairs, const float* quotients, float third,
                                                                              unsigned int* overflowed, uint64_t R, uint64_t arm) {
    if (arm == 1u) khronos_opencl1_base__zzpackage_a_products_stage(pairs);
    else khronos_opencl1_base__zzpackage_a_pairs_stage(pairs);
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__GEMV_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t span = runs * R, units = (rows + span - 1u) / span, row_bytes = columns / 2u;
    for (uint64_t u = nn__silicon__block(); u < units; u += nn__silicon__blocks()) {
        const uint64_t r0 = u * span + (lane / W) * R;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i) {
            const float c = quotients[32768u + xbits[i]];
            const uint32_t* qx = (const uint32_t*)(const void*)(q + i * columns);
            const uint8_t* codes = (const uint8_t*)(uintptr_t)gate.codes[i] + r0 * row_bytes;
            const uint8_t* lut = (const uint8_t*)(uintptr_t)gate.luts[i];
            const float wi = nn__silicon__half_to_float(weight[gate.out_at[i]]);
            int32_t part[4] = { 0, 0, 0, 0 };
            for (uint64_t at = 16u * j; at < row_bytes; at += 16u * W) {
                uint32_t qw[8];
                for (uint64_t w = 0u; w < 8u; ++w) qw[w] = qx[at / 2u + w];
                for (uint64_t k = 0u; k < R; ++k)
                    if (r0 + k < rows) part[k] = khronos_opencl1_base__zzprivate_a_dot_arm((const uint32_t*)(codes + k * row_bytes + at), qw, pairs, part[k], arm);
            }
            for (uint64_t k = 0u; k < R; ++k) {
                const uint64_t r = r0 + k;
                const int32_t sum = khronos_opencl1_base__zzpackage_lanes_sum_each_int(r < rows ? part[k] : 0, (uint32_t)W);
                if (j == 0u && r < rows)
                    acc[k] = nn_base__float__multiply_add(khronos_opencl1_base__zzpackage_a_value(sum, c, khronos_opencl1_base__zzprivate_a_scale(lut, r), third),
                                                          wi, acc[k]);
            }
        }
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            if (j == 0u && r < rows) out[r] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(residual[r]), acc[k]), overflowed);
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
/* The downs, weighted, onto the residual: a run `R` rows, each group's integers folded, then its value onto the row's sum
 *   in the groups' order from 0, one fused multiply-add with its weight (nn's `nn_base__float__multiply_add`), the
 *   residual added once, as nn's body. `residual` may be `out`: a row's one writer reads its element first. With
 *   `products`, each pick's value in its slot instead and its weight beside the `slots` slots (`…_grouped_products_…`). */
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv_sum_rows(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                              const uint16_t* weight, const uint16_t* residual, uint64_t rows,
                                                                              uint64_t columns, const uint16_t* pairs, const float* quotients,
                                                                              float third, unsigned int* overflowed, float* products, uint64_t slots,
                                                                              const uint64_t R) {
    khronos_opencl1_base__zzpackage_a_pairs_stage(pairs);
    const uint64_t lane = nn__silicon__lane(), W = KHRONOS_OPENCL1_BASE__GEMV_RUN, runs = nn__silicon__lanes() / W, j = lane % W;
    const uint64_t span = runs * R, units = (rows + span - 1u) / span, row_bytes = columns / 2u;
    uint32_t bits[NN__MATRIX_GROUPS__MAX];
    for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i)
        bits[i] = khronos_opencl1_base__zzprivate_a_largest(values + i * columns, columns);
    if (products && nn__silicon__block() == 0u && lane == 0u)
        for (uint64_t i = 0u; i < gate.count && i < NN__MATRIX_GROUPS__MAX; ++i)
            products[slots * rows + gate.out_at[i]] = nn__silicon__half_to_float(weight[gate.out_at[i]]);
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
                    const float value = khronos_opencl1_base__zzpackage_a_value(sum, c, khronos_opencl1_base__zzprivate_a_scale(lut, r), third);
                    if (products) products[gate.out_at[i] * rows + r] = value;
                    else acc[k] = nn_base__float__multiply_add(value, wi, acc[k]);
                }
            }
        }
        for (uint64_t k = 0u; k < R; ++k) {
            const uint64_t r = r0 + k;
            if (j == 0u && r < rows && !products) out[r] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(residual[r]), acc[k]), overflowed);
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv_sum(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                                         const uint16_t* residual, uint64_t rows, uint64_t columns, const uint16_t* pairs,
                                                                         const float* quotients, float third, unsigned int* overflowed, float* products, uint64_t slots) {
    khronos_opencl1_base__zzprivate_a_gemv_sum_rows(out, gate, values, weight, residual, rows, columns, pairs, quotients, third, overflowed, products, slots, 1u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv_sum2(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                                          const uint16_t* residual, uint64_t rows, uint64_t columns, const uint16_t* pairs,
                                                                          const float* quotients, float third, unsigned int* overflowed, float* products, uint64_t slots) {
    khronos_opencl1_base__zzprivate_a_gemv_sum_rows(out, gate, values, weight, residual, rows, columns, pairs, quotients, third, overflowed, products, slots, 2u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_gemv_sum4(uint16_t* out, nn__matrix_groups gate, const uint16_t* values, const uint16_t* weight,
                                                                          const uint16_t* residual, uint64_t rows, uint64_t columns, const uint16_t* pairs,
                                                                          const float* quotients, float third, unsigned int* overflowed, float* products, uint64_t slots) {
    khronos_opencl1_base__zzprivate_a_gemv_sum_rows(out, gate, values, weight, residual, rows, columns, pairs, quotients, third, overflowed, products, slots, 4u);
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
    khronos_opencl1_base__zzpackage_a_pairs_stage(pairs);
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
                    lv[2u * g] = khronos_opencl1_base__zzpackage_a_pair(pairs, b & 0xFFu) | (khronos_opencl1_base__zzpackage_a_pair(pairs, (b >> 8) & 0xFFu) << 16);
                    lv[2u * g + 1u] = khronos_opencl1_base__zzpackage_a_pair(pairs, (b >> 16) & 0xFFu) | (khronos_opencl1_base__zzpackage_a_pair(pairs, b >> 24) << 16);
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

/* ⭐ …AND THE SAME GEMM ON INTEL'S MATRIX ENGINES (XMX), on a card whose OpenCL reports
 *   `cl_intel_subgroup_matrix_multiply_accumulate` (▶ nn.cuh, the program built with `KHRONOS_OPENCL1_BASE__XMX`; doors.cuh
 *   launches these kernels on such a card alone). A's row is an integer, `Σ q · level` in int32, the same in any order
 *   (src/docs/design/pending/integer_experts.md §1), so the engine's int8 product-sum (`xmx_rows`: an 8 × 32 tile of
 *   int8 by a 32 × 16 one of int8 onto 8 × 16 int32) is nn's integer exactly; the float steps after it are `a_value`'s,
 *   nn's. Every group of a call in one launch, where the GEMM above takes a launch a group:
 *   · `a_xmx_quantise` — every pair of every group quantised once, a block a pair, as `a_quantise_rows` does: pair `g`
 *     counted over the groups in order, its largest's bits at `bits[g]`, its int8 values at `q + g · columns`
 *   · `a_xmx` / `a_xmx_sum` — a block an item, an item 16 weight rows (lane `n` of each sub-group the item's row `n`) by
 *     `8 · XMX_TILES` pairs of one group, its 32-column steps a run a sub-group (`xmx_rows`, written in OpenCL C by the
 *     generator): a step's sixteen bytes of a row's codes turned into its 32 int8 levels once (through `pairs`, held in the
 *     block's shared memory where the build holds the levels, `pairs_stage`) for every tile of 8 pairs, a tile's 32 values
 *     of each pair two bytes a lane; then each tile's sums the sub-groups' integers added (`sub_groups_sum8_int`). A pair's
 *     value is `a_value`'s, written as a half or added onto its out-row's running sum with the pair's weight (each step
 *     rounded), by the first sub-group's lane holding its row. A row past `held` adds nothing.
 *   A sub-group is lanes `16s … 16s + 15` of its block, and every lane of it reaches each product, the item, the step and
 *   the tile being the sub-group's; every lane of the block reaches each sum, the item being the block's. */
#define KHRONOS_OPENCL1_BASE__XMX_TILES 4u
static __device__ inline void khronos_opencl1_base__zzprivate_a_xmx_quantise(uint8_t* q, uint32_t* bits, const uint16_t* values, const uint32_t* rows,
                                                                             nn__expert_groups gate, uint64_t columns, const float* quotients) {
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate.count && i < NN__EXPERT_GROUPS__MAX; ++i) total += gate.pairs[i];
    for (uint64_t g = nn__silicon__block(); g < total; g += nn__silicon__blocks()) {
        uint64_t i = 0u, j = g;
        while (j >= gate.pairs[i]) { j -= gate.pairs[i]; ++i; }
        const uint16_t* x = values + (uint64_t)rows[2u * (gate.pairs_at[i] + j)] * columns;
        const uint32_t b = khronos_opencl1_base__zzprivate_a_largest(x, columns);
        const float inverse = quotients[b];
        uint32_t* qg = (uint32_t*)(void*)(q + g * columns);
        for (uint64_t w = nn__silicon__lane(); w < columns / 4u; w += nn__silicon__lanes())
            qg[w] = khronos_opencl1_base__zzpackage_a_quantise(x[4u * w], inverse) | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 1u], inverse) << 8)
                  | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 2u], inverse) << 16)
                  | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 3u], inverse) << 24);
        if (nn__silicon__lane() == 0u) bits[g] = b;
    }
}
/* A tile's eight pairs, from `sums[t]` on: their sums added over the block's sub-groups (every lane of the block reaching it
 * where the tile has a pair), and each pair's value written by the lane holding its row where `writes`. */
static __device__ inline void khronos_opencl1_base__zzprivate_a_xmx_tile(uint16_t* out, float* acc, int32_t* sums, const uint64_t t, uint64_t p0, uint64_t count,
                                                                         uint64_t first, uint64_t pairs_at, uint64_t out_rows, uint64_t out_at, uint64_t r,
                                                                         bool writes, const uint32_t* rows, const uint32_t* bits, const uint16_t* weight,
                                                                         const uint8_t* scales, const float* quotients, float third, unsigned int* overflowed,
                                                                         const uint32_t SUM) {
    if (p0 + t >= count) return;
    khronos_opencl1_base__zzpackage_sub_groups_sum8_int(sums + t);
    if (!writes) return;
    const uint16_t scale = khronos_opencl1_base__zzprivate_a_scale(scales, r);
    for (uint64_t m = 0u; m < 8u; ++m) {
        const uint64_t jj = p0 + t + m;
        if (jj >= count) break;
        const uint32_t* pair = rows + 2u * (pairs_at + jj);
        const uint64_t to = (uint64_t)pair[1] * out_rows + r;
        const float v = khronos_opencl1_base__zzpackage_a_value(sums[t + m], quotients[32768u + bits[first + jj]], scale, third);
        if (SUM) acc[to] = nn_base__float__add(acc[to], nn_base__float__multiply(v, nn__silicon__half_to_float(weight[pair[0]])));
        else out[out_at + to] = nn_base__half__from_float(v, overflowed);
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_xmx_of(uint16_t* out, float* acc, nn__expert_groups gate, const uint8_t* q,
                                                                       const uint32_t* bits, const uint32_t* rows, const uint16_t* weight, uint64_t columns,
                                                                       uint64_t held, const uint16_t* pairs, const float* quotients, float third,
                                                                       unsigned int* overflowed, const uint32_t SUM) {
    const uint64_t P = 8u * KHRONOS_OPENCL1_BASE__XMX_TILES, row_bytes = columns / 2u, steps = row_bytes / 16u;
    const uint64_t lane = nn__silicon__lane(), n = lane % 16u, s = lane / 16u, subs = nn__silicon__lanes() / 16u;
    uint64_t items = 0u;
    for (uint64_t i = 0u; i < gate.count && i < NN__EXPERT_GROUPS__MAX; ++i) items += ((gate.out_rows[i] + 15u) / 16u) * ((gate.pairs[i] + P - 1u) / P);
    if (subs == 0u) return;
    khronos_opencl1_base__zzpackage_pairs_stage(pairs);
    const uint64_t per = (steps + subs - 1u) / subs;               /* a sub-group's steps, one run of them */
    for (uint64_t it = nn__silicon__block(); it < items; it += nn__silicon__blocks()) {
        /* the item's group — its fields, its place among its items, and its first pair among the call's — read with every
         * group's index a constant, so the groups stay the kernel's arguments and are never copied to be indexed */
        uint64_t within = it, first = 0u, codes = 0u, luts = 0u, out_rows = 0u, out_at = 0u, pairs_at = 0u, count = 0u;
        bool found = false;
        for (uint64_t g = 0u; g < NN__EXPERT_GROUPS__MAX; ++g) {
            const uint64_t made = g < gate.count ? ((gate.out_rows[g] + 15u) / 16u) * ((gate.pairs[g] + P - 1u) / P) : 0u;
            if (!found && within < made) {
                found = true;
                codes = gate.codes[g]; luts = gate.luts[g]; out_rows = gate.out_rows[g]; out_at = gate.out_at[g];
                pairs_at = gate.pairs_at[g]; count = gate.pairs[g];
            } else if (!found) {
                within -= made;
                first += gate.pairs[g];
            }
        }
        const uint64_t tiles = (count + P - 1u) / P;
        const uint64_t r = (within / tiles) * 16u + n, p0 = (within % tiles) * P;
        const bool real = r < out_rows && r < held;
        const uint8_t* row = (const uint8_t*)(uintptr_t)codes + (real ? r : 0u) * row_bytes;
        /* the sub-group's run of steps, its sums in the lane's registers through them (▶ `xmx_rows`) */
        int32_t sums[32];
        const uint64_t last = (s + 1u) * per < steps ? (s + 1u) * per : steps;
        khronos_opencl1_base__zzpackage_xmx_rows(sums, row, q + (first + p0) * columns, pairs, (uint32_t)columns,
                                                 (uint32_t)(count - p0 < P ? count - p0 : P), (uint32_t)(s * per < last ? s * per : last), (uint32_t)last,
                                                 real ? 1u : 0u);
        /* each tile's eight sums added over the sub-groups, then its pairs' values: the tiles written out, each a constant
         * place in `sums` */
        const uint8_t* scales = (const uint8_t*)(uintptr_t)luts;
        khronos_opencl1_base__zzprivate_a_xmx_tile(out, acc, sums, 0u, p0, count, first, pairs_at, out_rows, out_at, r, s == 0u && real, rows, bits, weight,
                                                   scales, quotients, third, overflowed, SUM);
        khronos_opencl1_base__zzprivate_a_xmx_tile(out, acc, sums, 8u, p0, count, first, pairs_at, out_rows, out_at, r, s == 0u && real, rows, bits, weight,
                                                   scales, quotients, third, overflowed, SUM);
        khronos_opencl1_base__zzprivate_a_xmx_tile(out, acc, sums, 16u, p0, count, first, pairs_at, out_rows, out_at, r, s == 0u && real, rows, bits, weight,
                                                   scales, quotients, third, overflowed, SUM);
        khronos_opencl1_base__zzprivate_a_xmx_tile(out, acc, sums, 24u, p0, count, first, pairs_at, out_rows, out_at, r, s == 0u && real, rows, bits, weight,
                                                   scales, quotients, third, overflowed, SUM);
    }
}
/* …and a work-group's tile at a time (`xmx_i8_tiled`), where every group has 32 pairs or more (▶ doors.cuh): the block one
 *   tile of one group's `32 · 16 / sp` rows by `32 · sp` pairs, the tiles over the groups in order, every pair's value
 *   `a_value`'s on the same integer as the items' — nn's bytes. */
static __device__ inline void khronos_opencl1_base__zzprivate_a_xmx_tiled_of(uint16_t* out, float* acc, nn__expert_groups gate, const uint8_t* q,
                                                                             const uint32_t* bits, const uint32_t* rows, const uint16_t* weight, uint64_t columns,
                                                                             uint64_t held, const uint16_t* pairs, const float* quotients, float third,
                                                                             unsigned int* overflowed, uint64_t sp, const uint32_t SUM) {
    const uint64_t lane = nn__silicon__lane(), n = lane % 16u, s = lane / 16u, sr = 16u / sp, RW = 32u * sr, PW = 32u * sp, row_bytes = columns / 2u;
    khronos_opencl1_base__zzpackage_pairs_stage(pairs);
    uint64_t total = 0u;
    for (uint64_t g = 0u; g < NN__EXPERT_GROUPS__MAX; ++g)
        if (g < gate.count) total += ((gate.out_rows[g] + RW - 1u) / RW) * ((gate.pairs[g] + PW - 1u) / PW);
    for (uint64_t t = nn__silicon__block(); t < total; t += nn__silicon__blocks()) {
        uint64_t within = t, first = 0u, codes = 0u, luts = 0u, out_rows = 0u, out_at = 0u, pairs_at = 0u, count = 0u;
        bool found = false;
        for (uint64_t g = 0u; g < NN__EXPERT_GROUPS__MAX; ++g) {
            const uint64_t made = g < gate.count ? ((gate.out_rows[g] + RW - 1u) / RW) * ((gate.pairs[g] + PW - 1u) / PW) : 0u;
            if (!found && within < made) {
                found = true;
                codes = gate.codes[g]; luts = gate.luts[g]; out_rows = gate.out_rows[g]; out_at = gate.out_at[g];
                pairs_at = gate.pairs_at[g]; count = gate.pairs[g];
            } else if (!found) {
                within -= made;
                first += g < gate.count ? gate.pairs[g] : 0u;
            }
        }
        const uint64_t ptiles = (count + PW - 1u) / PW, r0 = (within / ptiles) * RW, p0 = (within % ptiles) * PW;
        const uint64_t end = p0 + PW < count ? p0 + PW : count, real_rows = out_rows < held ? out_rows : held;
        int32_t sums[64];
        khronos_opencl1_base__zzpackage_xmx_i8_tiled(sums, (const uint8_t*)(uintptr_t)codes, (uint32_t)row_bytes, (uint32_t)real_rows, (uint32_t)r0,
                                                     q + (first + p0) * columns, (uint32_t)(end - p0), (uint32_t)columns, (uint32_t)sp, pairs);
        const uint8_t* scales = (const uint8_t*)(uintptr_t)luts;
        for (uint64_t nt = 0u; nt < 2u; ++nt) {
            const uint64_t r = r0 + 32u * (s % sr) + 16u * nt + n;
            if (r >= out_rows || r >= held) continue;
            const uint16_t scale = khronos_opencl1_base__zzprivate_a_scale(scales, r);
            for (uint64_t mt = 0u; mt < 4u; ++mt)
                for (uint64_t m = 0u; m < 8u; ++m) {
                    const uint64_t jj = p0 + 32u * (s / sr) + 8u * mt + m;
                    if (jj >= end) break;
                    const uint32_t* pair = rows + 2u * (pairs_at + jj);
                    const uint64_t to = (uint64_t)pair[1] * out_rows + r;
                    const float v = khronos_opencl1_base__zzpackage_a_value(sums[(4u * nt + mt) * 8u + m], quotients[32768u + bits[first + jj]], scale, third);
                    if (SUM) acc[to] = nn_base__float__add(acc[to], nn_base__float__multiply(v, nn__silicon__half_to_float(weight[pair[0]])));
                    else out[out_at + to] = nn_base__half__from_float(v, overflowed);
                }
        }
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_xmx_tiled(uint16_t* out, nn__expert_groups gate, const uint8_t* q, const uint32_t* bits,
                                                                          const uint32_t* rows, uint64_t columns, const uint16_t* pairs, const float* quotients,
                                                                          float third, uint64_t sp, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_a_xmx_tiled_of(out, 0, gate, q, bits, rows, 0, columns, 0xFFFFFFFFFFFFFFFFull, pairs, quotients, third, overflowed, sp, 0u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_xmx_sum_tiled(float* acc, nn__expert_groups gate, const uint8_t* q, const uint32_t* bits,
                                                                              const uint32_t* rows, const uint16_t* weight, uint64_t columns, uint64_t held,
                                                                              const uint16_t* pairs, const float* quotients, float third, uint64_t sp) {
    khronos_opencl1_base__zzprivate_a_xmx_tiled_of(0, acc, gate, q, bits, rows, weight, columns, held, pairs, quotients, third, 0, sp, 1u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_xmx(uint16_t* out, nn__expert_groups gate, const uint8_t* q, const uint32_t* bits,
                                                                    const uint32_t* rows, uint64_t columns, const uint16_t* pairs, const float* quotients,
                                                                    float third, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_a_xmx_of(out, 0, gate, q, bits, rows, 0, columns, 0xFFFFFFFFFFFFFFFFull, pairs, quotients, third, overflowed, 0u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_a_xmx_sum(float* acc, nn__expert_groups gate, const uint8_t* q, const uint32_t* bits,
                                                                        const uint32_t* rows, const uint16_t* weight, uint64_t columns, uint64_t held,
                                                                        const uint16_t* pairs, const float* quotients, float third) {
    khronos_opencl1_base__zzprivate_a_xmx_of(0, acc, gate, q, bits, rows, weight, columns, held, pairs, quotients, third, 0, 1u);
}

/* ⭐ fastGEMMint8 (NN-314, ▶ nn's `nn__matrix__matrix_multiply_fast_int8_…`): tqint8 × tqint8 on Intel's matrix engines, nn's
 *   bytes. A work-group `INT8_SGM` × `INT8_SGN` sub-groups, each `I8_MT · 8` pairs by `I8_NT · 16` weight rows in registers (▶ the
 *   generator's `xmx_i8_regs`); the work-groups walk the pairs within a span of weight rows, so a span's rows are read from
 *   memory once and the pairs' tqint8 rows (small) from the cache. The answer nn's: `(s_b · s_a) · sum`, written as a half
 *   (`sum` 0) — by the card's own conversion with nn's bits (▶ `half_bits`), the fault word raised once a tile — or added onto
 *   the downs' running fp32 sum with the pick's weight (`sum` 1). */
#include "int8_shape.cuh"
static __device__ inline void khronos_opencl1_base__zzprivate_fast_int8(uint16_t* out, float* acc, const uint8_t* w, const float* row_scales,
                                                                        const uint8_t* q, const uint32_t* bits, const uint32_t* rows, const uint16_t* weight,
                                                                        uint64_t count, uint64_t out_rows, uint64_t columns, uint64_t sum,
                                                                        unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), n = lane % 16u, s = lane / 16u;
    const uint64_t PT = 8u * KHRONOS_OPENCL1_BASE__INT8_MT * KHRONOS_OPENCL1_BASE__INT8_SGM, RT = 16u * KHRONOS_OPENCL1_BASE__INT8_NT * KHRONOS_OPENCL1_BASE__INT8_SGN;
    const uint64_t ptiles = (count + PT - 1u) / PT, tiles = ptiles * ((out_rows + RT - 1u) / RT);
    for (uint64_t t = nn__silicon__block(); t < tiles; t += nn__silicon__blocks()) {
        const uint64_t p0 = (t % ptiles) * PT + (s % KHRONOS_OPENCL1_BASE__INT8_SGM) * 8u * KHRONOS_OPENCL1_BASE__INT8_MT;
        const uint64_t r0 = (t / ptiles) * RT + (s / KHRONOS_OPENCL1_BASE__INT8_SGM) * 16u * KHRONOS_OPENCL1_BASE__INT8_NT;
        int32_t sums[8u * KHRONOS_OPENCL1_BASE__INT8_MT * KHRONOS_OPENCL1_BASE__INT8_NT];
        khronos_opencl1_base__zzpackage_xmx_i8_regs(sums, q, w, (uint32_t)count, (uint32_t)out_rows, (uint32_t)columns, (uint32_t)p0, (uint32_t)r0);
        uint32_t over = 0u;
        for (uint64_t j = 0u; j < KHRONOS_OPENCL1_BASE__INT8_NT; ++j) {
            const uint64_t r = r0 + 16u * j + n;
            if (r >= out_rows) continue;
            const float row_scale = row_scales[r];
            for (uint64_t i = 0u; i < KHRONOS_OPENCL1_BASE__INT8_MT; ++i)
                for (uint64_t m = 0u; m < 8u; ++m) {
                    const uint64_t p = p0 + 8u * i + m;
                    if (p >= count) break;
                    const float answer = nn_base__matrix__fast_int8_answer(sums[(i * KHRONOS_OPENCL1_BASE__INT8_NT + j) * 8u + m], row_scale,
                                                                           nn_base__matrix__fast_int8_scale(bits[p]));
                    const uint64_t to = (uint64_t)rows[2u * p + 1u] * out_rows + r;
                    if (sum) acc[to] = nn_base__float__add(acc[to], nn_base__float__multiply(answer, nn__silicon__half_to_float(weight[rows[2u * p]])));
                    else {
                        const uint32_t h = khronos_opencl1_base__zzpackage_half_bits(answer);
                        over |= h >> 16;
                        out[to] = (uint16_t)h;
                    }
                }
        }
        if (over != 0u && overflowed) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}
/* …and against tq4 codes as they are in memory, each tile's expanded on chip through A's pairs table (▶ the generator's
 *   `xmx_i8_regs4`), each row's `s_b` made from its scale here. */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_int8_4(uint16_t* out, float* acc, const uint8_t* codes, const uint8_t* scales,
                                                                          const uint8_t* q, const uint32_t* bits, const uint32_t* rows, const uint16_t* weight,
                                                                          uint64_t count, uint64_t out_rows, uint64_t columns, uint64_t sum, const uint16_t* pairs,
                                                                          unsigned int* overflowed) {
    khronos_opencl1_base__zzpackage_pairs_stage(pairs);
    const uint64_t lane = nn__silicon__lane(), n = lane % 16u, s = lane / 16u;
    const uint64_t PT = 8u * KHRONOS_OPENCL1_BASE__INT8_MT * KHRONOS_OPENCL1_BASE__INT8_SGM, RT = 16u * KHRONOS_OPENCL1_BASE__INT8_NT * KHRONOS_OPENCL1_BASE__INT8_SGN;
    const uint64_t ptiles = (count + PT - 1u) / PT, tiles = ptiles * ((out_rows + RT - 1u) / RT);
    for (uint64_t t = nn__silicon__block(); t < tiles; t += nn__silicon__blocks()) {
        const uint64_t p0 = (t % ptiles) * PT + (s % KHRONOS_OPENCL1_BASE__INT8_SGM) * 8u * KHRONOS_OPENCL1_BASE__INT8_MT;
        const uint64_t r0 = (t / ptiles) * RT + (s / KHRONOS_OPENCL1_BASE__INT8_SGM) * 16u * KHRONOS_OPENCL1_BASE__INT8_NT;
        int32_t sums[8u * KHRONOS_OPENCL1_BASE__INT8_MT * KHRONOS_OPENCL1_BASE__INT8_NT];
        khronos_opencl1_base__zzpackage_xmx_i8_regs4(sums, q, codes, (uint32_t)count, (uint32_t)out_rows, (uint32_t)columns, (uint32_t)p0, (uint32_t)r0, pairs);
        uint32_t over = 0u;
        for (uint64_t j = 0u; j < KHRONOS_OPENCL1_BASE__INT8_NT; ++j) {
            const uint64_t r = r0 + 16u * j + n;
            if (r >= out_rows) continue;
            const float row_scale = nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)scales[2u * r] | ((uint32_t)scales[2u * r + 1u] << 8)));
            for (uint64_t i = 0u; i < KHRONOS_OPENCL1_BASE__INT8_MT; ++i)
                for (uint64_t m = 0u; m < 8u; ++m) {
                    const uint64_t p = p0 + 8u * i + m;
                    if (p >= count) break;
                    const float answer = nn_base__matrix__fast_int8_answer(sums[(i * KHRONOS_OPENCL1_BASE__INT8_NT + j) * 8u + m], row_scale,
                                                                           nn_base__matrix__fast_int8_scale(bits[p]));
                    const uint64_t to = (uint64_t)rows[2u * p + 1u] * out_rows + r;
                    if (sum) acc[to] = nn_base__float__add(acc[to], nn_base__float__multiply(answer, nn__silicon__half_to_float(weight[rows[2u * p]])));
                    else {
                        const uint32_t h = khronos_opencl1_base__zzpackage_half_bits(answer);
                        over |= h >> 16;
                        out[to] = (uint16_t)h;
                    }
                }
        }
        if (over != 0u && overflowed) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}
/* ⭐ fastGEMVint8 (NN-314, ▶ nn's `nn__vector__matrix_multiply_vector_…_fast_int8_…`): a sub-group a row, its dot against `x`'s
 *   tqint8 bytes (▶ the generator's `i8_row_dot`), the groups' staged int8 levels in `g` (`codes` the levels, `luts` the rows'
 *   `s_b`). `sum` 0: each group's answers into `out + out_at[i]`, one vector (`q`, `bits[0]`); `sum` 1: a row of every group onto
 *   the residual with its weight, the groups in order, group `i` against its own vector (`q + i · columns`, `bits[i]`), as nn's
 *   body. */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_int8_gemv(uint16_t* out, nn__matrix_groups g, const uint8_t* q, const uint32_t* bits,
                                                                             const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t columns,
                                                                             uint64_t sum, unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), per = nn__silicon__lanes() / 16u, s = lane / 16u;
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < NN__MATRIX_GROUPS__MAX; ++i) total += i < g.count ? g.rows[i] : 0u;
    if (sum) total = rows;
    for (uint64_t t = nn__silicon__block() * per + s; t < total; t += nn__silicon__blocks() * per) {
        if (sum) {
            float acc = 0.0f;
            for (uint64_t i = 0u; i < NN__MATRIX_GROUPS__MAX; ++i) {
                if (i >= g.count) break;
                const int32_t v = khronos_opencl1_base__zzpackage_i8_row_dot((const uint8_t*)(uintptr_t)g.codes[i] + t * columns, q + i * columns,
                                                                            (uint32_t)columns);
                const float answer = nn_base__matrix__fast_int8_answer(v, ((const float*)(uintptr_t)g.luts[i])[t], nn_base__matrix__fast_int8_scale(bits[i]));
                acc = nn_base__float__multiply_add(answer, nn__silicon__half_to_float(weight[g.out_at[i]]), acc);
            }
            if (lane % 16u == 0u) out[t] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(residual[t]), acc), overflowed);
        } else {
            uint64_t within = t, levels = 0u, row_scales = 0u, out_at = 0u;
            bool found = false;
            for (uint64_t i = 0u; i < NN__MATRIX_GROUPS__MAX; ++i) {
                const uint64_t made = i < g.count ? g.rows[i] : 0u;
                if (!found && within < made) { found = true; levels = g.codes[i]; row_scales = g.luts[i]; out_at = g.out_at[i]; }
                else if (!found) within -= made;
            }
            const int32_t v = khronos_opencl1_base__zzpackage_i8_row_dot((const uint8_t*)(uintptr_t)levels + within * columns, q, (uint32_t)columns);
            if (lane % 16u == 0u)
                out[out_at + within] = nn_base__half__from_float(nn_base__matrix__fast_int8_answer(v, ((const float*)(uintptr_t)row_scales)[within],
                                                                                                   nn_base__matrix__fast_int8_scale(bits[0])), overflowed);
        }
    }
}
/* fastGEMMint8's staging of a tq8 matrix (NN-314: once, where a site is bound to int8): each code its int8 level (nn's table),
 *   the same bytes' count as the codes, and each row's `s_b` (▶ nn's `nn_base__matrix__fast_int8_row_scale`). */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_int8_stage8(uint8_t* levels, float* row_scales, const uint8_t* codes, const uint8_t* scales,
                                                                               uint64_t rows, uint64_t columns) {
    const int8_t* table = nn_base__turboquant__levels_int8(8u);
    const uint64_t at = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(), every = nn__silicon__blocks() * nn__silicon__lanes();
    for (uint64_t e = at; e < rows * columns / 4u; e += every) {
        const uint32_t c = ((const uint32_t*)(const void*)codes)[e];
        ((uint32_t*)(void*)levels)[e] = (uint32_t)(uint8_t)table[c & 0xFFu] | ((uint32_t)(uint8_t)table[(c >> 8) & 0xFFu] << 8)
                                      | ((uint32_t)(uint8_t)table[(c >> 16) & 0xFFu] << 16) | ((uint32_t)(uint8_t)table[c >> 24] << 24);
    }
    for (uint64_t r = at; r < rows; r += every)
        row_scales[r] = nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)scales[2u * r] | ((uint32_t)scales[2u * r + 1u] << 8)));
}

/* ⭐ THE TYPED LIST's int8 ENTRIES (the fast int8 contract, ▶ `typed` above and doors.cuh's `typed_plan`): two launches. First
 *   each record's `a` quantised to tqint8 once a call, a block a record (▶ `a_quantise_vectors`: its largest by the block's fold,
 *   then every column), its bytes and its largest's bits into the plan's room; a tqint8 `a` is read as it is. Then a sub-group
 *   a row of `b`'s int8 levels (a tq8 matrix's staged as fastGEMVint8's, a tqint8 one's as they are) against it (▶ the
 *   generator's `i8_row_dot`), one exact int32, `(s_b · s_a) · sum`, the entry's steps and one store — nn's
 *   `nn__products__zzprivate_int8`. A record is `KHRONOS_OPENCL1_BASE__TYPED_INT8_WORDS` words: the levels, the rows' `s_b`
 *   (fp32), rows, columns, `a`, whether `a` is tqint8, the store's five words, where the kernel reads `a`'s int8 bytes, and
 *   `s_a`'s place (the largest's bits, or a tqint8 `a`'s fp32 scale). */
#ifndef KHRONOS_OPENCL1_BASE__TYPED_INT8_WORDS
#define KHRONOS_OPENCL1_BASE__TYPED_INT8_WORDS 14u
#endif
static __device__ inline void khronos_opencl1_base__zzprivate_typed_int8_quantise(const uint64_t* plan, uint64_t count, const float* quotients) {
    const uint64_t words = KHRONOS_OPENCL1_BASE__TYPED_INT8_WORDS;
    for (uint64_t g = nn__silicon__block(); g < count; g += nn__silicon__blocks()) {
        const uint64_t* record = plan + g * words;
        if (record[5] != 0u) continue;                    /* a tqint8 `a`: read as it is */
        const uint64_t columns = record[3];
        const uint16_t* x = (const uint16_t*)(uintptr_t)record[4];
        const uint32_t b = khronos_opencl1_base__zzprivate_a_largest(x, columns);
        const float inverse = quotients[b];
        uint32_t* qg = (uint32_t*)(uintptr_t)record[11];
        for (uint64_t w = nn__silicon__lane(); w < columns / 4u; w += nn__silicon__lanes())
            qg[w] = khronos_opencl1_base__zzpackage_a_quantise(x[4u * w], inverse) | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 1u], inverse) << 8)
                  | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 2u], inverse) << 16)
                  | (khronos_opencl1_base__zzpackage_a_quantise(x[4u * w + 3u], inverse) << 24);
        if (nn__silicon__lane() == 0u) *(uint32_t*)(uintptr_t)record[12] = b;
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_typed_int8(const uint64_t* plan, uint64_t count, const nn__products_step* steps,
                                                                         unsigned int* overflowed) {
    const uint64_t words = KHRONOS_OPENCL1_BASE__TYPED_INT8_WORDS, lane = nn__silicon__lane(), per = nn__silicon__lanes() / 16u, s = lane / 16u;
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < count; ++i) total += plan[i * words + 2u];
    for (uint64_t t = nn__silicon__block() * per + s; t < total; t += nn__silicon__blocks() * per) {
        uint64_t i = 0u, within = t;
        while (within >= plan[i * words + 2u]) { within -= plan[i * words + 2u]; ++i; }
        const uint64_t* record = plan + i * words;
        const uint64_t columns = record[3];
        const int32_t v = khronos_opencl1_base__zzpackage_i8_row_dot((const uint8_t*)(uintptr_t)record[0] + within * columns, (const uint8_t*)(uintptr_t)record[11],
                                                                    (uint32_t)columns);
        const float sa = record[5] != 0u ? *(const float*)(uintptr_t)record[12] : nn_base__matrix__fast_int8_scale(*(const uint32_t*)(uintptr_t)record[12]);
        const float answer = nn_base__matrix__fast_int8_answer(v, ((const float*)(uintptr_t)record[1])[within], sa);
        if (lane % 16u == 0u) khronos_opencl1_base__zzprivate_typed_store(record + 6, steps, within, answer, overflowed);
    }
}

/* The fast GEMM's A side made contiguous (▶ `xmx_fast_wide`): pair `i`'s row of `x` (`rows[2i]`) copied to row `i` of `out`, a
 * block a pair, `columns` halves a row. */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_gather(uint16_t* out, const uint16_t* x, const uint32_t* rows, uint64_t count,
                                                                          uint64_t columns) {
    for (uint64_t i = nn__silicon__block(); i < count; i += nn__silicon__blocks()) {
        const uint32_t* from = (const uint32_t*)(const void*)(x + (uint64_t)rows[2u * i] * columns);
        uint32_t* to = (uint32_t*)(void*)(out + i * columns);
        for (uint64_t w = nn__silicon__lane(); w < columns / 2u; w += nn__silicon__lanes()) to[w] = from[w];
    }
}
/* ⭐ THE FAST GEMM ON INTEL'S MATRIX ENGINES (NN-311) — nn's `nn__matrix__matrix_multiply_fast_fp16_fp16_fp16` and `…_tq8_tqfp16_fp16`,
 *   on a card built with `KHRONOS_OPENCL1_BASE__XMX` (▶ the XMX GEMM above; doors.cuh launches these there alone). Its
 *   answer is held to nn's body within the bench's bound, not to the bit (▶ nn's kernels.cuh). A sub-group of 16 lanes an
 *   item, an item 16 rows of the B side — weight rows, lane `n` row `n` — by `8 · tiles` of the A side (`tiles` 1, 2 or 4,
 *   the door's choice by the call's shape, ▶ doors.cuh), every column of them (`xmx_fast_rows`, the engine's loop, written in
 *   OpenCL C by the generator; the A side's rows read by the sub-group's block reads where `block`): no sum split between
 *   workers, so one call gives the same bits every time — and the same bits whatever `tiles`, each answer's sum the same
 *   steps in the same order (`MEASURED`, `micro_tile.py`: every tiling's answers the same bits). The items run a B tile's A tiles in turn, so a weight row's codes are read from the card's
 *   memory once and the activations, a prompt's few hundred rows, from its cache. Each answer is written by the lane
 *   holding its row: the coded forms `half(s_r · sum)`, or onto the downs' running sum `acc + (s_r · sum) · w`, the halves'
 *   form `half(sum)` — each half by the card's own conversion with nn's bits (▶ `half_bits`). It answers 1 where an answer
 *   overflowed a half, and its caller raises the fault word once a tile. */
static __device__ inline uint32_t khronos_opencl1_base__zzprivate_fast_tile(uint16_t* out, float* acc, const float* sums, const uint64_t t, uint64_t first,
                                                                            uint64_t count, uint64_t r, bool real, const uint32_t* rows, const uint16_t* weight,
                                                                            uint64_t out_rows, float scale, const uint32_t CODES) {
    uint32_t over = 0u;
    if (!real) return over;
    for (uint64_t m = 0u; m < 8u; ++m) {
        const uint64_t i = first + t + m;
        if (i >= count) break;
        if (CODES == 0u) {
            const uint32_t h = khronos_opencl1_base__zzpackage_half_bits(sums[t + m]);
            over |= h >> 16;
            out[i * out_rows + r] = (uint16_t)h;
        } else {
            const uint64_t to = (uint64_t)rows[2u * i + 1u] * out_rows + r;
            const float v = nn_base__float__multiply(sums[t + m], scale);
            if (acc) acc[to] = nn_base__float__add(acc[to], nn_base__float__multiply(v, nn__silicon__half_to_float(weight[rows[2u * i]])));
            else {
                const uint32_t h = khronos_opencl1_base__zzpackage_half_bits(v);
                over |= h >> 16;
                out[to] = (uint16_t)h;
            }
        }
    }
    return over;
}
/* …the coded form's halves in the work-group's tile (`xmx_wg`): the card's own conversion straight (▶ `half_card`), and nn's
 *   overflow by one compare of the eight answers (▶ `overflow8`). ⛔ ITS HALVES ARE nn's ONLY WHERE THE CARD'S CONVERSION IS: a NaN's
 *   payload is the card's, with no select (a select an answer costs this tile a sixth). test/src_opencl1_half_bits.py holds the
 *   card's conversion to nn's over all 2^32 floats, a bench case on every OpenCL 1.2 card (BENCH_HALF_ALL) — `MEASURED` 0 apart on
 *   the Arc Pro B70 (measurements/2026-12-21_float_tile_half_wave_b70.md); a card where it fails answers NaNs of its own here. All
 *   eight answers count for the fault: the tile's A rows past the call's read as zeros (the 2D block reads past the matrix), so
 *   a row past the call answers 0 and never overflows. */
static __device__ inline uint32_t khronos_opencl1_base__zzprivate_fast_tile_wg(uint16_t* out, const float* sums, uint64_t first, uint64_t count, uint64_t r,
                                                                               bool real, const uint32_t* rows, uint64_t out_rows, float scale) {
    if (!real) return 0u;
    const uint32_t over = khronos_opencl1_base__zzpackage_overflow8(sums, scale);
    for (uint64_t m = 0u; m < 8u; ++m) {
        const uint64_t i = first + m;
        if (i >= count) break;
        out[(uint64_t)rows[2u * i + 1u] * out_rows + r] = khronos_opencl1_base__zzpackage_half_card(nn_base__float__multiply(sums[m], scale));
    }
    return over;
}
/* …a routed layer's downs a call of several experts (▶ doors.cuh's grouped downs, the contract's group order): each pick's term
 *   into its own slot, `slots[(slot0 + i) · stride + r] = (s_r · sum) · w` — the product `fast_tile` adds onto the running sum,
 *   stored as it stands before that addition (two products, each rounded, nothing fused), so the pass after replays the addition. */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_terms(float* slots, const float* sums, const uint64_t t, uint64_t first, uint64_t count,
                                                                         uint64_t r, bool real, const uint32_t* rows, const uint16_t* weight, uint64_t stride,
                                                                         float scale, uint64_t slot0) {
    if (!real) return;
    for (uint64_t m = 0u; m < 8u; ++m) {
        const uint64_t i = first + t + m;
        if (i >= count) break;
        const float v = nn_base__float__multiply(sums[t + m], scale);
        slots[(slot0 + i) * stride + r] = nn_base__float__multiply(v, nn__silicon__half_to_float(weight[rows[2u * i]]));
    }
}
/* …and the pass after: every group's picks' terms added onto their out rows of `acc + out_at[g]`, the groups in their order, a lane a
 *   column — the additions each out row's element sees one after another in the order the per-expert calls made them. */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_downs_apply(float* acc, const float* slots, nn__expert_groups gate, const uint32_t* rows,
                                                                               uint64_t stride) {
    for (uint64_t r = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); r < stride; r += nn__silicon__blocks() * nn__silicon__lanes())
        for (uint64_t g = 0u; g < NN__EXPERT_GROUPS__MAX; ++g) {
            if (g >= gate.count || r >= gate.out_rows[g]) continue;
            for (uint64_t i = 0u; i < gate.pairs[g]; ++i) {
                const uint64_t p = gate.pairs_at[g] + i, to = gate.out_at[g] + (uint64_t)rows[2u * p + 1u] * gate.out_rows[g] + r;
                acc[to] = nn_base__float__add(acc[to], slots[p * stride + r]);
            }
        }
}
/* `CODES` 0 for halves, else the codes' width (4 or 8); `acc` null for answers written as halves, else the running sum the
 * downs add onto with the picks' weights `weight`. */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_of(uint16_t* out, float* acc, const uint8_t* b, uint64_t b_room, const uint8_t* scales,
                                                                      uint64_t scales_room, const uint16_t* a, const uint32_t* rows, const uint16_t* weight,
                                                                      uint64_t count, uint64_t out_rows, uint64_t inner, const uint16_t* levels, uint64_t tiles,
                                                                      uint64_t block, unsigned int* overflowed, const uint32_t CODES) {
    const uint64_t lane = nn__silicon__lane(), n = lane % 16u, subs = nn__silicon__lanes() / 16u;
    if (subs == 0u) return;
    if (CODES == 8u) khronos_opencl1_base__zzpackage_pairs_stage(levels);      /* the 8-bit levels, 256 halves, held */
    if (CODES == 4u) khronos_opencl1_base__zzpackage_words_stage(levels);      /* a byte's two 4-bit levels, 256 words, held */
    const uint64_t row_bytes = CODES ? nn__turboquant__row_bytes(CODES, inner) : 2u * inner;
    const uint64_t held_codes = row_bytes == 0u ? 0u : b_room / row_bytes;
    const uint64_t held = CODES ? (held_codes < scales_room / 2u ? held_codes : scales_room / 2u) : out_rows;
    /* `tiles` 8: a sub-group's 16 B rows by 64 A rows, the A side a contiguous copy (▶ `xmx_fast_wide`; the door made `a`, the
     *   pair `i`'s row at `i`) */
    if (tiles == 8u) {
        const uint64_t a_tiles = (count + 63u) / 64u, items = ((out_rows + 15u) / 16u) * a_tiles;
        for (uint64_t it = nn__silicon__block() * subs + lane / 16u; it < items; it += nn__silicon__blocks() * subs) {
            const uint64_t r = (it / a_tiles) * 16u + n, first = (it % a_tiles) * 64u, end = first + 64u < count ? first + 64u : count;
            const bool real = r < out_rows && r < held;
            float sums[64];
            khronos_opencl1_base__zzpackage_xmx_fast_wide(sums, b + (real ? r : 0u) * row_bytes, a, levels, (uint32_t)first, (uint32_t)count,
                                                          (uint32_t)inner, CODES, real ? 1u : 0u, (uint32_t)block);
            const float scale = CODES && real ? nn__silicon__half_to_float(khronos_opencl1_base__zzprivate_a_scale(scales, r)) : 1.0f;
            uint32_t over = 0u;
            for (uint64_t t = 0u; t < 64u; t += 8u)
                over |= khronos_opencl1_base__zzprivate_fast_tile(out, acc, sums, t, first, end, r, real, rows, weight, out_rows, scale, CODES);
            if (over != 0u && overflowed) *overflowed = NN__KERNELS__OVERFLOWED;
        }
        return;
    }
    /* `tiles` 32 + `mt`: the block one tile of 16 B rows by `8 · mt` A rows, the columns split over its sub-groups (▶
     *   `xmx_fast_split`); sub-group 0 writes the answers */
    if (tiles > 32u) {
        const uint64_t mt = tiles - 32u, P = 8u * mt, a_tiles = (count + P - 1u) / P, row_tiles = (out_rows + 15u) / 16u, s = lane / 16u;
        for (uint64_t t = nn__silicon__block(); t < row_tiles * a_tiles; t += nn__silicon__blocks()) {
            const uint64_t r = (t / a_tiles) * 16u + n, first = (t % a_tiles) * P, end = first + P < count ? first + P : count;
            const bool real = r < out_rows && r < held;
            float sums[32];
            khronos_opencl1_base__zzpackage_xmx_fast_split(sums, b + (real ? r : 0u) * row_bytes, a, CODES ? rows : 0, levels, (uint32_t)first,
                                                           (uint32_t)count, (uint32_t)inner, CODES, real ? 1u : 0u, (uint32_t)block, (uint32_t)mt);
            if (s != 0u) continue;
            const float scale = CODES && real ? nn__silicon__half_to_float(khronos_opencl1_base__zzprivate_a_scale(scales, r)) : 1.0f;
            uint32_t over = 0u;
            for (uint64_t u = 0u; u < 8u * mt; u += 8u)
                over |= khronos_opencl1_base__zzprivate_fast_tile(out, acc, sums, u, first, end, r, real, rows, weight, out_rows, scale, CODES);
            if (over != 0u && overflowed) *overflowed = NN__KERNELS__OVERFLOWED;
        }
        return;
    }
    /* `tiles` past 16: the block one tile of `32 · 16 / sp` B rows by `32 · sp` A rows, `sp` = `tiles` − 16 (▶ `xmx_tiled`; `sp` 8 `xmx_wg`) */
    if (tiles > 16u) {
        const uint64_t sp = tiles - 16u, sr = 16u / sp, RW = 32u * sr, PW = 32u * sp, s = lane / 16u;
        const uint64_t row_tiles = (out_rows + RW - 1u) / RW, pos_tiles = (count + PW - 1u) / PW;
        for (uint64_t t = nn__silicon__block(); t < row_tiles * pos_tiles; t += nn__silicon__blocks()) {
            const uint64_t r0 = (t / pos_tiles) * RW, first = (t % pos_tiles) * PW, end = first + PW < count ? first + PW : count;
            float sums[64];
            /* `sp` 8: the A side a contiguous copy on 64 bytes (the door's), read by 2D block reads (▶ `xmx_wg`) */
            if (sp == 8u)
                khronos_opencl1_base__zzpackage_xmx_wg(sums, b, (uint32_t)row_bytes, (uint32_t)(held < out_rows ? held : out_rows), (uint32_t)r0, a,
                                                       (uint32_t)first, (uint32_t)(end - first), (uint32_t)count, (uint32_t)inner, CODES, levels);
            else
                khronos_opencl1_base__zzpackage_xmx_tiled(sums, b, (uint32_t)row_bytes, (uint32_t)(held < out_rows ? held : out_rows), (uint32_t)r0, a,
                                                          CODES ? rows : 0, (uint32_t)first, (uint32_t)(end - first), (uint32_t)inner, CODES, (uint32_t)sp,
                                                          levels);
            uint32_t over = 0u;
            for (uint64_t nt = 0u; nt < 2u; ++nt) {
                const uint64_t r = r0 + 32u * (s % sr) + 16u * nt + n;
                const bool real = r < out_rows && r < held;
                const float scale = CODES && real ? nn__silicon__half_to_float(khronos_opencl1_base__zzprivate_a_scale(scales, r)) : 1.0f;
                for (uint64_t mt = 0u; mt < 4u; ++mt)
                    over |= khronos_opencl1_base__zzprivate_fast_tile(out, acc, sums + 8u * (4u * nt + mt), 0u, first + 32u * (s / sr) + 8u * mt, end, r, real,
                                                                      rows, weight, out_rows, scale, CODES);
            }
            if (over != 0u && overflowed) *overflowed = NN__KERNELS__OVERFLOWED;
        }
        return;
    }
    const uint64_t P = 8u * (tiles == 1u || tiles == 2u ? tiles : 4u), a_tiles = (count + P - 1u) / P, items = ((out_rows + 15u) / 16u) * a_tiles;
    for (uint64_t it = nn__silicon__block() * subs + lane / 16u; it < items; it += nn__silicon__blocks() * subs) {
        const uint64_t r = (it / a_tiles) * 16u + n, first = (it % a_tiles) * P;
        const bool real = r < out_rows && r < held;
        const uint8_t* row = b + (real ? r : 0u) * row_bytes;
        float sums[32];
        khronos_opencl1_base__zzpackage_xmx_fast_rows(sums, row, a, CODES ? rows : 0, levels, (uint32_t)first,
                                                      (uint32_t)(count - first < P ? count - first : P), (uint32_t)inner, CODES, real ? 1u : 0u,
                                                      (uint32_t)block);
        const float scale = CODES && real ? nn__silicon__half_to_float(khronos_opencl1_base__zzprivate_a_scale(scales, r)) : 1.0f;
        const uint64_t end = first + P < count ? first + P : count;         /* the item's own A rows: the next item's are its */
        uint32_t over = khronos_opencl1_base__zzprivate_fast_tile(out, acc, sums, 0u, first, end, r, real, rows, weight, out_rows, scale, CODES);
        over |= khronos_opencl1_base__zzprivate_fast_tile(out, acc, sums, 8u, first, end, r, real, rows, weight, out_rows, scale, CODES);
        over |= khronos_opencl1_base__zzprivate_fast_tile(out, acc, sums, 16u, first, end, r, real, rows, weight, out_rows, scale, CODES);
        over |= khronos_opencl1_base__zzprivate_fast_tile(out, acc, sums, 24u, first, end, r, real, rows, weight, out_rows, scale, CODES);
        if (over != 0u && overflowed) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_fp16(uint16_t* out, const uint16_t* b, const uint16_t* a, uint64_t count, uint64_t out_rows,
                                                                        uint64_t inner, uint64_t tiles, uint64_t block, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_fast_of(out, 0, (const uint8_t*)(const void*)b, 0u, 0, 0u, a, 0, 0, count, out_rows, inner, 0, tiles, block, overflowed, 0u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_tq8(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                       uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                       uint64_t out_rows, uint64_t columns, const uint16_t* levels, uint64_t tiles,
                                                                       uint64_t block, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_fast_of(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, levels, tiles, block,
                                            overflowed, 8u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_tq4(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                       uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                       uint64_t out_rows, uint64_t columns, const uint16_t* levels, uint64_t tiles,
                                                                       uint64_t block, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_fast_of(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, out_rows, columns, levels, tiles, block,
                                            overflowed, 4u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_sum8(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                        uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                                        uint64_t count, uint64_t out_rows, uint64_t columns, const uint16_t* levels, uint64_t tiles,
                                                                        uint64_t block) {
    khronos_opencl1_base__zzprivate_fast_of(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, levels, tiles,
                                            block, 0, 8u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_sum4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                        uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                                        uint64_t count, uint64_t out_rows, uint64_t columns, const uint16_t* levels, uint64_t tiles,
                                                                        uint64_t block) {
    khronos_opencl1_base__zzprivate_fast_of(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, levels, tiles,
                                            block, 0, 4u);
}

/* …AND A ROUTED LAYER'S EXPERTS AT ONCE — nn's `nn__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16`: every group of the
 *   call one launch, every group at width `D` (the door's fit), an item 16 rows of one group by `8 · tiles` of its pairs, the
 *   items over the groups in order — so a layer's few pairs an expert give the engines a call's worth of items where a launch
 *   an expert gave 64 sub-groups. Each answer the coded form's above. */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_groups_of(uint16_t* out, float* acc, const uint16_t* weight, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows,
                                                                          uint64_t columns, const uint16_t* levels, uint64_t D, uint64_t tiles, uint64_t block,
                                                                          unsigned int* overflowed) {
    const uint64_t lane = nn__silicon__lane(), n = lane % 16u, subs = nn__silicon__lanes() / 16u;
    uint64_t stride = 0u;                                  /* a pick's slot: the call's widest group (▶ `fast_terms`) */
    for (uint64_t g = 0u; g < NN__EXPERT_GROUPS__MAX; ++g) if (g < gate.count && gate.out_rows[g] > stride) stride = gate.out_rows[g];
    if (subs == 0u) return;
    if (D == 8u) khronos_opencl1_base__zzpackage_pairs_stage(levels);
    else khronos_opencl1_base__zzpackage_words_stage(levels);
    /* `tiles` 8 or 32 + `mt` (▶ `fast_of`), the items or the tiles over the groups in order; for 8 `values` is the call's pairs
     *   made contiguous (pair `pairs_at + j` at that row, ▶ doors.cuh's `fast_contiguous`) */
    if (tiles == 8u || tiles > 32u) {
        const uint64_t P = tiles == 8u ? 64u : 8u * (tiles - 32u), row_bytes = nn__turboquant__row_bytes(D, columns), s = lane / 16u;
        const bool wide = tiles == 8u;
        uint64_t total = 0u;
        for (uint64_t g = 0u; g < NN__EXPERT_GROUPS__MAX; ++g)
            if (g < gate.count) total += ((gate.out_rows[g] + 15u) / 16u) * ((gate.pairs[g] + P - 1u) / P);
        const uint64_t start = wide ? nn__silicon__block() * subs + lane / 16u : nn__silicon__block();
        const uint64_t stride = wide ? nn__silicon__blocks() * subs : nn__silicon__blocks();
        for (uint64_t t = start; t < total; t += stride) {
            uint64_t within = t, codes = 0u, luts = 0u, out_rows = 0u, out_at = 0u, pairs_at = 0u, count = 0u;
            bool found = false;
            for (uint64_t g = 0u; g < NN__EXPERT_GROUPS__MAX; ++g) {
                const uint64_t made = g < gate.count ? ((gate.out_rows[g] + 15u) / 16u) * ((gate.pairs[g] + P - 1u) / P) : 0u;
                if (!found && within < made) {
                    found = true;
                    codes = gate.codes[g]; luts = gate.luts[g]; out_rows = gate.out_rows[g]; out_at = gate.out_at[g];
                    pairs_at = gate.pairs_at[g]; count = gate.pairs[g];
                } else if (!found) {
                    within -= made;
                }
            }
            const uint64_t a_tiles = (count + P - 1u) / P, r = (within / a_tiles) * 16u + n, first = (within % a_tiles) * P;
            const uint64_t end = first + P < count ? first + P : count;
            const bool real = r < out_rows;
            const uint8_t* row = (const uint8_t*)(uintptr_t)codes + (real ? r : 0u) * row_bytes;
            const uint32_t* pairs = rows + 2u * pairs_at;
            float sums[64];
            if (wide)
                khronos_opencl1_base__zzpackage_xmx_fast_wide(sums, row, values, levels, (uint32_t)(pairs_at + first), (uint32_t)(pairs_at + count),
                                                              (uint32_t)columns, (uint32_t)D, real ? 1u : 0u, (uint32_t)block);
            else
                khronos_opencl1_base__zzpackage_xmx_fast_split(sums, row, values, pairs, levels, (uint32_t)first, (uint32_t)count, (uint32_t)columns,
                                                               (uint32_t)D, real ? 1u : 0u, (uint32_t)block, (uint32_t)(tiles - 32u));
            if (!wide && s != 0u) continue;
            const float scale = real ? nn__silicon__half_to_float(khronos_opencl1_base__zzprivate_a_scale((const uint8_t*)(uintptr_t)luts, r)) : 1.0f;
            uint32_t over = 0u;
            for (uint64_t u = 0u; u < P; u += 8u)
                if (acc) khronos_opencl1_base__zzprivate_fast_terms(acc, sums, u, first, end, r, real, pairs, weight, stride, scale, pairs_at);
                else over |= khronos_opencl1_base__zzprivate_fast_tile(out + out_at, 0, sums, u, first, end, r, real, pairs, 0, out_rows, scale, (uint32_t)D);
            if (over != 0u && overflowed) *overflowed = NN__KERNELS__OVERFLOWED;
        }
        return;
    }
    /* `tiles` past 16: the block one tile of one group, `32 · 16 / sp` of its rows by `32 · sp` of its pairs (▶ `fast_of`), the
     *   tiles over the groups in order */
    if (tiles > 16u) {
        const uint64_t sp = tiles - 16u, sr = 16u / sp, RW = 32u * sr, PW = 32u * sp, s = lane / 16u, row_bytes = nn__turboquant__row_bytes(D, columns);
        uint64_t total = 0u;
        for (uint64_t g = 0u; g < NN__EXPERT_GROUPS__MAX; ++g)
            if (g < gate.count) total += ((gate.out_rows[g] + RW - 1u) / RW) * ((gate.pairs[g] + PW - 1u) / PW);
        for (uint64_t t = nn__silicon__block(); t < total; t += nn__silicon__blocks()) {
            uint64_t within = t, codes = 0u, luts = 0u, out_rows = 0u, out_at = 0u, pairs_at = 0u, count = 0u;
            bool found = false;
            for (uint64_t g = 0u; g < NN__EXPERT_GROUPS__MAX; ++g) {
                const uint64_t made = g < gate.count ? ((gate.out_rows[g] + RW - 1u) / RW) * ((gate.pairs[g] + PW - 1u) / PW) : 0u;
                if (!found && within < made) {
                    found = true;
                    codes = gate.codes[g]; luts = gate.luts[g]; out_rows = gate.out_rows[g]; out_at = gate.out_at[g];
                    pairs_at = gate.pairs_at[g]; count = gate.pairs[g];
                } else if (!found) {
                    within -= made;
                }
            }
            const uint64_t ptiles = (count + PW - 1u) / PW, r0 = (within / ptiles) * RW, first = (within % ptiles) * PW;
            const uint64_t end = first + PW < count ? first + PW : count;
            const uint32_t* pairs = rows + 2u * pairs_at;
            float sums[64];
            khronos_opencl1_base__zzpackage_xmx_tiled(sums, (const uint8_t*)(uintptr_t)codes, (uint32_t)row_bytes, (uint32_t)out_rows, (uint32_t)r0, values,
                                                      pairs, (uint32_t)first, (uint32_t)(end - first), (uint32_t)columns, (uint32_t)D, (uint32_t)sp, levels);
            uint32_t over = 0u;
            for (uint64_t nt = 0u; nt < 2u; ++nt) {
                const uint64_t r = r0 + 32u * (s % sr) + 16u * nt + n;
                const bool real = r < out_rows;
                const float scale = real ? nn__silicon__half_to_float(khronos_opencl1_base__zzprivate_a_scale((const uint8_t*)(uintptr_t)luts, r)) : 1.0f;
                for (uint64_t mt = 0u; mt < 4u; ++mt)
                    if (acc) khronos_opencl1_base__zzprivate_fast_terms(acc, sums + 8u * (4u * nt + mt), 0u, first + 32u * (s / sr) + 8u * mt, end, r, real, pairs, weight, stride, scale, pairs_at);
                    else over |= khronos_opencl1_base__zzprivate_fast_tile(out + out_at, 0, sums + 8u * (4u * nt + mt), 0u, first + 32u * (s / sr) + 8u * mt, end, r, real, pairs, 0, out_rows, scale, (uint32_t)D);
            }
            if (over != 0u && overflowed) *overflowed = NN__KERNELS__OVERFLOWED;
        }
        return;
    }
    const uint64_t P = 8u * (tiles == 1u || tiles == 2u ? tiles : 4u), row_bytes = nn__turboquant__row_bytes(D, columns);
    uint64_t items = 0u;
    for (uint64_t g = 0u; g < NN__EXPERT_GROUPS__MAX; ++g)
        if (g < gate.count) items += ((gate.out_rows[g] + 15u) / 16u) * ((gate.pairs[g] + P - 1u) / P);
    for (uint64_t it = nn__silicon__block() * subs + lane / 16u; it < items; it += nn__silicon__blocks() * subs) {
        /* the item's group, read with every group's index a constant */
        uint64_t within = it, codes = 0u, luts = 0u, out_rows = 0u, out_at = 0u, pairs_at = 0u, count = 0u;
        bool found = false;
        for (uint64_t g = 0u; g < NN__EXPERT_GROUPS__MAX; ++g) {
            const uint64_t made = g < gate.count ? ((gate.out_rows[g] + 15u) / 16u) * ((gate.pairs[g] + P - 1u) / P) : 0u;
            if (!found && within < made) {
                found = true;
                codes = gate.codes[g]; luts = gate.luts[g]; out_rows = gate.out_rows[g]; out_at = gate.out_at[g];
                pairs_at = gate.pairs_at[g]; count = gate.pairs[g];
            } else if (!found) {
                within -= made;
            }
        }
        const uint64_t a_tiles = (count + P - 1u) / P, r = (within / a_tiles) * 16u + n, first = (within % a_tiles) * P;
        const bool real = r < out_rows;
        const uint8_t* row = (const uint8_t*)(uintptr_t)codes + (real ? r : 0u) * row_bytes;
        const uint32_t* pairs = rows + 2u * pairs_at;
        float sums[32];
        khronos_opencl1_base__zzpackage_xmx_fast_rows(sums, row, values, pairs, levels, (uint32_t)first, (uint32_t)(count - first < P ? count - first : P),
                                                      (uint32_t)columns, (uint32_t)D, real ? 1u : 0u, (uint32_t)block);
        const float scale = real ? nn__silicon__half_to_float(khronos_opencl1_base__zzprivate_a_scale((const uint8_t*)(uintptr_t)luts, r)) : 1.0f;
        const uint64_t end = first + P < count ? first + P : count;
        uint32_t over = 0u;
        if (acc) khronos_opencl1_base__zzprivate_fast_terms(acc, sums, 0u, first, end, r, real, pairs, weight, stride, scale, pairs_at);
        else over |= khronos_opencl1_base__zzprivate_fast_tile(out + out_at, 0, sums, 0u, first, end, r, real, pairs, 0, out_rows, scale, (uint32_t)D);
        if (acc) khronos_opencl1_base__zzprivate_fast_terms(acc, sums, 8u, first, end, r, real, pairs, weight, stride, scale, pairs_at);
        else over |= khronos_opencl1_base__zzprivate_fast_tile(out + out_at, 0, sums, 8u, first, end, r, real, pairs, 0, out_rows, scale, (uint32_t)D);
        if (acc) khronos_opencl1_base__zzprivate_fast_terms(acc, sums, 16u, first, end, r, real, pairs, weight, stride, scale, pairs_at);
        else over |= khronos_opencl1_base__zzprivate_fast_tile(out + out_at, 0, sums, 16u, first, end, r, real, pairs, 0, out_rows, scale, (uint32_t)D);
        if (acc) khronos_opencl1_base__zzprivate_fast_terms(acc, sums, 24u, first, end, r, real, pairs, weight, stride, scale, pairs_at);
        else over |= khronos_opencl1_base__zzprivate_fast_tile(out + out_at, 0, sums, 24u, first, end, r, real, pairs, 0, out_rows, scale, (uint32_t)D);
        if (over != 0u && overflowed) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}

/* …the same kernels named apart where the door asks the work-group's tile (`tiles` past 16): only they hold its 20 KB of shared
 *   memory (▶ `TILE_SCRATCH_ROWS`), so the sub-group's items keep their occupancy */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_fp16_tiled(uint16_t* out, const uint16_t* b, const uint16_t* a, uint64_t count, uint64_t out_rows,
                                                                        uint64_t inner, uint64_t tiles, uint64_t block, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_fast_fp16(out, b, a, count, out_rows, inner, tiles, block, overflowed);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_tq8_tiled(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                       uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                       uint64_t out_rows, uint64_t columns, const uint16_t* levels, uint64_t tiles,
                                                                       uint64_t block, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_fast_tq8(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, levels, tiles, block, overflowed);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_tq4_tiled(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                       uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                       uint64_t out_rows, uint64_t columns, const uint16_t* levels, uint64_t tiles,
                                                                       uint64_t block, unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_fast_tq4(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, levels, tiles, block, overflowed);
}
/* ⭐ THE SIX PRODUCTS' TILE ALONE (`tiles` 24 in `fast_of`'s terms, ▶ the generator's `xmx_wg`): a work-group a tile of 64 B rows
 *   by 256 A rows, the A side the call's contiguous copy, the tiles `block`, `block + blocks`, … one after another, each answer
 *   written by `fast_tile_wg`. Its kernels hold only this path, not `fast_of`'s others: an epilogue of its own beside them
 *   costs the tile what it saves (`MEASURED` on the Arc Pro B70, amtl-b70-01, 9216 x 2560 x 512 on 96 groups: 324.9 us with
 *   `fast_of`'s paths in the kernel, 279.4 with the epilogue alone changed; measurements/2026-12-21_float_tile_half_wave_b70.md). */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_wg_of(uint16_t* out, const uint8_t* b, uint64_t b_room, const uint8_t* scales,
                                                                         uint64_t scales_room, const uint16_t* a, const uint32_t* rows, uint64_t count,
                                                                         uint64_t out_rows, uint64_t inner, const uint16_t* levels, unsigned int* overflowed,
                                                                         const uint32_t CODES) {
    const uint64_t lane = nn__silicon__lane(), n = lane % 16u, s = lane / 16u;
    if (CODES == 8u) khronos_opencl1_base__zzpackage_pairs_stage(levels);      /* the 8-bit levels, 256 halves, held */
    if (CODES == 4u) khronos_opencl1_base__zzpackage_words_stage(levels);      /* a byte's two 4-bit levels, 256 words, held */
    const uint64_t row_bytes = nn__turboquant__row_bytes(CODES, inner);
    const uint64_t held_codes = row_bytes == 0u ? 0u : b_room / row_bytes;
    const uint64_t held = held_codes < scales_room / 2u ? held_codes : scales_room / 2u;
    const uint64_t row_tiles = (out_rows + 63u) / 64u, pos_tiles = (count + 255u) / 256u;
    for (uint64_t t = nn__silicon__block(); t < row_tiles * pos_tiles; t += nn__silicon__blocks()) {
        const uint64_t r0 = (t / pos_tiles) * 64u, first = (t % pos_tiles) * 256u, end = first + 256u < count ? first + 256u : count;
        float sums[64];
        khronos_opencl1_base__zzpackage_xmx_wg(sums, b, (uint32_t)row_bytes, (uint32_t)(held < out_rows ? held : out_rows), (uint32_t)r0, a, (uint32_t)first,
                                               (uint32_t)(end - first), (uint32_t)count, (uint32_t)inner, CODES, levels);
        uint32_t over = 0u;
        for (uint64_t nt = 0u; nt < 2u; ++nt) {
            const uint64_t r = r0 + 32u * (s % 2u) + 16u * nt + n;
            const bool real = r < out_rows && r < held;
            const float scale = real ? nn__silicon__half_to_float(khronos_opencl1_base__zzprivate_a_scale(scales, r)) : 1.0f;
            for (uint64_t mt = 0u; mt < 4u; ++mt)
                over |= khronos_opencl1_base__zzprivate_fast_tile_wg(out, sums + 8u * (4u * nt + mt), first + 32u * (s / 2u) + 8u * mt, end, r, real, rows,
                                                                     out_rows, scale);
        }
        if (over != 0u && overflowed) *overflowed = NN__KERNELS__OVERFLOWED;
    }
}
/* …its kernels, named apart: their two planes of 4 KB the only shared memory past the folds', so a card holds more of their
 *   blocks at once than of the tiled ones (▶ `WG_SCRATCH_ROWS`); `tiles` and `block` the door's, unread */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_tq8_wg(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                    uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                    uint64_t out_rows, uint64_t columns, const uint16_t* levels, uint64_t tiles,
                                                                    uint64_t block, unsigned int* overflowed) {
    (void)tiles; (void)block;
    khronos_opencl1_base__zzprivate_fast_wg_of(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, levels, overflowed, 8u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_tq4_wg(uint16_t* out, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                    uint64_t scales_room, const uint16_t* values, const uint32_t* rows, uint64_t count,
                                                                    uint64_t out_rows, uint64_t columns, const uint16_t* levels, uint64_t tiles,
                                                                    uint64_t block, unsigned int* overflowed) {
    (void)tiles; (void)block;
    khronos_opencl1_base__zzprivate_fast_wg_of(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns, levels, overflowed, 4u);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_sum8_tiled(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                        uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                                        uint64_t count, uint64_t out_rows, uint64_t columns, const uint16_t* levels, uint64_t tiles,
                                                                        uint64_t block) {
    khronos_opencl1_base__zzprivate_fast_sum8(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, levels, tiles, block);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_sum4_tiled(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                                        uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                                        uint64_t count, uint64_t out_rows, uint64_t columns, const uint16_t* levels, uint64_t tiles,
                                                                        uint64_t block) {
    khronos_opencl1_base__zzprivate_fast_sum4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns, levels, tiles, block);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_groups(uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows,
                                                                          uint64_t columns, const uint16_t* levels, uint64_t D, uint64_t tiles, uint64_t block,
                                                                          unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_fast_groups_of(out, 0, 0, gate, values, rows, columns, levels, D, tiles, block, overflowed);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_groups_tiled(uint16_t* out, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows,
                                                                          uint64_t columns, const uint16_t* levels, uint64_t D, uint64_t tiles, uint64_t block,
                                                                          unsigned int* overflowed) {
    khronos_opencl1_base__zzprivate_fast_groups_of(out, 0, 0, gate, values, rows, columns, levels, D, tiles, block, overflowed);
}
/* …and a routed layer's downs at once — nn's `nn__expert__rows_sum_grouped_fast_tq`: every pick's term `(s_r · sum) · w` into its
 *   own slot of `acc` (here the slots, ▶ `fast_terms`), `fast_downs_apply` adding them onto the running sum after */
static __device__ inline void khronos_opencl1_base__zzprivate_fast_groups_sum(float* acc, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows,
                                                                              const uint16_t* weight, uint64_t columns, const uint16_t* levels, uint64_t D,
                                                                              uint64_t tiles, uint64_t block) {
    khronos_opencl1_base__zzprivate_fast_groups_of(0, acc, weight, gate, values, rows, columns, levels, D, tiles, block, 0);
}
static __device__ inline void khronos_opencl1_base__zzprivate_fast_groups_sum_tiled(float* acc, nn__expert_groups gate, const uint16_t* values, const uint32_t* rows,
                                                                                    const uint16_t* weight, uint64_t columns, const uint16_t* levels, uint64_t D,
                                                                                    uint64_t tiles, uint64_t block) {
    khronos_opencl1_base__zzprivate_fast_groups_of(0, acc, weight, gate, values, rows, columns, levels, D, tiles, block, 0);
}


/* A unit of two halves onto its chain: fma(a₁, b₁, fma(a₀, b₀, c)). */
static __device__ inline float khronos_opencl1_base__zzprivate_pair(uint32_t a, uint32_t b, float c) {
    return nn_base__float__multiply_add(nn__silicon__half_to_float((uint16_t)(a >> 16)), nn__silicon__half_to_float((uint16_t)(b >> 16)),
           nn_base__float__multiply_add(nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), nn__silicon__half_to_float((uint16_t)(b & 0xFFFFu)), c));
}
/* ⭐ THE GEMV OF HALVES — `d` 16, a router's matrix (Inkling 2's 128 × 2,304 an application), no scales:
 *   `out[r] = half(Σ_c W[r][c] · x[c])`, nn's order (1a, ▶ nn's `nn__turboquant__zzpackage_row_dot` at 16 bits: units of two
 *   halves, unit u partial u mod 64). nn's body is the generic gemv, a block a row; here a block is four runs of 64 lanes,
 *   a run a row — so a router's 128 rows are 32 blocks — lane j's units j, j + 64, … partial j's chain, four of them read
 *   ahead, and the run's fold (`lanes_sum_each`, spans 32 … 1) the tree, the runs folded at once: nn's bytes. Columns
 *   even, the matrix and `x` on four bytes (▶ the door). */
static __device__ inline void khronos_opencl1_base__zzprivate_gemv16(uint16_t* out, const uint16_t* weight, const uint16_t* values, uint64_t rows,
                                                                     uint64_t columns, unsigned int* overflowed) {
    const uint32_t l = (uint32_t)nn__silicon__lane(), run = l / 64u, j = l % 64u;
    const uint64_t pairs = columns / 2u;
    const uint32_t* x2 = (const uint32_t*)values;
    for (uint64_t r0 = (uint64_t)nn__silicon__block() * 4u; r0 < rows; r0 += (uint64_t)nn__silicon__blocks() * 4u) {
        const uint64_t r = r0 + run;
        float part = 0.0f;
        if (r < rows) {
            const uint32_t* row = (const uint32_t*)(weight + r * columns);
            uint64_t c = j;
            for (; c + 192u < pairs; c += 256u) {
                uint32_t a[4], b[4];
                for (uint32_t k = 0u; k < 4u; ++k) { a[k] = row[c + 64u * k]; b[k] = x2[c + 64u * k]; }
                for (uint32_t k = 0u; k < 4u; ++k) part = khronos_opencl1_base__zzprivate_pair(a[k], b[k], part);
            }
            for (; c < pairs; c += 64u) part = khronos_opencl1_base__zzprivate_pair(row[c], x2[c], part);
        }
        const float sum = khronos_opencl1_base__zzpackage_lanes_sum_each(part, 64u);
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
    X(khronos_opencl1_base__zzprivate_norm_rows, (uint16_t* o, const uint16_t* x, const uint16_t* w, uint64_t n, uint64_t rows, uint64_t xs, uint64_t os, float eps, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_deltanet_step, (float* S, const uint16_t* conved, const uint16_t* z, const uint16_t* beta, const uint16_t* g, const uint16_t* w, uint16_t* out, uint64_t key_heads, uint64_t value_heads, unsigned int gate, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_deltanet_steps, (float* S, const uint16_t* conved, const uint16_t* z, const uint16_t* beta, const uint16_t* g, const uint16_t* w, uint16_t* out, uint64_t key_heads, uint64_t value_heads, uint64_t rows, unsigned int gate, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_norm_fp32, (uint16_t* o, const float* x, const uint16_t* w, uint64_t n, float eps, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_top_k_scored, (uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, const uint16_t* bias, uint64_t n, uint64_t k, float scale, uint64_t score)) \
    X(khronos_opencl1_base__zzprivate_top_k, (uint64_t* values, uint64_t stride, uint16_t* weights, const uint16_t* x, uint64_t n, uint64_t k)) \
    X(khronos_opencl1_base__zzprivate_gemv, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv_i16, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const int16_t* table, uint64_t mode, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv2, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_gemv4, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_typed, (const uint64_t* plan, uint64_t count, const nn__products_step* steps, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_typed2, (const uint64_t* plan, uint64_t count, const nn__products_step* steps, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_typed4, (const uint64_t* plan, uint64_t count, const nn__products_step* steps, const float* levels, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_typed_int8_quantise, (const uint64_t* plan, uint64_t count, const float* quotients)) \
    X(khronos_opencl1_base__zzprivate_typed_int8, (const uint64_t* plan, uint64_t count, const nn__products_step* steps, unsigned int* over)) \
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
    X(khronos_opencl1_base__zzprivate_a_quantise_vectors, (uint8_t* q, uint32_t* bits, const uint16_t* x, uint64_t count, uint64_t cols, const float* quotients)) \
    X(khronos_opencl1_base__zzprivate_a_gemv_once, (uint16_t* out, nn__matrix_groups g, const uint8_t* q, const uint32_t* bits, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over, uint64_t R, uint64_t arm)) \
    X(khronos_opencl1_base__zzprivate_a_gemv_sum_once, (uint16_t* out, nn__matrix_groups g, const uint8_t* q, const uint32_t* bits, const uint16_t* w, const uint16_t* residual, uint64_t rows, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over, uint64_t R, uint64_t arm)) \
    X(khronos_opencl1_base__zzprivate_a_xmx_quantise, (uint8_t* q, uint32_t* bits, const uint16_t* x, const uint32_t* rows, nn__expert_groups g, uint64_t cols, const float* quotients)) \
    X(khronos_opencl1_base__zzprivate_a_xmx, (uint16_t* out, nn__expert_groups g, const uint8_t* q, const uint32_t* bits, const uint32_t* rows, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_a_xmx_tiled, (uint16_t* out, nn__expert_groups g, const uint8_t* q, const uint32_t* bits, const uint32_t* rows, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, uint64_t sp, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_a_xmx_sum_tiled, (float* acc, nn__expert_groups g, const uint8_t* q, const uint32_t* bits, const uint32_t* rows, const uint16_t* weight, uint64_t cols, uint64_t held, const uint16_t* pairs, const float* quotients, float third, uint64_t sp)) \
    X(khronos_opencl1_base__zzprivate_a_xmx_sum, (float* acc, nn__expert_groups g, const uint8_t* q, const uint32_t* bits, const uint32_t* rows, const uint16_t* weight, uint64_t cols, uint64_t held, const uint16_t* pairs, const float* quotients, float third)) \
    X(khronos_opencl1_base__zzprivate_fast_gather, (uint16_t* out, const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t cols)) \
    X(khronos_opencl1_base__zzprivate_fast_int8, (uint16_t* out, float* acc, const uint8_t* w, const float* row_scales, const uint8_t* q, const uint32_t* bits, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t cols, uint64_t sum, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_int8_4, (uint16_t* out, float* acc, const uint8_t* codes, const uint8_t* scales, const uint8_t* q, const uint32_t* bits, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t cols, uint64_t sum, const uint16_t* pairs, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_int8_gemv, (uint16_t* out, nn__matrix_groups g, const uint8_t* q, const uint32_t* bits, const uint16_t* weight, const uint16_t* residual, uint64_t rows, uint64_t cols, uint64_t sum, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_int8_stage8, (uint8_t* levels, float* row_scales, const uint8_t* codes, const uint8_t* scales, uint64_t rows, uint64_t cols)) \
    X(khronos_opencl1_base__zzprivate_fast_fp16, (uint16_t* out, const uint16_t* b, const uint16_t* a, uint64_t count, uint64_t out_rows, uint64_t inner, uint64_t tiles, uint64_t block, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_fp16_tiled, (uint16_t* out, const uint16_t* b, const uint16_t* a, uint64_t count, uint64_t out_rows, uint64_t inner, uint64_t tiles, uint64_t block, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_tq8, (uint16_t* out, const uint8_t* w, uint64_t w_room, const uint8_t* scales, uint64_t s_room, const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t cols, const uint16_t* levels, uint64_t tiles, uint64_t block, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_tq8_wg, (uint16_t* out, const uint8_t* w, uint64_t w_room, const uint8_t* scales, uint64_t s_room, const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t cols, const uint16_t* levels, uint64_t tiles, uint64_t block, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_tq4_wg, (uint16_t* out, const uint8_t* w, uint64_t w_room, const uint8_t* scales, uint64_t s_room, const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t cols, const uint16_t* levels, uint64_t tiles, uint64_t block, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_tq8_tiled, (uint16_t* out, const uint8_t* w, uint64_t w_room, const uint8_t* scales, uint64_t s_room, const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t cols, const uint16_t* levels, uint64_t tiles, uint64_t block, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_tq4, (uint16_t* out, const uint8_t* w, uint64_t w_room, const uint8_t* scales, uint64_t s_room, const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t cols, const uint16_t* levels, uint64_t tiles, uint64_t block, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_tq4_tiled, (uint16_t* out, const uint8_t* w, uint64_t w_room, const uint8_t* scales, uint64_t s_room, const uint16_t* x, const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t cols, const uint16_t* levels, uint64_t tiles, uint64_t block, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_groups, (uint16_t* out, nn__expert_groups g, const uint16_t* x, const uint32_t* rows, uint64_t cols, const uint16_t* levels, uint64_t d, uint64_t tiles, uint64_t block, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_groups_tiled, (uint16_t* out, nn__expert_groups g, const uint16_t* x, const uint32_t* rows, uint64_t cols, const uint16_t* levels, uint64_t d, uint64_t tiles, uint64_t block, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_fast_downs_apply, (float* acc, const float* slots, nn__expert_groups g, const uint32_t* rows, uint64_t stride)) \
    X(khronos_opencl1_base__zzprivate_fast_groups_sum, (float* acc, nn__expert_groups g, const uint16_t* x, const uint32_t* rows, const uint16_t* weight, uint64_t cols, const uint16_t* levels, uint64_t d, uint64_t tiles, uint64_t block)) \
    X(khronos_opencl1_base__zzprivate_fast_groups_sum_tiled, (float* acc, nn__expert_groups g, const uint16_t* x, const uint32_t* rows, const uint16_t* weight, uint64_t cols, const uint16_t* levels, uint64_t d, uint64_t tiles, uint64_t block)) \
    X(khronos_opencl1_base__zzprivate_fast_sum8, (float* acc, const uint8_t* w, uint64_t w_room, const uint8_t* scales, uint64_t s_room, const uint16_t* x, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t cols, const uint16_t* levels, uint64_t tiles, uint64_t block)) \
    X(khronos_opencl1_base__zzprivate_fast_sum8_tiled, (float* acc, const uint8_t* w, uint64_t w_room, const uint8_t* scales, uint64_t s_room, const uint16_t* x, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t cols, const uint16_t* levels, uint64_t tiles, uint64_t block)) \
    X(khronos_opencl1_base__zzprivate_fast_sum4, (float* acc, const uint8_t* w, uint64_t w_room, const uint8_t* scales, uint64_t s_room, const uint16_t* x, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t cols, const uint16_t* levels, uint64_t tiles, uint64_t block)) \
    X(khronos_opencl1_base__zzprivate_fast_sum4_tiled, (float* acc, const uint8_t* w, uint64_t w_room, const uint8_t* scales, uint64_t s_room, const uint16_t* x, const uint32_t* rows, const uint16_t* weight, uint64_t count, uint64_t out_rows, uint64_t cols, const uint16_t* levels, uint64_t tiles, uint64_t block)) \
    X(khronos_opencl1_base__zzprivate_a_gemv, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_a_gemv2, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_a_gemv4, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over)) \
    X(khronos_opencl1_base__zzprivate_a_gemv_sum, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over, float* products, uint64_t slots)) \
    X(khronos_opencl1_base__zzprivate_a_gemv_sum2, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over, float* products, uint64_t slots)) \
    X(khronos_opencl1_base__zzprivate_a_gemv_sum4, (uint16_t* out, nn__matrix_groups g, const uint16_t* x, const uint16_t* w, uint16_t* residual, uint64_t rows, uint64_t cols, const uint16_t* pairs, const float* quotients, float third, unsigned int* over, float* products, uint64_t slots)) \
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
    X(khronos_opencl1_base__zzprivate_gemv_narrow) X(khronos_opencl1_base__zzprivate_gemv2_narrow) X(khronos_opencl1_base__zzprivate_gemv4_narrow) \
    X(khronos_opencl1_base__zzprivate_gemv_sum_narrow) X(khronos_opencl1_base__zzprivate_gemv_sum2_narrow) \
    X(khronos_opencl1_base__zzprivate_gemv_sum4_narrow) \
    X(khronos_opencl1_base__zzprivate_gemm4) X(khronos_opencl1_base__zzprivate_gemm8) \
    X(khronos_opencl1_base__zzprivate_gemm_sum4) X(khronos_opencl1_base__zzprivate_gemm_sum8) \
    X(khronos_opencl1_base__zzprivate_a_gemv) X(khronos_opencl1_base__zzprivate_a_gemv2) X(khronos_opencl1_base__zzprivate_a_gemv4) \
    X(khronos_opencl1_base__zzprivate_a_gemv_sum) X(khronos_opencl1_base__zzprivate_a_gemv_sum2) X(khronos_opencl1_base__zzprivate_a_gemv_sum4) \
    X(khronos_opencl1_base__zzprivate_a_gemm) X(khronos_opencl1_base__zzprivate_a_gemm_sum)

/* ⭐ THE KERNELS THAT RUN AS SUB-GROUPS OF 16 LANES — the wide GEMVs, whose runs of 16 fold by the sub-group's shuffles
 *   (▶ `units_dot`, `run16_sum`): on a card built with `KHRONOS_OPENCL1_BASE__SUB_GROUPS` (▶ nn.cuh) the generator writes each
 *   with `intel_reqd_sub_group_size(16)`, a block's lanes `16s … 16s + 15` its sub-group `s` and its run `s` alike
 *   (`scripts/opencl1_kernel_source.py`); built without it, the runs fold through the shared memory as before. */
/* ⭐ THE KERNELS WHOSE SCRATCH HOLDS 2,912 FLOATS MORE: the int16 experiment's `x`, scales and levels (▶ `gemv_i16`); A's product
 *   table, 4,096 int16 (▶ `a_products_stage`) */
#define KHRONOS_OPENCL1_BASE__SCRATCH_PLUS_ROWS(X) \
    X(khronos_opencl1_base__zzprivate_gemv_i16) X(khronos_opencl1_base__zzprivate_a_gemv_once) X(khronos_opencl1_base__zzprivate_a_gemv_sum_once)

#define KHRONOS_OPENCL1_BASE__SUB_GROUP_16_ROWS(X) \
    X(khronos_opencl1_base__zzprivate_gemv_i16) \
    X(khronos_opencl1_base__zzprivate_typed) X(khronos_opencl1_base__zzprivate_typed2) X(khronos_opencl1_base__zzprivate_typed4) \
    X(khronos_opencl1_base__zzprivate_gemv) X(khronos_opencl1_base__zzprivate_gemv2) X(khronos_opencl1_base__zzprivate_gemv4) \
    X(khronos_opencl1_base__zzprivate_gemv_sum) X(khronos_opencl1_base__zzprivate_gemv_sum2) X(khronos_opencl1_base__zzprivate_gemv_sum4) \
    X(khronos_opencl1_base__zzprivate_gemv_narrow) X(khronos_opencl1_base__zzprivate_gemv2_narrow) X(khronos_opencl1_base__zzprivate_gemv4_narrow) \
    X(khronos_opencl1_base__zzprivate_gemv_sum_narrow) X(khronos_opencl1_base__zzprivate_gemv_sum2_narrow) X(khronos_opencl1_base__zzprivate_gemv_sum4_narrow)

/* ⭐ THE KERNELS BUILT A SECOND TIME WITH THE LARGE REGISTER FILE (▶ nn.cuh's `program_large_up`): those that spill in the small one —
 *   DeltaNet's steps (`MEASURED` on the B70, the 4B's prompt: 477 → 195 ms with the program-wide switch) */
#define KHRONOS_OPENCL1_BASE__LARGE_REGISTER_ROWS(X) \
    X(khronos_opencl1_base__zzprivate_deltanet_steps)

/* ⭐ THE KERNELS WHOSE SCRATCH HOLDS fastGEMMint8's 4-BIT PLANES (▶ the generator's `xmx_i8_regs4`): two of the work-group's weight
 *   rows by eight words, 8 KB of the block's shared memory more at 4 x 2 tiles and 4 x 4 sub-groups */
#define KHRONOS_OPENCL1_BASE__I8_TILE_SCRATCH_ROWS(X) \
    X(khronos_opencl1_base__zzprivate_fast_int8_4)

/* ⭐ THE KERNELS WHOSE SCRATCH HOLDS A's TILE (▶ the generator's `xmx_i8_tiled`): 34 KB of the block's shared memory more */
#define KHRONOS_OPENCL1_BASE__A_TILE_SCRATCH_ROWS(X) \
    X(khronos_opencl1_base__zzprivate_a_xmx_tiled) X(khronos_opencl1_base__zzprivate_a_xmx_sum_tiled)

/* ⭐ THE KERNELS WHOSE SCRATCH HOLDS THE FAST GEMM'S TILE (▶ the generator's `xmx_tiled`): 40 KB of the block's shared memory more */
#define KHRONOS_OPENCL1_BASE__TILE_SCRATCH_ROWS(X) \
X(khronos_opencl1_base__zzprivate_fast_fp16_tiled) X(khronos_opencl1_base__zzprivate_fast_tq8_tiled) X(khronos_opencl1_base__zzprivate_fast_tq4_tiled) \
    X(khronos_opencl1_base__zzprivate_fast_sum8_tiled) X(khronos_opencl1_base__zzprivate_fast_sum4_tiled) X(khronos_opencl1_base__zzprivate_fast_groups_tiled) \
    X(khronos_opencl1_base__zzprivate_fast_groups_sum_tiled)

/* ⭐ THE KERNELS WHOSE SCRATCH HOLDS THE SIX PRODUCTS' TILE (▶ the generator's `xmx_wg`): its two planes, 8 KB of the block's shared
 *   memory more, past the folds' */
#define KHRONOS_OPENCL1_BASE__WG_SCRATCH_ROWS(X) \
    X(khronos_opencl1_base__zzprivate_fast_tq8_wg) X(khronos_opencl1_base__zzprivate_fast_tq4_wg)

/* ⭐ THE KERNELS THAT RUN AS SUB-GROUPS OF 16 LANES ON THE MATRIX ENGINES — the XMX GEMMs', whose product is a sub-group's (▶ `xmx_rows`, `xmx_fast_rows`): on a card
 *   built with `KHRONOS_OPENCL1_BASE__XMX` the generator writes each with `intel_reqd_sub_group_size(16)`
 *   (`scripts/opencl1_kernel_source.py`); built without it they are in the program and no door launches them. */
#define KHRONOS_OPENCL1_BASE__XMX_ROWS(X) \
    X(khronos_opencl1_base__zzprivate_fast_tq8_wg) X(khronos_opencl1_base__zzprivate_fast_tq4_wg) \
    X(khronos_opencl1_base__zzprivate_fast_fp16_tiled) X(khronos_opencl1_base__zzprivate_fast_tq8_tiled) X(khronos_opencl1_base__zzprivate_fast_tq4_tiled) X(khronos_opencl1_base__zzprivate_fast_sum8_tiled) X(khronos_opencl1_base__zzprivate_fast_sum4_tiled) X(khronos_opencl1_base__zzprivate_fast_groups_tiled) \
    X(khronos_opencl1_base__zzprivate_a_xmx) X(khronos_opencl1_base__zzprivate_a_xmx_sum) \
    X(khronos_opencl1_base__zzprivate_a_xmx_tiled) X(khronos_opencl1_base__zzprivate_a_xmx_sum_tiled) X(khronos_opencl1_base__zzprivate_fast_int8) X(khronos_opencl1_base__zzprivate_fast_int8_4) X(khronos_opencl1_base__zzprivate_fast_int8_gemv) X(khronos_opencl1_base__zzprivate_typed_int8) \
    X(khronos_opencl1_base__zzprivate_fast_fp16) X(khronos_opencl1_base__zzprivate_fast_tq8) \
    X(khronos_opencl1_base__zzprivate_fast_tq4) X(khronos_opencl1_base__zzprivate_fast_sum8) X(khronos_opencl1_base__zzprivate_fast_sum4) \
    X(khronos_opencl1_base__zzprivate_fast_groups) X(khronos_opencl1_base__zzprivate_fast_groups_sum) X(khronos_opencl1_base__zzprivate_fast_groups_sum_tiled)

#endif /* SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_KERNELS_CUH */
