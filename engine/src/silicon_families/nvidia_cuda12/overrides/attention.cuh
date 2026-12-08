#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_ATTENTION_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_ATTENTION_CUH
/* ══ attention's DOORS, RUN FASTER — nvidia_cuda12 ═══════════════════════════════════════════════════════════
 * nn's attention doors (`nn/cpu/opcodes/attention__abi.cuh`), where this family covers them: a prompt's rows over the
 * window, causally — the scores through `mma.sync`, the mix in nn's own order; a latent's grouped scores in tiles and its
 * mix over rows of their own, both nn's to the bit; MLA's absorb and expand, a row or many. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ── ⭐ A PROMPT'S CAUSAL ATTENTION ──────────────────────────────────────────────────────────────────────────────────
 * nn's definitions (`nn/gpu/kernels/kernels.cuh`): row `r`'s query head `h` at position `first + r` scores the window's
 * keys up to itself, `p[(r · q_heads + h) · (first + rows) + t] = q · k[t] / √d`; `nn__matrix__attention_causal_softmax` makes each
 * row its softmax in place; the mix is `o[r][h] = Σ_t p[…][t] · v[t]`, rounded to a half. A kv head's queries are its
 * group's heads of every row, `j = r · group + hg`, and a WARP takes a tile of them:
 *   · THE SCORES on the tensor cores: 16 queries by 64 positions through `mma.sync`, the operands loaded from where they
 *     lie straight into registers, the columns in the order `expert.cuh` takes them (lane `t` of four the columns
 *     `16t .. 16t + 15` of a slice of 64, both operands alike); in fp32 as nn's, written up to each row's own length, a
 *     tile past every row's length skipped. The products are nn's and their sum's order is not — as nn's grouped scores
 *     already sum in pairs where its one-query scores do not.
 *   · THE MIX in nn's own order — ⛔ NOT on the tensor cores: it is the many-row form of `nn__vector__attention_mix`, and the two agree
 *     to the bit (test/src_abi_verbs_on_device.cpp). Each output is its weights times its values added from the first
 *     position on, as nn's lane adds them; what is this family's own is that a lane holds 8 queries' sums of one column,
 *     so a value is read once for all 8 — a slice of 32 positions' values loaded while the slice before is added — and the
 *     weights reach the lanes by shuffles from one coalesced read of 32. `MEASURED` (test/src_expert_gemm_sweep.cpp `a`,
 *     the 27B's 256 rows at 1779): 16 queries a lane held 180 registers and ran 3.47 ms, 8 ran 2.82, nn's body 5.55. */
#define NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS 8u
#define NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS __launch_bounds__(256)

/* The flat query `j` of kv head `g` as its row in `q` (and `o`, and `p` over the span). */
static __device__ __forceinline__ uint64_t nvidia_cuda12__zzprivate_query(uint64_t j, uint64_t gate, uint64_t group, uint64_t query_heads) {
    return (j / group) * query_heads + gate * group + j % group;
}

/* Sixteen halves at `at`, two to a register — two 16-byte loads; zeros where `at` is null. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_sixteen(const uint16_t* at, uint32_t w[8]) {
    if (!at) { for (uint32_t i = 0u; i < 8u; ++i) w[i] = 0u; return; }
    const uint4 a = ((const uint4*)(const void*)at)[0], b = ((const uint4*)(const void*)at)[1];
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}

/* Where query `j` of kv head `g` writes and reads its weights: in the causal doors' layout a row of `span` for every query,
 * `p[(r · q_heads + h) · span]`; in the many-row residuals' (`per_row`), each row's block of `q_heads · span` laid out as
 * the one-row door lays it, a head after another at the row's own length `len`. */
static __device__ __forceinline__ uint64_t nvidia_cuda12__zzprivate_weights_at(uint64_t j, uint64_t gate, uint64_t group, uint64_t query_heads,
                                                                               uint64_t span, uint64_t len, bool per_row) {
    return per_row ? (j / group) * query_heads * span + (gate * group + j % group) * len
                   : ((j / group) * query_heads + gate * group + j % group) * span;
}

/* ⭐ THE SCORES: a warp 16 queries by 64 positions, `d / 64` slices of the head's columns. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_scores(float* scores, const uint16_t* query, const uint16_t* key, uint64_t query_heads,
                                                                       uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows,
                                                                       bool per_row) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP, g8 = lane / 4u, t4 = lane % 4u;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension, span = first + rows, J = rows * group;
    const uint64_t q_tiles = (J + 15u) / 16u, p_tiles = (span + 63u) / 64u, items = key_value_heads * q_tiles * p_tiles;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension);
    for (uint64_t it = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP;
         it < items; it += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t pt = it % p_tiles, rest = it / p_tiles, qt = rest % q_tiles, g = rest / q_tiles;
        const uint64_t j0 = qt * 16u, p0 = pt * 64u;
        const uint64_t j_last = j0 + 15u < J ? j0 + 15u : J - 1u;
        if (p0 >= first + j_last / group + 1u) continue;          /* every position past every row's length */
        const uint64_t ja = j0 + g8, jb = j0 + g8 + 8u;
        const uint16_t* qa = ja < J ? query + nvidia_cuda12__zzprivate_query(ja, g, group, query_heads) * head_dimension : 0;
        const uint16_t* qb = jb < J ? query + nvidia_cuda12__zzprivate_query(jb, g, group, query_heads) * head_dimension : 0;
        float acc[8][4];
#pragma unroll
        for (uint32_t n = 0u; n < 8u; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        for (uint64_t e0 = 0u; e0 < head_dimension; e0 += 64u) {
            uint32_t a[2][8];
            nvidia_cuda12__zzprivate_sixteen(qa ? qa + e0 + 16u * t4 : 0, a[0]);
            nvidia_cuda12__zzprivate_sixteen(qb ? qb + e0 + 16u * t4 : 0, a[1]);
#pragma unroll
            for (uint32_t n = 0u; n < 8u; ++n) {
                const uint64_t pos = p0 + 8u * n + g8;
                uint32_t b[8];
                nvidia_cuda12__zzprivate_sixteen(pos < span ? key + pos * row + g * head_dimension + e0 + 16u * t4 : 0, b);
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s)
                    nvidia_cuda12__zzpackage_mma(acc[n], a[0][2u * s], a[1][2u * s], a[0][2u * s + 1u], a[1][2u * s + 1u], b[2u * s], b[2u * s + 1u]);
            }
        }
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint64_t j = j0 + g8 + 8u * h;
            if (j >= J) continue;
            const uint64_t len = first + j / group + 1u;
            float* pr = scores + nvidia_cuda12__zzprivate_weights_at(j, g, group, query_heads, span, len, per_row);
#pragma unroll
            for (uint32_t n = 0u; n < 8u; ++n)
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint64_t pos = p0 + 8u * n + 2u * t4 + e;
                    if (pos < len) pr[pos] = acc[n][2u * h + e] * scale;
                }
        }
    }
}

static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_causal_scores(float* scores, const uint16_t* query, const uint16_t* key,
                                                                                                  uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                                                  uint64_t first, uint64_t rows) {
    nvidia_cuda12__zzprivate_scores(scores, query, key, query_heads, key_value_heads, head_dimension, first, rows, false);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_causal_scores_rows(float* scores, const uint16_t* query, const uint16_t* key,
                                                                                                       uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                                                       uint64_t first, uint64_t rows) {
    nvidia_cuda12__zzprivate_scores(scores, query, key, query_heads, key_value_heads, head_dimension, first, rows, true);
}

/* ⭐ THE MIX: a warp `Q` queries by 32 of a head's columns, a lane a column. Its `Q` sums run over the positions in order,
 * each the multiply-add nn's lane makes, a position past a query's length adding nothing to that query's sum. `Q` is 8 over
 * a prompt's rows, a value read once for eight, and 1 for a decoded position's one row where its kv head has fewer than 8
 * queries — they would leave most of eight empty, and a warp each is four to eight times the warps; a latent's 64 heads
 * fill eight (`MEASURED`, BENCH_ATTENTION_ONLY on the RTX 5060 Ti: GLM's 64 heads at 2,048 positions 155.4 us against
 * 227.8 a warp each). Each sum is the same either way. */
#define NVIDIA_CUDA12__ZZPRIVATE_MIX_Q 8u
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_mix(uint16_t* out, float* residual, const float* scores, const uint16_t* vector,
                                                                     uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t first,
                                                                     uint64_t rows, unsigned int* overflowed, const uint32_t Q, bool per_row) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension, span = first + rows, J = rows * group;
    const uint64_t q_tiles = (J + Q - 1u) / Q;
    const uint64_t e_tiles = head_dimension / NVIDIA_CUDA12__ZZPACKAGE_WARP, items = key_value_heads * q_tiles * e_tiles;
    for (uint64_t it = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP;
         it < items; it += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t et = it % e_tiles, rest = it / e_tiles, qt = rest % q_tiles, g = rest / q_tiles;
        const uint64_t j0 = qt * Q, e = et * NVIDIA_CUDA12__ZZPACKAGE_WARP + lane;
        const uint64_t j_last = j0 + Q - 1u < J ? j0 + Q - 1u : J - 1u;
        const uint64_t most = first + j_last / group + 1u;
        const uint16_t* vg = vector + g * head_dimension + e;
        float sum[NVIDIA_CUDA12__ZZPRIVATE_MIX_Q];
        uint32_t len[NVIDIA_CUDA12__ZZPRIVATE_MIX_Q];             /* each query's length; 0 past the last query */
#pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) {
            sum[q] = 0.0f;
            len[q] = j0 + q < J ? (uint32_t)(first + (j0 + q) / group + 1u) : 0u;
        }
        /* a slice is 32 positions: each query's weight at position `t0 + lane`, and this lane's column of the slice's
         * values — the next slice's loaded while this one's are added, so the sums never wait on memory */
        float w[NVIDIA_CUDA12__ZZPRIVATE_MIX_Q], wn[NVIDIA_CUDA12__ZZPRIVATE_MIX_Q];
        uint16_t vh[NVIDIA_CUDA12__ZZPACKAGE_WARP], vm[NVIDIA_CUDA12__ZZPACKAGE_WARP], vn[NVIDIA_CUDA12__ZZPACKAGE_WARP];
#pragma unroll
        for (uint32_t q = 0u; q < Q; ++q)
            w[q] = lane < len[q] ? scores[nvidia_cuda12__zzprivate_weights_at(j0 + q, g, group, query_heads, span, len[q], per_row) + lane] : 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < NVIDIA_CUDA12__ZZPACKAGE_WARP; ++i) {
            vh[i] = i < most ? vg[(uint64_t)i * row] : (uint16_t)0u;
            vm[i] = NVIDIA_CUDA12__ZZPACKAGE_WARP + i < most ? vg[(uint64_t)(NVIDIA_CUDA12__ZZPACKAGE_WARP + i) * row] : (uint16_t)0u;
        }
        for (uint64_t t0 = 0u; t0 < most; t0 += NVIDIA_CUDA12__ZZPACKAGE_WARP) {
            const uint64_t t1 = t0 + NVIDIA_CUDA12__ZZPACKAGE_WARP, t2 = t1 + NVIDIA_CUDA12__ZZPACKAGE_WARP;
#pragma unroll
            for (uint32_t q = 0u; q < Q; ++q)
                wn[q] = t1 + lane < len[q] ? scores[nvidia_cuda12__zzprivate_weights_at(j0 + q, g, group, query_heads, span, len[q], per_row) + t1 + lane] : 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < NVIDIA_CUDA12__ZZPACKAGE_WARP; ++i) vn[i] = t2 + i < most ? vg[(t2 + i) * row] : (uint16_t)0u;
#pragma unroll
            for (uint32_t i = 0u; i < NVIDIA_CUDA12__ZZPACKAGE_WARP; ++i) {
                const uint32_t t = (uint32_t)(t0 + i);
                const float vf = nn__silicon__half_to_float(vh[i]);
#pragma unroll
                for (uint32_t q = 0u; q < Q; ++q) {
                    const float pt = __shfl_sync(0xFFFFFFFFu, w[q], (int)i);
                    if (t < len[q]) sum[q] += pt * vf;
                }
            }
#pragma unroll
            for (uint32_t q = 0u; q < Q; ++q) w[q] = wn[q];
#pragma unroll
            for (uint32_t i = 0u; i < NVIDIA_CUDA12__ZZPACKAGE_WARP; ++i) { vh[i] = vm[i]; vm[i] = vn[i]; }
        }
#pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) {
            const uint64_t j = j0 + q;
            if (j >= J) continue;
            const uint64_t at = nvidia_cuda12__zzprivate_query(j, g, group, query_heads);
            if (residual) residual[at * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 2u + e] = sum[q];
            else     out[at * head_dimension + e] = nn_base__half__from_float(sum[q], overflowed);
        }
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_causal_mix(uint16_t* out, const float* scores, const uint16_t* vector,
                                                                                              uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                                              uint64_t first, uint64_t rows, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_mix(out, 0, scores, vector, query_heads, key_value_heads, head_dimension, first, rows, overflowed, NVIDIA_CUDA12__ZZPRIVATE_MIX_Q, false);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_causal_mix_one(uint16_t* out, const float* scores, const uint16_t* vector,
                                                                                                  uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                                                  uint64_t first, uint64_t rows, unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_mix(out, 0, scores, vector, query_heads, key_value_heads, head_dimension, first, rows, overflowed, 1u, false);
}
/* ⭐ A DECODED POSITION'S MIX, ITS VALUES STAGED — `nn__vector__attention_mix` and `nn__vector__attention_residual_mix` at one query a head: each
 *   output, a query head's column, is one chain over the positions in order, the multiply-add nn's lane makes — 3,072 such
 *   chains for Inkling 2, too few lanes to hide a load each behind. So a block takes a kv head's `C` columns: all its lanes
 *   copy the values (sixteen bytes a copy) and the group's weights of the stages ahead into shared memory, `cp.async`, three
 *   stages of 128 positions on their way while the group's chains — a lane each, `G · C` of them — add the one that has
 *   landed. A chain is never split, so each output is the one-warp kernel's to the bit; what changes is that the card's
 *   memory always has a block's next stages to fetch. The block waits once a stage, every lane — named in the rule's
 *   STAGING. */
#define NVIDIA_CUDA12__ZZPRIVATE_ONE_S 128u           /* positions a stage */
#define NVIDIA_CUDA12__ZZPRIVATE_ONE_NB 4u            /* stages in shared memory: one added, three on their way */
#define NVIDIA_CUDA12__ZZPRIVATE_ONE_LANES 256u       /* lanes a block */
#define NVIDIA_CUDA12__ZZPRIVATE_ONE_G 8u             /* the most queries a kv head this kernel takes */
#define NVIDIA_CUDA12__ZZPRIVATE_ONE_C 32u            /* the most columns a block */
#define NVIDIA_CUDA12__ZZPRIVATE_ONE_BOUNDS __launch_bounds__(256)
/* Four bytes into shared memory without a register — a weight, whose rows are not on sixteen bytes. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_copy4(void* shared, const void* global, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t at = (uint32_t)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(at), "l"(global), "r"(valid ? 4u : 0u) : "memory");
#else
    *(uint32_t*)shared = valid ? *(const uint32_t*)global : 0u;
#endif
}
/* Until at most `NB − 2` of this lane's groups of copies are on their way: the oldest of the stages ahead has landed. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_one_landed(void) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
#endif
}
/* Stage `s`'s copies into buffer `s % NB`: positions `s · S ..` of the `C` columns, and the group's weights there. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_one_stage(uint4* vs, float* ws, const uint16_t* vg, const float* pg,
                                                                          uint64_t row, uint64_t length, uint64_t s, uint32_t G,
                                                                          uint32_t c8_shift, uint32_t tid, uint32_t lanes) {
    const uint32_t S = NVIDIA_CUDA12__ZZPRIVATE_ONE_S, C8 = 1u << c8_shift;
    const uint64_t t0 = s * S;
    uint4* vb = vs + (s % NVIDIA_CUDA12__ZZPRIVATE_ONE_NB) * (S * NVIDIA_CUDA12__ZZPRIVATE_ONE_C / 8u);
    float* wb = ws + (s % NVIDIA_CUDA12__ZZPRIVATE_ONE_NB) * (NVIDIA_CUDA12__ZZPRIVATE_ONE_G * S);
    for (uint32_t k = tid; k < S * C8; k += lanes) {
        const uint64_t t = t0 + (k >> c8_shift);
        const bool in = t < length;
        nvidia_cuda12__zzpackage_copy16(vb + k, in ? (const void*)(vg + t * row + (k & (C8 - 1u)) * 8u) : (const void*)vg, in);
    }
    for (uint32_t k = tid; k < G * S; k += lanes) {
        const uint64_t t = t0 + k % S;
        const bool in = t < length;
        nvidia_cuda12__zzprivate_copy4(wb + k, in ? (const void*)(pg + (uint64_t)(k / S) * length + t) : (const void*)pg, in);
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ONE_BOUNDS void nvidia_cuda12__zzprivate_mix_one_stages(uint16_t* out, float* residual, const float* scores,
                                                                                                  const uint16_t* vector, uint64_t query_heads,
                                                                                                  uint64_t key_value_heads, uint64_t head_dimension,
                                                                                                  uint64_t length, uint32_t C,
                                                                                                  unsigned int* overflowed) {
    __shared__ uint4 vs[NVIDIA_CUDA12__ZZPRIVATE_ONE_NB * NVIDIA_CUDA12__ZZPRIVATE_ONE_S * NVIDIA_CUDA12__ZZPRIVATE_ONE_C / 8u];
    __shared__ float ws[NVIDIA_CUDA12__ZZPRIVATE_ONE_NB * NVIDIA_CUDA12__ZZPRIVATE_ONE_G * NVIDIA_CUDA12__ZZPRIVATE_ONE_S];
    const uint32_t S = NVIDIA_CUDA12__ZZPRIVATE_ONE_S, NB = NVIDIA_CUDA12__ZZPRIVATE_ONE_NB;
    const uint32_t tid = (uint32_t)nn__silicon__lane(), G = (uint32_t)(query_heads / key_value_heads), C8 = C / 8u;
    const uint32_t tiles = (uint32_t)(head_dimension / C), b = (uint32_t)nn__silicon__block();
    const uint64_t g = b / tiles, c0 = (uint64_t)(b % tiles) * C, row = key_value_heads * head_dimension;
    const uint64_t stages = (length + S - 1u) / S;
    const uint16_t* vg = vector + g * head_dimension + c0;
    const float* pg = scores + g * G * length;
    const bool chain = tid < G * C;
    const uint32_t hq = chain ? tid / C : 0u, c = chain ? tid % C : 0u;
    const uint32_t c8_shift = C8 == 4u ? 2u : C8 == 2u ? 1u : 0u;
    /* the copies are the lanes' past the chains' whole warps — a chain's lane only adds — or every lane's where none is left */
    const uint32_t first = (G * C + NVIDIA_CUDA12__ZZPACKAGE_WARP - 1u) / NVIDIA_CUDA12__ZZPACKAGE_WARP * NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t lanes = NVIDIA_CUDA12__ZZPRIVATE_ONE_LANES;
    const bool copies = first < lanes ? tid >= first : true;
    const uint32_t cid = first < lanes ? tid - first : tid, cn = first < lanes ? lanes - first : lanes;
    float sum = 0.0f;
    for (uint64_t s = 0u; s + 1u < NB; ++s) {               /* the first stages on their way; a group each, empty or not */
        if (s < stages && copies) nvidia_cuda12__zzprivate_one_stage(vs, ws, vg, pg, row, length, s, G, c8_shift, cid, cn);
        nvidia_cuda12__zzpackage_copies_issued();
    }
    for (uint64_t s = 0u; s < stages; ++s) {
        nvidia_cuda12__zzprivate_one_landed();              /* this lane's copies of stage s have landed */
        __syncthreads();                                    /* ...every lane's; and stage s − 1 is added, its buffer free */
        if (s + NB - 1u < stages && copies) nvidia_cuda12__zzprivate_one_stage(vs, ws, vg, pg, row, length, s + NB - 1u, G, c8_shift, cid, cn);
        nvidia_cuda12__zzpackage_copies_issued();
        if (chain) {
            const uint64_t t0 = s * S;
            const uint32_t n = length - t0 < S ? (uint32_t)(length - t0) : S;
            const uint16_t* vh = (const uint16_t*)(const void*)(vs + (s % NB) * (S * NVIDIA_CUDA12__ZZPRIVATE_ONE_C / 8u));
            const float* wq = ws + (s % NB) * (NVIDIA_CUDA12__ZZPRIVATE_ONE_G * S) + hq * S;
            if (n == S) {                                   /* a whole stage: the next eight positions' operands read while
                                                             * these eight are added, in order */
                float4 wa0 = *(const float4*)(wq), wa1 = *(const float4*)(wq + 4);
                uint16_t va[8];
#pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) va[u] = vh[u * C + c];
#pragma unroll 4
                for (uint32_t t = 0u; t < S; t += 8u) {
                    const uint32_t tn = t + 8u < S ? t + 8u : t;
                    const float4 wb0 = *(const float4*)(wq + tn), wb1 = *(const float4*)(wq + tn + 4);
                    uint16_t vb[8];
#pragma unroll
                    for (uint32_t u = 0u; u < 8u; ++u) vb[u] = vh[(tn + u) * C + c];
                    sum += wa0.x * nn__silicon__half_to_float(va[0]);
                    sum += wa0.y * nn__silicon__half_to_float(va[1]);
                    sum += wa0.z * nn__silicon__half_to_float(va[2]);
                    sum += wa0.w * nn__silicon__half_to_float(va[3]);
                    sum += wa1.x * nn__silicon__half_to_float(va[4]);
                    sum += wa1.y * nn__silicon__half_to_float(va[5]);
                    sum += wa1.z * nn__silicon__half_to_float(va[6]);
                    sum += wa1.w * nn__silicon__half_to_float(va[7]);
                    wa0 = wb0; wa1 = wb1;
#pragma unroll
                    for (uint32_t u = 0u; u < 8u; ++u) va[u] = vb[u];
                }
            } else {
                for (uint32_t t = 0u; t < n; ++t) sum += wq[t] * nn__silicon__half_to_float(vh[t * C + c]);
            }
        }
    }
    if (chain) {
        const uint64_t at = g * G + hq, e = c0 + c;
        if (residual) residual[at * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 2u + e] = sum;
        else     out[at * head_dimension + e] = nn_base__half__from_float(sum, overflowed);
    }
}
/* The columns a block for this card: the most of 32, 16 and 8 whose chains leave at least half the block's lanes to the
 *   copies, halved while the card would have fewer blocks than half its units; 0 where this kernel does not take the shape
 *   — more than 8 queries a kv head, columns not a whole number of 8, values or weights unaligned — and the one-warp kernels
 *   answer. `MEASURED` (BENCH_DECODE_MIX_ONLY, the RTX 5060 Ti's 36 units): Inkling 2's 3 queries a kv head 32 columns
 *   (4,096 positions 27.6 µs against 16's 33.5), the 27B's 6 and the 35B's 8 16 (the 35B's 31.7 against 32's 51.2). */
static inline uint32_t nvidia_cuda12__zzprivate_mix_one_columns(const void* vector, const float* scores, uint64_t query_heads, uint64_t key_value_heads,
                                                                 uint64_t head_dimension, uint64_t length) {
    if (length == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || query_heads / key_value_heads > NVIDIA_CUDA12__ZZPRIVATE_ONE_G
     || head_dimension % 8u != 0u || length > 0xFFFFFFFFull || key_value_heads * head_dimension / 8u > NN__KERNELS__BLOCKS_MAX
     || ((uint64_t)(uintptr_t)vector) % 16u != 0u || ((uint64_t)(uintptr_t)scores) % 4u != 0u) return 0u;
    static int sms[64];
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64) return 0u;
    if (sms[d] == 0 && cudaDeviceGetAttribute(&sms[d], cudaDevAttrMultiProcessorCount, d) != cudaSuccess) return 0u;
    const uint64_t G = query_heads / key_value_heads;
    uint32_t C = NVIDIA_CUDA12__ZZPRIVATE_ONE_C;
    while (C > 8u && (head_dimension % C != 0u || G * C > NVIDIA_CUDA12__ZZPRIVATE_ONE_LANES / 2u)) C /= 2u;
    while (C > 8u && 2u * key_value_heads * (head_dimension / C) < (uint64_t)sms[d]) C /= 2u;
    return C;
}
static inline void nvidia_cuda12__zzprivate_launch_mix_one(uint16_t* out, float* residual, const float* scores, const uint16_t* vector, uint64_t query_heads,
                                                           uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint32_t C,
                                                           unsigned int* overflowed) {
    const uint64_t want = key_value_heads * (head_dimension / C);
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &residual, &scores, &vector, &query_heads, &key_value_heads, &head_dimension, &length, &C, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof residual, sizeof scores, sizeof vector, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length,
                             sizeof C, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_mix_one_stages, "nvidia_cuda12__zzprivate_mix_one_stages", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ONE_LANES, args, sizes, 10u);
}

/* ⭐ AND A RESIDUAL'S SECOND PASS — `nn__vector__attention_residual_mix`'s `acc`, the weights times the values in fp32 and nothing rounded,
 *   one query a warp, as the one-row mix above. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_residual_mix(float* residual, const float* scores, const uint16_t* vector,
                                                                                                uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                                                uint64_t length) {
    nvidia_cuda12__zzprivate_mix(0, residual, scores, vector, query_heads, key_value_heads, head_dimension, length - 1u, 1u, 0, 1u, false);
}
/* …and over many rows, the many-row residuals' layout: `Q` queries a warp, each sum the one-row kernel's. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_residual_mix_rows(float* residual, const float* scores, const uint16_t* vector,
                                                                                                     uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                                                     uint64_t first, uint64_t rows) {
    nvidia_cuda12__zzprivate_mix(0, residual, scores, vector, query_heads, key_value_heads, head_dimension, first, rows, 0, NVIDIA_CUDA12__ZZPRIVATE_MIX_Q, true);
}
/* ⭐ AND ITS FIRST PASS'S SECOND HALF — `nn__vector__attention_weights` after the scores: each head's largest into its residual's `m`, the
 *   weights `e^(score - m)` in place, their sum its `l` — nn's arithmetic, a block a head through the family's fold. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_residual_head(float* ph, float* rh, uint64_t length) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes();
    float top = -NN__KERNELS__INFINITY;
    for (uint64_t t = lane; t < length; t += lanes) if (ph[t] > top) top = ph[t];
    top = nn__silicon__lanes_max(top);
    float part = 0.0f;
    for (uint64_t t = lane; t < length; t += lanes) {
        ph[t] = nn__silicon__expf(ph[t] - top);
        part += ph[t];
    }
    const float sum = nn__silicon__lanes_sum(part);
    if (lane == 0u) {
        rh[0] = top;
        rh[1] = sum;
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_residual_weights(float* scores, float* residual, uint64_t query_heads,
                                                                                       uint64_t head_dimension, uint64_t length) {
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks())
        nvidia_cuda12__zzprivate_residual_head(scores + h * length, residual + h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension), length);
}
/* …over many rows, row `r`'s heads at its own length `length + r · grow` (1 over the window, 0 over a tier) and its block
 *   of weights where the many-row residuals' layout puts it. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_residual_weights_rows(float* scores, float* residual, uint64_t query_heads,
                                                                                            uint64_t head_dimension, uint64_t length, uint64_t rows,
                                                                                            uint64_t grow) {
    const uint64_t span = length + (rows - 1u) * grow;
    for (uint64_t f = nn__silicon__block(); f < rows * query_heads; f += nn__silicon__blocks()) {
        const uint64_t r = f / query_heads, h = f % query_heads, len = length + r * grow;
        nvidia_cuda12__zzprivate_residual_head(scores + r * query_heads * span + h * len, residual + f * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension), len);
    }
}

/* What both take: whole slices of 64 of a head's columns, whole groups, and `q` and `k` on sixteen bytes (the scores'
 * loads) or `o` and `v` on two (the mix's). */
static inline bool nvidia_cuda12__zzprivate_causal_fits(const void* query, const void* kv, uint64_t query_heads, uint64_t key_value_heads,
                                                       uint64_t head_dimension, uint64_t rows, uint64_t align) {
    return rows != 0u && key_value_heads != 0u && query_heads % key_value_heads == 0u && head_dimension != 0u && head_dimension % 64u == 0u
        && ((uint64_t)(uintptr_t)query) % align == 0u && ((uint64_t)(uintptr_t)kv) % align == 0u;
}

static void nn_nvidia_cuda12__matrix__attention_causal_scores_grouped(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                                    uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (!nvidia_cuda12__zzprivate_causal_fits(query, keys, query_heads, key_value_heads, head_dimension, rows, 16u)) {
        nn_base__matrix__attention_causal_scores_grouped(scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    const uint64_t items = key_value_heads * ((rows * (query_heads / key_value_heads) + 15u) / 16u) * ((first + rows + 63u) / 64u);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &first, &rows };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof first, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_causal_scores, "nvidia_cuda12__zzprivate_causal_scores", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 8u);
}

static void nn_nvidia_cuda12__matrix__attention_causal_mix(uint16_t* out, const float* scores, const uint16_t* v, uint64_t query_heads,
                                                         uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows,
                                                         unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_causal_fits(out, v, query_heads, key_value_heads, head_dimension, rows, 2u) || ((uint64_t)(uintptr_t)scores) % 4u != 0u) {
        nn_base__matrix__attention_causal_mix(out, scores, v, query_heads, key_value_heads, head_dimension, first, rows, overflowed);
        return;
    }
    if (rows == 1u) {                                       /* a decoded position: its values staged (▶ `mix_one_stages`) */
        const uint32_t C = nvidia_cuda12__zzprivate_mix_one_columns(v, scores, query_heads, key_value_heads, head_dimension, first + 1u);
        if (C != 0u) { nvidia_cuda12__zzprivate_launch_mix_one(out, 0, scores, v, query_heads, key_value_heads, head_dimension, first + 1u, C, overflowed); return; }
    }
    const uint64_t Q = rows == 1u && query_heads / key_value_heads < NVIDIA_CUDA12__ZZPRIVATE_MIX_Q ? 1u : NVIDIA_CUDA12__ZZPRIVATE_MIX_Q;
    const uint64_t items = key_value_heads * ((rows * (query_heads / key_value_heads) + Q - 1u) / Q) * (head_dimension / NVIDIA_CUDA12__ZZPACKAGE_WARP);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &scores, &v, &query_heads, &key_value_heads, &head_dimension, &first, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof scores, sizeof v, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof first, sizeof rows,
                             sizeof overflowed };
    nn__silicon__launch(Q == 1u ? (const void*)nvidia_cuda12__zzprivate_causal_mix_one : (const void*)nvidia_cuda12__zzprivate_causal_mix,
                        "nvidia_cuda12__zzprivate_causal_mix", blocks, NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP,
                        args, sizes, 9u);
}

/* ⭐ ONE QUERY — decode's `nn__vector__attention_scores` (its softmax in it) and `nn__vector__attention_mix` — AND THE CAUSAL ROWS' UNGROUPED SCORES,
 *   THROUGH THE SAME KERNELS. A query at position `length - 1` is the causal doors' one row from `first = length - 1`, in
 *   the same layout (`p[h · length + t]`, `q` and `o` a head a row), so a position decoded and a prompt's rows run the very
 *   kernels: the scores above, nn's own causal softmax — a lane's positions, the block's fold, the one-query softmax's
 *   arithmetic — and the mix in nn's order. nn's ungrouped causal scores go the same way, as its one-query scores' many-row
 *   form, to the bit. */
static void nn_nvidia_cuda12__matrix__attention_causal_scores(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                            uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (!nvidia_cuda12__zzprivate_causal_fits(query, keys, query_heads, key_value_heads, head_dimension, rows, 16u)) {
        nn_base__matrix__attention_causal_scores(scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    nn_nvidia_cuda12__matrix__attention_causal_scores_grouped(scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
    nn_base__matrix__attention_causal_softmax(scores, query_heads, first, rows);
}
static void nn_nvidia_cuda12__vector__attention_scores(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads, uint64_t key_value_heads,
                                                     uint64_t head_dimension, uint64_t length) {
    if (length == 0u || !nvidia_cuda12__zzprivate_causal_fits(query, keys, query_heads, key_value_heads, head_dimension, 1u, 16u)) {
        nn_base__vector__attention_scores(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    nn_nvidia_cuda12__matrix__attention_causal_scores(scores, query, keys, query_heads, key_value_heads, head_dimension, length - 1u, 1u);
}
static void nn_nvidia_cuda12__vector__attention_mix(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads,
                                                  uint64_t head_dimension, uint64_t length, unsigned int* overflowed) {
    if (length == 0u) { nn_base__vector__attention_mix(out, scores, values, query_heads, key_value_heads, head_dimension, length, overflowed); return; }
    nn_nvidia_cuda12__matrix__attention_causal_mix(out, scores, values, query_heads, key_value_heads, head_dimension, length - 1u, 1u, overflowed);
}

/* ⭐ A RESIDUAL OVER A RANGE — decode's tiered window: `nn__vector__attention_weights` as the scores above at one row and nn's own second
 *   half, `nn__vector__attention_residual_mix` as the one-row mix into fp32. */
static void nn_nvidia_cuda12__vector__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                      uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (length == 0u || !nvidia_cuda12__zzprivate_causal_fits(query, keys, query_heads, key_value_heads, head_dimension, 1u, 16u)) {
        nn_base__vector__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    nn_nvidia_cuda12__matrix__attention_causal_scores_grouped(scores, query, keys, query_heads, key_value_heads, head_dimension, length - 1u, 1u);
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &residual, &query_heads, &head_dimension, &length };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof query_heads, sizeof head_dimension, sizeof length };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_weights, "nvidia_cuda12__zzprivate_residual_weights", blocks, 256u,
                        args, sizes, 5u);
}
static void nn_nvidia_cuda12__vector__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                           uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (length == 0u || !nvidia_cuda12__zzprivate_causal_fits(residual, values, query_heads, key_value_heads, head_dimension, 1u, 2u)
     || ((uint64_t)(uintptr_t)scores) % 4u != 0u) {
        nn_base__vector__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    const uint32_t C = nvidia_cuda12__zzprivate_mix_one_columns(values, scores, query_heads, key_value_heads, head_dimension, length);
    if (C != 0u) { nvidia_cuda12__zzprivate_launch_mix_one(0, residual, scores, values, query_heads, key_value_heads, head_dimension, length, C, 0); return; }
    const uint64_t items = key_value_heads * (query_heads / key_value_heads) * (head_dimension / NVIDIA_CUDA12__ZZPACKAGE_WARP);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &residual, &scores, &values, &query_heads, &key_value_heads, &head_dimension, &length };
    const size_t sizes[] = { sizeof residual, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_mix, "nvidia_cuda12__zzprivate_residual_mix", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 7u);
}

/* ⭐ …AND OVER A PROMPT'S ROWS PAST THE TIERED CACHE'S WINDOW — `nn__matrix__attention_weights` as the scores over every row at once,
 *   causally, into the many-row residuals' layout, then each row's heads' second half; `nn__matrix__attention_residual_mix` as the mix,
 *   8 queries a warp. A row's weights and residual are the one-row doors' (test/src_abi_verbs_on_device.cpp, to the bit); what
 *   does not fit them is nn's, a row at a time through the one-row doors above. */
static void nn_nvidia_cuda12__matrix__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                           uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (!nvidia_cuda12__zzprivate_causal_fits(query, keys, query_heads, key_value_heads, head_dimension, rows, 16u)) {
        nn_base__matrix__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    const uint64_t items = key_value_heads * ((rows * (query_heads / key_value_heads) + 15u) / 16u) * ((first + rows + 63u) / 64u);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &first, &rows };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof first, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_causal_scores_rows, "nvidia_cuda12__zzprivate_causal_scores_rows", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 8u);
    uint64_t length = first + 1u, grow = 1u;
    const uint32_t heads = rows * query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)(rows * query_heads) : NN__KERNELS__BLOCKS_MAX;
    void* wargs[] = { &scores, &residual, &query_heads, &head_dimension, &length, &rows, &grow };
    const size_t wsizes[] = { sizeof scores, sizeof residual, sizeof query_heads, sizeof head_dimension, sizeof length, sizeof rows, sizeof grow };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_weights_rows, "nvidia_cuda12__zzprivate_residual_weights_rows", heads,
                        256u, wargs, wsizes, 7u);
}
static void nn_nvidia_cuda12__matrix__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                                uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (!nvidia_cuda12__zzprivate_causal_fits(residual, values, query_heads, key_value_heads, head_dimension, rows, 2u) || ((uint64_t)(uintptr_t)scores) % 4u != 0u) {
        nn_base__matrix__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    const uint64_t Q = NVIDIA_CUDA12__ZZPRIVATE_MIX_Q;
    const uint64_t items = key_value_heads * ((rows * (query_heads / key_value_heads) + Q - 1u) / Q) * (head_dimension / NVIDIA_CUDA12__ZZPACKAGE_WARP);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &residual, &scores, &values, &query_heads, &key_value_heads, &head_dimension, &first, &rows };
    const size_t sizes[] = { sizeof residual, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof first, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_mix_rows, "nvidia_cuda12__zzprivate_residual_mix_rows", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 8u);
}

/* ══ ⭐ THE TIERED CACHE'S TURBOQUANT ROWS — the warm tier at 8 bits, the cold at 4 ══════════════════════════════════════
 * nn's definitions: a key or value row is `head_dim` codes at the tier's width (row `t · kv_heads + g`) and one fp16 scale,
 * an element `scale · level(code)`. `nn__vector__attention_weights_tq` is `nn__vector__attention_weights` over such keys; `nn__vector__attention_residual_mix_tq`
 * the residual's `acc` over such values. Here:
 *   · the weights' scores on the tensor cores, as the window's: 16 queries by 64 positions, each key decoded from its codes
 *     into B operands as `turboquant.cuh` decodes a matrix's — nn's levels, two a register — its scale and `1/√d` then on
 *     its score; then nn's own max, exp and sum
 *   · the mix in nn's order, its element `scale · level` as nn's: a lane an element, one query a warp for a decoded position
 *     and eight over a prompt's rows, the 32 positions' codes and scales of a slice loaded while the slice before is added
 * Both take a prompt's rows too, every row the whole tier (`nn__matrix__attention_weights_tq`, `nn__matrix__attention_residual_mix_tq`).
 * Each stages nn's levels in shared memory once, the block waiting once before its first position — the category the rule
 * names for these two (`nn__vector__attention_weights_tq`, `attention_mix_tq`). */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_attention_weights_tq(float* scores, const uint16_t* query, const uint8_t* codes,
                                                                                      const uint16_t* scales, uint64_t query_heads,
                                                                                      uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                                      uint64_t d, uint64_t rows) {
    __shared__ uint32_t pair4[256];
    __shared__ uint16_t lev8[256];
    const uint32_t lid = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    for (uint32_t e = lid; e < 256u; e += lanes) {
        const uint16_t* lev4 = nn_base__turboquant__levels(4u);
        pair4[e] = (uint32_t)lev4[e & 15u] | ((uint32_t)lev4[e >> 4] << 16);
        lev8[e] = nn_base__turboquant__levels(8u)[e];
    }
    __syncthreads();
    const uint32_t lane = lid % NVIDIA_CUDA12__ZZPACKAGE_WARP, g8 = lane / 4u, t4 = lane % 4u;
    const uint64_t group = query_heads / key_value_heads, row_bytes = head_dimension * d / 8u, J = rows * group;
    const uint64_t q_tiles = (J + 15u) / 16u, p_tiles = (length + 63u) / 64u, items = key_value_heads * q_tiles * p_tiles;
    const float inv = 1.0f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);
    for (uint64_t it = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + lid / NVIDIA_CUDA12__ZZPACKAGE_WARP;
         it < items; it += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t pt = it % p_tiles, rest = it / p_tiles, qt = rest % q_tiles, g = rest / q_tiles;
        const uint64_t j0 = qt * 16u, p0 = pt * 64u, ja = j0 + g8, jb = j0 + g8 + 8u;
        const uint16_t* qa = ja < J ? query + nvidia_cuda12__zzprivate_query(ja, g, group, query_heads) * head_dimension : 0;
        const uint16_t* qb = jb < J ? query + nvidia_cuda12__zzprivate_query(jb, g, group, query_heads) * head_dimension : 0;
        float acc[8][4];
#pragma unroll
        for (uint32_t n = 0u; n < 8u; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        for (uint64_t e0 = 0u; e0 < head_dimension; e0 += 64u) {
            uint32_t a[2][8];
            nvidia_cuda12__zzprivate_sixteen(qa ? qa + e0 + 16u * t4 : 0, a[0]);
            nvidia_cuda12__zzprivate_sixteen(qb ? qb + e0 + 16u * t4 : 0, a[1]);
#pragma unroll
            for (uint32_t n = 0u; n < 8u; ++n) {
                const uint64_t pos = p0 + 8u * n + g8;
                /* this lane's 16 codes of the key at `pos`: 8 bytes at 4 bits, 16 at 8 */
                uint32_t c[4] = { 0u, 0u, 0u, 0u };
                if (pos < length) {
                    const uint8_t* kr = codes + (pos * key_value_heads + g) * row_bytes + (e0 + 16u * t4) * d / 8u;
                    const uint2 v0 = *(const uint2*)(const void*)kr;
                    c[0] = v0.x; c[1] = v0.y;
                    if (d == 8u) { const uint2 v1 = *(const uint2*)(const void*)(kr + 8); c[2] = v1.x; c[3] = v1.y; }
                }
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    uint32_t b0, b1;
                    if (d == 4u) {
                        const uint32_t word = c[s / 2u], sh = 16u * (s % 2u);
                        b0 = pair4[(word >> sh) & 0xFFu];
                        b1 = pair4[(word >> (sh + 8u)) & 0xFFu];
                    } else {
                        const uint32_t word = c[s];
                        b0 = (uint32_t)lev8[word & 0xFFu] | ((uint32_t)lev8[(word >> 8) & 0xFFu] << 16);
                        b1 = (uint32_t)lev8[(word >> 16) & 0xFFu] | ((uint32_t)lev8[word >> 24] << 16);
                    }
                    nvidia_cuda12__zzpackage_mma(acc[n], a[0][2u * s], a[1][2u * s], a[0][2u * s + 1u], a[1][2u * s + 1u], b0, b1);
                }
            }
        }
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint64_t j = j0 + g8 + 8u * h;
            if (j >= J) continue;
            float* ph = scores + nvidia_cuda12__zzprivate_query(j, g, group, query_heads) * length;
#pragma unroll
            for (uint32_t n = 0u; n < 8u; ++n)
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint64_t pos = p0 + 8u * n + 2u * t4 + e;
                    if (pos < length)
                        ph[pos] = acc[n][2u * h + e] * nn__silicon__half_to_float(scales[pos * key_value_heads + g]) * inv;
                }
        }
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_weights_tq(float* scores, const uint16_t* query, const uint8_t* codes,
                                                                                              const uint16_t* scales, uint64_t query_heads,
                                                                                              uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                                              uint64_t d, uint64_t rows) {
    nvidia_cuda12__zzprivate_attention_weights_tq(scores, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows);
}

/* The mix: `Q` queries of one kv head a warp — over a prompt's rows 8, the rows' and the group's, so a lane decodes each element
 * of the tier once for all of them; for a decoded position's one row 1, a warp a query. Each query's sum is the same either way,
 * its products added from the first position on. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_attention_mix_tq(float* residual, const float* scores, const uint8_t* codes,
                                                                                  const uint16_t* scales, uint64_t query_heads,
                                                                                  uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                                  uint64_t d, uint64_t rows, const uint32_t Q) {
    __shared__ uint16_t lev[256];
    const uint32_t lid = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    for (uint32_t e = lid; e < (d == 4u ? 16u : 256u); e += lanes) lev[e] = nn_base__turboquant__levels(d)[e];
    __syncthreads();
    const uint32_t lane = lid % NVIDIA_CUDA12__ZZPACKAGE_WARP, W = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint64_t group = query_heads / key_value_heads, row_bytes = head_dimension * d / 8u, J = rows * group, q_tiles = (J + Q - 1u) / Q;
    const uint64_t e_tiles = head_dimension / W, items = key_value_heads * q_tiles * e_tiles;
    const uint32_t mask = (1u << d) - 1u;
    for (uint64_t it = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + lid / W; it < items;
         it += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t et = it % e_tiles, rest = it / e_tiles, qt = rest % q_tiles, g = rest / q_tiles;
        const uint64_t j0 = qt * Q, e = et * W + lane;
        const uint64_t at = e * d / 8u;
        const uint32_t sh = d == 4u ? 4u * (uint32_t)(e % 2u) : 0u;
        float sum[NVIDIA_CUDA12__ZZPRIVATE_MIX_Q], w[NVIDIA_CUDA12__ZZPRIVATE_MIX_Q], wn[NVIDIA_CUDA12__ZZPRIVATE_MIX_Q];
        uint64_t row[NVIDIA_CUDA12__ZZPRIVATE_MIX_Q];                 /* each query's weights, from `scores`; past the last, none */
#pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) {
            const bool live = j0 + q < J;
            row[q] = live ? nvidia_cuda12__zzprivate_query(j0 + q, g, group, query_heads) * length : 0u;
            sum[q] = 0.0f;
            w[q] = live && lane < length ? scores[row[q] + lane] : 0.0f;
        }
        uint8_t cb[NVIDIA_CUDA12__ZZPACKAGE_WARP], cn[NVIDIA_CUDA12__ZZPACKAGE_WARP];
        uint16_t sc[NVIDIA_CUDA12__ZZPACKAGE_WARP], sn[NVIDIA_CUDA12__ZZPACKAGE_WARP];
#pragma unroll
        for (uint32_t i = 0u; i < W; ++i) {
            cb[i] = i < length ? codes[(i * key_value_heads + g) * row_bytes + at] : (uint8_t)0u;
            sc[i] = i < length ? scales[i * key_value_heads + g] : (uint16_t)0u;
        }
        for (uint64_t t0 = 0u; t0 < length; t0 += W) {
            const uint64_t t1 = t0 + W;
#pragma unroll
            for (uint32_t q = 0u; q < Q; ++q) wn[q] = j0 + q < J && t1 + lane < length ? scores[row[q] + t1 + lane] : 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < W; ++i) {
                cn[i] = t1 + i < length ? codes[((t1 + i) * key_value_heads + g) * row_bytes + at] : (uint8_t)0u;
                sn[i] = t1 + i < length ? scales[(t1 + i) * key_value_heads + g] : (uint16_t)0u;
            }
#pragma unroll
            for (uint32_t i = 0u; i < W; ++i) {
                const float element = nn__silicon__half_to_float(sc[i]) * nn__silicon__half_to_float(lev[(cb[i] >> sh) & mask]);
#pragma unroll
                for (uint32_t q = 0u; q < Q; ++q) {
                    const float pt = __shfl_sync(0xFFFFFFFFu, w[q], (int)i);
                    if (t0 + i < length) sum[q] += pt * element;
                }
            }
#pragma unroll
            for (uint32_t q = 0u; q < Q; ++q) w[q] = wn[q];
#pragma unroll
            for (uint32_t i = 0u; i < W; ++i) { cb[i] = cn[i]; sc[i] = sn[i]; }
        }
#pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) {
            const uint64_t j = j0 + q;
            if (j < J) residual[nvidia_cuda12__zzprivate_query(j, g, group, query_heads) * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 2u + e] = sum[q];
        }
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_mix_tq(float* residual, const float* scores, const uint8_t* codes,
                                                                                          const uint16_t* scales, uint64_t query_heads,
                                                                                          uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                                          uint64_t d) {
    nvidia_cuda12__zzprivate_attention_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d, 1u, 1u);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_mix_tq_rows(float* residual, const float* scores, const uint8_t* codes,
                                                                                               const uint16_t* scales, uint64_t query_heads,
                                                                                               uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                                               uint64_t d, uint64_t rows) {
    nvidia_cuda12__zzprivate_attention_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows,
                                              NVIDIA_CUDA12__ZZPRIVATE_MIX_Q);
}

/* ⭐ THE SAME PASSES OVER A LONG TIER, ITS POSITIONS IN SLICES — as AMD's (NN-118): the one-block passes above give the
 *   weights' largest and sum a block a head, and the mix a warp a query walking every position of the tier, so a decoded
 *   row over Inkling 2's 90,000 positions keeps 96 warps of the card busy, each one position's code after another. Here a
 *   head's positions are cut into `slices` of `length / slices` (the last takes the rest), the same for one row as for a
 *   prompt's rows, so both forms add in one order:
 *   · the weights in three launches after the scores: a slice's largest, kept in the residual's sums (a head's two numbers
 *     a slice there before the mix writes them); each score exponentiated against the head's largest — the bits the
 *     one-block pass leaves — and the slice's total kept beside; then the head's largest and its total, the slices' in
 *     their order.
 *   · the mix in two: a block a key head, a slice and `SLICE_Q` of its queries (a decoded row's group, or a prompt's rows'),
 *     a lane `head_dim / 32` elements of a position's row, each warp the slice's positions `warp, warp + 8, …` one after
 *     another from the first, its sums added to the other warps' in their order and left in the first `head_dim` weights
 *     of the query's slice once the block has read them all (a slice is `head_dim` positions or more); then each
 *     element's slices added in their order. The weights are the door's after the mix (▶ nn's `nn__vector__attention_residual_mix_tq`).
 *   A tier shorter than two slices of `head_dim` takes the one-block passes. The sums are added in another order than
 *   theirs — within the bench's tolerance of nn's host body — and in the same order every run. `MEASURED` (precision, an
 *   RTX 5060 Ti; `test/src_gemv_27b_bench.cpp`, BENCH_ATTENTION_ONLY): 24 heads over 8 of 128 at 90,000 positions and 8
 *   bits, the mix 4,792 µs → 914 and the weights 471 → 345; Inkling 2 Mini after 20,035 positions, every expert on the
 *   card, 39.3 tokens/s → 45.8 (measurements/2026-11-27_tiered_decode_precision.md). */
#define NVIDIA_CUDA12__ZZPRIVATE_SLICE_Q 8u
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_tq_slice_top(const float* scores, float* residual, uint64_t heads,
                                                                                                 uint64_t head_dimension, uint64_t length,
                                                                                                 uint64_t slices) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), per = length / slices;
    for (uint64_t b = nn__silicon__block(); b < heads * slices; b += nn__silicon__blocks()) {
        const uint64_t f = b % heads, s = b / heads, lo = s * per, hi = s + 1u == slices ? length : lo + per;
        const float* pf = scores + f * length;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t t = lo + lane; t < hi; t += lanes) if (pf[t] > top) top = pf[t];
        top = nn__silicon__lanes_max(top);
        if (lane == 0u) residual[f * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 2u + s] = top;
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_tq_slice_exp(float* scores, float* residual, uint64_t heads,
                                                                                                 uint64_t head_dimension, uint64_t length,
                                                                                                 uint64_t slices) {
    const uint64_t lane = nn__silicon__lane(), lanes = nn__silicon__lanes(), per = length / slices;
    for (uint64_t b = nn__silicon__block(); b < heads * slices; b += nn__silicon__blocks()) {
        const uint64_t f = b % heads, s = b / heads, lo = s * per, hi = s + 1u == slices ? length : lo + per;
        const float* kept = residual + f * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 2u;
        float top = kept[0];
        for (uint64_t i = 1u; i < slices; ++i) top = kept[i] > top ? kept[i] : top;
        float* pf = scores + f * length;
        float part = 0.0f;
        for (uint64_t t = lo + lane; t < hi; t += lanes) {
            const float e = nn__silicon__expf(pf[t] - top);
            pf[t] = e;
            part += e;
        }
        const float sum = nn__silicon__lanes_sum(part);
        if (lane == 0u) residual[f * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 2u + slices + s] = sum;
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_tq_slice_total(float* residual, uint64_t heads, uint64_t head_dimension,
                                                                                                   uint64_t slices) {
    for (uint64_t f = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); f < heads;
         f += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        float* r = residual + f * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension);
        float top = r[2], sum = 0.0f;
        for (uint64_t s = 1u; s < slices; ++s) top = r[2u + s] > top ? r[2u + s] : top;
        for (uint64_t s = 0u; s < slices; ++s) sum += r[2u + slices + s];
        r[0] = top;
        r[1] = sum;
    }
}
template <uint32_t PER, uint32_t D, uint32_t Q>
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_attention_mix_tq_slice(float* scores, const uint8_t* codes, const uint16_t* scales,
                                                                                        uint64_t query_heads, uint64_t key_value_heads, uint64_t length,
                                                                                        uint64_t rows, uint64_t slices) {
    constexpr uint32_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP, WARPS = NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    constexpr uint32_t HW = PER * W, BYTES = PER * D / 8u, LEVELS = 1u << D, ROW = HW * D / 8u, AHEAD = 4u;
    __shared__ float lev[LEVELS];
    __shared__ float waves[WARPS][HW];
    const uint32_t tid = (uint32_t)nn__silicon__lane(), lane = tid % W, warp = tid / W;
    for (uint32_t i = tid; i < LEVELS; i += WARPS * W) lev[i] = nn__silicon__half_to_float(nn_base__turboquant__levels(D)[i]);
    __syncthreads();                                                      /* the table, before any lane reads it */
    const uint64_t group = query_heads / key_value_heads, J = rows * group, q_tiles = (J + Q - 1u) / Q, per = length / slices;
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * q_tiles * slices; b += nn__silicon__blocks()) {
        const uint64_t qt = b % q_tiles, rest = b / q_tiles, g = rest % key_value_heads, s = rest / key_value_heads;
        const uint64_t lo = s * per, hi = s + 1u == slices ? length : lo + per, j0 = qt * Q;
        uint64_t prow[Q];
        float acc[Q][PER];
#pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) {
            prow[q] = j0 + q < J ? nvidia_cuda12__zzprivate_query(j0 + q, g, group, query_heads) * length : 0u;
#pragma unroll
            for (uint32_t e = 0u; e < PER; ++e) acc[q][e] = 0.0f;
        }
        for (uint64_t base = lo + warp; base < hi; base += WARPS * AHEAD) {
            uint64_t cw[AHEAD];
            float sc[AHEAD], wv[AHEAD][Q];
#pragma unroll
            for (uint32_t u = 0u; u < AHEAD; ++u) {
                const uint64_t at = base + WARPS * u;
                const bool real = at < hi;
                const uint64_t row = (real ? at : base) * key_value_heads + g;
                const uint8_t* vr = codes + row * ROW + lane * BYTES;
                cw[u] = BYTES == 8u ? *(const unsigned long long*)(const void*)vr
                      : BYTES == 4u ? (uint64_t)*(const uint32_t*)(const void*)vr
                      : BYTES == 2u ? (uint64_t)*(const uint16_t*)(const void*)vr : (uint64_t)*vr;
                sc[u] = real ? nn__silicon__half_to_float(scales[row]) : 0.0f;
#pragma unroll
                for (uint32_t q = 0u; q < Q; ++q) wv[u][q] = real && j0 + q < J ? scores[prow[q] + at] : 0.0f;
            }
#pragma unroll
            for (uint32_t u = 0u; u < AHEAD; ++u)
#pragma unroll
                for (uint32_t e = 0u; e < PER; ++e) {
                    const float element = sc[u] * lev[(uint32_t)(cw[u] >> (D * e)) & (LEVELS - 1u)];
#pragma unroll
                    for (uint32_t q = 0u; q < Q; ++q) acc[q][e] += wv[u][q] * element;
                }
        }
#pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) {
            if (j0 + q >= J) break;                                       /* the same for every thread of the block */
#pragma unroll
            for (uint32_t e = 0u; e < PER; ++e) waves[warp][lane * PER + e] = acc[q][e];
            __syncthreads();                                              /* every weight of the slice read, its sums in */
            for (uint32_t e = tid; e < HW; e += WARPS * W) {
                float sum = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < WARPS; ++w) sum += waves[w][e];
                scores[prow[q] + lo + e] = sum;
            }
            __syncthreads();
        }
    }
}
/* The sliced mix's entry points, written out — heads of 128 and of 256, codes of 4 and of 8 bits, 4 or 8 queries a block. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_mix_tq_slice_128_4_q4(float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t rows, uint64_t slices) {
    nvidia_cuda12__zzprivate_attention_mix_tq_slice<4u, 4u, 4u>(scores, codes, scales, query_heads, key_value_heads, length, rows, slices);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_mix_tq_slice_128_4_q8(float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t rows, uint64_t slices) {
    nvidia_cuda12__zzprivate_attention_mix_tq_slice<4u, 4u, 8u>(scores, codes, scales, query_heads, key_value_heads, length, rows, slices);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_mix_tq_slice_128_8_q4(float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t rows, uint64_t slices) {
    nvidia_cuda12__zzprivate_attention_mix_tq_slice<4u, 8u, 4u>(scores, codes, scales, query_heads, key_value_heads, length, rows, slices);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_mix_tq_slice_128_8_q8(float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t rows, uint64_t slices) {
    nvidia_cuda12__zzprivate_attention_mix_tq_slice<4u, 8u, 8u>(scores, codes, scales, query_heads, key_value_heads, length, rows, slices);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_mix_tq_slice_256_4_q4(float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t rows, uint64_t slices) {
    nvidia_cuda12__zzprivate_attention_mix_tq_slice<8u, 4u, 4u>(scores, codes, scales, query_heads, key_value_heads, length, rows, slices);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_mix_tq_slice_256_4_q8(float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t rows, uint64_t slices) {
    nvidia_cuda12__zzprivate_attention_mix_tq_slice<8u, 4u, 8u>(scores, codes, scales, query_heads, key_value_heads, length, rows, slices);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_mix_tq_slice_256_8_q4(float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t rows, uint64_t slices) {
    nvidia_cuda12__zzprivate_attention_mix_tq_slice<8u, 8u, 4u>(scores, codes, scales, query_heads, key_value_heads, length, rows, slices);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_mix_tq_slice_256_8_q8(float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t rows, uint64_t slices) {
    nvidia_cuda12__zzprivate_attention_mix_tq_slice<8u, 8u, 8u>(scores, codes, scales, query_heads, key_value_heads, length, rows, slices);
}
/* The mix's second launch: an element a lane, its slices' sums added in their order into the head's residual. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_tq_slice_add(float* residual, const float* scores, uint64_t heads,
                                                                                                 uint64_t head_dimension, uint64_t length,
                                                                                                 uint64_t slices) {
    const uint64_t per = length / slices;
    for (uint64_t it = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); it < heads * head_dimension;
         it += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t f = it / head_dimension, e = it % head_dimension;
        const float* pf = scores + f * length;
        float sum = 0.0f;
        for (uint64_t s = 0u; s < slices; ++s) sum += pf[s * per + e];
        residual[f * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 2u + e] = sum;
    }
}
/* The sliced mix's kernel for heads of 128 or 256, codes of 4 or 8 bits and `Q` queries a block (4 or 8); none for any other. */
static inline const void* nvidia_cuda12__zzprivate_tq_slice_kernel(uint64_t head_dimension, uint64_t d, uint64_t Q) {
    if (head_dimension == 128u && Q == 4u) return d == 4u ? (const void*)nvidia_cuda12__zzprivate_mix_tq_slice_128_4_q4 : (const void*)nvidia_cuda12__zzprivate_mix_tq_slice_128_8_q4;
    if (head_dimension == 128u) return d == 4u ? (const void*)nvidia_cuda12__zzprivate_mix_tq_slice_128_4_q8 : (const void*)nvidia_cuda12__zzprivate_mix_tq_slice_128_8_q8;
    if (head_dimension == 256u && Q == 4u) return d == 4u ? (const void*)nvidia_cuda12__zzprivate_mix_tq_slice_256_4_q4 : (const void*)nvidia_cuda12__zzprivate_mix_tq_slice_256_8_q4;
    if (head_dimension == 256u) return d == 4u ? (const void*)nvidia_cuda12__zzprivate_mix_tq_slice_256_4_q8 : (const void*)nvidia_cuda12__zzprivate_mix_tq_slice_256_8_q8;
    return 0;
}
/* A tier's slices a head — a function of its length and the model's heads alone, so a prompt's rows and a decoded row cut
 * it alike: as many as fill the card with a decoded row's blocks of the sliced mix (asked of the card once a kernel), at
 * most a slice `head_dim` positions long — the mix leaves a slice's sums in it — and at most `head_dim / 2` of them, whose
 * two numbers each the weights keep in the residual's sums; fewer than two, and the one-block passes run. */
static inline uint64_t nvidia_cuda12__zzprivate_tq_slices(uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d) {
    const void* kernel = nvidia_cuda12__zzprivate_tq_slice_kernel(head_dimension, d, NVIDIA_CUDA12__ZZPRIVATE_SLICE_Q);
    if (kernel == 0 || (d != 4u && d != 8u)) return 1u;
    static int resident[2][2];
    int* held = &resident[head_dimension == 256u ? 1 : 0][d == 8u ? 1 : 0];
    if (*held == 0) {
        int dev = 0, sms = 0, blocks = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess
         && cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, (int)(NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP), 0)
                == cudaSuccess)
            *held = sms * blocks > 0 ? sms * blocks : 1;
        else *held = 1;
    }
    const uint64_t one = key_value_heads * ((query_heads / key_value_heads + NVIDIA_CUDA12__ZZPRIVATE_SLICE_Q - 1u) / NVIDIA_CUDA12__ZZPRIVATE_SLICE_Q);
    uint64_t slices = ((uint64_t)*held + one - 1u) / one;
    if (slices > length / head_dimension) slices = length / head_dimension;
    if (slices > head_dimension / 2u) slices = head_dimension / 2u;
    return slices < 2u ? 1u : slices;
}
/* The weights' three launches after the scores, over `heads` = rows × query heads. */
static void nvidia_cuda12__zzprivate_tq_slice_weights(float* scores, float* residual, uint64_t heads, uint64_t head_dimension, uint64_t length, uint64_t slices) {
    const uint64_t want = heads * slices;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u, totals = (uint32_t)((heads + 255u) / 256u);
    void* args[] = { &scores, &residual, &heads, &head_dimension, &length, &slices };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof heads, sizeof head_dimension, sizeof length, sizeof slices };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_tq_slice_top, "nvidia_cuda12__zzprivate_tq_slice_top", blocks, 256u, args, sizes, 6u);
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_tq_slice_exp, "nvidia_cuda12__zzprivate_tq_slice_exp", blocks, 256u, args, sizes, 6u);
    void* targs[] = { &residual, &heads, &head_dimension, &slices };
    const size_t tsizes[] = { sizeof residual, sizeof heads, sizeof head_dimension, sizeof slices };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_tq_slice_total, "nvidia_cuda12__zzprivate_tq_slice_total", totals, 256u, targs, tsizes, 4u);
}
/* The mix's two launches, over `rows` rows of `q_heads` queries. */
static void nvidia_cuda12__zzprivate_tq_slice_mix(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales, uint64_t query_heads,
                                                 uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d, uint64_t rows, uint64_t slices) {
    /* a decoded row's group of 4 or fewer queries 4 a block, the registers of 8 left free; each query's sum the same either way.
     * `MEASURED` (precision, the bench as above): 24 heads over 8 at 90,000 positions, the mix 816 µs → 589; Inkling 2 after
     * 20,035 positions 45.95 → 46.67 tokens/s, its answer the same bytes (measurements/2026-11-27_tiered_decode_precision.md) */
    const uint64_t Q = rows * (query_heads / key_value_heads) <= 4u ? 4u : NVIDIA_CUDA12__ZZPRIVATE_SLICE_Q;
    const uint64_t q_tiles = (rows * (query_heads / key_value_heads) + Q - 1u) / Q;
    const uint64_t want = key_value_heads * q_tiles * slices;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    float* pw = (float*)scores;                                                /* the weights are the pass's once it has read them */
    void* args[] = { &pw, &codes, &scales, &query_heads, &key_value_heads, &length, &rows, &slices };
    const size_t sizes[] = { sizeof pw, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof length, sizeof rows, sizeof slices };
    nn__silicon__launch(nvidia_cuda12__zzprivate_tq_slice_kernel(head_dimension, d, Q), "nvidia_cuda12__zzprivate_mix_tq_slice", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 8u);
    uint64_t heads = rows * query_heads;
    const uint64_t awant = (heads * head_dimension + 255u) / 256u;
    const uint32_t ablocks = awant < 65535u ? (uint32_t)awant : 65535u;
    void* aargs[] = { &residual, &pw, &heads, &head_dimension, &length, &slices };
    const size_t asizes[] = { sizeof residual, sizeof pw, sizeof heads, sizeof head_dimension, sizeof length, sizeof slices };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_tq_slice_add, "nvidia_cuda12__zzprivate_tq_slice_add", ablocks, 256u, aargs, asizes, 6u);
}

/* 4 or 8 bits, whole slices of 64 of a head's columns, whole groups, `q` on 16 bytes and the codes on 8; anything else is nn's. */
static inline bool nvidia_cuda12__zzprivate_tq_fits(const void* query, const void* codes, uint64_t query_heads, uint64_t key_value_heads,
                                                    uint64_t head_dimension, uint64_t length, uint64_t d) {
    return length != 0u && (d == 4u || d == 8u) && key_value_heads != 0u && query_heads % key_value_heads == 0u && head_dimension != 0u && head_dimension % 64u == 0u
        && ((uint64_t)(uintptr_t)query) % 16u == 0u && ((uint64_t)(uintptr_t)codes) % 8u == 0u;
}
static void nn_nvidia_cuda12__vector__attention_weights_tq(float* scores, float* residual, const uint16_t* query, const uint8_t* codes, const uint16_t* scales,
                                                         uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint64_t d) {
    if (!nvidia_cuda12__zzprivate_tq_fits(query, codes, query_heads, key_value_heads, head_dimension, length, d)) {
        nn_base__vector__attention_weights_tq(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d);
        return;
    }
    const uint64_t items = key_value_heads * ((query_heads / key_value_heads + 15u) / 16u) * ((length + 63u) / 64u);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    uint64_t one = 1u;
    void* args[] = { &scores, &query, &codes, &scales, &query_heads, &key_value_heads, &head_dimension, &length, &d, &one };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension,
                             sizeof length, sizeof d, sizeof one };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_weights_tq, "nvidia_cuda12__zzprivate_weights_tq", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 10u);
    const uint64_t slices = nvidia_cuda12__zzprivate_tq_slices(query_heads, key_value_heads, head_dimension, length, d);
    if (slices > 1u) {
        nvidia_cuda12__zzprivate_tq_slice_weights(scores, residual, query_heads, head_dimension, length, slices);
        return;
    }
    const uint32_t heads = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* wargs[] = { &scores, &residual, &query_heads, &head_dimension, &length };
    const size_t wsizes[] = { sizeof scores, sizeof residual, sizeof query_heads, sizeof head_dimension, sizeof length };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_weights, "nvidia_cuda12__zzprivate_residual_weights", heads, 256u,
                        wargs, wsizes, 5u);
}
static void nn_nvidia_cuda12__vector__attention_residual_mix_tq(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                              uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                              uint64_t d) {
    if (!nvidia_cuda12__zzprivate_tq_fits(residual, codes, query_heads, key_value_heads, head_dimension, length, d) || head_dimension % NVIDIA_CUDA12__ZZPACKAGE_WARP != 0u) {
        nn_base__vector__attention_residual_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d);
        return;
    }
    const uint64_t slices = nvidia_cuda12__zzprivate_tq_slices(query_heads, key_value_heads, head_dimension, length, d);
    if (slices > 1u) {
        nvidia_cuda12__zzprivate_tq_slice_mix(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d, 1u, slices);
        return;
    }
    const uint64_t items = query_heads * (head_dimension / NVIDIA_CUDA12__ZZPACKAGE_WARP);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &residual, &scores, &codes, &scales, &query_heads, &key_value_heads, &head_dimension, &length, &d };
    const size_t sizes[] = { sizeof residual, sizeof scores, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension,
                             sizeof length, sizeof d };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_mix_tq, "nvidia_cuda12__zzprivate_mix_tq", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 9u);
}

/* ⭐ …AND OVER A PROMPT'S ROWS — every row the whole tier: the scores over all the rows' queries at once, each row's heads' second
 *   half, and the mix 8 queries a warp; a row's weights and residual are the one-row doors' above. */
static void nn_nvidia_cuda12__matrix__attention_weights_tq(float* scores, float* residual, const uint16_t* query, const uint8_t* codes,
                                                              const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                              uint64_t head_dimension, uint64_t length, uint64_t d, uint64_t rows) {
    if (rows == 0u || !nvidia_cuda12__zzprivate_tq_fits(query, codes, query_heads, key_value_heads, head_dimension, length, d)) {
        nn_base__matrix__attention_weights_tq(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows);
        return;
    }
    const uint64_t items = key_value_heads * ((rows * (query_heads / key_value_heads) + 15u) / 16u) * ((length + 63u) / 64u);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &scores, &query, &codes, &scales, &query_heads, &key_value_heads, &head_dimension, &length, &d, &rows };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension,
                             sizeof length, sizeof d, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_weights_tq, "nvidia_cuda12__zzprivate_weights_tq", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 10u);
    const uint64_t slices = nvidia_cuda12__zzprivate_tq_slices(query_heads, key_value_heads, head_dimension, length, d);
    if (slices > 1u) {
        nvidia_cuda12__zzprivate_tq_slice_weights(scores, residual, rows * query_heads, head_dimension, length, slices);
        return;
    }
    uint64_t grow = 0u;
    const uint32_t heads = rows * query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)(rows * query_heads) : NN__KERNELS__BLOCKS_MAX;
    void* wargs[] = { &scores, &residual, &query_heads, &head_dimension, &length, &rows, &grow };
    const size_t wsizes[] = { sizeof scores, sizeof residual, sizeof query_heads, sizeof head_dimension, sizeof length, sizeof rows, sizeof grow };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_residual_weights_rows, "nvidia_cuda12__zzprivate_residual_weights_rows", heads,
                        256u, wargs, wsizes, 7u);
}
static void nn_nvidia_cuda12__matrix__attention_residual_mix_tq(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                                   uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                   uint64_t d, uint64_t rows) {
    if (rows == 0u || !nvidia_cuda12__zzprivate_tq_fits(residual, codes, query_heads, key_value_heads, head_dimension, length, d)
     || head_dimension % NVIDIA_CUDA12__ZZPACKAGE_WARP != 0u) {
        nn_base__matrix__attention_residual_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows);
        return;
    }
    const uint64_t slices = nvidia_cuda12__zzprivate_tq_slices(query_heads, key_value_heads, head_dimension, length, d);
    if (slices > 1u) {
        nvidia_cuda12__zzprivate_tq_slice_mix(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows, slices);
        return;
    }
    const uint64_t Q = NVIDIA_CUDA12__ZZPRIVATE_MIX_Q;
    const uint64_t items = key_value_heads * ((rows * (query_heads / key_value_heads) + Q - 1u) / Q) * (head_dimension / NVIDIA_CUDA12__ZZPACKAGE_WARP);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &residual, &scores, &codes, &scales, &query_heads, &key_value_heads, &head_dimension, &length, &d, &rows };
    const size_t sizes[] = { sizeof residual, sizeof scores, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension,
                             sizeof length, sizeof d, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_mix_tq_rows, "nvidia_cuda12__zzprivate_mix_tq_rows", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 10u);
}

/* ── ⭐ ATTENTION OVER A SET ───────────────────────────────────────────────────────────────────────────────────────────
 * nn's `nn__matrix__attention_set` (`nn/gpu/kernels/kernels.cuh`): every row's head `e` attends every row's, unmasked —
 * `o[r][e] = Σ_t softmax_t(q_r · k_t / √d) · v_t` over a vision tower's patches, q, k and v side by side in a row of `qkv`.
 * nn's body keeps a softmax a lane over its share of the keys and folds the lanes; here a WARP takes 16 queries of a head
 * and walks every key 16 at a time on the tensor cores, each row's largest score and sum carried along: the scores through
 * `mma.sync` over the head's columns 16 at a time (zeros past its width), then the 16 keys' weights, rounded to halves,
 * times their values, 8 columns a product. The operands are read from where they lie, as the causal scores' are, and the
 * warps of a block take neighbouring queries of one head, so they read the same keys. The weights' sum is in floats and
 * their products with the values in halves — a row's output within the bench's tolerance of nn's, not its bits. */
#define NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS 8u      /* the head's columns in slices of 16: 128 at most */
#define NVIDIA_CUDA12__ZZPRIVATE_SET_TILES 16u     /* …and in products of 8 */

/* Two halves at `at` as one register, or zeros. */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_pair(const uint16_t* at, bool valid) {
    return valid ? *(const uint32_t*)(const void*)at : 0u;
}
/* Two floats rounded to halves, the first low — a product's operand. */
static __device__ __forceinline__ uint32_t nvidia_cuda12__zzprivate_halves(float lo, float hi) {
    return (uint32_t)__half_as_ushort(__float2half_rn(lo)) | ((uint32_t)__half_as_ushort(__float2half_rn(hi)) << 16);
}

static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_set(uint16_t* out, const uint16_t* qkv, uint64_t rows,
                                                                                        uint64_t heads, uint64_t head_dimension, unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP, g = lane / 4u, t = lane % 4u;
    const uint64_t H = heads * head_dimension, stride = 3u * H, q_tiles = (rows + 15u) / 16u, items = heads * q_tiles;
    const uint32_t steps = (uint32_t)((head_dimension + 15u) / 16u), tiles = (uint32_t)(head_dimension / 8u);
    const float scale = 1.4426950408889634f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);    /* log2(e) / √d */
    for (uint64_t it = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP;
         it < items; it += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t e = it / q_tiles, ra = (it % q_tiles) * 16u + g, rb = ra + 8u;
        const uint16_t* qh = qkv + e * head_dimension;              /* row r's query head at `qh + r · stride`, its key and value */
        const uint16_t* kh = qh + H;                          /* heads H and 2H further */
        const uint16_t* vh = qh + 2u * H;
        uint32_t a[NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS][4];
#pragma unroll
        for (uint32_t s = 0u; s < NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS; ++s) {
            const uint64_t c0 = 16u * s + 2u * t, c1 = c0 + 8u;
            a[s][0] = nvidia_cuda12__zzprivate_pair(qh + ra * stride + c0, ra < rows && c0 < head_dimension);
            a[s][1] = nvidia_cuda12__zzprivate_pair(qh + rb * stride + c0, rb < rows && c0 < head_dimension);
            a[s][2] = nvidia_cuda12__zzprivate_pair(qh + ra * stride + c1, ra < rows && c1 < head_dimension);
            a[s][3] = nvidia_cuda12__zzprivate_pair(qh + rb * stride + c1, rb < rows && c1 < head_dimension);
        }
        float acc[NVIDIA_CUDA12__ZZPRIVATE_SET_TILES][4];
#pragma unroll
        for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        float top[2] = { -NN__KERNELS__INFINITY, -NN__KERNELS__INFINITY }, sum[2] = { 0.0f, 0.0f };   /* rows g, g + 8 */
        for (uint64_t k0 = 0u; k0 < rows; k0 += 16u) {
            /* ① the scores of 16 keys, two products of 8: lane `4g + t` holds keys `2t, 2t + 1` of each, rows g and g + 8 */
            float sc[2][4];
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n) {
                sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
                const uint64_t key = k0 + 8u * n + g;
                const uint16_t* kr = kh + key * stride;
#pragma unroll
                for (uint32_t s = 0u; s < NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS; ++s) {
                    if (s < steps) {
                        const uint64_t c0 = 16u * s + 2u * t, c1 = c0 + 8u;
                        nvidia_cuda12__zzpackage_mma(sc[n], a[s][0], a[s][1], a[s][2], a[s][3],
                                                     nvidia_cuda12__zzprivate_pair(kr + c0, key < rows && c0 < head_dimension),
                                                     nvidia_cuda12__zzprivate_pair(kr + c1, key < rows && c1 < head_dimension));
                    }
                }
            }
            /* ② each row's largest so far, overflowed the four lanes that hold it; what came before scaled down to it */
            float best[2] = { top[0], top[1] };
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n)
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const uint64_t key = k0 + 8u * n + 2u * t + (c & 1u);
                    sc[n][c] = key < rows ? sc[n][c] * scale : -NN__KERNELS__INFINITY;
                    best[c >> 1] = fmaxf(best[c >> 1], sc[n][c]);
                }
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                best[h] = fmaxf(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 1));
                best[h] = fmaxf(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 2));
            }
            const float keep0 = exp2f(top[0] - best[0]), keep1 = exp2f(top[1] - best[1]);
            top[0] = best[0];
            top[1] = best[1];
            sum[0] *= keep0;
            sum[1] *= keep1;
#pragma unroll
            for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
                acc[j][0] *= keep0; acc[j][1] *= keep0; acc[j][2] *= keep1; acc[j][3] *= keep1;
            }
            float w[2][4];
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n)
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    w[n][c] = exp2f(sc[n][c] - top[c >> 1]);
                    sum[c >> 1] += w[n][c];
                }
            /* ③ the weights as a product's A — the scores' layout is A's, keys `2t` and `2t + 8` — times the values' 8
             *   columns a product: lane `4g + t` reads column `8j + g` of keys `2t, 2t + 1` and `2t + 8, 2t + 9` */
            const uint32_t p0 = nvidia_cuda12__zzprivate_halves(w[0][0], w[0][1]), p1 = nvidia_cuda12__zzprivate_halves(w[0][2], w[0][3]);
            const uint32_t p2 = nvidia_cuda12__zzprivate_halves(w[1][0], w[1][1]), p3 = nvidia_cuda12__zzprivate_halves(w[1][2], w[1][3]);
            const uint64_t ka = k0 + 2u * t, kb = ka + 8u;
#pragma unroll
            for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
                if (j < tiles) {
                    const uint16_t* vc = vh + 8u * j + g;
                    const uint32_t b0 = (uint32_t)(ka < rows ? vc[ka * stride] : 0u) | ((uint32_t)(ka + 1u < rows ? vc[(ka + 1u) * stride] : 0u) << 16);
                    const uint32_t b1 = (uint32_t)(kb < rows ? vc[kb * stride] : 0u) | ((uint32_t)(kb + 1u < rows ? vc[(kb + 1u) * stride] : 0u) << 16);
                    nvidia_cuda12__zzpackage_mma(acc[j], p0, p1, p2, p3, b0, b1);
                }
            }
        }
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 1);
            sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 2);
        }
#pragma unroll
        for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
            if (j < tiles) {
                const uint64_t d = e * head_dimension + 8u * j + 2u * t;
                if (ra < rows) {
                    out[ra * H + d] = nn_base__half__from_float(acc[j][0] / sum[0], overflowed);
                    out[ra * H + d + 1u] = nn_base__half__from_float(acc[j][1] / sum[0], overflowed);
                }
                if (rb < rows) {
                    out[rb * H + d] = nn_base__half__from_float(acc[j][2] / sum[1], overflowed);
                    out[rb * H + d + 1u] = nn_base__half__from_float(acc[j][3] / sum[1], overflowed);
                }
            }
        }
    }
}

/* What it takes: a head of whole products of 8 columns, 128 at most, and `qkv` on four bytes (its pairs' loads). */
static void nn_nvidia_cuda12__matrix__attention_set(uint16_t* out, const uint16_t* qkv, uint64_t rows, uint64_t heads, uint64_t head_dimension,
                                                  unsigned int* overflowed) {
    if (rows == 0u || heads == 0u || head_dimension == 0u || head_dimension % 8u != 0u || head_dimension > 16u * NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS
     || ((uint64_t)(uintptr_t)qkv) % 4u != 0u || ((uint64_t)(uintptr_t)out) % 2u != 0u) {
        nn_base__matrix__attention_set(out, qkv, rows, heads, head_dimension, overflowed);
        return;
    }
    const uint64_t items = heads * ((rows + 15u) / 16u);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &qkv, &rows, &heads, &head_dimension, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof qkv, sizeof rows, sizeof heads, sizeof head_dimension, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_set, "nvidia_cuda12__zzprivate_set", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 6u);
}

/* ── ⭐ ATTENTION WITH A KEY LIMIT A ROW ───────────────────────────────────────────────────────────────────────────────
 * nn's `nn__matrix__attention_limits`: query row r attends the key rows `0 .. limits[r]` — a diffusion transformer's sequence, its
 * prompt causal, a reference picture's rows their whole block, the generated picture's every row; and a later step's
 * picture rows alone against the prompt's keys kept from the first. The set's warp above, with q, k and v apart, each on
 * its own stride: a warp's 16 queries walk the keys 16 at a time up to the largest of their limits, and a key past a
 * row's own limit scores as no key for that row. A row's arithmetic is the same whichever rows share its warp — its
 * scores and its products are its own, every warp's tiles start at key 0, and a tile past its limit leaves its largest,
 * its sum and its values as they were — so a later step's rows alone answer what they answer among every row. A row whose
 * limit is 0 answers zeros, as nn's. `MEASURED` (precision, an RTX 5060 Ti; a block's attention of Qwen-Image 2.1 at
 * 1024²: 4,123 rows, 27 of them causal, 24 heads of 128, q, k and v planes of their own): 0.031 s, where nn's took 2.28 s;
 * 2.6e-4 of the largest from nn's, and a later step's 4,096 rows alone the whole run's to the bit. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_limits(uint16_t* out, const uint16_t* q, const uint16_t* k,
                                                                                           const uint16_t* vector, const uint32_t* limits,
                                                                                           uint64_t rows, uint64_t heads, uint64_t head_dimension,
                                                                                           uint64_t q_stride, uint64_t kv_stride,
                                                                                           unsigned int* overflowed) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP, g = lane / 4u, t = lane % 4u;
    const uint64_t H = heads * head_dimension, q_tiles = (rows + 15u) / 16u, items = heads * q_tiles;
    const uint32_t steps = (uint32_t)((head_dimension + 15u) / 16u), tiles = (uint32_t)(head_dimension / 8u);
    const float scale = 1.4426950408889634f / nn__silicon__sqrtf((float)(uint32_t)head_dimension);    /* log2(e) / √d */
    for (uint64_t it = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP;
         it < items; it += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t e = it / q_tiles, ra = (it % q_tiles) * 16u + g, rb = ra + 8u;
        const uint16_t* qh = q + e * head_dimension;                /* row r's query head at `qh + r · q_stride`, key and value */
        const uint16_t* kh = k + e * head_dimension;                /* rows `kv_stride` apart */
        const uint16_t* vh = vector + e * head_dimension;
        const uint32_t la = ra < rows ? limits[ra] : 0u, lb = rb < rows ? limits[rb] : 0u;   /* rows g and g + 8's */
        uint32_t most = la > lb ? la : lb;                    /* the warp's largest, the same in every lane */
        most = max(most, __shfl_xor_sync(0xFFFFFFFFu, most, 4));
        most = max(most, __shfl_xor_sync(0xFFFFFFFFu, most, 8));
        most = max(most, __shfl_xor_sync(0xFFFFFFFFu, most, 16));
        uint32_t a[NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS][4];
#pragma unroll
        for (uint32_t s = 0u; s < NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS; ++s) {
            const uint64_t c0 = 16u * s + 2u * t, c1 = c0 + 8u;
            a[s][0] = nvidia_cuda12__zzprivate_pair(qh + ra * q_stride + c0, ra < rows && c0 < head_dimension);
            a[s][1] = nvidia_cuda12__zzprivate_pair(qh + rb * q_stride + c0, rb < rows && c0 < head_dimension);
            a[s][2] = nvidia_cuda12__zzprivate_pair(qh + ra * q_stride + c1, ra < rows && c1 < head_dimension);
            a[s][3] = nvidia_cuda12__zzprivate_pair(qh + rb * q_stride + c1, rb < rows && c1 < head_dimension);
        }
        float acc[NVIDIA_CUDA12__ZZPRIVATE_SET_TILES][4];
#pragma unroll
        for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        float top[2] = { -NN__KERNELS__INFINITY, -NN__KERNELS__INFINITY }, sum[2] = { 0.0f, 0.0f };   /* rows g, g + 8 */
        for (uint64_t k0 = 0u; k0 < most; k0 += 16u) {
            /* ① the scores of 16 keys, two products of 8: lane `4g + t` holds keys `2t, 2t + 1` of each, rows g and g + 8 */
            float sc[2][4];
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n) {
                sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
                const uint64_t key = k0 + 8u * n + g;
                const uint16_t* kr = kh + key * kv_stride;
#pragma unroll
                for (uint32_t s = 0u; s < NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS; ++s) {
                    if (s < steps) {
                        const uint64_t c0 = 16u * s + 2u * t, c1 = c0 + 8u;
                        nvidia_cuda12__zzpackage_mma(sc[n], a[s][0], a[s][1], a[s][2], a[s][3],
                                                     nvidia_cuda12__zzprivate_pair(kr + c0, key < most && c0 < head_dimension),
                                                     nvidia_cuda12__zzprivate_pair(kr + c1, key < most && c1 < head_dimension));
                    }
                }
            }
            /* ② each row's largest so far, overflowed the four lanes that hold it, its keys past its limit none; what came
             *   before scaled down to it — from 0 while a row has seen no key, so its sums stay zeros */
            float best[2] = { top[0], top[1] };
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n)
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const uint64_t key = k0 + 8u * n + 2u * t + (c & 1u);
                    sc[n][c] = key < (c < 2u ? la : lb) ? sc[n][c] * scale : -NN__KERNELS__INFINITY;
                    best[c >> 1] = fmaxf(best[c >> 1], sc[n][c]);
                }
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                best[h] = fmaxf(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 1));
                best[h] = fmaxf(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 2));
            }
            const float ref0 = best[0] > -NN__KERNELS__INFINITY ? best[0] : 0.0f;
            const float ref1 = best[1] > -NN__KERNELS__INFINITY ? best[1] : 0.0f;
            const float keep0 = exp2f(top[0] - ref0), keep1 = exp2f(top[1] - ref1);
            top[0] = best[0];
            top[1] = best[1];
            sum[0] *= keep0;
            sum[1] *= keep1;
#pragma unroll
            for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
                acc[j][0] *= keep0; acc[j][1] *= keep0; acc[j][2] *= keep1; acc[j][3] *= keep1;
            }
            float w[2][4];
#pragma unroll
            for (uint32_t n = 0u; n < 2u; ++n)
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    w[n][c] = exp2f(sc[n][c] - (c < 2u ? ref0 : ref1));
                    sum[c >> 1] += w[n][c];
                }
            /* ③ the weights as a product's A, times the values' 8 columns a product, as the set's */
            const uint32_t p0 = nvidia_cuda12__zzprivate_halves(w[0][0], w[0][1]), p1 = nvidia_cuda12__zzprivate_halves(w[0][2], w[0][3]);
            const uint32_t p2 = nvidia_cuda12__zzprivate_halves(w[1][0], w[1][1]), p3 = nvidia_cuda12__zzprivate_halves(w[1][2], w[1][3]);
            const uint64_t ka = k0 + 2u * t, kb = ka + 8u;
#pragma unroll
            for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
                if (j < tiles) {
                    const uint16_t* vc = vh + 8u * j + g;
                    const uint32_t b0 = (uint32_t)(ka < most ? vc[ka * kv_stride] : 0u) | ((uint32_t)(ka + 1u < most ? vc[(ka + 1u) * kv_stride] : 0u) << 16);
                    const uint32_t b1 = (uint32_t)(kb < most ? vc[kb * kv_stride] : 0u) | ((uint32_t)(kb + 1u < most ? vc[(kb + 1u) * kv_stride] : 0u) << 16);
                    nvidia_cuda12__zzpackage_mma(acc[j], p0, p1, p2, p3, b0, b1);
                }
            }
        }
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 1);
            sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 2);
        }
#pragma unroll
        for (uint32_t j = 0u; j < NVIDIA_CUDA12__ZZPRIVATE_SET_TILES; ++j) {
            if (j < tiles) {
                const uint64_t d = e * head_dimension + 8u * j + 2u * t;
                if (ra < rows) {
                    out[ra * H + d] = sum[0] > 0.0f ? nn_base__half__from_float(acc[j][0] / sum[0], overflowed) : 0u;
                    out[ra * H + d + 1u] = sum[0] > 0.0f ? nn_base__half__from_float(acc[j][1] / sum[0], overflowed) : 0u;
                }
                if (rb < rows) {
                    out[rb * H + d] = sum[1] > 0.0f ? nn_base__half__from_float(acc[j][2] / sum[1], overflowed) : 0u;
                    out[rb * H + d + 1u] = sum[1] > 0.0f ? nn_base__half__from_float(acc[j][3] / sum[1], overflowed) : 0u;
                }
            }
        }
    }
}

/* What it takes: a head of whole products of 8 columns, 128 at most; q, k and v on four bytes and their strides even
 * (their pairs' loads). */
static void nn_nvidia_cuda12__matrix__attention_limits(uint16_t* out, const uint16_t* query, const uint16_t* keys, const uint16_t* values,
                                                     const uint32_t* limits, uint64_t rows, uint64_t heads, uint64_t head_dimension,
                                                     uint64_t q_stride, uint64_t kv_stride, unsigned int* overflowed) {
    if (rows == 0u || heads == 0u || head_dimension == 0u || head_dimension % 8u != 0u || head_dimension > 16u * NVIDIA_CUDA12__ZZPRIVATE_SET_STEPS
     || ((uint64_t)(uintptr_t)query) % 4u != 0u || ((uint64_t)(uintptr_t)keys) % 4u != 0u || ((uint64_t)(uintptr_t)values) % 4u != 0u
     || q_stride % 2u != 0u || kv_stride % 2u != 0u || ((uint64_t)(uintptr_t)out) % 2u != 0u) {
        nn_base__matrix__attention_limits(out, query, keys, values, limits, rows, heads, head_dimension, q_stride, kv_stride, overflowed);
        return;
    }
    const uint64_t items = heads * ((rows + 15u) / 16u);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &query, &keys, &values, &limits, &rows, &heads, &head_dimension, &q_stride, &kv_stride, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof query, sizeof keys, sizeof values, sizeof limits, sizeof rows, sizeof heads, sizeof head_dimension,
                             sizeof q_stride, sizeof kv_stride, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_limits, "nvidia_cuda12__zzprivate_limits", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 11u);
}

/* ── ⭐ A LATENT'S ATTENTION — GLM's AND DEEPSEEK'S, ONE KV HEAD OF 512 READ BY MANY QUERY HEADS ───────────────────────── */

/* ⭐ THE GROUPED SCORES IN TILES — nn's `scores_grouped` and `scores_grouped_rows` where a kv head's queries are many: its
 *   work is the GEMM it is, its rows the group's query heads, its columns the key positions, summed over the head's width —
 *   64 heads by 64 positions a block, the width 64 columns at a time staged in shared memory, a lane 4 heads by 4 positions
 *   16 apart. Each dot is nn's: one chain of `dot2` over the width's pairs in order, then the scale — ⛔ not the tensor
 *   cores, whose sums are in their own order — so the scores are nn's generic kernel's to the bit, and the keys are read
 *   once for every head of the group, where nn's lanes read them a group of eight positions at a time. Row `u` of the rows
 *   form is the one-row form at its own length. */
#define NVIDIA_CUDA12__ZZPRIVATE_LT_KT 64u
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_scores_tile(float* p, const uint16_t* q, const uint16_t* k,
                                                                                    uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                                                                                    uint64_t length, uint64_t g, uint64_t mi, uint64_t ni,
                                                                                    uint32_t (*qs)[NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u],
                                                                                    uint32_t (*ks)[NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u]) {
    const uint32_t t = (uint32_t)nn__silicon__lane(), n = (uint32_t)nn__silicon__lanes();
    const uint32_t tr = (t / 16u) * 4u, tp = t % 16u;
    const uint64_t group = q_heads / kv_heads, krow = kv_heads * head_dim, m0 = mi * 64u, n0 = ni * 64u;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dim);
    float sum[4][4];
#pragma unroll
    for (uint32_t a = 0u; a < 4u; ++a)
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) sum[a][c] = 0.0f;
    for (uint64_t k0 = 0u; k0 < head_dim; k0 += NVIDIA_CUDA12__ZZPRIVATE_LT_KT) {
        /* a slice: 64 query heads and 64 keys, eight halves an item, two items a lane */
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t i = t + n * s, r = i / 8u, c = (i % 8u) * 4u;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u), kv = make_uint4(0u, 0u, 0u, 0u);
            const uint64_t m = m0 + r, pos = n0 + r;
            if (m < group) qv = *(const uint4*)(const void*)(q + (g * group + m) * head_dim + k0 + 2u * c);
            if (pos < length) kv = *(const uint4*)(const void*)(k + pos * krow + g * head_dim + k0 + 2u * c);
            qs[r][c] = qv.x; qs[r][c + 1u] = qv.y; qs[r][c + 2u] = qv.z; qs[r][c + 3u] = qv.w;
            ks[r][c] = kv.x; ks[r][c + 1u] = kv.y; ks[r][c + 2u] = kv.z; ks[r][c + 3u] = kv.w;
        }
        __syncthreads();
#pragma unroll 4
        for (uint32_t c = 0u; c < NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u; ++c) {
            uint32_t qv[4], kv[4];
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) qv[a] = qs[tr + a][c];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) kv[j] = ks[tp + 16u * j][c];
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a)
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) sum[a][j] = nn__silicon__dot2(qv[a], kv[j], sum[a][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t a = 0u; a < 4u; ++a) {
        const uint64_t m = m0 + tr + a;
        if (m >= group) continue;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint64_t pos = n0 + tp + 16u * j;
            if (pos < length) p[(g * group + m) * length + pos] = sum[a][j] * scale;
        }
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_latent_scores(float* scores, const uint16_t* query, const uint16_t* key,
                                                                                     uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                                     uint64_t length) {
    __shared__ uint32_t qs[64][NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u];
    __shared__ uint32_t ks[64][NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u];
    const uint64_t mt = (query_heads / key_value_heads + 63u) / 64u, nt = (length + 63u) / 64u;
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * mt * nt; b += nn__silicon__blocks())
        nvidia_cuda12__zzprivate_scores_tile(scores, query, key, query_heads, key_value_heads, head_dimension, length, b / (mt * nt), (b / nt) % mt, b % nt, qs, ks);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_latent_scores_rows(float* scores, uint64_t p_row, const uint16_t* query,
                                                                                          uint64_t q_row, const uint16_t* key, uint64_t k_row,
                                                                                          const uint32_t* lens, uint64_t query_heads,
                                                                                          uint64_t key_value_heads, uint64_t head_dimension, uint64_t most,
                                                                                          uint64_t rows) {
    __shared__ uint32_t qs[64][NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u];
    __shared__ uint32_t ks[64][NVIDIA_CUDA12__ZZPRIVATE_LT_KT / 2u + 1u];
    const uint64_t mt = (query_heads / key_value_heads + 63u) / 64u, nt = (most + 63u) / 64u, per = key_value_heads * mt * nt;
    for (uint64_t b = nn__silicon__block(); b < rows * per; b += nn__silicon__blocks()) {
        const uint64_t u = b / per, rest = b - u * per, length = (uint64_t)lens[u];
        const uint64_t ni = rest % nt;
        if (ni * 64u >= length) continue;                                    /* the block's alike: the row's keys end before it */
        nvidia_cuda12__zzprivate_scores_tile(scores + u * p_row, query + u * q_row, key + u * k_row, query_heads, key_value_heads, head_dimension, length,
                                                    rest / (mt * nt), (rest / nt) % mt, ni, qs, ks);
    }
}
/* Whether the tile takes the scores: at least 32 query heads a kv head, the width whole slices of 64, every query and key
 * row on sixteen bytes. A query alone takes it at any length: `MEASURED` (test/src_gemv_27b_bench.cpp, BENCH_ATTENTION_ONLY,
 * the RTX 5060 Ti, GLM's 64 heads on a latent of 512) 23.8 us against nn's 99.0 at 37 keys, 24.3 against 100.1 at 640, 25.0
 * against 116.0 at 2,048, the launch and its wait included. */
static inline bool nvidia_cuda12__zzprivate_latent_scores_fit(const uint16_t* query, const uint16_t* key, uint64_t query_heads, uint64_t key_value_heads,
                                                             uint64_t head_dimension) {
    return key_value_heads != 0u && query_heads % key_value_heads == 0u && query_heads / key_value_heads >= 32u && head_dimension != 0u && head_dimension % 64u == 0u
        && ((uint64_t)(uintptr_t)query) % 16u == 0u && ((uint64_t)(uintptr_t)key) % 16u == 0u;
}
/* ⭐ A SMALL GROUP'S SCORES — a kv head's few query heads (Inkling 2's 24 over 8 kv heads of 128, a group of 3; its
 *   relative bias, 24 over one of 16) — which the latent kernel above, a warp 32 query heads, does not fit. nn's body
 *   gives an item a (kv head, eight positions, query head) and at a few hundred positions launches one block: `MEASURED`
 *   22 µs a call, 96 calls a token (nsys on the precision's 5060 Ti). Here a warp takes a kv head and `32 / P` positions,
 *   `P` lanes a position, each lane a run of eight halves of the key row read once in sixteen bytes; every query head
 *   of the group is dotted with it on the lane through `nn__silicon__dot2`, the `P` lanes' parts folded by the warp's
 *   shuffles one lane apart, then two, …, and the position's first lane writes. A key row of `8P` halves, `P` 1 to 32; a
 *   row of more is walked 256 halves a lane-step in the same order. The scores' last bits are this kernel's own sum,
 *   the same every call. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_small_group_scores(float* scores, const uint16_t* query, const uint16_t* key,
        uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, uint32_t P) {
    const uint32_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP, lane = (uint32_t)nn__silicon__lane() % W, warps = (uint32_t)nn__silicon__lanes() / W;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension, chunks = head_dimension / 8u;
    const uint32_t per = W / P, seg = lane / P, part = lane % P;
    const uint64_t tiles = (length + per - 1u) / per;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension);
    for (uint64_t task = (uint64_t)nn__silicon__block() * warps + (uint32_t)nn__silicon__lane() / W; task < key_value_heads * tiles;
         task += (uint64_t)nn__silicon__blocks() * warps) {
        const uint64_t g = task / tiles, t = (task % tiles) * per + seg;
        const bool live = t < length;
        const uint4* kr = (const uint4*)(const void*)(key + (live ? t : 0u) * row + g * head_dimension);
        for (uint64_t hg = 0u; hg < group; ++hg) {
            const uint64_t h = g * group + hg;
            const uint4* qr = (const uint4*)(const void*)(query + h * head_dimension);
            float dot = 0.0f;
            for (uint64_t c = part; c < chunks; c += P) {
                const uint4 kv = kr[c], qv = qr[c];
                dot = nn__silicon__dot2(qv.x, kv.x, dot);
                dot = nn__silicon__dot2(qv.y, kv.y, dot);
                dot = nn__silicon__dot2(qv.z, kv.z, dot);
                dot = nn__silicon__dot2(qv.w, kv.w, dot);
            }
            for (uint32_t m = 1u; m < P; m <<= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, (int)m);
            if (live && part == 0u) scores[h * length + t] = dot * scale;
        }
    }
}
/* The lanes a position takes: a key row's runs of eight, up to the warp's 32, a power of two that divides the runs or
 * (past 32) the warp's width; 0 where a row is none of these. */
static inline uint32_t nvidia_cuda12__zzprivate_small_group_lanes(uint64_t head_dimension) {
    if (head_dimension == 0u || head_dimension % 8u != 0u) return 0u;
    const uint64_t chunks = head_dimension / 8u;
    if (chunks >= NVIDIA_CUDA12__ZZPACKAGE_WARP) return chunks % NVIDIA_CUDA12__ZZPACKAGE_WARP == 0u ? NVIDIA_CUDA12__ZZPACKAGE_WARP : 0u;
    return (chunks & (chunks - 1u)) == 0u ? (uint32_t)chunks : 0u;
}
static inline bool nvidia_cuda12__zzprivate_small_group_launch(float* scores, const uint16_t* query, const uint16_t* key, uint64_t query_heads,
                                                               uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    uint32_t P = nvidia_cuda12__zzprivate_small_group_lanes(head_dimension);
    if (P == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || ((uint64_t)(uintptr_t)query) % 16u != 0u
     || ((uint64_t)(uintptr_t)key) % 16u != 0u)
        return false;
    const uint64_t per = NVIDIA_CUDA12__ZZPACKAGE_WARP / P, warps = key_value_heads * ((length + per - 1u) / per), want = (warps + 7u) / 8u;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &query, &key, &query_heads, &key_value_heads, &head_dimension, &length, &P };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof key, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length, sizeof P };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_small_group_scores, "nvidia_cuda12__zzprivate_small_group_scores", blocks,
                        256u, args, sizes, 8u);
    return true;
}
static void nn_nvidia_cuda12__vector__attention_score(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                             uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (length == 0u) return;
    if (!nvidia_cuda12__zzprivate_latent_scores_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        if (!nvidia_cuda12__zzprivate_small_group_launch(scores, query, keys, query_heads, key_value_heads, head_dimension, length))
            nn_base__vector__attention_score(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    const uint64_t tiles = key_value_heads * ((query_heads / key_value_heads + 63u) / 64u) * ((length + 63u) / 64u);
    const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &length };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof length };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_latent_scores, "nvidia_cuda12__zzprivate_latent_scores", blocks, 256u,
                        args, sizes, 7u);
}
static void nn_nvidia_cuda12__matrix__attention_score(float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row,
                                                                  const uint16_t* keys, uint64_t k_row, const uint32_t* lens, uint64_t query_heads,
                                                                  uint64_t key_value_heads, uint64_t head_dimension, uint64_t most, uint64_t rows) {
    if (rows == 0u || most == 0u || q_row % 8u != 0u || k_row % 8u != 0u
        || !nvidia_cuda12__zzprivate_latent_scores_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_base__matrix__attention_score(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, head_dimension, most, rows);
        return;
    }
    const uint64_t tiles = rows * key_value_heads * ((query_heads / key_value_heads + 63u) / 64u) * ((most + 63u) / 64u);
    const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &p_row, &query, &q_row, &keys, &k_row, &lens, &query_heads, &key_value_heads, &head_dimension, &most, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof q_row, sizeof keys, sizeof k_row, sizeof lens, sizeof query_heads,
                             sizeof key_value_heads, sizeof head_dimension, sizeof most, sizeof rows };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_latent_scores_rows, "nvidia_cuda12__zzprivate_latent_scores_rows", blocks,
                        256u, args, sizes, 12u);
}

/* ⭐ THE MIX FOR `rows` QUERIES, EACH OVER VALUES OF ITS OWN — nn's `mix_rows`: a warp 8 of a row's query heads of one kv
 *   head by 32 of the head's columns, a lane a column. Each sum runs over the row's positions in order, the multiply-add
 *   nn's lane makes, so every answer is nn's (and `nn__vector__attention_mix`'s above) to the bit; a value is read once for 8 heads,
 *   and the weights reach the lanes by shuffles from one coalesced read of 32 — where nn's body gives a (row, head) a
 *   block and reads the row's values again for every head. */
#define NVIDIA_CUDA12__ZZPRIVATE_MXR_Q 8u
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_mix_rows(uint16_t* out, uint64_t o_row, const float* scores,
                                                                                            uint64_t p_row, const uint16_t* vector, uint64_t v_row,
                                                                                            const uint32_t* lens, uint64_t query_heads,
                                                                                            uint64_t key_value_heads, uint64_t head_dimension, uint64_t rows,
                                                                                            unsigned int* overflowed) {
    const uint32_t Q = NVIDIA_CUDA12__ZZPRIVATE_MXR_Q, WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % WARP;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    const uint64_t q_tiles = (group + Q - 1u) / Q, e_tiles = head_dimension / WARP, per = key_value_heads * q_tiles * e_tiles;
    for (uint64_t it = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / WARP; it < rows * per;
         it += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t u = it / per, rest = it - u * per, et = rest % e_tiles, qt = (rest / e_tiles) % q_tiles, g = rest / (e_tiles * q_tiles);
        const uint64_t length = (uint64_t)lens[u], e = et * WARP + lane, h0 = g * group + qt * Q;
        const uint32_t qn = (uint32_t)(group - qt * Q < Q ? group - qt * Q : Q);
        const float* pu = scores + u * p_row;
        const uint16_t* vg = vector + u * v_row + g * head_dimension + e;
        float sum[NVIDIA_CUDA12__ZZPRIVATE_MXR_Q];
#pragma unroll
        for (uint32_t q = 0u; q < Q; ++q) sum[q] = 0.0f;
        for (uint64_t t0 = 0u; t0 < length; t0 += WARP) {
            float w[NVIDIA_CUDA12__ZZPRIVATE_MXR_Q];
#pragma unroll
            for (uint32_t q = 0u; q < Q; ++q) w[q] = q < qn && t0 + lane < length ? pu[(h0 + q) * length + t0 + lane] : 0.0f;
            const uint32_t span = (uint32_t)(length - t0 < WARP ? length - t0 : WARP);
            for (uint32_t i = 0u; i < span; ++i) {
                const float vf = nn__silicon__half_to_float(vg[(t0 + i) * row]);
#pragma unroll
                for (uint32_t q = 0u; q < Q; ++q) {
                    const float pt = __shfl_sync(0xFFFFFFFFu, w[q], (int)i);
                    sum[q] += pt * vf;
                }
            }
        }
#pragma unroll
        for (uint32_t q = 0u; q < Q; ++q)
            if (q < qn) out[u * o_row + (h0 + q) * head_dimension + e] = nn_base__half__from_float(sum[q], overflowed);
    }
}
/* Whole groups, a head's columns in whole warps, the weights on 4 bytes; anything else is nn's. */
static void nn_nvidia_cuda12__matrix__attention_mix(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                       uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
                                                       uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    if (rows == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension == 0u || head_dimension % NVIDIA_CUDA12__ZZPACKAGE_WARP != 0u
        || ((uint64_t)(uintptr_t)scores) % 4u != 0u) {
        nn_base__matrix__attention_mix(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, head_dimension, rows, overflowed);
        return;
    }
    const uint64_t items = rows * key_value_heads * ((query_heads / key_value_heads + NVIDIA_CUDA12__ZZPRIVATE_MXR_Q - 1u) / NVIDIA_CUDA12__ZZPRIVATE_MXR_Q)
                         * (head_dimension / NVIDIA_CUDA12__ZZPACKAGE_WARP);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &o_row, &scores, &p_row, &values, &v_row, &lens, &query_heads, &key_value_heads, &head_dimension, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o_row, sizeof scores, sizeof p_row, sizeof values, sizeof v_row, sizeof lens, sizeof query_heads,
                             sizeof key_value_heads, sizeof head_dimension, sizeof rows, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_mix_rows, "nvidia_cuda12__zzprivate_mix_rows", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 12u);
}

/* ⭐ MLA's ABSORB, A WARP 32 OF A HEAD'S COLUMNS OVER 8 ROWS — nn's `absorb` and `absorb_rows`: each column's sum the same
 *   products added in the same order as nn's card body (`Σᵢ W[i][c] · q[i]`, `i` rising, a lane a column), so the two agree
 *   to the bit. nn's gives a block a (row, head) and walks a column's products one load at a time; here a warp takes 32
 *   columns of a head for 8 rows, so every weight it loads serves 8 rows, the rows' queries the same address in every
 *   lane. */
#define NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS 8u
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_absorb_body(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads,
                                                                             uint64_t nope, uint64_t latent, uint64_t stride, float scale,
                                                                             uint64_t rows, unsigned int* overflowed, const uint32_t R) {
    const uint32_t WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t l = (uint32_t)nn__silicon__lane() % WARP;
    const uint64_t groups = latent / WARP, hg_all = heads * groups, items = hg_all * ((rows + R - 1u) / R);
    for (uint64_t x = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / WARP; x < items;
         x += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t hg = x % hg_all, t0 = (x / hg_all) * R, h = hg / groups, c = (hg % groups) * WARP + l;
        const uint16_t* w = weights + h * stride * latent + c;
        const uint16_t* qr[NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS];
        float sum[NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS];
#pragma unroll
        for (uint32_t r = 0u; r < NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS; ++r) {
            const uint64_t t = t0 + r < rows ? t0 + r : rows - 1u;   /* a block's last rows read the last row, unwritten */
            qr[r] = query + t * heads * nope + h * nope;
            sum[r] = 0.0f;
        }
        for (uint64_t i0 = 0u; i0 < nope; i0 += 8u) {
            float wf[8];
#pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) wf[s] = nn__silicon__half_to_float(w[(i0 + s) * latent]);
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r)
#pragma unroll
                for (uint32_t s = 0u; s < 8u; ++s) sum[r] += wf[s] * nn__silicon__half_to_float(qr[r][i0 + s]);
        }
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r)
            if (t0 + r < rows) out[(t0 + r) * heads * latent + h * latent + c] = nn_base__half__from_float(sum[r] * scale, overflowed);
    }
}
/* Eight rows a warp over a prompt's rows; one for a decoded position, whose warp would otherwise add up its one row eight times. */
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights,
                                                                                          uint64_t heads, uint64_t nope, uint64_t latent,
                                                                                          uint64_t stride, float scale, uint64_t rows,
                                                                                          unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_absorb_body(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed, NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS);
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_absorb_one(uint16_t* out, const uint16_t* query, const uint16_t* weights,
                                                                                              uint64_t heads, uint64_t nope, uint64_t latent,
                                                                                              uint64_t stride, float scale, uint64_t rows,
                                                                                              unsigned int* overflowed) {
    nvidia_cuda12__zzprivate_absorb_body(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed, 1u);
}
/* Columns in whole warps, a query in whole groups of 8, and `out` apart from the queries; anything else is nn's. */
static bool nvidia_cuda12__zzprivate_absorb_fits(const uint16_t* out, const uint16_t* query, uint64_t heads, uint64_t nope, uint64_t latent,
                                                 uint64_t rows) {
    const uint64_t q0 = (uint64_t)(uintptr_t)query, q1 = q0 + rows * heads * nope * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * heads * latent * 2u;
    return heads != 0u && rows != 0u && nope != 0u && latent != 0u && latent % NVIDIA_CUDA12__ZZPACKAGE_WARP == 0u && nope % 8u == 0u
        && (o1 <= q0 || q1 <= o0);
}
static void nvidia_cuda12__zzprivate_absorb_launch(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                   uint64_t latent, uint64_t stride, float scale, uint64_t rows, unsigned int* overflowed) {
    const uint64_t R = rows == 1u ? 1u : NVIDIA_CUDA12__ZZPRIVATE_ABSORB_ROWS;
    const uint64_t items = heads * (latent / NVIDIA_CUDA12__ZZPACKAGE_WARP) * ((rows + R - 1u) / R);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &query, &weights, &heads, &nope, &latent, &stride, &scale, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof query, sizeof weights, sizeof heads, sizeof nope, sizeof latent, sizeof stride, sizeof scale,
                             sizeof rows, sizeof overflowed };
    nn__silicon__launch(R == 1u ? (const void*)nvidia_cuda12__zzprivate_absorb_one : (const void*)nvidia_cuda12__zzprivate_absorb,
                        "nvidia_cuda12__zzprivate_absorb", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 10u);
}
static void nn_nvidia_cuda12__vector__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                     uint64_t latent, uint64_t stride, float scale, unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_absorb_fits(out, query, heads, nope, latent, 1u)) {
        nn_base__vector__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, 1u, overflowed);
}
static void nn_nvidia_cuda12__matrix__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                          uint64_t latent, uint64_t stride, float scale, uint64_t rows, unsigned int* overflowed) {
    if (!nvidia_cuda12__zzprivate_absorb_fits(out, query, heads, nope, latent, rows)) {
        nn_base__matrix__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed);
}

/* ⭐ MLA's EXPAND AT A LATENT OF 512, A WARP 4 OF A HEAD'S OUTPUTS OVER 32 ROWS — nn's `expand` and `expand_rows`: nn's
 *   door gives an output a block of 256 lanes, lane `L` adding its columns `L` and `L + 256`, and the family's fold adds the
 *   256 parts in pairs — each warp's 32 first, then the eight warps' sums. Here one warp holds the eight warps' parts, lane
 *   `l` those of lanes `l + 32v`, makes each the same way, exchanges each 1, 2 … 16 apart as its warp's fold would and adds
 *   the eight sums in the fold's pairs, so every output is nn's to the bit. nn's reads an output's weight row again for
 *   every row and folds through shared memory; here a warp's four weight rows stay in its registers for its 32 rows, and
 *   nothing waits for the block. */
#define NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS 4u
#define NVIDIA_CUDA12__ZZPRIVATE_EXPAND_ROWS 32u
static __global__ NVIDIA_CUDA12__ZZPRIVATE_ATT_BOUNDS void nvidia_cuda12__zzprivate_expand512(uint16_t* out, const uint16_t* o,
                                                                                             const uint16_t* weights, uint64_t heads, uint64_t width,
                                                                                             uint64_t stride, uint64_t offset, uint64_t rows,
                                                                                             unsigned int* overflowed) {
    const uint32_t J = NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS, R = NVIDIA_CUDA12__ZZPRIVATE_EXPAND_ROWS, WARP = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t LAT = 512u, V = 256u / WARP;                         /* nn's 256 lanes: eight warps' parts a lane */
    const uint32_t l = (uint32_t)nn__silicon__lane() % WARP;
    const uint64_t per = width / J, outs = heads * per, items = outs * ((rows + R - 1u) / R);
    for (uint64_t x = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS + nn__silicon__lane() / WARP; x < items;
         x += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS) {
        const uint64_t hj = x % outs, t0 = (x / outs) * R, h = hj / per, j0 = (hj % per) * J;
        const uint64_t tn = rows - t0 < R ? rows - t0 : R;
        float wv[NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS][8][2];
#pragma unroll
        for (uint32_t jj = 0u; jj < J; ++jj) {
            const uint16_t* row = weights + (h * stride + offset + j0 + jj) * LAT;
#pragma unroll
            for (uint32_t v = 0u; v < V; ++v)
#pragma unroll
                for (uint32_t c = 0u; c < 2u; ++c) wv[jj][v][c] = nn__silicon__half_to_float(row[v * WARP + l + c * 256u]);
        }
        for (uint64_t r = 0u; r < tn; ++r) {
            const uint16_t* xr = o + (t0 + r) * heads * LAT + h * LAT;
            float ov[8][2];
#pragma unroll
            for (uint32_t v = 0u; v < V; ++v)
#pragma unroll
                for (uint32_t c = 0u; c < 2u; ++c) ov[v][c] = nn__silicon__half_to_float(xr[v * WARP + l + c * 256u]);
#pragma unroll
            for (uint32_t jj = 0u; jj < J; ++jj) {
                float s[8];
#pragma unroll
                for (uint32_t v = 0u; v < V; ++v) {
                    float part = 0.0f;
#pragma unroll
                    for (uint32_t c = 0u; c < 2u; ++c) part += wv[jj][v][c] * ov[v][c];
                    s[v] = part;
                }
#pragma unroll
                for (uint32_t m = 1u; m < WARP; m <<= 1)
#pragma unroll
                    for (uint32_t v = 0u; v < V; ++v) s[v] = s[v] + __shfl_xor_sync(0xFFFFFFFFu, s[v], (int)m);
                const float sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
                if (l == jj) out[(t0 + r) * heads * width + h * width + j0 + jj] = nn_base__half__from_float(sum, overflowed);
            }
        }
    }
}
static void nvidia_cuda12__zzprivate_expand_launch(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                   uint64_t stride, uint64_t offset, uint64_t rows, unsigned int* overflowed) {
    const uint64_t items = heads * (width / NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS)
                         * ((rows + NVIDIA_CUDA12__ZZPRIVATE_EXPAND_ROWS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_EXPAND_ROWS);
    const uint64_t want = (items + NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS;
    const uint32_t blocks = want < 65535u ? (uint32_t)want : 65535u;
    void* args[] = { &out, &o, &weights, &heads, &width, &stride, &offset, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o, sizeof weights, sizeof heads, sizeof width, sizeof stride, sizeof offset, sizeof rows,
                             sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_expand512, "nvidia_cuda12__zzprivate_expand512", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_ATT_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 9u);
}
/* A latent of 512 and outputs in whole fours; anything else is nn's. */
static void nn_nvidia_cuda12__vector__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                     uint64_t latent, uint64_t stride, uint64_t offset, unsigned int* overflowed) {
    if (latent != 512u || heads == 0u || width == 0u || width % NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS != 0u) {
        nn_base__vector__attention_expand(out, o, weights, heads, width, latent, stride, offset, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_expand_launch(out, o, weights, heads, width, stride, offset, 1u, overflowed);
}
static void nn_nvidia_cuda12__matrix__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                          uint64_t latent, uint64_t stride, uint64_t offset, uint64_t rows,
                                                          unsigned int* overflowed) {
    if (latent != 512u || heads == 0u || width == 0u || rows == 0u || width % NVIDIA_CUDA12__ZZPRIVATE_EXPAND_OUTS != 0u) {
        nn_base__matrix__attention_expand(out, o, weights, heads, width, latent, stride, offset, rows, overflowed);
        return;
    }
    nvidia_cuda12__zzprivate_expand_launch(out, o, weights, heads, width, stride, offset, rows, overflowed);
}

/* ⭐ TWO RESIDUALS INTO ONE, A WARP A HEAD — what the tiered cache does once a tier is in: nn's `nn__vector__attention_merge` gives a
 *   lane a whole head and walks its `d + 2` floats alone, one lane of a block busy for each head. Here, as
 *   amd_rocm6_wave64's, a warp takes a head and each lane every 32nd element of it. The head's two `m` and `l` are read by
 *   the first lane alone and handed to the others by shuffle, and that lane writes the merged pair after its elements, so
 *   `into` may be `a` or `b` as nn allows with no lane reading what another writes — a warp's lanes are not in step here, as
 *   a wave's are on AMD. A head is one warp's alone. Each value is nn's own expression, so the output is nn's generic
 *   kernel's to the bit (`REASONED`; `MEASURED` so on gfx906). */
#define NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS 8u
#define NVIDIA_CUDA12__ZZPRIVATE_MERGE_BOUNDS __launch_bounds__(256)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_MERGE_BOUNDS void nvidia_cuda12__zzprivate_merge(float* into, const float* first, const float* second, uint64_t query_heads,
                                                                              uint64_t head_dimension) {
    const uint32_t lane = (uint32_t)nn__silicon__lane() % NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t warp = (uint32_t)nn__silicon__lane() / NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint64_t w = NN__ATTENTION__RESIDUAL_FLOATS(head_dimension);
    for (uint64_t h = (uint64_t)nn__silicon__block() * NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS + warp; h < query_heads;
         h += (uint64_t)nn__silicon__blocks() * NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS) {
        float ma = 0.0f, la = 0.0f, mb = 0.0f, lb = 0.0f;
        if (lane == 0u) { ma = first[h * w]; la = first[h * w + 1ull]; mb = second[h * w]; lb = second[h * w + 1ull]; }
        ma = __shfl_sync(0xFFFFFFFFu, ma, 0);
        mb = __shfl_sync(0xFFFFFFFFu, mb, 0);
        const float m = ma > mb ? ma : mb;
        const float fa = nn__silicon__expf(ma - m), fb = nn__silicon__expf(mb - m);
        for (uint64_t e = lane; e < head_dimension; e += NVIDIA_CUDA12__ZZPACKAGE_WARP)
            into[h * w + 2ull + e] = first[h * w + 2ull + e] * fa + second[h * w + 2ull + e] * fb;
        if (lane == 0u) {
            into[h * w] = m;
            into[h * w + 1ull] = la * fa + lb * fb;
        }
    }
}
static void nn_nvidia_cuda12__vector__attention_merge(float* into, const float* first, const float* second, uint64_t query_heads, uint64_t head_dimension) {
    if (query_heads == 0u || head_dimension == 0u) {
        nn_base__vector__attention_merge(into, first, second, query_heads, head_dimension);
        return;
    }
    const uint64_t want = (query_heads + NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS - 1u) / NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &into, &first, &second, &query_heads, &head_dimension };
    const size_t sizes[] = { sizeof into, sizeof first, sizeof second, sizeof query_heads, sizeof head_dimension };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_merge, "nvidia_cuda12__zzprivate_merge", blocks,
                        NVIDIA_CUDA12__ZZPRIVATE_MERGE_WARPS * NVIDIA_CUDA12__ZZPACKAGE_WARP, args, sizes, 5u);
}

/* ══ ⭐ A FEW QUERIES' MIX OVER A FEW STATES AS WIDE AS THE MODEL, A WARP A QUERY'S SUMS ═════════════════════════════════
 * nn's `nn__vector__attention_states` — a learned query's mix: Inkling 2's block states, a loop layer's messages — runs a block a
 * query and gives a lane a slice of the width, read a half at a time: at 2,304 one to four blocks on the card, and
 * `MEASURED` 14.3 µs a call, 119 calls a token (nsys on the precision's 5060 Ti, measurements/2026-11-24_nn213_inkling2_
 * rates_precision.md). Here, as amd_rocm_base's port has it, a warp takes a query's sums whole itself — eight halves a
 * read, the reads of every group and every state issued before the first is waited on, the lanes' parts through the
 * warp's shuffles — so it needs no other warp, no shared memory and no wait for its block; and the query's row is cut
 * across warps (`cuts`), each writing its own groups of eight. Every warp of a query sums the same halves in the same
 * order, so every warp holds the same weights to the bit.
 * The arithmetic is nn's: the current state normed as `rmsnorm` norms it, with no weight, and rounded to a half as a
 * stored state is; the scores over √width; the softmax from the largest; the stored states weighed in their order, then
 * the current, each a fused multiply-add, and the sum over the total rounded once into `o`, its overflow in the fault
 * word. The products are `nn__silicon__dot2`'s and summed eight to a lane before the fold, so a score's last bits are
 * this kernel's own. Halves are made by the family's `zzpackage_to_half` (▶ kernels.cuh), never `__float2half_rn`.
 * A kernel for each pair of counts a lane holds — groups of eight (`HELD`: rows up to 1,024 or 3,072 halves) and
 * stored states (`STATES`: 2, 4 or 8) — so a call reads what its shape uses. A group past the row, or a state past the
 * call's, is read from a row that exists and taken as zeros, so the reads are issued without a branch; a zero added to
 * a sum leaves it as it was, so a call's answer does not depend on which kernel takes it (`REASONED`: x + 0 is x, and a
 * score's sign of zero does not reach its exponential). Widths that are not whole groups of eight or are past 3,072,
 * memory not on 16 bytes, or an output that overlaps what is read take nn's door. */
#define NVIDIA_CUDA12__ZZPRIVATE_STATES_HELD 12u     /* groups of eight a lane holds at most: rows up to 3,072 halves */
#define NVIDIA_CUDA12__ZZPRIVATE_STATES_BOUNDS __launch_bounds__(32)

/* Eight halves by eight onto `c`: four of the family's dots. */
static __device__ __forceinline__ float nvidia_cuda12__zzprivate_states_dot8(uint4 first, uint4 second, float c) {
    c = nn__silicon__dot2(first.x, second.x, c);
    c = nn__silicon__dot2(first.y, second.y, c);
    c = nn__silicon__dot2(first.z, second.z, c);
    return nn__silicon__dot2(first.w, second.w, c);
}
/* ⭐ Eight halves normed: each `x · gain` rounded to a half, as a stored state is, its fault not raised — the product by
 *   `__fmul_rn`, which nvcc never contracts, then the card's own conversion (`cvt.rn.f16.f32`): two roundings, as nn's.
 *   NVIDIA has no instruction that multiplies into the conversion, so nothing can fold them into one; the family's
 *   `zzpackage_to_half` carries nn's conversion for every half it does not take, and 96 of them inlined in the current's
 *   norm made a call with the current 14-16 µs where one without it was 4.9 (nsys, the precision's 5060 Ti). An overflow
 *   is infinity either way; the product of a finite half and a finite gain is no NaN. */
static __device__ __forceinline__ uint4 nvidia_cuda12__zzprivate_states_normed8(uint4 values, float gain) {
    const uint32_t xs[4] = { values.x, values.y, values.z, values.w };
    uint32_t out[4];
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k)
        out[k] = (uint32_t)__half_as_ushort(__float2half_rn(__fmul_rn(nn__silicon__half_to_float((uint16_t)(xs[k] & 0xFFFFu)), gain)))
               | ((uint32_t)__half_as_ushort(__float2half_rn(__fmul_rn(nn__silicon__half_to_float((uint16_t)(xs[k] >> 16)), gain))) << 16);
    return make_uint4(out[0], out[1], out[2], out[3]);
}
/* Eight halves weighed onto eight sums, each a fused multiply-add. */
static __device__ __forceinline__ void nvidia_cuda12__zzprivate_states_weigh8(uint4 values, float weight, float* sum) {
    const uint32_t xs[4] = { values.x, values.y, values.z, values.w };
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        sum[2u * k]      = __fmaf_rn(weight, nn__silicon__half_to_float((uint16_t)(xs[k] & 0xFFFFu)), sum[2u * k]);
        sum[2u * k + 1u] = __fmaf_rn(weight, nn__silicon__half_to_float((uint16_t)(xs[k] >> 16)), sum[2u * k + 1u]);
    }
}
template <uint32_t HELD, uint32_t STATES>
static __global__ NVIDIA_CUDA12__ZZPRIVATE_STATES_BOUNDS void nvidia_cuda12__zzprivate_attention_states(uint16_t* o, const uint16_t* q,
        const uint16_t* states, const uint16_t* current, uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current,
        uint64_t cuts, float epsilon, unsigned int* overflowed) {
    const uint32_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % W, warps = (uint32_t)nn__silicon__lanes() / W;
    const uint32_t groups = (uint32_t)(width / 8u), held = (groups + W - 1u) / W, per = (held + (uint32_t)cuts - 1u) / (uint32_t)cuts;
    const uint32_t stored = (uint32_t)rows;
    const bool has_current = with_current != 0u;
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);
    const float scale = 1.0f / nn__silicon__sqrtf((float)width);
    for (uint64_t task = (uint64_t)nn__silicon__block() * warps + (uint32_t)nn__silicon__lane() / W; task < queries * cuts;
         task += (uint64_t)nn__silicon__blocks() * warps) {
        const uint64_t h = task / cuts;
        const uint32_t k0 = (uint32_t)(task % cuts) * per, k1 = k0 + per < held ? k0 + per : held;
        const uint16_t* qh = q + h * width;
        const uint4* qr = (const uint4*)(const void*)qh;
        const uint4* cr = (const uint4*)(const void*)(has_current ? current : qh);    /* a row that exists either way */
        /* ① the query's and the current's groups, held, and every stored state's score and the current's squares summed
         *    as their groups arrive: every read issued before the first is waited on, no branch among them */
        uint4 qk[HELD], ck[HELD];
        float weight[STATES], squares = 0.0f, mine = 0.0f, gain = 0.0f;
#pragma unroll
        for (uint32_t t = 0u; t < STATES; ++t) weight[t] = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < HELD; ++k) {
            const uint32_t g = lane + k * W;
            const bool in = g < groups;
            const uint32_t at = in ? g : 0u;
            const uint4 qv = qr[at], cv = cr[at];
            qk[k] = in ? qv : none;
            ck[k] = in && has_current ? cv : none;
            squares = nvidia_cuda12__zzprivate_states_dot8(ck[k], ck[k], squares);
#pragma unroll
            for (uint32_t t = 0u; t < STATES; ++t) {
                const uint4 sv = ((const uint4*)(const void*)(t < stored ? states + (uint64_t)t * width : qh))[at];
                weight[t] = nvidia_cuda12__zzprivate_states_dot8(qk[k], in && t < stored ? sv : none, weight[t]);
            }
        }
        /* ② the lanes' parts folded: every lane holds the sums */
        squares = nvidia_cuda12__zzpackage_warp_sum(squares);
#pragma unroll
        for (uint32_t t = 0u; t < STATES; ++t) weight[t] = nvidia_cuda12__zzpackage_warp_sum(weight[t]);
        /* ③ the current normed, a half an element, from the groups ① holds, and its score */
        if (has_current) {
            gain = 1.0f / nn__silicon__sqrtf(squares / (float)width + epsilon);
#pragma unroll
            for (uint32_t k = 0u; k < HELD; ++k)
                mine = nvidia_cuda12__zzprivate_states_dot8(qk[k], nvidia_cuda12__zzprivate_states_normed8(ck[k], gain), mine);
            mine = nvidia_cuda12__zzpackage_warp_sum(mine);
        }
        /* ④ the softmax, in nn's order: the stored states, then the current */
        float top = -NN__KERNELS__INFINITY, total = 0.0f;
#pragma unroll
        for (uint32_t t = 0u; t < STATES; ++t)
            if (t < stored) {
                weight[t] *= scale;
                if (weight[t] > top) top = weight[t];
            }
        if (has_current) {
            mine *= scale;
            if (mine > top) top = mine;
        }
#pragma unroll
        for (uint32_t t = 0u; t < STATES; ++t)
            if (t < stored) {
                weight[t] = nn__silicon__expf(weight[t] - top);
                total += weight[t];
            }
        if (has_current) {
            mine = nn__silicon__expf(mine - top);
            total += mine;
        }
        /* ⑤ this warp's groups of the query's row: the states weighed in their order, then the current, overflowed the total */
        uint4* orow = (uint4*)(void*)(o + h * width);
#pragma unroll 1
        for (uint32_t k = k0; k < k1; ++k) {
            const uint32_t g = lane + k * W;
            if (g >= groups) continue;
            float sum[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (uint32_t t = 0u; t < STATES; ++t)
                if (t < stored) nvidia_cuda12__zzprivate_states_weigh8(((const uint4*)(const void*)(states + (uint64_t)t * width))[g], weight[t], sum);
            if (has_current) nvidia_cuda12__zzprivate_states_weigh8(nvidia_cuda12__zzprivate_states_normed8(cr[g], gain), mine, sum);
            uint32_t out[4];
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e)
                out[e] = (uint32_t)nvidia_cuda12__zzpackage_to_half(sum[2u * e] / total, overflowed)
                       | ((uint32_t)nvidia_cuda12__zzpackage_to_half(sum[2u * e + 1u] / total, overflowed) << 16);
            orow[g] = make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
}
static inline bool nvidia_cuda12__zzprivate_states_apart(const uint16_t* first, uint64_t length, const uint16_t* second, uint64_t m) {
    return first + length <= second || second + m <= first;
}
static void nn_nvidia_cuda12__vector__attention_states(uint16_t* out, const uint16_t* q, const uint16_t* states, const uint16_t* current,
                                                     uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current,
                                                     float epsilon, unsigned int* overflowed) {
    static const void* const kernels[2][3] = {          /* by groups a lane holds (4, 12), then stored states (2, 4, 8) */
        { (const void*)nvidia_cuda12__zzprivate_attention_states<4u, 2u>,  (const void*)nvidia_cuda12__zzprivate_attention_states<4u, 4u>,
          (const void*)nvidia_cuda12__zzprivate_attention_states<4u, 8u> },
        { (const void*)nvidia_cuda12__zzprivate_attention_states<12u, 2u>, (const void*)nvidia_cuda12__zzprivate_attention_states<12u, 4u>,
          (const void*)nvidia_cuda12__zzprivate_attention_states<12u, 8u> } };
    const uint64_t W = NVIDIA_CUDA12__ZZPACKAGE_WARP, held = (width / 8u + W - 1u) / W, count = rows + (with_current != 0u ? 1u : 0u);
    const uint64_t span = queries * width;
    if (queries == 0u || width == 0u || width % 8u != 0u || held > NVIDIA_CUDA12__ZZPRIVATE_STATES_HELD || count == 0u
     || count > NN__ATTENTION__STATES_MAX || ((uint64_t)(uintptr_t)out) % 16u != 0u || ((uint64_t)(uintptr_t)q) % 16u != 0u
     || (rows != 0u && ((uint64_t)(uintptr_t)states) % 16u != 0u) || (with_current != 0u && ((uint64_t)(uintptr_t)current) % 16u != 0u)
     || !nvidia_cuda12__zzprivate_states_apart(out, span, q, span)
     || (rows != 0u && !nvidia_cuda12__zzprivate_states_apart(out, span, states, rows * width))
     || (with_current != 0u && !nvidia_cuda12__zzprivate_states_apart(out, span, current, width))) {
        nn_base__vector__attention_states(out, q, states, current, queries, width, rows, with_current, epsilon, overflowed);
        return;
    }
    const uint32_t hi = held <= 4u ? 0u : 1u, si = rows <= 2u ? 0u : rows <= 4u ? 1u : 2u;
    const void* kernel = kernels[hi][si];
    /* a warp a block; each query's row cut across as many warps as the card holds at once for this many queries, at
     * most a warp a group of a lane — asked of the card once a kernel */
    static int resident[2][3];
    int d = 0;
    if (resident[hi][si] == 0) {
        int sms = 0, blocks = 0;
        if (cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d) == cudaSuccess
         && cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, (int)W, 0) == cudaSuccess)
            resident[hi][si] = sms * blocks > 0 ? sms * blocks : 1;
        else resident[hi][si] = 1;
    }
    uint64_t cuts = (uint64_t)resident[hi][si] / queries;
    cuts = cuts < 1u ? 1u : cuts > held ? held : cuts;
    cuts = (held + (held + cuts - 1u) / cuts - 1u) / ((held + cuts - 1u) / cuts);     /* no cut left without a group */
    const uint64_t want = queries * cuts;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &q, &states, &current, &queries, &width, &rows, &with_current, &cuts, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof q, sizeof states, sizeof current, sizeof queries, sizeof width, sizeof rows,
                             sizeof with_current, sizeof cuts, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(kernel, "nvidia_cuda12__zzprivate_attention_states", blocks, (uint32_t)W, args, sizes, 11u);
}

/* ⭐⭐ A CHUNK'S ATTENTION OVER ITS WINDOWS, IN TILES — nn's `nn__matrix__attention_window_scores` and `nn__matrix__attention_window_mix` (Inkling 2's
 *   prompt as rows: a sliding layer's chunk, each row over the keys up to itself, one key row further on a row; a full
 *   layer's rows over the cache from its start while its hot window holds it). Row `u`'s keys are the cache's rows from
 *   `u·kr` (`kr` the doors' `k_row` in key rows), `len0 + u·step` of them, so a chunk's rows read the union of their
 *   windows: the scores are a GEMM per kv head over that union, the mix one walk of it.
 * THE SCORES: a block a tile of 64 query vectors (a chunk row's query heads of the kv head) by 64 key rows, a lane 4 by 4 of
 *   them, its four of each side by side in shared memory and read 16 bytes at a time; the queries and keys staged in shared memory 64 of a head's elements at a time, each converted to a float once
 *   — the value nn's `dot2` converts — and each score's dot one chain over the head's elements in order, as nn's `dots`
 *   makes it. The bias's states and the table rows the tile's scores reach are staged beside them (a table row a distance:
 *   a window moving at most one key row a row reaches at most 128 in a tile), its dot one chain over the rank. A tile no
 *   row's window reaches is not run; inside one a key outside its row's window is not written. Each score is nn's:
 *   `dot · scale + bias · bias_scale` written as nn's body writes it.
 * THE MIX: a block `mb` query vectors by 64 of a head's columns, a lane a column of `mb / 4` of them; the union's values
 *   and the vectors' weights staged 32 keys at a time, each sum one chain over its row's window in order from its first
 *   key — a key outside the window skipped, never added as a nought, which could turn a −0 into a +0 — rounded to a half
 *   once. So the doors' outputs are nn's generic bodies' to the bit on this card. The softmax between them stays nn's. */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_T 64u            /* query vectors and key rows a scores tile */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_E 64u            /* a head's elements staged at a time */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_RANK 16u         /* the bias's rank, at most */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_KEYS 64u         /* keys a mix stage: a lane's key in it is its column */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_MB 16u           /* query vectors a mix block */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_LANES 128u       /* a mix block's lanes: 16 vectors */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_VS 4u            /* query vectors a mix lane, two columns of each */
#define NVIDIA_CUDA12__ZZPRIVATE_WIN_BOUNDS __launch_bounds__(256)
static __global__ NVIDIA_CUDA12__ZZPRIVATE_WIN_BOUNDS void nvidia_cuda12__zzprivate_window_scores_tile(
        float* scores, uint64_t p_row, const uint16_t* query, const uint16_t* k, uint64_t kr, const uint16_t* bq, const uint16_t* table,
        uint64_t last, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t rank,
        uint64_t rows, uint64_t mtiles, uint64_t ctiles) {
    const uint32_t T = NVIDIA_CUDA12__ZZPRIVATE_WIN_T, E = NVIDIA_CUDA12__ZZPRIVATE_WIN_E, R = NVIDIA_CUDA12__ZZPRIVATE_WIN_RANK;
    __shared__ __align__(16) float qs[NVIDIA_CUDA12__ZZPRIVATE_WIN_E][NVIDIA_CUDA12__ZZPRIVATE_WIN_T + 4u];
    __shared__ __align__(16) float ks[NVIDIA_CUDA12__ZZPRIVATE_WIN_E][NVIDIA_CUDA12__ZZPRIVATE_WIN_T + 4u];
    __shared__ __align__(16) float bs[NVIDIA_CUDA12__ZZPRIVATE_WIN_T][NVIDIA_CUDA12__ZZPRIVATE_WIN_RANK];
    __shared__ __align__(16) float ts[2u * NVIDIA_CUDA12__ZZPRIVATE_WIN_T][NVIDIA_CUDA12__ZZPRIVATE_WIN_RANK];
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes(), tx = lane % 16u, ty = lane / 16u;
    const uint64_t group = query_heads / key_value_heads, M = rows * group, row = key_value_heads * head_dimension, q_row = query_heads * head_dimension;
    const uint64_t bq_row = query_heads * rank, keys = (rows - 1ull) * kr + len0 + (rows - 1ull) * step, d = kr + step;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension), bias_scale = 1.0f / nn__silicon__sqrtf((float)rank);
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * mtiles * ctiles; b += nn__silicon__blocks()) {
        const uint64_t g = b / (mtiles * ctiles), rest = b - g * (mtiles * ctiles), mt = rest / ctiles, ct = rest - mt * ctiles;
        const uint64_t m0 = mt * T, c0 = ct * T, m_end = m0 + T < M ? m0 + T : M;
        const uint64_t u_lo = m0 / group, u_hi = (m_end - 1ull) / group;
        const uint64_t lo = u_lo * kr, hi = u_hi * kr + len0 + u_hi * step;
        if (c0 >= hi || c0 + T <= lo) continue;                              /* the same for the whole block */
        /* the table's rows the tile reaches: from the furthest, at the tile's last row and first key */
        const int64_t t_first = (int64_t)last + 1 - (int64_t)len0 + (int64_t)c0 - (int64_t)(u_hi * d);
        __syncthreads();                                              /* the last tile's reads done */
        for (uint32_t i = lane; i < T * R; i += lanes) {
            const uint32_t mi = i / R, r = i - mi * R;
            const uint64_t m = m0 + mi;
            float val = 0.0f;
            if (m < M && r < rank) {
                const uint64_t u = (uint32_t)m / (uint32_t)group, h = g * group + (m - u * group);
                val = nn__silicon__half_to_float(bq[u * bq_row + h * rank + r]);
            }
            bs[mi][r] = val;
        }
        for (uint32_t i = lane; i < 2u * T * R; i += lanes) {
            const uint32_t ti = i / R, r = i - ti * R;
            const int64_t tr = t_first + (int64_t)ti;
            ts[ti][r] = (tr >= 0 && (uint64_t)tr <= last && r < rank) ? nn__silicon__half_to_float(table[(uint64_t)tr * rank + r]) : 0.0f;
        }
        float dot[4][4];
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i)
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) dot[i][j] = 0.0f;
        for (uint64_t e0 = 0ull; e0 < head_dimension; e0 += E) {
            const uint32_t width = head_dimension - e0 < E ? (uint32_t)(head_dimension - e0) : E;
            __syncthreads();                                          /* the last slice's reads done */
            for (uint32_t i = lane; i < T * E / 2u; i += lanes) {             /* two halves a lane: 4-byte reads */
                const uint32_t mi = i / (E / 2u), e = 2u * (i - mi * (E / 2u));
                const uint64_t m = m0 + mi;
                uint32_t two = 0u;
                if (m < M && e < width) {
                    const uint64_t u = (uint32_t)m / (uint32_t)group, h = g * group + (m - u * group);
                    two = *(const uint32_t*)(const void*)(query + u * q_row + h * head_dimension + e0 + e);
                }
                qs[e][mi] = nn__silicon__half_to_float((uint16_t)(two & 0xFFFFu));
                qs[e + 1u][mi] = nn__silicon__half_to_float((uint16_t)(two >> 16));
            }
            for (uint32_t i = lane; i < T * E / 2u; i += lanes) {
                const uint32_t ci = i / (E / 2u), e = 2u * (i - ci * (E / 2u));
                const uint64_t c = c0 + ci;
                const uint32_t two = (c < keys && e < width) ? *(const uint32_t*)(const void*)(k + c * row + g * head_dimension + e0 + e) : 0u;
                ks[e][ci] = nn__silicon__half_to_float((uint16_t)(two & 0xFFFFu));
                ks[e + 1u][ci] = nn__silicon__half_to_float((uint16_t)(two >> 16));
            }
            __syncthreads();                                          /* the slice staged */
            for (uint32_t e = 0u; e < width; ++e) {
                const float4 q4 = *(const float4*)(const void*)&qs[e][ty * 4u], k4 = *(const float4*)(const void*)&ks[e][tx * 4u];
                const float qv[4] = { q4.x, q4.y, q4.z, q4.w }, kv[4] = { k4.x, k4.y, k4.z, k4.w };
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i)
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) dot[i][j] = dot[i][j] + qv[i] * kv[j];
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint64_t m = m0 + ty * 4u + i;
            if (m >= M) continue;
            const uint64_t u = (uint32_t)m / (uint32_t)group, h = g * group + (m - u * group), length = len0 + u * step, base = u * kr;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint64_t c = c0 + tx * 4u + j;
                if (c < base || c >= base + length) continue;
                const uint32_t ti = (uint32_t)((int64_t)last + 1 - (int64_t)len0 + (int64_t)c - (int64_t)(u * d) - t_first);
                float bias = 0.0f;
                for (uint32_t r = 0u; r < rank; r += 4u) {                   /* the rank's staged rows padded with noughts past it */
                    const float4 b4 = *(const float4*)(const void*)&bs[ty * 4u + i][r], t4 = *(const float4*)(const void*)&ts[ti][r];
                    bias = bias + b4.x * t4.x;
                    if (r + 1u < rank) bias = bias + b4.y * t4.y;
                    if (r + 2u < rank) bias = bias + b4.z * t4.z;
                    if (r + 3u < rank) bias = bias + b4.w * t4.w;
                }
                scores[u * p_row + h * length + (c - base)] = __fmaf_rn(dot[i][j], scale, __fmul_rn(bias, bias_scale));
            }
        }
    }
}
static __global__ NVIDIA_CUDA12__ZZPRIVATE_WIN_BOUNDS void nvidia_cuda12__zzprivate_window_mix_stages(
        uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* v, uint64_t kr, uint64_t len0, uint64_t step,
        uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t rows, uint64_t mtiles, unsigned int* overflowed) {
    const uint32_t K = NVIDIA_CUDA12__ZZPRIVATE_WIN_KEYS, VS = NVIDIA_CUDA12__ZZPRIVATE_WIN_VS;
    __shared__ float vs[NVIDIA_CUDA12__ZZPRIVATE_WIN_KEYS][64];
    __shared__ float ps[NVIDIA_CUDA12__ZZPRIVATE_WIN_KEYS][NVIDIA_CUDA12__ZZPRIVATE_WIN_MB + 4u];
    const uint32_t lane = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint32_t cp = lane % 32u, vg = lane / 32u, mb = (lanes / 32u) * VS, runs = 512u / lanes, slots = mb * K / lanes;
    const uint64_t group = query_heads / key_value_heads, M = rows * group, row = key_value_heads * head_dimension, halves = head_dimension / 64ull;
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * halves * mtiles; b += nn__silicon__blocks()) {
        const uint64_t g = b / (halves * mtiles), rest = b - g * (halves * mtiles), ch = rest / mtiles, mt = rest - ch * mtiles;
        const uint64_t m0 = mt * mb, m_end = m0 + mb < M ? m0 + mb : M;
        const uint64_t u_lo = m0 / group, u_hi = (m_end - 1ull) / group;
        const uint64_t lo = u_lo * kr, hi = u_hi * kr + len0 + u_hi * step;
        const uint16_t* vg_at = v + g * head_dimension + ch * 64u;
        /* the vectors a lane sums — `vg·VS + j` of the block's, two columns each — and their windows */
        float acc[NVIDIA_CUDA12__ZZPRIVATE_WIN_VS][2];
        uint64_t first[NVIDIA_CUDA12__ZZPRIVATE_WIN_VS], end[NVIDIA_CUDA12__ZZPRIVATE_WIN_VS];
#pragma unroll
        for (uint32_t j = 0u; j < VS; ++j) {
            const uint64_t m = m0 + vg * VS + j, u = m < M ? m / group : 0ull;
            acc[j][0] = 0.0f;
            acc[j][1] = 0.0f;
            first[j] = m < M ? u * kr : 0ull;
            end[j] = m < M ? u * kr + len0 + u * step : 0ull;
        }
        /* the weights a lane stages: slot `r` the block's vector `lane / K + r·(lanes / K)` at the stage's key `lane % K` */
        const float* pv[8];
        uint64_t pf[8], pe[8];
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint64_t m = m0 + lane / K + r * (lanes / K);
            const bool mine = r < slots && m < M;
            const uint64_t u = mine ? m / group : 0ull, h = g * group + (m - u * group), length = len0 + u * step;
            pf[r] = mine ? u * kr : 0ull;
            pe[r] = mine ? u * kr + length : 0ull;
            pv[r] = mine ? scores + u * p_row + h * length : scores;
        }
        /* the next stage, read into registers while this one is summed */
        uint4 vr[4];
        float pr[8];
        uint64_t c0 = lo;
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t at = lane + lanes * r, ki = at / 8u, q8 = at - ki * 8u;
            const uint64_t c = c0 + ki;
            vr[r] = r < runs && c < hi ? *(const uint4*)(const void*)(vg_at + c * row + q8 * 8u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint64_t c = c0 + lane % K;
            pr[r] = c >= pf[r] && c < pe[r] ? pv[r][c - pf[r]] : 0.0f;
        }
        for (; c0 < hi; c0 += K) {
            __syncthreads();                                                 /* the last stage's reads done */
#pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (r >= runs) break;
                const uint32_t at = lane + lanes * r, ki = at / 8u, q8 = at - ki * 8u;
                const uint32_t w[4] = { vr[r].x, vr[r].y, vr[r].z, vr[r].w };
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    vs[ki][q8 * 8u + 2u * i] = nn__silicon__half_to_float((uint16_t)(w[i] & 0xFFFFu));
                    vs[ki][q8 * 8u + 2u * i + 1u] = nn__silicon__half_to_float((uint16_t)(w[i] >> 16));
                }
            }
#pragma unroll
            for (uint32_t r = 0u; r < 8u; ++r) if (r < slots) ps[lane % K][lane / K + r * (lanes / K)] = pr[r];
            __syncthreads();                                                 /* the stage staged */
            const uint64_t c1 = c0 + K;
            if (c1 < hi) {
#pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint32_t at = lane + lanes * r, ki = at / 8u, q8 = at - ki * 8u;
                    const uint64_t c = c1 + ki;
                    vr[r] = r < runs && c < hi ? *(const uint4*)(const void*)(vg_at + c * row + q8 * 8u) : make_uint4(0u, 0u, 0u, 0u);
                }
#pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) {
                    const uint64_t c = c1 + lane % K;
                    pr[r] = c >= pf[r] && c < pe[r] ? pv[r][c - pf[r]] : 0.0f;
                }
            }
            /* each vector's keys in this stage, `a[j] … z[j]`; those inside every one of the lane's, `all_a … all_z` */
            uint32_t a[NVIDIA_CUDA12__ZZPRIVATE_WIN_VS], z[NVIDIA_CUDA12__ZZPRIVATE_WIN_VS], all_a = 0u, all_z = K;
#pragma unroll
            for (uint32_t j = 0u; j < VS; ++j) {
                a[j] = first[j] > c0 ? (first[j] - c0 < K ? (uint32_t)(first[j] - c0) : K) : 0u;
                z[j] = end[j] > c0 ? (end[j] - c0 < K ? (uint32_t)(end[j] - c0) : K) : 0u;
                all_a = a[j] > all_a ? a[j] : all_a;
                all_z = z[j] < all_z ? z[j] : all_z;
            }
            for (uint32_t ki = 0u; ki < K; ++ki) {                           /* the same for every lane of the warp */
                const float2 vv = *(const float2*)(const void*)&vs[ki][2u * cp];
                const float4 pp = *(const float4*)(const void*)&ps[ki][vg * VS];
                const float w4[4] = { pp.x, pp.y, pp.z, pp.w };
                if (ki >= all_a && ki < all_z) {
#pragma unroll
                    for (uint32_t j = 0u; j < VS; ++j) {
                        acc[j][0] = acc[j][0] + w4[j] * vv.x;
                        acc[j][1] = acc[j][1] + w4[j] * vv.y;
                    }
                } else {
#pragma unroll
                    for (uint32_t j = 0u; j < VS; ++j) {
                        if (ki < a[j] || ki >= z[j]) continue;
                        acc[j][0] = acc[j][0] + w4[j] * vv.x;
                        acc[j][1] = acc[j][1] + w4[j] * vv.y;
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t j = 0u; j < VS; ++j) {
            const uint64_t m = m0 + vg * VS + j;
            if (m >= M) continue;
            const uint64_t u = m / group, h = g * group + (m - u * group);
            uint16_t* at = out + u * o_row + h * head_dimension + ch * 64u + 2u * cp;
            at[0] = nn_base__half__from_float(acc[j][0], overflowed);
            at[1] = nn_base__half__from_float(acc[j][1], overflowed);
        }
    }
}
/* The scores: heads of an even number of halves, at most 128, the queries and keys on 4 bytes, a bias's rank of at most 16, a window that moves at most one key row a row, the
 *   keys a whole number of key rows apart; anything else is nn's. */
static void nn_nvidia_cuda12__matrix__attention_window_scores(float* scores, uint64_t p_row, const uint16_t* query, const uint16_t* keys, uint64_t k_row,
                                                            const uint16_t* bq, const uint16_t* table, uint64_t last, uint64_t len0,
                                                            uint64_t step, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                            uint64_t rank, uint64_t rows) {
    const uint64_t row = key_value_heads * head_dimension, T = NVIDIA_CUDA12__ZZPRIVATE_WIN_T;
    if (rows == 0u || key_value_heads == 0u || head_dimension == 0u || query_heads % key_value_heads != 0u || head_dimension > 2u * NVIDIA_CUDA12__ZZPRIVATE_WIN_E
     || rank == 0u || rank > NVIDIA_CUDA12__ZZPRIVATE_WIN_RANK || k_row % row != 0u || k_row / row + step > 1u || len0 == 0u
     || rows * query_heads > 0x7FFFFFFFull || head_dimension % 2u != 0u || ((uint64_t)(uintptr_t)query) % 4u != 0u || ((uint64_t)(uintptr_t)keys) % 4u != 0u) {
        nn_base__matrix__attention_window_scores(scores, p_row, query, keys, k_row, bq, table, last, len0, step, query_heads, key_value_heads, head_dimension, rank, rows);
        return;
    }
    uint64_t kr = k_row / row;
    uint64_t mtiles = (rows * (query_heads / key_value_heads) + T - 1u) / T, ctiles = ((rows - 1u) * kr + len0 + (rows - 1u) * step + T - 1u) / T;
    const uint64_t want = key_value_heads * mtiles * ctiles;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &p_row, &query, &keys, &kr, &bq, &table, &last, &len0, &step, &query_heads, &key_value_heads, &head_dimension, &rank, &rows, &mtiles, &ctiles };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof keys, sizeof kr, sizeof bq, sizeof table, sizeof last, sizeof len0,
                             sizeof step, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof rank, sizeof rows, sizeof mtiles,
                             sizeof ctiles };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_window_scores_tile, "nvidia_cuda12__zzprivate_window_scores_tile", blocks,
                        256u, args, sizes, 17u);
}
/* The mix: heads of a whole number of 64 halves, the values a whole number of key rows apart; anything else is nn's. A block
 *   16 query vectors where that still gives the card a few blocks for each of its units, else 8. */
static void nn_nvidia_cuda12__matrix__attention_window_mix(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                         uint64_t v_row, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads,
                                                         uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    const uint64_t row = key_value_heads * head_dimension;
    if (rows == 0u || key_value_heads == 0u || head_dimension == 0u || head_dimension % 64u != 0u || query_heads % key_value_heads != 0u || v_row % row != 0u
     || len0 == 0u || rows * query_heads > 0x7FFFFFFFull || ((uint64_t)(uintptr_t)values) % 16u != 0u) {
        nn_base__matrix__attention_window_mix(out, o_row, scores, p_row, values, v_row, len0, step, query_heads, key_value_heads, head_dimension, rows, overflowed);
        return;
    }
    uint64_t kr = v_row / row, M = rows * (query_heads / key_value_heads);
    /* 16 vectors a block of 128 lanes — `MEASURED` (the 5060 Ti, the door bench): faster than 32 a block of 256 at every
     *   case, Inkling's sliding layer's 502 µs against 625, its full layer's 2,089 against 2,149 */
    const uint32_t lanes = NVIDIA_CUDA12__ZZPRIVATE_WIN_LANES;
    const uint64_t mb = (lanes / 32u) * NVIDIA_CUDA12__ZZPRIVATE_WIN_VS;
    uint64_t mtiles = (M + mb - 1u) / mb;
    const uint64_t want = key_value_heads * (head_dimension / 64u) * mtiles;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &o_row, &scores, &p_row, &values, &kr, &len0, &step, &query_heads, &key_value_heads, &head_dimension, &rows, &mtiles, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o_row, sizeof scores, sizeof p_row, sizeof values, sizeof kr, sizeof len0, sizeof step, sizeof query_heads,
                             sizeof key_value_heads, sizeof head_dimension, sizeof rows, sizeof mtiles, sizeof overflowed };
    nn__silicon__launch((const void*)nvidia_cuda12__zzprivate_window_mix_stages, "nvidia_cuda12__zzprivate_window_mix_stages", blocks,
                        lanes, args, sizes, 14u);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_ATTENTION_CUH */
