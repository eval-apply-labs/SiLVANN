#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_ATTENTION_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_ATTENTION_CUH
/* ══ attention's DOORS, RUN FASTER — amd_rocm_base ═════════════════════════════════════════════════════════════════
 * nn's attention doors (`nn/cpu/opcodes/attention__abi.cuh`), where this family covers them: the scores and the mix
 * over heads of 128 or 256, as one call or as the two residual passes, and two residuals' merge; the grouped scores, the
 * mix as halves and the causal mix over heads of 512 too, and those two over rows of keys of their own; MLA's absorb and
 * expand, a row or many; a few queries' mix over a few states as wide as the model. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share */

/* ══ ⭐⭐ THE SUMS OVER POSITIONS IN nn's CHUNKS (NN-274, ▶ nn's `NN__ATTENTION__SUM_CHUNK`) ════════════════════════════
 * nn sums a door's positions in chunks of 256 from the door's first (⚖ 2026-12-15 *"doing fma on blocks of 256 and then
 *   having instead of a tree sum a linear one"*): a chunk's terms in order from nought — a mix's `fmaf(w, value, part)`, a
 *   softmax's its exponentials added — and the chunks' sums in order, chunk 0's the sum itself. Every mix here walks a
 *   chunk's positions in order on the lane that holds its element, so no lane waits for another and nothing is exchanged:
 *   a decoded position's a wave a (head, chunk) or a tile a (key head, chunk), its chunks' sums added by a lane an element
 *   (▶ `amd_rocm_base__zzprivate_sum_in_order`); a prompt's rows a lane two elements of a wave's 128, adding its chunks'
 *   sums as it walks them (▶ `amd_rocm_base__zzprivate_chunk_walk`). So every mix is nn's body's on the same card to the bit,
 *   and each softmax's sum is nn's over the chunks of the weights the door wrote. */
#define AMD_ROCM_BASE__ZZPRIVATE_CHUNK NN__ATTENTION__SUM_CHUNK
/* `count` chunks' sums `stride` floats apart from `at`, added in order as nn's (▶ nn's `nn_base__attention__sum_in_order`) —
 *   eight loads in flight. */
static __device__ inline float amd_rocm_base__zzprivate_sum_in_order(const float* at, uint64_t stride, uint64_t count) {
    float sum = 0.0f;
    for (uint64_t c0 = 0u; c0 < count; c0 += 8u) {
        float part[8];
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) part[u] = c0 + u < count ? at[(c0 + u) * stride] : 0.0f;
#pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u)
            if (c0 + u < count) sum = nn_base__attention__sum_in_order(sum, c0 + u, part[u]);
    }
    return sum;
}
/* A softmax's sum in chunks, every lane of the block calling it once the weights `ph[0 … length)` are written — a round of
 *   the block's lanes' chunks at a time: a wait, then a lane a chunk adding its terms in order into shared memory, sixteen
 *   read at once; a wait, and every lane adding the round's chunks' sums in order onto the sum of the rounds before, as nn's
 *   (▶ `nn_base__attention__sum_in_order`). Every lane returns the same sum. */
/* A few chunks — a decoded position's, a short row's — staged first: the block's lanes copy the weights into shared memory a
 *   stride apart, and after a wait a lane a chunk adds its terms from there in order, the same additions as from card memory;
 *   a chunk's row padded by a float so the lanes' reads fall in different banks. A lane a chunk walking its terms in card
 *   memory waits for each of its sixteen-load batches in turn, which with a few chunks is the block's time (`MEASURED`
 *   rocprof --stats, node03 card 0, Inkling 2 Mini at 2k, 128 tokens: the sink-bias softmax 0.022 ms a call, 3.0.0's 0.010 —
 *   probe7_c, ▶ the commit). */
#define AMD_ROCM_BASE__ZZPRIVATE_STAGED_CHUNKS 8u
static __device__ inline float amd_rocm_base__zzprivate_chunks_sum_staged(const float* ph, uint64_t length, uint64_t chunks) {
    __shared__ float staged[AMD_ROCM_BASE__ZZPRIVATE_STAGED_CHUNKS][AMD_ROCM_BASE__ZZPRIVATE_CHUNK + 1u];
    __shared__ float sums[AMD_ROCM_BASE__ZZPRIVATE_STAGED_CHUNKS];
    const uint32_t t = (uint32_t)nn__silicon__lane(), n = (uint32_t)nn__silicon__lanes();
    __syncthreads();                                       /* the weights written */
    for (uint64_t i = t; i < length; i += n) staged[i / AMD_ROCM_BASE__ZZPRIVATE_CHUNK][i % AMD_ROCM_BASE__ZZPRIVATE_CHUNK] = ph[i];
    __syncthreads();                                       /* the weights staged */
    if (t < chunks) {
        const uint64_t c0 = t * AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        const uint32_t m = (uint32_t)(length - c0 < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length - c0 : AMD_ROCM_BASE__ZZPRIVATE_CHUNK);
        float part = 0.0f;
        if (m == AMD_ROCM_BASE__ZZPRIVATE_CHUNK) {
#pragma unroll 32
            for (uint32_t i = 0u; i < AMD_ROCM_BASE__ZZPRIVATE_CHUNK; ++i) part = part + staged[t][i];
        } else {
            for (uint32_t i = 0u; i < m; ++i) part = part + staged[t][i];
        }
        sums[t] = part;
    }
    __syncthreads();                                       /* the chunks' sums written */
    float total = 0.0f;
    for (uint64_t k = 0u; k < chunks; ++k) total = nn_base__attention__sum_in_order(total, k, sums[k]);
    __syncthreads();                                       /* read before a next call stages its own */
    return total;
}
static __device__ inline float amd_rocm_base__zzprivate_chunks_sum(const float* ph, uint64_t length) {
    __shared__ float parts[AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE];
    const uint32_t t = (uint32_t)nn__silicon__lane(), n = (uint32_t)nn__silicon__lanes();
    const uint64_t chunks = (length + AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u) / AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
    float total = 0.0f;
    for (uint64_t r0 = 0u; r0 < chunks; r0 += n) {
        __syncthreads();                                   /* the weights written, and the last round's sums read */
        const uint64_t c = r0 + t;
        if (c < chunks) {
            const uint64_t c0 = c * AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
            const uint64_t c1 = length - c0 < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : c0 + AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
            float part = 0.0f;
            for (uint64_t i0 = c0; i0 < c1; i0 += 16u) {        /* sixteen terms in flight, added in order */
                float term[16];
#pragma unroll
                for (uint32_t u = 0u; u < 16u; ++u) term[u] = i0 + u < c1 ? ph[i0 + u] : 0.0f;
#pragma unroll
                for (uint32_t u = 0u; u < 16u; ++u)
                    if (i0 + u < c1) part = part + term[u];
            }
            parts[t] = part;
        }
        __syncthreads();                                   /* the round's sums written */
        const uint64_t m = chunks - r0 < n ? chunks - r0 : n;
        for (uint64_t k = 0u; k < m; ++k) total = nn_base__attention__sum_in_order(total, r0 + k, parts[k]);
    }
    return total;
}
/* A softmax's sum with a sink (Inkling 2's, at a decoded position and its window's rows): eight chunks or fewer staged
 *   (▶ `amd_rocm_base__zzprivate_chunks_sum_staged`), more as any softmax's. Only these kernels take the staging: its shared
 *   memory and registers would cost the others that sum in chunks — the weights, the row softmaxes — a wave a SIMD or more. */
static __device__ inline float amd_rocm_base__zzprivate_sink_chunks_sum(const float* ph, uint64_t length) {
    const uint64_t chunks = (length + AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u) / AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
    if (chunks <= AMD_ROCM_BASE__ZZPRIVATE_STAGED_CHUNKS) return amd_rocm_base__zzprivate_chunks_sum_staged(ph, length, chunks);
    return amd_rocm_base__zzprivate_chunks_sum(ph, length);
}
/* The card memory a decoded position's chunks keep their sums in between a door's launches, a card's: grown as a call
 *   needs more, never shrunk, the card waited for before an old one is released, since a launch still queued may read it.
 *   Null where it cannot be had, and the door is nn's. */
static float* amd_rocm_base__zzprivate_chunk_room(uint64_t floats) {
    static void* at[64];
    static uint64_t held[64];
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 64) return 0;
    if (held[d] < floats) {
        if (at[d]) { (void)sys_amd_rocm_base__device__completed(); sys_amd_rocm_base__memory__free(at[d]); at[d] = 0; held[d] = 0u; }
        void* made = 0;
        if (sys_amd_rocm_base__memory__allocate(&made, (size_t)floats * sizeof(float))) { at[d] = made; held[d] = floats; }
    }
    return (float*)at[d];
}

/* ⭐ ATTENTION'S TWO RESIDUAL PASSES, SPREAD OVER THE BLOCK — nn's `nn__vector__attention_weights` gives a lane a position and sums
 *   its whole dot product alone, reading a key row with lanes two kilobytes apart; `nn__vector__attention_residual_mix` gives a lane
 *   an element of the head and walks every position in turn. `MEASURED` on the 27B at 1000 positions: 0.41 and 0.21 ms
 *   a layer, 20 ms of a 76 ms token, for 4 MB of keys and values a layer. Here, still a block a query head:
 *   · the scores: sixteen lanes a position, each holding `D / 16` of the head's query, so a wave reads four key rows
 *     whole a step, four steps in flight; the sixteen parts summed by shuffles — the products nn's, the order they are
 *     added in the family's. The softmax's largest score is the family's fold, as nn's is, each score is exponentiated
 *     by the lane that wrote it, and their sum is nn's chunks' (▶ `amd_rocm_base__zzprivate_chunks_sum`).
 *   · the mix: in nn's chunks, a wave a (head, chunk) (▶ `amd_rocm_base__zzprivate_attention_chunk_mix`).
 *   Heads of 128 or 256.
 * ⭐ AND THE ONE-CALL PAIR IS THE SAME TWO PASSES: `nn__vector__attention_scores` is the weights divided by their sum, by the lane
 *   that wrote each (`NORM`), and `nn__vector__attention_mix` the mix written as halves rather than into a residual (`HALVES`) —
 *   the 27B's fp16 cache ran nn's bodies, a block a head with a lane a position, and decoded 30 ms a token slower than
 *   the tiered cache over the same positions. */
template <uint32_t D, bool NORM>
static __device__ inline void amd_rocm_base__zzprivate_attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys,
                                                                             uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    const uint32_t PER = D / 16u;                                         /* a lane's halves of a head: 8 or 16 */
    const uint32_t t = (uint32_t)nn__silicon__lane(), sub = t % 16u, slot = t / 16u;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D;
    const float scale = 1.0f / nn__silicon__sqrtf((float)D);
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        const uint16_t* kh = keys + (h / group) * D + sub * PER;
        float* ph = scores + h * length;
        uint32_t qv[PER / 2u];
        const uint32_t* qw = (const uint32_t*)(query + h * D + sub * PER);
#pragma unroll
        for (uint32_t i = 0u; i < PER / 2u; ++i) qv[i] = qw[i];
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t base = slot; base < length; base += 64u) {           /* four positions a lane group in flight */
            uint32_t kv[4][PER / 2u];
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint64_t pos = base + 16u * u < length ? base + 16u * u : base;
                const uint32_t* kw = (const uint32_t*)(kh + pos * row);
#pragma unroll
                for (uint32_t i = 0u; i < PER / 2u; ++i) kv[u][i] = kw[i];
            }
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < PER / 2u; ++i) dot = nn__silicon__dot2(qv[i], kv[u][i], dot);
                for (uint32_t off = 8u; off > 0u; off >>= 1) dot += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(dot, (int)off);
                const uint64_t pos = base + 16u * u;
                if (pos < length) {
                    const float score = dot * scale;
                    if (sub == 0u) ph[pos] = score;
                    top = score > top ? score : top;
                }
            }
        }
        top = nn__silicon__lanes_max(top);
        if (sub == 0u)                         /* each score exponentiated by the lane that wrote it */
            for (uint64_t pos = slot; pos < length; pos += 16u) ph[pos] = nn__silicon__expf(ph[pos] - top);
        const float sum = amd_rocm_base__zzprivate_chunks_sum(ph, length);
        if (NORM) {
            const float inv = 1.0f / sum;
            if (sub == 0u)
                for (uint64_t pos = slot; pos < length; pos += 16u) ph[pos] *= inv;
        } else if (t == 0u) {
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D)] = top;
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 1ull] = sum;
        }
    }
}
/* ⭐ A PROMPT'S MIX, A LANE TWO ELEMENTS OF A HEAD (NN-274, ⚖ 2026-12-14 *"ok go with
 *   256"*) — a wave a (row, head, 128 elements), lane `l` elements `2l, 2l + 1` of the wave's, walking a chunk's positions in
 *   order as nn's body does: `fmaf(w, value, part)` from nought, a position past the door's left out; sixteen positions a
 *   block, their loads in flight together and their weights handed out by readlane. No lane waits for another and nothing
 *   is exchanged. `fetch(pos)` reads the lane's two elements of position `pos` as they are kept — a value row's two halves,
 *   or a coded row's codes — and `expand(raw, pos, v)` makes them floats: the halves, or each `scale · level`. */
#define AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE 128u      /* a wave's elements of a head in the prompt's mixes, two a lane */
template <typename FETCH, typename EXPAND>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_fold16(float (&part)[2], const float* ph, uint64_t p0, FETCH fetch, EXPAND expand) {
    uint32_t raw[16];
    /* lane `i` reads weight `i`, each handed to the wave by readlane */
    const int weights = __builtin_bit_cast(int, ph[p0 + (uint32_t)nn__silicon__lane() % 16u]);
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) raw[i] = fetch(p0 + i);      /* the block's loads first, in flight together */
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        float v[2];
        expand(raw[i], p0 + i, v);
        const float w = __builtin_bit_cast(float, __builtin_amdgcn_readlane(weights, (int)i));
        part[0] = __builtin_fmaf(w, v[0], part[0]);
        part[1] = __builtin_fmaf(w, v[1], part[1]);
    }
}
template <typename FETCH, typename EXPAND>
static __device__ inline void amd_rocm_base__zzprivate_chunk_pair(float (&part)[2], const float* ph, uint64_t t0, uint64_t t1, FETCH fetch, EXPAND expand) {
    part[0] = 0.0f;
    part[1] = 0.0f;
    uint64_t p0 = t0;
    for (; p0 + 16u <= t1; p0 += 16u) amd_rocm_base__zzprivate_fold16(part, ph, p0, fetch, expand);
    for (; p0 < t1; ++p0) {                                 /* the last positions, one at a time */
        float v[2];
        expand(fetch(p0), p0, v);
        const float w = ph[p0];
        part[0] = __builtin_fmaf(w, v[0], part[0]);
        part[1] = __builtin_fmaf(w, v[1], part[1]);
    }
}
/* ⭐ THE MIX IN nn's CHUNKS, A WAVE AN ITEM (NN-274) — a lane holds `D / 64` elements of a head and reads them a 32-bit
 *   word at a time, so a wave reads a value row whole, sixteen positions in flight (eight at heads of 512); each element is
 *   one chain over a chunk's positions in turn, `fmaf(w, value, part)` from nought. A wave is an item — no lane waits for
 *   another:
 *   · a decoded position's mix: a wave a (head, chunk), the chunk's sums into card memory the family keeps (▶
 *     `amd_rocm_base__zzprivate_chunk_room`), then a lane an element adding its head's chunks' sums in order — or, one chunk,
 *     the answer itself;
 *   · a prompt's rows, whose (row, head)s fill the card: a wave a (row, head), adding its chunks' sums in order itself.
 *   The two make each chunk's sum with the one function, so a prompt's rows and its positions a token at a time are the
 *   same bits, and both are nn's body's on this card. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_chunk_part(float* part, const float* ph, const uint16_t* vl, uint64_t row,
                                                                     uint64_t t0, uint64_t t1) {
    constexpr uint32_t PER = D / 64u, WORDS = PER / 2u, F = D >= 512u ? 8u : 16u;
#pragma unroll
    for (uint32_t e = 0u; e < PER; ++e) part[e] = 0.0f;
    for (uint64_t base = t0; base < t1; base += F) {
        uint32_t vv[F][WORDS];
        float wv[F];
#pragma unroll
        for (uint32_t u = 0u; u < F; ++u) {
            const uint64_t pos = base + u < t1 ? base + u : base;
            const uint32_t* vw = (const uint32_t*)(vl + pos * row);
#pragma unroll
            for (uint32_t i = 0u; i < WORDS; ++i) vv[u][i] = vw[i];
            wv[u] = ph[pos];
        }
#pragma unroll
        for (uint32_t u = 0u; u < F; ++u) {
            if (base + u >= t1) break;                      /* the same for every lane of the wave */
#pragma unroll
            for (uint32_t i = 0u; i < WORDS; ++i) {
                part[2u * i] = __builtin_fmaf(wv[u], nn__silicon__half_to_float((uint16_t)(vv[u][i] & 0xFFFFu)), part[2u * i]);
                part[2u * i + 1u] = __builtin_fmaf(wv[u], nn__silicon__half_to_float((uint16_t)(vv[u][i] >> 16)), part[2u * i + 1u]);
            }
        }
    }
}
/* A lane's elements of a head's answer: as halves into `o_h`, or as floats into the residual `res_h`'s sums. */
/* A lane's elements of a head's answer: as halves into `o_h`, or as floats into the residual `res_h`'s sums. */
template <uint32_t D, bool HALVES>
static __device__ inline void amd_rocm_base__zzprivate_chunk_answer(float* res_h, uint16_t* o_h, const float* value, uint32_t lane,
                                                                       unsigned int* overflowed) {
    constexpr uint32_t PER = D / 64u;
#pragma unroll
    for (uint32_t e = 0u; e < PER; ++e) {
        if (HALVES) o_h[lane * PER + e] = nn_base__half__from_float(value[e], overflowed);
        else res_h[2ull + lane * PER + e] = value[e];
    }
}
/* The waves of a launch as items: the block's waves in turn, the grid's blocks. */
#define AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEM ((uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS \
                                            + (uint64_t)__builtin_amdgcn_readfirstlane((uint32_t)nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE))
#define AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEMS ((uint64_t)nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS)
/* A decoded position's mix: a wave a (head, chunk) of `heads` heads — `rows · query_heads`, a row's heads together —
 *   each a query head's `length` weights apart in `scores`, its residual `NN__ATTENTION__RESIDUAL_FLOATS(D)` apart and its
 *   halves `D`; the heads of a chunk side by side, so a key head's group reads its rows while they are in the cache. */
template <uint32_t D, bool HALVES>
static __device__ inline void amd_rocm_base__zzprivate_attention_chunk_mix(float* residual, uint16_t* out, float* room, const float* scores,
                                                                              const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads,
                                                                              uint64_t heads, uint64_t length, uint64_t chunks,
                                                                              unsigned int* overflowed) {
    constexpr uint32_t PER = D / 64u;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D;
    for (uint64_t i = AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEM; i < heads * chunks; i += AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEMS) {
        const uint64_t H = i % heads, c = i / heads, h = H % query_heads, t0 = c * AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        const uint64_t t1 = length - t0 < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : t0 + AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        float part[PER];
        amd_rocm_base__zzprivate_chunk_part<D>(part, scores + H * length, values + (h / group) * D + lane * PER, row, t0, t1);
        if (chunks == 1u) {
            amd_rocm_base__zzprivate_chunk_answer<D, HALVES>(HALVES ? 0 : residual + H * NN__ATTENTION__RESIDUAL_FLOATS(D), HALVES ? out + H * D : 0,
                                                             part, lane, overflowed);
        } else {
#pragma unroll
            for (uint32_t e = 0u; e < PER; ++e) room[(H * chunks + c) * D + lane * PER + e] = part[e];
        }
    }
}
/* ⭐ A DECODED POSITION'S MIX AS A TILE, A BLOCK A (KEY HEAD, CHUNK) — the wave a (head, chunk) above walks its chunk's 256
 *   positions sixteen loads at a time, which a short context leaves latency-bound: `MEASURED` (rocprof over the bench's
 *   BENCH_DECODE_MIX_ONLY, node03) 121 us a launch at Inkling 2's 1,024 positions where the slices took 24.5. Here a block
 *   stages 32 positions of its key head's values at once — every thread's loads in flight together — and the weights of the
 *   head's group beside them, waits, and each thread walks its chains over the 32 from shared memory in turn: the same
 *   chains, `fmaf(w, value, part)` from nought over the chunk's positions in turn, so the same bits; the values read once
 *   for the group. A group of heads by the head's width of at most 2,048 chains, eight a thread; else the waves above.
 *   Where the (key head, chunk)s are fewer than the card's units twice over — a short context — each block takes a slice of
 *   the head's elements, `D / SLICES` of them, and stages only their values: the same chains, more blocks at once. */
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_SPAN 32u          /* positions a stage */
#define AMD_ROCM_BASE__ZZPRIVATE_TILE_CHAINS 8u         /* the most chains a thread */
template <uint32_t D, bool HALVES, uint32_t SLICES>
static __device__ inline void amd_rocm_base__zzprivate_chunk_tile(float* residual, uint16_t* out, float* room, const float* scores,
                                                                     const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads,
                                                                     uint64_t length, uint64_t chunks, unsigned int* overflowed) {
    constexpr uint32_t S = AMD_ROCM_BASE__ZZPRIVATE_TILE_SPAN, CH = AMD_ROCM_BASE__ZZPRIVATE_TILE_CHAINS;
    constexpr uint32_t N = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    __shared__ uint32_t vs[S][D / 2u];                  /* a stage's values, two halves a word */
    __shared__ float ws[N / S][S];                      /* the group's weights for the stage, a head a row (at most N / S) */
    const uint32_t t = (uint32_t)nn__silicon__lane();
    constexpr uint32_t W = D / SLICES, HW = W / 2u;                /* a block's elements of the head, and their words */
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D, chains = group * W;
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * chunks * SLICES; b += nn__silicon__blocks()) {
        const uint64_t slice = b % SLICES, item = b / SLICES;
        const uint64_t g = item % key_value_heads, c = item / key_value_heads, t0 = c * AMD_ROCM_BASE__ZZPRIVATE_CHUNK, e0 = slice * W;
        const uint64_t t1 = length - t0 < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : t0 + AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        const uint16_t* vg = values + g * D + e0;
        float part[CH];
#pragma unroll
        for (uint32_t i = 0u; i < CH; ++i) part[i] = 0.0f;
        for (uint64_t s0 = t0; s0 < t1; s0 += S) {
            const uint32_t n = (uint32_t)(t1 - s0 < S ? t1 - s0 : S);
            constexpr uint32_t WORDS = S * HW / N;                  /* a thread's words of the stage: 1 to 16 */
            uint32_t staged[WORDS];
#pragma unroll
            for (uint32_t i = 0u; i < WORDS; ++i) {             /* every load first, then the stores */
                const uint32_t w = t + N * i, p = w / HW, q = w % HW;
                staged[i] = p < n ? ((const uint32_t*)(vg + (s0 + p) * row))[q] : 0u;
            }
            const uint32_t k = t / S, p = t % S;
            const float weight = k < group && p < n ? scores[(g * group + k) * length + s0 + p] : 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < WORDS; ++i) {
                const uint32_t w = t + N * i;
                vs[w / HW][w % HW] = staged[i];
            }
            if (k < N / S) ws[k][p] = weight;
            __syncthreads();                                              /* the stage in */
            for (uint32_t p2 = 0u; p2 < n; ++p2) {
#pragma unroll
                for (uint32_t i = 0u; i < CH; ++i) {
                    const uint64_t j = t + (uint64_t)N * i;
                    if (j >= chains) break;
                    const uint32_t kk = (uint32_t)(j / W), e = (uint32_t)(j % W), word = vs[p2][e / 2u];
                    const float v = nn__silicon__half_to_float((uint16_t)(e & 1u ? word >> 16 : word & 0xFFFFu));
                    part[i] = __builtin_fmaf(ws[kk][p2], v, part[i]);
                }
            }
            __syncthreads();                                              /* the stage read, before the next is written */
        }
#pragma unroll
        for (uint32_t i = 0u; i < CH; ++i) {
            const uint64_t j = t + (uint64_t)N * i;
            if (j >= chains) break;
            const uint64_t h = g * group + j / W, e = e0 + j % W;
            if (chunks == 1u) {
                if (HALVES) out[h * D + e] = nn_base__half__from_float(part[i], overflowed);
                else residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 2ull + e] = part[i];
            } else room[(h * chunks + c) * D + e] = part[i];
        }
    }
}
/* A wave's (row, head, 128 elements): its chunks in turn, their sums added in order (▶ nn's `nn_base__attention__sum_in_order`),
 *   then lane `l`'s two elements `e0, e0 + 1` of the answer — as halves into `o_h`, or as floats into the residual `res_h`'s
 *   sums. */
template <bool HALVES, typename FETCH, typename EXPAND>
static __device__ inline void amd_rocm_base__zzprivate_chunk_walk(float* res_h, uint16_t* o_h, const float* ph, uint64_t length, uint32_t e0,
                                                                     FETCH fetch, EXPAND expand, unsigned int* overflowed) {
    float part[2], sum[2] = { 0.0f, 0.0f };
    uint64_t c = 0u;
    for (uint64_t t0 = 0u; t0 < length; t0 += AMD_ROCM_BASE__ZZPRIVATE_CHUNK, ++c) {
        const uint64_t t1 = length - t0 < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : t0 + AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        amd_rocm_base__zzprivate_chunk_pair(part, ph, t0, t1, fetch, expand);
#pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) sum[e] = nn_base__attention__sum_in_order(sum[e], c, part[e]);
    }
#pragma unroll
    for (uint32_t e = 0u; e < 2u; ++e) {
        if (HALVES) o_h[e0 + e] = nn_base__half__from_float(sum[e], overflowed);
        else res_h[2ull + e0 + e] = sum[e];
    }
}
/* The fp16 values' fetch and expand for a lane's two elements `e0, e0 + 1` of a head whose value rows are `row` halves
 *   apart: a position's two halves as one word. */
#define AMD_ROCM_BASE__ZZPRIVATE_PAIR_VALUES(vh, row, e0) \
    [&](uint64_t pos) { return *(const uint32_t*)((vh) + pos * (row) + (e0)); }, \
    [&](uint32_t raw, uint64_t pos, float* v) { (void)pos; v[0] = nn__silicon__half_to_float((uint16_t)(raw & 0xFFFFu)); \
                                                v[1] = nn__silicon__half_to_float((uint16_t)(raw >> 16)); }
/* ...then a lane a head's element, its chunks' sums added in order. */
template <uint32_t D, bool HALVES>
static __device__ inline void amd_rocm_base__zzprivate_attention_chunk_add(float* residual, uint16_t* out, const float* room, uint64_t heads,
                                                                              uint64_t chunks, unsigned int* overflowed) {
    for (uint64_t i = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); i < heads * D;
         i += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t H = i / D, e = i % D;
        const float sum = amd_rocm_base__zzprivate_sum_in_order(room + H * chunks * D + e, D, chunks);
        if (HALVES) out[H * D + e] = nn_base__half__from_float(sum, overflowed);
        else residual[H * NN__ATTENTION__RESIDUAL_FLOATS(D) + 2ull + e] = sum;
    }
}
/* ⭐ THE CAUSAL MIX, A ROW AT A TIME AS THE ONE-QUERY MIX — `nn__matrix__attention_causal_mix`, row `r` position `first + r` over the
 *   cache's first `first + r + 1` positions, its weights `p + (r·q_heads + h)·(first + rows)`: a wave a (row, query head, 128
 *   elements), its chunks in turn, their sums added in order (▶ `amd_rocm_base__zzprivate_chunk_walk`), so a prompt's rows and its
 *   positions a token at a time add in one order.
 *   Heads of 128, 256 or 512. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_causal_mix(uint16_t* out, const float* scores, const uint16_t* values,
                                                                                uint64_t query_heads, uint64_t key_value_heads, uint64_t first,
                                                                                uint64_t rows, unsigned int* overflowed) {
    constexpr uint32_t S = D / AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D, span = first + rows;
    for (uint64_t j = AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEM; j < rows * query_heads * S; j += AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEMS) {
        const uint64_t i = j / S, r = i / query_heads, h = i - r * query_heads;
        const uint32_t e0 = (uint32_t)(j % S) * AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE + 2u * lane;
        const uint16_t* vh = values + (h / group) * D;
        amd_rocm_base__zzprivate_chunk_walk<true>(0, out + i * D, scores + i * span, first + r + 1ull, e0,
                                                  AMD_ROCM_BASE__ZZPRIVATE_PAIR_VALUES(vh, row, e0), overflowed);
    }
}
/* ⭐ A KV HEAD'S QUERY HEADS' SCORES AND NOTHING AFTER — `nn__vector__attention_score`, the softmax left to the caller. nn's
 *   body gives a lane a query head and eight positions and walks the whole head alone: at 64 heads on one kv head of 512
 *   over 640 positions that is 20 blocks and 578 us a call (`MEASURED` with rocprof, DeepSeek's chunk on node03,
 *   measurements/2026-10-21_deepseek_attention_kernels_node03.md). Here, as `nn__vector__attention_weights` above, a block a query
 *   head and sixteen lanes a position, each holding `D / 16` of the query, four positions a lane group in flight; the
 *   score `dot · 1/√D` into `p`. The products are nn's; the sixteen parts are summed by shuffles. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_raw_run(float* ph, const uint16_t* qh, const uint16_t* kg, uint64_t row,
                                                                             uint64_t from, uint64_t length) {
    const uint32_t PER = D / 16u;                                         /* a lane's halves of a head: 8, 16 or 32 */
    const uint32_t t = (uint32_t)nn__silicon__lane(), sub = t % 16u, slot = t / 16u;
    const float scale = 1.0f / nn__silicon__sqrtf((float)D);
    const uint16_t* kh = kg + sub * PER;
    uint32_t qv[PER / 2u];
    const uint32_t* qw = (const uint32_t*)(qh + sub * PER);
#pragma unroll
    for (uint32_t i = 0u; i < PER / 2u; ++i) qv[i] = qw[i];
    for (uint64_t base = from + slot; base < length; base += 64u) {        /* four positions a lane group in flight */
        uint32_t kv[4][PER / 2u];
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint64_t pos = base + 16u * u < length ? base + 16u * u : base;
            const uint32_t* kw = (const uint32_t*)(kh + pos * row);
#pragma unroll
            for (uint32_t i = 0u; i < PER / 2u; ++i) kv[u][i] = kw[i];
        }
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            float dot = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < PER / 2u; ++i) dot = nn__silicon__dot2(qv[i], kv[u][i], dot);
            for (uint32_t off = 8u; off > 0u; off >>= 1) dot += AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(dot, (int)off);
            const uint64_t pos = base + 16u * u;
            if (pos < length && sub == 0u) ph[pos] = dot * scale;
        }
    }
}
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_raw_head(float* ph, const uint16_t* qh, const uint16_t* kg, uint64_t row,
                                                                              uint64_t length) {
    amd_rocm_base__zzprivate_attention_raw_run<D>(ph, qh, kg, row, 0u, length);
}
/* ⭐ A DECODED POSITION'S SCORES, A BLOCK A RUN OF A HEAD'S POSITIONS — each score its own dot product, nothing summed across
 *   positions, so a head's positions are runs of `run` (a multiple of 64: four blocks a compute unit, never under 512
 *   positions — `MEASURED` the best of runs from 128 to 4,096 at 1,024, 4,096 and 20,000 positions), a block each, and every score is the whole head's kernel's to the bit: a block a head gave
 *   Inkling 2 Mini's 24 heads 24 of the MI50's 60 CUs, 2.76 ms of a 20,000-position token's 28.2 (`MEASURED` node03
 *   2026-12-02, NN-245). */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_raw(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                                         uint64_t key_value_heads, uint64_t length, uint64_t run) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D, runs = (length + run - 1u) / run;
    for (uint64_t b = nn__silicon__block(); b < query_heads * runs; b += nn__silicon__blocks()) {
        const uint64_t h = b / runs, from = (b - h * runs) * run, to = from + run < length ? from + run : length;
        amd_rocm_base__zzprivate_attention_raw_run<D>(scores + h * length, query + h * D, keys + (h / group) * D, row, from, to);
    }
}
/* ⭐ THE GROUPED SCORES AND THE MIX AS HALVES FOR `rows` QUERIES, EACH OVER KEYS AND VALUES OF ITS OWN (NN-115 ③) — nn's
 *   `scores_grouped_rows` and `mix_rows`: a block a (row, query head), each the one-row kernel's head above, so a
 *   prompt's rows and a position at a time are the same bits; one launch a block of rows, where a launch a row gave the
 *   card a block a head — 64 at GLM's, about one a compute unit. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_raw_rows(float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row,
                                                                              const uint16_t* keys, uint64_t k_row, const uint32_t* lens,
                                                                              uint64_t query_heads, uint64_t key_value_heads, uint64_t rows) {
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D;
    for (uint64_t b = nn__silicon__block(); b < rows * query_heads; b += nn__silicon__blocks()) {
        const uint64_t u = b / query_heads, h = b - u * query_heads, length = (uint64_t)lens[u];
        amd_rocm_base__zzprivate_attention_raw_head<D>(scores + u * p_row + h * length, query + u * q_row + h * D, keys + u * k_row + (h / group) * D,
                                                          row, length);
    }
}
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_mix_rows(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row,
                                                                              const uint16_t* values, uint64_t v_row, const uint32_t* lens,
                                                                              uint64_t query_heads, uint64_t key_value_heads, uint64_t rows,
                                                                              unsigned int* overflowed) {
    constexpr uint32_t S = D / AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D;
    for (uint64_t j = AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEM; j < rows * query_heads * S; j += AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEMS) {
        const uint64_t i = j / S, u = i / query_heads, h = i - u * query_heads, length = (uint64_t)lens[u];
        const uint32_t e0 = (uint32_t)(j % S) * AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE + 2u * lane;
        const uint16_t* vh = values + u * v_row + (h / group) * D;
        amd_rocm_base__zzprivate_chunk_walk<true>(0, out + u * o_row + h * D, scores + u * p_row + h * length, length, e0,
                                                  AMD_ROCM_BASE__ZZPRIVATE_PAIR_VALUES(vh, row, e0), overflowed);
    }
}
/* ⭐ ROWS OF THEIR OWN VALUES IN TWO LAUNCHES — `nn__matrix__attention_mix` over rows each with values of its own (an
 *   indexed attention's gathered positions, a few rows a call): a wave a (row, head, chunk, 128 elements) making the chunk's
 *   sums with `amd_rocm_base__zzprivate_chunk_pair` into card memory the family keeps, then a lane a row's head's element joining its
 *   row's chunks' sums in order — nn's body's bytes, the chunks of every row at once. A wave a (row, head) walking its
 *   own chunks leaves a call of a few rows a few hundred waves, each the whole row in turn (`MEASURED` rocprof, node03, Qwen
 *   4's 4,044-position prompt: 1,079 ms over 1,250 calls, 296 before the chunks). The rows' chunks are counted from the
 *   longest a head's weights have room for, `p_row / query_heads`; a wave past its row's length does nothing. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_rows_chunk_mix(float* room, const float* scores, uint64_t p_row, const uint16_t* values,
                                                                         uint64_t v_row, const uint32_t* lens, uint64_t len0, uint64_t step,
                                                                         uint64_t query_heads, uint64_t key_value_heads, uint64_t rows, uint64_t chunks) {
    constexpr uint32_t S = D / AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D;
    for (uint64_t j = AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEM; j < rows * query_heads * chunks * S; j += AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEMS) {
        const uint64_t i = j / S, c = i % chunks, uh = i / chunks, u = uh / query_heads, h = uh - u * query_heads;
        const uint32_t e0 = (uint32_t)(j % S) * AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE + 2u * lane;
        const uint64_t length = lens ? (uint64_t)lens[u] : len0 + u * step;
        const uint64_t t0 = c * AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        if (t0 >= length) continue;                         /* the same for every lane of the wave */
        const uint64_t t1 = length - t0 < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : t0 + AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        float part[2];
        const uint16_t* vh = values + u * v_row + (h / group) * D;
        amd_rocm_base__zzprivate_chunk_pair(part, scores + u * p_row + h * length, t0, t1, AMD_ROCM_BASE__ZZPRIVATE_PAIR_VALUES(vh, row, e0));
        room[(uh * chunks + c) * D + e0] = part[0];
        room[(uh * chunks + c) * D + e0 + 1u] = part[1];
    }
}
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_rows_chunk_add(uint16_t* out, uint64_t o_row, const float* room, const uint32_t* lens,
                                                                         uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t rows,
                                                                         uint64_t chunks, unsigned int* overflowed) {
    for (uint64_t i = nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); i < rows * query_heads * D;
         i += nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint64_t uh = i / D, e = i % D, u = uh / query_heads, h = uh - u * query_heads;
        const uint64_t mine = ((lens ? (uint64_t)lens[u] : len0 + u * step) + AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u) / AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        const float sum = amd_rocm_base__zzprivate_sum_in_order(room + uh * chunks * D + e, D, mine);
        out[u * o_row + h * D + e] = nn_base__half__from_float(sum, overflowed);
    }
}
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_rows_chunk_mix_launch(float* room, const float* scores, uint64_t p_row,
    const uint16_t* values, uint64_t v_row, const uint32_t* lens, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows, uint64_t chunks) {
    amd_rocm_base__zzprivate_rows_chunk_mix<D>(room, scores, p_row, values, v_row, lens, len0, step, query_heads, key_value_heads, rows, chunks);
}
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_rows_chunk_add_launch(uint16_t* out, uint64_t o_row, const float* room,
    const uint32_t* lens, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t rows, uint64_t chunks, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_rows_chunk_add<D>(out, o_row, room, lens, len0, step, query_heads, rows, chunks, overflowed);
}
/* Rows of their own values in the two launches above: row `u` `lens[u]` positions long — or, `lens` null, `len0 + u · step`
 *   (a window's rows) — over `chunks` chunks at most. False, and nothing launched, where the card memory cannot be had. */
static bool amd_rocm_base__zzprivate_rows_chunk_launch(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                        uint64_t v_row, const uint32_t* lens, uint64_t len0, uint64_t step, uint64_t query_heads,
                                                        uint64_t key_value_heads, uint64_t head_dimension, uint64_t rows, uint64_t chunks,
                                                        unsigned int* overflowed) {
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    float* room = chunks != 0u ? amd_rocm_base__zzprivate_chunk_room(rows * query_heads * chunks * head_dimension) : 0;
    if (!room) return false;
    const void* mix = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_rows_chunk_mix_launch<128u>
                    : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_rows_chunk_mix_launch<256u>
                                             : (const void*)amd_rocm_base__zzprivate_rows_chunk_mix_launch<512u>;
    const void* add = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_rows_chunk_add_launch<128u>
                    : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_rows_chunk_add_launch<256u>
                                             : (const void*)amd_rocm_base__zzprivate_rows_chunk_add_launch<512u>;
    const uint64_t waves = rows * query_heads * chunks * (head_dimension / AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE);
    const uint64_t want = (waves + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &room, &scores, &p_row, &values, &v_row, &lens, &len0, &step, &query_heads, &key_value_heads, &rows, &chunks };
    const size_t sizes[] = { sizeof room, sizeof scores, sizeof p_row, sizeof values, sizeof v_row, sizeof lens, sizeof len0, sizeof step,
                             sizeof query_heads, sizeof key_value_heads, sizeof rows, sizeof chunks };
    nn__silicon__launch(mix, "amd_rocm_base__zzprivate_rows_chunk_mix", blocks, lanes, args, sizes, 12u);
    const uint64_t elements = rows * query_heads * head_dimension, more = (elements + lanes - 1u) / lanes;
    const uint32_t adds = more < NN__KERNELS__BLOCKS_MAX ? (uint32_t)more : NN__KERNELS__BLOCKS_MAX;
    void* aargs[] = { &out, &o_row, &room, &lens, &len0, &step, &query_heads, &rows, &chunks, &overflowed };
    const size_t asizes[] = { sizeof out, sizeof o_row, sizeof room, sizeof lens, sizeof len0, sizeof step, sizeof query_heads, sizeof rows,
                              sizeof chunks, sizeof overflowed };
    nn__silicon__launch(add, "amd_rocm_base__zzprivate_rows_chunk_add", adds, lanes, aargs, asizes, 10u);
    return true;
}
/* The entry points, written out — a head of 128 and of 256 for each, and of 512 for the grouped scores, the mix as
 * halves and the causal mix — so every kernel name has a definition a reader (and the C-subset gate) can find. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_128(float* scores, const uint16_t* query, const uint16_t* keys,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t run) {
    amd_rocm_base__zzprivate_attention_raw<128u>(scores, query, keys, query_heads, key_value_heads, length, run);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_256(float* scores, const uint16_t* query, const uint16_t* keys,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t run) {
    amd_rocm_base__zzprivate_attention_raw<256u>(scores, query, keys, query_heads, key_value_heads, length, run);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_512(float* scores, const uint16_t* query, const uint16_t* keys,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t run) {
    amd_rocm_base__zzprivate_attention_raw<512u>(scores, query, keys, query_heads, key_value_heads, length, run);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_rows_128(float* scores, uint64_t p_row,
    const uint16_t* query, uint64_t q_row, const uint16_t* keys, uint64_t k_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows) {
    amd_rocm_base__zzprivate_attention_raw_rows<128u>(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, rows);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_rows_256(float* scores, uint64_t p_row,
    const uint16_t* query, uint64_t q_row, const uint16_t* keys, uint64_t k_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows) {
    amd_rocm_base__zzprivate_attention_raw_rows<256u>(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, rows);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_raw_rows_512(float* scores, uint64_t p_row,
    const uint16_t* query, uint64_t q_row, const uint16_t* keys, uint64_t k_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows) {
    amd_rocm_base__zzprivate_attention_raw_rows<512u>(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, rows);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_rows_128(uint16_t* out, uint64_t o_row,
    const float* scores, uint64_t p_row, const uint16_t* values, uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_mix_rows<128u>(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_rows_256(uint16_t* out, uint64_t o_row,
    const float* scores, uint64_t p_row, const uint16_t* values, uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_mix_rows<256u>(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_rows_512(uint16_t* out, uint64_t o_row,
    const float* scores, uint64_t p_row, const uint16_t* values, uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
    uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_mix_rows<512u>(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_causal_mix_128(uint16_t* out, const float* scores, const uint16_t* values,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t first, uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_causal_mix<128u>(out, scores, values, query_heads, key_value_heads, first, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_causal_mix_256(uint16_t* out, const float* scores, const uint16_t* values,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t first, uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_causal_mix<256u>(out, scores, values, query_heads, key_value_heads, first, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_causal_mix_512(uint16_t* out, const float* scores, const uint16_t* values,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t first, uint64_t rows, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_causal_mix<512u>(out, scores, values, query_heads, key_value_heads, first, rows, overflowed);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_128(float* scores, float* residual, const uint16_t* query, const uint16_t* keys,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights<128u, false>(scores, residual, query, keys, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_scores_128(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
    uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights<128u, true>(scores, 0, query, keys, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_256(float* scores, float* residual, const uint16_t* query, const uint16_t* keys,
    uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights<256u, false>(scores, residual, query, keys, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_scores_256(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
    uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights<256u, true>(scores, 0, query, keys, query_heads, key_value_heads, length);
}
template <uint32_t D, bool HALVES>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_chunk_mix(float* residual, uint16_t* out, float* room, const float* scores,
    const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads, uint64_t heads, uint64_t length, uint64_t chunks, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_chunk_mix<D, HALVES>(residual, out, room, scores, values, query_heads, key_value_heads, heads, length, chunks, overflowed);
}
template <uint32_t D, bool HALVES>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_chunk_add(float* residual, uint16_t* out, const float* room, uint64_t heads,
    uint64_t chunks, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_chunk_add<D, HALVES>(residual, out, room, heads, chunks, overflowed);
}
template <uint32_t D, bool HALVES, uint32_t SLICES>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_chunk_tile_mix(float* residual, uint16_t* out, float* room,
    const float* scores, const uint16_t* values, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t chunks,
    unsigned int* overflowed) {
    amd_rocm_base__zzprivate_chunk_tile<D, HALVES, SLICES>(residual, out, room, scores, values, query_heads, key_value_heads, length, chunks,
                                                           overflowed);
}
/* A decoded position's mix over `heads` heads (a row's `query_heads`, or rows' side by side): a wave a (head, chunk), then
 * — more than one chunk — a lane an element adding them in order. False, and nothing launched, where the card memory
 * for the chunks' sums cannot be had. */
static bool amd_rocm_base__zzprivate_chunk_launch(bool halves, float* residual, uint16_t* out, const float* scores, const uint16_t* values,
                                                    uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t heads, uint64_t length,
                                                    unsigned int* overflowed) {
    uint64_t chunks = (length + AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u) / AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
    if (chunks == 0u || heads == 0u) return false;
    float* room = 0;
    if (chunks > 1u && !(room = amd_rocm_base__zzprivate_chunk_room(heads * chunks * head_dimension))) return false;
    const void* mix = head_dimension == 128u ? (halves ? (const void*)amd_rocm_base__zzprivate_chunk_mix<128u, true> : (const void*)amd_rocm_base__zzprivate_chunk_mix<128u, false>)
                    : head_dimension == 256u ? (halves ? (const void*)amd_rocm_base__zzprivate_chunk_mix<256u, true> : (const void*)amd_rocm_base__zzprivate_chunk_mix<256u, false>)
                                             : (const void*)amd_rocm_base__zzprivate_chunk_mix<512u, true>;
    const void* add = head_dimension == 128u ? (halves ? (const void*)amd_rocm_base__zzprivate_chunk_add<128u, true> : (const void*)amd_rocm_base__zzprivate_chunk_add<128u, false>)
                    : head_dimension == 256u ? (halves ? (const void*)amd_rocm_base__zzprivate_chunk_add<256u, true> : (const void*)amd_rocm_base__zzprivate_chunk_add<256u, false>)
                                             : (const void*)amd_rocm_base__zzprivate_chunk_add<512u, true>;
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t group = query_heads / key_value_heads;
    if (heads == query_heads && head_dimension <= 256u && group * head_dimension <= (uint64_t)lanes * AMD_ROCM_BASE__ZZPRIVATE_TILE_CHAINS
        && group <= lanes / AMD_ROCM_BASE__ZZPRIVATE_TILE_SPAN) {
        /* a slice of the head's elements a block, down to 32 of them, until the blocks are the card's units twice over */
        static const void* const tiles[2][2][4] = {
            { { (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<128u, false, 1u>, (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<128u, false, 2u>,
                (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<128u, false, 4u>, (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<128u, false, 4u> },
              { (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<128u, true, 1u>, (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<128u, true, 2u>,
                (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<128u, true, 4u>, (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<128u, true, 4u> } },
            { { (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<256u, false, 1u>, (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<256u, false, 2u>,
                (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<256u, false, 4u>, (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<256u, false, 8u> },
              { (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<256u, true, 1u>, (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<256u, true, 2u>,
                (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<256u, true, 4u>, (const void*)amd_rocm_base__zzprivate_chunk_tile_mix<256u, true, 8u> } } };
        const uint64_t units = 2u * amd_rocm_base__zzpackage_compute_units();
        uint32_t level = 0u;                                /* slices 1, 2, 4, 8: a head of 128 at most 4 */
        while (level < (head_dimension == 128u ? 2u : 3u) && key_value_heads * chunks * (1ull << level) < units) ++level;
        const void* tile = tiles[head_dimension == 256u][halves ? 1 : 0][level];
        const uint64_t want = key_value_heads * chunks * (1ull << level);
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &residual, &out, &room, &scores, &values, &query_heads, &key_value_heads, &length, &chunks, &overflowed };
        const size_t sizes[] = { sizeof residual, sizeof out, sizeof room, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads,
                                 sizeof length, sizeof chunks, sizeof overflowed };
        nn__silicon__launch(tile, "amd_rocm_base__zzprivate_chunk_tile_mix", blocks, lanes, args, sizes, 10u);
    } else {
        const uint64_t waves = heads * chunks, want = (waves + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &residual, &out, &room, &scores, &values, &query_heads, &key_value_heads, &heads, &length, &chunks, &overflowed };
        const size_t sizes[] = { sizeof residual, sizeof out, sizeof room, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads,
                                 sizeof heads, sizeof length, sizeof chunks, sizeof overflowed };
        nn__silicon__launch(mix, "amd_rocm_base__zzprivate_chunk_mix", blocks, lanes, args, sizes, 11u);
    }
    if (chunks > 1u) {
        const uint64_t elements = heads * head_dimension, more = (elements + lanes - 1u) / lanes;
        const uint32_t adds = more < NN__KERNELS__BLOCKS_MAX ? (uint32_t)more : NN__KERNELS__BLOCKS_MAX;
        void* aargs[] = { &residual, &out, &room, &heads, &chunks, &overflowed };
        const size_t asizes[] = { sizeof residual, sizeof out, sizeof room, sizeof heads, sizeof chunks, sizeof overflowed };
        nn__silicon__launch(add, "amd_rocm_base__zzprivate_chunk_add", adds, lanes, aargs, asizes, 6u);
    }
    return true;
}
/* Heads of 128 or 256, a whole group of query heads a key head, `q` and `k` / `v` on 4 bytes; anything else is nn's. */
static inline bool amd_rocm_base__zzprivate_attention_fit(const void* first, const void* second, uint64_t query_heads, uint64_t key_value_heads,
                                                             uint64_t head_dimension) {
    return (head_dimension == 128u || head_dimension == 256u) && key_value_heads != 0u && query_heads % key_value_heads == 0u && query_heads != 0u
        && ((uint64_t)(uintptr_t)first) % 4u == 0u && ((uint64_t)(uintptr_t)second) % 4u == 0u;
}
/* ...and the grouped scores and the mix as halves, which take heads of 512 as well — a latent attention's 64 query heads
 * on one kv head of 512 (GLM's, DeepSeek's). */
static inline bool amd_rocm_base__zzprivate_attention_fit_wide(const void* first, const void* second, uint64_t query_heads, uint64_t key_value_heads,
                                                                  uint64_t head_dimension) {
    return (head_dimension == 128u || head_dimension == 256u || head_dimension == 512u) && key_value_heads != 0u && query_heads % key_value_heads == 0u && query_heads != 0u
        && ((uint64_t)(uintptr_t)first) % 4u == 0u && ((uint64_t)(uintptr_t)second) % 4u == 0u;
}
static void nn_amd_rocm_base__vector__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                         uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (!amd_rocm_base__zzprivate_attention_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_base__vector__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_weights_128
                                          : (const void*)amd_rocm_base__zzprivate_attention_weights_256;
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &residual, &query, &keys, &query_heads, &key_value_heads, &length };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof length };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_weights", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 7u);
}
static void nn_amd_rocm_base__vector__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                              uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (!amd_rocm_base__zzprivate_attention_fit(values, values, query_heads, key_value_heads, head_dimension)
        || !amd_rocm_base__zzprivate_chunk_launch(false, residual, 0, scores, values, query_heads, key_value_heads, head_dimension, query_heads, length, 0))
        nn_base__vector__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, length);
}

/* ⭐ nn'S ROW SOFTMAXES (NN-274) — `nn__matrix__attention_softmax`, `…_causal_softmax` and `…_softmax_lengths`, a block a row: its
 *   largest a fold of every lane's, each term `e^(x − largest)` made by a lane a stride apart, their sum nn's chunks and tree
 *   (▶ `amd_rocm_base__zzprivate_chunks_sum`), then each term times `1 / sum` — nn's terms, nn's sum and nn's quotient, so nn's
 *   body's bytes on this card. nn's body makes a chunk's terms on the lane that sums it, so no lane waits for another; at
 *   a prompt's lengths that leaves a block's 256 lanes a few chunks between them (`MEASURED` rocprof, node03, the 35B's
 *   4,044-position prompt: nn's causal softmax 587.5 ms over 160 calls, 42.6 before the chunks). */
static __device__ inline void amd_rocm_base__zzprivate_row_softmax(float* ph, uint64_t length) {
    const uint64_t t = nn__silicon__lane(), n = nn__silicon__lanes();
    float top = -NN__KERNELS__INFINITY;
    for (uint64_t i = t; i < length; i += n) if (ph[i] > top) top = ph[i];
    top = nn__silicon__lanes_max(top);
    for (uint64_t i = t; i < length; i += n) ph[i] = nn__silicon__expf(ph[i] - top);
    const float inv = 1.0f / amd_rocm_base__zzprivate_chunks_sum(ph, length);
    for (uint64_t i = t; i < length; i += n) ph[i] *= inv;
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_softmax_rows(float* scores, uint64_t rows, uint64_t length) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks()) amd_rocm_base__zzprivate_row_softmax(scores + r * length, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_causal_softmax_rows(float* scores, uint64_t query_heads, uint64_t first,
                                                                                                    uint64_t rows) {
    for (uint64_t i = nn__silicon__block(); i < rows * query_heads; i += nn__silicon__blocks())
        amd_rocm_base__zzprivate_row_softmax(scores + i * (first + rows), first + i / query_heads + 1ull);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_softmax_lengths_rows(float* scores, uint64_t p_row, const uint32_t* lens,
                                                                                                     uint64_t heads, uint64_t rows) {
    for (uint64_t b = nn__silicon__block(); b < rows * heads; b += nn__silicon__blocks()) {
        const uint64_t u = b / heads, h = b - u * heads, length = (uint64_t)lens[u];
        amd_rocm_base__zzprivate_row_softmax(scores + u * p_row + h * length, length);
    }
}
static inline uint32_t amd_rocm_base__zzprivate_row_blocks(uint64_t rows) {
    return rows < NN__KERNELS__BLOCKS_MAX ? (uint32_t)rows : NN__KERNELS__BLOCKS_MAX;
}
static void nn_amd_rocm_base__matrix__attention_softmax(float* scores, uint64_t rows, uint64_t length) {
    if (rows == 0u) return;
    void* args[] = { &scores, &rows, &length };
    const size_t sizes[] = { sizeof scores, sizeof rows, sizeof length };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_softmax_rows, "amd_rocm_base__zzprivate_softmax_rows", amd_rocm_base__zzprivate_row_blocks(rows),
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 3u);
}
static void nn_amd_rocm_base__matrix__attention_causal_softmax(float* scores, uint64_t query_heads, uint64_t first, uint64_t rows) {
    if (rows == 0u || query_heads == 0u) return;
    void* args[] = { &scores, &query_heads, &first, &rows };
    const size_t sizes[] = { sizeof scores, sizeof query_heads, sizeof first, sizeof rows };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_causal_softmax_rows, "amd_rocm_base__zzprivate_causal_softmax_rows",
                        amd_rocm_base__zzprivate_row_blocks(rows * query_heads), AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 4u);
}
static void nn_amd_rocm_base__matrix__attention_softmax_lengths(float* scores, uint64_t p_row, const uint32_t* lens, uint64_t heads, uint64_t rows) {
    if (rows == 0u || heads == 0u) return;
    void* args[] = { &scores, &p_row, &lens, &heads, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof lens, sizeof heads, sizeof rows };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_softmax_lengths_rows, "amd_rocm_base__zzprivate_softmax_lengths_rows",
                        amd_rocm_base__zzprivate_row_blocks(rows * heads), AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 5u);
}
/* ⭐ nn'S SOFTMAXES WITH A SINK (NN-274) — `nn__vector__attention_softmax_sink_bias`, `nn__vector__attention_residual_sink_bias` and
 *   `nn__matrix__attention_window_softmax`, a block a row as nn's bodies: each score given its bias as nn's (`x + b`), the
 *   largest a fold of every lane's and the sink's, each term `e^(x − largest)` made by a lane a stride apart, their sum nn's
 *   chunks in order (▶ `amd_rocm_base__zzprivate_sink_chunks_sum`) with the sink's `e^(sink − largest)` added after, then each term
 *   times `1 / sum` — or, for the residual, the largest and the sum kept. nn's terms, nn's sum and nn's quotient, so nn's
 *   bodies' bytes on this card. nn's bodies make a chunk's terms on the lane that sums it, so no lane waits for another; at
 *   a decoded position's lengths that leaves a block's 256 lanes a few chunks between them (`MEASURED` rocprof --stats,
 *   node03 card 0, Inkling 2 Mini's 2k prompt and 128 tokens with the README's setup: nn's sink-bias softmax 0.216 ms a
 *   call against 0.010 before the chunks, the window softmax 4.61 against 0.16 — measurements/2026-12-15_v300_rows_v6_node03.md). */
static __device__ inline float amd_rocm_base__zzprivate_sink_softmax(float* ph, const float* bh, uint64_t from, float sink, uint64_t length,
                                                                       bool divide) {
    const uint64_t t = nn__silicon__lane(), n = nn__silicon__lanes();
    float top = sink;
    for (uint64_t i = t; i < length; i += n) {
        if (bh && i >= from) ph[i] = ph[i] + bh[i - from];
        if (ph[i] > top) top = ph[i];
    }
    top = nn__silicon__lanes_max(top);
    for (uint64_t i = t; i < length; i += n) ph[i] = nn__silicon__expf(ph[i] - top);
    const float sum = amd_rocm_base__zzprivate_sink_chunks_sum(ph, length) + nn__silicon__expf(sink - top);
    if (divide) {
        const float inv = 1.0f / sum;
        for (uint64_t i = t; i < length; i += n) ph[i] *= inv;
    }
    return divide ? 0.0f : top;
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_softmax_sink_bias_rows(float* scores, const float* bias, const uint16_t* sink,
                                                                                                       uint64_t rows, uint64_t length) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks())
        amd_rocm_base__zzprivate_sink_softmax(scores + r * length, bias + r * length, 0u, nn__silicon__half_to_float(sink[r]), length, true);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_window_softmax_rows(float* scores, uint64_t p_row, const uint16_t* sink,
                                                                                                    uint64_t sink_row, uint64_t len0, uint64_t step,
                                                                                                    uint64_t heads, uint64_t rows) {
    for (uint64_t b = nn__silicon__block(); b < rows * heads; b += nn__silicon__blocks()) {
        const uint32_t u = (uint32_t)b / (uint32_t)heads, h = (uint32_t)b - u * (uint32_t)heads;
        const uint64_t length = len0 + (uint64_t)u * step;
        amd_rocm_base__zzprivate_sink_softmax(scores + u * p_row + h * length, 0, 0u, nn__silicon__half_to_float(sink[u * sink_row + h]), length, true);
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_residual_sink_bias_rows(float* scores, float* residual, const float* bias,
                                                                                                        const uint16_t* sink, uint64_t query_heads,
                                                                                                        uint64_t head_dimension, uint64_t first,
                                                                                                        uint64_t length) {
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        float* ph = scores + h * length;
        const float sk = nn__silicon__half_to_float(sink[h]);
        const uint64_t t = nn__silicon__lane(), n = nn__silicon__lanes();
        float top = sk;
        for (uint64_t i = t; i < length; i += n) {
            if (i >= first) ph[i] += bias[h * (length - first) + i - first];
            if (ph[i] > top) top = ph[i];
        }
        top = nn__silicon__lanes_max(top);
        for (uint64_t i = t; i < length; i += n) ph[i] = nn__silicon__expf(ph[i] - top);
        const float sum = amd_rocm_base__zzprivate_sink_chunks_sum(ph, length) + nn__silicon__expf(sk - top);
        if (t == 0u) {
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension)] = top;
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension) + 1ull] = sum;
        }
    }
}
/* …and the two without a bias (DeepSeek-V4's and ERNIE 5.5's sparse and compressed layers): `nn__vector__attention_softmax_sink`,
 *   row `r` with `sink[r]`, and `nn__matrix__attention_softmax_sink`, row `u`'s `heads` rows `lens[u]` long at `p + u·p_row`, head
 *   `h` with `sink[h]` — a block a row, the same softmax as the three above. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_softmax_sink_rows(float* scores, const uint16_t* sink, uint64_t rows,
                                                                                                  uint64_t length) {
    for (uint64_t r = nn__silicon__block(); r < rows; r += nn__silicon__blocks())
        amd_rocm_base__zzprivate_sink_softmax(scores + r * length, 0, 0u, nn__silicon__half_to_float(sink[r]), length, true);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_softmax_sink_lengths_rows(float* scores, uint64_t p_row, const uint32_t* lens,
                                                                                                          const uint16_t* sink, uint64_t heads,
                                                                                                          uint64_t rows) {
    for (uint64_t b = nn__silicon__block(); b < rows * heads; b += nn__silicon__blocks()) {
        const uint64_t u = b / heads, h = b - u * heads, length = (uint64_t)lens[u];
        amd_rocm_base__zzprivate_sink_softmax(scores + u * p_row + h * length, 0, 0u, nn__silicon__half_to_float(sink[h]), length, true);
    }
}
static void nn_amd_rocm_base__vector__attention_softmax_sink(float* scores, const uint16_t* sink, uint64_t rows, uint64_t length) {
    if (rows == 0u || length == 0u) {
        nn_base__vector__attention_softmax_sink(scores, sink, rows, length);
        return;
    }
    void* args[] = { &scores, &sink, &rows, &length };
    const size_t sizes[] = { sizeof scores, sizeof sink, sizeof rows, sizeof length };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_softmax_sink_rows, "amd_rocm_base__zzprivate_softmax_sink_rows",
                        amd_rocm_base__zzprivate_row_blocks(rows), AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 4u);
}
static void nn_amd_rocm_base__matrix__attention_softmax_sink(float* scores, uint64_t p_row, const uint32_t* lens, const uint16_t* sink, uint64_t heads,
                                                              uint64_t rows) {
    if (rows == 0u || heads == 0u) {
        nn_base__matrix__attention_softmax_sink(scores, p_row, lens, sink, heads, rows);
        return;
    }
    void* args[] = { &scores, &p_row, &lens, &sink, &heads, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof lens, sizeof sink, sizeof heads, sizeof rows };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_softmax_sink_lengths_rows, "amd_rocm_base__zzprivate_softmax_sink_lengths_rows",
                        amd_rocm_base__zzprivate_row_blocks(rows * heads), AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 6u);
}
static void nn_amd_rocm_base__vector__attention_softmax_sink_bias(float* scores, const float* bias, const uint16_t* sink, uint64_t rows, uint64_t length) {
    if (rows == 0u || length == 0u) {
        nn_base__vector__attention_softmax_sink_bias(scores, bias, sink, rows, length);
        return;
    }
    void* args[] = { &scores, &bias, &sink, &rows, &length };
    const size_t sizes[] = { sizeof scores, sizeof bias, sizeof sink, sizeof rows, sizeof length };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_softmax_sink_bias_rows, "amd_rocm_base__zzprivate_softmax_sink_bias_rows",
                        amd_rocm_base__zzprivate_row_blocks(rows), AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 5u);
}
static void nn_amd_rocm_base__matrix__attention_window_softmax(float* scores, uint64_t p_row, const uint16_t* sink, uint64_t sink_row, uint64_t len0,
                                                                uint64_t step, uint64_t heads, uint64_t rows) {
    if (rows == 0u || heads == 0u) {
        nn_base__matrix__attention_window_softmax(scores, p_row, sink, sink_row, len0, step, heads, rows);
        return;
    }
    void* args[] = { &scores, &p_row, &sink, &sink_row, &len0, &step, &heads, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof sink, sizeof sink_row, sizeof len0, sizeof step, sizeof heads, sizeof rows };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_window_softmax_rows, "amd_rocm_base__zzprivate_window_softmax_rows",
                        amd_rocm_base__zzprivate_row_blocks(rows * heads), AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 8u);
}
static void nn_amd_rocm_base__vector__attention_residual_sink_bias(float* scores, float* residual, const float* bias, const uint16_t* sink,
                                                                     uint64_t query_heads, uint64_t head_dimension, uint64_t first, uint64_t length) {
    if (query_heads == 0u || length == 0u || first > length) {
        nn_base__vector__attention_residual_sink_bias(scores, residual, bias, sink, query_heads, head_dimension, first, length);
        return;
    }
    void* args[] = { &scores, &residual, &bias, &sink, &query_heads, &head_dimension, &first, &length };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof bias, sizeof sink, sizeof query_heads, sizeof head_dimension, sizeof first,
                             sizeof length };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_residual_sink_bias_rows, "amd_rocm_base__zzprivate_residual_sink_bias_rows",
                        amd_rocm_base__zzprivate_row_blocks(query_heads), AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 8u);
}

static void nn_amd_rocm_base__vector__attention_scores(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                        uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (!amd_rocm_base__zzprivate_attention_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_base__vector__attention_scores(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_scores_128
                                          : (const void*)amd_rocm_base__zzprivate_attention_scores_256;
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &length };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof length };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_scores", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 6u);
}
/* ⭐ A DECODED POSITION'S MIX AS HALVES, A BLOCK A (HEAD, 64 ELEMENTS) — `nn__vector__attention_mix` in one launch: a lane an
 *   element, the block's eight waves a chunk each in turn, each chunk's chain `fmaf(w, value, part)` from nought over its positions in
 *   order, 32 of them in flight; a round of the waves' chunks staged in shared memory and, after a wait, added in order by
 *   the first wave onto the sum of the rounds before (▶ nn's `nn_base__attention__sum_in_order`). nn's terms and nn's
 *   order, so nn's body's bytes; the chunks' sums never leave the block, where a launch a (key head, chunk) kept them in
 *   card memory for a second launch to add (`MEASURED` rocprof --stats, node03 card 0, Inkling 2 Mini at 2k, 128 tokens:
 *   the two launches 244 ms against 196 for 3.0.0's one-launch slices, measurements/2026-12-15_v300_rows_v6_node03.md). */
#define AMD_ROCM_BASE__ZZPRIVATE_SLICE_FLIGHT 32u
#define AMD_ROCM_BASE__ZZPRIVATE_SLICE_WAVES 8u           /* a block's waves: a round of eight chunks, 2,048 positions */
#define AMD_ROCM_BASE__ZZPRIVATE_SLICE_BOUNDS __launch_bounds__(512)   /* the block's eight waves */
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_SLICE_BOUNDS void amd_rocm_base__zzprivate_chunk_slices(uint16_t* out, const float* scores, const uint16_t* values,
                                                                                             uint64_t query_heads, uint64_t key_value_heads, uint64_t length,
                                                                                             unsigned int* overflowed) {
    constexpr uint32_t F = AMD_ROCM_BASE__ZZPRIVATE_SLICE_FLIGHT, W = AMD_ROCM_BASE__ZZPRIVATE_WAVE, R = AMD_ROCM_BASE__ZZPRIVATE_SLICE_WAVES;
    __shared__ float parts[AMD_ROCM_BASE__ZZPRIVATE_SLICE_WAVES][AMD_ROCM_BASE__ZZPRIVATE_WAVE];
    const uint32_t t = (uint32_t)nn__silicon__lane(), l = t % W, w = __builtin_amdgcn_readfirstlane(t / W);
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D, slices = D / W;
    const uint64_t chunks = (length + AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u) / AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
    for (uint64_t b = nn__silicon__block(); b < query_heads * slices; b += nn__silicon__blocks()) {
        const uint64_t h = b / slices, e0 = (b - h * slices) * W;
        const float* ph = scores + h * length;
        const uint16_t* vl = values + (h / group) * D + e0 + l;
        float total = 0.0f;
        for (uint64_t r0 = 0u; r0 < chunks; r0 += R) {
            const uint64_t c = r0 + w;
            float part = 0.0f;
            if (c < chunks) {                                    /* the same for every lane of the wave */
                const uint64_t t0 = c * AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
                const uint64_t t1 = length - t0 < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : t0 + AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
                for (uint64_t base = t0; base < t1; base += F) {
                    uint16_t vv[F];
                    float wv[F];
#pragma unroll
                    for (uint32_t u = 0u; u < F; ++u) {
                        const uint64_t pos = base + u < t1 ? base + u : base;
                        vv[u] = vl[pos * row];
                        wv[u] = ph[pos];
                    }
                    if (base + F <= t1) {
#pragma unroll
                        for (uint32_t u = 0u; u < F; ++u) part = __builtin_fmaf(wv[u], nn__silicon__half_to_float(vv[u]), part);
                    } else {
#pragma unroll
                        for (uint32_t u = 0u; u < F; ++u)
                            if (base + u < t1) part = __builtin_fmaf(wv[u], nn__silicon__half_to_float(vv[u]), part);
                    }
                }
            }
            parts[w][l] = part;
            __syncthreads();                                     /* the round's chunks' sums staged */
            if (w == 0u) {
                const uint64_t m = chunks - r0 < R ? chunks - r0 : R;
                for (uint64_t k = 0u; k < m; ++k) total = nn_base__attention__sum_in_order(total, r0 + k, parts[k][l]);
            }
            __syncthreads();                                     /* read before the next round's are written */
        }
        if (w == 0u) out[h * D + e0 + l] = nn_base__half__from_float(total, overflowed);
    }
}
static void nn_amd_rocm_base__vector__attention_mix(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                     uint64_t key_value_heads, uint64_t head_dimension, uint64_t length, unsigned int* overflowed) {
    if (length == 0u || !amd_rocm_base__zzprivate_attention_fit_wide(values, values, query_heads, key_value_heads, head_dimension)) {
        nn_base__vector__attention_mix(out, scores, values, query_heads, key_value_heads, head_dimension, length, overflowed);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_chunk_slices<128u>
                       : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_chunk_slices<256u>
                                                : (const void*)amd_rocm_base__zzprivate_chunk_slices<512u>;
    const uint64_t slices = query_heads * (head_dimension / AMD_ROCM_BASE__ZZPRIVATE_WAVE);                 /* a block a slice of a head */
    const uint32_t blocks = slices < NN__KERNELS__BLOCKS_MAX ? (uint32_t)slices : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &scores, &values, &query_heads, &key_value_heads, &length, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads, sizeof length, sizeof overflowed };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_chunk_slices", blocks, AMD_ROCM_BASE__ZZPRIVATE_SLICE_WAVES * AMD_ROCM_BASE__ZZPRIVATE_WAVE,
                        args, sizes, 7u);
}
static void nn_amd_rocm_base__matrix__attention_causal_mix(uint16_t* out, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                            uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows,
                                                            unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_attention_fit_wide(values, values, query_heads, key_value_heads, head_dimension)) {
        nn_base__matrix__attention_causal_mix(out, scores, values, query_heads, key_value_heads, head_dimension, first, rows, overflowed);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_causal_mix_128
                       : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_attention_causal_mix_256
                                          : (const void*)amd_rocm_base__zzprivate_attention_causal_mix_512;
    const uint64_t n = (rows * query_heads * (head_dimension / AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE) + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u)
                       / AMD_ROCM_BASE__ZZPRIVATE_ROWS;                                  /* a wave a row's head's 128 elements */
    const uint32_t blocks = n < NN__KERNELS__BLOCKS_MAX ? (uint32_t)n : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &scores, &values, &query_heads, &key_value_heads, &first, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof scores, sizeof values, sizeof query_heads, sizeof key_value_heads, sizeof first, sizeof rows, sizeof overflowed };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_causal_mix", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 8u);
}
/* ⭐ A PROMPT'S GROUPED CAUSAL SCORES IN TILES (NN-114) — nn's grouped causal scores give a lane 4 query rows by 8 keys
 *   straight from memory; here a kv head's work is the GEMM it is: its rows each query row's heads of the group, its
 *   columns the key positions, summed over the head's width — 64 rows by 64 positions a block, the width 64 columns at a
 *   time staged in shared memory as the expert GEMM's tiles are (▶ expert.cuh), a lane 4 rows by 4 positions 16 apart. A
 *   tile no row of which reaches its first position is not run; inside one, a position past its row's is not written. Each
 *   dot is nn's: one chain of `dot2` over the width's pairs in order, then the scale — so the scores are nn's generic
 *   kernel's to the bit (the bench's case). (The 27B's 2,000-position prompt: 0.43 s of its 10.2 s in nn's.) */
#define AMD_ROCM_BASE__ZZPRIVATE_CS_KT 64u
/* One 64 × 64 tile of the scores — kv head `g`, query rows `mi`, positions `ni` — staged through `qs` and `ks`. */
static __device__ inline void amd_rocm_base__zzprivate_scores_tile(float* p, const uint16_t* q, const uint16_t* k, uint64_t q_heads,
                                                                      uint64_t kv_heads, uint64_t head_dim, uint64_t first, uint64_t rows,
                                                                      uint64_t g, uint64_t mi, uint64_t ni,
                                                                      uint32_t (*qs)[AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u],
                                                                      uint32_t (*ks)[AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u]) {
    const uint32_t t = (uint32_t)nn__silicon__lane(), n = (uint32_t)nn__silicon__lanes();
    const uint32_t tr = (t / 16u) * 4u, tp = t % 16u;
    const uint64_t group = q_heads / kv_heads, span_all = first + rows, krow = kv_heads * head_dim;
    const uint64_t M = rows * group;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dim);
    {
        const uint64_t m0 = mi * 64u, n0 = ni * 64u;
        float sum[4][4];
        for (uint32_t a = 0u; a < 4u; ++a)
            for (uint32_t c = 0u; c < 4u; ++c) sum[a][c] = 0.0f;
        for (uint64_t k0 = 0u; k0 < head_dim; k0 += AMD_ROCM_BASE__ZZPRIVATE_CS_KT) {
            /* a slice: 64 query rows and 64 keys, eight halves an item, two items a lane */
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t i = t + n * h, r = i / 8u, c = (i % 8u) * 4u;
                uint4 qv = make_uint4(0u, 0u, 0u, 0u), kv = make_uint4(0u, 0u, 0u, 0u);
                const uint64_t m = m0 + r, pos = n0 + r;
                if (m < M)
                    qv = *(const uint4*)(const void*)(q + ((m / group) * q_heads + g * group + m % group) * head_dim + k0 + 2u * c);
                if (pos < span_all)
                    kv = *(const uint4*)(const void*)(k + pos * krow + g * head_dim + k0 + 2u * c);
                qs[r][c] = qv.x; qs[r][c + 1u] = qv.y; qs[r][c + 2u] = qv.z; qs[r][c + 3u] = qv.w;
                ks[r][c] = kv.x; ks[r][c + 1u] = kv.y; ks[r][c + 2u] = kv.z; ks[r][c + 3u] = kv.w;
            }
            __syncthreads();
            for (uint32_t c = 0u; c < AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u; ++c) {
                uint32_t qv[4], kv[4];
                for (uint32_t a = 0u; a < 4u; ++a) qv[a] = qs[tr + a][c];
                for (uint32_t j = 0u; j < 4u; ++j) kv[j] = ks[tp + 16u * j][c];
                for (uint32_t a = 0u; a < 4u; ++a)
                    for (uint32_t j = 0u; j < 4u; ++j) sum[a][j] = nn__silicon__dot2(qv[a], kv[j], sum[a][j]);
            }
            __syncthreads();
        }
        for (uint32_t a = 0u; a < 4u; ++a) {
            const uint64_t m = m0 + tr + a;
            if (m >= M) continue;
            const uint64_t r = m / group, h = g * group + m % group;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint64_t pos = n0 + tp + 16u * j;
                if (pos <= first + r) p[(r * q_heads + h) * span_all + pos] = sum[a][j] * scale;
            }
        }
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_causal_scores_tile(
        float* scores, const uint16_t* q, const uint16_t* key, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t first,
        uint64_t rows) {
    __shared__ uint32_t qs[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    __shared__ uint32_t ks[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    const uint64_t group = query_heads / key_value_heads, M = rows * group, mt = (M + 63u) / 64u, nt = (first + rows + 63u) / 64u;
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * mt * nt; b += nn__silicon__blocks()) {
        const uint64_t g = b / (mt * nt), mi = (b / nt) % mt, ni = b % nt;
        const uint64_t last = (mi * 64u + 63u < M ? mi * 64u + 63u : M - 1u) / group;     /* the tile's last query row */
        if (ni * 64u > first + last) continue;                                           /* past every row's reach */
        amd_rocm_base__zzprivate_scores_tile(scores, q, key, query_heads, key_value_heads, head_dimension, first, rows, g, mi, ni, qs, ks);
    }
}
/* ⭐ THE GROUPED SCORES OF `rows` QUERIES, EACH OVER `lens[u]` KEYS OF ITS OWN, IN THE SAME TILES (NN-115 ③): row `u` a
 *   query of the tile above at `first = lens[u] − 1` — every query head of a kv head against every key, a block a 64 × 64
 *   tile — so each score is nn's generic kernel's, and a row's keys are read once for all 64 heads of GLM's latent. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_scores_tile_rows(
        float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row, const uint16_t* key, uint64_t k_row, const uint32_t* lens,
        uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t most, uint64_t rows) {
    __shared__ uint32_t qs[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    __shared__ uint32_t ks[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    const uint64_t mt = (query_heads / key_value_heads + 63u) / 64u, nt = (most + 63u) / 64u, per = key_value_heads * mt * nt;
    for (uint64_t b = nn__silicon__block(); b < rows * per; b += nn__silicon__blocks()) {
        const uint64_t u = b / per, rest = b - u * per, length = (uint64_t)lens[u];
        const uint64_t g = rest / (mt * nt), mi = (rest / nt) % mt, ni = rest % nt;
        if (length == 0u || ni * 64u >= length) continue;
        amd_rocm_base__zzprivate_scores_tile(scores + u * p_row, query + u * q_row, key + u * k_row, query_heads, key_value_heads, head_dimension, length - 1u, 1u,
                                               g, mi, ni, qs, ks);
    }
}
/* Through the tile where every query and key row starts on sixteen bytes and the width is whole slices of 64; else nn's. */
static void nn_amd_rocm_base__matrix__attention_causal_scores_grouped(float* scores, const uint16_t* query, const uint16_t* keys,
                                                                       uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                       uint64_t first, uint64_t rows) {
    if (rows == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension % AMD_ROCM_BASE__ZZPRIVATE_CS_KT != 0u
        || ((uint64_t)(uintptr_t)query) % 16u != 0u || ((uint64_t)(uintptr_t)keys) % 16u != 0u) {
        nn_base__matrix__attention_causal_scores_grouped(scores, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    const uint64_t tiles = key_value_heads * ((rows * (query_heads / key_value_heads) + 63u) / 64u) * ((first + rows + 63u) / 64u);
    const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &head_dimension, &first, &rows };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof first, sizeof rows };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_causal_scores_tile, "amd_rocm_base__zzprivate_causal_scores_tile",
                        blocks, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 8u);
}
/* Whether the tile takes a query's grouped scores: a latent's heads of 512, at least 32 query heads a kv head, every query
 * and key row on sixteen bytes — GLM's and DeepSeek's latent attention, whose 64 heads then read each key once. A query
 * alone takes it from 256 keys: `MEASURED` (test/src_gemv_27b_bench.cpp, BENCH_ATTENTION_ONLY, one MI50) at 2,048 keys 57
 * us against the kernel above's 197, at 640 53 against 72, at 37 52 against 22. */
#define AMD_ROCM_BASE__ZZPRIVATE_SCORES_TILE_FROM 256u
static inline bool amd_rocm_base__zzprivate_scores_tile_fit(const uint16_t* query, const uint16_t* key, uint64_t query_heads, uint64_t key_value_heads,
                                                               uint64_t head_dimension) {
    return head_dimension == 512u && key_value_heads != 0u && query_heads % key_value_heads == 0u && query_heads / key_value_heads >= 32u
        && ((uint64_t)(uintptr_t)query) % 16u == 0u && ((uint64_t)(uintptr_t)key) % 16u == 0u;
}
/* ⭐ THE GROUPED SCORES AT A SMALL HEAD — `nn__vector__attention_score` at heads of 8 to 64 halves: Inkling 2's position bias,
 *   24 query heads of 16 (its rank) on one kv head, over the cache's positions. nn's body gives a lane a query head and
 *   eight positions, so at a group of 24 a wave is a third idle and each lane walks its eight key rows one after another:
 *   `MEASURED` (rocprof on the model, node03's MI50) 21 µs a call at some 46 positions. Here a wave is a block, and 64
 *   positions of one kv head: a lane reads its key row once (`G` reads of 16 bytes) and scores it against each query head
 *   of the group, whose row is the same for the whole wave and is read through the scalar unit, as kernels.cuh's
 *   `scalar_half` reads (the query was written by an earlier launch). Each dot is nn's — `dot2` over the head's pairs in
 *   their order, from zero, then times 1/√D — so the scores are nn's body's to the bit on the same card. `MEASURED` (the
 *   door bench, node03): at 24 heads of 16 over 46 positions 7.2 µs back to back for nn's body's 19.8, over 1,024 7.0 for
 *   20.6; its outputs the bytes of nn's body on the card at every shape it asks; the model's answers the same digits
 *   (measurements/2026-11-24_nn207_inkling2_rates_node03.md ⑪). `G` groups of eight a head: 1, 2, 4 or 8. */
template <uint32_t G>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_scores_small(float* scores, const uint16_t* query, const uint16_t* key,
                                                                                                    uint64_t query_heads, uint64_t key_value_heads,
                                                                                                    uint64_t length) {
    const uint64_t D = 8u * G, group = query_heads / key_value_heads, row = key_value_heads * D;
    const uint64_t waves = (length + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;   /* a kv head's */
    const float scale = 1.0f / nn__silicon__sqrtf((float)D);
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * waves; b += nn__silicon__blocks()) {
        const uint64_t g = b / waves, pos = (b - g * waves) * AMD_ROCM_BASE__ZZPRIVATE_WAVE + nn__silicon__lane();
        const bool in = pos < length;
        const uint4* kr = (const uint4*)(const void*)(key + (in ? pos : 0u) * row + g * D);
        uint4 kv[G];
#pragma unroll
        for (uint32_t j = 0u; j < G; ++j) kv[j] = kr[j];
        for (uint64_t hg = 0u; hg < group; ++hg) {
            const uint64_t h = g * group + hg;
            const __attribute__((address_space(4))) uint32_t* qr = (const __attribute__((address_space(4))) uint32_t*)(const void*)(query + h * D);
            float dot = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < G; ++j) {
                dot = nn__silicon__dot2(qr[4u * j], kv[j].x, dot);
                dot = nn__silicon__dot2(qr[4u * j + 1u], kv[j].y, dot);
                dot = nn__silicon__dot2(qr[4u * j + 2u], kv[j].z, dot);
                dot = nn__silicon__dot2(qr[4u * j + 3u], kv[j].w, dot);
            }
            if (in) scores[h * length + pos] = dot * scale;
        }
    }
}
/* …and the same for `rows` queries, each over keys of its own — nn's `nn__matrix__attention_score` at heads of 8 to 64 halves
 *   (ERNIE 5.5's rotary scores, 64 heads of 64 over each prompt row's chosen positions): a block a row's 64 positions of one
 *   kv head, row `u`'s query at `query + u·q_row`, its `lens[u]` keys at `key + u·k_row`, its scores at `scores + u·p_row`, a
 *   query head's `lens[u]` apart. Each dot the kernel above's, so every row's scores are its one-row call's bits. */
template <uint32_t G>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_scores_small_rows(float* scores, uint64_t p_row, const uint16_t* query,
                                                                                                         uint64_t q_row, const uint16_t* key, uint64_t k_row,
                                                                                                         const uint32_t* lens, uint64_t query_heads,
                                                                                                         uint64_t key_value_heads, uint64_t most,
                                                                                                         uint64_t rows) {
    const uint64_t D = 8u * G, group = query_heads / key_value_heads, row = key_value_heads * D;
    const uint64_t waves = (most + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE;   /* a row's kv head's */
    const uint64_t per = key_value_heads * waves;
    const float scale = 1.0f / nn__silicon__sqrtf((float)D);
    for (uint64_t b = nn__silicon__block(); b < rows * per; b += nn__silicon__blocks()) {
        const uint64_t u = b / per, rest = b - u * per, g = rest / waves, length = (uint64_t)lens[u];
        const uint64_t pos = (rest - g * waves) * AMD_ROCM_BASE__ZZPRIVATE_WAVE + nn__silicon__lane();
        if ((rest - g * waves) * AMD_ROCM_BASE__ZZPRIVATE_WAVE >= length) continue;
        const bool in = pos < length;
        const uint4* kr = (const uint4*)(const void*)(key + u * k_row + (in ? pos : 0u) * row + g * D);
        uint4 kv[G];
#pragma unroll
        for (uint32_t j = 0u; j < G; ++j) kv[j] = kr[j];
        for (uint64_t hg = 0u; hg < group; ++hg) {
            const uint64_t h = g * group + hg;
            const __attribute__((address_space(4))) uint32_t* qr =
                (const __attribute__((address_space(4))) uint32_t*)(const void*)(query + u * q_row + h * D);
            float dot = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < G; ++j) {
                dot = nn__silicon__dot2(qr[4u * j], kv[j].x, dot);
                dot = nn__silicon__dot2(qr[4u * j + 1u], kv[j].y, dot);
                dot = nn__silicon__dot2(qr[4u * j + 2u], kv[j].z, dot);
                dot = nn__silicon__dot2(qr[4u * j + 3u], kv[j].w, dot);
            }
            if (in) scores[u * p_row + h * length + pos] = dot * scale;
        }
    }
}
static void nn_amd_rocm_base__vector__attention_score(float* scores, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                                uint64_t key_value_heads, uint64_t head_dimension, uint64_t length) {
    if (length >= AMD_ROCM_BASE__ZZPRIVATE_SCORES_TILE_FROM && amd_rocm_base__zzprivate_scores_tile_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_amd_rocm_base__matrix__attention_causal_scores_grouped(scores, query, keys, query_heads, key_value_heads, head_dimension, length - 1u, 1u);
        return;
    }
    if ((head_dimension == 8u || head_dimension == 16u || head_dimension == 32u || head_dimension == 64u) && key_value_heads != 0u && query_heads != 0u
     && query_heads % key_value_heads == 0u && length != 0u && ((uint64_t)(uintptr_t)query) % 16u == 0u && ((uint64_t)(uintptr_t)keys) % 16u == 0u) {
        const void* kernel = head_dimension == 8u  ? (const void*)amd_rocm_base__zzprivate_scores_small<1u>
                           : head_dimension == 16u ? (const void*)amd_rocm_base__zzprivate_scores_small<2u>
                           : head_dimension == 32u ? (const void*)amd_rocm_base__zzprivate_scores_small<4u>
                           :                   (const void*)amd_rocm_base__zzprivate_scores_small<8u>;
        const uint64_t want = key_value_heads * ((length + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &length };
        const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof length };
        nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_scores_small", blocks, AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 6u);
        return;
    }
    if (!amd_rocm_base__zzprivate_attention_fit_wide(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_base__vector__attention_score(scores, query, keys, query_heads, key_value_heads, head_dimension, length);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_raw_128
                       : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_attention_raw_256
                                          : (const void*)amd_rocm_base__zzprivate_attention_raw_512;
    const uint64_t blocks_want = 4u * amd_rocm_base__zzpackage_compute_units();       /* four blocks a CU, runs of 512 or more */
    uint64_t run = ((length * query_heads + blocks_want - 1u) / blocks_want + 63u) / 64u * 64u;
    if (run < 512u) run = 512u;
    const uint64_t runs = query_heads * ((length + run - 1u) / run);
    const uint32_t blocks = runs < NN__KERNELS__BLOCKS_MAX ? (uint32_t)runs : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &query, &keys, &query_heads, &key_value_heads, &length, &run };
    const size_t sizes[] = { sizeof scores, sizeof query, sizeof keys, sizeof query_heads, sizeof key_value_heads, sizeof length, sizeof run };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_raw", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 7u);
}
/* The rows forms where the one-row kernels fit, every row's queries, keys and values on 4 bytes as the first's; else nn's. */
static void nn_amd_rocm_base__matrix__attention_score(float* scores, uint64_t p_row, const uint16_t* query, uint64_t q_row,
                                                                     const uint16_t* keys, uint64_t k_row, const uint32_t* lens,
                                                                     uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t most,
                                                                     uint64_t rows) {
    if (rows != 0u && most != 0u && q_row % 8u == 0u && k_row % 8u == 0u
        && amd_rocm_base__zzprivate_scores_tile_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        const uint64_t tiles = rows * key_value_heads * ((query_heads / key_value_heads + 63u) / 64u) * ((most + 63u) / 64u);
        const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &scores, &p_row, &query, &q_row, &keys, &k_row, &lens, &query_heads, &key_value_heads, &head_dimension, &most, &rows };
        const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof q_row, sizeof keys, sizeof k_row, sizeof lens, sizeof query_heads,
                                 sizeof key_value_heads, sizeof head_dimension, sizeof most, sizeof rows };
        nn__silicon__launch((const void*)amd_rocm_base__zzprivate_scores_tile_rows, "amd_rocm_base__zzprivate_scores_tile_rows",
                            blocks, AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 12u);
        return;
    }
    if ((head_dimension == 8u || head_dimension == 16u || head_dimension == 32u || head_dimension == 64u) && key_value_heads != 0u && query_heads != 0u
     && query_heads % key_value_heads == 0u && rows != 0u && most != 0u && q_row % 8u == 0u && k_row % 8u == 0u
     && ((uint64_t)(uintptr_t)query) % 16u == 0u && ((uint64_t)(uintptr_t)keys) % 16u == 0u) {
        const void* kernel = head_dimension == 8u  ? (const void*)amd_rocm_base__zzprivate_scores_small_rows<1u>
                           : head_dimension == 16u ? (const void*)amd_rocm_base__zzprivate_scores_small_rows<2u>
                           : head_dimension == 32u ? (const void*)amd_rocm_base__zzprivate_scores_small_rows<4u>
                           :                   (const void*)amd_rocm_base__zzprivate_scores_small_rows<8u>;
        const uint64_t want = rows * key_value_heads * ((most + AMD_ROCM_BASE__ZZPRIVATE_WAVE - 1u) / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &scores, &p_row, &query, &q_row, &keys, &k_row, &lens, &query_heads, &key_value_heads, &most, &rows };
        const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof q_row, sizeof keys, sizeof k_row, sizeof lens, sizeof query_heads,
                                 sizeof key_value_heads, sizeof most, sizeof rows };
        nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_scores_small_rows", blocks, AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 11u);
        return;
    }
    if (rows == 0u || q_row % 2u != 0u || k_row % 2u != 0u
        || !amd_rocm_base__zzprivate_attention_fit_wide(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_base__matrix__attention_score(scores, p_row, query, q_row, keys, k_row, lens, query_heads, key_value_heads, head_dimension, most, rows);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_raw_rows_128
                       : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_attention_raw_rows_256
                                          : (const void*)amd_rocm_base__zzprivate_attention_raw_rows_512;
    const uint64_t n = rows * query_heads;
    const uint32_t blocks = n < NN__KERNELS__BLOCKS_MAX ? (uint32_t)n : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &p_row, &query, &q_row, &keys, &k_row, &lens, &query_heads, &key_value_heads, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof q_row, sizeof keys, sizeof k_row, sizeof lens, sizeof query_heads,
                             sizeof key_value_heads, sizeof rows };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_raw_rows", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 10u);
}
static void nn_amd_rocm_base__matrix__attention_mix(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                          uint64_t v_row, const uint32_t* lens, uint64_t query_heads, uint64_t key_value_heads,
                                                          uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    if (rows == 0u || v_row % 2u != 0u || !amd_rocm_base__zzprivate_attention_fit_wide(values, values, query_heads, key_value_heads, head_dimension)) {
        nn_base__matrix__attention_mix(out, o_row, scores, p_row, values, v_row, lens, query_heads, key_value_heads, head_dimension, rows, overflowed);
        return;
    }
    const uint64_t chunks = (p_row / query_heads + AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u) / AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
    if (amd_rocm_base__zzprivate_rows_chunk_launch(out, o_row, scores, p_row, values, v_row, lens, 0u, 0u, query_heads, key_value_heads, head_dimension,
                                                   rows, chunks, overflowed))
        return;
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_mix_rows_128
                       : head_dimension == 256u ? (const void*)amd_rocm_base__zzprivate_attention_mix_rows_256
                                          : (const void*)amd_rocm_base__zzprivate_attention_mix_rows_512;
    const uint64_t n = (rows * query_heads * (head_dimension / AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE) + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u)
                       / AMD_ROCM_BASE__ZZPRIVATE_ROWS;                                  /* a wave a row's head's 128 elements */
    const uint32_t blocks = n < NN__KERNELS__BLOCKS_MAX ? (uint32_t)n : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &o_row, &scores, &p_row, &values, &v_row, &lens, &query_heads, &key_value_heads, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o_row, sizeof scores, sizeof p_row, sizeof values, sizeof v_row, sizeof lens, sizeof query_heads,
                             sizeof key_value_heads, sizeof rows, sizeof overflowed };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_mix_rows", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 11u);
}

/* ⭐ TWO RESIDUALS INTO ONE, A WAVE A HEAD — what the tiered cache does once a tier is in: nn's `nn__vector__attention_merge` gives a
 *   lane a whole head and walks its `d + 2` floats alone, one lane of a block busy for each of 24 heads. Here a wave takes
 *   a head and each lane every 64th element of it. Every lane reads the head's two `m` and `l` before any writes, and the
 *   first lane writes the merged pair after its elements, so `into` may be `a` or `b` as nn allows; a head is one wave's
 *   alone. Each value is nn's own expression, so the output is nn's generic kernel's to the bit (`MEASURED`
 *   on gfx906; gfx90a unverified). `MEASURED` (rocprof over the bench): 24 heads of 256, 68 -> 4.3 us. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_merge(float* into, const float* first, const float* second,
                                                                                            uint64_t query_heads, uint64_t head_dimension) {
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint64_t w = NN__ATTENTION__RESIDUAL_FLOATS(head_dimension);
    for (uint64_t h = nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; h < query_heads;
         h += nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS) {
        const float ma = first[h * w], la = first[h * w + 1ull], mb = second[h * w], lb = second[h * w + 1ull];
        /* an empty residual (`l` 0) the other's answer: its factor 0, the other's 1 (▶ ruling 7) */
        const float m = la == 0.0f ? mb : lb == 0.0f ? ma : ma > mb ? ma : mb;
        const float fa = la == 0.0f ? 0.0f : nn__silicon__expf(ma - m), fb = lb == 0.0f ? 0.0f : nn__silicon__expf(mb - m);
        for (uint64_t e = lane; e < head_dimension; e += AMD_ROCM_BASE__ZZPRIVATE_WAVE)
            into[h * w + 2ull + e] = first[h * w + 2ull + e] * fa + second[h * w + 2ull + e] * fb;
        if (lane == 0u) {
            into[h * w] = m;
            into[h * w + 1ull] = la * fa + lb * fb;
        }
    }
}
static void nn_amd_rocm_base__vector__attention_merge(float* into, const float* first, const float* second, uint64_t query_heads, uint64_t head_dimension) {
    if (query_heads == 0u || head_dimension == 0u) {
        nn_base__vector__attention_merge(into, first, second, query_heads, head_dimension);
        return;
    }
    const uint64_t want = (query_heads + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &into, &first, &second, &query_heads, &head_dimension };
    const size_t sizes[] = { sizeof into, sizeof first, sizeof second, sizeof query_heads, sizeof head_dimension };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_merge, "amd_rocm_base__zzprivate_merge", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 5u);
}

/* ⭐ THE TWO RESIDUAL PASSES OVER TURBOQUANT ROWS — the tiered cache's warm keys and values (8 bits) and its cold ones
 *   (4 bits). nn's `nn__vector__attention_weights_tq` gives a lane a position and decodes its whole key row alone, an element at a
 *   time through the level table; `nn__vector__attention_residual_mix_tq` gives a lane an element of the head and walks every
 *   position in turn. `MEASURED` (node03, the 35B at 6,033 positions, 1,681 of them warm, test/src_runtime_bench.py):
 *   decode 26 tokens/s with the tiered cache, 68 with every position whole, and 68 again with the hot ring widened past
 *   the prompt — the warm tier's passes on nn's bodies were 23 ms of a 38 ms token. Here the shapes of the fp16 passes
 *   above, the codes' levels read from the width's table copied into shared memory once a block:
 *   · the weights: sixteen lanes a position, each holding `D / 16` of the query as floats and reading its `D / 16`
 *     codes of a key row as whole words, so a wave reads four key rows whole a step; the row's scale multiplies the
 *     sixteen lanes' sum once — nn multiplies each level by the scale before the query, so the products are added in
 *     another order and rounded once less, within the bench's tolerance of nn's host body. The softmax's sum is nn's
 *     chunks' (▶ `amd_rocm_base__zzprivate_chunks_sum`).
 *   · the mix: nn's, in nn's chunks — a wave a (head, chunk), a lane `D / 64` elements of the head reading its codes of a
 *     value row as one word, so a wave reads the row whole; each term nn's `w · (scale · level)` (▶
 *     `amd_rocm_base__zzprivate_attention_chunk_mix`).
 *   Heads of 128 or 256, codes of 4 or 8 bits. */
template <uint32_t D, uint32_t BITS>
static __device__ inline void amd_rocm_base__zzprivate_attention_weights_tq(float* scores, float* residual, const uint16_t* query,
                                                                                const uint8_t* codes, const uint16_t* scales,
                                                                                uint64_t query_heads, uint64_t key_value_heads,
                                                                                uint64_t length) {
    constexpr uint32_t PER = D / 16u;                                     /* a lane's elements of a head: 8 or 16 */
    constexpr uint32_t WORDS = PER * BITS / 32u;                          /* its codes of a row, as words: 1 to 4 */
    constexpr uint32_t CODES = 32u / BITS, LEVELS = 1u << BITS, ROW = D * BITS / 8u;
    __shared__ float levels[LEVELS];
    const uint32_t t = (uint32_t)nn__silicon__lane(), sub = t % 16u, slot = t / 16u;
    const uint16_t* table = nn_base__turboquant__levels(BITS);
    for (uint32_t i = t; i < LEVELS; i += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        levels[i] = nn__silicon__half_to_float(table[i]);
    __syncthreads();                                                      /* the table, before any lane reads it */
    const uint64_t group = query_heads / key_value_heads;
    const float inv = 1.0f / nn__silicon__sqrtf((float)D);
    for (uint64_t h = nn__silicon__block(); h < query_heads; h += nn__silicon__blocks()) {
        const uint64_t g = h / group;
        float qf[PER];
#pragma unroll
        for (uint32_t i = 0u; i < PER; ++i) qf[i] = nn__silicon__half_to_float(query[h * D + sub * PER + i]);
        float* ph = scores + h * length;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t base = slot; base < length; base += 64u) {           /* four positions a lane group in flight */
            uint32_t kw[4][WORDS];
            float sc[4];
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint64_t pos = base + 16u * u < length ? base + 16u * u : base;
                const uint64_t row = pos * key_value_heads + g;
                const uint32_t* kr = (const uint32_t*)(codes + row * ROW + sub * (PER * BITS / 8u));
#pragma unroll
                for (uint32_t i = 0u; i < WORDS; ++i) kw[u][i] = kr[i];
                sc[u] = nn__silicon__half_to_float(scales[row]);
            }
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < WORDS; ++i)
#pragma unroll
                    for (uint32_t c = 0u; c < CODES; ++c)
                        dot += qf[i * CODES + c] * levels[(kw[u][i] >> (BITS * c)) & (LEVELS - 1u)];
                dot += amd_rocm_base__zzpackage_xor(dot, 8u);
                dot += amd_rocm_base__zzpackage_xor(dot, 4u);
                dot += amd_rocm_base__zzpackage_xor(dot, 2u);
                dot += amd_rocm_base__zzpackage_xor(dot, 1u);
                const uint64_t pos = base + 16u * u;
                if (pos < length) {
                    const float score = dot * sc[u] * inv;
                    if (sub == 0u) ph[pos] = score;
                    top = score > top ? score : top;
                }
            }
        }
        top = nn__silicon__lanes_max(top);
        if (sub == 0u)                         /* each score exponentiated by the lane that wrote it */
            for (uint64_t pos = slot; pos < length; pos += 16u) ph[pos] = nn__silicon__expf(ph[pos] - top);
        const float sum = amd_rocm_base__zzprivate_chunks_sum(ph, length);
        if (t == 0u) {
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D)] = top;
            residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 1ull] = sum;
        }
    }
}
/* ⭐ THE SAME WEIGHTS OVER A LONG TIER, A BLOCK A (HEAD, CHUNK) (NN-118, NN-274) — a block a query head walks every position
 *   of it, so a tier of 28,000 positions on the 27B's 24 heads keeps 24 of the MI50's 60 units busy: `MEASURED` (node03,
 *   rocprof over the 27B's answer after 32,098 positions) 1.42 ms for the weights of a layer's 7 MB a head, ~10 GB/s.
 *   Here a head's positions are nn's chunks, a block a (head, chunk) — the heads of a chunk next to each other, so a key
 *   head's group reads its rows while they are in the cache — over `heads` heads (a row's `query_heads`, or rows' side by
 *   side), in three launches: a chunk's scores, as the one-block pass computes each, and their largest, kept in card
 *   memory the family keeps (▶ `amd_rocm_base__zzprivate_chunk_room`); then each score exponentiated against the head's
 *   largest — the same bits the one-block pass leaves — and each chunk's sum, its terms in order, kept beside; then the
 *   head's largest and its chunks' sums added in order into its residual. So the sum is the one-block pass's to the bit. */
template <uint32_t D, uint32_t BITS>
static __device__ inline void amd_rocm_base__zzprivate_attention_weights_tq_chunk(float* scores, float* room, const uint16_t* query,
                                                                                      const uint8_t* codes, const uint16_t* scales,
                                                                                      uint64_t query_heads, uint64_t key_value_heads,
                                                                                      uint64_t heads, uint64_t length, uint64_t chunks) {
    constexpr uint32_t PER = D / 16u;
    constexpr uint32_t WORDS = PER * BITS / 32u;
    constexpr uint32_t CODES = 32u / BITS, LEVELS = 1u << BITS, ROW = D * BITS / 8u;
    __shared__ float levels[LEVELS];
    const uint32_t t = (uint32_t)nn__silicon__lane(), sub = t % 16u, slot = t / 16u;
    const uint16_t* table = nn_base__turboquant__levels(BITS);
    for (uint32_t i = t; i < LEVELS; i += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        levels[i] = nn__silicon__half_to_float(table[i]);
    __syncthreads();                                                      /* the table, before any lane reads it */
    const uint64_t group = query_heads / key_value_heads;
    const float inv = 1.0f / nn__silicon__sqrtf((float)D);
    for (uint64_t b = nn__silicon__block(); b < heads * chunks; b += nn__silicon__blocks()) {
        const uint64_t H = b % heads, c = b / heads, g = (H % query_heads) / group;
        const uint64_t lo = c * AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        const uint64_t hi = length - lo < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : lo + AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        float qf[PER];
#pragma unroll
        for (uint32_t i = 0u; i < PER; ++i) qf[i] = nn__silicon__half_to_float(query[H * D + sub * PER + i]);
        float* ph = scores + H * length;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t base = lo + slot; base < hi; base += 64u) {
            uint32_t kw[4][WORDS];
            float sc[4];
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint64_t pos = base + 16u * u < hi ? base + 16u * u : base;
                const uint64_t row = pos * key_value_heads + g;
                const uint32_t* kr = (const uint32_t*)(codes + row * ROW + sub * (PER * BITS / 8u));
#pragma unroll
                for (uint32_t i = 0u; i < WORDS; ++i) kw[u][i] = kr[i];
                sc[u] = nn__silicon__half_to_float(scales[row]);
            }
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < WORDS; ++i)
#pragma unroll
                    for (uint32_t k = 0u; k < CODES; ++k)
                        dot += qf[i * CODES + k] * levels[(kw[u][i] >> (BITS * k)) & (LEVELS - 1u)];
                dot += amd_rocm_base__zzpackage_xor(dot, 8u);
                dot += amd_rocm_base__zzpackage_xor(dot, 4u);
                dot += amd_rocm_base__zzpackage_xor(dot, 2u);
                dot += amd_rocm_base__zzpackage_xor(dot, 1u);
                const uint64_t pos = base + 16u * u;
                if (pos < hi) {
                    const float score = dot * sc[u] * inv;
                    if (sub == 0u) ph[pos] = score;
                    top = score > top ? score : top;
                }
            }
        }
        top = nn__silicon__lanes_max(top);
        if (t == 0u) room[H * chunks + c] = top;
    }
}
/* The second launch: a block a (head, run of 64 chunks) — the head's largest, the chunks' largests folded by the block's
 *   lanes; each score of the run exponentiated against it, a lane a position; after a wait a lane a chunk adding its terms
 *   in order, sixteen read at once, its sum beside the largests. The largest is the same float whichever lane folds which
 *   chunk's, so the terms and their sums are the same bits as a block a chunk with one lane walking the largests and one
 *   adding the terms, which made the long tier's weights quadratic in its chunks (`MEASURED` rocprof, roctracer on only
 *   through the last 4,096 positions of Inkling 2 Mini's 100k prompt, node03 card 0: 44.1 s of the window's 96.4 s of
 *   kernels, 10.8 ms a call, against 36.4 s for 3.0.0's whole coded mix — measurements/2026-12-14_nn274_tree_node03.md,
 *   v7.1). */
#define AMD_ROCM_BASE__ZZPRIVATE_EXP_CHUNKS 64u
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_exp_tq_chunk(float* scores, float* room, uint64_t heads, uint64_t length,
                                                                                  uint64_t chunks) {
    const uint32_t t = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    const uint64_t runs = (chunks + AMD_ROCM_BASE__ZZPRIVATE_EXP_CHUNKS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_EXP_CHUNKS;
    for (uint64_t b = nn__silicon__block(); b < heads * runs; b += nn__silicon__blocks()) {
        const uint64_t H = b % heads, c0 = b / heads * AMD_ROCM_BASE__ZZPRIVATE_EXP_CHUNKS;
        const uint64_t c1 = chunks - c0 < AMD_ROCM_BASE__ZZPRIVATE_EXP_CHUNKS ? chunks : c0 + AMD_ROCM_BASE__ZZPRIVATE_EXP_CHUNKS;
        const float* kept = room + H * chunks;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t i = t; i < chunks; i += lanes) top = kept[i] > top ? kept[i] : top;
        top = nn__silicon__lanes_max(top);
        float* ph = scores + H * length;
        const uint64_t lo = c0 * AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        const uint64_t hi = length - lo < (c1 - c0) * AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : c1 * AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        for (uint64_t i = lo + t; i < hi; i += lanes) ph[i] = nn__silicon__expf(ph[i] - top);
        __syncthreads();                                                  /* the run's terms written */
        if (t < c1 - c0) {
            const uint64_t a = (c0 + t) * AMD_ROCM_BASE__ZZPRIVATE_CHUNK, e = length - a < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : a + AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
            float part = 0.0f;
            for (uint64_t i0 = a; i0 < e; i0 += 16u) {                    /* sixteen terms in flight, added in order */
                float term[16];
#pragma unroll
                for (uint32_t u = 0u; u < 16u; ++u) term[u] = i0 + u < e ? ph[i0 + u] : 0.0f;
#pragma unroll
                for (uint32_t u = 0u; u < 16u; ++u)
                    if (i0 + u < e) part = part + term[u];
            }
            room[heads * chunks + H * chunks + c0 + t] = part;
        }
        __syncthreads();                                                  /* the run read, before the next run's are written */
    }
}
/* The third: a block a head, its largest folded by the block's lanes as the second launch folds it, and its chunks' sums
 *   added in order by its first lane. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_total_tq_chunk(float* residual, const float* room, uint64_t heads, uint64_t chunks) {
    const uint32_t t = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    for (uint64_t H = nn__silicon__block(); H < heads; H += nn__silicon__blocks()) {
        const float* kept = room + H * chunks;
        float top = -NN__KERNELS__INFINITY;
        for (uint64_t c = t; c < chunks; c += lanes) top = kept[c] > top ? kept[c] : top;
        top = nn__silicon__lanes_max(top);
        if (t == 0u) {
            residual[H * NN__ATTENTION__RESIDUAL_FLOATS(D)] = top;
            residual[H * NN__ATTENTION__RESIDUAL_FLOATS(D) + 1ull] = amd_rocm_base__zzprivate_sum_in_order(room + heads * chunks + H * chunks, 1u, chunks);
        }
    }
}
/* nn's level table for codes of `BITS` bits into shared memory, as floats, the block's lanes a stride each. */
template <uint32_t BITS>
static __device__ inline void amd_rocm_base__zzprivate_levels_in(float* levels) {
    const uint16_t* table = nn_base__turboquant__levels(BITS);
    for (uint32_t i = (uint32_t)nn__silicon__lane(); i < (1u << BITS); i += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        levels[i] = nn__silicon__half_to_float(table[i]);
}
/* ⭐ THE CODED MIX IN nn's CHUNKS — as the fp16 mix (▶ `amd_rocm_base__zzprivate_chunk_part`): a lane `D / 64` elements of a
 *   head, its codes of a value row one word (or half-word, or byte), sixteen positions in flight, each element one chain
 *   over a chunk's positions in turn, each term nn's `fmaf(w, scale · level, part)`. */
template <uint32_t D, uint32_t BITS>
static __device__ inline void amd_rocm_base__zzprivate_chunk_part_tq(float* part, const float* ph, const uint8_t* codes, const uint16_t* scales,
                                                                        const float* levels, uint64_t key_value_heads, uint64_t g, uint32_t lane,
                                                                        uint64_t t0, uint64_t t1) {
    constexpr uint32_t PER = D / 64u, BYTES = PER * BITS / 8u, LEVELS = 1u << BITS, ROW = D * BITS / 8u, F = 16u;
#pragma unroll
    for (uint32_t e = 0u; e < PER; ++e) part[e] = 0.0f;
    for (uint64_t base = t0; base < t1; base += F) {
        uint32_t cw[F];
        float wv[F], sv[F];
#pragma unroll
        for (uint32_t u = 0u; u < F; ++u) {
            const uint64_t pos = base + u < t1 ? base + u : base;
            const uint64_t row = pos * key_value_heads + g;
            const uint8_t* vr = codes + row * ROW + lane * BYTES;
            cw[u] = BYTES == 4u ? *(const uint32_t*)vr : BYTES == 2u ? (uint32_t)*(const uint16_t*)vr : (uint32_t)*vr;
            wv[u] = ph[pos];
            sv[u] = nn__silicon__half_to_float(scales[row]);
        }
#pragma unroll
        for (uint32_t u = 0u; u < F; ++u) {
            if (base + u >= t1) break;                      /* the same for every lane of the wave */
#pragma unroll
            for (uint32_t e = 0u; e < PER; ++e)
                part[e] = __builtin_fmaf(wv[u], sv[u] * levels[(cw[u] >> (BITS * e)) & (LEVELS - 1u)], part[e]);
        }
    }
}
/* A decoded position's coded mix, a wave a (head, chunk) of `heads` heads — a row's `query_heads`, or rows' side by side —
 *   each a query head's `length` weights apart, its chunks' sums into card memory, or, one chunk, its residual's sums. */
template <uint32_t D, uint32_t BITS>
static __device__ inline void amd_rocm_base__zzprivate_attention_chunk_mix_tq(float* residual, float* room, const float* scores, const uint8_t* codes,
                                                                                 const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                                                 uint64_t heads, uint64_t length, uint64_t chunks) {
    constexpr uint32_t PER = D / 64u, LEVELS = 1u << BITS;
    __shared__ float levels[LEVELS];
    const uint32_t t = (uint32_t)nn__silicon__lane(), lane = t % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint16_t* table = nn_base__turboquant__levels(BITS);
    for (uint32_t i = t; i < LEVELS; i += AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE)
        levels[i] = nn__silicon__half_to_float(table[i]);
    __syncthreads();                                                      /* the table, before any lane reads it */
    const uint64_t group = query_heads / key_value_heads;
    for (uint64_t i = AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEM; i < heads * chunks; i += AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEMS) {
        const uint64_t H = i % heads, c = i / heads, t0 = c * AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        const uint64_t t1 = length - t0 < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : t0 + AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        float part[PER];
        amd_rocm_base__zzprivate_chunk_part_tq<D, BITS>(part, scores + H * length, codes, scales, levels, key_value_heads, (H % query_heads) / group,
                                                        lane, t0, t1);
        if (chunks == 1u) amd_rocm_base__zzprivate_chunk_answer<D, false>(residual + H * NN__ATTENTION__RESIDUAL_FLOATS(D), 0, part, lane, 0);
        else {
#pragma unroll
            for (uint32_t e = 0u; e < PER; ++e) room[(H * chunks + c) * D + lane * PER + e] = part[e];
        }
    }
}
/* ⭐ …AND AS A TILE, A BLOCK A (KEY HEAD, CHUNK) — the coded tiers of a decoded position are a few chunks each, where the wave's
 *   walk above is latency-bound (▶ `amd_rocm_base__zzprivate_chunk_tile`): a block stages 32 positions' codes of its key head,
 *   their scales and the group's weights at once, waits, and each thread walks its chains over them in turn — each term
 *   nn's `fmaf(w, scale · level, part)`, so the same bits as the walk; the codes read once for the group. */
template <uint32_t D, uint32_t BITS>
static __device__ inline void amd_rocm_base__zzprivate_chunk_tile_tq(float* residual, float* room, const float* scores, const uint8_t* codes,
                                                                        const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                                        uint64_t length, uint64_t chunks) {
    constexpr uint32_t S = AMD_ROCM_BASE__ZZPRIVATE_TILE_SPAN, CH = AMD_ROCM_BASE__ZZPRIVATE_TILE_CHAINS;
    constexpr uint32_t N = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    constexpr uint32_t LEVELS = 1u << BITS, ROW = D * BITS / 8u, RW = ROW / 4u;        /* a row's codes, in words */
    __shared__ float levels[LEVELS];
    __shared__ uint32_t cs[S][RW];                      /* a stage's codes */
    __shared__ float ss[S];                             /* their rows' scales */
    __shared__ float ws[N / S][S];                      /* the group's weights for the stage, a head a row */
    const uint32_t t = (uint32_t)nn__silicon__lane();
    const uint16_t* table = nn_base__turboquant__levels(BITS);
    for (uint32_t i = t; i < LEVELS; i += N) levels[i] = nn__silicon__half_to_float(table[i]);
    __syncthreads();                                                      /* the table, before any lane reads it */
    const uint64_t group = query_heads / key_value_heads, chains = group * D;
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * chunks; b += nn__silicon__blocks()) {
        const uint64_t g = b % key_value_heads, c = b / key_value_heads, t0 = c * AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        const uint64_t t1 = length - t0 < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : t0 + AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        float part[CH];
#pragma unroll
        for (uint32_t i = 0u; i < CH; ++i) part[i] = 0.0f;
        for (uint64_t s0 = t0; s0 < t1; s0 += S) {
            const uint32_t n = (uint32_t)(t1 - s0 < S ? t1 - s0 : S);
            constexpr uint32_t WORDS = (S * RW + N - 1u) / N;           /* a thread's words of the stage: 2 to 8 */
            uint32_t staged[WORDS];
#pragma unroll
            for (uint32_t i = 0u; i < WORDS; ++i) {             /* every load first, then the stores */
                const uint32_t w = t + N * i, p = w / RW, q = w % RW;
                staged[i] = w < S * RW && p < n ? ((const uint32_t*)(codes + ((s0 + p) * key_value_heads + g) * ROW))[q] : 0u;
            }
            const uint32_t k = t / S, p = t % S;
            const float weight = k < group && p < n ? scores[(g * group + k) * length + s0 + p] : 0.0f;
            const float scale = t < S && t < n ? nn__silicon__half_to_float(scales[(s0 + t) * key_value_heads + g]) : 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < WORDS; ++i) {
                const uint32_t w = t + N * i;
                if (w < S * RW) cs[w / RW][w % RW] = staged[i];
            }
            ws[k][p] = weight;
            if (t < S) ss[t] = scale;
            __syncthreads();                                              /* the stage in */
            for (uint32_t p2 = 0u; p2 < n; ++p2) {
#pragma unroll
                for (uint32_t i = 0u; i < CH; ++i) {
                    const uint64_t j = t + (uint64_t)N * i;
                    if (j >= chains) break;
                    const uint32_t kk = (uint32_t)(j / D), e = (uint32_t)(j % D), bit = e * BITS;
                    const uint32_t code = (cs[p2][bit / 32u] >> (bit % 32u)) & (LEVELS - 1u);
                    part[i] = __builtin_fmaf(ws[kk][p2], ss[p2] * levels[code], part[i]);
                }
            }
            __syncthreads();                                              /* the stage read, before the next is written */
        }
#pragma unroll
        for (uint32_t i = 0u; i < CH; ++i) {
            const uint64_t j = t + (uint64_t)N * i;
            if (j >= chains) break;
            const uint64_t h = g * group + j / D, e = j % D;
            if (chunks == 1u) residual[h * NN__ATTENTION__RESIDUAL_FLOATS(D) + 2ull + e] = part[i];
            else room[(h * chunks + c) * D + e] = part[i];
        }
    }
}
/* A prompt's rows, whose (row, head)s fill the card: a wave a (head of the `heads`, 128 elements), its chunks in turn, their
 *   sums added in order (▶ `amd_rocm_base__zzprivate_chunk_walk`). */
template <uint32_t D, uint32_t BITS>
static __device__ inline void amd_rocm_base__zzprivate_attention_chunk_walk_tq(float* residual, const float* scores, const uint8_t* codes,
                                                                                  const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                                                  uint64_t heads, uint64_t length) {
    constexpr uint32_t S = D / AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE;
    __shared__ float levels[1u << BITS];
    const uint32_t lane = (uint32_t)nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    amd_rocm_base__zzprivate_levels_in<BITS>(levels);
    __syncthreads();                                                      /* the table, before any lane reads it */
    const uint64_t group = query_heads / key_value_heads;
    for (uint64_t j = AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEM; j < heads * S; j += AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEMS) {
        const uint64_t H = j / S, g = (H % query_heads) / group;
        const uint32_t e0 = (uint32_t)(j % S) * AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE + 2u * lane;
        constexpr uint32_t ROW = D * BITS / 8u;
        amd_rocm_base__zzprivate_chunk_walk<false>(residual + H * NN__ATTENTION__RESIDUAL_FLOATS(D), 0, scores + H * length, length, e0,
            [&](uint64_t pos) {                                /* the two elements' codes: a byte of 4-bit codes, two of 8-bit */
                const uint8_t* cr = codes + (pos * key_value_heads + g) * ROW + e0 * BITS / 8u;
                return BITS == 4u ? (uint32_t)cr[0] : (uint32_t)*(const uint16_t*)cr;
            },
            [&](uint32_t raw, uint64_t pos, float* v) {         /* each `scale · level`, the product rounded as nn's element is */
                const float scale = nn__silicon__half_to_float(scales[pos * key_value_heads + g]);
                v[0] = nn_base__float__multiply(scale, levels[raw & ((1u << BITS) - 1u)]);
                v[1] = nn_base__float__multiply(scale, levels[(raw >> BITS) & ((1u << BITS) - 1u)]);
            },
            0);
    }
}

/* ⭐ THE CODED MIX OVER A PROMPT'S ROWS, A RUN OF THEM A BLOCK — every row of a call reads the whole tier, so a block a (run of
 *   eight rows, key head, `CB` elements, chunk) stages 32 positions' codes of its elements and their scales once for the
 *   run's rows and its group's heads, with the rows' weights, waits, and each thread a (head of the group, element) carries
 *   its eight rows' chains over the stage in turn: each term nn's `fmaf(w, scale · level, part)` from nought over the
 *   chunk's positions in order, as the wave's chunk and the walk make it, so the same bits. The walk reads a position's
 *   codes again for every row and head; here once for a run's eight rows and the group's heads. The chunks' sums into card
 *   memory, added in order after (▶ `amd_rocm_base__zzprivate_attention_chunk_add`). As nvidia_cuda12's `chunk_mix_rows`
 *   over a tier. */
#define AMD_ROCM_BASE__ZZPRIVATE_RUN_ROWS 8u            /* rows a block */
#define AMD_ROCM_BASE__ZZPRIVATE_RUN_ROOM (1ull << 25)  /* the chunks' sums a call of rows keeps in card memory at most, in floats: 128 MB */
template <uint32_t D, uint32_t BITS, uint32_t CB>
static __device__ inline void amd_rocm_base__zzprivate_chunk_rows_tq(float* room, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                                        uint64_t query_heads, uint64_t key_value_heads, uint64_t rows, uint64_t length,
                                                                        uint64_t chunks) {
    constexpr uint32_t S = AMD_ROCM_BASE__ZZPRIVATE_TILE_SPAN, RR = AMD_ROCM_BASE__ZZPRIVATE_RUN_ROWS;
    constexpr uint32_t N = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, GM = N / CB;
    constexpr uint32_t LEVELS = 1u << BITS, ROW = D * BITS / 8u, CW = CB * BITS / 32u;   /* a position's codes of the block's elements, in words */
    __shared__ float levels[LEVELS];
    __shared__ uint32_t cs[S][CW];                      /* a stage's codes */
    __shared__ float ss[S];                             /* their rows' scales */
    __shared__ float ws[RR][GM][S];                     /* the run's rows' weights for the stage, a head a row */
    const uint32_t t = (uint32_t)nn__silicon__lane();
    amd_rocm_base__zzprivate_levels_in<BITS>(levels);
    __syncthreads();                                                      /* the table, before any lane reads it */
    const uint64_t group = query_heads / key_value_heads, tiles = D / CB, runs = (rows + RR - 1u) / RR;
    const uint32_t k = t / CB, col = t % CB, bit = col * BITS;
    for (uint64_t b = nn__silicon__block(); b < runs * key_value_heads * tiles * chunks; b += nn__silicon__blocks()) {
        const uint64_t c = b % chunks, ct = (b / chunks) % tiles, g = (b / chunks / tiles) % key_value_heads;
        const uint64_t u0 = b / chunks / tiles / key_value_heads * RR, t0 = c * AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        const uint64_t t1 = length - t0 < AMD_ROCM_BASE__ZZPRIVATE_CHUNK ? length : t0 + AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
        const uint32_t nr = (uint32_t)(rows - u0 < RR ? rows - u0 : RR);
        float part[RR];
#pragma unroll
        for (uint32_t r = 0u; r < RR; ++r) part[r] = 0.0f;
        for (uint64_t s0 = t0; s0 < t1; s0 += S) {
            const uint32_t n = (uint32_t)(t1 - s0 < S ? t1 - s0 : S);
            for (uint32_t i = t; i < S * CW; i += N) {
                const uint32_t p = i / CW, q = i % CW;
                cs[p][q] = p < n ? ((const uint32_t*)(codes + ((s0 + p) * key_value_heads + g) * ROW + ct * CB * BITS / 8u))[q] : 0u;
            }
            if (t < S) ss[t] = t < n ? nn__silicon__half_to_float(scales[(s0 + t) * key_value_heads + g]) : 0.0f;
            for (uint32_t i = t; i < RR * GM * S; i += N) {
                const uint32_t r = i / (GM * S), kk = (i / S) % GM, p = i % S;
                ws[r][kk][p] = r < nr && kk < group && p < n ? scores[((u0 + r) * query_heads + g * group + kk) * length + s0 + p] : 0.0f;
            }
            __syncthreads();                                              /* the stage in */
            if (k < group) {
                for (uint32_t p = 0u; p < n; ++p) {
                    const float x = ss[p] * levels[(cs[p][bit / 32u] >> (bit % 32u)) & (LEVELS - 1u)];
#pragma unroll
                    for (uint32_t r = 0u; r < RR; ++r) part[r] = __builtin_fmaf(ws[r][k][p], x, part[r]);
                }
            }
            __syncthreads();                                              /* the stage read, before the next is written */
        }
        if (k < group)
            for (uint32_t r = 0u; r < nr; ++r)
                room[(((u0 + r) * query_heads + g * group + k) * chunks + c) * D + ct * CB + col] = part[r];
    }
}

/* The one-block weights' entry points, written out — heads of 128 and of 256, codes of 4 and of 8 bits. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_128_4(float* scores, float* residual, const uint16_t* query,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights_tq<128u, 4u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_128_8(float* scores, float* residual, const uint16_t* query,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights_tq<128u, 8u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_256_4(float* scores, float* residual, const uint16_t* query,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights_tq<256u, 4u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_256_8(float* scores, float* residual, const uint16_t* query,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_weights_tq<256u, 8u>(scores, residual, query, codes, scales, query_heads, key_value_heads, length);
}
/* The long tier's and the coded mix's launches, a head of 128 or 256 and codes of 4 or 8 bits. */
template <uint32_t D, uint32_t BITS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_weights_tq_chunk(float* scores, float* room, const uint16_t* query,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t heads, uint64_t length, uint64_t chunks) {
    amd_rocm_base__zzprivate_attention_weights_tq_chunk<D, BITS>(scores, room, query, codes, scales, query_heads, key_value_heads, heads, length, chunks);
}
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_exp_tq_chunk(float* scores, float* room, uint64_t heads, uint64_t length,
    uint64_t chunks) {
    amd_rocm_base__zzprivate_attention_exp_tq_chunk<D>(scores, room, heads, length, chunks);
}
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_total_tq_chunk(float* residual, const float* room, uint64_t heads,
    uint64_t chunks) {
    amd_rocm_base__zzprivate_attention_total_tq_chunk<D>(residual, room, heads, chunks);
}
template <uint32_t D, uint32_t BITS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_chunk_mix_tq(float* residual, float* room, const float* scores,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t heads, uint64_t length, uint64_t chunks) {
    amd_rocm_base__zzprivate_attention_chunk_mix_tq<D, BITS>(residual, room, scores, codes, scales, query_heads, key_value_heads, heads, length, chunks);
}
template <uint32_t D, uint32_t BITS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_chunk_tile_mix_tq(float* residual, float* room, const float* scores,
    const uint8_t* codes, const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t length, uint64_t chunks) {
    amd_rocm_base__zzprivate_chunk_tile_tq<D, BITS>(residual, room, scores, codes, scales, query_heads, key_value_heads, length, chunks);
}
template <uint32_t D, uint32_t BITS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_chunk_walk_tq(float* residual, const float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t heads, uint64_t length) {
    amd_rocm_base__zzprivate_attention_chunk_walk_tq<D, BITS>(residual, scores, codes, scales, query_heads, key_value_heads, heads, length);
}
template <uint32_t D, uint32_t BITS, uint32_t CB>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_chunk_rows_mix_tq(float* room, const float* scores, const uint8_t* codes,
    const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t rows, uint64_t length, uint64_t chunks) {
    amd_rocm_base__zzprivate_chunk_rows_tq<D, BITS, CB>(room, scores, codes, scales, query_heads, key_value_heads, rows, length, chunks);
}

/* Heads of 128 or 256, codes of 4 or 8 bits, a whole group of query heads a key head, the codes on 4 bytes; anything
 * else is nn's. */
static inline bool amd_rocm_base__zzprivate_attention_tq_fit(const uint8_t* codes, uint64_t query_heads, uint64_t key_value_heads,
                                                                uint64_t head_dimension, uint64_t d) {
    return (head_dimension == 128u || head_dimension == 256u) && (d == 4u || d == 8u) && key_value_heads != 0u && query_heads != 0u
        && query_heads % key_value_heads == 0u && ((uint64_t)(uintptr_t)codes) % 4u == 0u;
}
/* The long tier's weights over `heads` heads (▶ `amd_rocm_base__zzprivate_attention_weights_tq_chunk`), where a block a head
 * leaves the card idle — fewer heads than the blocks it holds at once — and the tier is two chunks or more. False, and
 * nothing launched, where it does not take the call. */
static bool amd_rocm_base__zzprivate_chunk_weights_tq_launch(float* scores, float* residual, const uint16_t* query, const uint8_t* codes,
                                                               const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                               uint64_t head_dimension, uint64_t d, uint64_t heads, uint64_t length) {
    uint64_t chunks = (length + AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u) / AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
    const bool wide = head_dimension == 256u, four = d == 4u;
    const void* weigh = !wide ? (four ? (const void*)amd_rocm_base__zzprivate_weights_tq_chunk<128u, 4u> : (const void*)amd_rocm_base__zzprivate_weights_tq_chunk<128u, 8u>)
                              : (four ? (const void*)amd_rocm_base__zzprivate_weights_tq_chunk<256u, 4u> : (const void*)amd_rocm_base__zzprivate_weights_tq_chunk<256u, 8u>);
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    if (chunks < 2u || heads >= (uint64_t)amd_rocm_base__zzpackage_resident(weigh, lanes, 0u)) return false;
    float* room = amd_rocm_base__zzprivate_chunk_room(2u * heads * chunks);
    if (!room) return false;
    const uint64_t want = heads * chunks;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &room, &query, &codes, &scales, &query_heads, &key_value_heads, &heads, &length, &chunks };
    const size_t sizes[] = { sizeof scores, sizeof room, sizeof query, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads,
                             sizeof heads, sizeof length, sizeof chunks };
    nn__silicon__launch(weigh, "amd_rocm_base__zzprivate_weights_tq_chunk", blocks, lanes, args, sizes, 10u);
    void* eargs[] = { &scores, &room, &heads, &length, &chunks };
    const size_t esizes[] = { sizeof scores, sizeof room, sizeof heads, sizeof length, sizeof chunks };
    const uint64_t runs = heads * ((chunks + AMD_ROCM_BASE__ZZPRIVATE_EXP_CHUNKS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_EXP_CHUNKS);
    nn__silicon__launch(!wide ? (const void*)amd_rocm_base__zzprivate_exp_tq_chunk<128u> : (const void*)amd_rocm_base__zzprivate_exp_tq_chunk<256u>,
                        "amd_rocm_base__zzprivate_exp_tq_chunk", (uint32_t)(runs < NN__KERNELS__BLOCKS_MAX ? runs : NN__KERNELS__BLOCKS_MAX), lanes,
                        eargs, esizes, 5u);
    void* targs[] = { &residual, &room, &heads, &chunks };
    const size_t tsizes[] = { sizeof residual, sizeof room, sizeof heads, sizeof chunks };
    nn__silicon__launch(!wide ? (const void*)amd_rocm_base__zzprivate_total_tq_chunk<128u> : (const void*)amd_rocm_base__zzprivate_total_tq_chunk<256u>,
                        "amd_rocm_base__zzprivate_total_tq_chunk", (uint32_t)(heads < NN__KERNELS__BLOCKS_MAX ? heads : NN__KERNELS__BLOCKS_MAX), lanes,
                        targs, tsizes, 4u);
    return true;
}
/* The (head, element) chains from which a wave walks a head's chunks itself rather than a wave a chunk: enough to fill the
 * card — a prompt's rows. */
#define AMD_ROCM_BASE__ZZPRIVATE_CHUNK_SERIAL 32768u
/* The coded mix over `heads` heads: a wave a head walking its chunks where the heads' chains fill the card, else a wave a
 * (key head, chunk, 4 elements) and — more than one chunk — a lane an element adding them in order. False, and nothing launched, where
 * the card memory for the chunks' sums cannot be had. */
static bool amd_rocm_base__zzprivate_chunk_mix_tq_launch(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                           uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t d,
                                                           uint64_t heads, uint64_t length) {
    uint64_t chunks = (length + AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u) / AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
    if (chunks == 0u || heads == 0u) return false;
    const bool wide = head_dimension == 256u, four = d == 4u;
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t per_row = query_heads * chunks * head_dimension;           /* a row's chunks' sums, in floats */
    const uint64_t heads_a_key = query_heads / key_value_heads;
    if (heads > query_heads && heads % query_heads == 0u && chunks > 1u && heads_a_key <= lanes / 32u
        && per_row * AMD_ROCM_BASE__ZZPRIVATE_RUN_ROWS <= AMD_ROCM_BASE__ZZPRIVATE_RUN_ROOM) {
        /* a prompt's rows over the tier: a run of them a block (▶ `amd_rocm_base__zzprivate_chunk_rows_tq`), as many rows at a
         * time as their chunks' sums fit the card memory kept for them */
        const uint64_t rows = heads / query_heads;
        uint64_t batch = AMD_ROCM_BASE__ZZPRIVATE_RUN_ROOM / per_row / AMD_ROCM_BASE__ZZPRIVATE_RUN_ROWS * AMD_ROCM_BASE__ZZPRIVATE_RUN_ROWS;
        if (batch > rows) batch = rows;
        float* room = amd_rocm_base__zzprivate_chunk_room(batch * per_row);
        if (room) {
            const uint32_t cb = heads_a_key * 128u <= lanes && head_dimension >= 128u ? 128u : heads_a_key * 64u <= lanes ? 64u : 32u;
            const void* mix = !wide ? (four ? (cb == 128u ? (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<128u, 4u, 128u>
                                                          : cb == 64u ? (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<128u, 4u, 64u>
                                                                      : (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<128u, 4u, 32u>)
                                            : (cb == 128u ? (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<128u, 8u, 128u>
                                                          : cb == 64u ? (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<128u, 8u, 64u>
                                                                      : (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<128u, 8u, 32u>))
                                    : (four ? (cb == 128u ? (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<256u, 4u, 128u>
                                                          : cb == 64u ? (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<256u, 4u, 64u>
                                                                      : (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<256u, 4u, 32u>)
                                            : (cb == 128u ? (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<256u, 8u, 128u>
                                                          : cb == 64u ? (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<256u, 8u, 64u>
                                                                      : (const void*)amd_rocm_base__zzprivate_chunk_rows_mix_tq<256u, 8u, 32u>));
            for (uint64_t u = 0u; u < rows; u += batch) {
                uint64_t n = rows - u < batch ? rows - u : batch;
                const float* sc = scores + u * query_heads * length;
                float* res = residual + u * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(head_dimension);
                const uint64_t want = (n + AMD_ROCM_BASE__ZZPRIVATE_RUN_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_RUN_ROWS * key_value_heads
                                    * (head_dimension / cb) * chunks;
                const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
                void* args[] = { &room, &sc, &codes, &scales, &query_heads, &key_value_heads, &n, &length, &chunks };
                const size_t sizes[] = { sizeof room, sizeof sc, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof n,
                                         sizeof length, sizeof chunks };
                nn__silicon__launch(mix, "amd_rocm_base__zzprivate_chunk_rows_mix_tq", blocks, lanes, args, sizes, 9u);
                uint16_t* none = 0;
                unsigned int* unused = 0;
                uint64_t sums = n * query_heads;
                const uint64_t more = (sums * head_dimension + lanes - 1u) / lanes;
                const uint32_t adds = more < NN__KERNELS__BLOCKS_MAX ? (uint32_t)more : NN__KERNELS__BLOCKS_MAX;
                void* aargs[] = { &res, &none, &room, &sums, &chunks, &unused };
                const size_t asizes[] = { sizeof res, sizeof none, sizeof room, sizeof sums, sizeof chunks, sizeof unused };
                nn__silicon__launch(!wide ? (const void*)amd_rocm_base__zzprivate_chunk_add<128u, false> : (const void*)amd_rocm_base__zzprivate_chunk_add<256u, false>,
                                    "amd_rocm_base__zzprivate_chunk_add", adds, lanes, aargs, asizes, 6u);
            }
            return true;
        }
    }
    if (heads * head_dimension >= AMD_ROCM_BASE__ZZPRIVATE_CHUNK_SERIAL) {
        const void* walk = !wide ? (four ? (const void*)amd_rocm_base__zzprivate_chunk_walk_tq<128u, 4u> : (const void*)amd_rocm_base__zzprivate_chunk_walk_tq<128u, 8u>)
                                 : (four ? (const void*)amd_rocm_base__zzprivate_chunk_walk_tq<256u, 4u> : (const void*)amd_rocm_base__zzprivate_chunk_walk_tq<256u, 8u>);
        const uint64_t want = (heads * (head_dimension / AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE) + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u)
                              / AMD_ROCM_BASE__ZZPRIVATE_ROWS;                         /* a wave a head's 128 elements */
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &residual, &scores, &codes, &scales, &query_heads, &key_value_heads, &heads, &length };
        const size_t sizes[] = { sizeof residual, sizeof scores, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads, sizeof heads,
                                 sizeof length };
        nn__silicon__launch(walk, "amd_rocm_base__zzprivate_chunk_walk_tq", blocks, lanes, args, sizes, 8u);
        return true;
    }
    float* room = 0;
    if (chunks > 1u && !(room = amd_rocm_base__zzprivate_chunk_room(heads * chunks * head_dimension))) return false;
    const uint64_t group = query_heads / key_value_heads;
    if (heads == query_heads && group * head_dimension <= (uint64_t)lanes * AMD_ROCM_BASE__ZZPRIVATE_TILE_CHAINS
        && group <= lanes / AMD_ROCM_BASE__ZZPRIVATE_TILE_SPAN) {             /* a decoded position: the tile */
        const void* tile = !wide ? (four ? (const void*)amd_rocm_base__zzprivate_chunk_tile_mix_tq<128u, 4u> : (const void*)amd_rocm_base__zzprivate_chunk_tile_mix_tq<128u, 8u>)
                                 : (four ? (const void*)amd_rocm_base__zzprivate_chunk_tile_mix_tq<256u, 4u> : (const void*)amd_rocm_base__zzprivate_chunk_tile_mix_tq<256u, 8u>);
        const uint64_t want = key_value_heads * chunks;
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &residual, &room, &scores, &codes, &scales, &query_heads, &key_value_heads, &length, &chunks };
        const size_t sizes[] = { sizeof residual, sizeof room, sizeof scores, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads,
                                 sizeof length, sizeof chunks };
        nn__silicon__launch(tile, "amd_rocm_base__zzprivate_chunk_tile_mix_tq", blocks, lanes, args, sizes, 9u);
    } else {
        const void* mix = !wide ? (four ? (const void*)amd_rocm_base__zzprivate_chunk_mix_tq<128u, 4u> : (const void*)amd_rocm_base__zzprivate_chunk_mix_tq<128u, 8u>)
                                : (four ? (const void*)amd_rocm_base__zzprivate_chunk_mix_tq<256u, 4u> : (const void*)amd_rocm_base__zzprivate_chunk_mix_tq<256u, 8u>);
        const uint64_t want = (heads * chunks + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
        const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
        void* args[] = { &residual, &room, &scores, &codes, &scales, &query_heads, &key_value_heads, &heads, &length, &chunks };
        const size_t sizes[] = { sizeof residual, sizeof room, sizeof scores, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads,
                                 sizeof heads, sizeof length, sizeof chunks };
        nn__silicon__launch(mix, "amd_rocm_base__zzprivate_chunk_mix_tq", blocks, lanes, args, sizes, 10u);
    }
    if (chunks > 1u) {
        uint16_t* none = 0;
        unsigned int* unused = 0;
        const uint64_t elements = heads * head_dimension, more = (elements + lanes - 1u) / lanes;
        const uint32_t adds = more < NN__KERNELS__BLOCKS_MAX ? (uint32_t)more : NN__KERNELS__BLOCKS_MAX;
        void* aargs[] = { &residual, &none, &room, &heads, &chunks, &unused };
        const size_t asizes[] = { sizeof residual, sizeof none, sizeof room, sizeof heads, sizeof chunks, sizeof unused };
        nn__silicon__launch(!wide ? (const void*)amd_rocm_base__zzprivate_chunk_add<128u, false> : (const void*)amd_rocm_base__zzprivate_chunk_add<256u, false>,
                            "amd_rocm_base__zzprivate_chunk_add", adds, lanes, aargs, asizes, 6u);
    }
    return true;
}
static void nn_amd_rocm_base__vector__attention_weights_tq(float* scores, float* residual, const uint16_t* query, const uint8_t* codes,
                                                            const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                            uint64_t head_dimension, uint64_t length, uint64_t d) {
    if (!amd_rocm_base__zzprivate_attention_tq_fit(codes, query_heads, key_value_heads, head_dimension, d)) {
        nn_base__vector__attention_weights_tq(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d);
        return;
    }
    if (amd_rocm_base__zzprivate_chunk_weights_tq_launch(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, d,
                                                         query_heads, length))
        return;
    const void* kernel = head_dimension == 128u
        ? (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_128_4
                   : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_128_8)
        : (d == 4u ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_256_4
                   : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_256_8);
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &residual, &query, &codes, &scales, &query_heads, &key_value_heads, &length };
    const size_t sizes[] = { sizeof scores, sizeof residual, sizeof query, sizeof codes, sizeof scales, sizeof query_heads, sizeof key_value_heads,
                             sizeof length };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_weights_tq", blocks, lanes, args, sizes, 8u);
}
static void nn_amd_rocm_base__vector__attention_residual_mix_tq(float* residual, const float* scores, const uint8_t* codes,
                                                                 const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads,
                                                                 uint64_t head_dimension, uint64_t length, uint64_t d) {
    if (!amd_rocm_base__zzprivate_attention_tq_fit(codes, query_heads, key_value_heads, head_dimension, d)
        || !amd_rocm_base__zzprivate_chunk_mix_tq_launch(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, d, query_heads,
                                                         length))
        nn_base__vector__attention_residual_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d);
}

/* ⭐ ATTENTION OVER A SET — a picture's patches, every row to every row. nn's `nn__matrix__attention_set` gives a block a (row, head)
 *   and its lanes the keys, each lane carrying the head's sums in an array it indexes at run time — on gfx906 an array
 *   in scratch memory — and every block reads every key and value row of its head. `MEASURED` (node03, v0.7.0-rc3, the
 *   27B's tower on an MI50, test/src_runtime_vision_time.py): 1,024 / 4,096 / 16,384 patches in 5.6 / 72 / 1,084 s.
 *   Here a block takes 128 rows of one head, two lanes a row, each lane half the head: its half of the query as half
 *   pairs and of the sums as floats, in registers (the head's width a template argument, so every index is a constant;
 *   a whole head a lane held 144 registers at a width of 72, one wave a SIMD). The block's keys and values come
 *   through shared memory 64 rows at a time: the four waves stage a tile, wait for it, read it, and wait again before
 *   the next (STAGING). A lane scores 16 keys at a time — its half's two-half dots, the pair's two halves added across
 *   the two lanes — folds their largest into its running one and rescales its sums once, and mixes the values two keys
 *   at a time: their weights rounded to halves and paired, the tile's values laid out as pairs of the two keys' same
 *   element, so each element's sum is one more two-half dot. A tile of 64 keys runs without a key's bound in sight.
 *   nn sums its products in another order and keeps its weights as floats — within the bench's tolerance of nn's host
 *   body, as the CUDA family's set attention, which rounds its weights to halves too. Heads of whole products of 8
 *   columns, 128 at most; anything else is nn's. `MEASURED` (the same test, with the 16-bit tiles of expert.cuh and the
 *   ladder of hadamard.cuh): 1,024 / 4,096 / 16,384 patches in 0.27 / 1.15 / 8.3 s, this kernel about 5.7 s of the
 *   last. */
#define AMD_ROCM_BASE__ZZPRIVATE_SET_TILE  64u      /* keys a stage */
#define AMD_ROCM_BASE__ZZPRIVATE_SET_SUB   8u       /* keys a lane scores at once */
#define AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS  128u     /* rows a block, two lanes each */
/* 2 to the `x`: the card's one instruction (`v_exp_f32`). The scores are scaled by log2(e) as well, so the softmax's
 * exponentials are base 2 and every one is of a number at most 0 — where the instruction is exact to a unit or two. */
static __device__ inline float amd_rocm_base__zzprivate_exp2(float values) { return __builtin_amdgcn_exp2f(values); }
/* A staged tile's keys `0 .. n` for one lane's half of the head: `KW` words of the key a key (its half's pairs, padded
 * to whole loads), `HD` elements of the values a pair of keys. `N` the tile's keys when it is whole, else 0 and `n`. */
template <uint32_t D, uint32_t N>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_set_tile(float* acc, float& m, float& l, const uint32_t* query,
                                                                           const uint32_t* keys, const uint32_t* values,
                                                                           uint32_t length, float scale) {
    constexpr uint32_t HP = D / 4u, KW = (HP + 3u) & ~3u, HD = D / 2u, SUB = AMD_ROCM_BASE__ZZPRIVATE_SET_SUB;
    const uint32_t count = N != 0u ? N : length;
#pragma unroll 1
    for (uint32_t s0 = 0u; s0 < count; s0 += SUB) {                     /* a sub-tile's registers at a time */
        float sc[SUB];
        float top = m;
#pragma unroll
        for (uint32_t u = 0u; u < SUB; ++u) {
            float dot = 0.0f;
            const uint32_t* kr = keys + (s0 + u) * 2u * KW;
#pragma unroll
            for (uint32_t w = 0u; w < HP; ++w) dot = nn__silicon__dot2(query[w], kr[w], dot);
            dot += amd_rocm_base__zzpackage_xor(dot, 1u);           /* the other half's, from the pair's other lane */
            sc[u] = N != 0u || s0 + u < count ? dot * scale : -NN__KERNELS__INFINITY;
            top = sc[u] > top ? sc[u] : top;
        }
        const float f = amd_rocm_base__zzprivate_exp2(m - top);      /* the sums so far, at the new largest */
        l *= f;
#pragma unroll
        for (uint32_t d = 0u; d < HD; ++d) acc[d] *= f;
        m = top;
#pragma unroll
        for (uint32_t u = 0u; u < SUB; u += 2u) {
            const float p0 = N != 0u || s0 + u < count ? amd_rocm_base__zzprivate_exp2(sc[u] - m) : 0.0f;
            const float p1 = N != 0u || s0 + u + 1u < count ? amd_rocm_base__zzprivate_exp2(sc[u + 1u] - m) : 0.0f;
            const _Float16 h0 = (_Float16)p0, h1 = (_Float16)p1;
            l += (float)h0 + (float)h1;                                 /* the weights the values are mixed with */
            const uint32_t pw = (uint32_t)__builtin_bit_cast(uint16_t, h0) | ((uint32_t)__builtin_bit_cast(uint16_t, h1) << 16);
            const uint32_t* vr = values + ((s0 + u) / 2u) * D;
#pragma unroll
            for (uint32_t d = 0u; d < HD; ++d) acc[d] = nn__silicon__dot2(pw, vr[d], acc[d]);
        }
    }
}
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_set(uint16_t* o, const uint16_t* qkv, uint64_t rows,
                                                                        uint64_t heads, unsigned int* overflowed) {
    constexpr uint32_t HP = D / 4u, KW = (HP + 3u) & ~3u, HD = D / 2u;  /* a lane's half: pairs, padded words, elements */
    constexpr uint32_t TILE = AMD_ROCM_BASE__ZZPRIVATE_SET_TILE, ROWS = AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS;
    constexpr uint32_t LANES = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    __shared__ uint32_t keys[TILE * 2u * KW];                             /* key j's half h, pair w at (2j + h)·KW + w */
    __shared__ uint32_t values[(TILE / 2u) * D];                          /* keys 2i and 2i+1's element d at i·D + d */
    const uint64_t H = heads * D, stride = 3ull * H, groups = (rows + ROWS - 1u) / ROWS;
    const uint32_t t = (uint32_t)nn__silicon__lane(), h = t & 1u;
    const float scale = 1.4426950408889634f / nn__silicon__sqrtf((float)D);   /* log2(e) / sqrt(D): base-2 scores */
    for (uint64_t item = nn__silicon__block(); item < heads * groups; item += nn__silicon__blocks()) {
        const uint64_t e = item / groups, r = (item - e * groups) * ROWS + t / 2u;
        const bool mine = r < rows;
        uint32_t q[HP];
        const uint32_t* qr = (const uint32_t*)(qkv + (mine ? r : 0ull) * stride + e * D + h * HD);
#pragma unroll
        for (uint32_t w = 0u; w < HP; ++w) q[w] = mine ? qr[w] : 0u;
        float acc[HD];
#pragma unroll
        for (uint32_t d = 0u; d < HD; ++d) acc[d] = 0.0f;
        float m = -NN__KERNELS__INFINITY, l = 0.0f;
        for (uint64_t base = 0ull; base < rows; base += TILE) {
            const uint32_t n = rows - base < TILE ? (uint32_t)(rows - base) : TILE;
            for (uint32_t i = t; i < TILE * 2u * KW; i += LANES) {        /* the tile's keys, each half on whole loads */
                const uint32_t j = i / (2u * KW), rest = i - j * 2u * KW, hh = rest / KW, w = rest - hh * KW;
                keys[i] = j < n && w < HP ? ((const uint32_t*)(qkv + (base + j) * stride + H + e * D + hh * HD))[w] : 0u;
            }
            for (uint32_t i = t; i < (TILE / 2u) * (D / 2u); i += LANES) { /* its values, two keys' same element a word */
                const uint32_t jp = i / (D / 2u), w = i - jp * (D / 2u), j = 2u * jp;
                const uint32_t a = j < n ? ((const uint32_t*)(qkv + (base + j) * stride + 2ull * H + e * D))[w] : 0u;
                const uint32_t b = j + 1u < n ? ((const uint32_t*)(qkv + (base + j + 1u) * stride + 2ull * H + e * D))[w] : 0u;
                values[jp * D + 2u * w] = (a & 0xFFFFu) | (b << 16);
                values[jp * D + 2u * w + 1u] = (a >> 16) | (b & 0xFFFF0000u);
            }
            __syncthreads();                                              /* the tile, before any lane reads it */
            if (n == TILE)
                amd_rocm_base__zzprivate_set_tile<D, TILE>(acc, m, l, q, keys + h * KW, values + h * HD, n, scale);
            else
                amd_rocm_base__zzprivate_set_tile<D, 0u>(acc, m, l, q, keys + h * KW, values + h * HD, n, scale);
            __syncthreads();                                              /* every lane done with the tile */
        }
        if (mine) {
            uint16_t* out = o + r * H + e * D + h * HD;
#pragma unroll
            for (uint32_t d = 0u; d < HD; ++d) out[d] = amd_rocm_base__zzpackage_to_half(acc[d] / l, overflowed);
        }
    }
}
/* The block's bound, and two waves a SIMD: the registers the compiler may take, 128 — the most two waves leave each
 * (left to itself it took 177, one wave a SIMD). `MEASURED` (node03, the 27B's tower at 16,384 patches, 16 keys a step
 * then): two waves 12.4 s, three 16.4 s — 84 registers, a lane's sums partly in scratch. */
#define AMD_ROCM_BASE__ZZPRIVATE_SET_BOUNDS __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2)))
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_SET_BOUNDS void amd_rocm_base__zzprivate_attention_set_head(uint16_t* out, const uint16_t* qkv,
                                                                                                             uint64_t rows, uint64_t heads,
                                                                                                             unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_set<D>(out, qkv, rows, heads, overflowed);
}
/* What it takes: a head of whole products of 8 columns, 128 at most, `qkv` on four bytes (its pairs' loads). */
static void nn_amd_rocm_base__matrix__attention_set(uint16_t* out, const uint16_t* qkv, uint64_t rows, uint64_t heads,
                                                     uint64_t head_dimension, unsigned int* overflowed) {
    static const void* const kernels[16] = {           /* a head's width in 8s, less one */
        (const void*)amd_rocm_base__zzprivate_attention_set_head<8u>,   (const void*)amd_rocm_base__zzprivate_attention_set_head<16u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<24u>,  (const void*)amd_rocm_base__zzprivate_attention_set_head<32u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<40u>,  (const void*)amd_rocm_base__zzprivate_attention_set_head<48u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<56u>,  (const void*)amd_rocm_base__zzprivate_attention_set_head<64u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<72u>,  (const void*)amd_rocm_base__zzprivate_attention_set_head<80u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<88u>,  (const void*)amd_rocm_base__zzprivate_attention_set_head<96u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<104u>, (const void*)amd_rocm_base__zzprivate_attention_set_head<112u>,
        (const void*)amd_rocm_base__zzprivate_attention_set_head<120u>, (const void*)amd_rocm_base__zzprivate_attention_set_head<128u> };
    if (rows == 0u || heads == 0u || head_dimension == 0u || head_dimension % 8u != 0u || head_dimension > 128u
     || ((uint64_t)(uintptr_t)qkv) % 4u != 0u || ((uint64_t)(uintptr_t)out) % 2u != 0u) {
        nn_base__matrix__attention_set(out, qkv, rows, heads, head_dimension, overflowed);
        return;
    }
    const uint64_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t items = heads * ((rows + AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS);
    const uint32_t blocks = items < NN__KERNELS__BLOCKS_MAX ? (uint32_t)items : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &qkv, &rows, &heads, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof qkv, sizeof rows, sizeof heads, sizeof overflowed };
    nn__silicon__launch(kernels[head_dimension / 8u - 1u], "amd_rocm_base__zzprivate_attention_set", blocks, (uint32_t)lanes,
                        args, sizes, 5u);
}


/* ⭐ ATTENTION WITH A KEY LIMIT A ROW — a diffusion transformer's sequence (nn's `nn__matrix__attention_limits`): the set's kernel
 *   above — a block 128 rows of one head, two lanes a row, the keys and values through shared memory 64 rows at a time
 *   (STAGING), the same tile — with q, k and v apart, each on its own stride, and row r's keys `0 .. limits[r]`. A block
 *   stages the tiles up to the largest limit among its rows — every lane reads them all, so every lane loops alike and
 *   reaches every wait — and a lane scores a tile's keys up to its own row's limit, the whole tile without a bound in
 *   sight where its row reads past it. A row's arithmetic is the same whichever rows share its block: the tiles start at
 *   the same keys, so a later step's rows alone answer what they answer among every row. A row whose limit is 0 answers
 *   zeros, as nn's. Heads of whole products of 8 columns, 128 at most; anything else is nn's. `MEASURED` (node03, a block
 *   of Qwen-Image 2.1's transformer, test/src_qwen_image_time.py, measurements/2026-10-15_qwen_image_block_time_node03.md):
 *   at 4,123 rows 0.41 s, where nn's took ≈ 11.5 s; at 2,331 rows 0.21 s against 3.76 s. */
template <uint32_t D>
static __device__ inline void amd_rocm_base__zzprivate_attention_limits(uint16_t* o, const uint16_t* query, const uint16_t* k,
                                                                           const uint16_t* v, const uint32_t* limits,
                                                                           uint64_t rows, uint64_t heads, uint64_t q_stride,
                                                                           uint64_t kv_stride, unsigned int* overflowed) {
    constexpr uint32_t HP = D / 4u, KW = (HP + 3u) & ~3u, HD = D / 2u;  /* a lane's half: pairs, padded words, elements */
    constexpr uint32_t TILE = AMD_ROCM_BASE__ZZPRIVATE_SET_TILE, ROWS = AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS;
    constexpr uint32_t LANES = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    __shared__ uint32_t keys[TILE * 2u * KW];                             /* key j's half h, pair w at (2j + h)·KW + w */
    __shared__ uint32_t values[(TILE / 2u) * D];                          /* keys 2i and 2i+1's element d at i·D + d */
    const uint64_t H = heads * D, groups = (rows + ROWS - 1u) / ROWS;
    const uint32_t t = (uint32_t)nn__silicon__lane(), h = t & 1u;
    const float scale = 1.4426950408889634f / nn__silicon__sqrtf((float)D);   /* log2(e) / sqrt(D): base-2 scores */
    for (uint64_t item = nn__silicon__block(); item < heads * groups; item += nn__silicon__blocks()) {
        const uint64_t e = item / groups, g0 = (item - e * groups) * ROWS, r = g0 + t / 2u;
        const bool mine = r < rows;
        const uint32_t limit = mine ? limits[r] : 0u;
        const uint64_t here = rows - g0 < ROWS ? rows - g0 : ROWS;
        uint32_t most = 0u;                                               /* the block's largest limit, the same in every lane */
        for (uint64_t i = 0u; i < here; ++i) most = limits[g0 + i] > most ? limits[g0 + i] : most;
        uint32_t qw[HP];
        const uint32_t* qr = (const uint32_t*)(query + (mine ? r : 0ull) * q_stride + e * D + h * HD);
#pragma unroll
        for (uint32_t w = 0u; w < HP; ++w) qw[w] = mine ? qr[w] : 0u;
        float acc[HD];
#pragma unroll
        for (uint32_t d = 0u; d < HD; ++d) acc[d] = 0.0f;
        float m = -NN__KERNELS__INFINITY, l = 0.0f;
        for (uint64_t base = 0ull; base < most; base += TILE) {
            const uint32_t n = most - base < TILE ? (uint32_t)(most - base) : TILE;
            for (uint32_t i = t; i < TILE * 2u * KW; i += LANES) {        /* the tile's keys, each half on whole loads */
                const uint32_t j = i / (2u * KW), rest = i - j * 2u * KW, hh = rest / KW, w = rest - hh * KW;
                keys[i] = j < n && w < HP ? ((const uint32_t*)(k + (base + j) * kv_stride + e * D + hh * HD))[w] : 0u;
            }
            for (uint32_t i = t; i < (TILE / 2u) * (D / 2u); i += LANES) { /* its values, two keys' same element a word */
                const uint32_t jp = i / (D / 2u), w = i - jp * (D / 2u), j = 2u * jp;
                const uint32_t a = j < n ? ((const uint32_t*)(v + (base + j) * kv_stride + e * D))[w] : 0u;
                const uint32_t b = j + 1u < n ? ((const uint32_t*)(v + (base + j + 1u) * kv_stride + e * D))[w] : 0u;
                values[jp * D + 2u * w] = (a & 0xFFFFu) | (b << 16);
                values[jp * D + 2u * w + 1u] = (a >> 16) | (b & 0xFFFF0000u);
            }
            __syncthreads();                                              /* the tile, before any lane reads it */
            const uint32_t c = limit <= base ? 0u : (limit - base < n ? (uint32_t)(limit - base) : n);
            if (c == TILE)
                amd_rocm_base__zzprivate_set_tile<D, TILE>(acc, m, l, qw, keys + h * KW, values + h * HD, c, scale);
            else if (c > 0u)
                amd_rocm_base__zzprivate_set_tile<D, 0u>(acc, m, l, qw, keys + h * KW, values + h * HD, c, scale);
            __syncthreads();                                              /* every lane done with the tile */
        }
        if (mine) {
            uint16_t* out = o + r * H + e * D + h * HD;
#pragma unroll
            for (uint32_t d = 0u; d < HD; ++d) out[d] = l > 0.0f ? amd_rocm_base__zzpackage_to_half(acc[d] / l, overflowed) : 0u;
        }
    }
}
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_SET_BOUNDS void amd_rocm_base__zzprivate_attention_limits_head(
        uint16_t* out, const uint16_t* query, const uint16_t* keys, const uint16_t* values, const uint32_t* limits, uint64_t rows,
        uint64_t heads, uint64_t q_stride, uint64_t kv_stride, unsigned int* overflowed) {
    amd_rocm_base__zzprivate_attention_limits<D>(out, query, keys, values, limits, rows, heads, q_stride, kv_stride, overflowed);
}
/* What it takes: a head of whole products of 8 columns, 128 at most; q, k and v on four bytes and their strides even
 * (their pairs' loads). */
static void nn_amd_rocm_base__matrix__attention_limits(uint16_t* out, const uint16_t* query, const uint16_t* keys, const uint16_t* values,
                                                        const uint32_t* limits, uint64_t rows, uint64_t heads,
                                                        uint64_t head_dimension, uint64_t q_stride, uint64_t kv_stride,
                                                        unsigned int* overflowed) {
    static const void* const kernels[16] = {           /* a head's width in 8s, less one */
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<8u>,   (const void*)amd_rocm_base__zzprivate_attention_limits_head<16u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<24u>,  (const void*)amd_rocm_base__zzprivate_attention_limits_head<32u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<40u>,  (const void*)amd_rocm_base__zzprivate_attention_limits_head<48u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<56u>,  (const void*)amd_rocm_base__zzprivate_attention_limits_head<64u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<72u>,  (const void*)amd_rocm_base__zzprivate_attention_limits_head<80u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<88u>,  (const void*)amd_rocm_base__zzprivate_attention_limits_head<96u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<104u>, (const void*)amd_rocm_base__zzprivate_attention_limits_head<112u>,
        (const void*)amd_rocm_base__zzprivate_attention_limits_head<120u>, (const void*)amd_rocm_base__zzprivate_attention_limits_head<128u> };
    if (rows == 0u || heads == 0u || head_dimension == 0u || head_dimension % 8u != 0u || head_dimension > 128u
     || ((uint64_t)(uintptr_t)query) % 4u != 0u || ((uint64_t)(uintptr_t)keys) % 4u != 0u || ((uint64_t)(uintptr_t)values) % 4u != 0u
     || q_stride % 2u != 0u || kv_stride % 2u != 0u || ((uint64_t)(uintptr_t)out) % 2u != 0u) {
        nn_base__matrix__attention_limits(out, query, keys, values, limits, rows, heads, head_dimension, q_stride, kv_stride, overflowed);
        return;
    }
    const uint64_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t items = heads * ((rows + AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_SET_ROWS);
    const uint32_t blocks = items < NN__KERNELS__BLOCKS_MAX ? (uint32_t)items : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &query, &keys, &values, &limits, &rows, &heads, &q_stride, &kv_stride, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof query, sizeof keys, sizeof values, sizeof limits, sizeof rows, sizeof heads, sizeof q_stride,
                             sizeof kv_stride, sizeof overflowed };
    nn__silicon__launch(kernels[head_dimension / 8u - 1u], "amd_rocm_base__zzprivate_attention_limits", blocks, (uint32_t)lanes,
                        args, sizes, 10u);
}
/* ⭐ MLA's ABSORB, A WAVE 64 OF A HEAD'S COLUMNS OVER 8 ROWS — nn's `absorb` and `absorb_rows` in nn's order (NN-290's 1a, ▶ nn's
 *   `nn__attention__zzprivate_absorb_head`): a column's sum over the query's `nope` halves, its units of two dealt to 64 partials
 *   (unit `u` to partial `u mod 64`), each a fused chain from +0, then the halving tree. The partials are made in bit-reversed
 *   order, so the tree is a left-to-right pairwise sum each row builds on a stack of seven as they come (▶ `absorb_push`) — the
 *   tree's own additions, so nn's bits. Every weight a wave loads serves 8 rows; the rows' queries, the same for every lane, are
 *   read by the scalar unit. */
#define AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS  8u
/* Partial `v` onto a pairwise tree built left to right, its `n`th leaf (counted from 0): each completed pair added as it closes. */
static __device__ __forceinline__ void amd_rocm_base__zzprivate_absorb_push(float* stack, uint32_t n, float v) {
    uint32_t depth = (uint32_t)__builtin_popcount(n);
#pragma unroll
    for (uint32_t m = n + 1u; (m & 1u) == 0u; m >>= 1) v = nn_base__float__add(stack[--depth], v);
    stack[depth] = v;
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_absorb(
    uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope, uint64_t latent, uint64_t stride,
    float scale, uint64_t rows, unsigned int* overflowed) {
    const uint32_t R = AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS, WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t l = (uint32_t)nn__silicon__lane() % WAVE, wave = (uint32_t)nn__silicon__lane() / WAVE;
    const uint64_t waves = nn__silicon__lanes() / WAVE, groups = latent / WAVE, hg_all = heads * groups;
    const uint64_t items = hg_all * ((rows + R - 1u) / R), units = nope / 2u;
    for (uint64_t x = (uint64_t)nn__silicon__block() * waves + wave; x < items; x += (uint64_t)nn__silicon__blocks() * waves) {
        const uint64_t hg = x % hg_all, t0 = (x / hg_all) * R, h = hg / groups, c = (hg % groups) * WAVE + l;
        const uint16_t* w = weights + h * stride * latent + c;
        const uint16_t* qr[AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS];
        float stack[AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS][7];
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            const uint64_t t = t0 + r < rows ? t0 + r : rows - 1u;   /* a block's last rows read the last row, unwritten */
            qr[r] = query + t * heads * nope + h * nope;
        }
#pragma unroll
        for (uint32_t n = 0u; n < 64u; ++n) {
            const uint32_t p = __builtin_bitreverse32(n) >> 26;            /* the tree's nth leaf: partial p */
            float part[AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS];
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r) part[r] = 0.0f;
            for (uint64_t u = p; u < units; u += 64u) {
                const float w0 = nn__silicon__half_to_float(w[(2u * u) * latent]), w1 = nn__silicon__half_to_float(w[(2u * u + 1u) * latent]);
#pragma unroll
                for (uint32_t r = 0u; r < R; ++r)
                    part[r] = nn_base__float__multiply_add(w1, amd_rocm_base__zzpackage_scalar_half(qr[r], (uint32_t)(2u * u + 1u)),
                              nn_base__float__multiply_add(w0, amd_rocm_base__zzpackage_scalar_half(qr[r], (uint32_t)(2u * u)), part[r]));
            }
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r) amd_rocm_base__zzprivate_absorb_push(stack[r], n, part[r]);
        }
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r)
            if (t0 + r < rows) out[(t0 + r) * heads * latent + h * latent + c] = amd_rocm_base__zzpackage_to_half(stack[r][0] * scale, overflowed);
    }
}
/* Columns in whole waves, a query in whole groups of 8 on 4 bytes for the scalar reads, and `out` apart from the
 * queries; anything else is nn's. */
static bool amd_rocm_base__zzprivate_absorb_fits(const uint16_t* out, const uint16_t* query, uint64_t heads, uint64_t nope,
                                                    uint64_t latent, uint64_t rows) {
    const uint64_t q0 = (uint64_t)(uintptr_t)query, q1 = q0 + rows * heads * nope * 2u;
    const uint64_t o0 = (uint64_t)(uintptr_t)out, o1 = o0 + rows * heads * latent * 2u;
    return heads != 0u && rows != 0u && nope != 0u && latent != 0u && latent % AMD_ROCM_BASE__ZZPRIVATE_WAVE == 0u
        && nope % 8u == 0u && q0 % 4u == 0u && (o1 <= q0 || q1 <= o0);
}
static void amd_rocm_base__zzprivate_absorb_launch(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                      uint64_t latent, uint64_t stride, float scale, uint64_t rows, unsigned int* overflowed) {
    const uint64_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t items = heads * (latent / AMD_ROCM_BASE__ZZPRIVATE_WAVE)
                         * ((rows + AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ABSORB_ROWS);
    const uint64_t want = (items + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &query, &weights, &heads, &nope, &latent, &stride, &scale, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof query, sizeof weights, sizeof heads, sizeof nope, sizeof latent, sizeof stride, sizeof scale,
                             sizeof rows, sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_attention_absorb, "amd_rocm_base__zzprivate_attention_absorb", blocks,
                        (uint32_t)lanes, args, sizes, 10u);
}
static void nn_amd_rocm_base__vector__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads, uint64_t nope,
                                                        uint64_t latent, uint64_t stride, float scale, unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_absorb_fits(out, query, heads, nope, latent, 1u)) {
        nn_base__vector__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, overflowed);
        return;
    }
    amd_rocm_base__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, 1u, overflowed);
}
static void nn_amd_rocm_base__matrix__attention_absorb(uint16_t* out, const uint16_t* query, const uint16_t* weights, uint64_t heads,
                                                             uint64_t nope, uint64_t latent, uint64_t stride, float scale, uint64_t rows,
                                                             unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_absorb_fits(out, query, heads, nope, latent, rows)) {
        nn_base__matrix__attention_absorb(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed);
        return;
    }
    amd_rocm_base__zzprivate_absorb_launch(out, query, weights, heads, nope, latent, stride, scale, rows, overflowed);
}

/* ⭐ MLA's EXPAND AT A LATENT OF 512, A WAVE 4 OF A HEAD'S OUTPUTS OVER 32 ROWS — nn's `expand` and `expand_rows` in nn's order
 *   (NN-290's 1a, ▶ nn's `nn__attention__zzprivate_expand_one`): an output's sum over the latent's 512 halves, its 256 units of two
 *   dealt to 64 partials — lane `l` of the wave partial `l`, its units `l`, `l + 64`, `l + 128`, `l + 192` a fused chain from +0 —
 *   then the halving tree across the wave by exchanges, lane 0 the sum. A wave's four weight rows stay in its registers for its 32
 *   rows, and nothing waits for the block. */
#define AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS  4u
#define AMD_ROCM_BASE__ZZPRIVATE_EXPAND_ROWS  32u
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_expand512(
    uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width, uint64_t stride, uint64_t offset,
    uint64_t rows, unsigned int* overflowed) {
    const uint32_t J = AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS, R = AMD_ROCM_BASE__ZZPRIVATE_EXPAND_ROWS;
    const uint32_t WAVE = AMD_ROCM_BASE__ZZPRIVATE_WAVE, LAT = 512u;
    const uint32_t l = (uint32_t)nn__silicon__lane() % WAVE, wave = (uint32_t)nn__silicon__lane() / WAVE;
    const uint64_t waves = nn__silicon__lanes() / WAVE, per = width / J, outs = heads * per;
    const uint64_t items = outs * ((rows + R - 1u) / R);
    for (uint64_t x = (uint64_t)nn__silicon__block() * waves + wave; x < items; x += (uint64_t)nn__silicon__blocks() * waves) {
        const uint64_t hj = x % outs, t0 = (x / outs) * R, h = hj / per, j0 = (hj % per) * J;
        const uint64_t tn = rows - t0 < R ? rows - t0 : R;
        float wv[AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS][8];               /* lane l's units l + 64k, their two halves each */
#pragma unroll
        for (uint32_t jj = 0u; jj < J; ++jj) {
            const uint16_t* row = weights + (h * stride + offset + j0 + jj) * LAT;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                wv[jj][2u * k] = nn__silicon__half_to_float(row[2u * (l + 64u * k)]);
                wv[jj][2u * k + 1u] = nn__silicon__half_to_float(row[2u * (l + 64u * k) + 1u]);
            }
        }
        for (uint64_t r = 0u; r < tn; ++r) {
            const uint16_t* xr = o + (t0 + r) * heads * LAT + h * LAT;
            float ov[8];
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                ov[2u * k] = nn__silicon__half_to_float(xr[2u * (l + 64u * k)]);
                ov[2u * k + 1u] = nn__silicon__half_to_float(xr[2u * (l + 64u * k) + 1u]);
            }
#pragma unroll
            for (uint32_t jj = 0u; jj < J; ++jj) {
                float part = 0.0f;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) part = nn_base__float__multiply_add(wv[jj][e], ov[e], part);
                const float sum = amd_rocm_base__zzpackage_wave_tree(part);
                if (l == 0u) out[(t0 + r) * heads * width + h * width + j0 + jj] = amd_rocm_base__zzpackage_to_half(sum, overflowed);
            }
        }
    }
}
/* A latent of 512 and outputs in whole fours; anything else is nn's. */
static void amd_rocm_base__zzprivate_expand_launch(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                      uint64_t stride, uint64_t offset, uint64_t rows, unsigned int* overflowed) {
    const uint64_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t items = heads * (width / AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS)
                         * ((rows + AMD_ROCM_BASE__ZZPRIVATE_EXPAND_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_EXPAND_ROWS);
    const uint64_t want = (items + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &o, &weights, &heads, &width, &stride, &offset, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o, sizeof weights, sizeof heads, sizeof width, sizeof stride, sizeof offset, sizeof rows,
                             sizeof overflowed };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_attention_expand512, "amd_rocm_base__zzprivate_attention_expand512",
                        blocks, (uint32_t)lanes, args, sizes, 9u);
}
static void nn_amd_rocm_base__vector__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads, uint64_t width,
                                                        uint64_t latent, uint64_t stride, uint64_t offset, unsigned int* overflowed) {
    if (latent != 512u || heads == 0u || width == 0u || width % AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS != 0u) {
        nn_base__vector__attention_expand(out, o, weights, heads, width, latent, stride, offset, overflowed);
        return;
    }
    amd_rocm_base__zzprivate_expand_launch(out, o, weights, heads, width, stride, offset, 1u, overflowed);
}
static void nn_amd_rocm_base__matrix__attention_expand(uint16_t* out, const uint16_t* o, const uint16_t* weights, uint64_t heads,
                                                             uint64_t width, uint64_t latent, uint64_t stride, uint64_t offset,
                                                             uint64_t rows, unsigned int* overflowed) {
    if (latent != 512u || heads == 0u || width == 0u || rows == 0u || width % AMD_ROCM_BASE__ZZPRIVATE_EXPAND_OUTS != 0u) {
        nn_base__matrix__attention_expand(out, o, weights, heads, width, latent, stride, offset, rows, overflowed);
        return;
    }
    amd_rocm_base__zzprivate_expand_launch(out, o, weights, heads, width, stride, offset, rows, overflowed);
}

/* ══ ⭐ A FEW QUERIES' MIX OVER A FEW STATES AS WIDE AS THE MODEL, A WAVE A SLICE ══════════════════════════════════
 * nn's `nn__vector__attention_states` — a learned query's mix: Inkling 2's block states, a loop layer's messages — runs a block a
 * query and gives a lane a slice of the width, read a half at a time: at 2,304 one to four blocks on the card, each lane
 * nine dependent reads a state, and `MEASURED` 38.7 µs a call, 119 calls a token (rocprof on node03's MI50,
 * measurements/2026-11-24_nn207_inkling2_rates_node03.md ⑦). Here, as the norm's slices are (▶ primitives.cuh), a wave
 * takes a query's sums whole itself — eight halves a read, the reads of every group and every state issued before the
 * first is waited on, the lanes' parts through the family's shuffles — so it needs no other wave, no shared memory and no
 * wait for its block; and the query's row is cut across waves (`cuts`), each writing its own groups of eight. Every wave
 * of a query sums the same halves in the same order, so every wave holds the same weights to the bit. `MEASURED` (rocprof
 * on node03's MI50, 300 calls a shape at 2,304, the harness in measurements/2026-11-24_nn207_inkling2_rates_node03_
 * artifacts/states/): one query over four states and the current 8.3 µs, three 8.0–8.5, four over two with no current
 * 5.9, one over one and the current 6.2.
 * The arithmetic is nn's: the current state normed as `rmsnorm` norms it, with no weight, and rounded to a half as a
 * stored state is; the scores over √width; the softmax from the largest; the stored states weighed in their order, then
 * the current, each a fused multiply-add, and the sum over the total rounded once into `o`, its overflow in the fault
 * word. The products are the card's dot (`nn__silicon__dot2`) and summed eight to a lane before the fold, so a score's
 * last bits are this kernel's own.
 * A kernel for each pair of counts a lane holds — groups of eight (`HELD`: rows up to 1,024, 3,072 or 6,144 halves) and
 * stored states (`STATES`: 2, 4 or 8) — so a call reads what its shape uses. A group past the row, or a state past the
 * call's, is read from a row that exists and taken as zeros, so the reads are issued without a branch; a zero added to
 * a sum leaves it as it was, so a call's answer does not depend on which kernel takes it (`REASONED`: x + 0 is x, and a
 * score's sign of zero does not reach its exponential). Widths that are not whole groups of eight or are past 6,144,
 * memory not on 16 bytes, or an output that overlaps what is read take nn's door. */
#define AMD_ROCM_BASE__ZZPRIVATE_STATES_HELD 12u     /* groups of eight a lane holds at most: rows up to 6,144 halves */

/* Eight halves by eight onto `c`: four of the card's dots. */
static __device__ inline float amd_rocm_base__zzprivate_states_dot8(uint4 first, uint4 second, float c) {
    c = nn__silicon__dot2(first.x, second.x, c);
    c = nn__silicon__dot2(first.y, second.y, c);
    c = nn__silicon__dot2(first.z, second.z, c);
    return nn__silicon__dot2(first.w, second.w, c);
}
/* ⭐ A FLOAT AS A HALF BY THE CARD'S OWN CONVERSION (`v_cvt_f16_f32`), FENCED: the empty asm makes the float a value of
 *   its own, so the compiler cannot fold the multiply that made it into the conversion — the `v_fma_mixlo_f16`, one
 *   rounding for nn's two, that keeps the family's `to_half` off this instruction (▶ kernels.cuh). One instruction where
 *   `to_half` is ten and carries nn's conversion for every half it does not take itself: with `to_half`, the current's
 *   48 conversions unrolled made this kernel 46 KB of code, and in a loop of one copy, re-reading its groups, it was
 *   2.4 µs of a call's 12. nn's fault word is raised exactly where a finite float's half is infinite, so `_fault` raises
 *   it there. `MEASURED` on gfx906 (node03, ROCm 6.1.3), the sweep in measurements/2026-11-24_nn207_inkling2_rates_node03_
 *   artifacts/states/: against the family's `to_half` over all 2^32 floats 0 halves differ and the fault rule disagrees
 *   with its fault word at 0, and over 238,245,376 products of a half and a gain formed before the fence 0 halves differ
 *   — the same sweeps against its answer with the low bit flipped, and the rule inverted, find every one; the products'
 *   ISA a `v_mul_f32` then a `v_cvt_f16_f32`, no `v_fma_mix`. */
static __device__ inline uint32_t amd_rocm_base__zzprivate_states_half(float f) {
    __asm__ volatile("" : "+v"(f));
    return (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)f);
}
static __device__ inline uint32_t amd_rocm_base__zzprivate_states_half_fault(float f, unsigned int* overflowed) {
    const uint32_t h = amd_rocm_base__zzprivate_states_half(f);
    if ((h & 0x7FFFu) == 0x7C00u && (__builtin_bit_cast(uint32_t, f) & 0x7FFFFFFFu) < 0x7F800000u) *overflowed = NN__KERNELS__OVERFLOWED;
    return h;
}
/* Eight halves normed: each `x · gain` rounded to a half, as a stored state is. */
static __device__ inline uint4 amd_rocm_base__zzprivate_states_normed8(uint4 values, float gain) {
    const uint32_t xs[4] = { values.x, values.y, values.z, values.w };
    uint32_t out[4];
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k)
        out[k] = amd_rocm_base__zzprivate_states_half(nn__silicon__half_to_float((uint16_t)(xs[k] & 0xFFFFu)) * gain)
               | (amd_rocm_base__zzprivate_states_half(nn__silicon__half_to_float((uint16_t)(xs[k] >> 16)) * gain) << 16);
    return make_uint4(out[0], out[1], out[2], out[3]);
}
/* Eight halves weighed onto eight sums, each a fused multiply-add. */
static __device__ inline void amd_rocm_base__zzprivate_states_weigh8(uint4 values, float weight, float* sum) {
    const uint32_t xs[4] = { values.x, values.y, values.z, values.w };
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        sum[2u * k]      = __builtin_fmaf(weight, nn__silicon__half_to_float((uint16_t)(xs[k] & 0xFFFFu)), sum[2u * k]);
        sum[2u * k + 1u] = __builtin_fmaf(weight, nn__silicon__half_to_float((uint16_t)(xs[k] >> 16)), sum[2u * k + 1u]);
    }
}
template <uint32_t HELD, uint32_t STATES>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_states(uint16_t* o, const uint16_t* q,
        const uint16_t* states, const uint16_t* current, uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current,
        uint64_t cuts, float epsilon, unsigned int* overflowed) {
    const uint32_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint32_t lane = nn__silicon__lane() % W, waves = nn__silicon__lanes() / W;
    const uint32_t groups = (uint32_t)(width / 8u), held = (groups + W - 1u) / W, per = (held + (uint32_t)cuts - 1u) / (uint32_t)cuts;
    const uint32_t stored = (uint32_t)rows;
    const bool has_current = with_current != 0u;
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);
    const float scale = 1.0f / nn__silicon__sqrtf((float)width);
    for (uint64_t task = (uint64_t)nn__silicon__block() * waves + nn__silicon__lane() / W; task < queries * cuts;
         task += (uint64_t)nn__silicon__blocks() * waves) {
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
            squares = amd_rocm_base__zzprivate_states_dot8(ck[k], ck[k], squares);
#pragma unroll
            for (uint32_t t = 0u; t < STATES; ++t) {
                const uint4 sv = ((const uint4*)(const void*)(t < stored ? states + (uint64_t)t * width : qh))[at];
                weight[t] = amd_rocm_base__zzprivate_states_dot8(qk[k], in && t < stored ? sv : none, weight[t]);
            }
        }
        /* ② the lanes' parts folded: every lane holds the sums */
#pragma unroll
        for (uint32_t m = 1u; m < W; m <<= 1) {
            squares += amd_rocm_base__zzpackage_xor(squares, m);
#pragma unroll
            for (uint32_t t = 0u; t < STATES; ++t) weight[t] += amd_rocm_base__zzpackage_xor(weight[t], m);
        }
        /* ③ the current normed, a half an element, from the groups ① holds, and its score */
        if (has_current) {
            gain = 1.0f / nn__silicon__sqrtf(squares / (float)width + epsilon);
#pragma unroll
            for (uint32_t k = 0u; k < HELD; ++k)
                mine = amd_rocm_base__zzprivate_states_dot8(qk[k], amd_rocm_base__zzprivate_states_normed8(ck[k], gain), mine);
#pragma unroll
            for (uint32_t m = 1u; m < W; m <<= 1) mine += amd_rocm_base__zzpackage_xor(mine, m);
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
        /* ⑤ this wave's groups of the query's row: the states weighed in their order, then the current, overflowed the total */
        uint4* orow = (uint4*)(void*)(o + h * width);
#pragma unroll 1
        for (uint32_t k = k0; k < k1; ++k) {
            const uint32_t g = lane + k * W;
            const bool in = g < groups;
            const uint32_t at = in ? g : 0u;
            uint4 sv[STATES];
#pragma unroll
            for (uint32_t t = 0u; t < STATES; ++t) sv[t] = ((const uint4*)(const void*)(t < stored ? states + (uint64_t)t * width : qh))[at];
            const uint4 cv = cr[at];
            if (in) {
                float sum[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                for (uint32_t t = 0u; t < STATES; ++t)
                    if (t < stored) amd_rocm_base__zzprivate_states_weigh8(sv[t], weight[t], sum);
                if (has_current) amd_rocm_base__zzprivate_states_weigh8(amd_rocm_base__zzprivate_states_normed8(cv, gain), mine, sum);
                uint32_t out[4];
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e)
                    out[e] = amd_rocm_base__zzprivate_states_half_fault(sum[2u * e] / total, overflowed)
                           | (amd_rocm_base__zzprivate_states_half_fault(sum[2u * e + 1u] / total, overflowed) << 16);
                orow[g] = make_uint4(out[0], out[1], out[2], out[3]);
            }
        }
    }
}
static inline bool amd_rocm_base__zzprivate_states_apart(const uint16_t* first, uint64_t length, const uint16_t* second, uint64_t m) {
    return first + length <= second || second + m <= first;
}
static void nn_amd_rocm_base__vector__attention_states(uint16_t* out, const uint16_t* q, const uint16_t* states, const uint16_t* current,
                                                        uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current,
                                                        float epsilon, unsigned int* overflowed) {
    static const void* const kernels[3][3] = {          /* by groups a lane holds (2, 6, 12), then stored states (2, 4, 8) */
        { (const void*)amd_rocm_base__zzprivate_attention_states<2u, 2u>,  (const void*)amd_rocm_base__zzprivate_attention_states<2u, 4u>,
          (const void*)amd_rocm_base__zzprivate_attention_states<2u, 8u> },
        { (const void*)amd_rocm_base__zzprivate_attention_states<6u, 2u>,  (const void*)amd_rocm_base__zzprivate_attention_states<6u, 4u>,
          (const void*)amd_rocm_base__zzprivate_attention_states<6u, 8u> },
        { (const void*)amd_rocm_base__zzprivate_attention_states<12u, 2u>, (const void*)amd_rocm_base__zzprivate_attention_states<12u, 4u>,
          (const void*)amd_rocm_base__zzprivate_attention_states<12u, 8u> } };
    const uint64_t W = AMD_ROCM_BASE__ZZPRIVATE_WAVE, held = (width / 8u + W - 1u) / W, count = rows + (with_current != 0u ? 1u : 0u);
    const uint64_t span = queries * width;
    if (queries == 0u || width == 0u || width % 8u != 0u || held > AMD_ROCM_BASE__ZZPRIVATE_STATES_HELD || count == 0u
     || count > NN__ATTENTION__STATES_MAX || ((uint64_t)(uintptr_t)out) % 16u != 0u || ((uint64_t)(uintptr_t)q) % 16u != 0u
     || (rows != 0u && ((uint64_t)(uintptr_t)states) % 16u != 0u) || (with_current != 0u && ((uint64_t)(uintptr_t)current) % 16u != 0u)
     || !amd_rocm_base__zzprivate_states_apart(out, span, q, span)
     || (rows != 0u && !amd_rocm_base__zzprivate_states_apart(out, span, states, rows * width))
     || (with_current != 0u && !amd_rocm_base__zzprivate_states_apart(out, span, current, width))) {
        nn_base__vector__attention_states(out, q, states, current, queries, width, rows, with_current, epsilon, overflowed);
        return;
    }
    const void* kernel = kernels[held <= 2u ? 0 : held <= 6u ? 1 : 2][rows <= 2u ? 0 : rows <= 4u ? 1 : 2];
    /* a wave a block (`MEASURED` the same as four a block, within 0.3 µs at each shape above); each query's row cut
     * across as many waves as the card holds at once for this many queries, at most a wave a group of a lane */
    const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    uint64_t cuts = (uint64_t)amd_rocm_base__zzpackage_resident(kernel, threads, 0u) / queries;
    cuts = cuts < 1u ? 1u : cuts > held ? held : cuts;
    cuts = (held + (held + cuts - 1u) / cuts - 1u) / ((held + cuts - 1u) / cuts);     /* no cut left without a group */
    const uint64_t want = queries * cuts;
    const uint32_t blocks = want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &q, &states, &current, &queries, &width, &rows, &with_current, &cuts, &epsilon, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof q, sizeof states, sizeof current, sizeof queries, sizeof width, sizeof rows,
                             sizeof with_current, sizeof cuts, sizeof epsilon, sizeof overflowed };
    nn__silicon__launch(kernel, "amd_rocm_base__zzprivate_attention_states", blocks, threads, args, sizes, 11u);
}
/* ⭐ INKLING 2'S WINDOW OVER A CHUNK'S ROWS (NN-236) — nn's `nn__matrix__attention_window_scores` gives a lane a query head and eight
 *   keys straight from memory, and its `nn__matrix__attention_window_mix` a block a (row, query head) whose lanes walk the row's whole
 *   window one key after another: `MEASURED` (the door bench, node03's MI50) a sliding layer's chunk — 256 rows over 1,024
 *   keys each — 8.7 ms for the scores and 3.9 for the mix, a full layer's 38 rows over 20,000 keys 51.6 and 16.3; in Inkling
 *   2's 20k prompt 40.7 s and 17.4 of the card's 150.8 busy (measurements/2026-12-01_inkling_trace_node03.md).
 *   Row `u`'s keys are the cache's rows from `u·k_row` on, so a kv head's rows over the chunk read one run of key rows, the
 *   union of their windows. The scores are the GEMM they are over that run — its rows each chunk row's query heads of the
 *   group, its columns the run's key rows — 64 by 64 a block, staged as the prompt's causal tile above, a lane 4 rows by 4
 *   keys 16 apart; a tile no row's window reaches is not run, and inside one a key outside its row's window is not written.
 *   Each score is nn's: one chain of `dot2` over the width's pairs in order, and the bias's over the rank's pairs, joined as
 *   nn's body compiles them — the bias times 1/√rank rounded, then the dot times 1/√D added in one fused step — the bias
 *   states of the tile's rows and the table's rows they reach staged beside the keys (a table row a distance, so a tile's 64
 *   keys reach at most 64 + 63 of them where `k_row` and `step` move a row's window at most one row a row). The mix gives a
 *   wave `A` rows' answers at a head of 128, a lane two elements, and the block's four waves four runs of rows over one
 *   staging of the run's values, 32 keys at a time: a row's weights are the same for the whole wave, so they come through
 *   the scalar unit, and a key outside a row's window is a branch the wave takes together — each element nn's chains over
 *   its row's window in chunks from its first key (▶ `AMD_ROCM_BASE__ZZPRIVATE_CHUNK`), a key outside it skipped rather than
 *   added as nought. So both are nn's
 *   generic bodies' to the bit on the same card (the bench's BENCH_DUMP, every case) — but for the scores on a card with
 *   matrix cores, whose dots are the matrix cores' (▶ kernels.cuh's `ZZPACKAGE_MATRIX`). The softmax between them stays nn's:
 *   0.76 s of the same prompt. */
#define AMD_ROCM_BASE__ZZPRIVATE_WS_PAIRS 16u      /* the bias's pairs at most: a rank of 32 */
#define AMD_ROCM_BASE__ZZPRIVATE_WS_TABLE 128u     /* the table's rows a tile reaches at most */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_window_scores_tile(
        float* scores, uint64_t p_row, const uint16_t* q, const uint16_t* k, uint64_t kr, const uint16_t* bq, const uint16_t* table,
        uint64_t last, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t rank,
        uint64_t rows) {
    __shared__ uint32_t qs[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    __shared__ uint32_t ks[64][AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u + 1u];
    __shared__ uint32_t bs[64][AMD_ROCM_BASE__ZZPRIVATE_WS_PAIRS + 1u];
    __shared__ uint32_t ts[AMD_ROCM_BASE__ZZPRIVATE_WS_TABLE][AMD_ROCM_BASE__ZZPRIVATE_WS_PAIRS + 1u];
    const uint32_t t = (uint32_t)nn__silicon__lane(), n = (uint32_t)nn__silicon__lanes();
    const uint32_t tr = (t / 16u) * 4u, tp = t % 16u;
    const uint64_t group = query_heads / key_value_heads, M = rows * group, row = key_value_heads * head_dimension, pairs = rank / 2u, d = kr + step;
    const uint64_t longest = len0 + (rows - 1u) * step, keys = (rows - 1u) * kr + longest;   /* the run the chunk reads */
    const uint64_t mt = (M + 63u) / 64u, nt = (keys + 63u) / 64u, low = last + 1u - longest;  /* the table's first row read */
    const uint32_t* bq2 = (const uint32_t*)(const void*)bq;
    const uint32_t* table2 = (const uint32_t*)(const void*)table;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dimension), bias_scale = 1.0f / nn__silicon__sqrtf((float)rank);
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * mt * nt; b += nn__silicon__blocks()) {
        const uint64_t g = b / (mt * nt), mi = (b / nt) % mt, ni = b % nt, m0 = mi * 64u, a0 = ni * 64u;
        const uint64_t u_lo = m0 / group, u_hi = (m0 + 63u < M ? m0 + 63u : M - 1u) / group;
        if (a0 + 64u <= u_lo * kr || a0 >= u_hi * kr + len0 + u_hi * step) continue;   /* no row's window reaches the tile */
        /* the table's rows the tile's keys reach from its rows — key `a` of row `u` reads row `last + 1 − len0 + a − u·d` */
        const int64_t from = (int64_t)last + 1 - (int64_t)len0 + (int64_t)a0;
        int64_t lo = from - (int64_t)(u_hi * d), hi = from + 63 - (int64_t)(u_lo * d);
        if (lo < (int64_t)low) lo = (int64_t)low;
        if (hi > (int64_t)last) hi = (int64_t)last;
        for (uint32_t i = t; i < 64u * (uint32_t)pairs; i += n) {
            const uint32_t r = i / (uint32_t)pairs, e = i % (uint32_t)pairs;
            const uint64_t m = m0 + r;
            bs[r][e] = m < M ? bq2[((m / group) * query_heads + g * group + m % group) * pairs + e] : 0u;
        }
        for (uint32_t i = t; hi >= lo && i < (uint32_t)(hi - lo + 1) * (uint32_t)pairs; i += n) {
            const uint32_t r = i / (uint32_t)pairs, e = i % (uint32_t)pairs;
            ts[r][e] = table2[((uint64_t)lo + r) * pairs + e];
        }
#if AMD_ROCM_BASE__ZZPACKAGE_MATRIX
        /* ⭐ ON THE MATRIX CORES: a wave sixteen of the tile's rows by its 64 keys, sixteen of the head a step — the staging
         *   the same, the dots the matrix cores' (fp16 products summed in fp32 in their own order, so within the bench's
         *   bound of nn's, not its bits); the bias's dot and the join as below. A lane's rows `16 w + 4 (l / 16) ..` at key
         *   `16 c + l % 16` (▶ kernels.cuh's layout). */
        const uint32_t lw = t / 64u, lr = (t % 64u) % 16u, lg = (t % 64u) / 16u;   /* the lane's wave, row and column group */
        amd_rocm_base__matrix_float4 mf[4];
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) mf[c] = amd_rocm_base__matrix_float4{0.0f, 0.0f, 0.0f, 0.0f};
#else
        float sum[4][4];
#pragma unroll
        for (uint32_t a = 0u; a < 4u; ++a)
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) sum[a][j] = 0.0f;
#endif
        for (uint64_t k0 = 0u; k0 < head_dimension; k0 += AMD_ROCM_BASE__ZZPRIVATE_CS_KT) {
            for (uint32_t h = 0u; h < 2u; ++h) {                /* 64 query rows and 64 keys, eight halves an item, two a lane */
                const uint32_t i = t + n * h, r = i / 8u, c = (i % 8u) * 4u;
                uint4 qv = make_uint4(0u, 0u, 0u, 0u), kv = make_uint4(0u, 0u, 0u, 0u);
                const uint64_t m = m0 + r, a = a0 + r;
                if (m < M)
                    qv = *(const uint4*)(const void*)(q + ((m / group) * query_heads + g * group + m % group) * head_dimension + k0 + 2u * c);
                if (a < keys)
                    kv = *(const uint4*)(const void*)(k + a * row + g * head_dimension + k0 + 2u * c);
                qs[r][c] = qv.x; qs[r][c + 1u] = qv.y; qs[r][c + 2u] = qv.z; qs[r][c + 3u] = qv.w;
                ks[r][c] = kv.x; ks[r][c + 1u] = kv.y; ks[r][c + 2u] = kv.z; ks[r][c + 3u] = kv.w;
            }
            __syncthreads();
#if AMD_ROCM_BASE__ZZPACKAGE_MATRIX
#pragma unroll
            for (uint32_t st = 0u; st < AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 16u; ++st) {
                const uint32_t cw = 8u * st + 2u * lg;
                const amd_rocm_base__matrix_half4 a = amd_rocm_base__zzpackage_matrix_halves(qs[16u * lw + lr][cw], qs[16u * lw + lr][cw + 1u]);
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c)
                    mf[c] = amd_rocm_base__zzpackage_matrix(a, amd_rocm_base__zzpackage_matrix_halves(ks[16u * c + lr][cw], ks[16u * c + lr][cw + 1u]),
                                                            mf[c]);
            }
#else
            for (uint32_t c = 0u; c < AMD_ROCM_BASE__ZZPRIVATE_CS_KT / 2u; ++c) {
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
#endif
            __syncthreads();
        }
#if AMD_ROCM_BASE__ZZPACKAGE_MATRIX
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t rr = 16u * lw + 4u * amd_rocm_base__zzpackage_matrix_rows(lg) + e;   /* the tile's row this lane holds */
            const uint64_t m = m0 + rr;
            if (m >= M) continue;
            const uint64_t u = m / group, h = g * group + m % group, first = u * kr, length = len0 + u * step;
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint64_t key = a0 + 16u * c + lr;
                if (key < first || key >= first + length) continue;
                const uint32_t at = (uint32_t)(from + (int64_t)(16u * c + lr) - (int64_t)(u * d) - lo);
                float bias = 0.0f;
                for (uint32_t q2 = 0u; q2 < (uint32_t)pairs; ++q2) bias = nn__silicon__dot2(bs[rr][q2], ts[at][q2], bias);
                scores[u * p_row + h * length + (key - first)] = __builtin_fmaf(mf[c][e], scale, bias * bias_scale);
            }
        }
#else
#pragma unroll
        for (uint32_t a = 0u; a < 4u; ++a) {
            const uint64_t m = m0 + tr + a;
            if (m >= M) continue;
            const uint64_t u = m / group, h = g * group + m % group, first = u * kr, length = len0 + u * step;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint64_t key = a0 + tp + 16u * j;
                if (key < first || key >= first + length) continue;
                const uint32_t at = (uint32_t)(from + (int64_t)(tp + 16u * j) - (int64_t)(u * d) - lo);
                float bias = 0.0f;
                for (uint32_t e = 0u; e < (uint32_t)pairs; ++e) bias = nn__silicon__dot2(bs[tr + a][e], ts[at][e], bias);
                scores[u * p_row + h * length + (key - first)] = __builtin_fmaf(sum[a][j], scale, bias * bias_scale);   /* as nn's compiles */
            }
        }
#endif
        __syncthreads();                                         /* the states and the table read before the next tile's */
    }
}
/* Through the tiles where a row's window moves at most one key row a row (`k_row` nought or a key row, `step` nought or one,
 * not both one), the width is whole slices of 64, the queries and keys start on sixteen bytes, the bias's rank is even and
 * at most 32 on four, and the table reaches the longest row's furthest key; else nn's. */
static void nn_amd_rocm_base__matrix__attention_window_scores(float* scores, uint64_t p_row, const uint16_t* query, const uint16_t* k, uint64_t k_row,
                                                               const uint16_t* bq, const uint16_t* table, uint64_t last, uint64_t len0,
                                                               uint64_t step, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                               uint64_t rank, uint64_t rows) {
    const uint64_t row = key_value_heads * head_dimension, kr = row != 0u && k_row == row ? 1u : 0u;
    if (rows == 0u || len0 == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension % AMD_ROCM_BASE__ZZPRIVATE_CS_KT != 0u
        || (k_row != 0u && k_row != row) || kr + step > 1u || rank == 0u || rank % 2u != 0u
        || rank / 2u > AMD_ROCM_BASE__ZZPRIVATE_WS_PAIRS || last + 1u < len0 + (rows - 1u) * step
        || ((uint64_t)(uintptr_t)query) % 16u != 0u || ((uint64_t)(uintptr_t)k) % 16u != 0u
        || ((uint64_t)(uintptr_t)bq) % 4u != 0u || ((uint64_t)(uintptr_t)table) % 4u != 0u) {
        nn_base__matrix__attention_window_scores(scores, p_row, query, k, k_row, bq, table, last, len0, step, query_heads, key_value_heads, head_dimension, rank, rows);
        return;
    }
    const uint64_t keys = (rows - 1u) * kr + len0 + (rows - 1u) * step;
    const uint64_t tiles = key_value_heads * ((rows * (query_heads / key_value_heads) + 63u) / 64u) * ((keys + 63u) / 64u);
    const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &p_row, &query, &k, (void*)&kr, &bq, &table, &last, &len0, &step, &query_heads, &key_value_heads, &head_dimension, &rank, &rows };
    const size_t sizes[] = { sizeof scores, sizeof p_row, sizeof query, sizeof k, sizeof kr, sizeof bq, sizeof table, sizeof last, sizeof len0,
                             sizeof step, sizeof query_heads, sizeof key_value_heads, sizeof head_dimension, sizeof rank, sizeof rows };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_window_scores_tile, "amd_rocm_base__zzprivate_window_scores_tile", blocks,
                        AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args, sizes, 15u);
}
/* ⭐ A WINDOW'S ROWS MIXED BY WAVES (NN-236, NN-274) — `nn__matrix__attention_window_mix` over a block of (row, query head)s of a key
 *   head, `A` a wave, row `u` `len0 + u · step` positions from key row `u · kr`: the block's values staged in shared memory
 *   `KT` keys at a time and read by every row of the block, a lane two elements; each row's sums nn's — a chunk of 256 of its
 *   own positions a chain of `fmaf(w, value, part)` from nought in order, the chunks' sums added in order (▶ nn's
 *   `nn_base__attention__sum_in_order`), the next chunk's chain from nought. */
#define AMD_ROCM_BASE__ZZPRIVATE_WV_KT    32u      /* the mix's keys a stage */
template <uint32_t A>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_window_mix_waves(
        uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* vector, uint64_t kr, uint64_t len0, uint64_t step,
        uint64_t query_heads, uint64_t key_value_heads, uint64_t rows, unsigned int* overflowed) {
    const uint32_t KT = AMD_ROCM_BASE__ZZPRIVATE_WV_KT, D = 128u, BM = 4u * A;
    __shared__ uint32_t vs[AMD_ROCM_BASE__ZZPRIVATE_WV_KT][64];
    const uint32_t t = (uint32_t)nn__silicon__lane(), l = t % 64u;
    const uint32_t w = __builtin_amdgcn_readfirstlane(t / 64u);
    const uint64_t group = query_heads / key_value_heads, M = rows * group, row = key_value_heads * D, mt = (M + BM - 1u) / BM;
    for (uint64_t b = nn__silicon__block(); b < key_value_heads * mt; b += nn__silicon__blocks()) {
        const uint64_t g = b / mt, m0 = (b % mt) * BM;
        const uint64_t u_lo = m0 / group, u_hi = (m0 + BM - 1u < M ? m0 + BM - 1u : M - 1u) / group;
        const uint64_t start = u_lo * kr, end = u_hi * kr + len0 + u_hi * step;      /* the union of the block's windows */
        const __attribute__((address_space(4))) float* pr[A];
        uint64_t first[A], past[A], most_first = 0u, least_past = ~0ull;
#pragma unroll
        for (uint32_t a = 0u; a < A; ++a) {
            const uint64_t m = m0 + w * A + a, u = (m < M ? m : M - 1u) / group, length = len0 + u * step;
            first[a] = u * kr; past[a] = m < M ? first[a] + length : first[a];
            pr[a] = (const __attribute__((address_space(4))) float*)(const void*)(scores + u * p_row + (g * group + m % group) * length);
            if (m < M) { most_first = first[a] > most_first ? first[a] : most_first; least_past = past[a] < least_past ? past[a] : least_past; }
        }
        const uint16_t* vg = vector + g * D;
        uint4 vn[2];
        auto fetch = [&](uint64_t pos0) {                       /* a stage's values, KT keys by 64 pairs, two loads a lane */
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t i = t + 256u * h, r = i / 16u, c = (i % 16u) * 4u;
                const uint64_t key = pos0 + r;
                vn[h] = key < end ? *(const uint4*)(const void*)(vg + key * row + 2u * c) : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        float part[A][2], sum[A][2];       /* a chunk's chain from the row's first key (▶ AMD_ROCM_BASE__ZZPRIVATE_CHUNK), the chunks' sums */
#pragma unroll
        for (uint32_t a = 0u; a < A; ++a) { part[a][0] = 0.0f; part[a][1] = 0.0f; sum[a][0] = 0.0f; sum[a][1] = 0.0f; }
        fetch(start);
        for (uint64_t pos0 = start; pos0 < end; pos0 += KT) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t i = t + 256u * h, r = i / 16u, c = (i % 16u) * 4u;
                vs[r][c] = vn[h].x; vs[r][c + 1u] = vn[h].y; vs[r][c + 2u] = vn[h].z; vs[r][c + 3u] = vn[h].w;
            }
            __syncthreads();
            if (pos0 + KT < end) fetch(pos0 + KT);
            const uint64_t span = end - pos0 < KT ? end - pos0 : KT;
            bool whole = true;                                    /* no row of the wave starts a chunk inside the stage */
#pragma unroll
            for (uint32_t a = 0u; a < A; ++a) {
                const uint64_t off = (pos0 - first[a]) % AMD_ROCM_BASE__ZZPRIVATE_CHUNK;
                if ((off == 0u && pos0 != first[a]) || off + KT > AMD_ROCM_BASE__ZZPRIVATE_CHUNK) whole = false;
            }
            if (span == KT && pos0 >= most_first && pos0 + KT <= least_past && whole) {   /* every row every key, inside its chunks */
#pragma unroll
                for (uint32_t c = 0u; c < KT; ++c) {
                    const uint32_t x = vs[c][l];
                    const float v0 = nn__silicon__half_to_float((uint16_t)(x & 0xFFFFu)), v1 = nn__silicon__half_to_float((uint16_t)(x >> 16));
#pragma unroll
                    for (uint32_t a = 0u; a < A; ++a) {
                        const float wgt = pr[a][pos0 + c - first[a]];
                        part[a][0] = __builtin_fmaf(wgt, v0, part[a][0]);
                        part[a][1] = __builtin_fmaf(wgt, v1, part[a][1]);
                    }
                }
            } else if (span == KT && pos0 >= most_first && pos0 + KT <= least_past) {     /* every row of the wave overflowed every key */
#pragma unroll
                for (uint32_t c = 0u; c < KT; ++c) {
                    const uint32_t x = vs[c][l];
                    const float v0 = nn__silicon__half_to_float((uint16_t)(x & 0xFFFFu)), v1 = nn__silicon__half_to_float((uint16_t)(x >> 16));
#pragma unroll
                    for (uint32_t a = 0u; a < A; ++a) {
                        const uint64_t at = pos0 + c - first[a];
                        if (at != 0u && at % AMD_ROCM_BASE__ZZPRIVATE_CHUNK == 0u) {
                            sum[a][0] = nn_base__attention__sum_in_order(sum[a][0], at / AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u, part[a][0]);
                            sum[a][1] = nn_base__attention__sum_in_order(sum[a][1], at / AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u, part[a][1]);
                            part[a][0] = 0.0f; part[a][1] = 0.0f;
                        }
                        const float wgt = pr[a][at];
                        part[a][0] = __builtin_fmaf(wgt, v0, part[a][0]);
                        part[a][1] = __builtin_fmaf(wgt, v1, part[a][1]);
                    }
                }
            } else {
                for (uint32_t c = 0u; c < (uint32_t)span; ++c) {
                    const uint64_t key = pos0 + c;
                    const uint32_t x = vs[c][l];
                    const float v0 = nn__silicon__half_to_float((uint16_t)(x & 0xFFFFu)), v1 = nn__silicon__half_to_float((uint16_t)(x >> 16));
#pragma unroll
                    for (uint32_t a = 0u; a < A; ++a) {
                        if (key < first[a] || key >= past[a]) continue;
                        const uint64_t at = key - first[a];
                        if (at != 0u && at % AMD_ROCM_BASE__ZZPRIVATE_CHUNK == 0u) {
                            sum[a][0] = nn_base__attention__sum_in_order(sum[a][0], at / AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u, part[a][0]);
                            sum[a][1] = nn_base__attention__sum_in_order(sum[a][1], at / AMD_ROCM_BASE__ZZPRIVATE_CHUNK - 1u, part[a][1]);
                            part[a][0] = 0.0f; part[a][1] = 0.0f;
                        }
                        const float wgt = pr[a][at];
                        part[a][0] = __builtin_fmaf(wgt, v0, part[a][0]);
                        part[a][1] = __builtin_fmaf(wgt, v1, part[a][1]);
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (uint32_t a = 0u; a < A; ++a) {
            const uint64_t m = m0 + w * A + a;
            if (m >= M) continue;
            const uint64_t u = m / group, h = g * group + m % group;
            const uint64_t last = (len0 + u * step - 1u) / AMD_ROCM_BASE__ZZPRIVATE_CHUNK;   /* the row's last chunk */
            out[u * o_row + h * D + 2u * l] = nn_base__half__from_float(nn_base__attention__sum_in_order(sum[a][0], last, part[a][0]), overflowed);
            out[u * o_row + h * D + 2u * l + 1u] = nn_base__half__from_float(nn_base__attention__sum_in_order(sum[a][1], last, part[a][1]), overflowed);
        }
    }
}
/* Through the waves where `v_row` is nought or a value row, the head 128 and the values on sixteen bytes; else nn's. The most
 * rows a wave whose blocks still fill the blocks the card holds at once: `MEASURED` (the door bench, node03's MI50, the mix
 * alone in µs at 1, 2 and 4 rows a wave) a full layer's 38 rows over 20,000 keys 1,278, 1,417, 1,728; 100 rows over 700 297,
 * 159, 165; a sliding layer's 256 rows over 1,024 1,377, 618, 468; 37 rows over 1,024 116, 148, 120 — the rule takes the best
 * of each but the 100 rows' (4 rows a wave, 4% from it). */
static void nn_amd_rocm_base__matrix__attention_window_mix(uint16_t* out, uint64_t o_row, const float* scores, uint64_t p_row, const uint16_t* values,
                                                            uint64_t v_row, uint64_t len0, uint64_t step, uint64_t query_heads, uint64_t key_value_heads,
                                                            uint64_t head_dimension, uint64_t rows, unsigned int* overflowed) {
    const uint64_t row = key_value_heads * head_dimension, kr = row != 0u && v_row == row ? 1u : 0u;
    if (rows == 0u || len0 == 0u || key_value_heads == 0u || query_heads % key_value_heads != 0u || head_dimension != 128u || (v_row != 0u && v_row != row)
        || ((uint64_t)(uintptr_t)values) % 16u != 0u) {
        nn_base__matrix__attention_window_mix(out, o_row, scores, p_row, values, v_row, len0, step, query_heads, key_value_heads, head_dimension, rows, overflowed);
        return;
    }
    const void* kernels[3] = { (const void*)amd_rocm_base__zzprivate_window_mix_waves<1u>, (const void*)amd_rocm_base__zzprivate_window_mix_waves<2u>,
                               (const void*)amd_rocm_base__zzprivate_window_mix_waves<4u> };
    const uint32_t threads = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t M = rows * (query_heads / key_value_heads);
    uint32_t which = 0u;
    uint64_t tiles = key_value_heads * ((M + 3u) / 4u);
    for (uint32_t i = 2u; i > 0u; --i) {
        const uint64_t bm = 4u << i, these = key_value_heads * ((M + bm - 1u) / bm);
        if (these >= (uint64_t)amd_rocm_base__zzpackage_resident(kernels[i], threads, 0u)) { which = i; tiles = these; break; }
    }
    const uint32_t blocks = tiles < NN__KERNELS__BLOCKS_MAX ? (uint32_t)tiles : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &out, &o_row, &scores, &p_row, &values, (void*)&kr, &len0, &step, &query_heads, &key_value_heads, &rows, &overflowed };
    const size_t sizes[] = { sizeof out, sizeof o_row, sizeof scores, sizeof p_row, sizeof values, sizeof kr, sizeof len0, sizeof step, sizeof query_heads,
                             sizeof key_value_heads, sizeof rows, sizeof overflowed };
    nn__silicon__launch(kernels[which], "amd_rocm_base__zzprivate_window_mix_waves", blocks, threads, args, sizes, 12u);
}
/* ⭐ THE MANY-ROW RESIDUALS, EVERY ROW IN ONE LAUNCH (NN-237) — nn defines `nn__matrix__attention_weights`,
 *   `nn__matrix__attention_residual_mix` and their TurboQuant tiers as the family's one-row door run once a row (▶ nn's
 *   `gpu/doors.cuh`), so a chunk's rows past the window were a launch a row of the kernels above, a block a query head:
 *   `MEASURED` (rocprof, node03's MI50) the 35B's 16k prompt 55.2 s of the card's 83.7 (measurements/2026-11-30_a3b_prompt_
 *   node03.md ②), Inkling 2's 20k its tiers' ~16.5 s (measurements/2026-12-01_inkling_trace_node03.md) — 24 or 32 heads a
 *   launch, a fraction of the MI50's 60 units. Here every row of the call is one launch: the grid's second dimension a row
 *   (▶ kernels.cuh's `launch_rows`), each row's blocks the one-row launch's — the same kernels' bodies — or the rows' heads
 *   side by side through the chunk launches above; every sum over positions is nn's chunks' in each, so each row's weights
 *   and residual are the one-row door's to the bit, which is nn's contract for these doors. */
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_rows(float* scores, float* residual, const uint16_t* query,
                                                                                                    const uint16_t* keys, uint64_t query_heads,
                                                                                                    uint64_t key_value_heads, uint64_t first,
                                                                                                    uint64_t rows) {
    const uint64_t r = blockIdx.y;
    amd_rocm_base__zzprivate_attention_weights<D, false>(scores + r * query_heads * (first + rows), residual + r * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(D),
                                                         query + r * query_heads * D, keys, query_heads, key_value_heads, first + r + 1u);
}
template <uint32_t D>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_mix_rows_residual(float* res, const float* scores,
                                                                                                         const uint16_t* values, uint64_t query_heads,
                                                                                                         uint64_t key_value_heads, uint64_t first,
                                                                                                         uint64_t rows) {
    /* a wave a (head, 128 elements), walking its chunks as the prompt's other mixes (▶ amd_rocm_base__zzprivate_chunk_walk):
     *   each element's sum nn's, so the one-row door's residual to the bit */
    constexpr uint32_t S = D / AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE;
    const uint32_t lane = (uint32_t)nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE;
    const uint64_t r = blockIdx.y, group = query_heads / key_value_heads, row = key_value_heads * D, length = first + r + 1u;
    float* rr = res + r * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(D);
    const float* pr = scores + r * query_heads * (first + rows);
    for (uint64_t j = AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEM; j < query_heads * S; j += AMD_ROCM_BASE__ZZPRIVATE_WAVE_ITEMS) {
        const uint64_t h = j / S;
        const uint32_t e0 = (uint32_t)(j % S) * AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE + 2u * lane;
        const uint16_t* vh = values + (h / group) * D;
        amd_rocm_base__zzprivate_chunk_walk<false>(rr + h * NN__ATTENTION__RESIDUAL_FLOATS(D), 0, pr + h * length, length, e0,
                                                   AMD_ROCM_BASE__ZZPRIVATE_PAIR_VALUES(vh, row, e0), 0);
    }
}
template <uint32_t D, uint32_t BITS>
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_attention_weights_tq_rows(float* scores, float* residual, const uint16_t* query,
                                                                                                       const uint8_t* codes, const uint16_t* scales,
                                                                                                       uint64_t query_heads, uint64_t key_value_heads,
                                                                                                       uint64_t length) {
    const uint64_t r = blockIdx.y;
    amd_rocm_base__zzprivate_attention_weights_tq<D, BITS>(scores + r * query_heads * length, residual + r * query_heads * NN__ATTENTION__RESIDUAL_FLOATS(D),
                                                           query + r * query_heads * D, codes, scales, query_heads, key_value_heads, length);
}
/* Where the one-row door's kernel takes the call, every row in one launch of it; else nn's, a row at a time. The rows'
 * queries are a row of heads apart, so each row's is on 4 bytes where the first's is. */
#define AMD_ROCM_BASE__ZZPRIVATE_ROWS_MOST 65535u          /* the grid's second dimension */
static void nn_amd_rocm_base__matrix__attention_weights(float* scores, float* residual, const uint16_t* query, const uint16_t* keys, uint64_t query_heads,
                                                              uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (rows == 0u || rows > AMD_ROCM_BASE__ZZPRIVATE_ROWS_MOST || !amd_rocm_base__zzprivate_attention_fit(query, keys, query_heads, key_value_heads, head_dimension)) {
        nn_base__matrix__attention_weights(scores, residual, query, keys, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_weights_rows<128u>
                                          : (const void*)amd_rocm_base__zzprivate_attention_weights_rows<256u>;
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &residual, &query, &keys, &query_heads, &key_value_heads, &first, &rows };
    amd_rocm_base__zzpackage_launch_rows(kernel, "amd_rocm_base__zzprivate_attention_weights_rows", blocks, (uint32_t)rows,
                                         AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args);
}
static void nn_amd_rocm_base__matrix__attention_residual_mix(float* residual, const float* scores, const uint16_t* values, uint64_t query_heads,
                                                                   uint64_t key_value_heads, uint64_t head_dimension, uint64_t first, uint64_t rows) {
    if (rows == 0u || rows > AMD_ROCM_BASE__ZZPRIVATE_ROWS_MOST || !amd_rocm_base__zzprivate_attention_fit(values, values, query_heads, key_value_heads, head_dimension)) {
        nn_base__matrix__attention_residual_mix(residual, scores, values, query_heads, key_value_heads, head_dimension, first, rows);
        return;
    }
    const void* kernel = head_dimension == 128u ? (const void*)amd_rocm_base__zzprivate_attention_mix_rows_residual<128u>
                                          : (const void*)amd_rocm_base__zzprivate_attention_mix_rows_residual<256u>;
    const uint64_t n = (query_heads * (head_dimension / AMD_ROCM_BASE__ZZPRIVATE_PAIR_SLICE) + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u)
                       / AMD_ROCM_BASE__ZZPRIVATE_ROWS;                                  /* a wave a head's 128 elements */
    const uint32_t blocks = n < NN__KERNELS__BLOCKS_MAX ? (uint32_t)n : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &residual, &scores, &values, &query_heads, &key_value_heads, &first, &rows };
    amd_rocm_base__zzpackage_launch_rows(kernel, "amd_rocm_base__zzprivate_attention_mix_rows_residual", blocks, (uint32_t)rows,
                                         AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, args);
}
static void nn_amd_rocm_base__matrix__attention_weights_tq(float* scores, float* residual, const uint16_t* query, const uint8_t* codes,
                                                                 const uint16_t* scales, uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension,
                                                                 uint64_t length, uint64_t d, uint64_t rows) {
    if (rows == 0u || rows > AMD_ROCM_BASE__ZZPRIVATE_ROWS_MOST || !amd_rocm_base__zzprivate_attention_tq_fit(codes, query_heads, key_value_heads, head_dimension, d)) {
        nn_base__matrix__attention_weights_tq(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows);
        return;
    }
    /* the rows' heads side by side: a row's queries, weights and residual a row of heads apart */
    if (amd_rocm_base__zzprivate_chunk_weights_tq_launch(scores, residual, query, codes, scales, query_heads, key_value_heads, head_dimension, d,
                                                         rows * query_heads, length))
        return;
    const uint32_t lanes = AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE, n = (uint32_t)rows;
    const bool wide = head_dimension == 256u, four = d == 4u;
    const void* kernel = !wide ? (four ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_rows<128u, 4u>
                                       : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_rows<128u, 8u>)
                               : (four ? (const void*)amd_rocm_base__zzprivate_attention_weights_tq_rows<256u, 4u>
                                       : (const void*)amd_rocm_base__zzprivate_attention_weights_tq_rows<256u, 8u>);
    const uint32_t blocks = query_heads < NN__KERNELS__BLOCKS_MAX ? (uint32_t)query_heads : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { &scores, &residual, &query, &codes, &scales, &query_heads, &key_value_heads, &length };
    amd_rocm_base__zzpackage_launch_rows(kernel, "amd_rocm_base__zzprivate_attention_weights_tq_rows", blocks, n, lanes, args);
}
static void nn_amd_rocm_base__matrix__attention_residual_mix_tq(float* residual, const float* scores, const uint8_t* codes, const uint16_t* scales,
                                                                      uint64_t query_heads, uint64_t key_value_heads, uint64_t head_dimension, uint64_t length,
                                                                      uint64_t d, uint64_t rows) {
    if (rows == 0u || !amd_rocm_base__zzprivate_attention_tq_fit(codes, query_heads, key_value_heads, head_dimension, d)
        || !amd_rocm_base__zzprivate_chunk_mix_tq_launch(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, d,
                                                         rows * query_heads, length))
        nn_base__matrix__attention_residual_mix_tq(residual, scores, codes, scales, query_heads, key_value_heads, head_dimension, length, d, rows);
}
#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_ATTENTION_CUH */
