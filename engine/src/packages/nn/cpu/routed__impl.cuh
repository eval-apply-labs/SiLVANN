#ifndef SILVANN__PACKAGES_NN_CPU_ROUTED__IMPL_CUH
#define SILVANN__PACKAGES_NN_CPU_ROUTED__IMPL_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "routed__header.cuh"
#include "doors.cuh"                          /* nn's doors, launched on the worker's silicon */
#include <stdlib.h>                           /* a chunk's picks, inverted on the host: malloc, free */
#include <string.h>                           /* a hand row's picks and weights, taken from the rows read across */
#include "../../../operating_systems/os.cuh"   /* the clock, for the wait a read ahead fills */

/* ══ A MODEL'S ROUTED EXPERTS, AS nn RUNS THEM — ▶ `routed__header.cuh` ══════════════════════════════════════════════ */

/* The router's door: plain top-k without a bias, GLM's sigmoid-and-bias door where `score` is `NN__ROUTED__BIASED`, and
 * the scored door — its score `score` names (▶ `NN__VECTOR__SCORE_*`) — otherwise; with a `factor` plane, the scored door
 * over two routers' logits. */
static void nn__routed__zzprivate_pick(const nn__dispatcher* nn, uint64_t* values, uint64_t stride, uint64_t weights, uint64_t logits,
                                       uint64_t bias, float scale, uint64_t length, uint64_t key, uint64_t score, uint64_t factor) {
    if (factor != 0ull) {
        nn->nn__vector__top_k_scored_pair(values, stride, (uint16_t*)(uintptr_t)weights, (const uint16_t*)(uintptr_t)logits,
                                        (const uint16_t*)(uintptr_t)bias, (const uint16_t*)(uintptr_t)factor, length, key, score);
        return;
    }
    if (bias == 0ull)
        nn->nn__vector__top_k(values, stride, (uint16_t*)(uintptr_t)weights, (const uint16_t*)(uintptr_t)logits, length, key);
    else if (score == NN__ROUTED__BIASED)
        nn->nn__vector__top_k_biased(values, stride, (uint16_t*)(uintptr_t)weights, (const uint16_t*)(uintptr_t)logits,
                                   (const uint16_t*)(uintptr_t)bias, length, key, scale);
    else
        nn->nn__vector__top_k_scored(values, stride, (uint16_t*)(uintptr_t)weights, (const uint16_t*)(uintptr_t)logits,
                                   (const uint16_t*)(uintptr_t)bias, length, key, scale, score);
}

static uint64_t nn__routed__top_k(sys__engine__ctx* ctx, const nn__dispatcher* nn, uint64_t picks, uint64_t weights, uint64_t logits,
                                  uint64_t bias, float scale, uint64_t n, uint64_t k, uint64_t* chosen) {
    return nn__routed__top_k_scored(ctx, nn, picks, weights, logits, bias, scale, n, k, NN__ROUTED__BIASED, chosen);
}

static uint64_t nn__routed__zzprivate_top_k(sys__engine__ctx* ctx, const nn__dispatcher* nn, uint64_t picks, uint64_t weights,
                                            uint64_t logits, uint64_t bias, float scale, uint64_t n, uint64_t k, uint64_t score,
                                            uint64_t* chosen, bool wait, uint64_t factor);
static uint64_t nn__routed__top_k_scored(sys__engine__ctx* ctx, const nn__dispatcher* nn, uint64_t picks, uint64_t weights,
                                         uint64_t logits, uint64_t bias, float scale, uint64_t n, uint64_t k, uint64_t score,
                                         uint64_t* chosen) {
    return nn__routed__zzprivate_top_k(ctx, nn, picks, weights, logits, bias, scale, n, k, score, chosen, true, 0ull);
}

static uint64_t nn__routed__top_k_scored_pair(sys__engine__ctx* ctx, const nn__dispatcher* nn, uint64_t picks, uint64_t weights,
                                              uint64_t logits, uint64_t bias, uint64_t factor, uint64_t n, uint64_t k,
                                              uint64_t score, uint64_t* chosen) {
    if (bias == 0ull || factor == 0ull) return NN__PRIMITIVES__FAULT_BOUNDS;
    return nn__routed__zzprivate_top_k(ctx, nn, picks, weights, logits, bias, 1.0f, n, k, score, chosen, true, factor);
}

static uint64_t nn__routed__guess(sys__engine__ctx* ctx, const nn__dispatcher* nn, uint64_t picks, uint64_t weights, uint64_t logits,
                                  uint64_t bias, float scale, uint64_t n, uint64_t k, uint64_t score) {
    if (k > NN__ROUTED__GUESS_MAX) return NN__PRIMITIVES__FAULT_BOUNDS;
    return nn__routed__zzprivate_top_k(ctx, nn, picks, weights, logits, bias, scale, n, k, score, 0, false, 0ull);
}

/* The router's pick into `picks`' words: on the card's view of the heap, waited for where `wait`; else through a landing,
 *   always waited for. */
static uint64_t nn__routed__zzprivate_top_k(sys__engine__ctx* ctx, const nn__dispatcher* nn, uint64_t picks, uint64_t weights,
                                            uint64_t logits, uint64_t bias, float scale, uint64_t length, uint64_t k, uint64_t score,
                                            uint64_t* chosen, bool wait, uint64_t factor) {
    if (k == 0ull || k > NN__VECTOR__TOP_K_MAX || (bias != 0ull && k > NN__VECTOR__ROUTER_K_MAX) || sys__node_array__length(picks) < k)
        return NN__PRIMITIVES__FAULT_BOUNDS;
    /* ⛔ ONLY VALUE WORDS ARE WRITTEN, AND ONLY INTO ELEMENTS THAT HOLD NO REFERENCE: an int is written over, a null
     *   becomes an int, anything else is refused — so no hold is made or lost behind the array's back */
    sys__heap_node zero = sys__heap_node__nothing();
    zero.dtype = SYS__KIND__VALUE_INT; zero.args[0] = 0ull;
    sys__node_array_walk w;
    if (!sys__node_array__walk(picks, 0ull, &w)) return SYS__OPCODES__FAULT_TYPE;
    for (uint64_t j = 0u; j < k; ++j, sys__node_array__next(&w)) {
        const sys__heap_node* cell = sys__node_array__walk_cell(&w);
        if (cell == 0 || (cell->dtype != SYS__KIND__VALUE_INT && cell->dtype != SYS__KIND__VALUE_NULL)) return SYS__OPCODES__FAULT_TYPE;
        if (!sys__node_array__walk_set(&w, &zero)) return SYS__OPCODES__FAULT_TYPE;
    }
    sys__heap_node* cells = sys__node_array__cells(picks, k);
    if (cells == 0) return SYS__OPCODES__FAULT_TYPE;
    /* the words from one element's value to the next, taken from two elements rather than from a width */
    const uint64_t words = (uint64_t)(&cells[1].args[0] - &cells[0].args[0]);
    if (ctx->heap_card != 0 && cells >= ctx->heap_host && (uint64_t)(cells - ctx->heap_host) + k <= ctx->heap_nodes) {
        sys__heap_node* card = ctx->heap_card + (cells - ctx->heap_host);
        nn__routed__zzprivate_pick(nn, &card[0].args[0], words, weights, logits, bias, scale, length, k, score, factor);
        if (!wait) return 0u;
        if (!sys__device__completed(ctx->family)) return NN__PRIMITIVES__FAULT_NO_DEVICE;
        if (chosen != 0) for (uint64_t j = 0u; j < k; ++j) chosen[j] = cells[j].args[0];
        return 0u;
    }
    void* landing = 0;
    uint64_t got[NN__VECTOR__TOP_K_MAX];
    if (!sys__memory__allocate(ctx->family, &landing, k * sizeof(uint64_t))) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    nn__routed__zzprivate_pick(nn, (uint64_t*)landing, 1ull, weights, logits, bias, scale, length, k, score, factor);
    const bool read = sys__memory__read(ctx->family, got, landing, k * sizeof(uint64_t));
    sys__memory__free(ctx->family, landing);
    if (!read) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    for (uint64_t j = 0u; j < k; ++j) { cells[j].args[0] = got[j]; if (chosen != 0) chosen[j] = got[j]; }
    return 0u;
}

/* `n` picks' activations rotated, each its own `I` halves: one launch where `I` is a whole number of the rotation's 512
 * blocks — the picks' blocks then never straddle two picks — and otherwise one launch of the ladder a row a pick
 * (`nn__matrix__hadamard_ladder`), as DeepSeek-V4's 2304 = four blocks of 512 and one of 256 and Qwen3.8-Flash-Next's 640 = a 512
 * and a 128 need (one rotation over the picks would join a pick's tail to the next pick's first block). A launch a pick
 * cost the CPU's pool 10.5 µs each past the evaluator, ten picks 105 µs where one launch of 6,400 is 13 (`MEASURED`
 * 2026-10-31 node03, measurements/2026-10-31_nn141_flash_next_node03.md); a width the ladder does not cut whole (not 128s)
 * keeps a launch a pick. */
static void nn__routed__zzprivate_rotate(const nn__dispatcher* nn, unsigned int* overflowed, const nn__routed* r, uint64_t actr, uint64_t act,
                                         uint64_t length) {
    const uint64_t I = r->inter;
    if (I % 512u == 0u) {
        nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)r->signs, length * I, overflowed);
        return;
    }
    if (I % 128u == 0u) {
        nn->nn__matrix__hadamard_ladder((uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)r->signs,
                                    I, length, overflowed);
        return;
    }
    for (uint64_t i = 0u; i < length; ++i)
        nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(actr + 2u * i * I), (const uint16_t*)(uintptr_t)(act + 2u * i * I),
                               (const uint16_t*)(uintptr_t)r->signs, I, overflowed);
}

/* The activation of `pairs` gate-and-up pairs: SwiGLU, soft-capped or clamped where the model's is. */
static void nn__routed__zzprivate_activate(const nn__dispatcher* nn, unsigned int* overflowed, const nn__routed* r, uint64_t act, uint64_t gu,
                                           uint64_t pairs) {
    if (r->gate_cap != 0.0f)
        nn->nn__vector__softcap_silu_multiply((uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)gu, pairs, r->inter, r->gate_cap, r->up_cap, overflowed);
    else if (r->limit != 0.0f)
        nn->nn__vector__clamp_silu_multiply((uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)gu, pairs, r->inter, r->limit, overflowed);
    else
        nn->nn__matrix__silu_multiply((uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)gu, pairs, r->inter, overflowed);
}

/* The gate-and-up rows of `n` picks — the one in the slot at `slot[i]` into place `at[i]` of `gu` — over the hand's `x`. */
static void nn__routed__zzprivate_up(const nn__dispatcher* nn, unsigned int* overflowed, const nn__routed* r, uint64_t values, uint64_t gu,
                                     const uint64_t* slot, const uint64_t* at, uint64_t length) {
    /* a launch's worth at a time (▶ NN__ROUTED__PICKS_MAX): each pick's rows land in its own place */
    for (uint64_t c = 0u; c < length; c += NN__MATRIX_GROUPS__MAX) {
        const uint64_t m = length - c < NN__MATRIX_GROUPS__MAX ? length - c : NN__MATRIX_GROUPS__MAX;
        nn__matrix_groups up = {};
        for (uint64_t i = 0u; i < m; ++i) {
            up.codes[i] = slot[c + i]; up.luts[i] = slot[c + i] + r->up_lut;
            up.rows[i] = 2u * r->inter; up.d[i] = r->bits; up.out_at[i] = at[c + i] * 2u * r->inter;
        }
        up.count = m;
        /* in integers where the columns are whole blocks of the int8 gemv's (▶ `nn__routed__rows` on why) */
        /* A at the experts' width — its door the width's (▶ src/docs/design/pending/integer_experts.md §4) */
        if (r->int8_vector && r->bits == 4u && r->hidden % 32u == 0u) nn->nn__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16((uint16_t*)(uintptr_t)gu, up, (const uint16_t*)(uintptr_t)values, r->hidden, overflowed);
        else if (r->int8_vector && r->bits == 8u && r->hidden % 32u == 0u) nn->nn__vector__matrix_multiply_vector_grouped_int8_tq8_tqfp16_fp16((uint16_t*)(uintptr_t)gu, up, (const uint16_t*)(uintptr_t)values, r->hidden, overflowed);
        else if (r->int16 && r->hidden % 32u == 0u) nn->nn__vector__matrix_multiply_vector_grouped_int16_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu, up, (const uint16_t*)(uintptr_t)values, r->hidden, overflowed);
        else if (r->int8 && r->hidden % NN__TURBOQUANT__INT8_BLOCK == 0u) nn->nn__vector__matrix_multiply_vector_grouped_int8_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu, up, (const uint16_t*)(uintptr_t)values, r->hidden, overflowed);
        else         nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu, up, (const uint16_t*)(uintptr_t)values, r->hidden, overflowed);
    }
}

/* `routed = zero + Σ w · down(rotate(act(gu)))` over the `n` picks whose gate-and-up rows are `gu`'s first `n` — pick
 * `which[i]` in the slot at `slot[i]`, its weight the hand's `which[i]`-th — summed in that order; with `apart` each
 * pick's product into its own slot of `routed`, the hand's `which[i]`-th. */
static void nn__routed__zzprivate_down(const nn__dispatcher* nn, unsigned int* overflowed, const nn__routed* r, uint64_t hand, uint64_t routed,
                                       uint64_t gu, uint64_t act, uint64_t actr, const uint64_t* slot, const uint64_t* element, uint64_t length) {
    const uint64_t H = r->hidden, I = r->inter;
    nn__routed__zzprivate_activate(nn, overflowed, r, act, gu, length);
    nn__routed__zzprivate_rotate(nn, overflowed, r, actr, act, length);
    /* a launch's worth at a time (▶ NN__ROUTED__PICKS_MAX): the first onto the zeros, each after it onto the sum so far */
    for (uint64_t c = 0u; c < length; c += NN__MATRIX_GROUPS__MAX) {
        const uint64_t m = length - c < NN__MATRIX_GROUPS__MAX ? length - c : NN__MATRIX_GROUPS__MAX;
        nn__matrix_groups down = {};
        for (uint64_t i = 0u; i < m; ++i) {
            down.codes[i] = slot[c + i] + r->down; down.luts[i] = slot[c + i] + r->down_lut;
            down.rows[i] = H; down.d[i] = r->bits; down.out_at[i] = element[c + i];   /* its pick's weight */
        }
        down.count = m;
        const uint64_t onto = c == 0u ? r->zero : routed, x = actr + 2u * c * I;
        if (r->apart)                                                /* A's products, a slot a pick (▶ the header) */
            (r->bits == 4u ? nn->nn__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16 : nn->nn__vector__matrix_multiply_vector_grouped_products_int8_tq8_tqfp16_fp16)(
                (float*)(uintptr_t)routed, down, (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)(hand + 2u * H), H, I);
        else if (r->int8_vector && (r->bits == 4u || r->bits == 8u) && I % 32u == 0u)
            (r->bits == 4u ? nn->nn__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16 : nn->nn__vector__matrix_multiply_vector_grouped_sum_int8_tq8_tqfp16_fp16)(
                (uint16_t*)(uintptr_t)routed, down, (const uint16_t*)(uintptr_t)x, (const uint16_t*)(uintptr_t)(hand + 2u * H), (const uint16_t*)(uintptr_t)onto, H, I, overflowed);
        else if (r->int16 && I % 32u == 0u)
            nn->nn__vector__matrix_multiply_vector_grouped_sum_int16_tq_tqfp16_fp16((uint16_t*)(uintptr_t)routed, down, (const uint16_t*)(uintptr_t)x,
                                                   (const uint16_t*)(uintptr_t)(hand + 2u * H), (const uint16_t*)(uintptr_t)onto, H, I, overflowed);
        else if (r->int8 && I % NN__TURBOQUANT__INT8_BLOCK == 0u)
            nn->nn__vector__matrix_multiply_vector_grouped_sum_int8_tq_tqfp16_fp16((uint16_t*)(uintptr_t)routed, down, (const uint16_t*)(uintptr_t)x,
                                                   (const uint16_t*)(uintptr_t)(hand + 2u * H), (const uint16_t*)(uintptr_t)onto, H, I, overflowed);
        else
            nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16((uint16_t*)(uintptr_t)routed, down, (const uint16_t*)(uintptr_t)x,
                                              (const uint16_t*)(uintptr_t)(hand + 2u * H), (const uint16_t*)(uintptr_t)onto, H, I, overflowed);
    }
}

/* An expert's slot, where its index says it is: 0 when it has none. */
static uint64_t nn__routed__zzprivate_slot(const nn__routed* r, uint64_t expert) {
    sys__heap_node me;
    return nn__expert__slot(r->layer, r->type, expert, &me) ? me.args[NN__EXPERT__SLOT_AT] : 0ull;
}
/* ...or, where the tier does not hold it and a prompt streams (`ring`, a tier's STREAM: the ring's collection plus one),
 * its slot in the ring. */
static uint64_t nn__routed__zzprivate_slot_in(const nn__routed* r, uint64_t ring, uint64_t expert) {
    const uint64_t at = nn__routed__zzprivate_slot(r, expert);
    sys__heap_node me;
    if (at != 0ull || ring == 0ull) return at;
    return nn__expert__slot(r->layer, ring - 1u, expert, &me) ? me.args[NN__EXPERT__SLOT_AT] : 0ull;
}

/* ⭐ FROM THE DISK (NN-165): expert `x` of the tier's layer (the tier's number) read into the disk tier's cache from the
 * layer's file — each part p into its own socket's cache, as worker PART_WORKER + p, whose cache it is and whose reads the
 * loader keeps (▶ BACKINGS: part p of the layer's at layer · PARTS + p); those workers compute none of a streamed
 * chunk's picks, so they are idle meanwhile — `pinned` (the tier's numbers) kept from being given up for it; with
 * `wait`, landed before it answers. False where the tier names no file for a part or a read is refused. */
static bool nn__routed__zzprivate_stream_read(const nn__expert_tier* tier, uint64_t values, const uint64_t* pinned, unsigned npinned,
                                              bool wait) {
    const uint64_t parts = tier->parts > 1u ? tier->parts : 1u;
    if (tier->exclusive != 2u || tier->backings == 0ull || (tier->layer + 1u) * parts > sys__node_array__length(tier->backings))
        return false;
    const int acting = sys__silicon__host_acting_as();
    bool ok = true;
    for (uint64_t p = 0u; ok && p < parts; ++p) {
        const sys__heap_node b = sys__node_array__borrow(tier->backings, tier->layer * parts + p);
        nn__expert__backing backing;
        const sys__engine__ctx* cpu = sys__engine__ctx_of((unsigned int)(tier->part_worker + p));
        if (!sys__heap_node__carries_reference(b.dtype) || !nn__expert__backing_of(b.args[0], &backing) || cpu == 0) {
            ok = false;
            break;
        }
        sys__silicon__host_act_as((int)(tier->part_worker + p));
        int got = nn__expert__request(cpu->family, tier->layer, tier->part_type, values, &backing, false, pinned, npinned, 0);
        if (got == NN__EXPERT__REFUSED && wait) {      /* every read the worker may have in flight: they land first */
            (void)nn__expert__settle(tier->layer, tier->part_type);
            got = nn__expert__request(cpu->family, tier->layer, tier->part_type, values, &backing, false, pinned, npinned, 0);
        }
        ok = got != NN__EXPERT__REFUSED && (!wait || nn__expert__settle_one(tier->layer, tier->part_type, values));
    }
    sys__silicon__host_act_as(acting);
    return ok;
}

/* A disk tier's reads of its layer, settled as each part's worker — the caches' every socket (▶ BACKINGS): those the
 * layer left from before at its start, those asked ahead and not used at its end. */
static void nn__routed__zzprivate_settle_parts(const nn__expert_tier* tier) {
    const uint64_t parts = tier->parts > 1u ? tier->parts : 1u;
    const int acting = sys__silicon__host_acting_as();
    for (uint64_t p = 0u; p < parts; ++p) {
        sys__silicon__host_act_as((int)(tier->part_worker + p));
        (void)nn__expert__settle(tier->layer, tier->part_type);
    }
    sys__silicon__host_act_as(acting);
}

/* ⭐ A GROUP'S CARDS STREAM FROM THE DISK'S CACHE ONE AT A TIME (NN-228): each card runs its slice on its own worker's
 *   thread, and from the disk every card reads into, gives up from and copies out of the same socket caches, as their
 *   workers — whose index nn's loader keeps on one thread — each pinning only its own batch. So a card's streamed layer
 *   from the disk holds this lock from its first read to its last copy settled: the cards' attention, routers and
 *   closes still run together, and one card alone takes it at no cost. `MEASURED` node03, two MI50s, GLM D8E4 from the
 *   disk without it: NNRE at the first slice, the two cards' threads in the one cache together in every MoE layer
 *   (measurements/2026-11-29_two_cards_190_node03.md ②). */
static sys_os__lock nn__routed__zzprivate_disk_lock = SYS_OS__LOCK_INIT;

/* ⭐ AN EXPERT STREAMED (NN-115 ②): where the tier does not hold expert `e`, promoted into the ring from the tier's sources
 * — its copy queued, the card's queue waiting for it where it is settled — `pinned` (this batch's and the next's) kept
 * from being given up for it. A disk tier's cache not holding it, read into it first (▶ `stream_read`). 0, or the fault
 * to answer with. */
static uint64_t nn__routed__zzprivate_stream_one(sys__engine__ctx* ctx, const nn__routed* r, const nn__expert_tier* tier,
                                                 uint64_t e, const uint64_t* pinned, unsigned npinned) {
    /* the tier holds it, or its promotion into the tier is on its way: computed there, the card waiting for that copy */
    if (!nn__expert__settle_one(r->layer, r->type, e)) return NN__ROUTED__FAULT_EXPERT;
    if (nn__routed__zzprivate_slot(r, e) != 0ull) return 0u;
    nn__expert__gather g;
    if (!nn__expert_tier__stitch(tier, r->first + e, &g)) {
        uint64_t held[3u * NN__ROUTED__BATCH_MAX];                   /* the pins in the tier's numbers, the cache's */
        const unsigned nh = npinned < 3u * NN__ROUTED__BATCH_MAX ? npinned : 3u * NN__ROUTED__BATCH_MAX;
        for (unsigned i = 0u; i < nh; ++i) held[i] = r->first + pinned[i];
        if (!nn__routed__zzprivate_stream_read(tier, r->first + e, held, nh, true) || !nn__expert_tier__stitch(tier, r->first + e, &g))
            return NN__ROUTED__FAULT_EXPERT;
    }
    const uint64_t ring = tier->stream - 1u;
    int got = nn__expert__promote(ctx->family, r->layer, ring, e, &g, pinned, npinned);
    if (got == NN__EXPERT__REFUSED) {                    /* every record in flight: the layer's admitted first, then again */
        (void)nn__expert__settle(r->layer, r->type);
        (void)nn__expert__settle(r->layer, ring);
        got = nn__expert__promote(ctx->family, r->layer, ring, e, &g, pinned, npinned);
    }
    if (got == NN__EXPERT__REFUSED) return NN__ROUTED__FAULT_EXPERT;
    /* the card waits on it: ahead of the experts the chunk's line is sending to the tier, which come last in the order
     *   the batches run in — a layer's first batch waited behind the line's ~28 (~60 ms of a 10,000-row slice, NN-115 ④) */
    (void)nn__expert__ahead(r->layer, ring, e);
    return 0u;
}

/* ⭐ A TIER'S VISIT KEPT FOR THE COMPUTE AFTER IT — ▶ `nn__routed__visit`: a worker's last visit, taken by its next
 * position of the same layer. */
#define NN__ROUTED__VISITS 16u
typedef struct nn__routed__visited {
    bool valid;
    uint64_t layer, ids[NN__MATRIX_GROUPS__MAX];
    bool on_card[NN__MATRIX_GROUPS__MAX], some_card[NN__MATRIX_GROUPS__MAX];
} nn__routed__visited;
static nn__routed__visited nn__routed__zzprivate_visits[NN__ROUTED__VISITS];

/* The picks read and checked, and — with a tier — its visit: which this worker computes, which some card does, both
 * marked held in the picks for the CPUs, and in a group whether this card adds the shared expert. 0, or the fault. */
static uint64_t nn__routed__zzprivate_picks(sys__engine__ctx* ctx, const nn__routed* r, uint64_t picks, const nn__expert_tier* tier,
                                            uint64_t* ids, uint64_t* held, uint64_t* n_held, bool* on_card, bool* some_card) {
    const uint64_t E = r->experts, K = r->top_k, first = r->first, count = r->count;
    sys__node_array_walk pw;
    if (!sys__node_array__walk(picks, 0ull, &pw)) return NN__ROUTED__FAULT_EXPERT;
    *n_held = 0u;
    for (uint64_t j = 0u; j < K; ++j, sys__node_array__next(&pw)) {
        const sys__heap_node* p = sys__node_array__walk_cell(&pw);
        /* a pick numbered `experts` or past it is one a card's tier holds */
        if (p == 0 || p->dtype != SYS__KIND__VALUE_INT || p->args[0] >= 2u * E) return NN__ROUTED__FAULT_EXPERT;
        ids[j] = p->args[0];
        if (ids[j] >= first && ids[j] < first + count) held[(*n_held)++] = ids[j] - first;
    }
    if (tier == 0) return 0u;
    bool shared_here = false;
    /* ⛳ a group's picks with a cell past them: whether this card adds the model's shared expert (▶ SHARED) */
    const bool sharing = tier->ranks > 1u && sys__node_array__length(picks) > K;
    if (!(tier->ranks > 1u ? nn__expert_tier__visit_group(ctx->family, tier, ids, on_card, some_card, sharing ? &shared_here : 0)
                           : nn__expert_tier__visit(ctx->family, tier, ids, on_card)))
        return NN__ROUTED__FAULT_EXPERT;
    /* the picks a card computes, marked held for the CPUs — and in a group a pick another card computes as well */
    for (uint64_t j = 0u; j < K; ++j) {
        if (!on_card[j] && !some_card[j]) continue;
        sys__heap_node mark = sys__heap_node__nothing();
        mark.dtype = SYS__KIND__VALUE_INT; mark.num_args = 0u; mark.op_code = 0ull; mark.args[0] = ids[j] + E;
        if (!sys__node_array__set(picks, j, &mark)) return NN__ROUTED__FAULT_EXPERT;
    }
    if (sharing) {
        sys__heap_node flag = sys__heap_node__nothing();
        flag.dtype = SYS__KIND__VALUE_INT; flag.num_args = 0u; flag.op_code = 0ull; flag.args[0] = shared_here ? 1u : 0u;
        if (!sys__node_array__set(picks, K, &flag)) return NN__ROUTED__FAULT_EXPERT;
    }
    return 0u;
}

/* ⭐ A TIER'S VISIT ALONE (⚖ 2026-10-20 *"i thought they were overlapping... have a look at it"*): the picks marked, so
 * the CPUs can start on theirs before this card's experts are queued — the CPUs' copy of the hand would otherwise wait
 * behind them — and the visit kept for this worker's next `nn__routed__position` of the layer, which computes without
 * visiting again. 0, or the fault. */
static uint64_t nn__routed__visit(sys__engine__ctx* ctx, const nn__routed* r, uint64_t picks, const nn__expert_tier* tier) {
    const uint64_t K = r->top_k, E = r->experts;
    const unsigned w = sys__silicon__worker();
    if (tier == 0 || w >= NN__ROUTED__VISITS || K == 0u || K > E || K > NN__MATRIX_GROUPS__MAX
     || sys__node_array__length(picks) < K || tier->top_k != K || r->backing.file != 0ull)
        return NN__ROUTED__FAULT_SHAPE;
    nn__routed__visited* v = &nn__routed__zzprivate_visits[w];
    uint64_t held[NN__MATRIX_GROUPS__MAX], n_held = 0u;
    for (uint64_t j = 0u; j < K; ++j) { v->on_card[j] = false; v->some_card[j] = false; }
    v->valid = false;
    const uint64_t f = nn__routed__zzprivate_picks(ctx, r, picks, tier, v->ids, held, &n_held, v->on_card, v->some_card);
    if (f != 0u) return f;
    v->layer = r->layer; v->valid = true;
    return 0u;
}

/* ⭐ THE NEXT LAYER'S EXPERTS READ AHEAD (NN-138). A layer's reads land, it computes, the card runs the next layer's
 *   attention and router, and only then does the next layer ask for its experts: the disk waits that long. Where the
 *   program guessed the next layer's picks (`ahead_next`), each worker reads the first few of the guess it does not hold
 *   once its own layer's reads are queued, so they are on their way through that wait.
 *   HOW MANY EXPERTS — fixed by `ahead_count`, or 0: as many as the disk starts in the wait, one to
 *   `NN__ROUTED__AHEAD_MOST` — the wait over an expert's read rounded up, since a read the wait does not finish still lands
 *   sooner than it would have: `MEASURED` GLM from the disk at 8 GB (node03), one ahead 2.07 tokens/s and two 2.18 against
 *   1.94 without, the wait ~1.25 experts' reads (measurements/2026-10-28_expert_prediction_node03.md). The wait is measured on each worker, from its layer's reads settled to its next layer's verb
 *   (a token's first MoE layer, after the head and the embedding, not counted), averaged over the last ones; an expert is
 *   `ahead_parts` reads — a part on each worker holding one — and a read costs the loader's time with a read on its way
 *   over the reads landed. Each worker reads its part of the same experts: the first of the guess not in its memory. */
static uint64_t nn__routed__zzprivate_worker_of[SYS__SILICON__WORKERS_MAX];  /* the worker a row is, its owner id + 1; 0 free */
static uint64_t nn__routed__zzprivate_settled[SYS__SILICON__WORKERS_MAX];    /* when the worker's last layer settled, ns */
static uint64_t nn__routed__zzprivate_settled_layer[SYS__SILICON__WORKERS_MAX];
static uint64_t nn__routed__zzprivate_wait_ns[SYS__SILICON__WORKERS_MAX];    /* the wait, averaged — ⅞ of the last and ⅛ the new */

/* This worker's row of the measures — the loader's owner id is no small number, so a row is claimed by it, once — or
 * SYS__SILICON__WORKERS_MAX where every row is another's. */
static uint64_t nn__routed__zzprivate_row(void) {
    const uint64_t key = nn__expert__zzpackage_owner() + 1u;
    for (uint64_t i = 0u; i < SYS__SILICON__WORKERS_MAX; ++i) {
        uint64_t free = 0u;
        if (__atomic_load_n(&nn__routed__zzprivate_worker_of[i], __ATOMIC_ACQUIRE) == key
         || __atomic_compare_exchange_n(&nn__routed__zzprivate_worker_of[i], &free, key, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            return i;
        if (free == key) return i;
    }
    return SYS__SILICON__WORKERS_MAX;
}

static inline uint64_t nn__routed__zzprivate_now_ns(void) {
    struct timespec a;
    sys_os__clock__read(&a);
    return (uint64_t)a.tv_sec * 1000000000ull + (uint64_t)a.tv_nsec;
}

/* The wait since this worker's last layer settled, folded into its average where `layer` follows that one. */
static void nn__routed__zzprivate_waited(uint64_t layer) {
    const uint64_t w = nn__routed__zzprivate_row();
    if (w >= SYS__SILICON__WORKERS_MAX || nn__routed__zzprivate_settled[w] == 0ull || nn__routed__zzprivate_settled_layer[w] + 1u != layer)
        return;
    const uint64_t d = nn__routed__zzprivate_now_ns() - nn__routed__zzprivate_settled[w];
    uint64_t* avg = &nn__routed__zzprivate_wait_ns[w];
    *avg = *avg == 0ull ? d : (*avg * 7u + d) / 8u;
}

static void nn__routed__zzprivate_settled_now(uint64_t layer) {
    const uint64_t w = nn__routed__zzprivate_row();
    if (w >= SYS__SILICON__WORKERS_MAX) return;
    nn__routed__zzprivate_settled[w] = nn__routed__zzprivate_now_ns();
    nn__routed__zzprivate_settled_layer[w] = layer;
}

/* How many of the guess this worker reads: fixed, or measured (▶ above). */
static unsigned nn__routed__zzprivate_ahead_count(const nn__routed* r) {
    uint64_t n = r->ahead_count;
    if (n == 0u) {
        const uint64_t w = nn__routed__zzprivate_row(), reads = nn__expert__count(NN__EXPERT__COUNT_READS_DONE);
        const uint64_t wait = w < SYS__SILICON__WORKERS_MAX ? nn__routed__zzprivate_wait_ns[w] : 0ull;
        const uint64_t expert = (reads == 0u ? 0u : nn__expert__count(NN__EXPERT__COUNT_READ_BUSY_NS) / reads)
                              * (r->ahead_parts == 0u ? 1u : r->ahead_parts);
        n = expert == 0u ? 1u : (wait + expert - 1u) / expert;
        n = n < 1u ? 1u : n > NN__ROUTED__AHEAD_MOST ? NN__ROUTED__AHEAD_MOST : n;
    }
    return (unsigned)(n > NN__ROUTED__GUESS_MAX ? NN__ROUTED__GUESS_MAX : n);
}

/* The guess's picks this worker holds, in the guess's order and as its collection numbers them, read ahead. */
static void nn__routed__zzprivate_ahead(sys__engine__ctx* ctx, const nn__routed* r) {
    const nn__routed* nx = r->ahead_next;
    if (nx == 0 || nx->backing.file == 0ull || r->ahead_guess == 0ull) return;
    uint64_t ids[NN__ROUTED__GUESS_MAX];
    unsigned n = 0u;
    sys__node_array_walk w;
    const uint64_t g = sys__node_array__length(r->ahead_guess);
    if (!sys__node_array__walk(r->ahead_guess, 0ull, &w)) return;
    for (uint64_t j = 0u; j < g && j < NN__ROUTED__GUESS_MAX; ++j, sys__node_array__next(&w)) {
        const sys__heap_node* cell = sys__node_array__walk_cell(&w);
        if (cell == 0 || cell->dtype != SYS__KIND__VALUE_INT) return;
        const uint64_t id = cell->args[0];
        if (id >= nx->first && id < nx->first + nx->count) ids[n++] = id - nx->first;
    }
    if (n != 0u) (void)nn__expert__read_ahead(ctx->family, nx->layer, nx->type, ids, n, nn__routed__zzprivate_ahead_count(r), &nx->backing);
}

/* A pick's expert, its marks taken off: past `2·experts` another card's of a group's share, past `experts` held by a
 * card's tier (▶ `nn__routed__zzprivate_picks`, `nn__expert_tier__chunk`). */
static uint64_t nn__routed__zzprivate_expert(uint64_t pick, uint64_t experts) {
    return pick >= 2u * experts ? pick - 2u * experts : pick >= experts ? pick - experts : pick;
}
/* How many of a worker's picks — `first`'s `n_first` and `second`'s `n_second`, each a place in `ids` — have an expert
 * index under `id`: the pick's place where A's picks are laid out by index (▶ the header). */
static uint64_t nn__routed__zzprivate_rank(const uint64_t* ids, const uint64_t* first, uint64_t n_first, const uint64_t* second,
                                           uint64_t n_second, uint64_t id) {
    uint64_t rank = 0u;
    for (uint64_t k = 0u; k < n_first; ++k) rank += ids[first[k]] < id ? 1u : 0u;
    for (uint64_t k = 0u; k < n_second; ++k) rank += ids[second[k]] < id ? 1u : 0u;
    return rank;
}

static uint64_t nn__routed__position(sys__engine__ctx* ctx, const nn__dispatcher* nn, const nn__routed* r, uint64_t hand,
                                     uint64_t picks, const nn__expert_tier* tier, uint64_t routed, nn__routed__done* done) {
    const uint64_t H = r->hidden, I = r->inter, E = r->experts, K = r->top_k, first = r->first, count = r->count;
    const uint64_t layer = r->layer, type = r->type;
    if (H == 0u || I == 0u || K == 0u || K > E || K > NN__ROUTED__PICKS_MAX || H > (1ull << 24) || I > (1ull << 24)
     || count == 0u || first >= E || count > E - first || sys__node_array__length(picks) < K
     || (tier != 0 && (r->backing.file != 0ull || tier->top_k != K || K > NN__MATRIX_GROUPS__MAX)))
        return NN__ROUTED__FAULT_SHAPE;
    if (r->scratch_room < 8u * K * I) return NN__ROUTED__FAULT_ROOM;
    if (r->apart && !(r->int8_vector && (r->bits == 4u || r->bits == 8u) && I % 32u == 0u && H % 32u == 0u)) return NN__ROUTED__FAULT_SHAPE;
    /* A's products apart: every slot 0 first, each pick's then written by the worker that computes it */
    if (r->apart && !sys__memory__zero(ctx->family, (void*)(uintptr_t)routed, (size_t)(4u * K * H))) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    unsigned int* over = ctx->fault_word;
    /* every pick read once — or, where this worker's tier was visited just before (▶ `nn__routed__visit`), as that visit
     *   read them — and the ones this worker holds, as its collection numbers them */
    uint64_t ids[NN__ROUTED__PICKS_MAX], held[NN__ROUTED__PICKS_MAX], n_held = 0u;
    bool on_card[NN__ROUTED__PICKS_MAX] = {}, some_card[NN__ROUTED__PICKS_MAX] = {};
    const unsigned w = sys__silicon__worker();
    nn__routed__visited* v = tier != 0 && w < NN__ROUTED__VISITS ? &nn__routed__zzprivate_visits[w] : 0;
    if (v != 0 && v->valid && v->layer == layer) {
        v->valid = false;
        for (uint64_t j = 0u; j < K; ++j) {
            ids[j] = v->ids[j]; on_card[j] = v->on_card[j]; some_card[j] = v->some_card[j];
            if (ids[j] >= first && ids[j] < first + count) held[n_held++] = ids[j] - first;
        }
    } else {
        if (v != 0) v->valid = false;
        const uint64_t f = nn__routed__zzprivate_picks(ctx, r, picks, tier, ids, held, &n_held, on_card, some_card);
        if (f != 0u) return f;
    }
    /* ① the picks this worker holds: the ones in memory now, and the others on their way — read into a slot where the
     *   slots are a cache */
    uint64_t slot[NN__ROUTED__PICKS_MAX], which[NN__ROUTED__PICKS_MAX];
    uint64_t away_slot[NN__ROUTED__PICKS_MAX], away[NN__ROUTED__PICKS_MAX], away_id[NN__ROUTED__PICKS_MAX];
    uint64_t ready = 0u, n_away = 0u;
    for (uint64_t j = 0u; j < K; ++j) {
        const uint64_t id = ids[j];
        if (id < first || id >= first + count) continue;            /* another worker's, or held already */
        if (r->backing.file != 0ull) {
            uint64_t at = 0ull;
            const int got = nn__expert__request(ctx->family, layer, type, id - first, &r->backing, false, held, (unsigned)n_held, &at);
            if (got == NN__EXPERT__REFUSED) return NN__ROUTED__FAULT_EXPERT;
            if (got == NN__EXPERT__RESIDENT) { slot[ready] = at; which[ready] = j; ++ready; }
            else { away_id[n_away] = id - first; away[n_away] = j; ++n_away; }
            continue;
        }
        if (tier != 0) {
            /* a tier: the picks it holds are this worker's, marked held for the others; the rest are left to them — and in
             *   a group, a pick another card computes is marked held as well, so the CPUs leave it */
            if (!on_card[j]) continue;                               /* marked held by the visit (▶ above) */
            const uint64_t at = nn__routed__zzprivate_slot(r, id - first);
            if (at == 0ull) return NN__ROUTED__FAULT_EXPERT;
            slot[ready] = at; which[ready] = j; ++ready;
            continue;
        }
        const uint64_t at = nn__routed__zzprivate_slot(r, id - first);
        if (at == 0ull) return NN__ROUTED__FAULT_EXPERT;
        slot[ready] = at; which[ready] = j; ++ready;
    }
    if (r->backing.file != 0ull) {
        nn__routed__zzprivate_waited(layer);
        nn__routed__zzprivate_ahead(ctx, r);
    }
    const uint64_t n = ready + n_away;
    const uint64_t gu = r->scratch, act = gu + 4u * K * I, actr = act + 2u * K * I;
    if (done != 0) {
        for (uint64_t j = 0u; j < K; ++j) done->ids[j] = ids[j];
        done->n = n; done->actr = actr;
    }
    /* ② the gate-and-up of the ones in memory while the rest arrive; ③ the layer's reads settled — the picks' and any a
     *   prediction queued — and the rest's; then every pick's down summed in that order. A pick's place is its rank
     *   among this worker's picks: in pick order, or A's by expert index (▶ the header). */
    uint64_t at_ready[NN__ROUTED__PICKS_MAX], at_away[NN__ROUTED__PICKS_MAX];
    if (r->int8_vector) {
        for (uint64_t a = 0u; a < ready; ++a) at_ready[a] = nn__routed__zzprivate_rank(ids, which, ready, away, n_away, ids[which[a]]);
        for (uint64_t b = 0u; b < n_away; ++b) at_away[b] = nn__routed__zzprivate_rank(ids, which, ready, away, n_away, ids[away[b]]);
    } else {
        for (uint64_t a = 0u, b = 0u; a < ready || b < n_away; ) {
            if (b == n_away || (a < ready && which[a] < away[b])) { at_ready[a] = a + b; ++a; }
            else { at_away[b] = a + b; ++b; }
        }
    }
    uint64_t all_slot[NN__ROUTED__PICKS_MAX], all_which[NN__ROUTED__PICKS_MAX];
    if (ready != 0u) nn__routed__zzprivate_up(nn, over, r, hand, gu, slot, at_ready, ready);
    for (uint64_t k = 0u; k < ready; ++k) { all_slot[at_ready[k]] = slot[k]; all_which[at_ready[k]] = which[k]; }
    if (r->backing.file != 0ull) {
        if (!nn__expert__settle(layer, type)) return NN__ROUTED__FAULT_EXPERT;
        nn__routed__zzprivate_settled_now(layer);
    }
    if (n_away != 0u) {
        for (uint64_t k = 0u; k < n_away; ++k) {
            if (r->backing.file != 0ull) {
                away_slot[k] = nn__routed__zzprivate_slot(r, away_id[k]);
                if (away_slot[k] == 0ull) return NN__ROUTED__FAULT_EXPERT;
            }
            all_slot[at_away[k]] = away_slot[k]; all_which[at_away[k]] = away[k];
        }
        nn__routed__zzprivate_up(nn, over, r, hand, gu, away_slot, at_away, n_away);
    }
    if (n == 0u) {                                                   /* every pick another worker's: a sum of nothing */
        if (!r->apart)                                               /* (apart, every slot 0 already) */
            nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)routed, (const uint16_t*)(uintptr_t)r->zero, (const uint16_t*)(uintptr_t)r->zero, H, over);
        if (tier == 0 && r->backing.file != 0ull) nn__expert_tier__drain(ctx->family, layer, type, &r->backing);   /* NN-218 */
        return 0u;
    }
    nn__routed__zzprivate_down(nn, over, r, hand, routed, gu, act, actr, all_slot, all_which, n);
    if (done != 0) for (uint64_t k = 0u; k < n; ++k) done->which[k] = all_which[k];
    /* a disk's cache feeding a one-way tier: its notes for this layer taken, its picks computed (▶ NN-218's notes) */
    if (tier == 0 && r->backing.file != 0ull) nn__expert_tier__drain(ctx->family, layer, type, &r->backing);
    return 0u;
}

/* ⛳ SCRATCH, in bytes: xs (n·H halves) · pairs (16·P) · the weights (P halves) · gu (P·2I halves) · act · actr (P·I
 *   each) · the sums (n·K·H floats), P the picks this worker holds — each part on 8 bytes. */
static uint64_t nn__routed__rows(sys__engine__ctx* ctx, const nn__dispatcher* nn, const nn__routed* r, uint64_t hands, uint64_t n,
                                 const nn__expert_tier* tier, uint64_t routed, nn__routed__rows_mask mask, void* model) {
    const uint64_t H = r->hidden, I = r->inter, E = r->experts, K = r->top_k, first = r->first, count = r->count;
    const uint64_t layer = r->layer, type = r->type, D = r->bits;
    const bool holds = tier != 0;
    if (H == 0u || I == 0u || K == 0u || K > E || K > NN__VECTOR__TOP_K_MAX || H > (1ull << 24) || I > (1ull << 24)
     || count == 0u || first >= E || count > E - first || n == 0u || r->hand_bytes < 2u * H
     || r->picks_at + 8u * K > r->hand_bytes || (holds && r->backing.file != 0ull)
     || (r->backing.file != 0ull && (r->batch == 0u || r->batch > NN__ROUTED__BATCH_MAX)))
        return NN__ROUTED__FAULT_SHAPE;
    unsigned int* over = ctx->fault_word;
    /* ⛔ THE PRODUCTS IN INTEGERS ONLY WHERE THEIR COLUMNS ARE WHOLE BLOCKS of the int8 GEMM's: nn's definition sums whole
     *   blocks and no part block, so a matrix of 1,152 columns — Inkling 2's downs, four and a half blocks — is exact here.
     *   `MEASURED` (measurements/2026-12-03_nn252_x86_base_experts_node03.md): handed 1,152 columns, the int8 body answered
     *   its sum over the first 1,024 to the byte, 0.35 of the largest off the exact body. */
    const bool up8 = r->int8 && H % NN__EXPERT__INT8_BLOCK == 0u, down8 = r->int8 && I % NN__EXPERT__INT8_BLOCK == 0u;
    const bool up16 = r->int16 && H % 32u == 0u, down16 = r->int16 && I % 32u == 0u;   /* a row one integer: any whole words */
    /* A at the experts' width (4 or 8 bits): its doors the width's (▶ src/docs/design/pending/integer_experts.md §4) */
    const bool a_width = r->int8_vector && (D == 4u || D == 8u);
    const bool up8v = a_width && H % 32u == 0u, down8v = a_width && I % 32u == 0u;
    /* ① every row's picks, read; the ones this worker holds inverted — each expert used, and its picks */
    uint64_t chosen[NN__VECTOR__TOP_K_MAX];
    uint16_t weight[NN__VECTOR__TOP_K_MAX];
    uint32_t* rows_of = (uint32_t*)malloc(sizeof(uint32_t) * n * K);       /* a held pick's row, in listing order */
    uint32_t* slot_of = (uint32_t*)malloc(sizeof(uint32_t) * n * K);       /* its row's pick: row · K + j, its sum's slot */
    uint16_t* w_of = (uint16_t*)malloc(sizeof(uint16_t) * n * K);          /* its weight */
    uint32_t* expert_of = (uint32_t*)malloc(sizeof(uint32_t) * n * K);     /* its expert, less `first` */
    uint32_t* picked = (uint32_t*)calloc(count, sizeof(uint32_t));        /* each expert's picks */
    uint32_t* begin = (uint32_t*)calloc(count, sizeof(uint32_t));         /* where they begin, in `order` */
    uint32_t* fill = (uint32_t*)calloc(count, sizeof(uint32_t));
    uint32_t* order = (uint32_t*)malloc(sizeof(uint32_t) * 2u * count);    /* the used ones, in the order they run */
    uint32_t* pairs = 0;
    uint32_t* laid = 0;                                                     /* each pick's expert, as laid out */
    uint16_t* wj = 0;
    uint64_t fault = 0u, P = 0u;
    if (rows_of == 0 || slot_of == 0 || w_of == 0 || expert_of == 0 || picked == 0 || begin == 0 || fill == 0 || order == 0)
        fault = NN__ROUTED__FAULT_ROOM;
    /* the chunk's hand rows read across at once — a read a row each way was most of a long chunk's time (NN-115 ③). ⭐ ONLY
     *   THEIR TAILS: each row's weights and picks, past its input, gathered on the worker into the scratch's first bytes
     *   (the inputs' place, written after) and read; the inputs stay where they are — the rows whole through RAM were ~10 s
     *   of a group's 10,000-position prompt (NN-115 ④). A hand whose tail would not fit there is read whole. */
    const uint64_t tail = r->hand_bytes - 2u * H;
    const bool gather = r->hand_bytes % 2u == 0u && r->picks_at >= 2u * H + 2u * K && tail <= 2u * H
                     && n * tail <= r->scratch_room;
    const uint64_t seen = gather ? tail : r->hand_bytes, past = gather ? 2u * H : 0u;    /* a row read, and from where */
    uint8_t* rows_seen = fault == 0u ? (uint8_t*)malloc((size_t)(n * seen)) : 0;
    if (fault == 0u && rows_seen == 0) fault = NN__ROUTED__FAULT_ROOM;
    if (fault == 0u && gather)
        nn->nn__matrix__copy((uint16_t*)(uintptr_t)r->scratch, tail / 2u, (const uint16_t*)(uintptr_t)(hands + 2u * H),
                                r->hand_bytes / 2u, tail / 2u, n);
    if (fault == 0u && !sys__memory__read(ctx->family, rows_seen, (const void*)(uintptr_t)(gather ? r->scratch : hands),
                                              (size_t)(n * seen)))
        fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
    for (uint64_t t = 0u; t < n && fault == 0u; ++t) {
        const uint8_t* hand = rows_seen + t * seen;                       /* what was read of the row, from byte `past` */
        memcpy(chosen, hand + (r->picks_at - past), (size_t)(8u * K));
        memcpy(weight, hand + (2u * H - past), (size_t)(2u * K));
        for (uint64_t j = 0u; j < K; ++j) {
            if (chosen[j] >= 3u * E) { fault = NN__ROUTED__FAULT_EXPERT; break; }
            /* a pick numbered past `2·experts` is another card's of a streaming group's share: neither this card's to
             *   compute nor the CPUs' (▶ `nn__expert_tier__chunk`) */
            if (chosen[j] >= 2u * E) continue;
            const bool marked = chosen[j] >= E;                                    /* held by a card's tier */
            if (marked != holds) continue;
            const uint64_t id = marked ? chosen[j] - E : chosen[j];
            if (id < first || id >= first + count) continue;                       /* another worker's */
            /* its sum's slot: its place among the row's picks — A's by expert index, so every worker lays a row's sums
             *   out alike and the rows' sum adds them in that order (▶ the header) */
            uint64_t place = j;
            if (a_width) {
                place = 0u;
                for (uint64_t q = 0u; q < K; ++q) place += nn__routed__zzprivate_expert(chosen[q], E) < id ? 1u : 0u;
            }
            rows_of[P] = (uint32_t)t; slot_of[P] = (uint32_t)(t * K + place); w_of[P] = weight[j]; expert_of[P] = (uint32_t)(id - first);
            ++picked[expert_of[P]];
            ++P;
        }
    }
    /* the used experts in the order they run, their picks laid out in that order. Where the slots are a cache, or a tier's,
     * from the least picked to the most — so the ones this chunk used most are its most recent when it ends, the ones a
     * token will want next (`MEASURED` on the 35B: in number order the answer after a prompt of rows hit 83%, where a
     * prompt read a position at a time left 94%). Elsewhere in number order */
    uint64_t used = 0u;
    for (uint64_t e = 0u; e < count && fault == 0u; ++e) {
        if (picked[e] == 0u) continue;
        if (r->backing.file != 0ull || holds) {
            uint64_t k = used++;
            while (k > 0u && picked[order[k - 1u]] > picked[e]) { order[k] = order[k - 1u]; --k; }
            order[k] = (uint32_t)e;
            continue;
        }
        const uint64_t at = nn__routed__zzprivate_slot(r, e);
        if (at == 0ull) { fault = NN__ROUTED__FAULT_EXPERT; break; }
        order[used++] = (uint32_t)e;
    }
    for (uint64_t o = 0u, at = 0u; o < used; ++o) { begin[order[o]] = (uint32_t)at; at += picked[order[o]]; }
    const uint64_t xs = r->scratch, pairs_at = xs + ((2u * n * H + 7u) & ~7ull), wj_at = pairs_at + 16u * P;
    const uint64_t gu = (wj_at + 2u * P + 7u) & ~7ull, act = gu + 4u * P * I, actr = act + 2u * P * I, sums = (actr + 2u * P * I + 7u) & ~7ull;
    if (fault == 0u && sums + 4u * n * K * H - xs > r->scratch_room) fault = NN__ROUTED__FAULT_ROOM;
    const uint64_t acc = r->apart ? routed : sums;                   /* apart, the sums are the caller's slots (▶ the header) */
    if (r->apart && !(up8v && down8v)) fault = NN__ROUTED__FAULT_SHAPE;
    if (fault == 0u) {
        pairs = (uint32_t*)malloc(sizeof(uint32_t) * 4u * (P + 1u));
        laid = (uint32_t*)malloc(sizeof(uint32_t) * (P + 1u));
        wj = (uint16_t*)malloc(sizeof(uint16_t) * (P + 1u));
        if (pairs == 0 || laid == 0 || wj == 0) fault = NN__ROUTED__FAULT_ROOM;
    }
    if (fault == 0u) {
        /* the picks in expert order: up pairs (row -> j), then down pairs (j -> its sum's slot), and the weights */
        uint32_t* up = pairs;
        uint32_t* down = pairs + 2u * P;
        for (uint64_t p = 0u; p < P; ++p) {
            const uint64_t j = begin[expert_of[p]] + fill[expert_of[p]]++;
            up[2u * j] = rows_of[p];   up[2u * j + 1u] = (uint32_t)j;
            down[2u * j] = (uint32_t)j; down[2u * j + 1u] = slot_of[p];
            wj[j] = w_of[p]; laid[j] = expert_of[p];
        }
        /* the rows' inputs, contiguous — gathered on the worker from the hand rows, over the tails read from there; a hand
         *   read whole, made on the host from the rows read across and written in one copy */
        if (gather) {
            nn->nn__matrix__copy((uint16_t*)(uintptr_t)xs, H, (const uint16_t*)(uintptr_t)hands, r->hand_bytes / 2u, H, n);
        } else {
            uint8_t* inputs = (uint8_t*)malloc((size_t)(2u * n * H));
            if (inputs == 0) fault = NN__ROUTED__FAULT_ROOM;
            for (uint64_t t = 0u; t < n && inputs != 0; ++t) memcpy(inputs + 2u * t * H, rows_seen + t * r->hand_bytes, (size_t)(2u * H));
            if (fault == 0u && !sys__memory__write(ctx->family, (void*)(uintptr_t)xs, inputs, (size_t)(2u * n * H)))
                fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
            free(inputs);
        }
        if (fault == 0u && (!sys__memory__write(ctx->family, (void*)(uintptr_t)pairs_at, pairs, 16u * P)
                         || !sys__memory__write(ctx->family, (void*)(uintptr_t)wj_at, wj, 2u * P)
                         || !sys__memory__zero(ctx->family, (void*)(uintptr_t)acc, 4u * n * K * H)))
            fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
    }
    /* ② batch by batch: each expert's gate-and-up over its rows, twelve experts a launch; the activations and rotations
     *   over the batch's picks; each expert's down weighted into its picks' sums. A tier computes four experts a batch,
     *   its first one alone, so the card begins after one copy has landed and a batch runs while the next ones land.
     * ⭐ STREAMED (NN-115 ② ③, the tier's ring): the experts the tier does not hold promoted into the ring ahead of the
     *   card. A batch's kernels are queued first; then, once the card has computed the batch before (a compute mark of the
     *   card's pad, `sys__pinned_ram_pad__mark_compute`: its queued kernels read those slots, and the host is ahead of them), a later
     *   batch is promoted into that one's slots — from RAM, where the ring holds three batches, the batch after the next,
     *   so each batch's copies have two batches' compute to land in; else the next. `MEASURED` node03 2026-12-01, Flash-Next's
     *   20k prompt over two MI50s with the pad's eight up chunks: a layer's wait for its batches 51 against 60 ms one ahead
     *   (measurements/2026-12-01_stream_pad_node03.md). */
    const bool stream = holds && tier->stream != 0u;
    const uint64_t ring = stream ? tier->stream : 0u;
    const uint64_t batch = r->backing.file != 0ull ? r->batch : stream ? tier->stream_batch : holds ? 4u : used;
    sys__pad* pad = stream ? sys__pinned_ram_pad__of(ctx->family, ctx->device) : 0;
    if (stream && pad == 0) fault = NN__ROUTED__FAULT_SHAPE;
    unsigned turn = 0u;                                              /* the batches computed, for the compute marks */
    uint64_t pinned[3u * NN__ROUTED__BATCH_MAX];
    /* ⭐ FROM THE DISK (NN-165): the first two batches' reads queued at once, each later batch's a batch ahead of its copy */
    const bool disk = stream && tier->exclusive == 2u && tier->backings != 0ull;
    const bool two = stream && !disk && 3u * batch <= nn__expert__type_slots(ring - 1u);   /* two batches ahead */
    if (disk) {                                                     /* the layer's reads left from before: settled first */
        sys_os__lock__take(&nn__routed__zzprivate_disk_lock);
        nn__routed__zzprivate_settle_parts(tier);
    }
    if (disk && used > 0u && P > 0u && fault == 0u) {
        const uint64_t n2 = 2u * batch < used ? 2u * batch : used;
        uint64_t held[2u * NN__ROUTED__BATCH_MAX];
        for (uint64_t o = 0u; o < n2; ++o) held[o] = first + order[o];
        for (uint64_t o = 0u; o < n2; ++o) (void)nn__routed__zzprivate_stream_read(tier, first + order[o], held, (unsigned)n2, false);
    }
    if (stream && used > 0u && P > 0u && fault == 0u) {             /* the first batch: one expert, the card starts on it */
        pinned[0] = order[0];
        fault = nn__routed__zzprivate_stream_one(ctx, r, tier, order[0], pinned, 1u);
    }
    if (two && used > 1u && P > 0u && fault == 0u) {                 /* two ahead: the second batch on its way behind it */
        const uint64_t n1 = 1u + batch < used ? 1u + batch : used;
        unsigned np = 0u;
        for (uint64_t o = 0u; o < n1; ++o) pinned[np++] = order[o];
        for (uint64_t o = 1u; o < n1 && fault == 0u; ++o) fault = nn__routed__zzprivate_stream_one(ctx, r, tier, order[o], pinned, np);
    }
    for (uint64_t b0 = 0u, b_end = holds ? 1u : batch; b0 < used && fault == 0u && P > 0u; b0 = b_end, b_end = b0 + batch) {
        const uint64_t b1 = b_end < used ? b_end : used;
        if (holds)                                                   /* a copy still on its way, waited for here */
            for (uint64_t o = b0; o < b1 && fault == 0u; ++o)
                if (!nn__expert__settle_one(layer, type, order[o]) || (stream && !nn__expert__settle_one(layer, ring - 1u, order[o])))
                    fault = NN__ROUTED__FAULT_EXPERT;
        if (r->backing.file != 0ull) {
            /* this batch's reads, if not asked for already, and the next batch's, both kept from being given up */
            const uint64_t n1 = b1 + batch < used ? b1 + batch : used;
            unsigned np = 0u;
            for (uint64_t o = b0; o < n1; ++o) pinned[np++] = order[o];
            for (uint64_t o = b0; o < n1 && fault == 0u; ++o)
                if (nn__expert__request(ctx->family, layer, type, order[o], &r->backing, false, pinned, np, 0) == NN__EXPERT__REFUSED)
                    fault = NN__ROUTED__FAULT_EXPERT;
            for (uint64_t o = b0; o < b1 && fault == 0u; ++o)
                if (!nn__expert__settle_one(layer, type, order[o])) fault = NN__ROUTED__FAULT_EXPERT;
        }
        for (uint64_t o = b0; o < b1 && fault == 0u; ) {
            nn__expert_groups g = {};
            uint64_t k = 0u;
            for (; o < b1 && k < NN__EXPERT_GROUPS__MAX; ++o) {
                const uint64_t e0 = order[o];
                const uint64_t at = nn__routed__zzprivate_slot_in(r, ring, e0);
                if (at == 0ull) { fault = NN__ROUTED__FAULT_EXPERT; break; }
                g.codes[k] = at; g.luts[k] = at + r->up_lut; g.out_rows[k] = 2u * I; g.d[k] = D;
                g.out_at[k] = 0u; g.pairs_at[k] = begin[e0]; g.pairs[k] = picked[e0];
                ++k;
            }
            g.count = k;
            if (k > 0u && fault == 0u) {
                if (up8v) (D == 4u ? nn->nn__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16 : nn->nn__matrix__matrix_multiply_grouped_pairs_int8_tq8_tqfp16_fp16)((uint16_t*)(uintptr_t)gu, g, (const uint16_t*)(uintptr_t)xs, (const uint32_t*)(uintptr_t)pairs_at, H, over);
                else if (up16) nn->nn__matrix__matrix_multiply_grouped_pairs_int16_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu, g, (const uint16_t*)(uintptr_t)xs, (const uint32_t*)(uintptr_t)pairs_at, H, over);
                else if (up8) nn->nn__matrix__matrix_multiply_grouped_pairs_int8_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu, g, (const uint16_t*)(uintptr_t)xs, (const uint32_t*)(uintptr_t)pairs_at, H, over);
                else         nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu, g, (const uint16_t*)(uintptr_t)xs, (const uint32_t*)(uintptr_t)pairs_at, H, over);
            }
        }
        if (fault != 0u) break;
        /* the batch's picks: every pick where it is one batch of all, else its experts' run of them, in order */
        const uint64_t p0 = begin[order[b0]], p1 = begin[order[b1 - 1u]] + picked[order[b1 - 1u]];
        nn__routed__zzprivate_activate(nn, over, r, act + 2u * p0 * I, gu + 4u * p0 * I, p1 - p0);
        nn__routed__zzprivate_rotate(nn, over, r, actr + 2u * p0 * I, act + 2u * p0 * I, p1 - p0);
        for (uint64_t o = b0; o < b1 && fault == 0u; ++o) {
            const uint64_t e = order[o];
            const uint64_t at = nn__routed__zzprivate_slot_in(r, ring, e);
            if (at == 0ull) { fault = NN__ROUTED__FAULT_EXPERT; break; }
            (down8v ? (D == 4u ? nn->nn__expert__rows_sum_int8_tq4 : nn->nn__expert__rows_sum_int8_tq8) : down16 ? nn->nn__expert__rows_sum_int16 : down8 ? nn->nn__expert__rows_sum_int8 : nn->nn__expert__rows_sum)((float*)(uintptr_t)acc, (const uint8_t*)(uintptr_t)(at + r->down),
                                   r->down_lut - r->down, (const uint8_t*)(uintptr_t)(at + r->down_lut), 2u * H,
                                   (const uint16_t*)(uintptr_t)actr, (const uint32_t*)(uintptr_t)(pairs_at + 8u * (P + begin[e])),
                                   (const uint16_t*)(uintptr_t)wj_at, picked[e], D, H, I);
        }
        if (stream && fault == 0u && !sys__pinned_ram_pad__mark_compute(pad, turn & 1u)) fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
        if (two && fault == 0u && b1 + batch < used) {
            /* the batch after the next, into the slots of the one before this — computed once its mark is reached — this one
             *   and the next kept */
            const uint64_t n1 = b1 + batch, n2 = n1 + batch < used ? n1 + batch : used;
            if (turn > 0u && !sys__pinned_ram_pad__compute_reached(pad, (turn - 1u) & 1u)) fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
            unsigned np = 0u;
            for (uint64_t o = b0; o < n2; ++o) pinned[np++] = order[o];
            for (uint64_t o = n1; o < n2 && fault == 0u; ++o) fault = nn__routed__zzprivate_stream_one(ctx, r, tier, order[o], pinned, np);
        }
        if (stream && !two && fault == 0u && b1 < used) {
            /* the next batch, into the slots of the one before this — computed once its mark is reached — this one kept */
            const uint64_t n1 = b1 + batch < used ? b1 + batch : used;
            if (turn > 0u && !sys__pinned_ram_pad__compute_reached(pad, (turn - 1u) & 1u)) fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
            unsigned np = 0u;
            for (uint64_t o = b0; o < n1; ++o) pinned[np++] = order[o];
            if (disk) {                                              /* the batch after it on its way from the disk */
                const uint64_t n2 = n1 + batch < used ? n1 + batch : used;
                uint64_t held[2u * NN__ROUTED__BATCH_MAX];
                unsigned nh = 0u;
                for (uint64_t o = b1; o < n2; ++o) held[nh++] = first + order[o];
                for (uint64_t o = n1; o < n2; ++o) (void)nn__routed__zzprivate_stream_read(tier, first + order[o], held, nh, false);
            }
            for (uint64_t o = b1; o < n1 && fault == 0u; ++o) fault = nn__routed__zzprivate_stream_one(ctx, r, tier, order[o], pinned, np);
        }
        ++turn;
    }
    /* ⭐ THE LAYER'S READS FROM THE DISK ASKED AHEAD AND NOT USED — the tier held the expert, or the batches ended — settled
     *   as the cache's worker, so their records are free for the next layer's and their experts admitted into the cache:
     *   a prompt read layer-major visits no layer again until its next slice, and a worker holds FLIGHT_MAX records — every
     *   part's: over two sockets the second's, left, took its worker's records from the next layer's reads (NN-229,
     *   `MEASURED` node03, GLM from the disk: 58 of 64 held after a layer, its next layer's reads refused, NNRE —
     *   measurements/2026-11-29_nn229_two_sockets_node03.md ②) */
    if (disk) {
        nn__routed__zzprivate_settle_parts(tier);
        sys_os__lock__give(&nn__routed__zzprivate_disk_lock);
    }
    /* ③ a model's own addition to the picks' sums, then the rows: each its picks' sums added in pick order */
    if (fault == 0u && mask != 0 && P != 0u) fault = mask(model, ctx, P, laid, actr, wj_at, pairs_at + 8u * P, acc);
    if (fault == 0u && !r->apart) {
        if (!sys__memory__zero(ctx->family, (void*)(uintptr_t)routed, 2u * n * H)) fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
        else nn->nn__expert__rows_reduce((uint16_t*)(uintptr_t)routed, (float*)(uintptr_t)acc, (const uint16_t*)(uintptr_t)routed, n, K, H, over);
    }
    free(rows_seen);
    free(rows_of); free(slot_of); free(w_of); free(expert_of); free(picked); free(begin); free(fill); free(order);
    free(pairs); free(laid); free(wj);
    /* a disk's cache feeding a one-way tier: its notes for this layer taken, the chunk's picks computed (▶ NN-218) */
    if (fault == 0u && tier == 0 && r->backing.file != 0ull) nn__expert_tier__drain(ctx->family, r->layer, r->type, &r->backing);
    return fault;
}

/* ⭐ A POSITION'S SLOTS SUMMED (▶ the header): `products` — what `position` left apart — and `others`, another worker's or 0,
 *   into `routed`, the picks in ascending expert index: the grouped sum's steps over the same products, so its bits. */
static uint64_t nn__routed__sum(sys__engine__ctx* ctx, const nn__dispatcher* nn, const nn__routed* r, uint64_t products, uint64_t others,
                                uint64_t picks, uint64_t routed) {
    const uint64_t K = r->top_k, E = r->experts;
    if (K == 0u || K > NN__ROUTED__PICKS_MAX || r->hidden == 0u || sys__node_array__length(picks) < K) return NN__ROUTED__FAULT_SHAPE;
    uint64_t id[NN__ROUTED__PICKS_MAX], every[NN__ROUTED__PICKS_MAX];
    for (uint64_t j = 0u; j < K; ++j) {
        const sys__heap_node p = sys__node_array__borrow(picks, j);
        if (p.dtype != SYS__KIND__VALUE_INT || p.args[0] >= 3u * E) return NN__ROUTED__FAULT_EXPERT;
        id[j] = nn__routed__zzprivate_expert(p.args[0], E);
        every[j] = j;
    }
    uint64_t order = 0u;                                             /* the k-th smallest's slot in four bits at 4·k */
    for (uint64_t j = 0u; j < K; ++j) order |= j << (4u * nn__routed__zzprivate_rank(id, every, K, every, 0u, id[j]));
    nn->nn__expert__products_sum((uint16_t*)(uintptr_t)routed, (const float*)(uintptr_t)products, (const float*)(uintptr_t)others,
                                 order, K, (const uint16_t*)(uintptr_t)r->zero, r->hidden, ctx->fault_word);
    return 0u;
}

/* ⭐ A CHUNK'S SLOTS SUMMED (▶ the header): `products` — what `rows` left apart, a row's picks by index — with `others` added
 *   in where it is not 0 (each slot one worker's, the other's 0: the sum is the product), into `routed`'s `n` rows, each
 *   row's slots added in that order — the rows' sum `rows` makes, its bits. */
static uint64_t nn__routed__rows_sum(sys__engine__ctx* ctx, const nn__dispatcher* nn, const nn__routed* r, uint64_t products,
                                     uint64_t others, uint64_t n, uint64_t routed) {
    const uint64_t H = r->hidden, K = r->top_k;
    if (n == 0u || H == 0u || K == 0u) return NN__ROUTED__FAULT_SHAPE;
    unsigned int* over = ctx->fault_word;
    if (others != 0u)
        nn->nn__vector__add_fp32_fp32_fp32((float*)(uintptr_t)products, (const float*)(uintptr_t)products, (const float*)(uintptr_t)others, n * K * H);
    if (!sys__memory__zero(ctx->family, (void*)(uintptr_t)routed, 2u * n * H)) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    nn->nn__expert__rows_reduce((uint16_t*)(uintptr_t)routed, (float*)(uintptr_t)products, (const uint16_t*)(uintptr_t)routed, n, K, H, over);
    return 0u;
}

#endif /* SILVANN__PACKAGES_NN_CPU_ROUTED__IMPL_CUH */
